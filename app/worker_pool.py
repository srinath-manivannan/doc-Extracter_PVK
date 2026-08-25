"""Persistent OCR worker pool.

Each worker is a long-lived ``easyocr_extract.py --serve`` subprocess that
loads the OCR models ONCE at boot and then answers one JSON request per
stdin line (one JSON reply per stdout line). This removes the per-request
interpreter start + model-load cost (~30-60s on a laptop CPU) that used to
dominate extraction latency.

One in-flight request per worker; a crashed or hung worker is killed and
respawned in the background while the request retries once on another
worker. The old one-shot subprocess mode remains available via
``OCR_MODE=subprocess``.
"""
from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = Path(os.getenv("OCR_SCRIPT", ROOT / "scripts" / "easyocr_extract.py"))

logger = logging.getLogger("docextract.pool")


def _env_int(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
        return value if value > 0 else default
    except ValueError:
        return default


OCR_WORKERS = _env_int("OCR_WORKERS", 2)
OCR_WORKER_THREADS = _env_int("OCR_WORKER_THREADS", 6)
OCR_REQUEST_TIMEOUT = _env_int("OCR_REQUEST_TIMEOUT", 90)
OCR_READY_TIMEOUT = _env_int("OCR_READY_TIMEOUT", 300)  # first boot may download models


class WorkerCrashed(RuntimeError):
    pass


class OCRWorker:
    """One persistent ``--serve`` subprocess plus its stdout reader thread."""

    def __init__(self, threads: int = OCR_WORKER_THREADS):
        self.threads = threads
        self.proc: subprocess.Popen | None = None
        self.out_q: queue.Queue = queue.Queue()
        self.ready = False

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def spawn(self) -> None:
        stderr = None if os.getenv("OCR_WORKER_STDERR") == "1" else subprocess.DEVNULL
        env = {
            **os.environ,
            # bound the native thread teams so N workers share the cores
            # instead of each grabbing all of them
            "OMP_NUM_THREADS": str(self.threads),
            "OPENBLAS_NUM_THREADS": str(self.threads),
            "OCR_CPU_THREADS": str(self.threads),
        }
        self.ready = False
        self.out_q = queue.Queue()
        self.proc = subprocess.Popen(
            [sys.executable, str(SCRIPT_PATH), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr,
            cwd=str(ROOT),
            env=env,
            text=True,
            bufsize=1,
        )
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()

    def _reader(self, proc: subprocess.Popen) -> None:
        """Forward parsed JSON lines to the queue; anything else is noise."""
        out_q = self.out_q
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    out_q.put(json.loads(line))
                except json.JSONDecodeError:
                    continue
        except Exception:
            pass
        out_q.put(None)  # EOF sentinel

    def wait_ready(self, timeout: float = OCR_READY_TIMEOUT) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                msg = self.out_q.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if msg is None:
                return False
            if msg.get("ready"):
                self.ready = True
                return True

    def request(self, path: str, timeout: float = OCR_REQUEST_TIMEOUT) -> dict[str, Any]:
        req_id = str(uuid.uuid4())
        deadline = time.monotonic() + timeout
        try:
            self.proc.stdin.write(json.dumps({"id": req_id, "path": path}) + "\n")
            self.proc.stdin.flush()
        except Exception as exc:
            raise WorkerCrashed(f"worker write failed: {exc}") from exc
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.kill()  # a hung inference never comes back — reclaim the process
                raise WorkerCrashed(f"worker timed out after {timeout}s")
            try:
                msg = self.out_q.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if msg is None:
                raise WorkerCrashed("worker exited mid-request")
            if msg.get("id") != req_id:
                continue  # stale reply from an abandoned request
            if "result" in msg:
                return msg["result"] or {"error": "empty worker reply"}
            # extraction failed inside a healthy worker — normal error path
            return {"error": str(msg.get("error") or "unknown worker error")}

    def kill(self) -> None:
        self.ready = False
        proc = self.proc
        if proc is None or proc.poll() is not None:
            return
        try:
            proc.kill()
            proc.wait(timeout=5)
        except Exception:
            pass


class WorkerPool:
    def __init__(self, size: int = OCR_WORKERS):
        self.size = size
        self.workers = [OCRWorker() for _ in range(size)]
        self.idle: queue.Queue[OCRWorker] = queue.Queue()
        self._started = False
        self._boots_done = 0
        self._lock = threading.Lock()

    def start(self) -> None:
        """Spawn and warm all workers in the background; returns immediately."""
        with self._lock:
            if self._started:
                return
            self._started = True
        for wkr in self.workers:
            threading.Thread(target=self._boot, args=(wkr,), daemon=True).start()

    def _boot(self, wkr: OCRWorker) -> None:
        try:
            wkr.spawn()
            if wkr.wait_ready():
                self.idle.put(wkr)
                logger.info("OCR worker pid=%s ready", wkr.proc.pid)
            else:
                wkr.kill()
                logger.error("OCR worker did not become ready")
        except Exception:
            logger.exception("OCR worker boot failed")
        finally:
            with self._lock:
                self._boots_done += 1

    @property
    def ready_count(self) -> int:
        return sum(1 for w in self.workers if w.ready and w.alive)

    @property
    def ready(self) -> bool:
        return self.ready_count > 0

    def wait_ready(self, timeout: float) -> bool:
        """Block until at least one worker is warm. Returns False fast when
        every boot attempt has finished with no worker alive (broken pool),
        so callers can fall back instead of stalling."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.ready:
                return True
            with self._lock:
                boots_done = self._boots_done
            if boots_done >= self.size and not any(w.alive for w in self.workers):
                return False
            time.sleep(0.25)
        return self.ready

    def run_one(self, path: str) -> dict[str, Any]:
        """OCR one image on a warm worker; retries once on a crashed worker."""
        last_exc: Exception | None = None
        for _attempt in range(2):
            try:
                wkr = self.idle.get(timeout=OCR_REQUEST_TIMEOUT)
            except queue.Empty:
                raise RuntimeError("no OCR worker available") from last_exc
            try:
                result = wkr.request(path)
            except WorkerCrashed as exc:
                last_exc = exc
                logger.warning("OCR worker crashed (%s); respawning", exc)
                threading.Thread(target=self._respawn, args=(wkr,), daemon=True).start()
                continue
            self.idle.put(wkr)
            return result
        raise RuntimeError(f"OCR worker crashed twice: {last_exc}")

    def _respawn(self, wkr: OCRWorker) -> None:
        wkr.kill()
        self._boot(wkr)

    def run_many(self, paths: list[str]) -> list[dict[str, Any]]:
        """OCR several images (PDF pages) across the workers, order preserved."""
        if len(paths) == 1:
            return [self.run_one(paths[0])]

        def safe(path: str) -> dict[str, Any]:
            try:
                return self.run_one(path)
            except Exception as exc:
                return {"error": str(exc)}

        with ThreadPoolExecutor(max_workers=min(len(paths), self.size)) as pool:
            return list(pool.map(safe, paths))

    def shutdown(self) -> None:
        for wkr in self.workers:
            wkr.kill()


_POOL: WorkerPool | None = None
_POOL_LOCK = threading.Lock()


def get_pool() -> WorkerPool:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = WorkerPool()
        return _POOL


def pool_enabled() -> bool:
    return os.getenv("OCR_MODE", "worker") != "subprocess"
