from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from .worker_pool import get_pool, pool_enabled


@dataclass
class QRCode:
    type: str
    data: str


@dataclass
class OCRResult:
    text: str = ""
    confidence: float = 0.0
    engine: str = ""
    qr_codes: list[dict[str, str]] = field(default_factory=list)
    fields: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    timings: dict[str, Any] = field(default_factory=dict)
    tamil_gate: dict[str, Any] = field(default_factory=dict)


@dataclass
class PDFResult:
    text: str = ""
    pages: int = 1
    confidence: float = 0.0
    engine: str = ""
    qr_codes: list[dict[str, str]] = field(default_factory=list)
    fields: dict[str, Any] = field(default_factory=dict)
    page_results: list[dict[str, Any]] = field(default_factory=list)


ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = Path(os.getenv("OCR_SCRIPT", ROOT / "scripts" / "easyocr_extract.py"))


def max_pdf_pages() -> int:
    try:
        value = int(os.getenv("MAX_PDF_PAGES", "20"))
        return value if value > 0 else 20
    except ValueError:
        return 20


def _extract_json(output: str) -> str:
    for line in reversed(output.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return line
    start = output.rfind("{")
    end = output.rfind("}")
    if start >= 0 and end > start:
        return output[start : end + 1]
    return ""

def _pool_wait_s() -> float:
    try:
        return float(os.getenv("OCR_POOL_WAIT_S", "120"))
    except ValueError:
        return 120.0


def _run_easyocr(paths: list[str]) -> list[OCRResult]:
    # fast path: persistent warm workers (models already loaded).
    # OCR_MODE=subprocess restores the old one-shot behavior.
    if pool_enabled():
        pool = get_pool()
        pool.start()
        if pool.wait_ready(timeout=_pool_wait_s()):
            outputs = pool.run_many(paths)
            if outputs:
                return [_ocr_result_from_easyocr(data) for data in outputs]
    return _run_easyocr_subprocess(paths)


def _run_easyocr_subprocess(paths: list[str]) -> list[OCRResult]:
    script = str(SCRIPT_PATH)
    cmd = [sys.executable, script, *paths]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    results: list[OCRResult] = []

    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{") or not line.endswith("}"):
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        results.append(_ocr_result_from_easyocr(data))

    if not results and len(paths) == 1:
        json_text = _extract_json(proc.stdout + "\n" + proc.stderr)
        if json_text:
            try:
                results.append(_ocr_result_from_easyocr(json.loads(json_text)))
            except json.JSONDecodeError:
                pass

    if proc.returncode != 0 and not results:
        raise RuntimeError(f"EasyOCR failed: {proc.stderr or proc.stdout}".strip())
    if not results:
        raise RuntimeError(f"no OCR JSON output: {(proc.stdout or proc.stderr)[:500]}")
    return results


def _ocr_result_from_easyocr(data: dict[str, Any]) -> OCRResult:
    method = data.get("method") or ""
    engine = data.get("engine") or "easyocr"
    if method and method != "raw":
        engine = f"{engine}+{method}"
    return OCRResult(
        text=data.get("text") or "",
        confidence=float(data.get("confidence") or 0),
        engine=engine,
        qr_codes=data.get("qr_codes") or [],
        fields=data.get("fields") or {},
        error=data.get("error") or "",
        timings=data.get("timings") or {},
        tamil_gate=data.get("tamil_gate") or {},
    )


def extract_from_image(path: str) -> OCRResult:
    if not Path(path).exists():
        raise FileNotFoundError(f"file not found: {path}")

    try:
        result = _run_easyocr([path])[0]
        if result.error:
            raise RuntimeError(result.error)
        if result.text.strip() or result.qr_codes:
            return result
    except Exception as exc:
        fallback = _run_tesseract(path)
        if fallback.text.strip():
            return fallback
        raise RuntimeError(f"OCR extraction failed: {exc}") from exc

    fallback = _run_tesseract(path)
    if fallback.text.strip():
        return fallback
    raise RuntimeError("OCR extraction returned empty text")


def _run_tesseract(path: str) -> OCRResult:
    try:
        proc = subprocess.run(
            ["tesseract", path, "stdout", "-l", "eng+tam", "--psm", "3"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        return OCRResult(engine="tesseract")
    if proc.returncode != 0:
        return OCRResult(engine="tesseract")
    return OCRResult(text=proc.stdout.strip(), confidence=0.0, engine="tesseract")


def extract_from_pdf(path: str, upload_dir: str | None = None) -> PDFResult:
    if not Path(path).exists():
        raise FileNotFoundError(f"file not found: {path}")

    pages = count_pages(path)
    text = _extract_with_pdftotext(path)
    if len(text.strip()) >= 50:
        return PDFResult(text=text, pages=pages, engine="pdftotext")

    return _extract_scanned_pdf(path, pages, upload_dir)


def _extract_with_pdftotext(path: str) -> str:
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", path, "-"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        return ""
    return proc.stdout if proc.returncode == 0 else ""


def count_pages(path: str) -> int:
    try:
        proc = subprocess.run(["pdfinfo", path], capture_output=True, text=True, timeout=15)
    except Exception:
        return 1
    if proc.returncode != 0:
        return 1
    for line in proc.stdout.splitlines():
        if line.startswith("Pages:"):
            try:
                pages = int(line.removeprefix("Pages:").strip())
                return pages if pages > 0 else 1
            except ValueError:
                return 1
    return 1


def _extract_scanned_pdf(path: str, pages: int, upload_dir: str | None) -> PDFResult:
    parent = upload_dir if upload_dir and Path(upload_dir).exists() else None
    tmp_dir = tempfile.mkdtemp(prefix="pdf-pages-", dir=parent)
    try:
        render_pages = min(pages, max_pdf_pages())
        prefix = str(Path(tmp_dir) / "page")
        proc = subprocess.run(
            ["pdftoppm", "-png", "-r", os.getenv("PDF_RENDER_DPI", "150"), "-f", "1", "-l", str(render_pages), path, prefix],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"pdftoppm conversion failed: {proc.stderr}".strip())

        image_paths = sorted(str(p) for p in Path(tmp_dir).glob("*.png"))
        if not image_paths:
            raise RuntimeError("no pages rendered from PDF")

        outputs = _run_easyocr(image_paths)
        result = PDFResult(pages=pages)
        joined: list[str] = []
        conf_sum = 0.0
        conf_pages = 0

        for i, out in enumerate(outputs, start=1):
            page = {
                "page": i,
                "text": out.text.strip(),
                "confidence": out.confidence,
                "engine": out.engine,
                "qr_codes": out.qr_codes or [],
                "fields": out.fields or {},
                "timings": out.timings or {},
            }
            if out.error:
                page["error"] = out.error
            result.page_results.append(page)

            if not out.error:
                joined.append(f"--- Page {i} ---\n{out.text.strip()}")
                conf_sum += out.confidence
                conf_pages += 1
                result.qr_codes.extend(out.qr_codes or [])
                if not result.fields and out.fields:
                    result.fields = out.fields
                if not result.engine:
                    result.engine = out.engine

        result.text = "\n\n".join(joined)
        if conf_pages:
            result.confidence = conf_sum / conf_pages
        if not result.engine:
            result.engine = "easyocr"
        if not result.text.strip():
            raise RuntimeError("OCR produced no text from any PDF page")
        return result
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@lru_cache(maxsize=1)
def is_tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


def is_easyocr_available() -> bool:
    # /health is polled — never pay a torch import per call. In worker mode
    # readiness of the warm pool IS availability; the import probe (cached)
    # only backs the legacy subprocess mode.
    if pool_enabled():
        return get_pool().ready
    return _easyocr_import_ok()


@lru_cache(maxsize=1)
def _easyocr_import_ok() -> bool:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", "import easyocr; import cv2"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
        )
        return proc.returncode == 0
    except Exception:
        return False

