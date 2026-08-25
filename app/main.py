from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Header, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from .extractor import extract_from_image, extract_from_pdf, is_easyocr_available, is_tesseract_available
from .worker_pool import get_pool, pool_enabled
from .store import BillStore, bill_from_fields


ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/tmp/docextract-uploads"))
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(20 * 1024 * 1024)))

START_TIME = time.time()
ACTIVE_JOBS = 0
WAITING_JOBS = 0
TOTAL_PROCESSED = 0
TOTAL_FAILED = 0
TOTAL_BYTES = 0
COUNTERS_LOCK = asyncio.Lock()


def ocr_concurrency() -> int:
    # default: match the warm worker count — queueing beyond it only grows
    # per-request latency on a CPU-bound pipeline
    default = get_pool().size if pool_enabled() else 3
    try:
        value = int(os.getenv("OCR_CONCURRENCY", str(default)))
        return value if value > 0 else default
    except ValueError:
        return default


OCR_SEMAPHORE = asyncio.Semaphore(ocr_concurrency())
STORE: BillStore | None = None
logger = logging.getLogger("docextract")


class APIKeyError(Exception):
    pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    global STORE
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    STORE = BillStore(str(DATA_DIR))
    if pool_enabled():
        # spawn + warm the OCR workers in the background so the first real
        # request hits loaded models instead of paying a cold start
        get_pool().start()
    yield
    if pool_enabled():
        get_pool().shutdown()


app = FastAPI(title="DocExtract API", version="1.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-Request-ID", "X-API-Key"],
    max_age=86400,
)


@app.exception_handler(APIKeyError)
async def api_key_error(request: Request, _exc: APIKeyError) -> JSONResponse:
    return error_response(request, 401, "invalid or missing API key", "UNAUTHORIZED")


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.time()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request failed", extra={"request_id": request_id})
        raise
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request method=%s path=%s status=%s duration_ms=%s request_id=%s client=%s",
        request.method,
        request.url.path,
        response.status_code,
        int((time.time() - start) * 1000),
        request_id,
        request.client.host if request.client else "",
    )
    return response


def request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "")


def require_api_key(request: Request, x_api_key: str | None = Header(default=None)) -> None:
    api_key = os.getenv("API_KEY", "")
    if api_key and x_api_key != api_key:
        raise APIKeyError()


def error_response(request: Request, status_code: int, message: str, code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"request_id": request_id(request), "error": message, "code": code},
    )


@app.get("/")
async def home() -> dict[str, Any]:
    return {
        "name": "DocExtract API",
        "status": "ok",
        "docs": "/docs",
        "health": "/health",
        "extract": "/api/v1/extract",
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    payload = {
        "status": "ok",
        "version": "1.1.0",
        "tesseract_available": is_tesseract_available(),
        "easyocr_available": is_easyocr_available(),
    }
    if pool_enabled():
        pool = get_pool()
        payload["models_ready"] = pool.ready
        payload["ocr_workers"] = {"total": pool.size, "ready": pool.ready_count}
    return payload


@app.post("/api/v1/extract", dependencies=[Depends(require_api_key)])
async def extract(request: Request, file: UploadFile = File(...)) -> Response:
    global ACTIVE_JOBS, WAITING_JOBS, TOTAL_BYTES, TOTAL_FAILED, TOTAL_PROCESSED

    start = time.time()
    suffix = Path(file.filename or "").suffix.lower()
    content_type = file.content_type or ""
    allowed_types = {
        "application/pdf",
        "image/png",
        "image/jpeg",
        "image/tiff",
        "image/webp",
        "image/bmp",
    }
    image_extensions = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".webp", ".bmp"}
    if content_type not in allowed_types and suffix not in image_extensions and suffix != ".pdf":
        return error_response(request, 415, f"unsupported file type: {content_type}", "UNSUPPORTED_TYPE")

    tmp_path = UPLOAD_DIR / f"{uuid.uuid4()}{suffix or '.upload'}"
    size = 0
    too_large = False
    try:
        with tmp_path.open("wb") as fh:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    too_large = True
                    break
                fh.write(chunk)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return error_response(request, 500, "failed to save uploaded file", "SAVE_FAILED")
    finally:
        await file.close()
    if too_large:
        tmp_path.unlink(missing_ok=True)
        return error_response(request, 413, "uploaded file is too large", "FILE_TOO_LARGE")

    logger.info("upload received request_id=%s file=%s size_bytes=%s content_type=%s", request_id(request), file.filename, size, content_type)

    async with COUNTERS_LOCK:
        WAITING_JOBS += 1
    async with OCR_SEMAPHORE:
        async with COUNTERS_LOCK:
            WAITING_JOBS -= 1
            ACTIVE_JOBS += 1
            TOTAL_BYTES += size
        try:
            if suffix == ".pdf":
                pdf = await asyncio.to_thread(extract_from_pdf, str(tmp_path), str(UPLOAD_DIR))
                saved_bills = _save_extracted_bills(file.filename or "", "", pdf.fields, pdf.page_results)
                payload = {
                    "request_id": request_id(request),
                    "status": "success",
                    "file_name": file.filename,
                    "file_type": "pdf",
                    "file_size_bytes": size,
                    "pages": pdf.pages,
                    "text": pdf.text.strip(),
                    "confidence": pdf.confidence,
                    "engine": pdf.engine,
                    "qr_codes": pdf.qr_codes,
                    "fields": pdf.fields,
                    "pages_data": pdf.page_results,
                    "saved_bills": saved_bills,
                    "extracted_at": _now_iso(),
                    "duration_ms": int((time.time() - start) * 1000),
                }
            else:
                out = await asyncio.to_thread(extract_from_image, str(tmp_path))
                saved_bills = _save_extracted_bills(file.filename or "", "", out.fields, [])
                payload = {
                    "request_id": request_id(request),
                    "status": "success",
                    "file_name": file.filename,
                    "file_type": "image",
                    "file_size_bytes": size,
                    "pages": 1,
                    "text": out.text.strip(),
                    "confidence": out.confidence,
                    "engine": out.engine,
                    "qr_codes": out.qr_codes,
                    "fields": out.fields,
                    "timings": out.timings,
                    "tamil_gate": out.tamil_gate,
                    "saved_bills": saved_bills,
                    "extracted_at": _now_iso(),
                    "duration_ms": int((time.time() - start) * 1000),
                }
                logger.info(
                    "extract done request_id=%s engine=%s duration_ms=%s timings=%s tamil_gate=%s",
                    request_id(request), out.engine, payload["duration_ms"],
                    out.timings, out.tamil_gate,
                )
            async with COUNTERS_LOCK:
                TOTAL_PROCESSED += 1
            return JSONResponse(payload)
        except Exception as exc:
            async with COUNTERS_LOCK:
                TOTAL_FAILED += 1
            kind = "PDF extraction failed" if suffix == ".pdf" else "OCR extraction failed"
            return error_response(request, 422, f"{kind}: {exc}", "EXTRACTION_FAILED")
        finally:
            async with COUNTERS_LOCK:
                ACTIVE_JOBS -= 1
            tmp_path.unlink(missing_ok=True)


@app.get("/api/v1/stats", dependencies=[Depends(require_api_key)])
async def stats() -> dict[str, Any]:
    used, limit = _container_memory()
    counters = await _counter_snapshot()
    return {
        "uptime_seconds": int(time.time() - START_TIME),
        "memory": {
            "container_used_mb": _round1(_mb(used)),
            "container_used_gb": _round2(_mb(used) / 1024),
            "container_limit_mb": _round1(_mb(limit)),
            "python_process_rss_mb": _round1(_mb(_process_rss())),
        },
        "cpu_cores": os.cpu_count() or 1,
        "ocr_queue": {
            "max_concurrency": ocr_concurrency(),
            "active_jobs": counters["active"],
            "waiting_jobs": counters["waiting"],
        },
        "totals": {
            "processed": counters["processed"],
            "failed": counters["failed"],
            "bytes_in": counters["bytes"],
            "megabytes_in": _round2(_mb(counters["bytes"])),
        },
    }


@app.get("/api/v1/bills", dependencies=[Depends(require_api_key)])
async def list_bills(request: Request) -> Response:
    try:
        bills = _store().list()
        return JSONResponse({"bills": bills, "count": len(bills)})
    except Exception:
        return error_response(request, 500, "failed to read bills", "STORE_FAILED")


@app.post("/api/v1/bills", dependencies=[Depends(require_api_key)])
async def create_bill(request: Request) -> Response:
    try:
        body = await request.json()
    except Exception:
        return error_response(request, 400, "invalid JSON body", "BAD_REQUEST")

    file_name = str(body.get("file_name") or "")
    purpose = str(body.get("purpose") or "")
    fields = body.get("fields") if isinstance(body.get("fields"), dict) else {}
    pages_data = body.get("pages_data") if isinstance(body.get("pages_data"), list) else []

    try:
        if pages_data:
            created = []
            for page in pages_data:
                if not isinstance(page, dict) or page.get("error") or not isinstance(page.get("fields"), dict) or not page["fields"]:
                    continue
                bill = bill_from_fields(file_name, purpose, int(page.get("page") or 0), page["fields"])
                _store().add(bill)
                created.append(bill)
            if created:
                return JSONResponse(status_code=201, content={"bills": created, "count": len(created)})

        bill = bill_from_fields(file_name, purpose, 0, fields)
        _store().add(bill)
        return JSONResponse(status_code=201, content=bill)
    except Exception:
        return error_response(request, 500, "failed to save bill", "STORE_FAILED")


@app.delete("/api/v1/bills/{bill_id}", dependencies=[Depends(require_api_key)])
async def delete_bill(request: Request, bill_id: str) -> Response:
    try:
        found = _store().delete(bill_id)
    except Exception:
        return error_response(request, 500, "failed to delete bill", "STORE_FAILED")
    if not found:
        return error_response(request, 404, "bill not found", "NOT_FOUND")
    return Response(status_code=204)


def _store() -> BillStore:
    if STORE is None:
        raise RuntimeError("store has not been initialized")
    return STORE


def _save_extracted_bills(
    file_name: str,
    purpose: str,
    fields: dict[str, Any],
    pages_data: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    saved: list[dict[str, Any]] = []
    if pages_data:
        for page in pages_data:
            if not isinstance(page, dict) or page.get("error"):
                continue
            page_fields = page.get("fields")
            if not isinstance(page_fields, dict):
                continue
            bill = bill_from_fields(file_name, purpose, int(page.get("page") or 0), page_fields)
            _store().add(bill)
            saved.append(bill)
        return saved

    bill = bill_from_fields(file_name, purpose, 0, fields if isinstance(fields, dict) else {})
    _store().add(bill)
    saved.append(bill)
    return saved


async def _counter_snapshot() -> dict[str, int]:
    async with COUNTERS_LOCK:
        return {
            "active": ACTIVE_JOBS,
            "waiting": WAITING_JOBS,
            "processed": TOTAL_PROCESSED,
            "failed": TOTAL_FAILED,
            "bytes": TOTAL_BYTES,
        }


def _container_memory() -> tuple[int, int]:
    used = _read_int("/sys/fs/cgroup/memory.current")
    limit = _read_int("/sys/fs/cgroup/memory.max")
    if used:
        return used, limit
    return _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes"), _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")


def _read_int(path: str) -> int:
    try:
        value = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return 0
    if value == "max":
        return 0
    try:
        return int(value)
    except ValueError:
        return 0


def _process_rss() -> int:
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss * 1024
    except Exception:
        return 0


def _mb(value: int) -> float:
    return value / (1 << 20)


def _round1(value: float) -> float:
    return round(value, 1)


def _round2(value: float) -> float:
    return round(value, 2)


def _now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8080")))
