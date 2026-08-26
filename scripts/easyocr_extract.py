#!/usr/bin/env python3
"""
Smart OCR pipeline:
  1. Auto-crop -> deskew -> upscale.
  2. PRIMARY: PaddleOCR (PP-OCRv5 mobile det + ta rec) reads the whole
     image — near-perfect English/numbers and the best text detection.
     FALLBACK: EasyOCR (English) when Paddle is unavailable or fails.
  3. Blocks the primary engine could NOT read confidently are usually
     Tamil script. Only those regions are re-OCRed with Tesseract Tamil,
     word-confidence gated via TSV, and merged back at their original
     vertical position.
  4. QR codes / barcodes decoded via pyzbar + OpenCV.
  No full-image Tamil pass: English-only documents produce zero Tamil.
"""
import os
import sys
import time
import tempfile
import threading
import warnings
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor

os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

stderr_fd = os.dup(2)
devnull = os.open(os.devnull, os.O_WRONLY)
os.dup2(devnull, 2)

import json
import re
import cv2
import numpy as np
from tamil_lexicon import clean_tamil, normalize_mixed_text

os.dup2(stderr_fd, 2)
os.close(devnull)
os.close(stderr_fd)

EN_READER = None
PADDLE = None

LOW_CONF = 0.2          # below this an EasyOCR block is treated as non-Latin script
PADDLE_LOW = 0.75       # below this a Paddle block is a Tamil-script candidate
TAM_WORD_FLOOR = 10.0   # Tesseract word confidence floor inside a Tamil region
MAX_TAMIL_REGIONS = 16  # cap re-OCR work per image


def _env_int(name, default):
    try:
        value = int(os.getenv(name, str(default)))
        return value if value > 0 else default
    except ValueError:
        return default


def _env_float(name, default):
    try:
        value = float(os.getenv(name, str(default)))
        return value if value > 0 else default
    except ValueError:
        return default


OCR_MAX_SIDE = _env_int("OCR_MAX_SIDE", 2000)          # working resolution cap for OCR
TAMIL_GATE_CHARS = _env_int("OCR_TAMIL_GATE_CHARS", 8) # >= this many Tamil chars => run Tamil pass
TAMIL_GATE_RATIO = _env_float("OCR_TAMIL_GATE_RATIO", 0.02)  # or >= this Tamil/alpha ratio
TAMIL_BUDGET_S = _env_float("OCR_TAMIL_BUDGET_S", 8.0) # wall budget for the Tamil re-OCR phase
TAMIL_WORKERS = _env_int("OCR_TAMIL_WORKERS", 6)       # concurrent Tesseract strip processes
QR_BUDGET_S = _env_float("OCR_QR_BUDGET_S", 5.0)       # wall budget for the QR/barcode sweep
FORCE_TAMIL = os.getenv("OCR_FORCE_TAMIL", "") == "1"  # bypass the Tamil gate


def get_en_reader():
    global EN_READER
    if EN_READER is None:
        # lazy: EasyOCR is only the fallback engine and its torch import is
        # slow — keep worker startup on the Paddle-only fast path
        import easyocr
        EN_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return EN_READER


def get_paddle():
    global PADDLE
    if PADDLE is None:
        from paddleocr import PaddleOCR
        kwargs = dict(
            lang="ta",
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name=os.getenv(
                "OCR_REC_MODEL", "ta_PP-OCRv5_mobile_rec"),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            # oneDNN (mkldnn) is ~4x faster on dense documents. It needs
            # paddlepaddle 3.0.x (pinned in requirements.txt) — the 3.3 PIR
            # executor crashes with it. OCR_ENABLE_MKLDNN=0 disables if a
            # CPU misbehaves.
            enable_mkldnn=os.getenv("OCR_ENABLE_MKLDNN", "1") != "0",
        )
        # NOTE: PaddleOCR 3.x has no cpu_threads arg — native thread count
        # comes from OMP_NUM_THREADS, set per worker in app/worker_pool.py.
        # Batching the rec crops is the win on dense pages (~40 text lines).
        kwargs["text_recognition_batch_size"] = _env_int("OCR_REC_BATCH", 16)
        # detection input size drives how many line crops the recogniser
        # must run — the dominant cost on dense pages. Lower it on small
        # CPUs; 0 keeps the model default.
        det_side = _env_int("OCR_DET_SIDE", 0)
        if det_side:
            kwargs["text_det_limit_side_len"] = det_side
            kwargs["text_det_limit_type"] = os.getenv("OCR_DET_LIMIT_TYPE", "max")
        try:
            PADDLE = PaddleOCR(**kwargs)
        except TypeError:
            kwargs.pop("text_recognition_batch_size", None)
            PADDLE = PaddleOCR(**kwargs)
    return PADDLE


def ocr_paddle(img):
    """Run PaddleOCR, return EasyOCR-style blocks [(bbox 4pts, text, conf)]."""
    results = get_paddle().predict(img)
    out = []
    for res in results:
        for poly, text, score in zip(res["rec_polys"], res["rec_texts"],
                                     res["rec_scores"]):
            t = text.strip()
            if not t:
                continue
            pts = [[float(p[0]), float(p[1])] for p in poly]
            out.append((pts, t, float(score)))
    return out


def partition_paddle(results):
    """Split Paddle blocks into confident text vs Tamil-script candidates.
    Low-score digit-heavy blocks stay as text only when the score is not
    rock-bottom — degraded Tamil often reads as digit soup at ~0.4."""
    good, low = [], []
    for bbox, text, conf in results:
        letters = sum(1 for c in text if c.isalpha())
        digits = sum(1 for c in text if c.isdigit())
        if sum(1 for c in text if c in "+-=") >= 3:
            continue  # symbol soup from table grid lines
        if conf >= PADDLE_LOW or (conf >= 0.6 and digits > letters):
            cleaned = normalize_mixed_text(text, keep_only_ocr_chars=True)
            if cleaned:
                good.append((bbox, cleaned, conf))
        else:
            low.append((bbox, text, conf))
    return good, low


def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img.copy()


def auto_crop(img, padding=20):
    gray = to_gray(img)
    img_h, img_w = img.shape[:2]
    img_area = img_w * img_h

    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 20))
    dilated = cv2.dilate(edges, kernel, iterations=3)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img

    big = [c for c in contours if cv2.contourArea(c) > img_area * 0.02]
    if not big:
        return img

    x, y, w, h = cv2.boundingRect(np.vstack(big))
    if (w * h) / img_area > 0.85:
        return img

    x, y = max(0, x - padding), max(0, y - padding)
    w = min(img_w - x, w + 2 * padding)
    h = min(img_h - y, h + 2 * padding)
    cropped = img[y:y+h, x:x+w]
    return cropped if cropped.shape[0] >= 50 and cropped.shape[1] >= 50 else img


def preprocess_standard(img):
    gray = to_gray(img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    denoised = cv2.fastNlMeansDenoising(enhanced, h=10)
    return cv2.addWeighted(denoised, 1.5, cv2.GaussianBlur(denoised, (0, 0), 3), -0.5, 0)


def preprocess_sunlight(img):
    gray = to_gray(img)
    bg = cv2.medianBlur(gray, 51)
    normalized = cv2.divide(gray, bg, scale=255)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(normalized)


def preprocess_low_contrast(img):
    gray = to_gray(img)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(4, 4))
    enhanced = clahe.apply(gray)
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))


def preprocess_adaptive(img):
    gray = to_gray(img)
    denoised = cv2.fastNlMeansDenoising(gray, h=12)
    return cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
    )


def analyze_image(img):
    gray = to_gray(img)
    mean_brightness = np.mean(gray)
    std_brightness = np.std(gray)
    h, w = gray.shape
    brightness_diff = abs(
        float(np.mean(gray[:h // 3, :])) - float(np.mean(gray[2 * h // 3:, :]))
    )
    if brightness_diff > 40:
        return "sunlight"
    if std_brightness < 35:
        return "low_contrast"
    if mean_brightness < 100 or mean_brightness > 200:
        return "adaptive"
    return "standard"


def deskew(img):
    gray = to_gray(img)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)
    if lines is None:
        return img
    angles = []
    for line in lines:
        pts = line.flatten()
        if len(pts) >= 4:
            angle = np.degrees(np.arctan2(pts[3] - pts[1], pts[2] - pts[0]))
            if abs(angle) < 15:
                angles.append(angle)
    if not angles:
        return img
    median_angle = float(np.median(angles))
    if abs(median_angle) < 0.5:
        return img
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), median_angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def upscale(img, min_height=1500):
    h, w = img.shape[:2]
    if h < min_height:
        scale = min_height / h
        img = cv2.resize(img, (int(w * scale), min_height), interpolation=cv2.INTER_CUBIC)
    return img


def assemble_lines(blocks):
    """Group EasyOCR blocks into visual lines: sort left-to-right within a
    line and turn horizontal gaps into spacing so columns stay aligned.
    Returns [(y_center, line_text)]."""
    items = []
    for bbox, text, _conf in blocks:
        t = text.strip()
        if not t:
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        items.append((min(xs), max(xs), (min(ys) + max(ys)) / 2, max(ys) - min(ys), t))
    if not items:
        return []

    heights = [it[3] for it in items if it[3] > 0]
    line_h = float(np.median(heights)) if heights else 20.0
    threshold = max(line_h * 0.6, 10)

    items.sort(key=lambda it: it[2])
    lines = []
    cur = [items[0]]
    cur_y = items[0][2]
    for it in items[1:]:
        if abs(it[2] - cur_y) > threshold:
            lines.append(cur)
            cur = []
        cur.append(it)
        cur_y = sum(w[2] for w in cur) / len(cur)
    if cur:
        lines.append(cur)

    out = []
    for ln in lines:
        ln.sort(key=lambda it: it[0])
        total_chars = sum(len(it[4]) for it in ln) or 1
        total_w = sum(it[1] - it[0] for it in ln) or 1.0
        char_w = max(total_w / total_chars, 1.0)
        parts = [ln[0][4]]
        prev_right = ln[0][1]
        for it in ln[1:]:
            gap = it[0] - prev_right
            n_spaces = 1
            if gap > char_w * 2:
                n_spaces = min(int(round(gap / char_w)), 12)
            parts.append(" " * n_spaces + it[4])
            prev_right = max(prev_right, it[1])
        y = sum(it[2] for it in ln) / len(ln)
        out.append((y, "".join(parts)))
    return out


def ocr_english(img, reader):
    """Returns (good blocks, low-conf blocks, confidence %)."""
    results = reader.readtext(img, detail=1, paragraph=False, width_ths=0.7)
    if not results:
        return [], [], 0.0

    normalized = []
    for bbox, text, conf in results:
        cleaned = normalize_mixed_text(text).strip()
        if cleaned:
            normalized.append((bbox, cleaned, conf))
    results = normalized
    if not results:
        return [], [], 0.0

    good = [r for r in results if r[2] >= LOW_CONF]
    low = [r for r in results if r[2] < LOW_CONF]
    if not good:
        good, low = results, []

    conf = (sum(c for _, _, c in good) / len(good)) * 100
    return good, low, conf


def tesseract_words(img, lang, psm, timeout=8):
    """Run Tesseract with TSV output, return [(confidence, word)]."""
    # unique temp file per call — strips are OCRed concurrently
    fd, tmp = tempfile.mkstemp(suffix=".png", prefix="_tam_region_")
    os.close(fd)
    try:
        cv2.imwrite(tmp, img)
        result = subprocess.run(
            ["tesseract", tmp, "stdout", "-l", lang,
             "--psm", psm, "--oem", "3", "tsv"],
            capture_output=True, text=True, timeout=timeout,
            # strips run 4-way parallel; without this each Tesseract spawns
            # its own OMP thread team and they thrash the cores
            env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        )
    except Exception:
        return []
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    words = []
    for row in result.stdout.splitlines()[1:]:
        cols = row.split("\t")
        if len(cols) != 12:
            continue
        try:
            conf = float(cols[10])
        except ValueError:
            continue
        text = cols[11].strip()
        if conf < 0 or not text:
            continue
        words.append((conf, text))
    return words


def read_tamil_strip(strip, psm="7"):
    """OCR one text strip with Tesseract Tamil.
    The strip is pre-qualified (EasyOCR failed on it), so the word floor is
    low. Returns (text, tamil_char_count, max_word_conf, min_chars) where
    min_chars is the density requirement for this strip's width — acceptance
    is decided by the caller via tamil_accept()."""
    h, w = strip.shape[:2]
    if h < 8 or w < 20:
        return "", 0, 0.0, 99.0

    target_h = 140
    scale = target_h / h
    resized = cv2.resize(strip, (max(int(w * scale), 30), target_h),
                         interpolation=cv2.INTER_CUBIC)

    # bilateral is an order of magnitude cheaper than fastNlMeansDenoising
    # and preserves glyph edges just as well for Otsu binarization
    denoised = cv2.bilateralFilter(resized, 5, 50, 50)
    _, otsu = cv2.threshold(denoised, 0, 255,
                            cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(resized)

    best, best_tc, best_maxconf = "", 0, 0.0
    for variant in (otsu, clahe):
        kept = []
        for conf, word in tesseract_words(variant, "tam", psm):
            if conf < TAM_WORD_FLOOR:
                continue
            cleaned = clean_tamil(word)
            if cleaned:
                kept.append((conf, cleaned))
        if not kept:
            continue
        text = " ".join(t for _, t in kept)
        tc = sum(1 for ch in text if 0x0B80 <= ord(ch) <= 0x0BFF)
        if tc > best_tc:
            best, best_tc = text, tc
            best_maxconf = max(c for c, _ in kept)
        if best_tc >= 10:
            break

    # density: a real Tamil read yields characters roughly proportional to
    # strip width; sparse output means wrong script (Hindi/logo) or noise
    expected_chars = resized.shape[1] / 30.0
    min_chars = max(4.0, expected_chars * 0.5)
    return best, best_tc, best_maxconf, min_chars


def tamil_accept(tc, maxconf, min_chars):
    return tc >= min_chars and (tc >= 6 or maxconf >= 30)


def ocr_tamil_regions(gray, low_blocks):
    """Re-OCR regions EasyOCR failed on (likely Tamil script).
    Strong Tamil reads are always kept. If a document proves Tamil-rich
    (2+ strong regions), weaker reads are included too so fine print is
    not silently dropped. Returns (tamil_lines [(y, text)], leftover_blocks)
    where leftovers are low-conf blocks no Tamil output covered."""
    if not low_blocks:
        return [], []

    boxes = []
    for block in low_blocks:
        bbox, _text, _conf = block
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        if y2 - y1 < 8 or x2 - x1 < 15:
            continue
        boxes.append((x1, x2, y1, y2, block))
    if not boxes:
        return [], []

    box_heights = [b[3] - b[2] for b in boxes]
    med_h = float(np.median(box_heights)) if box_heights else 50.0

    # merge boxes on the same visual row into one strip; compare against the
    # row's average center (not its growing bbox) so rows don't chain-merge
    boxes.sort(key=lambda b: (b[2] + b[3]) / 2)
    rows = []       # merged bboxes
    row_cys = []    # running average center per row
    row_members = []
    for b in boxes:
        cy = (b[2] + b[3]) / 2
        if rows and abs(cy - row_cys[-1]) < med_h * 0.6:
            last = rows[-1]
            rows[-1] = (min(last[0], b[0]), max(last[1], b[1]),
                        min(last[2], b[2]), max(last[3], b[3]))
            n = len(row_members[-1]) + 1
            row_cys[-1] += (cy - row_cys[-1]) / n
            row_members[-1].append(b[4])
        else:
            rows.append(b[:4])
            row_cys.append(cy)
            row_members.append([b[4]])

    img_h, img_w = gray.shape[:2]
    tasks = []
    for (x1, x2, y1, y2), members in zip(rows[:MAX_TAMIL_REGIONS],
                                         row_members[:MAX_TAMIL_REGIONS]):
        pad = int((y2 - y1) * 0.35) + 2
        cx1, cx2 = max(0, int(x1) - pad), min(img_w, int(x2) + pad)
        cy1, cy2 = max(0, int(y1) - pad), min(img_h, int(y2) + pad)
        strip = gray[cy1:cy2, cx1:cx2]
        psm = "6" if (y2 - y1) > med_h * 1.5 else "7"
        tasks.append(((y1 + y2) / 2.0, strip, psm, members))

    # strips are independent Tesseract subprocesses — run them in parallel
    # under a wall-clock budget; strips missing the deadline count as empty
    # reads and their blocks flow into leftovers, same as a weak read
    deadline = time.monotonic() + TAMIL_BUDGET_S
    candidates = []
    pool = ThreadPoolExecutor(max_workers=TAMIL_WORKERS)
    futures = [pool.submit(read_tamil_strip, strip, psm)
               for _, strip, psm, _ in tasks]
    for (y, _strip, _psm, members), fut in zip(tasks, futures):
        remaining = deadline - time.monotonic()
        try:
            text, tc, maxconf, min_chars = fut.result(
                timeout=max(remaining, 0.05))
        except Exception:
            fut.cancel()
            text, tc, maxconf, min_chars = "", 0, 0.0, 99.0
        strong = bool(text) and tamil_accept(tc, maxconf, min_chars)
        candidates.append((y, text, tc, strong, members))
    # don't wait for stragglers past the budget — each is bounded by the
    # Tesseract timeout anyway and finishes quietly in the background
    pool.shutdown(wait=False, cancel_futures=True)

    out = []
    covered = set()
    for y, text, tc, strong, members in candidates:
        if strong:
            out.append((y, text))
            covered.update(id(m) for m in members)

    leftovers = [b[4] for b in boxes if id(b[4]) not in covered]
    return out, leftovers


def detect_codes(img, deadline=None):
    """Decode QR codes and 1D barcodes. pyzbar handles both; small/degraded
    codes get extra chances: multi-scale upscaling, threshold variants, and
    an OpenCV locate-then-zoom pass on the QR region. A wall-clock deadline
    bounds the sweep (the first attempt always runs)."""
    found = []
    try:
        from pyzbar import pyzbar
    except Exception:
        pyzbar = None

    gray = to_gray(img)
    h, w = gray.shape[:2]

    def out_of_time():
        return deadline is not None and time.monotonic() > deadline

    def variants_for(g):
        out = [g]
        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out.append(otsu)
        # halftone prints: blur fuses the dot-screen into solid modules
        blurred = cv2.GaussianBlur(g, (0, 0), 1.5)
        _, blur_otsu = cv2.threshold(blurred, 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        out.append(blur_otsu)
        out.append(cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY, 31, 7))
        return out

    def try_pyzbar(image):
        if pyzbar is None:
            return []
        res = []
        try:
            for r in pyzbar.decode(image):
                data = r.data.decode("utf-8", errors="replace").strip()
                if data:
                    res.append({"type": r.type, "data": data})
        except Exception:
            pass
        return res

    # small photos hide small codes: retry at 2x/3x. Large close-up photos of
    # printed codes need DOWNSCALING (INTER_AREA) so halftone dots fuse into
    # solid modules — probe the cheap downscales first, full-res later.
    if max(h, w) < 1600:
        scales = [1.0, 2.0, 3.0]
    else:
        scales = [0.6, 0.4, 1.0, 0.28, 1.5]
    first_attempt = True
    for s in scales:
        if not first_attempt and out_of_time():
            break
        if s == 1.0:
            g = gray
        elif s < 1.0:
            g = cv2.resize(gray, (max(int(w * s), 50), max(int(h * s), 50)),
                           interpolation=cv2.INTER_AREA)
        else:
            g = cv2.resize(gray, (int(w * s), int(h * s)),
                           interpolation=cv2.INTER_CUBIC)
        for v in variants_for(g):
            found.extend(try_pyzbar(v))
            first_attempt = False
            if not found and out_of_time():
                break
        if found:
            break

    if not any(c["type"] == "QRCODE" for c in found):
        try:
            detector = cv2.QRCodeDetector()
            # locate on a bounded-size image (fast); zoom crops come from the
            # full-res gray so degraded codes keep their pixels for decoding
            if max(h, w) > 1600:
                ls = 1600.0 / max(h, w)
                locate_g = cv2.resize(gray, (max(int(w * ls), 50), max(int(h * ls), 50)),
                                      interpolation=cv2.INTER_AREA)
            else:
                ls = 1.0
                locate_g = gray
            ok, texts, points, _ = detector.detectAndDecodeMulti(locate_g)
            if ok:
                for t in texts:
                    if t and t.strip():
                        found.append({"type": "QRCODE", "data": t.strip()})
            # decode failed but the QR was LOCATED: zoom into the region
            if not any(c["type"] == "QRCODE" for c in found) and points is not None:
                for quad in points:
                    if out_of_time() and found:
                        break
                    x1, y1 = quad.min(axis=0) / ls
                    x2, y2 = quad.max(axis=0) / ls
                    side = max(x2 - x1, y2 - y1)
                    pad = int(side * 0.15) + 4
                    crop = gray[max(0, int(y1) - pad):min(h, int(y2) + pad),
                                max(0, int(x1) - pad):min(w, int(x2) + pad)]
                    if crop.size == 0:
                        continue
                    # zoom, but never blow the crop past ~2400px a side
                    f = min(4.0, 2400.0 / max(crop.shape[0], crop.shape[1]))
                    if f > 1.1:
                        big = cv2.resize(crop, None, fx=f, fy=f,
                                         interpolation=cv2.INTER_CUBIC)
                    else:
                        big = crop
                    for v in variants_for(big):
                        found.extend(try_pyzbar(v))
                    if not found:
                        t2, _, _ = detector.detectAndDecode(big)
                        if t2 and t2.strip():
                            found.append({"type": "QRCODE", "data": t2.strip()})
        except Exception:
            pass

    seen, out = set(), []
    for c in found:
        if c["data"] not in seen:
            seen.add(c["data"])
            out.append(c)
    return out


def total_text_len(blocks):
    return sum(len(t.strip()) for _, t, _ in blocks)


# ---------------------------------------------------------------------------
# Structured field extraction: one common key-value schema for every document
# (tickets, tokens, bills, receipts). Pure label-matching rules — no AI cost.
# Missing values stay null so consumers always get the same shape.
# ---------------------------------------------------------------------------

MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
          "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}


def _norm_date(d, m, y):
    y = int(y)
    if y < 100:
        y += 2000
    try:
        d, m = int(d), int(m)
        if not (1 <= d <= 31 and 1 <= m <= 12):
            return None
        return f"{d:02d}-{m:02d}-{y:04d}"
    except ValueError:
        return None


def _to_amount(s):
    try:
        v = round(float(s.replace(",", "")), 2)
        return v if 0 < v < 10_000_000 else None
    except ValueError:
        return None


def _search(patterns, text, flags=re.I):
    for pat in patterns:
        m = re.search(pat, text, flags)
        if m:
            return m
    return None


def classify_doc(text):
    tl = text.lower()
    # ride first: pickup addresses often contain the word "hotel"
    if "ride" in tl and any(k in tl for k in ("ride charge", "ride id", "total fare")):
        return "ride_receipt"
    if any(k in tl for k in ("check-in", "check in dt", "room rent", "guest name", "hotels")):
        return "hotel_bill"
    if any(k in tl for k in ("parking", "cycle stand", "out token")):
        return "parking_token"
    if "metro" in tl:
        return "metro_ticket"
    if any(k in tl for k in ("irctc", "pnr", "railway", "uts", "happy journey", "train")):
        return "train_ticket"
    if any(k in tl for k in ("bus", "depot", "conductor")) or "போக்குவரத்து" in text:
        return "bus_ticket"
    return "unknown"


def find_title(lines):
    # Tamil documents: join the run of Tamil header lines near the top
    tamil_run = []
    for line in lines[:8]:
        tc = sum(1 for c in line if 0x0B80 <= ord(c) <= 0x0BFF)
        if tc >= 3 and tc >= len(line.replace(" ", "")) * 0.5:
            tamil_run.append(line)
        elif tamil_run:
            break
    if tamil_run and len(" ".join(tamil_run)) >= 12:
        return " ".join(tamil_run)

    best, best_alpha = None, 0
    for line in lines[:6]:
        letters = [c for c in line if c.isalpha()]
        alpha = len(letters)
        if alpha >= 4 and alpha >= len(line.replace(" ", "")) * 0.6:
            # an ALL-CAPS line is a printed header — take it immediately
            if alpha >= 8 and sum(1 for c in letters if c.isupper()) >= alpha * 0.8:
                return line
            # otherwise headers come first: later lines must be clearly longer
            if best is None or alpha > best_alpha * 1.3:
                best, best_alpha = line, alpha
    return best


TOTAL_LABELS = (r"bill\s*amount", r"total\s*amount", r"total\s*fare",
                r"to\s*pay", r"ticket\s*fare", r"grand\s*total", r"net\s*payable")


def _last_decimal(line):
    for n in reversed(re.findall(r"(\d[\d,]*\.\d{1,2})\b", line)):
        v = _to_amount(n)
        if v is not None:
            return v
    return None


def find_amount(text, lines):
    # 1) a total label with its value on the SAME line
    for pat in TOTAL_LABELS:
        m = re.search(pat + r"[^\d\n]{0,40}?([\d,]+(?:\.\d{1,2})?)", text, re.I)
        if m:
            v = _to_amount(m.group(1))
            if v is not None:
                return v
    # 2) receipts often print a label row and a value row: pair a total label
    #    with the last decimal on the next (or previous) line
    for pat in TOTAL_LABELS:
        for i, line in enumerate(lines):
            if re.search(pat, line, re.I):
                for j in (i + 1, i - 1):
                    if 0 <= j < len(lines):
                        v = _last_decimal(lines[j])
                        if v is not None:
                            return v
    # 3) other labeled charges on the same line
    m = _search([r"(?:charge\s*(?:rs)?\.?|amount|fare)"
                 r"[^\d\n]{0,15}([\d,]+(?:\.\d{1,2})?)"], text)
    if m:
        v = _to_amount(m.group(1))
        if v is not None:
            return v
    # 4) any currency-marked value (max wins). \brs\b so "Hrs" never matches;
    #    [^\S\n] so a value is never grabbed from the next line. Degraded ரூ
    #    prints (ஒூு. etc.) match as tamil-run + dot; a trailing /- is a
    #    strong receipt-amount marker on its own.
    raw = []
    raw += re.findall(r"(?:\brs\b\.?[^\S\n]*[:\-]?|₹)[^\S\n]*([\d,]+(?:\.\d{1,2})?)", text, re.I)
    raw += re.findall(r"[஀-௿]{1,4}\.[^\S\n]*([\d,]+(?:\.\d{1,2})?)\s*/-", text)
    raw += re.findall(r"([\d,]+(?:\.\d{1,2})?)\s*/-", text)
    vals = [v for v in (_to_amount(x) for x in raw) if v is not None]
    if vals:
        return max(vals)
    # 5) bare x.xx alone on a line
    vals = [_to_amount(x) for x in re.findall(r"^\s*([\d,]{1,7}\.\d{2})\s*$", text, re.M)]
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def find_bill_no(text, lines):
    # labeled ids stay on the same line; a valid id always carries digits
    m = _search([
        r"pnr\s*(?:no)?\.?[^\S\n]*:?[^\S\n]*([A-Z0-9]{6,12})",
        r"(?:bill|token|ticket)[^\S\n]*(?:no|number|id|#)[^\S\n]*\.?:?#?[^\S\n]*([A-Z0-9\-/]{3,20})",
        r"\btoken[^\S\n]*#[^\S\n]*:?[^\S\n]*(\d{4,})",
    ], text)
    if m and any(c.isdigit() for c in m.group(1)):
        return m.group(1).strip(".:#")
    for line in lines[:3]:
        m = re.fullmatch(r"(\d{5,8})", line.strip())
        if m:
            return m.group(1)
    # a lone 4-7 digit number on its own line is usually the serial
    # (tolerate one stray OCR letter from borders, e.g. "I  5991...")
    for line in lines[:8]:
        cleaned = re.sub(r"[^0-9A-Za-z஀-௿]", "", line)
        m = re.fullmatch(r"[A-Za-z]?(\d{4,7})[A-Za-z]?", cleaned)
        if m:
            return m.group(1)
    m = re.search(r"\b([A-Z]{2,4}\d{7,12})\b", text)
    if m:
        return m.group(1)
    # last resort: a mixed alnum id like 9B4053BB48
    for tok in re.findall(r"\b[A-Z0-9]{8,14}\b", text):
        digits = sum(1 for c in tok if c.isdigit())
        letters = sum(1 for c in tok if c.isalpha())
        if digits >= 4 and letters >= 2:
            return tok
    return None


def find_ref_no(text):
    # a real reference always carries at least two digits — this rejects
    # column headers ("Reference Particulars") and OCR word fragments
    for pat in (
        r"reference[^\S\n]*\.?:?[^\S\n]*([A-Z0-9]{5,})",
        r"transaction[^\S\n]*id[^\S\n]*:?[^\S\n]*(\d{6,})",
        r"invoice[^\S\n]*number[^\S\n]*:?[^\S\n]*([A-Z0-9]{6,})",
        r"ride[^\S\n]*id[^\S\n]*#?[^\S\n]*([0-9][0-9 ]{5,})",
        r"\buts[^\S\n]*:?[^\S\n]*([A-Z0-9]{6,})",
        r"\bgr[^\S\n]*#[^\S\n]*:?[^\S\n]*(\d{3,})",
        r"\bref[^\S\n]*(?:no)?\.?:?[^\S\n]*([A-Z0-9]{4,})",
    ):
        m = re.search(pat, text, re.I)
        if m:
            val = re.sub(r"\s+", "", m.group(1))
            if sum(1 for c in val if c.isdigit()) >= 2:
                return val
    return None


def find_route(text):
    frm = to = None
    m = re.search(r"^from\s*[:\-]\s*(.{3,40})$", text, re.I | re.M)
    if m and sum(1 for c in m.group(1) if c.isalpha()) >= 3:
        frm = m.group(1).strip()
    m = re.search(r"^to\s*[:\-]\s*(.{3,40})$", text, re.I | re.M)
    if m and sum(1 for c in m.group(1) if c.isalpha()) >= 3:
        to = m.group(1).strip()
    if not (frm and to):
        m = re.search(r"([A-Z][A-Za-z .\-]{2,30}?)\s+To\s+([A-Z][A-Za-z .\-]{2,30})", text)
        if m:
            frm = frm or m.group(1).strip()
            to = to or m.group(2).strip()
    return frm, to


def extract_fields(text):
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    f = {k: None for k in (
        "doc_type", "title", "bill_no", "date", "time", "in_time", "out_time",
        "amount", "currency", "qty", "ref_no", "from", "to", "name",
        "vehicle_no", "pay_mode", "content")}
    if not lines:
        f["doc_type"] = "unknown"
        return f

    f["doc_type"] = classify_doc(text)
    f["title"] = find_title(lines)
    f["bill_no"] = find_bill_no(text, lines)
    f["ref_no"] = find_ref_no(text)

    for m in re.finditer(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})\b", text):
        d = _norm_date(m.group(1), m.group(2), m.group(3))
        if d and 2015 <= int(d[-4:]) <= 2035:  # sane receipt years only
            f["date"] = d
            break
    if not f["date"]:
        m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?[ -]([A-Za-z]{3,9})[ -](\d{4})\b", text)
        if m and m.group(2)[:3].lower() in MONTHS:
            f["date"] = _norm_date(m.group(1), MONTHS[m.group(2)[:3].lower()], m.group(3))

    m = re.search(r"\b(\d{1,2}:\d{2}(?::\d{2})?)\b", text)
    if m:
        f["time"] = m.group(1)

    m = _search([r"(?:in\s*time|check-?\s*in[^0-9]{0,12})[:\s]*([\d/\-. ]+ ?\d{1,2}:\d{2}(?::\d{2})?)"], text)
    if m:
        f["in_time"] = m.group(1).strip()
    m = _search([r"(?:out\s*t[i1]me|check-?\s*out[^0-9]{0,12})[:\s]*([\d/\-. ]+ ?\d{1,2}:\d{2}(?::\d{2})?)"], text)
    if m:
        f["out_time"] = m.group(1).strip()

    f["amount"] = find_amount(text, lines)
    if f["amount"] is not None:
        f["currency"] = "INR"

    m = re.search(r"adult\s*:?\s*(\d+)", text, re.I)
    if m:
        qty = int(m.group(1))
        m2 = re.search(r"child\s*:?\s*(\d+)", text, re.I)
        f["qty"] = qty + (int(m2.group(1)) if m2 else 0)
    else:
        m = re.search(r"\(?S?\)?[.:]?\s*(\d+)\s*[x×*]\s*[\d.]+\s*=", text, re.I)
        if m:
            f["qty"] = int(m.group(1))

    f["from"], f["to"] = find_route(text)

    m = _search([r"guest\s*name\s*:?\s*(.{3,40})$", r"you rated\s+([A-Z][A-Za-z .]{2,30})"], text)
    if m:
        f["name"] = m.group(1).strip()

    m = re.search(r"\bTN\s?\d{1,2}\s?[A-Z]{0,3}\s?\d{3,4}\b", text)
    if m:
        f["vehicle_no"] = re.sub(r"\s+", "", m.group(0))
    else:
        m = re.search(r"vehicle\s*#?\s*:?\s*([A-Za-z0-9]{3,12})", text, re.I)
        if m:
            f["vehicle_no"] = m.group(1)

    KNOWN_MODES = {"CASH", "UPI", "CARD", "CREDIT", "DEBIT", "ONLINE", "NEFT", "CHEQUE"}
    m = re.search(r"pay\s*mode\s*:?\s*(\w+)", text, re.I)
    if m and m.group(1).upper() in KNOWN_MODES:
        f["pay_mode"] = m.group(1).upper()
    else:
        m = re.search(r"\b(CASH|UPI)\b", text)
        if m:
            f["pay_mode"] = m.group(1)

    if f["from"] and f["to"]:
        f["content"] = f"{f['from']} → {f['to']}"
    else:
        m = re.search(r"^type\s*:?\s*([A-Za-z ]{3,30})$", text, re.I | re.M)
        if m:
            f["content"] = m.group(1).strip()

    return f


def arbitrate_gray_zone(gray, good_blocks):
    """Blocks EasyOCR read with borderline confidence (0.2-0.35) are often
    Tamil misread as English garbage. Give each a Tamil trial; a strong
    Tamil read replaces the garbage English. Trials are independent
    Tesseract subprocesses, so they run in parallel."""
    img_h, img_w = gray.shape[:2]
    keep, moved = [], []
    trials = []  # (block, y_center, strip)
    for block in good_blocks:
        bbox, text, conf = block
        if conf >= 0.35:
            keep.append(block)
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
        if y2 - y1 < 8 or x2 - x1 < 15:
            keep.append(block)
            continue
        pad = int((y2 - y1) * 0.35) + 2
        strip = gray[max(0, int(y1) - pad):min(img_h, int(y2) + pad),
                     max(0, int(x1) - pad):min(img_w, int(x2) + pad)]
        trials.append((block, (y1 + y2) / 2.0, strip))

    if trials:
        pool = ThreadPoolExecutor(max_workers=TAMIL_WORKERS)
        futures = [pool.submit(read_tamil_strip, strip, "7")
                   for _, _, strip in trials]
        for (block, y, _strip), fut in zip(trials, futures):
            try:
                tamil, tc, maxconf, min_chars = fut.result()
            except Exception:
                tamil, tc, maxconf, min_chars = "", 0, 0.0, 99.0
            if tc >= 5 and tamil_accept(tc, maxconf, min_chars):
                moved.append((y, tamil))
            else:
                keep.append(block)
        pool.shutdown(wait=False)
    return keep, moved


def looks_numeric(text):
    # real number cells OCR as pure digits/punctuation; Tamil misread as
    # English always carries stray letters, so any letter disqualifies
    if any(c.isalpha() for c in text):
        return False
    return sum(1 for c in text if c.isdigit()) >= 2


def cap_resolution(img, max_side=None):
    """Bound the working resolution for OCR. Paddle's detector downsizes
    internally anyway; INTER_AREA keeps text crisp while cutting the cost of
    everything that touches the pixels."""
    max_side = max_side or OCR_MAX_SIDE
    h, w = img.shape[:2]
    side = max(h, w)
    if side <= max_side:
        return img
    scale = max_side / side
    return cv2.resize(img, (max(int(w * scale), 1), max(int(h * scale), 1)),
                      interpolation=cv2.INTER_AREA)


def tamil_evidence(blocks):
    """(tamil_char_count, tamil/alpha ratio) across raw OCR blocks. The ta
    recognizer emits Tamil codepoints whenever Tamil script is present, so
    near-zero counts mean an English-only document."""
    tam = alpha = 0
    for _, text, _ in blocks:
        for c in text:
            if 0x0B80 <= ord(c) <= 0x0BFF:
                tam += 1
            elif c.isalpha():
                alpha += 1
    return tam, tam / max(tam + alpha, 1)


def extract(image_path):
    t_total = time.perf_counter()
    timings = {}

    t0 = time.perf_counter()
    img = cv2.imread(image_path)
    if img is None:
        return {"error": f"cannot read image: {image_path}"}
    timings["decode"] = round(time.perf_counter() - t0, 3)

    # QR decoding is native code (GIL released) — overlap it with OCR.
    # It gets the ORIGINAL image: small/degraded codes need every pixel.
    qr_out = {"codes": []}

    def _qr_worker():
        t_qr = time.perf_counter()
        try:
            qr_out["codes"] = detect_codes(
                img, deadline=time.monotonic() + QR_BUDGET_S)
        except Exception:
            qr_out["codes"] = []
        qr_out["seconds"] = round(time.perf_counter() - t_qr, 3)

    qr_thread = threading.Thread(target=_qr_worker, daemon=True)
    qr_thread.start()

    t0 = time.perf_counter()
    work = cap_resolution(img)
    timings["resize"] = round(time.perf_counter() - t0, 3)

    engine = "paddleocr"
    method_used = "raw"
    good, low, conf = [], [], 0.0
    moved_tamil = []
    paddle_results = []
    # Tamil strips are cut at the same scale Paddle saw
    tamil_gray = to_gray(work)

    t0 = time.perf_counter()
    try:
        paddle_results = ocr_paddle(work)
        good, low = partition_paddle(paddle_results)
        if good:
            conf = (sum(c for _, _, c in good) / len(good)) * 100
    except Exception:
        good = []
    timings["paddle"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    if len(good) < 2:
        # Paddle unavailable or found nothing usable -> EasyOCR fallback.
        # Crop/deskew/upscale feed only this branch, so their cost is paid
        # only when the fallback actually runs.
        engine = "easyocr"
        cropped = deskew(auto_crop(work))
        upscaled = upscale(cropped)
        upscaled_gray = to_gray(upscaled)
        tamil_gray = upscaled_gray
        reader = get_en_reader()
        best_method = analyze_image(upscaled)

        preprocessors = {
            "standard": preprocess_standard,
            "sunlight": preprocess_sunlight,
            "low_contrast": preprocess_low_contrast,
            "adaptive": preprocess_adaptive,
        }

        good, low, conf = ocr_english(upscaled, reader)

        if conf < 70.0:
            try:
                processed = preprocessors[best_method](upscaled)
                good2, low2, conf2 = ocr_english(processed, reader)
                if conf2 > conf or total_text_len(good2) > total_text_len(good) * 1.2:
                    good, low, conf = good2, low2, conf2
                    method_used = best_method
            except Exception:
                pass

        good, moved_tamil = arbitrate_gray_zone(upscaled_gray, good)
    timings["easyocr_fallback"] = round(time.perf_counter() - t0, 3)

    # Tamil gate: near-zero Tamil evidence in the (Tamil-capable) Paddle
    # output means an English-only document — the whole re-OCR pass would
    # accept nothing, so skip it. Fails open: any real Tamil trips the gate,
    # and without Paddle there is no script signal, so the pass always runs.
    t0 = time.perf_counter()
    tam_chars, tam_ratio = tamil_evidence(paddle_results)
    run_tamil = (
        FORCE_TAMIL
        or engine != "paddleocr"
        or tam_chars >= TAMIL_GATE_CHARS
        or tam_ratio >= TAMIL_GATE_RATIO
    )
    if run_tamil:
        tamil_lines, leftovers = ocr_tamil_regions(tamil_gray, low)
    else:
        tamil_lines, leftovers = [], list(low)
    timings["tamil"] = round(time.perf_counter() - t0, 3)

    # low-conf blocks that produced no Tamil but look like numbers are real
    # values (ticket serials, fare grids) — restore them rather than lose them
    numeric_restores = [b for b in leftovers if looks_numeric(b[1])]
    english_lines = assemble_lines(good + numeric_restores)

    all_lines = sorted(english_lines + tamil_lines + moved_tamil, key=lambda t: t[0])
    text = "\n".join(t for _, t in all_lines)

    final_text = text.strip()

    t0 = time.perf_counter()
    fields = extract_fields(final_text)
    timings["fields"] = round(time.perf_counter() - t0, 3)

    t0 = time.perf_counter()
    qr_thread.join(timeout=QR_BUDGET_S + 10.0)
    timings["qr_wait"] = round(time.perf_counter() - t0, 3)
    timings["qr"] = qr_out.get("seconds", 0.0)
    timings["total"] = round(time.perf_counter() - t_total, 3)

    return {
        "text": final_text,
        "confidence": round(conf, 2),
        "blocks": len(good),
        "method": method_used,
        "engine": engine,
        "qr_codes": qr_out.get("codes", []),
        "fields": fields,
        "tamil_gate": {"tamil_chars": tam_chars,
                       "ratio": round(tam_ratio, 4),
                       "ran": bool(run_tamil)},
        "timings": timings,
    }


def serve_loop():
    """Persistent worker mode (--serve): models load ONCE here, then one
    JSON request per stdin line, one JSON reply per stdout line. The parent
    (app/worker_pool.py) restarts the process if it dies or hangs."""
    paddle_ok = True
    try:
        # warm the pipeline with real text so the first request pays no
        # model-load or graph-build cost (a blank image skips rec entirely)
        dummy = np.full((220, 640, 3), 255, dtype=np.uint8)
        cv2.putText(dummy, "WARMUP 123", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 5)
        ocr_paddle(dummy)
    except Exception:
        paddle_ok = False
    print(json.dumps({"ready": True, "pid": os.getpid(), "paddle": paddle_ok}),
          flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            if req.get("op") == "ping":
                print(json.dumps({"id": req_id, "pong": True}), flush=True)
                continue
            result = extract(req["path"])
            print(json.dumps({"id": req_id, "result": result},
                             ensure_ascii=False), flush=True)
        except Exception as exc:
            print(json.dumps({"id": req_id, "error": str(exc)}), flush=True)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve_loop()
        sys.exit(0)
    if len(sys.argv) < 2:
        print(json.dumps({"error": "usage: easyocr_extract.py <image> [image ...] | --serve"}))
        sys.exit(1)
    # batch mode: engines initialize once, one JSON line per input image
    any_ok = False
    for path in sys.argv[1:]:
        try:
            result = extract(path)
        except Exception as exc:
            result = {"error": f"extraction failed for {path}: {exc}"}
        print(json.dumps(result, ensure_ascii=False), flush=True)
        any_ok = any_ok or "error" not in result
    sys.exit(0 if any_ok else 1)
