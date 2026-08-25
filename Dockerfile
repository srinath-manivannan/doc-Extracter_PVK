

FROM python:3.11-slim-bookworm

# ---------------------------------------------------------
# System dependencies
# ---------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-tam \
    poppler-utils \
    imagemagick \
    libgl1 \
    libglib2.0-0 \
    libzbar0 \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------
# Application directory
# ---------------------------------------------------------
WORKDIR /app


# ---------------------------------------------------------
# Python dependencies
# ---------------------------------------------------------
COPY requirements.txt .

RUN pip install \
    --no-cache-dir \
    -r requirements.txt


# ---------------------------------------------------------
# ImageMagick PDF configuration
# ---------------------------------------------------------
RUN sed -i \
    's/<policy domain="coder" rights="none" pattern="PDF" \/>/<policy domain="coder" rights="read|write" pattern="PDF" \/>/g' \
    /etc/ImageMagick-6/policy.xml \
    2>/dev/null || true


# ---------------------------------------------------------
# Application user
# ---------------------------------------------------------
RUN useradd -r -m -s /bin/false appuser


# ---------------------------------------------------------
# Application directories
# ---------------------------------------------------------
RUN mkdir -p \
    /tmp/docextract-uploads \
    /app/data \
    /home/appuser/.EasyOCR \
    && chown -R appuser:appuser \
        /tmp/docextract-uploads \
        /app/data \
        /home/appuser/.EasyOCR


# ---------------------------------------------------------
# Environment
# ---------------------------------------------------------
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1


# ---------------------------------------------------------
# Run as non-root
# ---------------------------------------------------------
USER appuser


# ---------------------------------------------------------
# Download EasyOCR model during image build
# ---------------------------------------------------------
RUN python3 -c \
    "import easyocr; \
     easyocr.Reader(['en'], gpu=False, verbose=False)"


# ---------------------------------------------------------
# Download PaddleOCR models during image build
# ---------------------------------------------------------
RUN python3 -c \
    "from paddleocr import PaddleOCR; \
     PaddleOCR( \
        lang='ta', \
        text_detection_model_name='PP-OCRv5_mobile_det', \
        text_recognition_model_name='ta_PP-OCRv5_mobile_rec', \
        use_doc_orientation_classify=False, \
        use_doc_unwarping=False, \
        use_textline_orientation=False, \
        enable_mkldnn=False \
     )"


# ---------------------------------------------------------
# Persistent OCR worker pool: N warm model-loaded processes, each capped to
# a bounded native thread team so they share the cores instead of thrashing
# (kept below the model-download layers so changing them stays cache-cheap)
# ---------------------------------------------------------
ENV OCR_WORKERS=2
ENV OCR_WORKER_THREADS=6


# ---------------------------------------------------------
# Application code
# ---------------------------------------------------------
COPY --chown=appuser:appuser app/ /app/app/
COPY --chown=appuser:appuser scripts/ /app/scripts/


# ---------------------------------------------------------
# Port
# ---------------------------------------------------------
EXPOSE 8080


# ---------------------------------------------------------
# Health check
# ---------------------------------------------------------
HEALTHCHECK \
    --interval=30s \
    --timeout=5s \
    --start-period=120s \
    --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1


# ---------------------------------------------------------
# Start FastAPI
# ---------------------------------------------------------
ENTRYPOINT ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
