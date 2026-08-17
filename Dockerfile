# FROM debian:bookworm-slim

# RUN apt-get update && apt-get install -y --no-install-recommends \
#     tesseract-ocr \
#     tesseract-ocr-eng \
#     tesseract-ocr-tam \
#     poppler-utils \
#     imagemagick \
#     python3 \
#     python3-pip \
#     libgl1 \
#     libglib2.0-0 \
#     libzbar0 \
#     ca-certificates \
#     curl \
#     && rm -rf /var/lib/apt/lists/*

# WORKDIR /app
# COPY requirements.txt .
# RUN pip3 install --no-cache-dir --break-system-packages -r requirements.txt

# RUN sed -i 's/<policy domain="coder" rights="none" pattern="PDF" \/>/<policy domain="coder" rights="read|write" pattern="PDF" \/>/g' /etc/ImageMagick-6/policy.xml 2>/dev/null || true

# RUN useradd -r -m -s /bin/false appuser
# RUN mkdir -p /tmp/docextract-uploads && chown appuser:appuser /tmp/docextract-uploads
# RUN mkdir -p /app/data && chown appuser:appuser /app/data
# RUN mkdir -p /home/appuser/.EasyOCR && chown -R appuser:appuser /home/appuser

# USER appuser
# ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

# # bake models into the image so requests never download anything
# RUN python3 -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"
# RUN python3 -c "from paddleocr import PaddleOCR; PaddleOCR(lang='ta', \
#     text_detection_model_name='PP-OCRv5_mobile_det', \
#     text_recognition_model_name='ta_PP-OCRv5_mobile_rec', \
#     use_doc_orientation_classify=False, use_doc_unwarping=False, \
#     use_textline_orientation=False, enable_mkldnn=False)" || true

# # code layers last: editing Python/scripts rebuilds quickly
# COPY --chown=appuser:appuser app/ /app/app/
# COPY --chown=appuser:appuser scripts/ /app/scripts/

# EXPOSE 8080

# HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
#     CMD curl -f http://localhost:8080/health || exit 1

# ENTRYPOINT ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]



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
    --start-period=30s \
    --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1


# ---------------------------------------------------------
# Start FastAPI
# ---------------------------------------------------------
ENTRYPOINT ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080"]
