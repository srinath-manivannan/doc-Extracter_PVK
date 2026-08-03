FROM golang:1.22-bookworm AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    libtesseract-dev \
    libleptonica-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download
COPY . .
RUN CGO_ENABLED=1 GOOS=linux go build -o /docextract-api ./cmd/server

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-tam \
    poppler-utils \
    imagemagick \
    python3 \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    libzbar0 \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages \
    easyocr \
    opencv-python-headless \
    numpy \
    pyzbar

RUN pip3 install --no-cache-dir --break-system-packages paddlepaddle paddleocr

RUN sed -i 's/<policy domain="coder" rights="none" pattern="PDF" \/>/<policy domain="coder" rights="read|write" pattern="PDF" \/>/g' /etc/ImageMagick-6/policy.xml 2>/dev/null || true

RUN useradd -r -m -s /bin/false appuser
WORKDIR /app
RUN mkdir -p /tmp/docextract-uploads && chown appuser:appuser /tmp/docextract-uploads
RUN mkdir -p /app/data && chown appuser:appuser /app/data
RUN mkdir -p /home/appuser/.EasyOCR && chown -R appuser:appuser /home/appuser

USER appuser
ENV PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True

# bake models into the image so requests never download anything
RUN python3 -c "import easyocr; easyocr.Reader(['en'], gpu=False, verbose=False)"
RUN python3 -c "from paddleocr import PaddleOCR; PaddleOCR(lang='ta', \
    text_detection_model_name='PP-OCRv5_mobile_det', \
    text_recognition_model_name='ta_PP-OCRv5_mobile_rec', \
    use_doc_orientation_classify=False, use_doc_unwarping=False, \
    use_textline_orientation=False, enable_mkldnn=False)" || true

# code layers last: editing Go/scripts/static rebuilds in seconds
COPY --from=builder --chown=appuser:appuser /docextract-api .
COPY --chown=appuser:appuser scripts/ /app/scripts/
COPY --chown=appuser:appuser static/ /app/static/

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

ENTRYPOINT ["./docextract-api"]
