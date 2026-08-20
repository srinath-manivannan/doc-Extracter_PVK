# DocExtract API

Free, self-hosted OCR API. Upload an image or PDF → get back clean text (English + Tamil தமிழ்), decoded QR codes / barcodes, and a confidence score — as JSON.

- **Engines (all open-source, zero API cost):** PaddleOCR (primary) → Tesseract Tamil → EasyOCR (fallback)
- **Tamil support:** dedicated script detection + a Tamil lexicon that auto-corrects near-miss words
- **QR & barcodes:** decoded on every request (handles small, photocopied, and halftone-printed codes)
- **Private by design:** files are processed in RAM and deleted immediately — nothing is stored
- **Ships as one Docker image** — no accounts, no API keys, no external calls

---

## Requirements

| Tool | Needed for |
|---|---|
| Docker | running the API (required) |
| Node.js 18+ | optional — only for the `npm run ...` shortcuts and the JS client example |

---

## Quick start

```bash
# 1. Build the image (first time: 15–20 min, downloads OCR models once)
docker build -t docextract-api .

# 2. Run it
docker run -d --name docextract-api -p 8080:8080 \
  --tmpfs /tmp/docextract-uploads:rw,size=128m,mode=1777 \
  docextract-api

# 3. Check it's alive
curl http://localhost:8080/health
```

Open **http://localhost:8080/docs** in a browser for the interactive API docs.

> The `--tmpfs` flag keeps uploads in RAM only — that's the "nothing stored" guarantee. Don't drop it.

### npm shortcuts (same thing, shorter)

```bash
npm run build     # docker build
npm run start     # run the container (removes the old one first)
npm run stop      # stop & remove
npm run restart   # build + start
npm run logs      # follow server logs
npm run health    # curl /health
npm run test      # send a sample image through the Node client
```

### Running on a server (production)

Add `--restart unless-stopped` so it survives reboots:

```bash
docker run -d --name docextract-api --restart unless-stopped -p 8080:8080 \
  --tmpfs /tmp/docextract-uploads:rw,size=128m,mode=1777 \
  docextract-api
```

---

## API

### `POST /api/v1/extract`

Multipart form upload. One field: **`file`** (jpg, png, webp, tiff, bmp, or pdf).

```bash
curl -s -X POST \
  -F "file=@/path/to/document.jpg" \
  http://localhost:8080/api/v1/extract
```

**Success response (200):**

```json
{
  "request_id": "d5f741ae-64e3-4b37-bcd8-a9d8ba526066",
  "status": "success",
  "file_name": "ticket.jpg",
  "file_type": "image",
  "file_size_bytes": 108650,
  "pages": 1,
  "text": "119050\nWC-052\nமாநகர்\nபோக்குவரத்துக்\nகழகம்\nசென்னை\n25.00",
  "confidence": 99.2,
  "engine": "paddleocr",
  "qr_codes": [
    { "type": "QRCODE", "data": "https://example.com/ticket/123" }
  ],
  "fields": {
    "doc_type": "bus_ticket",
    "title": "மாநகர் போக்குவரத்துக் கழகம் சென்னை",
    "bill_no": "119050",
    "date": null,
    "time": null,
    "in_time": null,
    "out_time": null,
    "amount": 25.00,
    "currency": "INR",
    "qty": null,
    "ref_no": null,
    "from": null,
    "to": null,
    "name": null,
    "vehicle_no": null,
    "pay_mode": null,
    "content": null
  },
  "saved_bills": [
    {
      "id": "8e2f8598-8ddf-4d5a-b693-4a57f6d9a881",
      "file_name": "ticket.jpg",
      "page": 0,
      "doc_type": "bus_ticket",
      "amount": 25.00
    }
  ],
  "extracted_at": "2026-07-30T09:02:38Z",
  "duration_ms": 11600
}
```

| Field | Meaning |
|---|---|
| `text` | extracted text, line by line, columns aligned with spaces. Tamil is real UTF-8 (never `\u` escapes) |
| `confidence` | 0–100. Above 85 = reliable, 60–85 = review, below 60 = poor source image |
| `engine` | which engine won: `paddleocr`, `easyocr`, `tesseract`, or `pdftotext` (text PDFs) |
| `qr_codes` | every decoded QR/barcode: `{type, data}`. `type` is e.g. `QRCODE`, `CODE128`, `EAN13` |
| `fields` | structured key-values parsed from the text (see below). Same shape for every document; missing values are `null` |
| `saved_bills` | bills automatically saved from the extracted fields. For PDFs, one bill is saved for each page with fields |
| `duration_ms` | processing time (typically 10–20 s per image) |

**`fields` keys** — one common schema for tickets, tokens, bills and receipts:

| Key | Meaning | Example |
|---|---|---|
| `doc_type` | `bus_ticket` \| `train_ticket` \| `metro_ticket` \| `parking_token` \| `hotel_bill` \| `ride_receipt` \| `unknown` | `"parking_token"` |
| `title` | document heading / issuer | `"CHENNAI MOFFUSSIL BUS TERMINUS"` |
| `bill_no` | primary serial: bill #, token no, ticket ID, PNR | `"4260713327"` |
| `date` / `time` | issue moment, normalized `DD-MM-YYYY` / `HH:MM[:SS]` | `"13-07-2026"`, `"21:45:46"` |
| `in_time` / `out_time` | span documents: check-in/out, parking in/out | `"13-07-2026 12:24:30"` |
| `amount` / `currency` | total payable as a number | `40.00`, `"INR"` |
| `qty` | passenger / item count | `3` |
| `ref_no` | secondary reference: transaction ID, UTS code, ride ID | `"113H26V45466192D"` |
| `from` / `to` | journey endpoints | `"KODAMBAKKAM"`, `"CHENNAI BEACH JN."` |
| `name` | guest / passenger / driver name | `"Mr R.RAJASEKAR"` |
| `vehicle_no` | vehicle registration | `"TN11U6192"` |
| `pay_mode` | `CASH`, `UPI`, … | `"CASH"` |
| `content` | one-line human summary (route, item type) | `"Two Wheeler"` |

**Error response (4xx/422):**

```json
{ "request_id": "…", "error": "unsupported file type: text/plain", "code": "UNSUPPORTED_TYPE" }
```

| Code | Meaning |
|---|---|
| `MISSING_FILE` | no `file` field in the form |
| `UNSUPPORTED_TYPE` | not an image/PDF |
| `SAVE_FAILED` | server couldn't buffer the upload |
| `EXTRACTION_FAILED` | OCR produced nothing (blank/unreadable file) |

### PDF uploads — per-page results

Scanned PDFs are OCRed **page by page** (digital PDFs with a text layer use fast `pdftotext`). Every page gets its own text, fields and QR codes in `pages_data`:

```json
{
  "pages": 13,
  "text": "--- Page 1 ---\n…\n\n--- Page 2 ---\n…",
  "fields": { … },            // first page's fields
  "pages_data": [
    { "page": 1, "text": "…", "confidence": 94.9,
      "fields": { "doc_type": "train_ticket", "bill_no": "AF02785659", "amount": 5, … },
      "qr_codes": [] },
    { "page": 2, "text": "…", "confidence": 93.8,
      "fields": { "doc_type": "bus_ticket", "amount": 114, "pay_mode": "UPI", … },
      "qr_codes": [] }
  ]
}
```

Notes: OCR models load once per request, then each page takes ~10–15 s (a 13-page scan ≈ 3 min). Page count is capped by `MAX_PDF_PAGES` env (default 20).

### Reimbursement bills

Built-in expense-claim API: `/api/v1/extract` automatically saves extracted fields as bill records. You can also list/delete saved bills, or manually create one from your client app.

| Endpoint | What it does |
|---|---|
| `POST /api/v1/extract` | extract OCR data and automatically save bill rows from the extracted fields |
| `POST /api/v1/bills` | save a bill: `{ "file_name", "purpose", "fields": {…} }` |
| `GET /api/v1/bills` | list saved bills |
| `DELETE /api/v1/bills/:id` | remove a bill |

Bills persist in PostgreSQL when `DB_DRIVER=postgres` is set. The app creates the `bills` table on startup by default, but the database itself must already exist.

| Env var | Default |
|---|---|
| `DB_DRIVER` | `postgres` in Docker `.env` |
| `POSTGRES_HOST` | `localhost` |
| `POSTGRES_PORT` | `5432` |
| `POSTGRES_USER` | `postgres` |
| `POSTGRES_PASSWORD` | empty |
| `POSTGRES_DATABASE` | `docextract` |
| `POSTGRES_DSN` | optional full PostgreSQL URL |
| `DATABASE_URL` | optional full PostgreSQL URL |

Docker scripts read these values from `.env` via `--env-file .env`. You can also run [`schema/postgres.sql`](schema/postgres.sql) manually in DBeaver. To use the JSON-file fallback, unset `DB_DRIVER` and DSN env vars; JSON bills persist under `DATA_DIR` as `bills.json`.

### `GET /health`

```bash
curl http://localhost:8080/health
```

```json
{ "status": "ok", "version": "1.1.0", "tesseract_available": true, "easyocr_available": true }
```

---

## Calling it from your backend

### Node.js (18+, zero dependencies)

A ready-made client lives in [`examples/backend-example.js`](examples/backend-example.js):

```js
const { extractDocument, extractBuffer } = require("./examples/backend-example");

// from a file path
const result = await extractDocument("/path/to/ticket.jpg");
console.log(result.text, result.confidence, result.qr_codes);

// from an in-memory upload (Express + multer memoryStorage)
const result2 = await extractBuffer(req.file.buffer, req.file.originalname);
```

Point it at a remote server with an env var: `DOCEXTRACT_URL=http://your-server:8080`.

### Python

```python
import requests

with open("ticket.jpg", "rb") as f:
    r = requests.post("http://localhost:8080/api/v1/extract", files={"file": f})
data = r.json()
print(data["text"], data["qr_codes"])
```

---

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8080` | listen port |
| `API_KEY` | *(unset = auth off)* | when set, requests must send header `X-API-Key: <value>` |
| `UPLOAD_DIR` | `/tmp/docextract-uploads` | scratch dir for in-flight uploads (keep on tmpfs) |

Example with auth:

```bash
docker run -d --name docextract-api -p 8080:8080 \
  -e API_KEY=my-secret-key \
  --tmpfs /tmp/docextract-uploads:rw,size=128m,mode=1777 \
  docextract-api
```

```bash
curl -s -H "X-API-Key: my-secret-key" -F "file=@doc.jpg" http://localhost:8080/api/v1/extract
```

---

## How it works (short version)

1. **PaddleOCR** (PP-OCRv5) reads the whole image — best-in-class detection, near-perfect English/numbers.
2. Accepted OCR text from PaddleOCR, Tesseract, and EasyOCR passes through shared Tamil lexicon cleanup from [`scripts/tamil_lexicon.py`](scripts/tamil_lexicon.py), backed by [`scripts/lexicons/tamil_receipts.txt`](scripts/lexicons/tamil_receipts.txt) — add your domain's words there to improve accuracy.
3. If Paddle fails entirely, **EasyOCR** takes over; raw Tesseract is the last resort.
4. **pyzbar + OpenCV** scan for QR/barcodes at multiple scales, with descreen passes for photocopied/halftone prints.
5. Lines are reassembled top-to-bottom, words left-to-right, column gaps preserved as spacing.

## Tips for best accuracy

- Photograph straight-on, fill the frame with the document — capture quality beats any engine tweak.
- Photos beat photocopies; photocopies of photocopies lose data no OCR can recover.
- Dense QR codes need ~350+ pixels of width in the photo to decode.
- Handwriting is not extracted (printed-text OCR only).

## Editing the code

The Dockerfile keeps model layers cached and copies code **last** — after the first build, rebuilds take seconds:

```bash
npm run restart
```

| Path | What it is |
|---|---|
| `app/main.py` | Python API server (FastAPI) |
| `app/extractor.py` | engine orchestration and PDF handling |
| `app/store.py` | bill persistence (PostgreSQL or JSON fallback) |
| `scripts/easyocr_extract.py` | the OCR pipeline (engines, Tamil logic, QR) |
| `examples/backend-example.js` | Node client |
