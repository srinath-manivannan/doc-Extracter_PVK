/**
 * DocExtract API — Node.js backend client (Node 18+, zero dependencies).
 *
 * Usage in your backend:
 *   const { extractDocument } = require("./backend-example");
 *   const result = await extractDocument("/path/to/ticket.jpg");
 *   console.log(result.text, result.qr_codes);
 *
 * CLI test:
 *   node examples/backend-example.js /path/to/image.jpg
 */

const { readFile } = require("node:fs/promises");
const path = require("node:path");

const API_URL = process.env.DOCEXTRACT_URL || "http://localhost:8080";

/**
 * Send an image/PDF to the OCR API.
 * @param {string} filePath - path to jpg/png/webp/tiff/bmp/pdf
 * @returns {Promise<{
 *   request_id: string,
 *   status: "success",
 *   file_name: string,
 *   file_type: "image" | "pdf",
 *   file_size_bytes: number,
 *   pages: number,
 *   text: string,            // extracted text, Tamil in real UTF-8
 *   confidence: number,      // 0-100
 *   engine: string,          // "paddleocr" | "easyocr" | "tesseract" | "pdftotext"
 *   qr_codes: {type: string, data: string}[],  // decoded QR / barcodes
 *   extracted_at: string,
 *   duration_ms: number
 * }>}
 */
async function extractDocument(filePath) {
  const buffer = await readFile(filePath);

  const form = new FormData();
  form.append("file", new Blob([buffer]), path.basename(filePath));

  const res = await fetch(`${API_URL}/api/v1/extract`, {
    method: "POST",
    body: form,
  });

  const data = await res.json();
  if (!res.ok) {
    // error payload: { request_id, error, code }
    // codes: MISSING_FILE | UNSUPPORTED_TYPE | SAVE_FAILED | EXTRACTION_FAILED
    throw new Error(`OCR failed [${data.code}]: ${data.error}`);
  }
  return data;
}

/**
 * Variant for in-memory uploads (e.g. Express + multer memoryStorage):
 *   const result = await extractBuffer(req.file.buffer, req.file.originalname);
 */
async function extractBuffer(buffer, fileName) {
  const form = new FormData();
  form.append("file", new Blob([buffer]), fileName);

  const res = await fetch(`${API_URL}/api/v1/extract`, {
    method: "POST",
    body: form,
  });

  const data = await res.json();
  if (!res.ok) {
    throw new Error(`OCR failed [${data.code}]: ${data.error}`);
  }
  return data;
}

module.exports = { extractDocument, extractBuffer };

// CLI: node examples/backend-example.js <image>
if (require.main === module) {
  const file = process.argv[2];
  if (!file) {
    console.error("usage: node backend-example.js <image-or-pdf>");
    process.exit(1);
  }
  extractDocument(file)
    .then((r) => {
      console.log("engine     :", r.engine);
      console.log("confidence :", r.confidence + "%");
      console.log("duration   :", r.duration_ms + "ms");
      console.log("qr_codes   :", JSON.stringify(r.qr_codes));
      console.log("---- text ----");
      console.log(r.text);
    })
    .catch((e) => {
      console.error(e.message);
      process.exit(1);
    });
}
