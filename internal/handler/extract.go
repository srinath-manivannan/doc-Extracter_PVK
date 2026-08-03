package handler

import (
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/docextract-api/internal/extractor"
	"github.com/docextract-api/internal/model"
	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
)

// ocrSem limits simultaneous OCR jobs so a burst of users queues safely
// instead of exhausting CPU/RAM. Tune with OCR_CONCURRENCY (default 3).
var ocrSem = make(chan struct{}, ocrConcurrency())

func ocrConcurrency() int {
	if v := os.Getenv("OCR_CONCURRENCY"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return 3
}

func humanSize(n int64) string {
	if n >= 1<<20 {
		return fmt.Sprintf("%.2f MB", float64(n)/(1<<20))
	}
	return fmt.Sprintf("%.1f KB", float64(n)/(1<<10))
}

var allowedTypes = map[string]bool{
	"application/pdf": true,
	"image/png":       true,
	"image/jpeg":      true,
	"image/tiff":      true,
	"image/webp":      true,
	"image/bmp":       true,
}

var imageExtensions = map[string]bool{
	".png":  true,
	".jpg":  true,
	".jpeg": true,
	".tiff": true,
	".tif":  true,
	".webp": true,
	".bmp":  true,
}

type Handler struct {
	UploadDir string
}

func New(uploadDir string) *Handler {
	return &Handler{UploadDir: uploadDir}
}

func (h *Handler) Extract(c *gin.Context) {
	requestID := c.GetString("request_id")
	start := time.Now()

	file, header, err := c.Request.FormFile("file")
	if err != nil {
		c.JSON(http.StatusBadRequest, model.ErrorResponse{
			RequestID: requestID,
			Error:     "no file provided — use form field 'file'",
			Code:      "MISSING_FILE",
		})
		return
	}
	defer file.Close()

	contentType := header.Header.Get("Content-Type")
	ext := strings.ToLower(filepath.Ext(header.Filename))

	if !allowedTypes[contentType] && !imageExtensions[ext] && ext != ".pdf" {
		c.JSON(http.StatusUnsupportedMediaType, model.ErrorResponse{
			RequestID: requestID,
			Error:     fmt.Sprintf("unsupported file type: %s", contentType),
			Code:      "UNSUPPORTED_TYPE",
		})
		return
	}

	slog.Info("UPLOAD RECEIVED",
		"request_id", requestID,
		"file", header.Filename,
		"size", humanSize(header.Size),
		"size_bytes", header.Size,
		"content_type", contentType)

	// queue for an OCR slot (burst-safe: excess requests wait here)
	queuedAt := time.Now()
	waitingJobs.Add(1)
	ocrSem <- struct{}{}
	waitingJobs.Add(-1)
	activeJobs.Add(1)
	defer func() { activeJobs.Add(-1); <-ocrSem }()
	totalBytes.Add(header.Size)
	if wait := time.Since(queuedAt); wait > 500*time.Millisecond {
		slog.Info("OCR SLOT ACQUIRED",
			"request_id", requestID,
			"file", header.Filename,
			"queued_for", wait.Round(time.Millisecond).String())
	}

	tmpFile := filepath.Join(h.UploadDir, uuid.New().String()+ext)
	if err := c.SaveUploadedFile(header, tmpFile); err != nil {
		c.JSON(http.StatusInternalServerError, model.ErrorResponse{
			RequestID: requestID,
			Error:     "failed to save uploaded file",
			Code:      "SAVE_FAILED",
		})
		return
	}
	defer os.Remove(tmpFile)

	var text string
	var pages int
	var confidence float64
	var engine string
	qrCodes := []model.QRCode{}
	fields := map[string]any{}
	fileType := "image"

	var pagesData []model.PageResult

	if ext == ".pdf" {
		fileType = "pdf"
		result, err := extractor.ExtractFromPDF(tmpFile)
		if err != nil {
			totalFailed.Add(1)
			c.JSON(http.StatusUnprocessableEntity, model.ErrorResponse{
				RequestID: requestID,
				Error:     fmt.Sprintf("PDF extraction failed: %v", err),
				Code:      "EXTRACTION_FAILED",
			})
			return
		}
		text = result.Text
		pages = result.Pages
		engine = result.Engine
		confidence = result.Confidence
		if result.QRCodes != nil {
			qrCodes = result.QRCodes
		}
		if result.Fields != nil {
			fields = result.Fields
		}
		pagesData = result.PageResults
	} else {
		result, err := extractor.ExtractFromImage(tmpFile)
		if err != nil {
			totalFailed.Add(1)
			c.JSON(http.StatusUnprocessableEntity, model.ErrorResponse{
				RequestID: requestID,
				Error:     fmt.Sprintf("OCR extraction failed: %v", err),
				Code:      "EXTRACTION_FAILED",
			})
			return
		}
		text = result.Text
		confidence = result.Confidence
		engine = result.Engine
		if result.QRCodes != nil {
			qrCodes = result.QRCodes
		}
		if result.Fields != nil {
			fields = result.Fields
		}
		pages = 1
	}

	totalProcessed.Add(1)
	slog.Info("EXTRACT DONE",
		"request_id", requestID,
		"file", header.Filename,
		"size", humanSize(header.Size),
		"pages", pages,
		"engine", engine,
		"confidence", confidence,
		"duration", time.Since(start).Round(time.Millisecond).String())

	// PureJSON: emit raw UTF-8 (Tamil text, & in QR URLs) without \u escapes
	c.PureJSON(http.StatusOK, model.ExtractResponse{
		RequestID:   requestID,
		Status:      "success",
		FileName:    header.Filename,
		FileType:    fileType,
		FileSize:    header.Size,
		Pages:       pages,
		Text:        strings.TrimSpace(text),
		Confidence:  confidence,
		Engine:      engine,
		QRCodes:     qrCodes,
		Fields:      fields,
		PagesData:   pagesData,
		ExtractedAt: time.Now().UTC(),
		DurationMs:  time.Since(start).Milliseconds(),
	})
}

func (h *Handler) Health(c *gin.Context) {
	tesseractOK := extractor.IsTesseractAvailable()

	c.JSON(http.StatusOK, model.HealthResponse{
		Status:    "ok",
		Version:   "1.1.0",
		Tesseract: tesseractOK,
		EasyOCR:   extractor.IsEasyOCRAvailable(),
	})
}
