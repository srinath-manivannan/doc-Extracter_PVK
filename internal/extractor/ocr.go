package extractor

import (
	"fmt"
	"log/slog"
	"os"
	"strings"

	"github.com/docextract-api/internal/model"
	"github.com/otiai10/gosseract/v2"
)

type OCRResult struct {
	Text       string
	Confidence float64
	Engine     string
	QRCodes    []model.QRCode
	Fields     map[string]any
}

func ExtractFromImage(filePath string) (*OCRResult, error) {
	if _, err := os.Stat(filePath); os.IsNotExist(err) {
		return nil, fmt.Errorf("file not found: %s", filePath)
	}

	// The Python pipeline (EasyOCR + targeted Tesseract Tamil) is
	// authoritative: it handles script routing, layout and noise gating.
	// Whole-image Tesseract eng+tam hallucinates Tamil from icons and
	// symbols on English documents, so it is fallback-only.
	easyResult, easyErr := ExtractWithEasyOCR(filePath)
	if easyErr == nil && easyResult != nil &&
		(strings.TrimSpace(easyResult.Text) != "" || len(easyResult.QRCodes) > 0) {
		slog.Info("easyocr result",
			"confidence", easyResult.Confidence,
			"text_len", len(easyResult.Text))
		return easyResult, nil
	}
	if easyErr != nil {
		slog.Warn("EasyOCR failed, falling back to Tesseract", "error", easyErr)
	}

	rawResult := ocrWithTesseract(filePath)

	processedPath, err := PreprocessImage(filePath)
	if err == nil && processedPath != filePath {
		defer CleanupPreprocessed(processedPath, filePath)
		processedResult := ocrWithTesseract(processedPath)
		if processedResult.Confidence > rawResult.Confidence {
			rawResult = processedResult
		}
	}

	slog.Info("tesseract result",
		"confidence", rawResult.Confidence,
		"text_len", len(rawResult.Text))

	if rawResult.Text == "" {
		return nil, fmt.Errorf("OCR extraction returned empty text")
	}

	rawResult.Engine = "tesseract"
	return rawResult, nil
}

func ocrWithTesseract(filePath string) *OCRResult {
	client := gosseract.NewClient()
	defer client.Close()

	client.SetLanguage("eng+tam")
	client.SetPageSegMode(gosseract.PSM_AUTO)

	if err := client.SetImage(filePath); err != nil {
		return &OCRResult{}
	}

	text, err := client.Text()
	if err != nil {
		return &OCRResult{}
	}

	confidence := 0.0
	if boxes, err := client.GetBoundingBoxes(gosseract.RIL_BLOCK); err == nil && len(boxes) > 0 {
		total := 0.0
		for _, box := range boxes {
			total += float64(box.Confidence)
		}
		confidence = total / float64(len(boxes))
	}

	return &OCRResult{
		Text:       text,
		Confidence: confidence,
	}
}

func IsTesseractAvailable() bool {
	client := gosseract.NewClient()
	defer client.Close()
	return client != nil
}
