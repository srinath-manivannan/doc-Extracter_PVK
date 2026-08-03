package extractor

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/docextract-api/internal/model"
)

type PDFResult struct {
	Text        string
	Pages       int
	Engine      string
	Confidence  float64
	QRCodes     []model.QRCode
	Fields      map[string]any
	PageResults []model.PageResult
}

func maxPDFPages() int {
	if v := os.Getenv("MAX_PDF_PAGES"); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	return 20
}

func ExtractFromPDF(filePath string) (*PDFResult, error) {
	if _, err := os.Stat(filePath); os.IsNotExist(err) {
		return nil, fmt.Errorf("file not found: %s", filePath)
	}

	pages := countPages(filePath)

	// digital PDFs carry a text layer — no OCR needed
	text, err := extractWithPdftotext(filePath)
	if err == nil && len(strings.TrimSpace(text)) >= 50 {
		return &PDFResult{Text: text, Pages: pages, Engine: "pdftotext"}, nil
	}

	// scanned PDF: render every page and OCR them in one batch
	return extractScannedPDF(filePath, pages)
}

func extractWithPdftotext(filePath string) (string, error) {
	out, err := exec.Command("pdftotext", "-layout", filePath, "-").Output()
	if err != nil {
		return "", fmt.Errorf("pdftotext failed: %w", err)
	}
	return string(out), nil
}

func countPages(filePath string) int {
	out, err := exec.Command("pdfinfo", filePath).Output()
	if err != nil {
		return 1
	}
	for _, line := range strings.Split(string(out), "\n") {
		if strings.HasPrefix(line, "Pages:") {
			var pages int
			fmt.Sscanf(strings.TrimPrefix(line, "Pages:"), "%d", &pages)
			if pages > 0 {
				return pages
			}
		}
	}
	return 1
}

func extractScannedPDF(filePath string, pages int) (*PDFResult, error) {
	tmpDir, err := os.MkdirTemp(os.Getenv("UPLOAD_DIR"), "pdf-pages-*")
	if err != nil {
		tmpDir, err = os.MkdirTemp("", "pdf-pages-*")
		if err != nil {
			return nil, err
		}
	}
	defer os.RemoveAll(tmpDir)

	cap := maxPDFPages()
	renderPages := pages
	if renderPages > cap {
		renderPages = cap
	}

	imgPrefix := filepath.Join(tmpDir, "page")
	cmd := exec.Command("pdftoppm", "-png", "-r", "150",
		"-f", "1", "-l", strconv.Itoa(renderPages), filePath, imgPrefix)
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("pdftoppm conversion failed: %w", err)
	}

	entries, err := os.ReadDir(tmpDir)
	if err != nil {
		return nil, err
	}
	var paths []string
	for _, entry := range entries {
		if strings.HasSuffix(entry.Name(), ".png") {
			paths = append(paths, filepath.Join(tmpDir, entry.Name()))
		}
	}
	sort.Strings(paths)
	if len(paths) == 0 {
		return nil, fmt.Errorf("no pages rendered from PDF")
	}

	outputs, err := ExtractPagesWithEasyOCR(paths)
	if err != nil {
		return nil, err
	}

	result := &PDFResult{Pages: pages}
	var joined strings.Builder
	var confSum float64
	confPages := 0

	for i, out := range outputs {
		pr := model.PageResult{
			Page:       i + 1,
			Text:       strings.TrimSpace(out.Text),
			Confidence: out.Confidence,
			Engine:     out.Engine,
			QRCodes:    out.QRCodes,
			Fields:     out.Fields,
			Error:      out.Error,
		}
		if pr.QRCodes == nil {
			pr.QRCodes = []model.QRCode{}
		}
		if pr.Fields == nil {
			pr.Fields = map[string]any{}
		}
		result.PageResults = append(result.PageResults, pr)

		if pr.Error == "" {
			if joined.Len() > 0 {
				joined.WriteString("\n\n")
			}
			joined.WriteString(fmt.Sprintf("--- Page %d ---\n%s", pr.Page, pr.Text))
			confSum += pr.Confidence
			confPages++
			result.QRCodes = append(result.QRCodes, pr.QRCodes...)
			if result.Fields == nil && len(pr.Fields) > 0 {
				result.Fields = pr.Fields
			}
			if result.Engine == "" {
				result.Engine = pr.Engine
			}
		}
	}

	result.Text = joined.String()
	if confPages > 0 {
		result.Confidence = confSum / float64(confPages)
	}
	if result.Engine == "" {
		result.Engine = "easyocr"
	}
	if strings.TrimSpace(result.Text) == "" {
		return nil, fmt.Errorf("OCR produced no text from any PDF page")
	}
	return result, nil
}
