package extractor

import (
	"encoding/json"
	"fmt"
	"os/exec"
	"strings"

	"github.com/docextract-api/internal/model"
)

type easyOCROutput struct {
	Text       string         `json:"text"`
	Confidence float64        `json:"confidence"`
	Blocks     int            `json:"blocks"`
	Method     string         `json:"method"`
	Engine     string         `json:"engine"`
	QRCodes    []model.QRCode `json:"qr_codes"`
	Fields     map[string]any `json:"fields"`
	Error      string         `json:"error,omitempty"`
}

func ExtractWithEasyOCR(filePath string) (*OCRResult, error) {
	cmd := exec.Command("python3", "/app/scripts/easyocr_extract.py", filePath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("EasyOCR failed: %w — output: %s", err, string(out))
	}

	jsonStr := extractJSON(string(out))
	if jsonStr == "" {
		return nil, fmt.Errorf("no JSON found in EasyOCR output: %s", string(out))
	}

	var result easyOCROutput
	if err := json.Unmarshal([]byte(jsonStr), &result); err != nil {
		return nil, fmt.Errorf("failed to parse EasyOCR output: %w — raw: %s", err, jsonStr)
	}

	if result.Error != "" {
		return nil, fmt.Errorf("EasyOCR error: %s", result.Error)
	}

	engine := result.Engine
	if engine == "" {
		engine = "easyocr"
	}
	if result.Method != "" && result.Method != "raw" {
		engine = engine + "+" + result.Method
	}

	return &OCRResult{
		Text:       result.Text,
		Confidence: result.Confidence,
		Engine:     engine,
		QRCodes:    result.QRCodes,
		Fields:     result.Fields,
	}, nil
}

// ExtractPagesWithEasyOCR runs the Python pipeline once for MANY images
// (models load a single time) and returns one output per image, in order.
func ExtractPagesWithEasyOCR(paths []string) ([]easyOCROutput, error) {
	args := append([]string{"/app/scripts/easyocr_extract.py"}, paths...)
	cmd := exec.Command("python3", args...)
	out, err := cmd.CombinedOutput()

	var results []easyOCROutput
	for _, line := range strings.Split(string(out), "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "{") || !strings.HasSuffix(line, "}") {
			continue
		}
		var r easyOCROutput
		if json.Unmarshal([]byte(line), &r) == nil {
			results = append(results, r)
		}
	}
	if len(results) == 0 {
		if err != nil {
			return nil, fmt.Errorf("page OCR failed: %w — output: %.500s", err, string(out))
		}
		return nil, fmt.Errorf("no OCR output for pages — output: %.500s", string(out))
	}
	return results, nil
}

func extractJSON(output string) string {
	lines := strings.Split(output, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if strings.HasPrefix(line, "{") && strings.HasSuffix(line, "}") {
			return line
		}
	}

	start := strings.LastIndex(output, "{")
	if start >= 0 {
		end := strings.LastIndex(output, "}")
		if end > start {
			return output[start : end+1]
		}
	}
	return ""
}

func IsEasyOCRAvailable() bool {
	cmd := exec.Command("python3", "-c", "import easyocr; import cv2")
	return cmd.Run() == nil
}
