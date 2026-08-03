package model

import "time"

type QRCode struct {
	Type string `json:"type"`
	Data string `json:"data"`
}

type PageResult struct {
	Page       int            `json:"page"`
	Text       string         `json:"text"`
	Confidence float64        `json:"confidence"`
	Engine     string         `json:"engine,omitempty"`
	QRCodes    []QRCode       `json:"qr_codes"`
	Fields     map[string]any `json:"fields"`
	Error      string         `json:"error,omitempty"`
}

type ExtractResponse struct {
	RequestID   string         `json:"request_id"`
	Status      string         `json:"status"`
	FileName    string         `json:"file_name"`
	FileType    string         `json:"file_type"`
	FileSize    int64          `json:"file_size_bytes"`
	Pages       int            `json:"pages"`
	Text        string         `json:"text"`
	Confidence  float64        `json:"confidence,omitempty"`
	Engine      string         `json:"engine"`
	QRCodes     []QRCode       `json:"qr_codes"`
	Fields      map[string]any `json:"fields"`
	PagesData   []PageResult   `json:"pages_data,omitempty"`
	Metadata    map[string]any `json:"metadata,omitempty"`
	ExtractedAt time.Time      `json:"extracted_at"`
	DurationMs  int64          `json:"duration_ms"`
}

type Bill struct {
	ID        string         `json:"id"`
	CreatedAt time.Time      `json:"created_at"`
	FileName  string         `json:"file_name"`
	Purpose   string         `json:"purpose"`
	DocType   string         `json:"doc_type"`
	Title     string         `json:"title"`
	BillNo    string         `json:"bill_no"`
	Date      string         `json:"date"`
	Amount    float64        `json:"amount"`
	Fields    map[string]any `json:"fields,omitempty"`
}

type ErrorResponse struct {
	RequestID string `json:"request_id"`
	Error     string `json:"error"`
	Code      string `json:"code"`
}

type HealthResponse struct {
	Status    string `json:"status"`
	Version   string `json:"version"`
	Tesseract bool   `json:"tesseract_available"`
	EasyOCR   bool   `json:"easyocr_available"`
}
