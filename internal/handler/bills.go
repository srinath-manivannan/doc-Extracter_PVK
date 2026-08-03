package handler

import (
	"net/http"
	"strings"
	"time"

	"github.com/docextract-api/internal/model"
	"github.com/docextract-api/internal/store"
	"github.com/gin-gonic/gin"
	"github.com/google/uuid"
)

type BillsHandler struct {
	Store *store.BillStore
}

func NewBills(s *store.BillStore) *BillsHandler {
	return &BillsHandler{Store: s}
}

type createBillRequest struct {
	FileName string         `json:"file_name"`
	Purpose  string         `json:"purpose"`
	Fields   map[string]any `json:"fields"`
}

func strField(fields map[string]any, key string) string {
	if v, ok := fields[key].(string); ok {
		return strings.TrimSpace(v)
	}
	return ""
}

func (h *BillsHandler) Create(c *gin.Context) {
	requestID := c.GetString("request_id")

	var req createBillRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, model.ErrorResponse{
			RequestID: requestID, Error: "invalid JSON body", Code: "BAD_REQUEST",
		})
		return
	}
	if req.Fields == nil {
		req.Fields = map[string]any{}
	}

	amount := 0.0
	if v, ok := req.Fields["amount"].(float64); ok {
		amount = v
	}

	bill := model.Bill{
		ID:        uuid.New().String(),
		CreatedAt: time.Now().UTC(),
		FileName:  req.FileName,
		Purpose:   strings.TrimSpace(req.Purpose),
		DocType:   strField(req.Fields, "doc_type"),
		Title:     strField(req.Fields, "title"),
		BillNo:    strField(req.Fields, "bill_no"),
		Date:      strField(req.Fields, "date"),
		Amount:    amount,
		Fields:    req.Fields,
	}
	if bill.Purpose == "" {
		bill.Purpose = bill.Title
	}

	if err := h.Store.Add(bill); err != nil {
		c.JSON(http.StatusInternalServerError, model.ErrorResponse{
			RequestID: requestID, Error: "failed to save bill", Code: "STORE_FAILED",
		})
		return
	}
	c.PureJSON(http.StatusCreated, bill)
}

func (h *BillsHandler) List(c *gin.Context) {
	requestID := c.GetString("request_id")
	bills, err := h.Store.List()
	if err != nil {
		c.JSON(http.StatusInternalServerError, model.ErrorResponse{
			RequestID: requestID, Error: "failed to read bills", Code: "STORE_FAILED",
		})
		return
	}
	c.PureJSON(http.StatusOK, gin.H{"bills": bills, "count": len(bills)})
}

func (h *BillsHandler) Delete(c *gin.Context) {
	requestID := c.GetString("request_id")
	found, err := h.Store.Delete(c.Param("id"))
	if err != nil {
		c.JSON(http.StatusInternalServerError, model.ErrorResponse{
			RequestID: requestID, Error: "failed to delete bill", Code: "STORE_FAILED",
		})
		return
	}
	if !found {
		c.JSON(http.StatusNotFound, model.ErrorResponse{
			RequestID: requestID, Error: "bill not found", Code: "NOT_FOUND",
		})
		return
	}
	c.Status(http.StatusNoContent)
}
