package main

import (
	"log/slog"
	"os"

	"github.com/docextract-api/internal/handler"
	"github.com/docextract-api/internal/middleware"
	"github.com/docextract-api/internal/store"
	"github.com/gin-gonic/gin"
)

func main() {
	logger := slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo}))
	slog.SetDefault(logger)

	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}

	apiKey := os.Getenv("API_KEY")

	uploadDir := os.Getenv("UPLOAD_DIR")
	if uploadDir == "" {
		uploadDir = "/tmp/docextract-uploads"
	}
	os.MkdirAll(uploadDir, 0755)

	gin.SetMode(gin.ReleaseMode)

	r := gin.New()
	r.Use(gin.Recovery())
	r.Use(middleware.RequestID())
	r.Use(middleware.Logger(logger))
	r.Use(middleware.CORS())

	dataDir := os.Getenv("DATA_DIR")
	if dataDir == "" {
		dataDir = "/app/data"
	}
	billStore, err := store.New(dataDir)
	if err != nil {
		logger.Error("bill store init failed", "error", err)
		os.Exit(1)
	}

	h := handler.New(uploadDir)
	bh := handler.NewBills(billStore)

	r.GET("/health", h.Health)
	r.StaticFile("/", "/app/static/index.html")
	r.StaticFile("/bills", "/app/static/bills.html")
	r.StaticFile("/stats", "/app/static/stats.html")

	api := r.Group("/api/v1")
	api.Use(middleware.APIKey(apiKey))
	{
		api.POST("/extract", h.Extract)
		api.GET("/stats", h.Stats)
		api.GET("/bills", bh.List)
		api.POST("/bills", bh.Create)
		api.DELETE("/bills/:id", bh.Delete)
	}

	logger.Info("server starting", "port", port, "api_key_set", apiKey != "")
	if err := r.Run(":" + port); err != nil {
		logger.Error("server failed", "error", err)
		os.Exit(1)
	}
}
