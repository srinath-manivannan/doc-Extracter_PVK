package extractor

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

func PreprocessImage(inputPath string) (string, error) {
	ext := strings.ToLower(filepath.Ext(inputPath))

	if ext == ".heic" || ext == ".heif" {
		convertedPath := strings.TrimSuffix(inputPath, ext) + ".png"
		cmd := exec.Command("convert", inputPath, convertedPath)
		if err := cmd.Run(); err != nil {
			return inputPath, nil
		}
		inputPath = convertedPath
	}

	dir := filepath.Dir(inputPath)
	base := strings.TrimSuffix(filepath.Base(inputPath), filepath.Ext(inputPath))
	outputPath := filepath.Join(dir, base+"_processed.png")

	cmd := exec.Command("convert", inputPath,
		"-resize", "300%",
		"-modulate", "100,0,100",
		"-normalize",
		"-unsharp", "0x2+1.0+0",
		"-threshold", "50%",
		outputPath,
	)

	if err := cmd.Run(); err != nil {
		return inputPath, nil
	}

	if _, err := os.Stat(outputPath); err == nil {
		return outputPath, nil
	}

	return inputPath, nil
}

func CleanupPreprocessed(path, originalPath string) {
	if path != originalPath {
		os.Remove(path)
	}
}
