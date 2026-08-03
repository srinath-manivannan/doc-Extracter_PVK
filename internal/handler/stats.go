package handler

import (
	"net/http"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/gin-gonic/gin"
)

var (
	startTime      = time.Now()
	activeJobs     atomic.Int64
	waitingJobs    atomic.Int64
	totalProcessed atomic.Int64
	totalFailed    atomic.Int64
	totalBytes     atomic.Int64
)

// containerMemory reads the cgroup accounting the kernel keeps for this
// container — the same number `docker stats` shows.
func containerMemory() (usedBytes int64, limitBytes int64) {
	readInt := func(path string) int64 {
		data, err := os.ReadFile(path)
		if err != nil {
			return 0
		}
		s := strings.TrimSpace(string(data))
		if s == "max" {
			return 0
		}
		n, _ := strconv.ParseInt(s, 10, 64)
		return n
	}
	// cgroup v2, then v1
	if used := readInt("/sys/fs/cgroup/memory.current"); used > 0 {
		return used, readInt("/sys/fs/cgroup/memory.max")
	}
	return readInt("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
		readInt("/sys/fs/cgroup/memory/memory.limit_in_bytes")
}

func mb(b int64) float64 { return float64(b) / (1 << 20) }

func (h *Handler) Stats(c *gin.Context) {
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	used, limit := containerMemory()

	resp := gin.H{
		"uptime_seconds": int64(time.Since(startTime).Seconds()),
		"memory": gin.H{
			"container_used_mb":  round1(mb(used)),
			"container_used_gb":  round2(mb(used) / 1024),
			"container_limit_mb": round1(mb(limit)),
			"go_process_heap_mb": round1(mb(int64(ms.HeapAlloc))),
		},
		"cpu_cores": runtime.NumCPU(),
		"ocr_queue": gin.H{
			"max_concurrency": ocrConcurrency(),
			"active_jobs":     activeJobs.Load(),
			"waiting_jobs":    waitingJobs.Load(),
		},
		"totals": gin.H{
			"processed":    totalProcessed.Load(),
			"failed":       totalFailed.Load(),
			"bytes_in":     totalBytes.Load(),
			"megabytes_in": round2(mb(totalBytes.Load())),
		},
	}
	c.PureJSON(http.StatusOK, resp)
}

func round1(v float64) float64 { return float64(int64(v*10+0.5)) / 10 }
func round2(v float64) float64 { return float64(int64(v*100+0.5)) / 100 }
