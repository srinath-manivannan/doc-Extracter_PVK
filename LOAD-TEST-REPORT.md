# DocExtract API — Load Test Report

**Date:** 30 Jul 2026 · **Method:** Node.js fetch client (`examples/load-test.js`), real OCR requests with a 106 KB Tamil bus-ticket image against the production Docker image. No synthetic mocking — every request ran the full pipeline (PaddleOCR + Tesseract Tamil regions + QR scan + field extraction).

## Test machine

| | |
|---|---|
| CPU | 12 cores (x86_64) |
| RAM | 15.3 GB |
| Deployment | Docker, single container, CPU-only inference |

## Results

| Scenario | Requests | Success | Min | Avg | P95 | Max | Throughput |
|---|---|---|---|---|---|---|---|
| Sequential (c=1) | 5 | 5/5 | 8.5s | 11.7s | 12.9s | 12.9s | 309 img/hr |
| Concurrent (c=2) | 4 | 4/4 | 15.5s | 17.1s | 18.6s | 18.6s | 421 img/hr |
| Concurrent (c=3) | 3 | 3/3 | 23.0s | 23.4s | 23.7s | 23.7s | **456–522 img/hr** |

- **Zero failures** across all runs (two full test passes).
- Cold start (first request, models loading): 12.7 s once per container start; warm requests thereafter.
- Throughput scales with concurrency; per-request latency rises because OCR is CPU-bound.

## Resource usage

| Metric | Value |
|---|---|
| Container memory, idle | 0.88 GB |
| Container memory, peak (3 concurrent) | **2.0 GB** |
| CPU, peak (3 concurrent) | ~11 cores fully used (CPU-bound workload) |

## Capacity vs target

| | |
|---|---|
| Best sustained throughput | 522 images/hour |
| Extrapolated 24h capacity | **≈ 12,500 images/day** |
| Business target | 1,000 images/day |
| **Headroom on this machine** | **12.5×** |

## Hosting requirement conclusion

The workload is **CPU-bound, needs ~2 GB RAM peak**, and one mid-range machine already delivers 12× the target.

| Option | Fit for 1,000 img/day |
|---|---|
| **Oracle Cloud Always Free — A1 Flex, 4 ARM OCPU / 24 GB** | ✅ **Recommended.** Even assuming ARM cores run ~2× slower than the test machine per request (~20–30 s/img sequential), capacity is ≈ 3,000–4,300 img/day = 3–4× target. RAM (24 GB) is 12× the observed peak. Cost: ₹0 forever. |
| Any VPS ≥ 2 vCPU / 4 GB RAM | ✅ Minimum viable (≈ 2,500+ img/day); 4 vCPU / 8 GB comfortable |
| Cloudflare Workers / Pages | ❌ Cannot run the engine: 128 MB memory & no native binaries vs our 2 GB peak + system Tesseract/Paddle |
| Vercel serverless | ❌ Same class of limits (250 MB bundle, short timeouts) |

**Bottom line:** the free Oracle A1 VM exceeds the 1,000 images/day requirement with 3–4× headroom; no paid hosting is needed.

---
*Reproduce anytime:* `node examples/load-test.js <image> [apiUrl]`
