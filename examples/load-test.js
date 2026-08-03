/**
 * DocExtract API load test (Node 18+, zero dependencies).
 *
 *   node examples/load-test.js [image] [apiUrl]
 *
 * Measures per-request latency and throughput at several concurrency
 * levels, then extrapolates daily capacity. Uses fetch (not curl) so
 * endpoint-security tools see ordinary application traffic.
 */
const { readFile } = require("node:fs/promises");
const path = require("node:path");

const IMAGE = process.argv[2] || path.join(__dirname, "..", "..", "tamil.webp");
const API = process.argv[3] || process.env.DOCEXTRACT_URL || "http://localhost:8080";

async function one(buf, name) {
  const t0 = Date.now();
  try {
    const form = new FormData();
    form.append("file", new Blob([buf]), name);
    const res = await fetch(`${API}/api/v1/extract`, { method: "POST", body: form });
    const data = await res.json();
    return { ms: Date.now() - t0, ok: res.ok, conf: data.confidence ?? 0 };
  } catch (e) {
    return { ms: Date.now() - t0, ok: false, err: e.message };
  }
}

async function batch(buf, name, count, concurrency) {
  const results = [];
  let started = 0;
  async function worker() {
    while (started < count) {
      started++;
      results.push(await one(buf, name));
    }
  }
  const t0 = Date.now();
  await Promise.all(Array.from({ length: Math.min(concurrency, count) }, worker));
  return { results, wallMs: Date.now() - t0 };
}

function stats(results) {
  const ok = results.filter(r => r.ok).map(r => r.ms).sort((a, b) => a - b);
  if (!ok.length) return null;
  const pick = q => ok[Math.min(ok.length - 1, Math.floor(q * ok.length))];
  return {
    n: results.length,
    okCount: ok.length,
    min: ok[0],
    avg: Math.round(ok.reduce((s, v) => s + v, 0) / ok.length),
    p95: pick(0.95),
    max: ok[ok.length - 1],
  };
}

(async () => {
  const buf = await readFile(IMAGE);
  console.log(`Load test → ${API}`);
  console.log(`Image: ${path.basename(IMAGE)} (${(buf.length / 1024).toFixed(0)} KB)\n`);

  process.stdout.write("Warmup (models into memory)... ");
  const w = await one(buf, "warmup.webp");
  console.log(`${(w.ms / 1000).toFixed(1)}s\n`);

  const plans = [
    { label: "Sequential  (c=1)", count: 5, c: 1 },
    { label: "Concurrent  (c=2)", count: 4, c: 2 },
    { label: "Concurrent  (c=3)", count: 3, c: 3 },
  ];

  console.log("Scenario           | reqs | ok | min    | avg    | p95    | max    | imgs/hour");
  console.log("-------------------|------|----|--------|--------|--------|--------|----------");

  let bestPerHour = 0;
  for (const p of plans) {
    const { results, wallMs } = await batch(buf, "load.webp", p.count, p.c);
    const s = stats(results);
    if (!s) { console.log(`${p.label} | ALL FAILED`); continue; }
    const perHour = Math.round((s.okCount / (wallMs / 1000)) * 3600);
    bestPerHour = Math.max(bestPerHour, perHour);
    const f = ms => (ms / 1000).toFixed(1).padStart(5) + "s";
    console.log(
      `${p.label.padEnd(19)}| ${String(s.n).padEnd(5)}| ${String(s.okCount).padEnd(3)}| ${f(s.min)} | ${f(s.avg)} | ${f(s.p95)} | ${f(s.max)} | ${perHour}`
    );
  }

  console.log(`\nBest sustained throughput : ${bestPerHour} images/hour`);
  console.log(`Extrapolated daily (24h)  : ${(bestPerHour * 24).toLocaleString()} images/day`);
  console.log(`Target                    : 1,000 images/day`);
  console.log(`Headroom                  : ${((bestPerHour * 24) / 1000).toFixed(1)}x`);
})();
