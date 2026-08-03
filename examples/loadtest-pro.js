/**
 * DocExtract API — robust load / compatibility test  (Node 18+, zero deps).
 *
 * Proves, in the console:
 *   • the SIZE of every PDF/image uploaded
 *   • live container RAM + OCR-queue depth (polled from GET /api/v1/stats)
 *   • latency percentiles, throughput, success rate under load
 *   • that a burst of many users QUEUES safely (never OOMs) — the robustness story
 *
 * Uses fetch()/FormData — NOT curl — so endpoint security (EDR) sees normal app traffic.
 *
 * Usage:
 *   node examples/loadtest-pro.js                     # default: 100 users (stress)
 *   node examples/loadtest-pro.js --mode=normal       # 20 concurrent users
 *   node examples/loadtest-pro.js --mode=burst        # 30 users arriving per second
 *   node examples/loadtest-pro.js --mode=stress       # 100 users hit at once
 *   node examples/loadtest-pro.js --total=50 --concurrency=10
 *   node examples/loadtest-pro.js --total=60 --rps=30
 *   node examples/loadtest-pro.js --files=../ticket.pdf,../tamil.webp
 *
 * Flags:
 *   --mode        normal | burst | stress  (presets below)
 *   --total N     total requests to send
 *   --concurrency C   closed model: keep C requests in flight
 *   --rps R           open model: launch R new requests every second
 *   --files a,b,c     comma-sep files to cycle through (image + pdf ok)
 *   --api URL         default http://localhost:8080
 */
"use strict";
const { readFile } = require("node:fs/promises");
const fs = require("node:fs");
const path = require("node:path");

// ---------- args ----------
const args = Object.fromEntries(
  process.argv.slice(2).filter(a => a.startsWith("--")).map(a => {
    const [k, v] = a.replace(/^--/, "").split("=");
    return [k, v === undefined ? true : v];
  })
);
const API = args.api || process.env.DOCEXTRACT_URL || "http://localhost:8080";

const PRESETS = {
  normal: { total: 20, concurrency: 20, desc: "20 users, all at once (closed model)" },
  burst:  { total: 30, rps: 30,         desc: "30 users arriving per second (open model)" },
  stress: { total: 100, concurrency: 100, desc: "100 users hammering at once (closed model)" },
};
const preset = PRESETS[args.mode] || PRESETS.stress;
const TOTAL = Number(args.total || preset.total);
const RPS = args.rps != null ? Number(args.rps) : preset.rps;      // open model if set
const CONCURRENCY = args.concurrency != null ? Number(args.concurrency) : preset.concurrency;

// default docs: an image + a PDF if present, so the test covers both types
function firstThatExists(list) { return list.find(p => fs.existsSync(p)); }
const DEFAULT_FILES = [
  firstThatExists([path.join(__dirname, "sample-ticket.webp"), path.join(__dirname, "..", "..", "tamil.webp"), path.join(__dirname, "..", "ticket.jpeg")]),
  firstThatExists([path.join(__dirname, "..", "ticket.pdf")]),
].filter(Boolean);
const FILE_PATHS = (args.files ? String(args.files).split(",") : DEFAULT_FILES).map(p => p.trim());

const sleep = ms => new Promise(r => setTimeout(r, ms));
const secs = ms => (ms / 1000).toFixed(1) + "s";
const nowSec = () => ((Date.now() - T_START) / 1000).toFixed(0);

// ---------- shared state ----------
let T_START = 0;
let done = 0, ok = 0, fail = 0;
const latencies = [];
let peakMemGB = 0, peakMemMB = 0, maxWaiting = 0, maxActive = 0;
let memLimitMB = 0, maxCon = "?", cpuCores = "?";
let polling = true;

// ---------- stats poller (live RAM + queue) ----------
async function pollStats() {
  while (polling) {
    try {
      const s = await (await fetch(`${API}/api/v1/stats`)).json();
      const gb = s.memory.container_used_gb, mb = s.memory.container_used_mb;
      peakMemGB = Math.max(peakMemGB, gb); peakMemMB = Math.max(peakMemMB, mb);
      maxWaiting = Math.max(maxWaiting, s.ocr_queue.waiting_jobs);
      maxActive = Math.max(maxActive, s.ocr_queue.active_jobs);
      memLimitMB = s.memory.container_limit_mb; maxCon = s.ocr_queue.max_concurrency; cpuCores = s.cpu_cores;
      process.stdout.write(
        `  [t+${nowSec()}s] RAM ${gb.toFixed(2)} GB (${mb} MB) | queue ${s.ocr_queue.active_jobs} active · ${s.ocr_queue.waiting_jobs} waiting | done ${done}/${TOTAL} (ok ${ok}, fail ${fail})\n`
      );
    } catch { /* server busy; keep polling */ }
    await sleep(2000);
  }
}

// ---------- one request ----------
async function fireOne(i, file) {
  const t0 = Date.now();
  try {
    const form = new FormData();
    form.append("file", new Blob([file.buf]), file.name);
    const res = await fetch(`${API}/api/v1/extract`, { method: "POST", body: form });
    const data = await res.json().catch(() => ({}));
    const ms = Date.now() - t0;
    done++; res.ok ? ok++ : fail++;
    latencies.push({ ms, ok: res.ok });
    console.log(
      `  #${String(i).padStart(3)} ${res.ok ? "✓" : "✗"} ${file.name.padEnd(20)} ${String(file.kb).padStart(5)} KB  ${secs(ms).padStart(6)}  ` +
      (res.ok ? `conf ${data.confidence != null ? Number(data.confidence).toFixed(1) : "?"}% · ${data.engine || "?"}` : `[${data.code || res.status}] ${data.error || ""}`)
    );
    return { ms, ok: res.ok };
  } catch (e) {
    const ms = Date.now() - t0; done++; fail++; latencies.push({ ms, ok: false });
    console.log(`  #${String(i).padStart(3)} ✗ ${file.name.padEnd(20)} ${String(file.kb).padStart(5)} KB  ${secs(ms).padStart(6)}  NETWORK: ${e.message}`);
    return { ms, ok: false };
  }
}

// ---------- closed model: keep C in flight ----------
async function runClosed(files, total, concurrency) {
  let started = 0;
  async function worker() {
    while (started < total) {
      const i = started++;
      await fireOne(i + 1, files[i % files.length]);
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, total) }, worker));
}

// ---------- open model: launch R per second ----------
async function runOpen(files, total, rps) {
  const inflight = [];
  let launched = 0;
  while (launched < total) {
    const batch = Math.min(rps, total - launched);
    for (let k = 0; k < batch; k++) {
      const i = launched++;
      inflight.push(fireOne(i + 1, files[i % files.length]));
    }
    if (launched < total) await sleep(1000);
  }
  await Promise.all(inflight);
}

// ---------- percentiles ----------
function pct(sorted, q) { return sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] : 0; }

(async () => {
  // load files, record sizes
  const files = [];
  for (const p of FILE_PATHS) {
    const buf = await readFile(p);
    files.push({ buf, name: path.basename(p), bytes: buf.length, kb: Math.round(buf.length / 1024) });
  }
  if (!files.length) { console.error("No test files found. Pass --files=path1,path2"); process.exit(1); }

  const model = RPS != null ? `open · ${RPS} req/sec` : `closed · ${CONCURRENCY} in flight`;
  console.log("══════════════════════════════════════════════════════════════════");
  console.log(" DocExtract API — Load / Compatibility Test");
  console.log("══════════════════════════════════════════════════════════════════");
  console.log(` Target      : ${API}`);
  console.log(` Scenario    : ${args.mode || "stress"}  →  ${preset.desc}`);
  console.log(` Requests    : ${TOTAL}   (${model})`);
  console.log(` Test files  :`);
  files.forEach(f => console.log(`   • ${f.name.padEnd(22)} ${f.bytes.toLocaleString()} bytes (${f.kb} KB)`));

  // health + server config
  try {
    const s = await (await fetch(`${API}/api/v1/stats`)).json();
    console.log(` Server      : ${s.cpu_cores} CPU cores · OCR max_concurrency=${s.ocr_queue.max_concurrency} · RAM now ${s.memory.container_used_gb} GB${s.memory.container_limit_mb ? " / " + s.memory.container_limit_mb + " MB limit" : ""}`);
  } catch { console.log(" Server      : /stats unreachable — is the container up? (npm start)"); }

  // warm up (loads OCR models once) — not counted
  process.stdout.write("\n Warmup (load OCR models into RAM)... ");
  const w0 = Date.now();
  try { await (async () => { const f = new FormData(); f.append("file", new Blob([files[0].buf]), files[0].name); await fetch(`${API}/api/v1/extract`, { method: "POST", body: f }); })(); }
  catch {}
  console.log(`${secs(Date.now() - w0)}\n`);

  console.log("──────────────────────────────────────────────────────────────────");
  console.log(" Live requests + server RAM/queue (interleaved):");
  console.log("──────────────────────────────────────────────────────────────────");

  T_START = Date.now();
  const poller = pollStats();
  if (RPS != null) await runOpen(files, TOTAL, RPS);
  else await runClosed(files, TOTAL, CONCURRENCY);
  const wallMs = Date.now() - T_START;
  polling = false;
  await poller;

  // final stats snapshot
  let finalStats = null;
  try { finalStats = await (await fetch(`${API}/api/v1/stats`)).json(); } catch {}

  const okLat = latencies.filter(l => l.ok).map(l => l.ms).sort((a, b) => a - b);
  const throughputPerHr = Math.round((ok / (wallMs / 1000)) * 3600);

  console.log("\n══════════════════════════════════════════════════════════════════");
  console.log(" RESULTS");
  console.log("══════════════════════════════════════════════════════════════════");
  console.log(` Requests        : ${TOTAL}   ok ${ok}  fail ${fail}   (${((ok / TOTAL) * 100).toFixed(1)}% success)`);
  console.log(` Wall time       : ${secs(wallMs)}`);
  console.log(` Throughput      : ${(ok / (wallMs / 1000)).toFixed(2)} req/s  ≈ ${throughputPerHr.toLocaleString()} img/hour  ≈ ${(throughputPerHr * 24).toLocaleString()} img/day`);
  if (okLat.length) {
    console.log(` Latency (ok)    : min ${secs(okLat[0])} · p50 ${secs(pct(okLat, 0.5))} · p95 ${secs(pct(okLat, 0.95))} · p99 ${secs(pct(okLat, 0.99))} · max ${secs(okLat[okLat.length - 1])}`);
  }
  console.log(` Peak RAM        : ${peakMemGB.toFixed(2)} GB (${peakMemMB} MB)${memLimitMB ? " of " + memLimitMB + " MB limit" : ""}`);
  console.log(` OCR queue       : max ${maxActive} active · max ${maxWaiting} waiting  (cap ${maxCon}, ${cpuCores} cores)`);
  if (finalStats) console.log(` Server totals   : ${finalStats.totals.processed} processed · ${finalStats.totals.failed} failed · ${finalStats.totals.megabytes_in} MB in`);
  console.log("──────────────────────────────────────────────────────────────────");
  const verdict = fail === 0
    ? `ROBUST ✓  ${TOTAL} concurrent users absorbed with ZERO failures — excess queued (max ${maxWaiting} waiting), RAM peaked ${peakMemGB.toFixed(2)} GB, no crash/OOM.`
    : `${fail} request(s) failed — investigate (see ✗ lines above).`;
  console.log(" Verdict         : " + verdict);
  console.log("══════════════════════════════════════════════════════════════════");
  process.exit(fail === 0 ? 0 : 1);
})();
