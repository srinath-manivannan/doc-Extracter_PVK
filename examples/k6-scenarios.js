/**
 * Two-phase capacity test:
 *
 *   Phase 1  normal_20 : 20 users arriving steadily (1 every 6s over 2 min)
 *                        — realistic office usage
 *   Phase 2  spike_30  : 30 users all arriving within ONE second
 *                        — worst-case burst, fired after phase 1 drains
 *
 * Per-phase latency stats appear separately in the summary.
 * Watch RAM/queue live:  http://localhost:8080/stats  +  npm run monitor
 *
 * Run:
 *   docker run --rm -i --network host -v "$PWD":/test grafana/k6 run \
 *     -e API=http://localhost:8080 /test/examples/k6-scenarios.js
 */
import http from 'k6/http';
import { check } from 'k6';

const img = open('/test/examples/sample-ticket.webp', 'b');
const API = __ENV.API || 'http://localhost:8080';

export const options = {
  scenarios: {
    normal_20: {
      executor: 'constant-arrival-rate',
      rate: 10, timeUnit: '1m',   // one new user every 6 seconds
      duration: '2m',             // => 20 users total
      preAllocatedVUs: 25,
      gracefulStop: '15m',        // let queued requests finish, don't cut them
      exec: 'upload',
      tags: { phase: 'normal_20' },
    },
    spike_30: {
      executor: 'per-vu-iterations',
      vus: 30, iterations: 1,     // 30 users in the same second
      startTime: '2m40s',         // fire after the normal phase drains
      maxDuration: '25m',
      exec: 'upload',
      tags: { phase: 'spike_30' },
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],
    checks: ['rate>0.99'],
    'http_req_duration{phase:normal_20}': ['p(95)<120000'],  // normal: p95 under 2 min
    'http_req_duration{phase:spike_30}': ['p(95)<600000'],   // spike: p95 under 10 min
  },
  summaryTrendStats: ['min', 'avg', 'med', 'p(90)', 'p(95)', 'max'],
};

export function upload() {
  const payload = { file: http.file(img, 'sample-ticket.webp', 'image/webp') };
  const res = http.post(`${API}/api/v1/extract`, payload, { timeout: '1500s' });
  check(res, {
    'HTTP 200': (r) => r.status === 200,
    'text extracted': (r) => (r.json('text') || '').length > 10,
  });
}
