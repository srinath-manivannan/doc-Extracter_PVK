/**
 * k6 burst test: N users all upload a document at the same moment.
 * The server's OCR queue (OCR_CONCURRENCY) processes them safely —
 * the proof is 0 failures with every request eventually served.
 *
 * Run 100 users (no k6 install needed):
 *
 *   docker run --rm -i --network host -v "$PWD":/test grafana/k6 run \
 *     -e API=http://localhost:8080 -e USERS=100 /test/examples/k6-100users.js
 *
 * Watch the server console in another terminal:  npm run logs
 * Every upload prints: UPLOAD RECEIVED file=… size=… size_bytes=…
 */
import http from 'k6/http';
import { check } from 'k6';

const img = open('/test/examples/sample-ticket.webp', 'b');
const API = __ENV.API || 'http://localhost:8080';
const USERS = __ENV.USERS ? parseInt(__ENV.USERS) : 100;

export const options = {
  scenarios: {
    burst: {
      executor: 'shared-iterations',
      vus: USERS,          // all users start simultaneously
      iterations: USERS,   // one upload each
      maxDuration: '30m',
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],
    checks: ['rate>0.99'],
  },
  summaryTrendStats: ['min', 'avg', 'med', 'p(90)', 'p(95)', 'max'],
};

export default function () {
  const payload = { file: http.file(img, 'sample-ticket.webp', 'image/webp') };
  // long timeout: queued requests wait their turn, they don't fail
  const res = http.post(`${API}/api/v1/extract`, payload, { timeout: '1500s' });

  check(res, {
    'HTTP 200': (r) => r.status === 200,
    'text extracted': (r) => (r.json('text') || '').length > 10,
    'fields present': (r) => r.json('fields') !== undefined,
  });
}
