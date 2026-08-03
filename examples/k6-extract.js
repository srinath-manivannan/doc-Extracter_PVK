/**
 * k6 load test for DocExtract API.
 *
 * Run (no k6 install needed — uses the official Docker image):
 *
 *   docker run --rm -i --network host -v "$PWD":/test grafana/k6 run \
 *     -e API=http://localhost:8080 -e VUS=2 -e DURATION=3m \
 *     /test/examples/k6-extract.js
 *
 * VUS      = concurrent virtual users (default 2)
 * DURATION = how long to sustain the load (default 3m)
 */
import http from 'k6/http';
import { check } from 'k6';

const img = open('/test/examples/sample-ticket.webp', 'b');
const API = __ENV.API || 'http://localhost:8080';

export const options = {
  scenarios: {
    ocr_load: {
      executor: 'constant-vus',
      vus: __ENV.VUS ? parseInt(__ENV.VUS) : 2,
      duration: __ENV.DURATION || '3m',
      gracefulStop: '120s',
    },
  },
  thresholds: {
    http_req_failed: ['rate<0.01'],        // <1% errors allowed
    checks: ['rate>0.99'],                 // >99% of checks must pass
  },
  summaryTrendStats: ['min', 'avg', 'p(90)', 'p(95)', 'max'],
};

export default function () {
  const payload = { file: http.file(img, 'sample-ticket.webp', 'image/webp') };
  const res = http.post(`${API}/api/v1/extract`, payload, { timeout: '180s' });

  check(res, {
    'HTTP 200': (r) => r.status === 200,
    'text extracted': (r) => (r.json('text') || '').length > 10,
    'fields present': (r) => r.json('fields') !== undefined,
    'confidence > 50%': (r) => (r.json('confidence') || 0) > 50,
  });
}
