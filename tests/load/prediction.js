import { sleep } from 'k6';
import { predict, readProject, summaryTrendStats } from './client.js';

const vus = Number(__ENV.LOAD_VUS || 1);
const scenario = __ENV.LOAD_DURATION
  ? { executor: 'constant-vus', vus, duration: __ENV.LOAD_DURATION }
  : { executor: 'per-vu-iterations', vus, iterations: Number(__ENV.LOAD_ITERATIONS || 100), maxDuration: '20m' };
export const options = { scenarios: { predictions: scenario }, summaryTrendStats,
  thresholds: { unexpected_errors: ['rate<0.01'], checks: ['rate==1'], rest_ms: ['p(95)<=200'],
    prediction_ms: [vus <= 1 ? 'p(95)<=1000' : 'p(95)<=2000'] } };

export default function () {
  predict();
  if (__ITER % 10 === 0) readProject();
  sleep(0.65);
}
