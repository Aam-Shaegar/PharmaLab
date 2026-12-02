import { sleep } from 'k6';
import { batch, predict, readProject, summaryTrendStats } from './client.js';

export const options = { scenarios: {
  queued: { executor: 'shared-iterations', vus: 1, iterations: 1, exec: 'queued', maxDuration: '30m' },
  interactive: { executor: 'constant-vus', vus: 3, duration: '45s', exec: 'interactive' }
}, summaryTrendStats, thresholds: { unexpected_errors: ['rate<0.01'], checks: ['rate==1'], completed_batches: ['count==1'],
  prediction_ms: ['p(95)<=2000'], rest_ms: ['p(95)<=200'] } };

export function queued() { batch(1000); }
export function interactive() {
  predict();
  if (__ITER % 10 === 0) readProject();
  sleep(0.65);
}
