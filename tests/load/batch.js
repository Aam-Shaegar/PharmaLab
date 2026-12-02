import { batch, summaryTrendStats } from './client.js';

export const options = { scenarios: { batches: { executor: 'shared-iterations', vus: 1, iterations: 3,
  maxDuration: '90m' } }, summaryTrendStats, thresholds: { unexpected_errors: ['rate==0'], checks: ['rate==1'],
  iterations: ['count==3'], completed_batches: ['count==3'],
  'batch_completion_ms{size:100}': ['min>0'], 'batch_completion_ms{size:1000}': ['min>0'],
  'batch_completion_ms{size:10000}': ['min>0'] } };

export default function () {
  batch([100, 1000, 10000][__ITER]);
}
