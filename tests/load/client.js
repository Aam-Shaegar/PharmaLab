import http from 'k6/http';
import { check, fail, sleep } from 'k6';
import { Counter, Rate, Trend } from 'k6/metrics';

export const base = __ENV.BASE_URL || 'http://localhost:8080';
export const unexpected = new Rate('unexpected_errors');
export const predictions = new Trend('prediction_ms', true);
export const completedBatches = new Counter('completed_batches');
const batchDuration = new Trend('batch_completion_ms', true);
export const reads = new Trend('rest_ms', true);
export const summaryTrendStats = ['avg', 'min', 'med', 'p(95)', 'p(99)', 'max'];
const accounts = JSON.parse(open(__ENV.LOAD_ACCOUNTS || './accounts.local.json'));
const molecules = ['CCO', 'CC(=O)O', 'c1ccccc1', 'CC(=O)C', 'CCOC', 'Oc1ccccc1', 'C1CCCCC1', 'CC(O)C'];
let current;

function accepted(response, statuses, operation, validate = () => true) {
  const ok = check(response, { [operation]: (r) => statuses.includes(r.status) && validate(r) });
  unexpected.add(!ok, { operation });
  if (!ok) {
    const error = response.headers['Content-Type']?.includes('application/json') ? response.json('error.code') : null;
    fail(operation + ' HTTP ' + response.status + (error ? ' ' + error : ''));
  }
  return response;
}

export function session() {
  if (!current?.project) {
    const account = accounts[__VU - 1];
    if (!account?.email || !account.password) throw new Error('Provide one test account per virtual user');
    const auth = accepted(http.post(base + '/api/v1/auth/login', JSON.stringify(account), {
      headers: { Origin: base, 'Content-Type': 'application/json' }, tags: { name: 'login' }
    }), [200], 'login');
    current = { csrf: auth.json('csrf_token'), cookies: auth.cookies };
    const project = accepted(request('POST', '/projects', { name: 'Load study ' + uuid(), description: '' },
                                     'create_project'), [200, 201], 'create_project');
    current.project = project.json('id');
  }
  return current;
}

function uuid() {
  return crypto.randomUUID();
}

export function request(method, path, body, name, extra = {}) {
  const headers = { 'Content-Type': 'application/json', Origin: base, 'X-CSRF-Token': current.csrf, ...extra };
  for (const [key, values] of Object.entries(current.cookies)) http.cookieJar().set(base, key, values[0].value);
  return http.request(method, base + '/api/v1' + path,
    typeof body === 'string' ? body : body == null ? null : JSON.stringify(body),
    { headers, tags: { name }, timeout: '70s' });
}

export function predict() {
  const s = session();
  const response = request('POST', '/projects/' + s.project + '/predictions',
    { smiles: molecules[(__ITER + __VU) % molecules.length], property_id: 'aqueous_solubility',
      include_uncertainty: true, include_similarity: true }, 'predict', { 'Idempotency-Key': uuid() });
  predictions.add(response.timings.duration);
  accepted(response, [200, 201], 'predict', r => Number.isFinite(r.json('prediction')));
}

export function readProject() {
  const r = request('GET', '/projects/' + session().project, null, 'read_project');
  reads.add(r.timings.duration);
  accepted(r, [200], 'read_project');
}

export function batch(size) {
  const s = session();
  const rows = ['id,smiles'];
  for (let i = 0; i < size; i++) rows.push(i + ',' + molecules[i % molecules.length]);
  const started = Date.now();
  const r = accepted(request('POST', '/projects/' + s.project + '/batch-jobs', rows.join('\n'), 'upload',
    { 'Content-Type': 'text/csv', 'Idempotency-Key': uuid() }), [202], 'upload');
  const id = r.json('id') || r.json('job_id');
  const end = Date.now() + 30 * 60 * 1000;
  while (Date.now() < end) {
    sleep(2);
    const job = accepted(request('GET', '/jobs/' + id, null, 'poll'), [200], 'poll').json();
    if (['COMPLETED', 'FAILED', 'CANCELLED'].includes(job.status)) {
      const ok = job.status === 'COMPLETED' && job.total === size && job.succeeded === size;
      if (!check(job, { complete_rows: () => ok })) fail('Batch row accounting failed for ' + size);
      const exported = accepted(request('GET', '/jobs/' + id + '/export?format=csv', null, 'export'),
                                [200], 'export');
      const records = exported.body.trimEnd().split('\n').slice(1);
      const ids = new Set(records.map(line => line.split(',', 1)[0]));
      if (!check(ids, { complete_export: () => records.length === size &&
          ids.size === size && rows.slice(1).every(row => ids.has(row.split(',', 1)[0])) }))
        fail('Exported IDs differ from input for ' + size);
      completedBatches.add(1);
      batchDuration.add(Date.now() - started, { size: String(size) });
      return;
    }
  }
  fail('Batch exceeded the time budget');
}
