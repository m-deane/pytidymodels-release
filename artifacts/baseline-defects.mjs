/**
 * Baseline defect proof. Exit 0 only while the pre-fix defects are still in source.
 * Run this before editing. A later closure-checks.mjs expects the opposite.
 */
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const read = (rel) => readFileSync(resolve(root, rel), 'utf8');

const failures = [];
function expect(name, cond) {
  if (!cond) failures.push(name);
}

const executor = read('react-dashboard/backend/services/workflow_executor.py');
expect(
  'resolver is membership-only',
  executor.includes('if primary and primary in all_metrics:') &&
    executor.includes('return all_metrics[0] if all_metrics else default'),
);

const panel = read('react-dashboard/frontend/src/components/workflow/TuningConfigPanel.tsx');
expect(
  'tuning select writes only primaryMetric',
  panel.includes('onChange={(value) => setWorkflowSetConfig({ primaryMetric: value })}'),
);

const store = read('react-dashboard/frontend/src/store/resultsStore.ts');
expect('preferServerTestMetric returns 0', store.includes('return 0;') && store.includes('if (recomputed) return recomputed;'));

const tune = read('py_tune/tune.py');
expect('select_best exact metric match', tune.includes('self.metrics[self.metrics["metric"] == metric]'));

if (failures.length) {
  console.error('BASELINE UNEXPECTEDLY CLEAN:\n' + failures.map((f) => '- ' + f).join('\n'));
  process.exit(1);
}
console.log('BASELINE DEFECTS PRESENT');
console.log('- _resolve_primary_metric ignores a chosen primary that is not in metrics.all');
console.log('- TuningConfigPanel primary select does not add the metric to metrics');
console.log('- preferServerTestMetric drops a genuine 0 and returns 0 when nothing matches');
console.log('- select_best matches the metric name exactly');
