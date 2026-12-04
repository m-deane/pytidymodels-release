/**
 * Source-level closure checks. Exit 0 when the implemented contracts are present.
 * This does not replace vitest or pytest. Those were not run.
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
expect('canonical primary wins', executor.includes('if canon_primary:') && executor.includes('return canon_primary'));
expect('no membership-only primary gate', !executor.includes('if primary and primary in all_metrics:'));

const panel = read('react-dashboard/frontend/src/components/workflow/TuningConfigPanel.tsx');
expect('primary adds to metrics', panel.includes('workflowSetConfig.metrics.includes(value)'));

const store = read('react-dashboard/frontend/src/store/resultsStore.ts');
expect('genuine zero kept', store.includes("typeof recomputed === 'number'"));
expect('missing is null', store.includes("provenance: 'missing'"));
expect('no fabricated test zero', !store.includes('return 0;\n    };'));

const backtest = read('react-dashboard/backend/api/routes/backtest.py');
expect('dm route calls diebold_mariano_test', backtest.includes('diebold_mariano_test('));
expect('dm route does not call fold t as the result', !backtest.includes('return results_obj.test_model_significance('));

const safe = read('react-dashboard/frontend/src/components/charts/SafePlot.tsx');
expect('omitted modebar becomes true on coarse', safe.includes('callerConfig?.displayModeBar === undefined') && safe.includes('mergedConfig.displayModeBar = true'));

const gen = read('react-dashboard/frontend/src/utils/codeGenerator.ts');
expect('vfold seed emitted', gen.includes('vfold_cv(train_data, v=${folds}, seed=${seed})'));
expect('nested min_group_size emitted', gen.includes('min_group_size=${wfConfig.minGroupSize ?? 30}'));

if (failures.length) {
  console.error(failures.join('\n'));
  process.exit(1);
}
console.log('CLOSURE SOURCE CHECKS PASSED');
console.log('vitest, pytest, lint, build, and browser checks were not executed');
