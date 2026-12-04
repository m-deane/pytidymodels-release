/**
 * BudgetSafeguards — the Execute section's always-shown "Budget & safeguards"
 * block.
 *
 * Two limits are always editable, whether or not tuning is on:
 *   - Max Model Fits: a warning threshold. The run is never stopped or
 *     shortened by it; a banner appears when the estimate is above it.
 *   - Max Grid Size: a limit on grid-search combinations per model, either
 *     Enforced (the grid is sampled down to it) or Warn only.
 *
 * The search budget (grid levels / max iterations) is shown while tuning is on
 * with at least one parameter marked to tune; otherwise one line says why it
 * is absent. The warning banners live here with the limits they refer to.
 *
 * Every field writes the same `workflowSetConfig` keys the run reads.
 */
import { AlertTriangle } from 'lucide-react';
import { Input } from '../../../components/ui/Input';
import { Switch } from '../../../components/ui/Switch';
import { HelpTooltip } from '../../../components/ui/Tooltip';
import { useWorkflowStore } from '../../../store/workflowStore';

const labelClass = 'text-xs text-[var(--on-surface-muted)]';
const noteClass = 'text-xs text-[var(--on-surface-muted)] mt-1';

function Warning({ title, children, testId }: { title: React.ReactNode; children: React.ReactNode; testId: string }) {
  return (
    <div
      role="status"
      data-testid={testId}
      className="p-3 rounded-lg bg-[var(--surface)] border border-[var(--warning)] flex items-start gap-2"
    >
      <AlertTriangle className="w-4 h-4 text-[var(--warning)] flex-shrink-0 mt-0.5" aria-hidden="true" />
      <div>
        <p className="text-sm font-medium text-[var(--warning-text)] tabular-nums">{title}</p>
        <p className="text-xs text-[var(--on-surface-muted)] mt-1">{children}</p>
      </div>
    </div>
  );
}

export function BudgetSafeguards() {
  // Whole-store subscription: the estimate depends on models, recipes and the
  // workflow-set config, and must follow every one of them.
  const { workflowSetConfig, setWorkflowSetConfig, models, getCappedFitInfo } = useWorkflowStore();
  const fitInfo = getCappedFitInfo();

  const method = workflowSetConfig.tuningMethod;
  const tuningOn = method !== 'none' && method !== 'fit_resamples';
  const tunableParams = models.filter((m) => m.enabled).flatMap((m) => m.params.filter((p) => p.tune));
  const showBudget = tuningOn && tunableParams.length > 0;
  // Methods whose budget is an iteration count (the run reads
  // `tuningMaxIterations` for them); the others read `tuningGridSize`.
  const iterative = method === 'bayes' || method === 'genetic' || method === 'sim_anneal';

  const budgetLabel =
    method === 'grid'
      ? 'Grid Levels (per parameter)'
      : method === 'bayes' || method === 'sim_anneal'
        ? 'Max Iterations'
        : method === 'genetic'
          ? 'Max Generations'
          : 'Max Evaluations';

  // Combinations of the largest single-model grid (the limit applies per model).
  const largestGrid = models
    .filter((m) => m.enabled)
    .reduce((max, m) => {
      const n = m.params.filter((p) => p.tune).length;
      return n > 0 ? Math.max(max, Math.pow(workflowSetConfig.tuningGridSize, n)) : max;
    }, 0);
  const gridOverLimit = showBudget && method === 'grid' && largestGrid > workflowSetConfig.maxGridSize;
  const estimate = fitInfo.total;

  return (
    <fieldset className="min-w-0 space-y-3" data-testid="budget-safeguards">
      <legend className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
        Budget & safeguards
      </legend>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        <div>
          <div className="mb-1 flex items-center gap-1">
            <label htmlFor="budget-max-model-fits" className={labelClass}>Max Model Fits</label>
            <HelpTooltip content="A warning threshold for the whole run. When the estimated number of model fits is above it a warning is shown here. The run is not stopped or shortened." />
          </div>
          <Input
            id="budget-max-model-fits"
            type="number"
            className="tabular-nums"
            value={workflowSetConfig.maxModelFits}
            onChange={(e) => setWorkflowSetConfig({ maxModelFits: parseInt(e.target.value) || 100 })}
            min={10}
            max={10000}
            aria-label="Maximum total model fits before warning"
          />
          <p className={noteClass}>Warn when total fits exceed this limit</p>
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between gap-2">
            <span className="flex items-center gap-1">
              <label htmlFor="budget-max-grid-size" className={labelClass}>Max Grid Size</label>
              <HelpTooltip content="Limit on grid-search combinations per model. Enforced: a larger grid is cut down to this many combinations by random sampling. Warn only: the full grid runs and a warning is shown. It applies to grid search only." />
            </span>
            <span className="flex items-center gap-1">
              <span className={labelClass}>
                {workflowSetConfig.enforceMaxGridSize ? 'Enforced' : 'Warn only'}
              </span>
              <Switch
                checked={workflowSetConfig.enforceMaxGridSize}
                onChange={(checked) => setWorkflowSetConfig({ enforceMaxGridSize: checked })}
                size="sm"
                aria-label="Enforce max grid size via random sampling"
              />
            </span>
          </div>
          <Input
            id="budget-max-grid-size"
            type="number"
            className="tabular-nums"
            value={workflowSetConfig.maxGridSize}
            onChange={(e) => setWorkflowSetConfig({ maxGridSize: parseInt(e.target.value) || 50 })}
            min={5}
            max={1000}
            aria-label="Maximum grid size"
          />
          <p className={noteClass}>
            {workflowSetConfig.enforceMaxGridSize
              ? 'Grid truncated to this size via random sampling'
              : 'Warn when grid combinations exceed this'}
          </p>
        </div>

        {showBudget ? (
          <div data-testid="budget-search-budget">
            <label htmlFor="budget-search-size" className={`${labelClass} mb-1 block`}>{budgetLabel}</label>
            <Input
              id="budget-search-size"
              type="number"
              className="tabular-nums"
              value={iterative ? (workflowSetConfig.tuningMaxIterations ?? 25) : workflowSetConfig.tuningGridSize}
              onChange={(e) => {
                const val = parseInt(e.target.value);
                if (iterative) setWorkflowSetConfig({ tuningMaxIterations: val });
                else setWorkflowSetConfig({ tuningGridSize: val });
              }}
              min={2}
              max={100}
              aria-label={method === 'grid' ? 'Grid levels per parameter' : 'Maximum tuning iterations'}
            />
            <p className={`${noteClass} tabular-nums`}>
              {method === 'grid'
                ? gridOverLimit && workflowSetConfig.enforceMaxGridSize
                  ? `${largestGrid.toLocaleString()} combos → truncated to ${workflowSetConfig.maxGridSize.toLocaleString()}`
                  : `${largestGrid.toLocaleString()} total combinations`
                : method === 'bayes'
                  ? `Up to ${workflowSetConfig.tuningMaxIterations ?? 50} GP iterations`
                  : method === 'genetic'
                    ? `Up to ${workflowSetConfig.tuningMaxIterations ?? 25} generations`
                    : method === 'sim_anneal'
                      ? `Up to ${workflowSetConfig.tuningMaxIterations ?? 25} annealing iterations`
                      : `Up to ${workflowSetConfig.tuningGridSize} evaluations`}
            </p>
          </div>
        ) : (
          <p className="self-center text-xs text-[var(--on-surface-muted)]" data-testid="budget-no-search">
            {tuningOn
              ? 'Tuning is on, but no parameter is marked to tune, so there is no search budget to set.'
              : 'Tuning is off, so there is no search budget to set. The limits still apply if you turn it on.'}
          </p>
        )}
      </div>

      {gridOverLimit && workflowSetConfig.enforceMaxGridSize && (
        <Warning
          testId="budget-warning-grid-enforced"
          title="Behaviour change: Enforce Max Grid Size turns Grid Search into random sub-sampling."
        >
          Grid truncated: {largestGrid.toLocaleString()} → {workflowSetConfig.maxGridSize.toLocaleString()} via
          random sampling.
        </Warning>
      )}

      {gridOverLimit && !workflowSetConfig.enforceMaxGridSize && (
        <Warning
          testId="budget-warning-grid"
          title={`Grid size (${largestGrid.toLocaleString()}) exceeds limit (${workflowSetConfig.maxGridSize.toLocaleString()})`}
        >
          Enable "Enforced" to auto-truncate, or reduce grid levels per parameter.
        </Warning>
      )}

      {estimate > workflowSetConfig.maxModelFits && (
        <Warning
          testId="budget-warning-fits"
          title={`Estimated fits (${estimate.toLocaleString()}) exceed limit (${workflowSetConfig.maxModelFits.toLocaleString()})`}
        >
          Consider reducing grid levels, CV folds, or switching to Bayesian/Racing methods. This is a
          warning only — execution is not blocked.
        </Warning>
      )}
    </fieldset>
  );
}
