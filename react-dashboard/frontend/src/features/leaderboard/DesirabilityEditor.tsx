/**
 * Per-metric desirability editor: goal, bounds, target, weight, exponent.
 * The parent owns the draft and decides whether the score comes from the
 * scoring API or from the in-browser target ramp.
 */

import type { DesirabilityDraftMetric, DesirabilityGoal } from './desirabilityScore';
import { metricLabel } from './desirabilityScore';

export interface DesirabilityEditorProps {
  draft: DesirabilityDraftMetric[];
  customized: boolean;
  clientScored: boolean;
  error: string | null;
  onChange: (draft: DesirabilityDraftMetric[]) => void;
  onReset: () => void;
}

function asGoal(value: string): DesirabilityGoal {
  if (value === 'maximize' || value === 'target') return value;
  return 'minimize';
}

const fieldClass =
  'w-24 rounded-md border border-[var(--border-primary)] bg-[var(--bg-secondary)] px-2 py-1 text-sm tabular-nums text-[var(--text-primary)]';

export function DesirabilityEditor({
  draft,
  customized,
  clientScored,
  error,
  onChange,
  onReset,
}: DesirabilityEditorProps) {
  function update(index: number, patch: Partial<DesirabilityDraftMetric>) {
    onChange(draft.map((row, i) => (i === index ? { ...row, ...patch } : row)));
  }

  return (
    <fieldset
      data-testid="desirability-editor"
      aria-label="Custom desirability"
      className="mb-3 space-y-2 rounded-[var(--radius-md)] border border-[var(--border-primary)] bg-[var(--bg-secondary)] px-3 py-2"
    >
      <legend className="px-1 text-sm font-medium text-[var(--text-primary)]">Custom desirability</legend>
      <p className="text-xs text-[var(--text-muted)]">
        One ramp per metric, read from the test metrics in the table. The composite is the weighted
        geometric mean, and a metric that scores 0 makes the composite 0.
        {customized
          ? ' Your bounds apply to every group.'
          : ' Until you edit a field, each group keeps its own observed bounds.'}
        {clientScored ? ' A target goal is scored in the browser.' : ''}
      </p>
      {draft.map((row, index) => {
        const label = metricLabel(row.metric);
        return (
          <div key={row.metric} className="flex flex-wrap items-end gap-2">
            <label className="flex items-center gap-1.5 pb-1 text-sm text-[var(--text-primary)]">
              <input
                type="checkbox"
                checked={row.included}
                aria-label={`${label} included`}
                onChange={(e) => update(index, { included: e.target.checked })}
              />
              {label}
            </label>
            <label className="flex flex-col gap-0.5 text-xs text-[var(--text-muted)]">
              Goal
              <select
                aria-label={`${label} goal`}
                value={row.goal}
                onChange={(e) => update(index, { goal: asGoal(e.target.value) })}
                className={`${fieldClass} w-28`}
              >
                <option value="minimize">Minimize</option>
                <option value="maximize">Maximize</option>
                <option value="target">Target</option>
              </select>
            </label>
            <label className="flex flex-col gap-0.5 text-xs text-[var(--text-muted)]">
              Low
              <input
                type="number"
                step="any"
                aria-label={`${label} low`}
                value={row.low}
                onChange={(e) => update(index, { low: e.target.value })}
                className={fieldClass}
              />
            </label>
            <label className="flex flex-col gap-0.5 text-xs text-[var(--text-muted)]">
              High
              <input
                type="number"
                step="any"
                aria-label={`${label} high`}
                value={row.high}
                onChange={(e) => update(index, { high: e.target.value })}
                className={fieldClass}
              />
            </label>
            {row.goal === 'target' && (
              <label className="flex flex-col gap-0.5 text-xs text-[var(--text-muted)]">
                Target
                <input
                  type="number"
                  step="any"
                  aria-label={`${label} target`}
                  value={row.target}
                  onChange={(e) => update(index, { target: e.target.value })}
                  className={fieldClass}
                />
              </label>
            )}
            <label className="flex flex-col gap-0.5 text-xs text-[var(--text-muted)]">
              Weight
              <input
                type="number"
                step="any"
                min="0"
                aria-label={`${label} weight`}
                value={row.weight}
                onChange={(e) => update(index, { weight: e.target.value })}
                className={fieldClass}
              />
            </label>
            <label className="flex flex-col gap-0.5 text-xs text-[var(--text-muted)]">
              Exponent
              <input
                type="number"
                step="any"
                min="0"
                aria-label={`${label} exponent`}
                value={row.exponent}
                onChange={(e) => update(index, { exponent: e.target.value })}
                className={fieldClass}
              />
            </label>
          </div>
        );
      })}
      {error && (
        <p role="alert" className="text-xs text-[var(--destructive-text)]">
          {error}
        </p>
      )}
      {customized && (
        <button
          type="button"
          onClick={onReset}
          className="text-xs text-[var(--accent-text)] underline decoration-dotted"
        >
          Use observed bounds
        </button>
      )}
    </fieldset>
  );
}
