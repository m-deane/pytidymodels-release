/**
 * Result-changing fit defaults (R7).
 *
 * These used to live only inside the Execute advanced hatch, and only on the
 * nested/global fitting tab. They stay in the main WorkflowSet panel so the
 * defaults that change a run are visible next to Fit Mode. Values are the
 * library defaults: per-group prep on, pooled fallback off, minimum group
 * size 30, CV metrics off, one worker.
 */
import { Input } from '../ui/Input';
import { Switch } from '../ui/Switch';
import { useWorkflowStore } from '../../store/workflowStore';

export function ResultChangingDefaults() {
  const workflowSetConfig = useWorkflowStore((state) => state.workflowSetConfig);
  const setWorkflowSetConfig = useWorkflowStore((state) => state.setWorkflowSetConfig);
  const includeCvMetrics = useWorkflowStore(
    (state) => state.timeSeriesSplitConfig.includeCvMetrics === true,
  );
  const setTimeSeriesSplitConfig = useWorkflowStore((state) => state.setTimeSeriesSplitConfig);

  return (
    <fieldset className="space-y-3" data-testid="result-changing-defaults">
      <legend className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
        Result-changing defaults
      </legend>
      <p className="text-xs text-[var(--text-muted)]">
        Nested and global fits use these values. A standard fit ignores the group-prep
        settings. None of the defaults below are changed by opening this panel.
      </p>

      <div className="p-3 rounded-lg border border-[var(--border-primary)] space-y-2">
        <div className="flex items-center justify-between gap-3">
          <label className="text-sm font-medium text-[var(--text-primary)]">
            Apply recipe separately per group
          </label>
          <Switch
            checked={workflowSetConfig.perGroupPrep}
            onChange={(checked) => setWorkflowSetConfig({ perGroupPrep: checked })}
            size="sm"
            aria-label="Apply recipe separately per group (per_group_prep)"
          />
        </div>
        <p className="text-xs text-[var(--text-muted)]">
          Default on. Each group&apos;s recipe is prepped on that group&apos;s rows only, so
          supervised selection does not see other series. Turn off only when one shared
          prep is acceptable.
        </p>
      </div>

      <div className="p-3 rounded-lg border border-[var(--border-primary)] space-y-2">
        <div className="flex items-center justify-between gap-3">
          <label className="text-sm font-medium text-[var(--text-primary)]">
            Minimum group size
          </label>
          <Input
            type="number"
            min={2}
            max={1000}
            value={workflowSetConfig.minGroupSize}
            onChange={(e) =>
              setWorkflowSetConfig({ minGroupSize: Math.max(2, parseInt(e.target.value, 10) || 30) })
            }
            className="w-20 py-1 text-right num"
            aria-label="Minimum group size (min_group_size)"
          />
        </div>
        <p className="text-xs text-[var(--text-muted)]">
          Default 30. A nested fit skips groups with fewer rows unless pooled fallback is on.
        </p>
      </div>

      <div className="p-3 rounded-lg border border-[var(--border-primary)] space-y-2">
        <div className="flex items-center justify-between gap-3">
          <label className="text-sm font-medium text-[var(--text-primary)]">
            Allow pooled recipe fallback
          </label>
          <Switch
            checked={workflowSetConfig.allowPooledFallback}
            onChange={(checked) => setWorkflowSetConfig({ allowPooledFallback: checked })}
            size="sm"
            aria-label="Allow pooled recipe fallback"
          />
        </div>
        <p className="text-xs text-[var(--text-muted)]">
          Default off. On, a small group is prepped with a recipe fit on every group&apos;s
          rows, including other groups&apos; targets.
        </p>
      </div>

      <div className="p-3 rounded-lg border border-[var(--border-primary)] space-y-2">
        <label className="flex items-start gap-2 text-sm text-[var(--text-primary)]">
          <input
            type="checkbox"
            className="mt-1"
            aria-label="Include CV metrics (include_cv_metrics)"
            checked={includeCvMetrics}
            onChange={(event) => setTimeSeriesSplitConfig({ includeCvMetrics: event.target.checked })}
          />
          <span>
            Include CV metrics
            <span className="block text-xs text-[var(--text-muted)] mt-1 font-normal">
              Default off. Fold metrics are collected when this is on, when a parameter is
              tunable, or when the tuning method is fit_resamples.
            </span>
          </span>
        </label>
      </div>
    </fieldset>
  );
}
