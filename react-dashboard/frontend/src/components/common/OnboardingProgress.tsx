/**
 * Onboarding Progress
 * Shows a progress meter indicating how far the user has progressed
 * through the workflow setup: data upload, target/recipe, model, execution, results.
 *
 * F-03 (review 2026-06-14): the meter is DERIVED from live store state
 * (`workflowStore` files/outcome/models/executionStatus + `resultsStore`
 * results) rather than from persisted onboarding milestones. Deriving from live
 * state kills the staleness class outright — there is no separate milestone log
 * that can read "60%" on an empty config or after a Clear All, because the meter
 * reflects exactly what the workflow currently contains. A visible "Setup N/5"
 * label and a real `role="progressbar"` (with aria-valuenow/min/max) make the
 * number self-describing to both sighted and assistive-tech users, and the fill
 * uses a solid `--primary` token (matching the execution bar) instead of the old
 * emerald→cyan gradient.
 */

import { clsx } from 'clsx';
import { motion } from 'framer-motion';
import {
  Upload,
  Wand2,
  Layers,
  Play,
  BarChart3,
  Check,
} from 'lucide-react';
import { useWorkflowStore } from '../../store/workflowStore';
import { useResultsStore } from '../../store/resultsStore';

type SetupStepKey =
  | 'data_uploaded'
  | 'target_assigned'
  | 'model_selected'
  | 'workflow_executed'
  | 'results_viewed';

const STEPS: { key: SetupStepKey; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { key: 'data_uploaded', label: 'Data', icon: Upload },
  { key: 'target_assigned', label: 'Recipe', icon: Wand2 },
  { key: 'model_selected', label: 'Model', icon: Layers },
  { key: 'workflow_executed', label: 'Execute', icon: Play },
  { key: 'results_viewed', label: 'Results', icon: BarChart3 },
];

const TOTAL_STEPS = STEPS.length;

export interface OnboardingProgressProps {
  className?: string;
  /** Compact mode shows just the bar + label, no milestone dots. */
  compact?: boolean;
}

/**
 * Derive which setup steps are complete from the live workflow/results stores.
 * Returns the set of completed step keys — recomputed on every render so it can
 * never drift from the actual configuration (no separate persisted milestone log).
 */
function useCompletedSetupSteps(): SetupStepKey[] {
  const files = useWorkflowStore((s) => s.files);
  const outcomeColumn = useWorkflowStore((s) => s.dataConfig.outcomeColumn);
  const models = useWorkflowStore((s) => s.models);
  const executionStatus = useWorkflowStore((s) => s.executionStatus);
  const results = useResultsStore((s) => s.results);

  const hasData = files.length > 0;
  // A run requires a file, so every downstream step is implicitly gated on data
  // — but we also guard each step explicitly so a stale field can never light up
  // a later step without its prerequisites.
  const hasTarget = hasData && !!outcomeColumn;
  const hasModel = hasTarget && models.some((m) => m.enabled);
  const hasRun =
    hasData &&
    (executionStatus.status === 'completed' || results.length > 0);
  const hasResults = hasRun && results.length > 0;

  const completed: SetupStepKey[] = [];
  if (hasData) completed.push('data_uploaded');
  if (hasTarget) completed.push('target_assigned');
  if (hasModel) completed.push('model_selected');
  if (hasRun) completed.push('workflow_executed');
  if (hasResults) completed.push('results_viewed');
  return completed;
}

export function OnboardingProgress({ className, compact = false }: OnboardingProgressProps) {
  const completed = useCompletedSetupSteps();
  const completedCount = completed.length;
  const progress = Math.round((completedCount / TOTAL_STEPS) * 100);

  // Don't show once setup is fully complete.
  if (completedCount >= TOTAL_STEPS) return null;

  const ariaLabel = `Setup progress: ${completedCount} of ${TOTAL_STEPS} steps complete`;

  if (compact) {
    return (
      <div
        className={clsx('flex items-center gap-2', className)}
        role="progressbar"
        aria-valuenow={completedCount}
        aria-valuemin={0}
        aria-valuemax={TOTAL_STEPS}
        aria-valuetext={ariaLabel}
        aria-label={ariaLabel}
      >
        <span className="text-xs font-medium text-[var(--on-surface-muted)] tabular-nums whitespace-nowrap">
          Setup {completedCount}/{TOTAL_STEPS}
        </span>
        <div className="flex-1 h-1.5 bg-[var(--bg-tertiary)] rounded-full overflow-hidden">
          <motion.div
            className="h-full bg-[var(--primary)] rounded-full"
            initial={{ width: 0 }}
            animate={{ width: `${progress}%` }}
            transition={{ duration: 0.5, ease: 'easeOut' }}
          />
        </div>
      </div>
    );
  }

  return (
    <div className={clsx('px-4 py-3', className)}>
      {/* Progress bar */}
      <div
        className="flex items-center gap-2 mb-3"
        role="progressbar"
        aria-valuenow={completedCount}
        aria-valuemin={0}
        aria-valuemax={TOTAL_STEPS}
        aria-valuetext={ariaLabel}
        aria-label={ariaLabel}
      >
        <span className="text-xs font-medium text-[var(--on-surface-muted)] tabular-nums whitespace-nowrap">
          Setup {completedCount}/{TOTAL_STEPS}
        </span>
        <div className="flex-1 h-1.5 bg-[var(--bg-tertiary)] rounded-full overflow-hidden">
          <motion.div
            className="h-full bg-[var(--primary)] rounded-full"
            initial={{ width: 0 }}
            animate={{ width: `${progress}%` }}
            transition={{ duration: 0.5, ease: 'easeOut' }}
          />
        </div>
      </div>

      {/* Milestone dots */}
      <div className="flex items-center justify-between">
        {STEPS.map((step, index) => {
          const isComplete = completed.includes(step.key);
          const Icon = step.icon;

          return (
            <div key={step.key} className="flex items-center flex-1 last:flex-none">
              <div className="flex flex-col items-center">
                <div
                  className={clsx(
                    'w-7 h-7 rounded-full flex items-center justify-center transition-colors',
                    isComplete
                      ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                      : 'bg-[var(--bg-tertiary)] text-[var(--text-muted)]'
                  )}
                >
                  {isComplete ? (
                    <Check className="w-3.5 h-3.5" />
                  ) : (
                    <Icon className="w-3.5 h-3.5" />
                  )}
                </div>
                <span
                  className={clsx(
                    'mt-1 text-xs font-medium',
                    isComplete ? 'text-[var(--accent-text)]' : 'text-[var(--text-muted)]'
                  )}
                >
                  {step.label}
                </span>
              </div>
              {index < STEPS.length - 1 && (
                <div
                  className={clsx(
                    'flex-1 h-0.5 mx-1.5',
                    isComplete ? 'bg-[var(--primary)]' : 'bg-[var(--bg-tertiary)]'
                  )}
                />
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
