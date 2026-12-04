import { useId, useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import { useWorkflowStore, type PostprocessorSettings } from '../../../store/workflowStore';
import { ExpectedSignsEditor } from './ExpectedSignsEditor';
import { PostprocessorEditor } from './PostprocessorEditor';

/** Short names of the post-processing adjustments that have a value. */
function adjustmentNames(post: PostprocessorSettings): string[] {
  const set = (value: string) => value.trim() !== '';
  const names: string[] = [];
  if (set(post.clipLower) || set(post.clipUpper)) names.push('clip');
  if (set(post.roundDigits)) names.push('round');
  if (set(post.threshold)) names.push('threshold');
  if (set(post.calibrate)) names.push('calibration');
  return names;
}

/**
 * The Model section's "Prediction adjustments" group: expected signs and the
 * post-processing fields, behind one button. It starts open when something is
 * already set, so a configured workflow never hides its own settings.
 */
export function PredictionAdjustments() {
  const modelConfig = useWorkflowStore((state) => state.modelConfig);
  const signCount = Object.keys(modelConfig.expectedSigns).length;
  const adjustments = adjustmentNames(modelConfig.postprocessor);
  const [open, setOpen] = useState(() => signCount > 0 || adjustments.length > 0);
  const bodyId = useId();

  const parts: string[] = [];
  if (signCount > 0) parts.push(`${signCount} sign${signCount !== 1 ? 's' : ''}`);
  if (adjustments.length > 0) parts.push(adjustments.join(', '));
  const summary = parts.length > 0 ? parts.join(' · ') : 'none set';

  return (
    <div
      className="rounded-md border border-[var(--border-primary)]"
      data-testid="prediction-adjustments"
    >
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-controls={bodyId}
        aria-label={`Prediction adjustments: ${summary}`}
        className="shell-hit flex w-full items-center gap-2 rounded-md px-3 py-2 text-left transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] hover:bg-[var(--state-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
      >
        {open
          ? <ChevronDown className="w-4 h-4 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />
          : <ChevronRight className="w-4 h-4 shrink-0 text-[var(--text-muted)]" aria-hidden="true" />}
        <span className="text-sm font-semibold text-[var(--text-primary)]">Prediction adjustments</span>
        <span
          className="num ml-auto min-w-0 truncate text-xs text-[var(--text-muted)]"
          data-testid="prediction-adjustments-summary"
        >
          {summary}
        </span>
      </button>
      {open && (
        <div id={bodyId} className="space-y-3 border-t border-[var(--border-primary)] p-3">
          <p className="text-xs text-[var(--text-muted)]">
            Optional. Expected signs constrain or check the direction of each predictor;
            post-processing adjusts predictions after the model has made them. Both apply to
            every workflow in the run.
          </p>
          <ExpectedSignsEditor />
          <PostprocessorEditor />
        </div>
      )}
    </div>
  );
}
