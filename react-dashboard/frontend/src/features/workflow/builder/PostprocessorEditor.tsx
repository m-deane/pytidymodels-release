import type { ReactNode } from 'react';
import { Input } from '../../../components/ui/Input';
import { HelpTooltip } from '../../../components/ui/Tooltip';
import { useWorkflowStore } from '../../../store/workflowStore';

function boundError(lower: string, upper: string): string | undefined {
  if (lower.trim() === '' || upper.trim() === '') return undefined;
  const low = Number(lower);
  const high = Number(upper);
  if (!Number.isFinite(low) || !Number.isFinite(high)) return undefined;
  if (low > high) return 'Clip lower bound must be less than or equal to the upper bound.';
  return undefined;
}

/**
 * One group of fields under a visible sub-label, with its own help note beside
 * the label. The wrapper carries no accessible name on purpose: a name such as
 * "Calibration" or "Class threshold" would be matched by label lookups meant
 * for the "Calibration" select and the "Threshold" input inside it.
 */
function FieldGroup({ label, help, children }: { label: string; help: ReactNode; children: ReactNode }) {
  return (
    <div className="space-y-1.5" data-field-group={label}>
      <div className="flex items-center gap-1.5">
        <span className="text-xs font-semibold uppercase tracking-wide text-[var(--text-muted)]">{label}</span>
        <HelpTooltip content={help} />
      </div>
      <div className="grid gap-2 sm:grid-cols-2">{children}</div>
    </div>
  );
}

/**
 * Model-step editor for the adjustments applied after prediction: a clip
 * range, rounding, a class threshold and calibration.
 * Empty fields are left off the run payload.
 */
export function PostprocessorEditor() {
  const postprocessor = useWorkflowStore((state) => state.modelConfig.postprocessor);
  const setPostprocessor = useWorkflowStore((state) => state.setPostprocessor);
  const clipError = boundError(postprocessor.clipLower, postprocessor.clipUpper);

  return (
    <section
      className="rounded-md border border-[var(--border-primary)] p-3 space-y-3"
      aria-label="Post-processing"
      data-testid="postprocessor-editor"
    >
      <h4 className="text-sm font-semibold text-[var(--text-primary)]">Post-processing</h4>
      <p className="text-xs text-[var(--text-muted)]">
        Applied to every workflow after prediction, in this order: calibration, clip, rounding,
        threshold. Leave a field blank to skip it.
      </p>

      <FieldGroup
        label="Clip range"
        help={
          <span>
            Bounds for numeric predictions. A prediction below the lower bound is set to it; one
            above the upper bound is set to that. Leave either side blank for an open bound, for
            example lower 0 and no upper for a quantity that cannot be negative.
          </span>
        }
      >
        <Input
          label="Clip lower"
          type="number"
          value={postprocessor.clipLower}
          placeholder="open"
          error={clipError}
          onChange={(event) => setPostprocessor({ clipLower: event.target.value })}
        />
        <Input
          label="Clip upper"
          type="number"
          value={postprocessor.clipUpper}
          placeholder="open"
          onChange={(event) => setPostprocessor({ clipUpper: event.target.value })}
        />
      </FieldGroup>

      <FieldGroup
        label="Rounding"
        help={
          <span>
            Number of decimal places kept in numeric predictions (0 rounds to whole numbers).
            Rounding runs after the clip range.
          </span>
        }
      >
        <Input
          label="Decimal places"
          type="number"
          min={0}
          step={1}
          value={postprocessor.roundDigits}
          placeholder="none"
          onChange={(event) => setPostprocessor({ roundDigits: event.target.value })}
        />
      </FieldGroup>

      <FieldGroup
        label="Class threshold"
        help={
          <span>
            Turns a score into a class. Scores at or above the threshold get the positive class;
            scores below it get the negative class. The equivocal buffer is a half-width around
            the threshold: a score within that distance is labelled “equivocal” instead of
            either class.
          </span>
        }
      >
        <Input
          label="Threshold"
          type="number"
          step="any"
          value={postprocessor.threshold}
          placeholder="none"
          onChange={(event) => setPostprocessor({ threshold: event.target.value })}
        />
        <Input
          label="Equivocal buffer"
          type="number"
          min={0}
          step="any"
          value={postprocessor.buffer}
          placeholder="none"
          onChange={(event) => setPostprocessor({ buffer: event.target.value })}
        />
        <Input
          label="Positive class"
          value={postprocessor.positiveClass}
          placeholder="1"
          onChange={(event) => setPostprocessor({ positiveClass: event.target.value })}
        />
        <Input
          label="Negative class"
          value={postprocessor.negativeClass}
          placeholder="0"
          onChange={(event) => setPostprocessor({ negativeClass: event.target.value })}
        />
      </FieldGroup>

      <FieldGroup
        label="Calibration"
        help={
          <span>
            Fits a correction on rows the model did not train on, then applies it before the
            other adjustments. Logistic, isotonic and beta map the positive-class probability;
            linear maps a numeric prediction. The proportion is the share of training rows, in
            date order, held out for the calibrator: the model trains on the earlier rows only.
          </span>
        }
      >
        <div className="w-full">
          <label
            htmlFor="postprocessor-calibrate"
            className="block text-sm font-medium text-[var(--text-secondary)] mb-1"
          >
            Calibration
          </label>
          <select
            id="postprocessor-calibrate"
            data-testid="postprocessor-calibrate"
            className="w-full rounded-md border border-[var(--border-primary)] bg-[var(--bg-tertiary)] px-3 py-2 text-sm text-[var(--text-primary)]"
            value={postprocessor.calibrate}
            onChange={(event) => setPostprocessor({ calibrate: event.target.value })}
          >
            <option value="">none</option>
            <option value="logistic">logistic</option>
            <option value="isotonic">isotonic</option>
            <option value="beta">beta</option>
            <option value="linear">linear</option>
          </select>
        </div>
        <Input
          label="Calibration proportion"
          type="number"
          min={0}
          max={1}
          step="any"
          value={postprocessor.calibrationProp}
          placeholder="none"
          onChange={(event) => setPostprocessor({ calibrationProp: event.target.value })}
        />
      </FieldGroup>
    </section>
  );
}
