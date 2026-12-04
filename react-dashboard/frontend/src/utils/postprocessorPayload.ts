/**
 * The one mapping from the Model section's post-processing form fields to the
 * `postprocessor` object a run sends. The run payload and the code preview
 * both use it, so the script shows the same adjustments the dashboard applies.
 */
import type { PostprocessorSettings } from '../store/workflowStore';
import type { WorkflowConfig as APIWorkflowConfig } from '../services/apiClient';

export type PostprocessorPayload = NonNullable<APIWorkflowConfig['postprocessor']>;

export function finiteNumber(value: string): number | undefined {
  if (value.trim() === '') return undefined;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : undefined;
}

export function postprocessorBody(
  settings: PostprocessorSettings | undefined,
): APIWorkflowConfig['postprocessor'] {
  if (!settings) return undefined;
  const clipLower = finiteNumber(settings.clipLower);
  const clipUpper = finiteNumber(settings.clipUpper);
  const roundDigits = finiteNumber(settings.roundDigits);
  const threshold = finiteNumber(settings.threshold);
  const calibrationProp = finiteNumber(settings.calibrationProp);
  const buffer = finiteNumber(settings.buffer);
  const calibrate = settings.calibrate.trim();
  const round =
    roundDigits !== undefined && Number.isInteger(roundDigits) ? roundDigits : undefined;
  const body: PostprocessorPayload = {};
  if (clipLower !== undefined) body.clip_lower = clipLower;
  if (clipUpper !== undefined) body.clip_upper = clipUpper;
  if (round !== undefined) body.round = round;
  if (threshold !== undefined) body.threshold = threshold;
  if (threshold !== undefined && settings.positiveClass.trim() !== '') {
    body.positive_class = settings.positiveClass.trim();
  }
  if (threshold !== undefined && settings.negativeClass.trim() !== '') {
    body.negative_class = settings.negativeClass.trim();
  }
  if (calibrate !== '') body.calibrate = calibrate;
  if (calibrationProp !== undefined) body.calibration_prop = calibrationProp;
  if (buffer !== undefined) body.buffer = buffer;
  if (
    body.clip_lower === undefined &&
    body.clip_upper === undefined &&
    body.round === undefined &&
    body.threshold === undefined &&
    body.calibrate === undefined &&
    body.calibration_prop === undefined &&
    body.buffer === undefined
  ) {
    return undefined;
  }
  return body;
}
