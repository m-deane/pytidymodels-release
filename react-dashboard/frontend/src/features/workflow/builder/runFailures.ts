/**
 * What the builder says about workflows that failed in a run that otherwise
 * finished: who failed (the model's display name, not the internal workflow
 * id) and why, in one plain sentence. React-free so the run bar, the header
 * chip and the end-of-run toast share one wording and it can be unit-tested.
 */

export interface WorkflowErrorRow {
  wflow_id: string;
  error: string;
  kind?: 'warning' | 'error' | string;
}

export interface RunFailure {
  wflowId: string;
  /** Display name of the model, with the group when the failure is per group. */
  model: string;
  reason: string;
}

interface NamedModel {
  name: string;
  type: string;
  enabled?: boolean;
}

const MAX_REASON_LENGTH = 200;
const NO_DATE_COLUMN = /no datetime column found|no date column/i;

/** One plain sentence from a stored workflow error. */
export function plainFailureReason(error: string | null | undefined): string {
  const text = String(error ?? '').replace(/\s+/g, ' ').trim();
  if (!text) return 'It could not be fitted.';
  if (NO_DATE_COLUMN.test(text)) {
    return 'It needs a date column and none is set. Choose a date column on the Data tab, or remove this model.';
  }
  // Drop a leading exception class ("ValueError: ...") and keep the first sentence.
  const withoutClass = text.replace(/^[A-Za-z_][\w.]*(Error|Exception|Warning):\s*/, '');
  const first = withoutClass.split(/(?<=[.!?])\s+/)[0] || withoutClass;
  const clipped =
    first.length > MAX_REASON_LENGTH ? `${first.slice(0, MAX_REASON_LENGTH - 1).trimEnd()}…` : first;
  return /[.!?…]$/.test(clipped) ? clipped : `${clipped}.`;
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

/**
 * The display name for a workflow id such as `formula_1_arima_reg`,
 * `recipe_1_rand_forest_2` or `formula_1_arima_reg__Germany`. The id ends with
 * the model type; the longest matching type wins so `arima_boost` is not read
 * as `boost`. Falls back to the id when no configured model matches.
 */
export function modelNameForWorkflow(wflowId: string, models: ReadonlyArray<NamedModel>): string {
  const [base, ...groupParts] = wflowId.split('__');
  const group = groupParts.join('__');
  let best: { type: string; index: number } | null = null;
  for (const type of new Set(models.map((model) => model.type))) {
    const match = new RegExp(`(?:^|_)${escapeRegExp(type)}(?:_(\\d+))?$`).exec(base);
    if (!match) continue;
    if (!best || type.length > best.type.length) {
      best = { type, index: match[1] ? Number(match[1]) - 1 : 0 };
    }
  }
  if (!best) return wflowId;
  const chosen = best;
  const ofType = models.filter((model) => model.type === chosen.type);
  const enabled = ofType.filter((model) => model.enabled !== false);
  const pool = enabled.length > 0 ? enabled : ofType;
  const model = pool[chosen.index] ?? pool[0];
  const name = model.name || chosen.type;
  return group ? `${name} (${group})` : name;
}

/** The failed workflows of a run (warnings are not failures). */
export function runFailures(
  workflowErrors: ReadonlyArray<WorkflowErrorRow> | null | undefined,
  models: ReadonlyArray<NamedModel>,
): RunFailure[] {
  return (workflowErrors ?? [])
    .filter((row) => row.kind !== 'warning')
    .map((row) => ({
      wflowId: row.wflow_id,
      model: modelNameForWorkflow(row.wflow_id, models),
      reason: plainFailureReason(row.error),
    }));
}

export function failureLine(failure: RunFailure): string {
  return `${failure.model}: ${failure.reason}`;
}

export function failureCountLabel(count: number): string {
  return `${count} failure${count === 1 ? '' : 's'}`;
}

/** Run-bar end state: "Completed", or "Completed with 2 failures". */
export function completedLabel(failureCount: number): string {
  return failureCount > 0 ? `Completed with ${failureCountLabel(failureCount)}` : 'Completed';
}

export function modelsTrainedLabel(count: number): string {
  return `${count} model${count === 1 ? '' : 's'} trained`;
}

/** Body of the end-of-run toast when some workflows failed or warned. */
export function runIssuesToastMessage(
  failures: ReadonlyArray<RunFailure>,
  warnings: ReadonlyArray<string>,
): string {
  const parts: string[] = [];
  if (failures.length > 0) {
    parts.push(`${failures.length} failed. ${failures.map(failureLine).join(' ')}`);
  }
  if (warnings.length > 0) {
    parts.push(`${warnings.length} warning${warnings.length === 1 ? '' : 's'}: ${warnings.join(' ')}`);
  }
  return parts.join(' ');
}
