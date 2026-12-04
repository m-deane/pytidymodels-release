/**
 * Tuning tab: the filter chips' state and the configuration each tuned
 * workflow selected.
 */

/** Chips that are on. `null` means no filter has been set: every chip is on. */
export type ChipFilter = ReadonlySet<string> | null;

/** Whether a chip is on (its rows are shown). */
export function chipIsOn(filter: ChipFilter, id: string): boolean {
  return filter === null || filter.has(id);
}

/**
 * The filter after a chip is pressed. Turning the last missing chip back on
 * returns to "no filter"; turning every chip off leaves an empty selection.
 */
export function toggleChip(filter: ChipFilter, id: string, all: readonly string[]): ChipFilter {
  const next = new Set(filter ?? all);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  return all.every((value) => next.has(value)) ? null : next;
}

/** Whether a row passes a chip filter. A row with no value is never filtered out. */
export function passesChipFilter(filter: ChipFilter, value: string | null | undefined): boolean {
  return filter === null || !value || filter.has(value);
}

/** How many chips are on. */
export function chipsOnCount(filter: ChipFilter, all: readonly string[]): number {
  return filter === null ? all.length : all.filter((value) => filter.has(value)).length;
}

interface SelectionRowInput {
  params: Record<string, unknown>;
  metric: string;
  mean: number;
  std?: number | null;
  n?: number | null;
  wflow_id?: string;
  model?: string;
  source?: string | null;
}

interface SelectionInput {
  wflow_id?: string | null;
  best_params?: Record<string, unknown> | null;
  one_se_params?: Record<string, unknown> | null;
}

export interface LandscapeSelectionsInput<Row extends SelectionRowInput> {
  combinations: Row[];
  best_params: Record<string, unknown> | null;
  one_se_params: Record<string, unknown> | null;
  best_wflow_id?: string | null;
  one_se_wflow_id?: string | null;
  selections?: SelectionInput[];
}

/** What one tuned workflow selected. */
export interface WorkflowSelection<Row> {
  /** The workflow; null when the results do not record it. */
  wflowId: string | null;
  /** Model type of the workflow's rows, when they carry one. */
  model: string | null;
  bestParams: Record<string, unknown>;
  /** The tuning row of the selected parameters for the shown metric; null when none matches. */
  best: Row | null;
  /** The 1-SE alternative, when it differs from the selected parameters. */
  oneSeParams: Record<string, unknown> | null;
  oneSe: Row | null;
}

function sameParams(a: Record<string, unknown>, b: Record<string, unknown>): boolean {
  const keysA = Object.keys(a);
  const keysB = Object.keys(b);
  if (keysA.length !== keysB.length) return false;
  return keysA.every((k) => String(a[k]) === String(b[k]));
}

function hasParams(params: Record<string, unknown> | null | undefined): params is Record<string, unknown> {
  return !!params && Object.keys(params).length > 0;
}

/**
 * One entry per tuned workflow: the parameters its tuner selected, the tuning
 * row that scored them on `metric`, and its 1-SE alternative.
 *
 * Only tuning rows are matched (a final-fit score is not a tuning candidate),
 * and a row is returned only when exactly one matches, so equal parameter
 * values in two workflows never borrow each other's score.
 */
export function workflowSelections<Row extends SelectionRowInput>(
  landscape: LandscapeSelectionsInput<Row> | null | undefined,
  metric: string,
): WorkflowSelection<Row>[] {
  if (!landscape?.combinations?.length) return [];
  const tuningRows = landscape.combinations.filter(
    (c) => (c.source ?? 'tuning') !== 'final_fit' && (!metric || c.metric === metric),
  );
  const rowFor = (wflowId: string | null, params: Record<string, unknown>): Row | null => {
    const matches = tuningRows.filter(
      (c) => (wflowId === null || c.wflow_id === wflowId) && sameParams(c.params, params),
    );
    return matches.length === 1 ? matches[0] : null;
  };

  const recorded: SelectionInput[] = landscape.selections?.length
    ? landscape.selections
    : [
        {
          wflow_id: landscape.best_wflow_id ?? null,
          best_params: landscape.best_params,
          one_se_params:
            (landscape.one_se_wflow_id ?? null) === (landscape.best_wflow_id ?? null)
              ? landscape.one_se_params
              : null,
        },
      ];

  const out: WorkflowSelection<Row>[] = [];
  for (const selection of recorded) {
    if (!hasParams(selection.best_params)) continue;
    const wflowId = selection.wflow_id ?? null;
    const best = rowFor(wflowId, selection.best_params);
    const oneSeParams =
      hasParams(selection.one_se_params) && !sameParams(selection.one_se_params, selection.best_params)
        ? selection.one_se_params
        : null;
    const model =
      best?.model ??
      (wflowId !== null ? tuningRows.find((c) => c.wflow_id === wflowId)?.model : undefined) ??
      null;
    out.push({
      wflowId,
      model,
      bestParams: selection.best_params,
      best,
      oneSeParams,
      oneSe: oneSeParams ? rowFor(wflowId, oneSeParams) : null,
    });
  }
  return out;
}

/** The workflows among the shown rows, each once. */
export function shownWorkflows(rows: ReadonlyArray<{ wflow_id?: string }>): string[] {
  return [...new Set(rows.map((r) => r.wflow_id).filter((id): id is string => !!id))].sort();
}
