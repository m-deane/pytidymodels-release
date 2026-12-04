/**
 * Pure helpers for the Relationships view: which names of a model are input
 * columns a PDP / ICE / ALE curve can be drawn for, and what to say when a
 * curve cannot be drawn.
 */

/**
 * Coefficient-table rows that are parameters of the model, not input columns:
 * intercepts, ARIMA lag and variance terms, exponential-smoothing and GARCH
 * parameters, stored hyperparameters. The same rule as the Story's drivers
 * (backend `_is_parameter_term`).
 */
const PARAMETER_TERM =
  /^(\(?intercept\)?|const|constant|drift|sigma_?2?(\[\d+\])?|sigma_sq|(ar|ma)\.(s\.)?l\d+|smoothing_\w+|damping_\w+|initial_\w+|(alpha|beta|gamma|omega)\[\d+\]|omega|hyperparam_\w+)$/i;

/** True for a coefficient row that names a model parameter, not an input. */
export function isParameterTerm(name: string | null | undefined): boolean {
  return PARAMETER_TERM.test(String(name ?? '').trim());
}

/** Plain column names on the right-hand side of a formula (`y ~ a + b`). */
export function formulaPredictors(formula: string | null | undefined): string[] {
  if (!formula || !formula.includes('~')) return [];
  const rhs = formula.slice(formula.indexOf('~') + 1);
  const names = rhs
    .split('+')
    .map((term) => term.trim())
    // A bare column only: no call, interaction, dot or constant term.
    .filter((term) => /^[A-Za-z_][\w.]*$/.test(term) && !isParameterTerm(term));
  return [...new Set(names)];
}

/**
 * Feature choices for a relationship curve: the model's coefficient or
 * importance rows that are not parameters, each once. A model that stores no
 * such rows (it has no coefficient table) falls back to the plain columns
 * named in its formula.
 */
export function relationshipFeatureOptions(
  coefficients: ReadonlyArray<{ variable: string }>,
  formula?: string | null,
): Array<{ value: string; label: string }> {
  const fromRows = [
    ...new Set(
      coefficients.map((c) => c.variable).filter((name) => !!name && !isParameterTerm(name)),
    ),
  ];
  const names = fromRows.length > 0 ? fromRows : formulaPredictors(formula);
  return names.map((name) => ({ value: name, label: name }));
}

/**
 * The one inline sentence shown when a curve could not be drawn. The server's
 * own text (a list of internal column names) is never shown.
 */
export function relationshipErrorText(
  feature: string,
  plotType: string,
  error: unknown,
): string {
  if (isParameterTerm(feature)) {
    return `No curve for ${feature}: it is a parameter of the model, not an input column.`;
  }
  const status = (error as { status?: unknown } | null)?.status;
  const message = error instanceof Error ? error.message : '';
  if (/has no fit/i.test(message)) {
    return `No ${plotType} curve for this group: it has no model and no test rows of its own. Choose another entry in Selected Model.`;
  }
  if (status === 404 || /cannot compute|not found|404/i.test(message)) {
    return `No ${plotType} curve could be computed for ${feature}. It may be a derived term, not a column of the rows this model was tested on. Choose another feature.`;
  }
  return `The ${plotType} curve for ${feature} could not be loaded. Check that the server is running, then choose Generate again.`;
}

/** A suitability note the server attaches to a curve. */
export interface RelationshipCaveat {
  code: string;
  message: string;
}

/**
 * Axis titles of a relationship curve. The y-axis names the outcome when the
 * server knows it; an ALE curve is a change around the average, never a level.
 */
export function relationshipAxisTitles(
  plotType: string,
  feature: string,
  outcome?: string | null,
): { x: string; y: string } {
  const what = outcome && outcome.trim() ? outcome.trim() : null;
  if (plotType === 'ALE') {
    return { x: feature, y: what ? `Change in predicted ${what}` : 'Accumulated Local Effect' };
  }
  if (plotType === 'ICE') {
    return { x: feature, y: what ? `Predicted ${what}` : 'Prediction' };
  }
  return { x: feature, y: what ? `Average predicted ${what}` : 'Average prediction' };
}

/** The sentence under a curve that explains its rug; null when it has none. */
export function relationshipRugNote(
  feature: string,
  observedValues: ReadonlyArray<number> | null | undefined,
): string | null {
  const n = (observedValues ?? []).filter((v) => Number.isFinite(v)).length;
  if (n === 0) return null;
  const rows = n === 1 ? '1 row' : `${n} rows`;
  return `The ticks under the curve mark the values of ${feature} in the ${rows} it was computed on. Where there are few ticks, the curve rests on little data.`;
}

/** Caveats with a message to show, each once. */
export function relationshipCaveats(
  caveats: ReadonlyArray<Partial<RelationshipCaveat> | null> | null | undefined,
): RelationshipCaveat[] {
  const seen = new Set<string>();
  const shown: RelationshipCaveat[] = [];
  for (const caveat of caveats ?? []) {
    const message = typeof caveat?.message === 'string' ? caveat.message.trim() : '';
    if (!message || seen.has(message)) continue;
    seen.add(message);
    shown.push({ code: String(caveat?.code ?? ''), message });
  }
  return shown;
}
