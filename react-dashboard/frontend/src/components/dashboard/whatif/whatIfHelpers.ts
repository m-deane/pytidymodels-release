/**
 * Pure rules of the What-If inputs: the text of a feature's number box, what
 * a typed entry means, and the change shown while nothing has been moved.
 */

/** The value as the number box shows it: at most four decimals, no trailing zeros. */
export function numberBoxText(value: number): string {
  if (!Number.isFinite(value)) return '';
  return String(Number.isInteger(value) ? value : parseFloat(value.toFixed(4)));
}

/**
 * The number a typed entry stands for, or null while it is not one yet (empty,
 * a lone sign or point, text). A null entry is not sent anywhere.
 */
export function parseTypedNumber(text: string): number | null {
  const trimmed = text.trim();
  if (trimmed === '') return null;
  const value = Number(trimmed);
  return Number.isFinite(value) ? value : null;
}

/** True when a value lies outside the range the model saw in training. */
export function isOutsideTrainingRange(value: number, min: number, max: number): boolean {
  return Number.isFinite(value) && (value < min || value > max);
}

/**
 * The change against the baseline to show. While no input differs from its
 * baseline value there is no change to report, whatever the two scored
 * numbers are, so it reads as zero. A missing delta stays missing.
 */
export function deltaToShow(delta: number | null, changedCount: number): number | null {
  if (delta === null) return null;
  return changedCount === 0 ? 0 : delta;
}
