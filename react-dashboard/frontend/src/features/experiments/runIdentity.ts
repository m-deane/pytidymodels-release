/**
 * How a run is named everywhere it is shown: its name when the user gave it
 * one, the data file it read, and when it ran. One function builds the text so
 * every tab, toast and list says the same thing.
 */

export interface RunIdentityInput {
  /** The user's name for the run. */
  name?: string | null;
  dataFileName?: string | null;
  dataFileId?: string | null;
  /** When the run finished: a Date or an ISO string. */
  ranAt?: Date | string | null;
}

/** "3 Dec 2026, 14:43" in the viewer's locale; null when there is no valid time. */
export function formatRunTime(ranAt: Date | string | null | undefined): string | null {
  if (ranAt === null || ranAt === undefined) return null;
  const when = ranAt instanceof Date ? ranAt : new Date(ranAt);
  if (Number.isNaN(when.getTime())) return null;
  return when.toLocaleString(undefined, {
    day: 'numeric',
    month: 'short',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

/** The parts of a run's label, in order; a part the run lacks is left out. */
export function runIdentityParts(run: RunIdentityInput): string[] {
  const name = run.name?.trim();
  const dataset = run.dataFileName?.trim() || null;
  return [name || null, dataset, formatRunTime(run.ranAt)].filter(
    (part): part is string => Boolean(part),
  );
}

/** One line naming a run: "Baseline · margins.csv · 3 Dec 2026, 14:43". */
export function runIdentityText(run: RunIdentityInput): string {
  const parts = runIdentityParts(run);
  return parts.length > 0 ? parts.join(' · ') : 'Stored run';
}
