/**
 * Maps a blocking reason (a `validateWorkflowConfig` error string) to the
 * builder section that owns it, so the reason can be a button that goes there.
 * React-free so it can be unit-tested and shared by the run bar, the section
 * headlines and the readiness pills.
 *
 * Order matters: the first matching rule wins. CV / split / fold / slice /
 * cross-validation wording is checked BEFORE the generic `data` rule because
 * the CV preflight message says "dataset" ("...cannot create any folds with
 * this dataset...") and would otherwise be routed to the Data section.
 */
export type ReasonSection = 'data' | 'recipe' | 'model' | 'split' | 'tuning' | 'execute';

const CV_SPLIT_PATTERN = /\bcv\b|cross-validation|walk-forward|\bfolds?\b|\bslices?\b|\bsplit\b/;

export function sectionForReason(reason: string): ReasonSection {
  const r = reason.toLowerCase();
  // Recipe formula errors carry a user-chosen name (`Recipe "CV lags": ...`),
  // so route on the prefix before any keyword in that name can match.
  if (r.startsWith('recipe "')) return 'recipe';
  if (CV_SPLIT_PATTERN.test(r)) return 'split';
  if (r.includes('file') || r.includes('data') || r.includes('outcome')) return 'data';
  if (r.includes('recipe') || r.includes('formula')) return 'recipe';
  if (r.includes('model') || r.includes('engine')) return 'model';
  if (r.includes('tun')) return 'tuning';
  return 'execute';
}
