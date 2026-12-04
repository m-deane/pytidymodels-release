/**
 * Names and one-line readings of the summary figures above the diagnostic
 * curves. The server sends the library's own keys (`trend_score`,
 * `trend_score_p`); the page shows a name a reader can act on.
 */

export interface CurveStat {
  /** Name shown beside the value. */
  label: string;
  /** What the figure measures and which values are good. */
  hint: string;
}

const CURVE_STATS: Record<string, CurveStat> = {
  rec_aoc: {
    label: 'REC area over curve',
    hint: 'The typical size of an error, read from the REC curve. Lower is better.',
  },
  envelope_coverage: {
    label: 'Share of points inside the envelope',
    hint:
      'Share of residuals that fall inside the simulated half-normal envelope. ' +
      'Close to 1 when the residuals behave as the model assumes.',
  },
  auprc: {
    label: 'Area under the precision-recall curve',
    hint: 'Between 0 and 1. Higher is better.',
  },
  trend_score: {
    label: 'Residual trend',
    hint:
      'Rank correlation between the residuals and the order of the rows, from -1 to 1. ' +
      'Near 0 means no trend is left in the residuals.',
  },
  trend_score_p: {
    label: 'Residual trend p-value',
    hint:
      'Two-sided p-value of the residual trend. Below 0.05, the trend is unlikely to be chance.',
  },
};

/** Label and reading of a curve statistic; an unknown key is shown in words. */
export function curveStat(key: string): CurveStat {
  const known = CURVE_STATS[key];
  if (known) return known;
  const words = key.replace(/_/g, ' ').trim();
  return { label: words.charAt(0).toUpperCase() + words.slice(1), hint: '' };
}

/**
 * The split the Curves view opens on: the test rows when the fit has any
 * (training-row curves of a flexible model show memorisation, not accuracy),
 * else the training rows.
 */
export function defaultCurveSplit(splits: readonly string[]): 'train' | 'test' {
  return splits.includes('test') ? 'test' : 'train';
}
