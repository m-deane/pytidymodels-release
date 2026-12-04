/**
 * Text colours for a good / fair / poor judgement.
 *
 * A status colour used directly as text (green, amber, red) fails 4.5:1 on a
 * light card, and a fixed hex is tuned for one theme only. These are the
 * text-safe status tokens of index.css (the theme's own status token mixed
 * with its body text colour), so the hue still shows and the text passes on
 * every surface of every theme (checked in utils/__tests__/statusColors.test.ts
 * and statusTextTokens.test.ts). They are CSS values, to be used as a `color`;
 * charts keep their own palettes.
 */
export type StatusRating = 'good' | 'fair' | 'poor';

export const STATUS_TEXT: Record<StatusRating, string> = {
  good: 'var(--success-text)',
  fair: 'var(--warning-text)',
  poor: 'var(--destructive-text)',
};

/** Text colour of a value with no judgement attached. */
export const NEUTRAL_TEXT = 'var(--on-surface)';

/** The word shown beside a judged value, so colour is not the only signal. */
export const STATUS_WORD: Record<StatusRating, string> = {
  good: 'good',
  fair: 'fair',
  poor: 'weak',
};
