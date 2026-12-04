/**
 * Which metrics a leaderboard phone card shows, each one once.
 *
 * The card leads with what the board is ranked on (the primary metric, or
 * desirability when custom scoring is on), then the usual accuracy metrics.
 * A metric equal to the primary is not repeated under a second label.
 */
import { LEADERBOARD_METRICS, type LeaderboardMetricKey } from './leaderboardTypes';

export type RankCardField =
  | { kind: 'desirability'; label: 'Desirability' }
  | { kind: 'metric'; key: LeaderboardMetricKey; label: string };

/** The accuracy metrics a card carries, in display order, with their card labels. */
const CARD_METRICS: Array<{ key: LeaderboardMetricKey; label: string }> = [
  { key: 'test_rmse', label: 'RMSE' },
  { key: 'test_mae', label: 'MAE' },
  { key: 'test_rsq', label: 'R²' },
  { key: 'cv_rmse', label: 'CV RMSE' },
];

/** Metrics on the face of the card after the leading one. */
const HEADLINE_EXTRA = 2;

export function rankCardFields(
  primaryMetric: LeaderboardMetricKey,
  leadWithDesirability: boolean,
): { headline: RankCardField[]; details: RankCardField[] } {
  const primary: RankCardField = {
    kind: 'metric',
    key: primaryMetric,
    label: LEADERBOARD_METRICS.find((m) => m.key === primaryMetric)?.label ?? 'Metric',
  };
  const others: RankCardField[] = CARD_METRICS.filter((m) => m.key !== primaryMetric).map((m) => ({
    kind: 'metric',
    ...m,
  }));
  const lead: RankCardField = leadWithDesirability
    ? { kind: 'desirability', label: 'Desirability' }
    : primary;
  return {
    headline: [lead, ...others.slice(0, HEADLINE_EXTRA)],
    details: [...others.slice(HEADLINE_EXTRA), ...(leadWithDesirability ? [primary] : [])],
  };
}
