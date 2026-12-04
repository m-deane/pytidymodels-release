/**
 * Interactive Model Leaderboard feature (SCAFFOLD — roadmap XL · Product).
 *
 * Public surface: the navigable `ModelLeaderboard` component plus the pure,
 * testable row-building helpers. To mount it, lazy-import `ModelLeaderboard`
 * from a dashboard route/tab (see TODO in the dashboard shell — wiring the tab
 * is intentionally left to the dashboard-owning surface, which is outside this
 * scaffold's file ownership).
 */

export { ModelLeaderboard, default } from './ModelLeaderboard';
export {
  LEADERBOARD_METRICS,
  buildLeaderboardRows,
  filterLeaderboardStats,
} from './leaderboardTypes';
export type {
  LeaderboardRow,
  LeaderboardMetricKey,
  LeaderboardMetricDescriptor,
  LeaderboardFilters,
} from './leaderboardTypes';
