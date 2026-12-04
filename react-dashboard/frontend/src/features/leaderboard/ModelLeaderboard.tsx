/**
 * Interactive Model Leaderboard (SCAFFOLD — roadmap XL · Product).
 *
 * A typed, sortable + filterable table of every model in the active workflow
 * result, ranked on a selectable primary metric, with drill-down into model
 * details. It is wired to REAL data: `useResultsStore().getActiveResult()`
 * exposes `modelStats`, which the store computes from the backend
 * `/results/{job_id}` extract_outputs() payload via `aggregateModelStats`.
 * When no results are loaded it renders an empty state — it never fabricates
 * rows.
 *
 * Remaining depth (TODOs, intentionally not faked):
 *  - DONE(backend): a dedicated `GET /api/results/{job_id}/leaderboard` endpoint
 *    (I9) returns ranked rows plus GENUINE per-fold CV trajectories. This
 *    component still ranks client-side from modelStats (unit-tested via
 *    `buildLeaderboardRows`) and overlays the server's real per-fold series via
 *    `mergeServerTrajectories` — the one thing the client cannot reconstruct
 *    from summarized stats.
 *  - DONE(sparklines): an inline per-fold CV sparkline column. `LeaderboardRow.
 *    cvTrajectory` is filled ONLY from real backend per-fold data; rows without
 *    it render an explicit "pending" badge, never a fabricated trajectory.
 */

import { useEffect, useMemo, useState } from 'react';
import { Trophy, Search, ArrowUpRight, AlertCircle, AlertTriangle, GitBranch, Target } from 'lucide-react';
import { Card, CardHeader, CardContent } from '../../components/ui/Card';
import { Badge } from '../../components/ui/Badge';
import { Select } from '../../components/ui/Select';
import { DataTable, type Column } from '../../components/ui/DataTable';
import { Button } from '../../components/ui/Button';
import { RunIssuesBanner } from '../dashboard/RunIssuesBanner';
import { EmptyState } from '../../components/common/EmptyState';
import { NoRunEmptyState } from '../../components/common/NoRunEmptyState';
import { GO_TO_BUILD_LABEL, goToBuild } from '../../components/common/noRunActions';
import { Sparkline } from '../../components/common/Sparkline';
import { RankCard } from '../dashboard/model-comparison/ModelSummaryTable';
import { useResultsStore, serverBacked } from '../../store/resultsStore';
import { useNavigationStore } from '../../store/navigationStore';
import { apiClient } from '../../services/apiClient';
import { formatMetric as formatMetricCentral } from '../../utils/numberFormat';
import { resolveRankingBasis } from '../../utils/modelRanking';
import type { LeaderboardRowDTO } from '../../types/modelResults';
import {
  LEADERBOARD_METRICS,
  applyScoring,
  buildLeaderboardRows,
  filterLeaderboardStats,
  DEFAULT_LEADERBOARD_METRIC,
  getLeaderboardColumnKeys,
  groupDesirabilityTargets,
  leaderboardScopeKey,
  mergeServerTrajectories,
  observedDesirabilityTargets,
  serverLeaderboardMetric,
  type LeaderboardMetricKey,
  type LeaderboardRow,
} from './leaderboardTypes';
import { DesirabilityEditor } from './DesirabilityEditor';
import { rankCardFields, type RankCardField } from './rankCardFields';
import {
  assignDesirabilityRanks,
  draftFromTargets,
  parseDesirabilityDraft,
  scoreModels,
  serverDesirabilityBody,
  type DesirabilityDraftMetric,
} from './desirabilityScore';
import {
  getPareto,
  getDesirability,
  isNotFound,
  type MetricGoal,
  type DesirabilityTarget,
  type ParetoRow,
  type DesirabilityRow,
} from '../../api/leaderboardScoring';

// LB-B: one column-stable number formatter, fed from the shared `formatMetric`
// (which honours the global decimal-precision store), so a column never mixes
// `1,234.5` and `0.0123`.
function formatMetric(v: number | undefined | null, metric?: string): string {
  // R² near zero would print in exponent form ("-2.59e-3"), which reads badly
  // and wraps in a narrow column; four fixed decimals keep it plain.
  if (
    (metric === 'test_rsq' || metric === 'cv_rsq') &&
    typeof v === 'number' &&
    Number.isFinite(v) &&
    v !== 0 &&
    Math.abs(v) < 0.01
  ) {
    return v.toFixed(4);
  }
  return formatMetricCentral(v, { metric });
}

export interface ModelLeaderboardProps {
  /**
   * Rendered inside another dashboard tab (Model Comparison) that already
   * shows the run's issues banner, so the leaderboard skips its own copy.
   */
  embedded?: boolean;
  /**
   * Row keys (see `leaderboardScopeKey`) the host tab's filters leave in view.
   * When set, only those rows are listed; scoring still runs over every row.
   */
  scopeKeys?: ReadonlySet<string>;
}

export function ModelLeaderboard({ embedded = false, scopeKeys }: ModelLeaderboardProps = {}) {
  const { getActiveResult } = useResultsStore();
  const navigateToModelDetails = useNavigationStore((s) => s.navigateToModelDetails);

  const activeResult = getActiveResult();
  // Stable reference for the memo dependency lists below — a bare `?? []` would
  // allocate a new array every render and defeat the React Compiler's
  // memoization (and the dependent useMemo/useEffect hooks).
  const modelStats = useMemo(
    () => activeResult?.modelStats ?? [],
    [activeResult]
  );
  // The rows the host's filters leave in view (all rows when not scoped).
  const scopedStats = useMemo(
    () => (scopeKeys ? modelStats.filter((s) => scopeKeys.has(leaderboardScopeKey(s))) : modelStats),
    [modelStats, scopeKeys]
  );

  // The table starts on the rank Model Comparison uses (mean of RMSE, MAE and
  // MAPE ranks); the select below switches this view to a single metric.
  const [chosenMetric, setPrimaryMetric] = useState<LeaderboardMetricKey | null>(null);
  const primaryMetric = chosenMetric ?? DEFAULT_LEADERBOARD_METRIC;
  const [search, setSearch] = useState('');
  const [groupFilter, setGroupFilter] = useState('');

  // Available groups for the group filter (panel / nested results).
  const availableGroups = useMemo(() => {
    const groups = new Set<string>();
    for (const s of scopedStats) {
      if (s.group) groups.add(s.group);
    }
    return Array.from(groups).sort();
  }, [scopedStats]);
  // A group picked here that the host's filters have since removed no longer
  // narrows the table.
  const activeGroupFilter = availableGroups.includes(groupFilter) ? groupFilter : '';
  // What the rank score is made of, read from the rows the ranks use (after the
  // group filter and search), so the caption and the ranks agree.
  const rankingCaption = useMemo(
    () =>
      primaryMetric === 'rank_composite'
        ? resolveRankingBasis(
            filterLeaderboardStats(scopedStats, { search, group: activeGroupFilter }),
          ).caption
        : null,
    [primaryMetric, scopedStats, search, activeGroupFilter],
  );

  // Genuine per-fold CV trajectories fetched from the backend leaderboard
  // endpoint (I9). Keyed by job + primary metric so a metric switch refetches
  // the matching trajectory metric. Stays null for imported results (no backend
  // job) — the sparkline then honestly reports "pending".
  const jobId = activeResult?.jobId;
  const isServerBacked = serverBacked(activeResult);
  const [serverRows, setServerRows] = useState<LeaderboardRowDTO[] | null>(null);

  useEffect(() => {
    let cancelled = false;
    if (!isServerBacked || !jobId) {
      // Clear any stale trajectories asynchronously (avoids a synchronous
      // setState inside the effect, which can cascade renders).
      queueMicrotask(() => {
        if (!cancelled) setServerRows(null);
      });
      return () => {
        cancelled = true;
      };
    }
    apiClient
      .getLeaderboard(jobId, serverLeaderboardMetric(primaryMetric))
      .then((resp) => {
        if (!cancelled) setServerRows(resp.rows ?? null);
      })
      .catch(() => {
        // Honest failure: drop server trajectories rather than fabricating them.
        if (!cancelled) setServerRows(null);
      });
    return () => {
      cancelled = true;
    };
  }, [isServerBacked, jobId, primaryMetric]);

  // ── E4 (2026-07-04): opt-in leaderboard scoring (Pareto front + desirability).
  // Both call the backend scoring endpoints (agent B2). Old jobs whose results
  // predate the endpoints return 404 → we hide the controls (scoringAvailable).
  const [scoringAvailable, setScoringAvailable] = useState(true);
  const [paretoOn, setParetoOn] = useState(false);
  const [desirabilityOn, setDesirabilityOn] = useState(false);
  const [serverPareto, setServerPareto] = useState<ParetoRow[] | null>(null);
  const [desirabilityRows, setDesirabilityRows] = useState<DesirabilityRow[] | null>(null);

  // Scoring metrics derived from the displayed leaderboard metrics: error
  // metrics minimize, R² maximizes. Only metrics with a real value on at least
  // one row are offered so the server never scores an all-null objective.
  const scoringMetrics = useMemo<Record<string, MetricGoal>>(() => {
    const hasReal = (key: keyof (typeof modelStats)[number]) =>
      modelStats.some((s) => {
        const v = s[key];
        return typeof v === 'number' && Number.isFinite(v);
      });
    const m: Record<string, MetricGoal> = {};
    if (hasReal('test_rmse')) m.rmse = 'minimize';
    if (hasReal('test_mae')) m.mae = 'minimize';
    if (hasReal('test_rsq')) m.r_squared = 'maximize';
    return m;
  }, [modelStats]);

  // Pareto is a multi-objective concept — only meaningful with ≥2 metrics.
  const canPareto = Object.keys(scoringMetrics).length >= 2;
  const canDesirability = Object.keys(scoringMetrics).length >= 1;

  // Default desirability targets from observed per-metric min/max across models.
  // minimize: low=best(min), high=worst(max); maximize: same bounds, goal flips
  // which end scores 1 (the "maximize inverted" contract).
  const desirabilityTargets = useMemo<Record<string, DesirabilityTarget>>(
    () => observedDesirabilityTargets(modelStats, scoringMetrics),
    [modelStats, scoringMetrics],
  );
  // Rows of several series (nested / grouped runs) are scored on each group's
  // own observed bounds, so a series' scale never decides its models' scores.
  const desirabilityGroupTargets = useMemo(
    () => groupDesirabilityTargets(modelStats, scoringMetrics),
    [modelStats, scoringMetrics],
  );
  // null = the observed ramps above. A draft is the user's own goal, bounds,
  // weight and exponent. Target goals never leave the browser.
  const baselineDraft = useMemo(() => draftFromTargets(desirabilityTargets), [desirabilityTargets]);
  // The draft is stored with the job it was edited on, so a new run reads as
  // "not customized" without clearing state in an effect.
  const [draftState, setDraftState] = useState<{
    jobId: string | undefined;
    draft: DesirabilityDraftMetric[] | null;
  }>({ jobId, draft: null });
  const draftOverride = draftState.jobId === jobId ? draftState.draft : null;
  const setDraftOverride = (draft: DesirabilityDraftMetric[] | null) => {
    setDraftState({ jobId, draft });
  };
  const activeDraft = draftOverride ?? baselineDraft;
  const parsedDraft = useMemo(() => parseDesirabilityDraft(activeDraft), [activeDraft]);
  const customized = draftOverride !== null;
  const customServerBody = useMemo(
    () => (customized && parsedDraft.ok ? serverDesirabilityBody(parsedDraft.specs) : null),
    [customized, parsedDraft],
  );
  const clientScored = customized && parsedDraft.ok && customServerBody === null;

  // Probe + fetch the Pareto front whenever the scoring metric set changes.
  // A 404 marks scoring unavailable (old job) and hides both controls.
  useEffect(() => {
    let cancelled = false;
    if (!isServerBacked || !jobId || !canPareto) {
      queueMicrotask(() => {
        if (!cancelled) setServerPareto(null);
      });
      return () => {
        cancelled = true;
      };
    }
    getPareto(jobId, scoringMetrics)
      .then((resp) => {
        if (cancelled) return;
        setServerPareto(resp.rows ?? []);
        setScoringAvailable(true);
      })
      .catch((err) => {
        if (cancelled) return;
        setServerPareto(null);
        if (isNotFound(err)) setScoringAvailable(false);
      });
    return () => {
      cancelled = true;
    };
  }, [isServerBacked, jobId, canPareto, scoringMetrics]);

  // Fetch desirability on demand when its control is enabled.
  // An unedited toggle posts the observed ramps (and per-group bounds). An
  // edit posts the user's minimise/maximise ramps and weights. A target goal
  // is scored here from the test metrics on the row.
  useEffect(() => {
    let cancelled = false;
    const clear = () => {
      queueMicrotask(() => {
        if (!cancelled) setDesirabilityRows(null);
      });
    };
    if (!desirabilityOn || !isServerBacked || !jobId) {
      clear();
      return () => {
        cancelled = true;
      };
    }
    if (customized && !parsedDraft.ok) {
      clear();
      return () => {
        cancelled = true;
      };
    }
    if (clientScored && parsedDraft.ok) {
      const scored = scoreModels(
        modelStats.map((stat) => ({
          model_id: stat.model_id,
          wflow_id: stat.wflow_id,
          group: stat.group,
          values: { rmse: stat.test_rmse, mae: stat.test_mae, r_squared: stat.test_rsq },
        })),
        parsedDraft.specs,
      );
      const rows: DesirabilityRow[] = scored.map((row) => ({
        model_id: row.model_id,
        wflow_id: row.wflow_id,
        group: row.group ?? null,
        split: 'test',
        desirability: row.desirability,
        bounds: 'pooled',
      }));
      queueMicrotask(() => {
        if (!cancelled) setDesirabilityRows(rows);
      });
      return () => {
        cancelled = true;
      };
    }
    if (!customized && Object.keys(desirabilityTargets).length === 0) {
      clear();
      return () => {
        cancelled = true;
      };
    }
    const request =
      customized && customServerBody
        ? { targets: customServerBody.targets, weights: customServerBody.weights }
        : {
            targets: desirabilityTargets,
            ...(desirabilityGroupTargets ? { group_targets: desirabilityGroupTargets } : {}),
          };
    getDesirability(jobId, request)
      .then((resp) => {
        if (cancelled) return;
        setDesirabilityRows(resp.rows ?? []);
        setScoringAvailable(true);
      })
      .catch((err) => {
        if (cancelled) return;
        setDesirabilityRows(null);
        if (isNotFound(err)) setScoringAvailable(false);
      });
    return () => {
      cancelled = true;
    };
  }, [
    desirabilityOn,
    isServerBacked,
    jobId,
    customized,
    parsedDraft,
    clientScored,
    customServerBody,
    desirabilityTargets,
    desirabilityGroupTargets,
    modelStats,
  ]);

  if (!scoringAvailable && (paretoOn || desirabilityOn)) {
    setParetoOn(false);
    setDesirabilityOn(false);
  }

  const showScoringControls = isServerBacked && scoringAvailable && (canPareto || canDesirability);
  const desirabilityActive = desirabilityOn && !!desirabilityRows && desirabilityRows.length > 0;

  /**
   * C1: the backend scores over TEST-split stats but silently falls back to
   * TRAIN when a job has no test rows (legacy / CV-only jobs), reporting which
   * via each row's `split`. Without surfacing it, a train-fitted — and therefore
   * optimistic — score is indistinguishable from a genuine test score. Collect
   * the non-test splits actually present so the UI can say so explicitly.
   */
  const scoringSplits = useMemo(() => {
    const src = [
      ...(desirabilityActive ? desirabilityRows ?? [] : []),
      ...(paretoOn ? serverPareto ?? [] : []),
    ];
    return Array.from(
      new Set(
        src
          .map((r) => (r as { split?: string }).split)
          .filter((s): s is string => typeof s === 'string' && s.length > 0 && s !== 'test'),
      ),
    );
  }, [desirabilityActive, desirabilityRows, paretoOn, serverPareto]);

  const rows = useMemo(() => {
    const built = buildLeaderboardRows(scopedStats, primaryMetric, {
      search,
      group: activeGroupFilter,
    });
    // Overlay GENUINE per-fold series; rows without a real match stay "pending".
    const withTrajectories = mergeServerTrajectories(built, serverRows);
    // Overlay opt-in scoring: attach desirability / Pareto rank and, when the
    // Pareto toggle is on, filter to the non-dominated front.
    const scored = applyScoring(withTrajectories, {
      desirabilityRows: desirabilityActive ? desirabilityRows : null,
      paretoRows: paretoOn ? serverPareto : null,
      paretoFilter: paretoOn,
    });
    const contracted =
      activeResult?.rankingContract !== 'provenance-v1'
        ? scored.map((row) => ({ ...row, rank: null }))
        : scored;
    // The composite is computed for this view, so its rank is shown even when
    // the stored primary-metric rank is withheld.
    return desirabilityActive ? assignDesirabilityRanks(contracted) : contracted;
  }, [
    scopedStats,
    primaryMetric,
    search,
    activeGroupFilter,
    serverRows,
    desirabilityActive,
    desirabilityRows,
    paretoOn,
    serverPareto,
    activeResult?.rankingContract,
  ]);

  // The CV trend column only earns its width when some row has a real series.
  const hasCvTrend = rows.some((r) => (r.cvTrajectory?.length ?? 0) >= 1);

  // The count on the Pareto button is the number of front rows in view, so it
  // follows the group filter, the search box and the host's filters, like the
  // "N models" badge and the table itself.
  const paretoFrontCount = useMemo(
    () => (paretoOn ? rows.filter((r) => r.paretoRank === 0).length : 0),
    [paretoOn, rows],
  );

  const columns: Column<LeaderboardRow>[] = useMemo(
    () => [
      {
        key: 'rank',
        header: '#',
        align: 'right',
        sortable: true,
        render: (v) => {
          const rank = v as number | null;
          if (rank == null) return <span className="text-[var(--text-muted)]">-</span>;
          if (rank === 1) {
            return (
              <span className="inline-flex items-center gap-1 text-[var(--warning-text)] font-semibold">
                <Trophy className="w-3.5 h-3.5" />1
              </span>
            );
          }
          return <span className="font-medium">{rank}</span>;
        },
      },
      {
        // The engine sits under the model name rather than in its own column,
        // which keeps the table inside its card with the desirability column on.
        key: 'model_id',
        header: 'Model',
        sortable: true,
        className: 'min-w-[10rem]',
        render: (v, row) => (
          <span className="block [overflow-wrap:anywhere]">
            {String(v)}
            {row.engine && (
              <span className="block text-xs text-[var(--text-muted)]">{row.engine}</span>
            )}
          </span>
        ),
      },
      ...(availableGroups.length > 0
        ? ([
            {
              key: 'group',
              header: 'Group',
              sortable: true,
              render: (v) => (v ? String(v) : '-'),
            },
          ] as Column<LeaderboardRow>[])
        : []),
      {
        key: 'primaryValue',
        header:
          LEADERBOARD_METRICS.find((m) => m.key === primaryMetric)?.label ?? 'Metric',
        align: 'right',
        sortable: true,
        className: 'whitespace-nowrap',
        render: (v) => (
          <span className="font-medium tabular-nums">{formatMetric(v as number | null, primaryMetric)}</span>
        ),
      },
      // E4: opt-in Derringer-Suich desirability column (server-computed).
      ...(desirabilityActive
        ? ([
            {
              key: 'desirability',
              header: 'Desirability',
              align: 'right',
              sortable: true,
              className: 'whitespace-nowrap',
              render: (v) => {
                const d = v as number | undefined;
                if (typeof d !== 'number' || !Number.isFinite(d)) {
                  return <span className="text-[var(--text-muted)]">-</span>;
                }
                return (
                  <span className="font-medium tabular-nums text-[var(--accent-text)]">
                    {d.toFixed(3)}
                  </span>
                );
              },
            },
          ] as Column<LeaderboardRow>[])
        : []),
      // Plain metric columns; the one the primary column already shows is left out.
      ...(
        [
          { key: 'test_rmse', header: 'RMSE' },
          { key: 'test_mae', header: 'MAE' },
          { key: 'test_rsq', header: 'R²' },
          { key: 'cv_rmse', header: 'CV RMSE' },
        ] as const
      )
        .filter(({ key }) => key !== primaryMetric)
        .map(
          ({ key, header }): Column<LeaderboardRow> => ({
            key,
            header,
            align: 'right',
            sortable: true,
            className: 'whitespace-nowrap',
            render: (v) => <span className="tabular-nums">{formatMetric(v as number | undefined, key)}</span>,
          }),
        ),
      // I9: inline per-fold CV sparkline. Renders a real trajectory only when the
      // backend supplied genuine fold-level data; a row without one shows an
      // honest "pending" badge — never a fabricated line. When no row has a
      // series the column is left out and a note above the table says so.
      ...(hasCvTrend ? ([{
        key: 'cvTrajectory',
        header: 'CV trend',
        render: (_v, row) => {
          const traj = row.cvTrajectory;
          if (traj && traj.length >= 2) {
            const metricLabel = row.cvTrajectoryMetric
              ? row.cvTrajectoryMetric.toUpperCase()
              : 'CV';
            return (
              <span
                title={`Per-fold ${metricLabel} across ${traj.length} folds: ${traj
                  .map((v) => v.toFixed(4))
                  .join(', ')}`}
                className="inline-block"
              >
                <Sparkline data={traj} width={72} height={22} showMinMax />
              </span>
            );
          }
          if (traj && traj.length === 1) {
            // A single real fold value: show it rather than a misleading line.
            return (
              <span
                className="text-[var(--text-secondary)] text-xs tabular-nums"
                title="Only one CV fold available"
              >
                {traj[0].toFixed(4)}
              </span>
            );
          }
          return (
            <span title="Per-fold CV series not available for this model — no fabricated trajectory">
              <Badge variant="warning" size="sm">
                pending
              </Badge>
            </span>
          );
        },
      }] as Column<LeaderboardRow>[]) : []),
      {
        // BR2: distinct key from the 'model_id' Model column above. DataTable
        // keys header/filter/body cells by String(column.key); reusing
        // 'model_id' produced React duplicate-key warnings for every row.
        // This action column renders from `row` directly and never reads the
        // cell value, so a synthetic 'actions' key is correct.
        key: 'actions',
        header: '',
        sortable: false,
        render: (_v, row) => (
          <Button
            variant="ghost"
            size="sm"
            onClick={(e) => {
              e.stopPropagation();
              navigateToModelDetails(row.model_id);
            }}
            aria-label={`Open details for ${row.model_id}`}
          >
            <ArrowUpRight className="w-4 h-4" />
          </Button>
        ),
      },
    ],
    [availableGroups.length, primaryMetric, navigateToModelDetails, desirabilityActive, hasCvTrend]
  );

  // BR2: dev-only guard against column-key collisions (the original bug shipped
  // two columns keyed 'model_id'). Keep the rendered keys in lockstep with the
  // canonical, unit-tested `getLeaderboardColumnKeys` list and fail loudly in
  // dev if a duplicate is ever reintroduced.
  if (import.meta.env.DEV) {
    const renderedKeys = columns.map((c) => String(c.key));
    const dupes = renderedKeys.filter((k, i) => renderedKeys.indexOf(k) !== i);
    if (dupes.length > 0) {
      // eslint-disable-next-line no-console
      console.error(
        `ModelLeaderboard: duplicate DataTable column keys would cause React ` +
          `duplicate-key warnings: ${[...new Set(dupes)].join(', ')}`
      );
    }
    const expected = getLeaderboardColumnKeys(availableGroups.length > 0, desirabilityActive, {
      primaryMetric,
      hasCvTrend,
    });
    if (renderedKeys.join('|') !== expected.join('|')) {
      // eslint-disable-next-line no-console
      console.warn(
        'ModelLeaderboard: rendered column keys drifted from ' +
          'getLeaderboardColumnKeys (BR2 source of truth).'
      );
    }
  }

  if (!activeResult) {
    return (
      <NoRunEmptyState shows="This panel ranks the run's models on the metric you choose." icon={Trophy} />
    );
  }
  if (modelStats.length === 0) {
    return (
      <Card>
        <CardContent>
          <EmptyState
            title="No models to rank"
            description="This run holds no model statistics, so there is nothing to rank. Run a workflow with one or more models."
            actionLabel={GO_TO_BUILD_LABEL}
            onAction={goToBuild}
            icon={Trophy}
          />
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      {!embedded && <RunIssuesBanner result={activeResult} />}
      {activeResult?.rankingContract === 'provenance-v1' && (
        <p className="text-xs text-[var(--text-muted)]">
          Ranks use holdout scores only. A CV mean stays on the CV columns and does not take a Test rank.
          The table starts on the run&apos;s primary metric when it is one of the metrics listed here, and on Test RMSE otherwise.
        </p>
      )}
      {/* LB-C: the honesty note is demoted from a full banner to a muted
          one-liner with a hover popover carrying the detail. */}
      <p className="flex items-center gap-1.5 text-xs text-[var(--muted)]">
        <AlertCircle className="w-3.5 h-3.5 shrink-0 text-[var(--text-faint)]" />
        <span>
          Rows, metrics and CV sparklines are real or marked{' '}
          <span className="font-medium text-[var(--on-surface-muted)]">pending</span>
          {' '}— never fabricated.
        </span>
        <span
          className="cursor-help underline decoration-dotted text-[var(--accent-text)]"
          title="Rows and metrics are computed from real, backend-sourced model results. Per-fold CV sparklines come from the /api/results/{job_id}/leaderboard endpoint and show genuine fold-level series; models without per-fold CV data display an explicit 'pending' badge — never a fabricated trajectory."
        >
          details
        </span>
      </p>
      {scopeKeys && scopedStats.length < modelStats.length && (
        <p className="text-xs text-[var(--muted)]" data-testid="leaderboard-scope-note">
          Lists {scopedStats.length} of {modelStats.length} model rows: the filters, metric slicers
          and constraints above apply here too. Pareto and desirability scores still compare every
          row{availableGroups.length > 1 ? ' of the same group' : ''}, including rows hidden here.
        </p>
      )}
      {availableGroups.length > 1 && (
        <p className="text-xs text-[var(--muted)]" data-testid="leaderboard-group-note">
          Each group is a separate series, so the rank (#) and the Pareto front compare models
          within a group only. Desirability uses each group's own bounds until you edit them.
        </p>
      )}

      <Card>
        {/* From `sm` up the header sticks to the top of the scroll area while
            its card is in view, so the metric, group and scoring controls stay
            in reach on a long table. `--chrome-header` is the shell header's
            height (0px inside the hub's scrollport). The background is opaque
            (the shared card-header class is transparent and sets
            `position: relative`, hence the `!` overrides). */}
        <CardHeader className="sm:!sticky sm:top-[var(--chrome-header)] z-20 !bg-[var(--bg-secondary)]">
          <div className="ipad-portrait-stack flex items-center justify-between gap-3 flex-wrap">
            <div className="ipad-portrait-full flex items-center gap-2">
              <Trophy className="w-4 h-4 text-[var(--warning)]" />
              <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                Model Leaderboard
              </h3>
              <Badge variant="info" size="sm">{rows.length} models</Badge>
            </div>
            <div className="ipad-portrait-full flex items-center gap-2 flex-wrap">
              {/* Primary metric selector. From `sm` up the selects take a fixed
                  width, so the controls share one row and the sticky header
                  stays one row tall. */}
              <div className="w-full sm:w-40">
                <Select
                  aria-label="Primary ranking metric"
                  value={primaryMetric}
                  onChange={(value) => setPrimaryMetric(value as LeaderboardMetricKey)}
                  options={LEADERBOARD_METRICS.map((m) => ({ value: m.key, label: m.label }))}
                />
              </div>
              {/* Group filter (panel / nested results only) */}
              {availableGroups.length > 0 && (
                <div className="w-full sm:w-40">
                  <Select
                    aria-label="Filter by group"
                    value={activeGroupFilter}
                    onChange={(value) => setGroupFilter(value)}
                    options={[
                      { value: '', label: 'All groups' },
                      ...availableGroups.map((g) => ({ value: g, label: g })),
                    ]}
                  />
                </div>
              )}
              {/* Search */}
              <div className="relative">
                <Search className="absolute left-2.5 top-1/2 -translate-y-1/2 w-4 h-4 text-[var(--text-muted)]" />
                <input
                  type="text"
                  aria-label="Search models"
                  placeholder="Search models…"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  className="form-control form-hit pl-8 pr-3 py-1.5 text-sm rounded-lg border border-[var(--border-primary)] bg-[var(--bg-secondary)] text-[var(--text-primary)] focus:outline-none focus:ring-2 focus:ring-[color-mix(in_srgb,var(--accent-text)_30%,transparent)]"
                />
              </div>
              {/* E4: opt-in scoring controls — shown only for server-backed
                  results whose backend exposes the scoring endpoints. */}
              {showScoringControls && canPareto && (
                <Button
                  variant={paretoOn ? 'primary' : 'outline'}
                  size="sm"
                  aria-pressed={paretoOn}
                  title="Show only the Pareto-optimal (non-dominated) models across the displayed error metrics and R²."
                  onClick={() => setParetoOn((v) => !v)}
                >
                  <GitBranch className="w-3.5 h-3.5 mr-1" />
                  Pareto front
                  {/* The count sits on the filled (primary) button, so it uses
                      the button's own ink as its fill and the button colour as
                      its text: the pair the theme guarantees to contrast. */}
                  {paretoOn && paretoFrontCount > 0 && (
                    <span
                      data-testid="pareto-front-count"
                      className="ml-1.5 inline-flex items-center rounded-full px-1.5 py-0.5 text-xs font-semibold tabular-nums bg-[var(--on-primary)] text-[var(--primary)]"
                    >
                      {paretoFrontCount}
                    </span>
                  )}
                </Button>
              )}
              {showScoringControls && canDesirability && (
                <Button
                  variant={desirabilityOn ? 'primary' : 'outline'}
                  size="sm"
                  aria-pressed={desirabilityOn}
                  title="Score each model with a Derringer-Suich desirability. Edit the goal, bounds and weight, then the rank follows the composite."
                  onClick={() => setDesirabilityOn((v) => !v)}
                >
                  <Target className="w-3.5 h-3.5 mr-1" />
                  Desirability
                </Button>
              )}
            </div>
          </div>
        </CardHeader>
        <CardContent>
          {rankingCaption && (
            <p className="mb-2 text-xs text-[var(--text-muted)]" data-testid="leaderboard-ranking-caption">
              {rankingCaption}; lower is better, each group ranked among itself.
            </p>
          )}
          {desirabilityOn && canDesirability && (
            <DesirabilityEditor
              draft={activeDraft}
              customized={customized}
              clientScored={clientScored}
              error={customized && !parsedDraft.ok ? parsedDraft.error : null}
              onChange={setDraftOverride}
              onReset={() => setDraftOverride(null)}
            />
          )}
          {desirabilityActive && (
            <p data-testid="desirability-rank-note" className="mb-3 text-xs text-[var(--text-muted)]">
              Ranked by desirability, higher is better.
              {clientScored ? ' Target goals are scored in the browser.' : ''}
            </p>
          )}
          {/* C1: never let a train-split score pass as a test score. */}
          {scoringSplits.length > 0 && (
            <div
              role="status"
              data-testid="scoring-split-warning"
              className="mb-3 flex items-start gap-2 rounded-[var(--radius-md)] border border-[var(--warning-border,var(--border))] bg-[var(--warning-surface,var(--surface-2))] px-3 py-2 text-[length:var(--text-xs)] text-[var(--on-surface)]"
            >
              <AlertTriangle
                className="mt-0.5 h-3.5 w-3.5 flex-shrink-0 text-[var(--warning-text,var(--on-surface-muted))]"
                aria-hidden="true"
              />
              <span>
                Scored on <strong>{scoringSplits.join(', ')}</strong>-split metrics, not test — this
                run has no test rows. Desirability and Pareto ranks below are{' '}
                <strong>optimistic</strong> and are not comparable with test-split scores.
              </span>
            </div>
          )}
          {/* Same rank-card pattern as ModelSummaryTable. Portrait (including
              iPad 12.9 at 1024px) shows the cards; landscape keeps the table.
              The table stays mounted so sort and row handlers still exist. */}
          <style>{`
            @media (pointer: coarse) and (orientation: portrait) {
              .rank-cards { display: block !important; }
              .rank-table { display: none !important; }
            }
          `}</style>
          <ul className="rank-cards space-y-2" aria-label="Model ranks">
            {rows.map((row, index) => {
              const showDesirability = desirabilityActive && typeof row.desirability === 'number' && Number.isFinite(row.desirability);
              const traj = row.cvTrajectory;
              // Each metric once: the primary metric is not repeated under a second label.
              const cardFields = rankCardFields(primaryMetric, showDesirability);
              const cardValue = (field: RankCardField) =>
                field.kind === 'desirability'
                  ? { label: field.label, value: (row.desirability as number).toFixed(3) }
                  : {
                      label: field.label,
                      value: formatMetric(
                        field.key === primaryMetric
                          ? row.primaryValue
                          : (row[field.key as keyof LeaderboardRow] as number | null | undefined),
                        field.key,
                      ),
                    };
              return (
                <RankCard
                  key={`${row.model_id}::${row.group ?? ''}::${index}`}
                  title={`${row.rank ?? '—'}. ${row.model || row.model_id}`}
                  subtitle={`${row.wflow_id ?? ''}${row.group ? ` · ${row.group}` : ''}`}
                  onPress={() => navigateToModelDetails(row.model_id)}
                  // H-P1-57: the active ranking metric (or desirability) leads the card.
                  metrics={cardFields.headline.map(cardValue)}
                  details={[
                    ...cardFields.details.map(cardValue),
                    { label: 'Engine', value: row.engine ? String(row.engine) : '-' },
                    ...(availableGroups.length > 0 ? [{ label: 'Group', value: row.group ? String(row.group) : '-' }] : []),
                    ...(desirabilityActive && !showDesirability ? [{ label: 'Desirability', value: '-' }] : []),
                  ]}
                  detailsExtra={
                    <div className="mt-2 flex items-center gap-2 text-xs text-[var(--muted)]">
                      <span>CV trend</span>
                      {traj && traj.length >= 2 ? (
                        <Sparkline data={traj} width={72} height={22} showMinMax />
                      ) : traj && traj.length === 1 ? (
                        <span className="tabular-nums">{traj[0].toFixed(4)}</span>
                      ) : (
                        <Badge variant="warning" size="sm">pending</Badge>
                      )}
                    </div>
                  }
                />
              );
            })}
          </ul>
          <div className="rank-table">
            {!hasCvTrend && rows.length > 0 && (
              <p className="mb-2 text-xs text-[var(--text-muted)]" data-testid="leaderboard-cv-trend-note">
                No model has a per-fold CV series in this run, so the CV trend column is hidden.
              </p>
            )}
            <DataTable
              compact
              data={rows}
              columns={columns}
              keyField={(row, index) =>
                `${row.model_id}::${row.group ?? ''}::${index}`
              }
              onRowClick={(row) => navigateToModelDetails(row.model_id)}
              emptyMessage="No models match the current filters."
            />
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

export default ModelLeaderboard;
