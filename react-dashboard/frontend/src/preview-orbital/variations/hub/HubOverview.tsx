/**
 * HubOverview — mode A of the Spatial Hub.
 *
 * A mission "home" you launch feature stations from. Top to bottom:
 *   1. a hero + live telemetry board (from useTelemetry),
 *   2. the shared <WorkflowPipeline layout="panel"/> — the BIRD'S-EYE of the real
 *      Data→Recipe→Model→Split→Tune→Execute→Results flow, derived honestly from
 *      live store state and clickable into the real Data/Build/Comparison tabs,
 *   3. a grouped grid of the 10 real stations as launch cards (Models/Analyse
 *      de-emphasised until results exist, with a Data → Build steer), and
 *   4. a run-summary area hosting the shared <ResultsGlance layout="full"/> —
 *      best RMSE, top models, recent runs and live execution progress.
 * All data is REAL app state — nothing mocked.
 *
 * Redundancy note: the prior hand-rolled "Recent activity" log (workflowHistory)
 * is intentionally REPLACED by <ResultsGlance layout="full"/>, which is strictly
 * richer (headline metrics + ranked top models + a recent-runs list that itself
 * falls back to workflowHistory when no live result sets exist + live progress).
 * Keeping both would have stacked two near-identical recent-runs lists.
 *
 * The shared <OrbitalHud/> is NOT mounted here: the parent variation owns it as a
 * single persistent instance (see hub/index.tsx) so its toast container, keyboard
 * listener and dashboard tools survive the overview↔focus transition. Mounting a
 * second copy here would duplicate the global keydown listener and stack toast
 * containers.
 *
 * Presentational only: it renders telemetry it is given and calls `onLaunch(id)`
 * to dive into a station; the embedded shared pieces read their own store slices.
 * The planet backdrop is owned by the parent variation; this is the foreground.
 */
import { useEffect, useLayoutEffect, useMemo, useRef } from 'react';

import {
  ArrowUpRight,
  Boxes,
  CircleGauge,
  Crosshair,
  Database as DatabaseIcon,
  PlayCircle,
  Rocket,
  Target,
} from 'lucide-react';

import { SECTIONS } from '../../sections';
import type { Section, SectionGroup, SectionId } from '../../types';
import type { Telemetry } from '../../useTelemetry';
import { WorkflowPipeline } from '../../pipeline/WorkflowPipeline';
import { ResultsGlance } from '../../results/ResultsGlance';

import {
  FALLBACK_ICON,
  GROUP_COLOR,
  GROUP_ORDER,
  isResultDependent,
  STATION_META,
} from './stationMeta';
import { formatCount, formatRmse } from './format';
import styles from './hub.module.css';

interface HubOverviewProps {
  telemetry: Telemetry;
  activeSectionId: SectionId;
  /**
   * Station to restore keyboard focus to on mount (the one just returned from via
   * "Back to hub"), or null on the very first overview mount where stealing focus
   * would be wrong. Lands a keyboard/SR user back on the card they launched.
   */
  restoreFocusId: SectionId | null;
  onLaunch: (id: SectionId) => void;
}

interface Band {
  group: SectionGroup;
  sections: Section[];
}

function toBands(sections: Section[]): Band[] {
  const byGroup = new Map<SectionGroup, Section[]>();
  for (const section of sections) {
    const list = byGroup.get(section.group);
    if (list) list.push(section);
    else byGroup.set(section.group, [section]);
  }
  return GROUP_ORDER.filter((group) => byGroup.has(group)).map((group) => ({
    group,
    sections: byGroup.get(group) ?? [],
  }));
}

/** Map the telemetry run state to a colour token + label for the status pill. */
function statusPresentation(state: Telemetry['runState']): { color: string; label: string } {
  switch (state) {
    case 'running':
      return { color: 'var(--accent-text)', label: 'Running' };
    case 'completed':
      return { color: 'var(--series-3)', label: 'Ready' };
    case 'failed':
      return { color: 'var(--series-6)', label: 'Failed' };
    case 'cancelled':
      return { color: 'var(--muted)', label: 'Cancelled' };
    default:
      return { color: 'var(--muted)', label: 'Idle' };
  }
}

/** H-P1-8: the overview unmounts on launch; remember where it was scrolled. */
let savedOverviewScrollTop = 0;

export function HubOverview({
  telemetry,
  activeSectionId,
  restoreFocusId,
  onLaunch,
}: HubOverviewProps): React.JSX.Element {
  const bands = useMemo(() => toBands(SECTIONS), []);
  const ordinalById = useMemo<Map<SectionId, number>>(
    () => new Map(SECTIONS.map((s, i) => [s.id, i + 1])),
    [],
  );

  // Station-card refs, keyed by SectionId, so we can restore focus to the card a
  // user returned from. Mode transitions remount this component (AnimatePresence
  // mode="wait"), so this runs once per overview entry.
  const stationRefs = useRef<Map<SectionId, HTMLButtonElement>>(new Map());
  useEffect(() => {
    if (restoreFocusId === null) return;
    stationRefs.current.get(restoreFocusId)?.focus();
  }, [restoreFocusId]);

  const scrollRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = savedOverviewScrollTop;
  }, []);

  const { hasResults, runCount, modelCount, bestRmse, historyCount, grouped, runState } = telemetry;
  const status = statusPresentation(runState);

  return (
    <div
      ref={scrollRef}
      className={styles.overviewScroll}
      onScroll={(e) => {
        savedOverviewScrollTop = e.currentTarget.scrollTop;
      }}
    >
      <div className={styles.overview}>
        {/* ----------------------------------------------------------- Masthead */}
        <div className={styles.masthead}>
          <div className={styles.hero}>
            <span className={styles.eyebrow}>
              <span className={styles.eyebrowDot} aria-hidden="true" />
              Mission Overview
            </span>
            <h1 className={styles.heroTitle}>
              Tidymodels <span className={styles.heroTitleAccent}>Spatial Hub</span>
            </h1>
            <p className={styles.heroLede}>
              Your home base for the forecasting workflow. Launch a station to dive into the real
              tool, then return here for the full picture of every run.
            </p>
            <div className={styles.heroActions}>
              <button
                type="button"
                className={`${styles.primaryCta} shell-hit`}
                onClick={() => onLaunch(hasResults ? 'details' : 'data')}
              >
                <Rocket className={styles.ctaIcon} aria-hidden="true" />
                {hasResults ? 'Review results' : 'Start with data'}
              </button>
              <button type="button" className={`${styles.ghostCta} shell-hit`} onClick={() => onLaunch('build')}>
                <PlayCircle className={styles.ctaIcon} aria-hidden="true" />
                Build a workflow
              </button>
            </div>
          </div>

          {/* ------------------------------------------------------- Telemetry */}
          <section
            className={styles.telemetry}
            aria-label="Run telemetry"
            style={{ ['--statusColor' as string]: status.color }}
          >
            <header className={styles.telemetryHead}>
              <span className={styles.telemetryTitle}>Run telemetry</span>
              <span className={styles.statusPill}>
                <span
                  className={`${styles.statusDot} ${
                    runState === 'running' ? styles.statusDotLive : ''
                  }`}
                  aria-hidden="true"
                />
                {status.label}
              </span>
            </header>
            <div className={styles.statGrid}>
              <Stat
                icon={<CircleGauge className={styles.statLabelIcon} aria-hidden="true" />}
                label="Runs"
                value={formatCount(runCount)}
                hint={`${formatCount(historyCount)} in history`}
              />
              <Stat
                icon={<Boxes className={styles.statLabelIcon} aria-hidden="true" />}
                label="Models"
                value={formatCount(modelCount)}
                hint={hasResults ? 'fitted' : 'none yet'}
                muted={!hasResults}
              />
              <Stat
                icon={<Target className={styles.statLabelIcon} aria-hidden="true" />}
                label="Best RMSE"
                value={formatRmse(bestRmse)}
                hint={bestRmse === null ? 'pending first run' : 'lowest test error'}
                muted={bestRmse === null}
              />
              <Stat
                icon={<DatabaseIcon className={styles.statLabelIcon} aria-hidden="true" />}
                label="Data"
                value={hasResults || runState !== 'idle' ? 'Loaded' : 'Awaiting'}
                hint={grouped ? 'grouped / panel' : 'single series'}
                muted={!hasResults && runState === 'idle'}
              />
            </div>
          </section>
        </div>

        {/* ------------------------------------------------- Workflow pipeline --
            The bird's-eye of the REAL end-to-end flow. Shared, self-framed panel:
            it derives each stage's status honestly from live store state and its
            nodes navigate into the real Data / Build / Comparison tabs. Sits
            directly under the masthead as the spine of the whole hub. */}
        <section className={styles.pipelineSlot} aria-label="Workflow pipeline">
          <WorkflowPipeline layout="panel" />
        </section>

        {/* ----------------------------------------------------- Steer (pre-run) */}
        {!hasResults && (
          <div className={styles.steer} role="note">
            <Crosshair className={styles.steerIcon} aria-hidden="true" />
            <p className={styles.steerBody}>
              No runs yet. Start in <strong>Data</strong> to load your series, then configure and run
              a workflow in <strong>Build</strong>. The <strong>Models</strong> &amp;{' '}
              <strong>Analyse</strong> stations light up once a run completes.
            </p>
          </div>
        )}

        {/* --------------------------------------------------------- Stations */}
        <div className={styles.sectionHeading}>
          <div className={styles.sectionHeadingText}>
            <h2 className={styles.sectionHeadingTitle}>Stations</h2>
            <span className={styles.sectionHeadingHint}>launch a tool</span>
          </div>
          <span className={styles.sectionHeadingMeta}>{SECTIONS.length} TOTAL</span>
        </div>

        {bands.map((band) => {
          const groupDimmed =
            !hasResults && band.sections.every((sec) => isResultDependent(band.group, sec.id));
          const hue = GROUP_COLOR[band.group];
          return (
            <section
              key={band.group}
              className={`${styles.group} ${groupDimmed ? styles.groupDimmed : ''}`}
              aria-label={`${band.group} stations`}
              style={{ ['--groupColor' as string]: hue }}
            >
              <div className={styles.groupLabel}>
                <span className={styles.groupLabelTick} aria-hidden="true" />
                {band.group}
                <span className={styles.groupCount}>
                  {band.sections.length} {band.sections.length === 1 ? 'station' : 'stations'}
                </span>
              </div>
              <div className={styles.stationGrid}>
                {band.sections.map((section) => {
                  const meta = STATION_META[section.id];
                  const Icon = meta?.icon ?? FALLBACK_ICON;
                  const ordinal = ordinalById.get(section.id) ?? 0;
                  const isActive = section.id === activeSectionId;
                  // The footer badge only carries signal for result-dependent
                  // groups: "Live" once results exist, "After run" while dimmed.
                  // For Workflow/Explore it would merely repeat the group header +
                  // spine colour, so we omit it there to cut visual noise.
                  const dependent = isResultDependent(band.group, section.id);
                  const dimmed = !hasResults && dependent;
                  const liveBadge = hasResults && dependent;
                  return (
                    <button
                      key={section.id}
                      ref={(el) => {
                        if (el) stationRefs.current.set(section.id, el);
                        else stationRefs.current.delete(section.id);
                      }}
                      type="button"
                      onClick={() => onLaunch(section.id)}
                      aria-current={isActive ? 'true' : undefined}
                      className={`${styles.station} ${isActive ? styles.stationActive : ''} ${
                        dimmed ? styles.stationDimmed : ''
                      }`}
                    >
                      <div className={styles.stationTopRow}>
                        <span className={styles.stationGlyph} aria-hidden="true">
                          <Icon />
                        </span>
                        <span className={styles.stationOrdinal}>
                          {String(ordinal).padStart(2, '0')}
                        </span>
                      </div>
                      <span className={styles.stationLabel}>{section.label}</span>
                      <span className={styles.stationDesc}>{meta?.blurb ?? section.group}</span>
                      <div className={styles.stationFoot}>
                        <span className={styles.stationLaunch}>
                          Open
                          <ArrowUpRight className={styles.stationLaunchIcon} aria-hidden="true" />
                        </span>
                        {dependent && (
                          <span
                            className={`${styles.stationBadge} ${
                              liveBadge ? styles.stationBadgeLive : ''
                            }`}
                          >
                            {dimmed ? 'After run' : 'Live'}
                          </span>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>
            </section>
          );
        })}

        {/* ------------------------------------------------------- Run summary --
            Results-at-a-glance for the whole hub: best RMSE, ranked top models,
            recent runs and (while a run is in flight) live execution progress.
            The shared, self-framed full panel. Its rows cross-navigate into the
            real Details / Comparison tabs. This REPLACES the former hand-rolled
            activity log (it subsumes it — and falls back to workflowHistory when
            no live result sets are present). */}
        <section className={styles.runSummary} aria-label="Run summary">
          <div className={styles.sectionHeading}>
            <div className={styles.sectionHeadingText}>
              <h2 className={styles.sectionHeadingTitle}>Run summary</h2>
              <span className={styles.sectionHeadingHint}>results at a glance</span>
            </div>
            <span className={styles.sectionHeadingMeta}>
              {formatCount(historyCount)} LOGGED
            </span>
          </div>
          <ResultsGlance layout="full" />
        </section>
      </div>
    </div>
  );
}

interface StatProps {
  icon: React.JSX.Element;
  label: string;
  value: string;
  hint: string;
  muted?: boolean;
}

function Stat({ icon, label, value, hint, muted = false }: StatProps): React.JSX.Element {
  return (
    <div className={styles.stat}>
      <span className={styles.statLabel}>
        {icon}
        {label}
      </span>
      <span className={`${styles.statValue} ${muted ? styles.statValueMuted : ''}`}>{value}</span>
      <span className={styles.statHint}>{hint}</span>
    </div>
  );
}
