/**
 * WorkflowPipeline — the spatial expression of the REAL end-to-end workflow:
 *
 *   Data → Recipe → Model → Split → Tune → Execute → Results
 *
 * This is the centrepiece of "workflow integrated into the design". It is BOTH
 * a status display and a navigator:
 *
 *   · STATUS is derived HONESTLY from live store state — never mocked:
 *       - Data     done   ← a file is selected AND an outcome column is set
 *       - Recipe   done   ← a recipe carries steps or a real (non-placeholder) formula
 *       - Model    done   ← at least one model is enabled
 *       - Split    done   ← a split is configured (explicit dates or CV enabled,
 *                            or a non-default train/test fraction)
 *       - Tune     done   ← a tuning method other than 'none' is chosen
 *       - Execute  state  ← workflowStore.executionStatus.status drives
 *                            running / completed (done) / failed
 *       - Results  done   ← resultsStore.results is non-empty
 *     The ACTIVE node is whichever stage maps to useOrbitalNav.activeSectionId.
 *     A node is LOCKED (dimmed, never hard-disabled) when the flow has not yet
 *     reached it — i.e. an earlier required stage is incomplete.
 *
 *   · NAVIGATION on click uses the REAL navigationStore via useOrbitalNav:
 *       - Data                      → setActiveSection('data')
 *       - Recipe/Model/Split/Tune/Execute → setActiveSection('build')
 *         (the real UnifiedWorkflowBuilder hosts those sub-steps)
 *       - Results                   → setActiveSection('comparison')
 *
 * Three layouts (`layout` prop) share one node markup:
 *   · strip — a horizontal instrument band (default)
 *   · rail  — a vertical spine
 *   · panel — a framed card with a header + completion meter
 *
 * Accessibility is a primary constraint: the stops are a single labelled list
 * with ROVING TABINDEX (Arrow/Home/End move focus, Enter/Space activate via the
 * native button), aria-current marks the active stage, and every glyph state is
 * mirrored in a screen-reader label. Tabular numerals throughout; calm,
 * token-eased motion that honours prefers-reduced-motion.
 *
 * Owned by the pipeline agent — touches only src/preview-orbital/pipeline/.
 * Imports shared stores/hooks READ-ONLY.
 */
import { useCallback, useMemo, useRef } from 'react';
import { Check, X } from 'lucide-react';

import { useNavigationStore, type BuilderSectionId } from '../../store/navigationStore';
import { useResultsStore } from '../../store/resultsStore';
import { useWorkflowStore } from '../../store/workflowStore';
import { useOrbitalNav } from '../useOrbitalNav';
import { useBuilderVersusRun } from '../../features/experiments/useBuilderVersusRun';
import type { SectionId } from '../types';

import styles from './WorkflowPipeline.module.css';

export interface WorkflowPipelineProps {
  layout?: 'strip' | 'rail' | 'panel';
}

/** The seven canonical workflow stages, in flow order. */
type StageId = 'data' | 'recipe' | 'model' | 'split' | 'tune' | 'execute' | 'results';

/** A node's derived status. `locked` stays operable — never hard-disabled. */
type StageStatus = 'done' | 'active' | 'running' | 'failed' | 'locked' | 'pending';

interface StageDef {
  id: StageId;
  label: string;
  /** Real section the click navigates to (via useOrbitalNav). */
  section: SectionId;
  /** Builder section the click scrolls to (H-P1-16); only Build stages carry one. */
  builderSection?: BuilderSectionId;
}

/** Static stage definitions + their navigation targets (per the spec). */
const STAGES: readonly StageDef[] = [
  { id: 'data', label: 'Data', section: 'data' },
  { id: 'recipe', label: 'Recipe', section: 'build', builderSection: 'recipe' },
  { id: 'model', label: 'Model', section: 'build', builderSection: 'model' },
  { id: 'split', label: 'Split', section: 'build', builderSection: 'split' },
  { id: 'tune', label: 'Tune', section: 'build', builderSection: 'tuning' },
  { id: 'execute', label: 'Execute', section: 'build', builderSection: 'execute' },
  { id: 'results', label: 'Results', section: 'comparison' },
];

/** Section ids that, when active, light up the corresponding stage node. */
const SECTION_TO_ACTIVE_STAGE: Partial<Record<SectionId, StageId>> = {
  data: 'data',
  build: 'execute', // fallback only; H-P1-16 derives the Build stage from the builder's section
  comparison: 'results',
};

/** Builder section id to pipeline stage (the builder calls Tune "tuning"). */
const BUILDER_SECTION_TO_STAGE: Partial<Record<BuilderSectionId, StageId>> = {
  data: 'data',
  recipe: 'recipe',
  model: 'model',
  split: 'split',
  tuning: 'tune',
  execute: 'execute',
};

interface StageView {
  def: StageDef;
  status: StageStatus;
  /** short, honest one-line state caption (rail/panel layouts show it). */
  meta: string;
  /** whether this stage's completion requirement is satisfied (flow reached it). */
  complete: boolean;
}

export function WorkflowPipeline({ layout = 'strip' }: WorkflowPipelineProps = {}): React.JSX.Element {
  const { activeSectionId, setActiveSection } = useOrbitalNav();
  // H-P1-16: the builder reports the section it shows; a tapped stage sets the
  // pending one, so the highlight follows the tap even before the builder scrolls.
  const activeBuilderSection = useNavigationStore((s) => s.activeBuilderSection);
  const pendingBuilderSection = useNavigationStore((s) => s.pendingBuilderSection);
  const setPendingBuilderSection = useNavigationStore((s) => s.setPendingBuilderSection);

  // ---- REAL state reads (no mock data) -----------------------------------
  const selectedFileId = useWorkflowStore((s) => s.dataConfig.selectedFileId);
  const outcomeColumn = useWorkflowStore((s) => s.dataConfig.outcomeColumn);
  const fileCount = useWorkflowStore((s) => s.files.length);
  const recipes = useWorkflowStore((s) => s.recipes);
  const models = useWorkflowStore((s) => s.models);
  const tuningMethod = useWorkflowStore((s) => s.workflowSetConfig.tuningMethod);
  const split = useWorkflowStore((s) => s.timeSeriesSplitConfig);
  const execStatus = useWorkflowStore((s) => s.executionStatus.status);
  const resultCount = useResultsStore((s) => s.results.length);
  // The stages describe the builder. When the builder no longer holds what the
  // open run was submitted with, say so, so it is not read as that run's set-up.
  const builderIsDraft = useBuilderVersusRun() === 'draft';

  // ---- Honest per-stage completion ---------------------------------------
  const dataDone = Boolean(selectedFileId) && fileCount > 0 && Boolean(outcomeColumn);

  const enabledRecipe = useMemo(
    () =>
      recipes.some(
        (r) => r.steps.length > 0 || (r.formula && !r.formula.startsWith('outcome ~')),
      ),
    [recipes],
  );
  const recipeStepCount = useMemo(
    () => recipes.reduce((sum, r) => sum + r.steps.length, 0),
    [recipes],
  );

  const enabledModels = useMemo(() => models.filter((m) => m.enabled), [models]);
  const modelDone = enabledModels.length > 0;

  // A split is "configured" when the user has gone beyond the bare default:
  // explicit boundary dates, CV enabled, or a non-default fraction.
  const splitDone =
    split.useExplicitDates || split.cvEnabled || Math.abs(split.trainTestSplit - 0.8) > 1e-9;

  const tuneDone = tuningMethod !== 'none';

  const resultsDone = resultCount > 0;

  // Execute carries the live run state — it is the spine of the pipeline.
  const executeStatus: 'idle' | 'running' | 'completed' | 'failed' | 'cancelled' = execStatus;
  const executeRunning = executeStatus === 'running';
  const executeFailed = executeStatus === 'failed' || executeStatus === 'cancelled';
  const executeDone = executeStatus === 'completed' || resultsDone;

  const builderSection = activeBuilderSection ?? pendingBuilderSection;
  const activeStage =
    activeSectionId === 'build' && builderSection
      ? (BUILDER_SECTION_TO_STAGE[builderSection] ?? SECTION_TO_ACTIVE_STAGE.build)
      : SECTION_TO_ACTIVE_STAGE[activeSectionId];

  // ---- Build the ordered view models (status + caption) ------------------
  const stages = useMemo<StageView[]>(() => {
    // "flow reached" gates: a stage is no longer locked once its required
    // upstream dependency is satisfied. Earlier required stages: Data → Recipe →
    // Model → (Split/Tune optional) → Execute → Results.
    const completeById: Record<StageId, boolean> = {
      data: dataDone,
      recipe: enabledRecipe,
      model: modelDone,
      split: splitDone,
      tune: tuneDone,
      execute: executeDone,
      results: resultsDone,
    };

    // A stage unlocks when the prior REQUIRED stage is done. Split & Tune are
    // optional refinements, so they don't gate Execute; Execute only needs a
    // model. Results unlocks once Execute has produced something.
    const unlocked: Record<StageId, boolean> = {
      data: true,
      recipe: dataDone,
      model: dataDone,
      split: dataDone,
      tune: dataDone,
      execute: modelDone,
      results: executeDone || executeRunning,
    };

    const captionFor = (id: StageId): string => {
      switch (id) {
        case 'data':
          return dataDone
            ? `${outcomeColumn ?? 'outcome'} · ${fileCount} file${fileCount === 1 ? '' : 's'}`
            : selectedFileId
              ? 'Set the outcome column'
              : 'Upload a series';
        case 'recipe':
          return enabledRecipe
            ? `${recipeStepCount} step${recipeStepCount === 1 ? '' : 's'}`
            : 'No steps yet';
        case 'model':
          return modelDone
            ? `${enabledModels.length} model${enabledModels.length === 1 ? '' : 's'}`
            : 'No model enabled';
        case 'split':
          return splitDone
            ? split.cvEnabled
              ? `CV · ${split.slices} slices`
              : split.useExplicitDates
                ? 'Explicit dates'
                : `${Math.round(split.trainTestSplit * 100)}% train`
            : 'Default 80 / 20';
        case 'tune':
          return tuneDone ? tuningMethod.replace(/_/g, ' ') : 'No tuning';
        case 'execute':
          if (executeRunning) return 'Running…';
          if (executeFailed) return executeStatus === 'cancelled' ? 'Cancelled' : 'Failed';
          if (executeDone) return 'Completed';
          return modelDone ? 'Ready to run' : 'Configure a model';
        case 'results':
          return resultsDone
            ? `${resultCount} run${resultCount === 1 ? '' : 's'}`
            : 'Awaiting a run';
        default:
          return '';
      }
    };

    const statusFor = (id: StageId): StageStatus => {
      const isActive = activeStage === id;
      if (id === 'execute') {
        if (executeRunning) return 'running';
        if (executeFailed) return 'failed';
        if (isActive) return 'active';
        if (executeDone) return 'done';
        return unlocked.execute ? 'pending' : 'locked';
      }
      if (id === 'results') {
        if (isActive) return 'active';
        if (resultsDone) return 'done';
        return unlocked.results ? 'pending' : 'locked';
      }
      // Config stages: done dominates so a completed-but-active stage still
      // reads as "active" (current focus), else done, else pending/locked.
      if (isActive) return 'active';
      if (completeById[id]) return 'done';
      return unlocked[id] ? 'pending' : 'locked';
    };

    return STAGES.map((def) => ({
      def,
      status: statusFor(def.id),
      meta: captionFor(def.id),
      complete: completeById[def.id],
    }));
  }, [
    dataDone,
    enabledRecipe,
    modelDone,
    splitDone,
    tuneDone,
    executeDone,
    executeRunning,
    executeFailed,
    executeStatus,
    resultsDone,
    resultCount,
    recipeStepCount,
    enabledModels.length,
    outcomeColumn,
    fileCount,
    selectedFileId,
    split,
    tuningMethod,
    activeStage,
  ]);

  const completedCount = stages.filter((s) => s.complete).length;
  const totalStages = stages.length;
  const progressPct = Math.round((completedCount / totalStages) * 100);

  // ---- Roving tabindex across the stops ----------------------------------
  const buttonRefs = useRef<Map<StageId, HTMLButtonElement | null>>(new Map());
  const focusStage = useCallback((id: StageId): void => {
    buttonRefs.current.get(id)?.focus();
  }, []);

  const handleKeyDown = useCallback(
    (event: React.KeyboardEvent<HTMLButtonElement>, currentId: StageId): void => {
      const index = STAGES.findIndex((s) => s.id === currentId);
      if (index === -1) return;
      let next: number | null = null;
      switch (event.key) {
        case 'ArrowRight':
        case 'ArrowDown':
          next = (index + 1) % STAGES.length;
          break;
        case 'ArrowLeft':
        case 'ArrowUp':
          next = (index - 1 + STAGES.length) % STAGES.length;
          break;
        case 'Home':
          next = 0;
          break;
        case 'End':
          next = STAGES.length - 1;
          break;
        default:
          return;
      }
      if (next !== null) {
        event.preventDefault();
        focusStage(STAGES[next].id);
      }
    },
    [focusStage],
  );

  // The roving "tab stop" is the active stage, else the first incomplete one,
  // else the first stage — so Tab always lands somewhere meaningful.
  const tabStopId = useMemo<StageId>(() => {
    const act = stages.find((s) => s.status === 'active');
    if (act) return act.def.id;
    const live = stages.find((s) => s.status === 'running');
    if (live) return live.def.id;
    const firstPending = stages.find((s) => s.status === 'pending' || s.status === 'locked');
    return firstPending?.def.id ?? stages[0].def.id;
  }, [stages]);

  const statusWord: Record<StageStatus, string> = {
    done: 'complete',
    active: 'current',
    running: 'running',
    failed: 'needs attention',
    locked: 'locked, not yet reachable',
    pending: 'pending',
  };

  return (
    <div
      className={`${styles.pipeline} ${styles[layout]}`}
      data-orbital-pipeline={layout}
      data-progress={progressPct}
    >
      <div className={styles.head}>
        <div className={styles.headText}>
          <span className={styles.eyebrow}>
            <span className={styles.eyebrowDot} aria-hidden="true" />
            Workflow
          </span>
          {layout === 'panel' && <h2 className={styles.title}>Pipeline</h2>}
          {builderIsDraft && (
            <span
              className={styles.draftTag}
              data-testid="pipeline-builder-draft"
              title="The builder holds different settings from the open run. These stages describe the builder, not the results on screen."
            >
              Builder draft
              <span className={styles.srOnly}>
                : the builder holds different settings from the open run, so these stages describe the
                builder, not the results on screen.
              </span>
            </span>
          )}
        </div>
        <span className={styles.progressStamp} aria-hidden="true">
          <strong>{completedCount}</strong> / {totalStages} stages
        </span>
      </div>

      {layout === 'panel' && (
        <div
          className={styles.meter}
          role="progressbar"
          aria-label="Workflow completion"
          aria-valuemin={0}
          aria-valuemax={totalStages}
          aria-valuenow={completedCount}
          aria-valuetext={`${completedCount} of ${totalStages} stages complete`}
        >
          <span className={styles.meterFill} style={{ width: `${progressPct}%` }} />
        </div>
      )}

      <ol
        className={styles.track}
        role="list"
        aria-label={`Workflow pipeline — ${completedCount} of ${totalStages} stages complete`}
      >
        {stages.map((stage, idx) => {
          const { def, status, meta } = stage;
          const isActive = status === 'active';
          const isDone = status === 'done';
          const isRunning = status === 'running';
          const isFailed = status === 'failed';
          const isLocked = status === 'locked';
          // The connector BEFORE this node reflects the PREVIOUS stage's flow.
          const prev = idx > 0 ? stages[idx - 1] : null;
          const connectorDone = prev ? prev.complete : false;
          const connectorRunning = prev ? prev.status === 'running' : false;

          const stateClass = isActive
            ? styles.active
            : isRunning
              ? styles.running
              : isFailed
                ? styles.failed
                : isDone
                  ? styles.done
                  : isLocked
                    ? styles.locked
                    : '';

          const a11yLabel = `Stage ${idx + 1} of ${totalStages}: ${def.label}, ${statusWord[status]}. ${meta}.`;

          return (
            <li key={def.id} className={styles.stop}>
              {idx > 0 && (
                <span
                  className={`${styles.connector} ${connectorDone ? styles.connectorDone : ''} ${
                    connectorRunning ? styles.connectorRunning : ''
                  }`}
                  aria-hidden="true"
                >
                  <span className={styles.connectorLine} />
                </span>
              )}

              <button
                type="button"
                ref={(el) => {
                  buttonRefs.current.set(def.id, el);
                }}
                className={`${styles.node} ${stateClass}`}
                // Roving tabindex: only one stop is in the tab order; arrows move.
                tabIndex={def.id === tabStopId ? 0 : -1}
                aria-current={isActive ? 'step' : undefined}
                aria-label={a11yLabel}
                title={`${def.label} — ${meta}`}
                onClick={() => {
                  if (def.builderSection) setPendingBuilderSection(def.builderSection);
                  setActiveSection(def.section);
                }}
                onKeyDown={(event) => handleKeyDown(event, def.id)}
              >
                <span className={styles.glyph} aria-hidden="true">
                  {isDone ? (
                    <Check className={styles.glyphIcon} strokeWidth={2.5} />
                  ) : isFailed ? (
                    <X className={styles.glyphIcon} strokeWidth={2.5} />
                  ) : (
                    String(idx + 1).padStart(2, '0')
                  )}
                </span>
                <span className={styles.nodeText}>
                  <span className={styles.nodeLabel}>{def.label}</span>
                  <span className={styles.nodeMeta}>{meta}</span>
                </span>
                {isActive && <span className={styles.activeCaret} aria-hidden="true" />}
              </button>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
