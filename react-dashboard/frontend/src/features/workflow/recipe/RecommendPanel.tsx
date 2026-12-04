/**
 * RecommendPanel — the "Recommend steps" affordance for the Recipe Studio Library.
 *
 * Surfaces the backend `recommend_recipe_steps` rule engine (POST
 * /api/recipes/recommend, already exposed via `recommendRecipeSteps()` in
 * src/api/recipes.ts) as an inline, additive panel inside the Library rail. It
 * is NOT a modal — the Library is already a rail, so the panel slides in below
 * the search toolbar and the main step list stays visible beneath it.
 *
 * Data it sends (read from the shared store / recipe context, never threaded as
 * props — see the GAP notes in the feature research):
 *   • dataset_id  ← dataConfig.selectedFileId   (the loaded CSV)
 *   • outcome     ← dataConfig.outcomeColumn     (the assigned target column)
 *   • model_type  ← models[0]?.type              (the first configured model)
 *   • intent      ← "prediction"                 (the backend default; no Studio UI yet)
 *
 * What it renders: three priority tiers (essential / recommended / optional),
 * each row showing the step's human label (resolved through the existing
 * `getStepDefinition` catalog) + the engine's plain-English reason (verbatim),
 * with a one-click "Add" that calls `onInsert(step.type, overrides)` — the SAME
 * prop the StepCard uses. The engine's suggested params/columns travel as the
 * overrides, so the inserted step starts from the suggestion; the user refines
 * it in the Inspector afterwards.
 *
 * The trigger button is gated disabled (with an explanatory tooltip) until both a
 * dataset and an outcome are available, so it never fires a doomed request.
 */
import { useCallback, useEffect, useId, useRef, useState } from 'react';
import {
  Wand2,
  Loader2,
  Plus,
  RotateCcw,
  ChevronDown,
  ChevronRight,
} from 'lucide-react';

import { Badge } from '../../../components/ui/Badge';
import { ApiError } from '../../../api/client';
import {
  recommendRecipeSteps,
  type RecipeRecommendation,
  type RecipeRecommendationsResponse,
} from '../../../api/recipes';
import { getStepDefinition } from '../../../data/recipeSteps';
import { useScopedWorkflowStoreApi } from '../../../store/workflowStoreContext';
import { asOfBody } from '../../../services/asOf';
import { mapEngineStepConfig } from './mapEngineStepConfig';
import type { InsertStepOverrides } from './types';

/** A fetch lifecycle as a tagged union so loading/error/empty are exhaustive. */
type FetchState =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'success'; data: RecipeRecommendationsResponse }
  | { status: 'error'; message: string };

/** The three tiers, in display order, with their badge variant + accent. */
const TIERS: ReadonlyArray<{
  key: keyof RecipeRecommendationsResponse;
  label: string;
  badge: 'success' | 'info' | 'outline';
  /** Expanded by default? Optional is collapsed to keep the panel compact. */
  defaultOpen: boolean;
}> = [
  { key: 'essential', label: 'Essential', badge: 'success', defaultOpen: true },
  { key: 'recommended', label: 'Recommended', badge: 'info', defaultOpen: true },
  { key: 'optional', label: 'Optional', badge: 'outline', defaultOpen: false },
];

export interface RecommendPanelProps {
  /** Insert a step of the given catalog type (the SAME prop the Library uses). */
  onInsert: (stepType: string, overrides?: InsertStepOverrides) => void;
  /** The loaded dataset id, or null when none is selected. */
  datasetId: string | null;
  /** The assigned outcome column, or null when none is assigned. */
  outcome: string | null;
  /** The first configured model's parsnip type, used to bias the engine. */
  modelType?: string | null;
  /**
   * Open the panel from outside: a new positive value (including the one
   * present at mount) opens it, requests the recommendations when a dataset
   * and outcome exist, and scrolls the panel into view.
   */
  openRequest?: number;
}

/** True when both the dataset and outcome are present (the request can fire). */
function canRecommend(datasetId: string | null, outcome: string | null): boolean {
  return Boolean(datasetId) && Boolean(outcome);
}

/**
 * One recommendation row: the step's human label (from the catalog, falling back
 * to the raw `step` id in monospace when unknown), the reason as muted text, and
 * an "Add" button. Unknown / disabled steps grey the Add button with a tooltip
 * rather than silently failing.
 */
function RecommendationRow({
  rec,
  onInsert,
}: {
  rec: RecipeRecommendation;
  onInsert: (stepType: string, overrides?: InsertStepOverrides) => void;
}): React.JSX.Element {
  const def = getStepDefinition(rec.step);
  const label = def?.name ?? rec.step;
  const unknown = !def;
  const disabled = unknown || Boolean(def?.disabled);
  const addTitle = unknown
    ? 'Not available in the step catalog'
    : def?.disabled
      ? 'Not available in current backend version'
      : `Add ${label}`;

  return (
    <li className="flex items-start gap-2 px-2 py-1.5 rounded bg-[var(--bg-tertiary)]">
      <button
        type="button"
        onClick={() => !disabled && onInsert(rec.step, mapEngineStepConfig(rec))}
        disabled={disabled}
        title={addTitle}
        aria-label={
          disabled ? `${label} — ${addTitle}` : `Add ${label} step: ${rec.reason}`
        }
        className={`mt-0.5 inline-flex items-center justify-center w-5 h-5 rounded shrink-0 transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] ${
          disabled
            ? 'opacity-40 cursor-not-allowed text-[var(--text-muted)]'
            : 'text-[var(--accent-text)] hover:bg-[var(--bg-hover)]'
        }`}
      >
        <Plus className="w-3.5 h-3.5" aria-hidden="true" />
      </button>
      <div className="flex-1 min-w-0">
        {unknown ? (
          <p className="text-xs font-mono text-[var(--text-primary)] truncate">{rec.step}</p>
        ) : (
          <p className="text-xs font-medium text-[var(--text-primary)] truncate">{label}</p>
        )}
        {rec.reason && (
          <p className="text-xs leading-snug text-[var(--text-muted)] line-clamp-3">
            {rec.reason}
          </p>
        )}
      </div>
    </li>
  );
}

/** One collapsible tier section. Hidden entirely when its list is empty. */
function TierSection({
  label,
  badge,
  recs,
  defaultOpen,
  onInsert,
}: {
  label: string;
  badge: 'success' | 'info' | 'outline';
  recs: RecipeRecommendation[];
  defaultOpen: boolean;
  onInsert: (stepType: string, overrides?: InsertStepOverrides) => void;
}): React.JSX.Element | null {
  const [open, setOpen] = useState(defaultOpen);
  const bodyId = useId();
  if (recs.length === 0) return null;
  const Chevron = open ? ChevronDown : ChevronRight;
  return (
    <section>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-controls={bodyId}
        className="w-full flex items-center gap-2 px-1 py-1 text-left rounded hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
      >
        <Chevron className="w-3.5 h-3.5 text-[var(--text-muted)]" aria-hidden="true" />
        <span className="text-xs font-semibold text-[var(--text-primary)]">{label}</span>
        <Badge variant={badge} size="sm">
          {recs.length}
        </Badge>
      </button>
      {open && (
        <ul id={bodyId} className="mt-1 flex flex-col gap-1">
          {recs.map((rec) => (
            <RecommendationRow key={rec.step} rec={rec} onInsert={onInsert} />
          ))}
        </ul>
      )}
    </section>
  );
}

export function RecommendPanel({
  onInsert,
  datasetId,
  outcome,
  modelType,
  openRequest,
}: RecommendPanelProps): React.JSX.Element {
  const [open, setOpen] = useState(false);
  const [fetchState, setFetchState] = useState<FetchState>({ status: 'idle' });
  const workflowStore = useScopedWorkflowStoreApi();
  const panelId = useId();
  const rootRef = useRef<HTMLDivElement>(null);

  const ready = canRecommend(datasetId, outcome);
  const disabledReason = !datasetId
    ? 'Upload and select a dataset first'
    : !outcome
      ? 'Assign an outcome column in the Configure tab first'
      : undefined;

  const fetchRecommendations = useCallback(async () => {
    if (!datasetId || !outcome) return;
    setFetchState({ status: 'loading' });
    try {
      const stored = workflowStore.getState().dataConfig;
      const snapshot = asOfBody(stored.asOf, stored.dateColumn, stored.groupColumn);
      const data = await recommendRecipeSteps({
        datasetId,
        outcome,
        modelType: modelType ?? null,
        intent: 'prediction',
        ...(snapshot
          ? {
              as_of: snapshot.as_of,
              date_column: snapshot.date_column,
              group_column: snapshot.group_column,
            }
          : {}),
      });
      setFetchState({ status: 'success', data });
    } catch (err) {
      const message =
        err instanceof ApiError
          ? err.message
          : 'Could not load suggestions. Check that the backend is running.';
      setFetchState({ status: 'error', message });
    }
  }, [datasetId, outcome, modelType, workflowStore]);

  // Toggle the panel; fetch on first open (and on explicit Retry / Refresh), not
  // on mount — so no doomed request fires before a dataset/outcome exist.
  const onToggle = useCallback(() => {
    setOpen((wasOpen) => {
      const nowOpen = !wasOpen;
      if (nowOpen && fetchState.status === 'idle') {
        void fetchRecommendations();
      }
      return nowOpen;
    });
  }, [fetchState.status, fetchRecommendations]);

  // Invalidate stale results when the dataset/outcome/model changes.
  // `fetchState` used to persist across the panel's whole lifetime, so
  // switching datasets or reassigning the outcome column while (or after)
  // the panel had already fetched once left it showing suggestions for a
  // DIFFERENT dataset/outcome/model combination — the guard above only ever
  // fires on the first-ever open. Skip the very first render (mount) so this
  // doesn't turn into a fetch-on-mount; only react to actual changes.
  const isMountRef = useRef(true);
  useEffect(() => {
    if (isMountRef.current) {
      isMountRef.current = false;
      return;
    }
    setFetchState({ status: 'idle' });
    if (open) {
      void fetchRecommendations();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId, outcome, modelType]);

  // An outside request (the Recipe section's "Recommend steps" button) opens
  // the panel and lists the recommendations in one press. Each request value is
  // honoured once.
  const seenOpenRequest = useRef(0);
  useEffect(() => {
    if (!openRequest || openRequest <= 0 || openRequest === seenOpenRequest.current) return;
    seenOpenRequest.current = openRequest;
    setOpen(true);
    if (datasetId && outcome) void fetchRecommendations();
    rootRef.current?.scrollIntoView?.({ block: 'nearest' });
  }, [openRequest, datasetId, outcome, fetchRecommendations]);

  const totalCount =
    fetchState.status === 'success'
      ? fetchState.data.essential.length +
        fetchState.data.recommended.length +
        fetchState.data.optional.length
      : 0;

  return (
    <div ref={rootRef} className="flex flex-col gap-2">
      <button
        type="button"
        onClick={onToggle}
        disabled={!ready}
        aria-pressed={open}
        aria-expanded={open}
        aria-controls={panelId}
        title={disabledReason}
        data-testid="recommend-steps"
        aria-label="Recommend steps"
        className={`inline-flex items-center gap-2 self-start px-2.5 py-1.5 rounded-md text-xs font-medium border transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] ${
          ready
            ? 'border-[var(--border-secondary)] text-[var(--text-primary)] bg-[var(--bg-tertiary)] hover:bg-[var(--bg-hover)]'
            : 'border-[var(--border-secondary)] text-[var(--text-muted)] opacity-50 cursor-not-allowed'
        }`}
      >
        {fetchState.status === 'loading' ? (
          <Loader2 className="w-3.5 h-3.5 animate-spin" aria-hidden="true" />
        ) : (
          <Wand2 className="w-3.5 h-3.5 text-[var(--accent-text)]" aria-hidden="true" />
        )}
        <span>Recommend steps</span>
      </button>

      {open && (
        <div
          id={panelId}
          className="rounded-lg border border-[var(--border-secondary)] bg-[var(--bg-primary)] p-2 max-h-[40vh] overflow-y-auto"
        >
          {fetchState.status === 'loading' && (
            <div
              className="flex items-center gap-2 px-1 py-2 text-xs text-[var(--text-muted)]"
              role="status"
              aria-live="polite"
            >
              <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />
              <span>Fetching suggestions…</span>
            </div>
          )}

          {fetchState.status === 'error' && (
            <div
              className="flex flex-col gap-2 px-1 py-2"
              role="alert"
              aria-live="assertive"
            >
              <p className="text-xs text-[var(--destructive-text)]">{fetchState.message}</p>
              <button
                type="button"
                onClick={() => void fetchRecommendations()}
                className="inline-flex items-center gap-1.5 self-start px-2 py-1 rounded-md text-xs border border-[var(--border-secondary)] text-[var(--text-primary)] bg-[var(--bg-tertiary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
              >
                <RotateCcw className="w-3 h-3" aria-hidden="true" />
                Retry
              </button>
            </div>
          )}

          {fetchState.status === 'success' && totalCount === 0 && (
            <p className="px-1 py-2 text-xs text-[var(--text-muted)]">
              No suggestions for this dataset and model combination.
            </p>
          )}

          {fetchState.status === 'success' && totalCount > 0 && (
            <div className="flex flex-col gap-2">
              {TIERS.map((tier) => (
                <TierSection
                  key={tier.key}
                  label={tier.label}
                  badge={tier.badge}
                  recs={fetchState.data[tier.key]}
                  defaultOpen={tier.defaultOpen}
                  onInsert={onInsert}
                />
              ))}
              {/* Refresh — re-fetch with the current dataset / outcome / model. */}
              <button
                type="button"
                onClick={() => void fetchRecommendations()}
                className="inline-flex items-center gap-1.5 self-start px-2 py-1 rounded-md text-xs text-[var(--text-muted)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-hover)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--primary)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
              >
                <RotateCcw className="w-3 h-3" aria-hidden="true" />
                Refresh
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
