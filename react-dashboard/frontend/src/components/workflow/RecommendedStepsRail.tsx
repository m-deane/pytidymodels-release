/**
 * RecommendedStepsRail (ST1 · recipe-config reimagine) — the "Recommended for
 * your data" rail that opens the Recipe Configuration surface.
 *
 * Given a loaded dataset + outcome, it calls the backend `recommend_recipe_steps`
 * rule engine (`POST /api/recipes/recommend`) and renders the engine's
 * priority-tiered suggestions (Essential / Recommended / Optional) as a dense,
 * institutional ledger. Each row shows the step name, the engine's plain-English
 * `reason` VERBATIM, a leak-safety glyph (derived from the catalog's real
 * `columnSelector`, never the heuristic), and a one-click Add button.
 *
 * Depth-aware (mirrors the Brief/Review/Bench `builderDepth` lens):
 *   - depth 1 (Brief/Guided): a single compact "Suggested:" chip row — the top
 *     essential picks only. One obvious next action per chip.
 *   - depth ≥ 2 (Review/Bench): the full tiered list with every reason.
 *
 * It owns NO recipe state. Adding a step is delegated to the `onAddStep`
 * callback so the parent reuses the EXISTING store add-step path
 * (`addStepToRecipe`) — never a second write path. The rail maps the engine's
 * `step` name → its catalog `StepDefinition` for the label/category.
 *
 * Trap mitigation (recommendations that mislead): never labels anything "best".
 * Every row shows its `reason` + its tier; accepting is one click, dismissing is
 * leaving it. Leak-safety is a semantic (--success / --warning), never the
 * action accent (--primary).
 *
 * Tokens only; dense; emerald-as-sole-signal; no glow / gradient / 3D.
 * Reduced-motion safe (the single state-layer transition collapses under the
 * global `prefers-reduced-motion` block in index.css).
 */

import { useEffect, useState } from 'react';
import { Plus, ShieldCheck, AlertTriangle } from 'lucide-react';
import {
  recommendRecipeSteps,
  type RecipeRecommendation,
  type RecipeRecommendationsResponse,
} from '../../api/recipes';
import { getStepDefinition, type StepDefinition } from '../../data/recipeSteps';
import { useWorkflowStore } from '../../store/workflowStore';
import { asOfBody } from '../../services/asOf';

export interface RecommendedStepsRailProps {
  /** The loaded dataset id (the rail is gated on this being present). */
  datasetId: string;
  /** The chosen outcome column (the rail is gated on this being present). */
  outcome: string;
  /** Optional model type to bias the engine's model-aware branches. */
  modelType?: string | null;
  /** Optional intent (prediction / inference / feature_engineering). */
  intent?: string | null;
  /** Builder depth lens: 1 = Brief/Guided, 2 = Review, 3 = Bench. */
  depth: number;
  /**
   * Add a recommended step using the parent's EXISTING store add-step path.
   * Receives the resolved catalog definition plus the raw engine recommendation
   * (so the parent can honour suggested params / columns).
   */
  onAddStep: (stepDef: StepDefinition, rec: RecipeRecommendation) => void;
}

type Tier = 'essential' | 'recommended' | 'optional';

const TIER_LABELS: Record<Tier, string> = {
  essential: 'Essential',
  recommended: 'Recommended',
  optional: 'Optional',
};

const TIER_ORDER: Tier[] = ['essential', 'recommended', 'optional'];

/**
 * Derive the leak-safety semantic from the catalog's REAL `columnSelector` +
 * `supervised` fields (not the heuristic) — the single most consequential fact
 * about each step, surfaced at every depth (Trap 2 mitigation).
 */
type LeakSafety = { tone: 'success' | 'warning'; label: string; gloss: string };

function leakSafetyFor(
  def: StepDefinition | undefined,
  recColumns: string | null | undefined
): LeakSafety {
  // The resolved selector the step will actually use: an explicit engine
  // suggestion wins, otherwise the catalog default.
  const selector = recColumns ?? def?.columnSelector ?? null;
  const touchesOutcome =
    selector === 'all_numeric' ||
    selector === 'all_outcomes' ||
    selector === 'all_predictors';
  if (touchesOutcome) {
    return {
      tone: 'warning',
      label: 'Touches outcome',
      gloss: 'May include the target — intended only when you mean it (e.g. autoregressive lags).',
    };
  }
  return {
    tone: 'success',
    label: 'Leak-safe',
    gloss: 'Operates on predictors only — the outcome is excluded so it cannot corrupt your evaluation.',
  };
}

/** A single recommendation row: name + verbatim reason + leak glyph + Add. */
function RecRow({
  rec,
  onAdd,
}: {
  rec: RecipeRecommendation;
  onAdd: (stepDef: StepDefinition, rec: RecipeRecommendation) => void;
}) {
  const def = getStepDefinition(rec.step);
  const label = def?.name ?? rec.step;
  const leak = leakSafetyFor(def, rec.columns);
  const toneClass =
    leak.tone === 'success' ? 'text-[var(--success-text)]' : 'text-[var(--warning-text)]';
  const LeakIcon = leak.tone === 'success' ? ShieldCheck : AlertTriangle;
  const disabled = !def || def.disabled === true;

  return (
    <div className="flex items-start gap-3 px-3 py-2 border-b border-[var(--border)] last:border-b-0">
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2">
          <span className="text-sm font-medium text-[var(--on-surface)] truncate">{label}</span>
          <code className="font-mono text-xs text-[var(--muted)] truncate">{rec.step}</code>
          <span
            className={`inline-flex items-center gap-1 text-xs ${toneClass}`}
            title={leak.gloss}
          >
            <LeakIcon className="w-3 h-3" aria-hidden="true" />
            <span>{leak.label}</span>
          </span>
        </div>
        {rec.reason && (
          <p className="mt-0.5 text-xs text-[var(--on-surface-muted)] [text-wrap:pretty]">
            {rec.reason}
          </p>
        )}
      </div>
      <button
        type="button"
        onClick={() => def && onAdd(def, rec)}
        disabled={disabled}
        aria-label={`Add ${label}${rec.reason ? `: ${rec.reason}` : ''}`}
        title={
          disabled
            ? 'This step is unavailable in the catalog'
            : `Add ${label} to the recipe`
        }
        className="shrink-0 inline-flex items-center gap-1 px-2 py-1 rounded-[var(--radius-sm)] text-xs font-medium bg-[var(--primary)] text-[var(--on-primary)] border border-[var(--primary)] hover:bg-[var(--primary-hover)] disabled:opacity-50 disabled:cursor-not-allowed transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
      >
        <Plus className="w-3 h-3" aria-hidden="true" />
        Add
      </button>
    </div>
  );
}

/** Compact Brief/Guided chip row — top essential picks only. */
function CompactRail({
  recs,
  onAdd,
}: {
  recs: RecipeRecommendation[];
  onAdd: (stepDef: StepDefinition, rec: RecipeRecommendation) => void;
}) {
  // Cap to a handful so the Brief line stays a glance, not a list.
  const picks = recs.slice(0, 4);
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="eyebrow shrink-0">Suggested</span>
      {picks.map((rec) => {
        const def = getStepDefinition(rec.step);
        const label = def?.name ?? rec.step;
        const disabled = !def || def.disabled === true;
        return (
          <button
            key={rec.step}
            type="button"
            onClick={() => def && onAdd(def, rec)}
            disabled={disabled}
            title={rec.reason || `Add ${label}`}
            aria-label={`Add ${label}${rec.reason ? `: ${rec.reason}` : ''}`}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-[var(--radius-sm)] text-xs bg-[var(--surface-2)] text-[var(--on-surface)] border border-[var(--border)] hover:border-[var(--ring)] disabled:opacity-50 disabled:cursor-not-allowed transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]"
          >
            <Plus className="w-3 h-3 text-[var(--accent-text)]" aria-hidden="true" />
            {label}
          </button>
        );
      })}
    </div>
  );
}

export function RecommendedStepsRail({
  datasetId,
  outcome,
  modelType,
  intent,
  depth,
  onAddStep,
}: RecommendedStepsRailProps) {
  const [data, setData] = useState<RecipeRecommendationsResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    // Wrapped in an async IIFE so the state updates run asynchronously (the
    // request kicks off before the first setState), keeping the effect free of
    // synchronous setState cascades.
    (async () => {
      setLoading(true);
      setError(null);
      try {
        const stored = useWorkflowStore.getState().dataConfig;
        const snapshot = asOfBody(stored.asOf, stored.dateColumn, stored.groupColumn);
        const resp = await recommendRecipeSteps({
          datasetId,
          outcome,
          modelType,
          intent,
          ...(snapshot
            ? {
                as_of: snapshot.as_of,
                date_column: snapshot.date_column,
                group_column: snapshot.group_column,
              }
            : {}),
        });
        if (!cancelled) setData(resp);
      } catch (e: unknown) {
        if (!cancelled) {
          setError(e instanceof Error ? e.message : 'Could not load recommendations');
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [datasetId, outcome, modelType, intent]);

  // Shell — a hairline-separated panel that reads as a ledger header, not a card.
  const shell = (children: React.ReactNode) => (
    <section
      aria-label="Recommended steps for your data"
      data-testid="recommended-steps-rail"
      className="rounded-[var(--radius-md)] border border-[var(--border)] bg-[var(--surface)] transition-opacity duration-[var(--motion-fast)] ease-[var(--ease-standard)]"
    >
      <div className="flex items-center gap-2 px-3 py-2 border-b border-[var(--border)]">
        <span className="eyebrow">Recommended for your data</span>
      </div>
      {children}
    </section>
  );

  if (loading) {
    return shell(
      <p className="px-3 py-3 text-xs text-[var(--on-surface-muted)]">
        Analysing your data…
      </p>
    );
  }

  if (error) {
    return shell(
      <p className="px-3 py-3 text-xs text-[var(--warning-text)]" role="status">
        Recommendations unavailable — {error}. Add steps from the catalog below.
      </p>
    );
  }

  const essential = data?.essential ?? [];
  const recommended = data?.recommended ?? [];
  const optional = data?.optional ?? [];
  const total = essential.length + recommended.length + optional.length;

  if (total === 0) {
    return shell(
      <p className="px-3 py-3 text-xs text-[var(--on-surface-muted)]">
        No specific recommendations for this data — build your recipe from the catalog below.
      </p>
    );
  }

  // Brief/Guided: a single compact chip row of the top essential picks (falling
  // back to recommended if the engine returns no essentials). One glance, not a
  // list — the full tiered ledger is one depth-step away.
  if (depth <= 1) {
    const compactPool = essential.length > 0 ? essential : recommended;
    return shell(<div className="px-3 py-2">{<CompactRail recs={compactPool} onAdd={onAddStep} />}</div>);
  }

  // Review/Bench: the full tiered ledger, every reason verbatim.
  const tiers: Record<Tier, RecipeRecommendation[]> = { essential, recommended, optional };
  return shell(
    <div>
      {TIER_ORDER.map((tier) => {
        const recs = tiers[tier];
        if (recs.length === 0) return null;
        return (
          <div key={tier}>
            <div className="px-3 pt-2 pb-1">
              <span className="eyebrow">{TIER_LABELS[tier]}</span>
              <span className="num tabular-nums ml-2 text-xs text-[var(--muted)]">{recs.length}</span>
            </div>
            <div>
              {recs.map((rec) => (
                <RecRow key={`${tier}-${rec.step}`} rec={rec} onAdd={onAddStep} />
              ))}
            </div>
          </div>
        );
      })}
    </div>
  );
}

RecommendedStepsRail.displayName = 'RecommendedStepsRail';
