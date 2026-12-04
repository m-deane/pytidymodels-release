/**
 * SectionHeadlines — the "headline rows" of the builder sections. Each row
 * carries the 1–3 controls that matter most for a section's decision, so a
 * user can act without opening the "Customise →" panel. Every control writes through the SAME store setter the
 * full panel uses (never a second write path), and every row disappears once
 * the full panel is in view (PanelTier renders `headline` only while the
 * controls are closed).
 *
 * Tokens only; lucide icons; 32px control rhythm (px-2.5 py-1.5 text-xs).
 */
import { useEffect, useState } from 'react';
import { Plus, Sparkles } from 'lucide-react';
import { clsx } from 'clsx';
import { Switch } from '../../../components/ui/Switch';
import { Select } from '../../../components/ui/Select';
import { useWorkflowStore } from '../../../store/workflowStore';
import { getModelDefinition } from '../../../data/modelDefinitions';
import { useOnboardingStore } from '../../../store/onboardingStore';
import { buildModelConfig } from './modelFactory';
import { QuickAddModelChips } from './QuickAddModelChips';
import { FitModeControl, GroupByControl } from './WorkflowSetConfiguration';

const chipClass =
  'shell-hit inline-flex items-center gap-1 rounded-[var(--radius-pill)] border border-[var(--border-primary)] bg-[var(--bg-tertiary)] px-2.5 py-1 text-xs text-[var(--text-primary)] hover:bg-[var(--bg-hover)] hover:border-[var(--border-secondary)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]';
const actionClass =
  'shell-hit inline-flex items-center gap-1.5 rounded-[var(--radius-md)] border border-dashed border-[color-mix(in_srgb,var(--accent-text)_45%,transparent)] px-2.5 py-1 text-xs font-medium text-[var(--accent-text)] hover:bg-[var(--state-overlay)] hover:border-[var(--accent-text)] transition-colors duration-[var(--motion-fast)] ease-[var(--ease-standard)] focus:outline-none focus-visible:ring-2 focus-visible:ring-[var(--ring)]';
const rowClass = 'flex flex-wrap items-center gap-2';
const labelClass = 'text-xs font-medium text-[var(--text-muted)] whitespace-nowrap';

// ---------------------------------------------------------------------------
// Recipe — step chips + Add step + Recommend
// ---------------------------------------------------------------------------
export function RecipeHeadline({
  onAddStep,
  onRecommend,
  onOpenStep,
}: {
  /** Opens the studio with the step library. */
  onAddStep: () => void;
  /** Opens the studio with the step library and lists the recommended steps. */
  onRecommend: () => void;
  /** Opens the studio with this step's editor in focus. */
  onOpenStep: (stepId: string) => void;
}) {
  const recipes = useWorkflowStore((s) => s.recipes);
  const first = recipes[0];
  const steps = first ? first.steps.filter((s) => s.enabled !== false) : [];
  const extraRecipes = recipes.length - 1;
  return (
    <div className={rowClass} data-testid="recipe-headline">
      {/* The decision sentence above already says "no preprocessing" — no echo. */}
      {steps.length > 0 &&
        steps.slice(0, 6).map((s) => (
          <button
            key={s.id}
            type="button"
            className={chipClass}
            onClick={() => onOpenStep(s.id)}
            aria-label={`Edit ${s.name || s.type} step`}
          >
            {s.name || s.type}
          </button>
        ))}
      {steps.length > 6 && (
        <span className="num text-xs text-[var(--text-muted)]">+{steps.length - 6} more</span>
      )}
      {extraRecipes > 0 && (
        <span className="num text-xs text-[var(--text-muted)]">
          · {extraRecipes} more recipe{extraRecipes !== 1 ? 's' : ''}
        </span>
      )}
      <button type="button" className={actionClass} onClick={onAddStep} data-testid="headline-add-step">
        <Plus className="w-3.5 h-3.5" aria-hidden="true" />
        Add step
      </button>
      <button type="button" className={actionClass} onClick={onRecommend} data-testid="headline-recommend-steps">
        <Sparkles className="w-3.5 h-3.5" aria-hidden="true" />
        Recommend steps
      </button>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Model — enabled-model chips (toggle) + Add model
// ---------------------------------------------------------------------------
export function ModelHeadline({ onAddModel }: { onAddModel: () => void }) {
  const models = useWorkflowStore((s) => s.models);
  const updateModel = useWorkflowStore((s) => s.updateModel);
  // One-tap add for the tree ensembles the gallery's forecast filter hides.
  const quickAddModel = (modelType: string) => {
    const def = getModelDefinition(modelType);
    if (!def) return;
    useWorkflowStore.getState().addModel(buildModelConfig(def, useWorkflowStore.getState().models));
    useOnboardingStore.getState().completeMilestone('model_selected');
  };
  // H-P1-25: flash the chip of a model that was just added (e.g. from the
  // gallery sheet) so the user sees where it landed. Ring only, no motion.
  const idKey = models.map((m) => m.id).join('|');
  const [seenKey, setSeenKey] = useState(idKey);
  const [flashId, setFlashId] = useState<string | null>(null);
  if (idKey !== seenKey) {
    const known = new Set(seenKey.split('|'));
    const added = models.find((m) => !known.has(m.id));
    setSeenKey(idKey);
    setFlashId(added ? added.id : null);
  }
  useEffect(() => {
    if (!flashId) return;
    const t = window.setTimeout(() => setFlashId(null), 1600);
    return () => window.clearTimeout(t);
  }, [flashId]);
  return (
    <div className={rowClass} data-testid="model-headline">
      {models.length === 0 ? (
        <span className="text-xs text-[var(--text-muted)]">No models yet.</span>
      ) : (
        models.map((m) => (
          <button
            key={m.id}
            type="button"
            role="switch"
            aria-checked={m.enabled}
            aria-label={`${m.enabled ? 'Disable' : 'Enable'} ${m.name}`}
            onClick={() => updateModel(m.id, { enabled: !m.enabled })}
            className={clsx(
              chipClass,
              !m.enabled && 'opacity-55 line-through decoration-[var(--text-faint)]',
              flashId === m.id && 'ring-2 ring-[var(--accent-text)]',
            )}
          >
            <span
              aria-hidden="true"
              className={clsx(
                'inline-block w-1.5 h-1.5 rounded-full',
                m.enabled ? 'bg-[var(--accent-text)]' : 'bg-[var(--text-faint)]',
              )}
            />
            {m.name}
            <span className="num text-[var(--text-muted)]">· {m.engine}</span>
          </button>
        ))
      )}
      <QuickAddModelChips models={models} onAdd={quickAddModel} scope="headline" />
      <button type="button" className={actionClass} onClick={onAddModel} data-testid="headline-add-model">
        <Plus className="w-3.5 h-3.5" aria-hidden="true" />
        Add model
      </button>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Split & CV — train % slider + CV switch
// ---------------------------------------------------------------------------
export function SplitHeadline({ cvIssue = null }: { cvIssue?: string | null } = {}) {
  const cfg = useWorkflowStore((s) => s.timeSeriesSplitConfig);
  const setCfg = useWorkflowStore((s) => s.setTimeSeriesSplitConfig);
  const dateColumn = useWorkflowStore((s) => s.dataConfig.dateColumn);
  const pct = Math.round(cfg.trainTestSplit * 100);
  const explicit = cfg.useExplicitDates;
  return (
    <div className={clsx(rowClass, 'gap-x-5')} data-testid="split-headline">
      <label className="flex min-h-[44px] items-center gap-2">
        <span className={labelClass}>Train</span>
        <input
          type="range"
          min={50}
          max={95}
          step={5}
          value={pct}
          disabled={explicit}
          onChange={(e) => setCfg({ trainTestSplit: parseInt(e.target.value, 10) / 100 })}
          aria-label="Train set percentage"
          aria-valuetext={`${pct}% train, ${100 - pct}% test`}
          className="touch-range w-36 accent-[var(--primary)] disabled:opacity-50"
        />
        <span className="num tabular-nums text-xs text-[var(--text-primary)] whitespace-nowrap">
          {pct}% / {100 - pct}%
        </span>
        {explicit && (
          <span className="text-xs text-[var(--text-muted)]">(explicit dates set)</span>
        )}
      </label>
      <label className="flex items-center gap-2">
        <span className={labelClass}>Cross-validation</span>
        <Switch
          size="sm"
          checked={cfg.cvEnabled}
          disabled={!dateColumn}
          onChange={(on) => setCfg({ cvEnabled: on, ...(on ? { splitType: 'time' as const } : {}) })}
          aria-label="Enable time-series cross-validation"
        />
        <span className="num text-xs text-[var(--text-muted)]">
          {!dateColumn
            ? 'needs a date column'
            : cfg.cvEnabled
              ? `${cfg.slices} slice${cfg.slices !== 1 ? 's' : ''} · ${cfg.cumulative ? 'expanding' : 'rolling'}`
              : 'single hold-out'}
        </span>
      </label>
      {cvIssue && (
        // Exposed (not inside the collapsed, inert Customise panel) so the
        // reason Start is disabled is visible and announced.
        <p
          role="alert"
          data-testid="split-cv-issue"
          className="basis-full text-xs text-[var(--warning-text)]"
        >
          {cvIssue}
        </p>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Tuning — on/off switch + method select
// ---------------------------------------------------------------------------
const TUNING_METHOD_OPTIONS = [
  { value: 'grid', label: 'Grid search' },
  { value: 'random', label: 'Random search' },
  { value: 'bayes', label: 'Bayesian optimisation' },
  { value: 'race_anova', label: 'ANOVA racing' },
  { value: 'race_win_loss', label: 'Win/loss racing' },
  { value: 'sim_anneal', label: 'Simulated annealing' },
  { value: 'genetic', label: 'Genetic algorithm' },
];

export function TuningHeadline({ tunableCount }: { tunableCount: number }) {
  const method = useWorkflowStore((s) => s.workflowSetConfig.tuningMethod);
  const setWorkflowSetConfig = useWorkflowStore((s) => s.setWorkflowSetConfig);
  const enabled = method !== 'none' && method !== 'fit_resamples';
  return (
    <div className={clsx(rowClass, 'gap-x-5')} data-testid="tuning-headline">
      <label className="flex items-center gap-2">
        <span className={labelClass}>Tuning</span>
        <Switch
          size="sm"
          checked={enabled}
          onChange={(on) =>
            // Same write as TuningConfigPanel's master switch (Balanced default).
            setWorkflowSetConfig(
              on ? { tuningMethod: 'bayes', tuningMaxIterations: 25 } : { tuningMethod: 'none' },
            )
          }
          aria-label="Enable hyperparameter tuning"
        />
      </label>
      {enabled && (
        <label className="flex items-center gap-2">
          <span className={labelClass}>Method</span>
          <Select
            value={method}
            onChange={(v) => setWorkflowSetConfig({ tuningMethod: v as typeof method })}
            options={TUNING_METHOD_OPTIONS}
            aria-label="Hyperparameter tuning method"
            className="h-8 text-xs w-48"
          />
        </label>
      )}
      <span className="num text-xs text-[var(--text-muted)]">
        {tunableCount === 0
          ? 'No parameters marked to tune (mark them in Model)'
          : `${tunableCount} tunable${tunableCount !== 1 ? 's' : ''}`}
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Execute — fit mode (+ grouping column when nested/global)
// ---------------------------------------------------------------------------
export function ExecuteHeadline() {
  const fitMode = useWorkflowStore((s) => s.workflowSetConfig.fitMode);
  const groupColumn = useWorkflowStore((s) => s.dataConfig.groupColumn);
  return (
    <div className={clsx(rowClass, 'gap-x-5')} data-testid="execute-headline">
      <label className="flex items-center gap-2">
        <span className={labelClass}>Fit mode</span>
        <FitModeControl className="h-8 text-xs w-52" />
      </label>
      {fitMode !== 'standard' && (
        <label className="flex items-center gap-2">
          <span className={clsx(labelClass, !groupColumn && 'text-[var(--warning-text)]')}>Group by</span>
          <GroupByControl className="h-8 text-xs w-52" placeholder="Select grouping column…" />
        </label>
      )}
    </div>
  );
}
