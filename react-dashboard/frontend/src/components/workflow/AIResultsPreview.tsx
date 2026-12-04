/**
 * AIResultsPreview
 * Displays AI-generated workflow configurations and allows the user to select
 * which ones to apply to the workflow store, then apply-and-run.
 *
 * F-31: theme tokens only (no hardcoded hex / Tailwind palette classes).
 */

import { useState } from 'react';
import {
  ArrowLeft,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Target,
  Clock,
  BarChart3,
} from 'lucide-react';
import { useWorkflowStore, type RecipeConfig, type ModelConfig, type StepConfig } from '../../store/workflowStore';
import { genId } from '../../utils/genId';
import { hasUserBuiltRecipes } from './FormulaGridPreview';
import { MODEL_CATEGORIES } from '../../data/modelDefinitions';
import type { WizardGenerateResponse, WizardWorkflowConfig } from '../../api/wizard';

interface AIResultsPreviewProps {
  result: WizardGenerateResponse;
  onApply: () => void;
  onBack: () => void;
}

const MAX_VISIBLE_STEPS = 4;

const ALL_MODEL_DEFS = MODEL_CATEGORIES.flatMap((c) => c.models);

// F-27: per-config metadata so non-technical users can judge a generated
// workflow before applying it — best-for / estimated-time / expected-outputs.
// The AI backend does not return runtime or output metadata, so these are
// derived heuristics; the runtime estimate honestly widens its bucket when the
// fit will actually cost more (grouped/panel data fits each group, large row
// counts scale, and a deep recipe adds preprocessing) so it does not understate
// cost. See estimateTime() below.
const SLOW_MODELS = new Set([
  'boost_tree', 'arima_reg', 'prophet_reg', 'neural_prophet_reg', 'arima_boost',
  'prophet_boost', 'rand_forest', 'bag_tree', 'mlp', 'varmax_reg', 'tbats_reg',
  'causal_forest', 'extra_trees', 'gam_boost', 'stl_boost', 'ets_boost',
]);
const FAST_MODELS = new Set([
  'null_model', 'naive_reg', 'linear_reg', 'poisson_reg', 'theta_reg',
  'exp_smoothing', 'croston_reg', 'manual_reg', 'window_reg',
]);

interface RuntimeContext {
  /** True when a group column is set — fit() runs once per group (panel data). */
  grouped: boolean;
  /** Row count of the selected dataset, when known. */
  rows: number | null;
}

// Map a model TYPE to its declared category so output expectations can be
// derived even when the per-model heuristics below don't list it explicitly.
function modelCategory(modelType: string): string {
  return ALL_MODEL_DEFS.find((m) => m.type === modelType)?.category ?? '';
}

function estimateTime(modelType: string, nSteps: number, ctx: RuntimeContext): string {
  // Base bucket from the model family + recipe depth (cheap → expensive).
  let bucket: 0 | 1 | 2 | 3; // 0=<1min, 1=~1–2min, 2=~2–5min, 3=5min+
  if (SLOW_MODELS.has(modelType) || nSteps > 6) bucket = 2;
  else if (FAST_MODELS.has(modelType) && nSteps <= 3) bucket = 0;
  else bucket = 1;

  // Honest cost escalation: don't understate runtime for the cases the prior
  // heuristic ignored. Grouped/panel data fits the model once per group, and
  // large datasets scale super-linearly — both push the bucket up.
  if (ctx.grouped) bucket = Math.min(3, bucket + 1) as 0 | 1 | 2 | 3;
  if (ctx.rows !== null && ctx.rows >= 100_000) bucket = Math.min(3, bucket + 1) as 0 | 1 | 2 | 3;

  switch (bucket) {
    case 0:
      return '< 1 min';
    case 1:
      return '~1–2 min';
    case 2:
      return '~2–5 min';
    default:
      return ctx.grouped ? '5+ min (per group)' : '5+ min';
  }
}

function bestForText(modelType: string): string {
  const def = ALL_MODEL_DEFS.find((m) => m.type === modelType);
  return def?.description ?? modelType;
}

// F-27: expected-outputs — the third proposal metadata item. Describe, in
// plain language, what artefacts the user gets back after a run, keyed by the
// model family (mirrors the wording in workflowTemplates.ts expectedOutputs).
function expectedOutputsText(modelType: string): string {
  const category = modelCategory(modelType);
  switch (category) {
    case 'Time Series':
    case 'Hybrid':
      return 'RMSE, MAE, MAPE; forecast with prediction intervals';
    case 'Tree-Based':
    case 'Boosting':
      return 'RMSE, MAE, R²; feature importances, SHAP values';
    case 'Linear':
    case 'Robust':
      return 'RMSE, MAE, R²; coefficients with p-values';
    case 'Bayesian':
      return 'Posterior distributions; credible intervals; convergence diagnostics';
    case 'Causal':
      return 'Treatment effects; per-observation uplift';
    case 'Classification':
      return 'Accuracy, precision/recall; class probabilities';
    case 'Baseline':
      return 'RMSE, MAE, R²; benchmark to beat';
    default:
      return 'RMSE, MAE, R²; fitted values and residuals';
  }
}

function WorkflowCard({
  workflow,
  index,
  selected,
  onToggle,
  runtimeCtx,
}: {
  workflow: WizardWorkflowConfig;
  index: number;
  selected: boolean;
  onToggle: () => void;
  runtimeCtx: RuntimeContext;
}) {
  const [expanded, setExpanded] = useState(false);
  const visibleSteps = expanded
    ? workflow.recipe_steps
    : workflow.recipe_steps.slice(0, MAX_VISIBLE_STEPS);
  const hiddenCount = workflow.recipe_steps.length - MAX_VISIBLE_STEPS;

  return (
    <div
      className={`
        rounded-lg border p-4 mb-3 transition-colors duration-[var(--motion-base)] ease-[var(--ease-standard)] cursor-pointer
        ${
          selected
            ? 'border-[var(--primary)] bg-[var(--state-hover)]'
            : 'border-[var(--border)] bg-[var(--surface)] hover:bg-[var(--state-hover)]'
        }
      `}
      onClick={onToggle}
    >
      <div className="flex items-start gap-3">
        {/* Checkbox */}
        <div className="flex-shrink-0 mt-0.5">
          <div
            className={`
              w-5 h-5 rounded border flex items-center justify-center transition-colors
              ${
                selected
                  ? 'bg-[var(--primary)] border-[var(--primary)]'
                  : 'bg-[var(--surface-2)] border-[var(--border-strong)]'
              }
            `}
          >
            {selected && (
              <CheckCircle2 className="w-3.5 h-3.5 text-[var(--on-primary)]" />
            )}
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 min-w-0">
          {/* Header row */}
          <div className="flex items-center gap-2 flex-wrap mb-1">
            <span className="text-xs font-mono text-[var(--on-surface-muted)] tabular-nums">
              #{index + 1}
            </span>
            <h4 className="text-sm font-semibold text-[var(--on-surface)] truncate">
              {workflow.name}
            </h4>
            {/* Model badge */}
            <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-medium bg-[var(--surface-2)] text-[var(--on-surface-muted)] border border-[var(--border)] flex-shrink-0">
              {workflow.model.type} / {workflow.model.engine}
            </span>
          </div>

          {/* Description */}
          <p className="text-xs text-[var(--on-surface-muted)] mb-2 leading-relaxed">
            {workflow.description}
          </p>

          {/* F-27: best-for / estimated-time / expected-outputs metadata so a
              non-technical user can judge the generated config before applying. */}
          <div className="flex flex-col gap-1 mb-2 text-xs text-[var(--on-surface-muted)]">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="inline-flex items-center gap-1 min-w-0">
                <Target className="w-3 h-3 flex-shrink-0 text-[var(--on-surface-muted)]" />
                <span className="truncate">{bestForText(workflow.model.type)}</span>
              </span>
              <span className="inline-flex items-center gap-1 flex-shrink-0">
                <Clock className="w-3 h-3 text-[var(--on-surface-muted)]" />
                <span className="tabular-nums">
                  {estimateTime(workflow.model.type, workflow.recipe_steps.length, runtimeCtx)}
                </span>
              </span>
            </div>
            <span className="inline-flex items-start gap-1 min-w-0">
              <BarChart3 className="w-3 h-3 flex-shrink-0 mt-0.5 text-[var(--on-surface-muted)]" />
              <span className="min-w-0">{expectedOutputsText(workflow.model.type)}</span>
            </span>
          </div>

          {/* Recipe steps */}
          {workflow.recipe_steps.length > 0 && (
            <div className="mb-2">
              <p className="text-xs font-medium text-[var(--on-surface-muted)] mb-1">
                Preprocessing steps:
              </p>
              <ul className="space-y-0.5">
                {visibleSteps.map((step, i) => (
                  <li
                    key={i}
                    className="flex items-center gap-1.5 text-xs text-[var(--on-surface)]"
                  >
                    <span className="w-1 h-1 rounded-full bg-[var(--primary)] flex-shrink-0" />
                    <span className="font-mono">{step.type}</span>
                    {typeof step.columns === 'string' && step.columns !== '' && (
                      <span className="text-[var(--on-surface-muted)]">({step.columns})</span>
                    )}
                    {Array.isArray(step.columns) && step.columns.length > 0 && (
                      <span className="text-[var(--on-surface-muted)]">
                        ({step.columns.slice(0, 3).join(', ')}
                        {step.columns.length > 3 ? ` +${step.columns.length - 3}` : ''})
                      </span>
                    )}
                  </li>
                ))}
              </ul>
              {!expanded && hiddenCount > 0 && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setExpanded(true);
                  }}
                  className="mt-1 text-xs text-[var(--primary)] hover:underline focus:outline-none flex items-center gap-0.5"
                >
                  <ChevronDown className="w-3 h-3" />
                  +{hiddenCount} more step{hiddenCount !== 1 ? 's' : ''}
                </button>
              )}
              {expanded && hiddenCount > 0 && (
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setExpanded(false);
                  }}
                  className="mt-1 text-xs text-[var(--primary)] hover:underline focus:outline-none flex items-center gap-0.5"
                >
                  <ChevronRight className="w-3 h-3" />
                  Show less
                </button>
              )}
            </div>
          )}

          {/* Excluded vars */}
          {workflow.excluded_vars.length > 0 && (
            <div className="flex flex-wrap gap-1.5 mt-2">
              <span className="text-xs text-[var(--on-surface-muted)] self-center">
                Excluded:
              </span>
              {workflow.excluded_vars.map((varName) => (
                <span
                  key={varName}
                  className="inline-flex items-center px-2 py-0.5 rounded text-xs bg-[var(--surface-2)] text-[var(--on-surface-muted)] line-through"
                >
                  {varName}
                </span>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function AIResultsPreview({ result, onApply, onBack }: AIResultsPreviewProps) {
  const [selectedIndices, setSelectedIndices] = useState<Set<number>>(
    new Set(result.workflows.map((_, i) => i))
  );
  // F-26: make replace-vs-append explicit and confirm before discarding work.
  const [applyMode, setApplyMode] = useState<'replace' | 'append'>('replace');

  const {
    recipes,
    models,
    setRecipes,
    setModels,
    addRecipe,
    addModel,
    setWorkflowSetConfig,
    dataConfig,
    getSelectedFile,
  } = useWorkflowStore();

  const hasExistingConfig = recipes.length > 0 || models.length > 0;
  const targetFromStore = dataConfig.outcomeColumn ?? 'outcome';
  const selectedCount = selectedIndices.size;

  // F-27: feed real data context into the runtime estimate so it does not
  // understate cost for grouped (per-group) fits or large datasets.
  const runtimeCtx: RuntimeContext = {
    grouped: dataConfig.groupColumn != null && dataConfig.groupColumn !== '',
    rows: getSelectedFile()?.rows ?? null,
  };

  const toggleWorkflow = (index: number) => {
    setSelectedIndices((prev) => {
      const next = new Set(prev);
      if (next.has(index)) {
        next.delete(index);
      } else {
        next.add(index);
      }
      return next;
    });
  };

  const handleApply = () => {
    // F-26 + QW3: replacing a hand-built config is destructive — confirm first.
    // Only prompt when there is real work to lose: a user-built recipe pipeline
    // (any recipe with steps, or more than the seed recipe) or existing models.
    // A seed-only / empty config in Replace mode applies silently (no needless
    // prompt). Append never overwrites, so it is always silent.
    const wouldDiscardWork = hasUserBuiltRecipes(recipes) || models.length > 0;
    if (applyMode === 'replace' && wouldDiscardWork) {
      const proceed = window.confirm(
        'This will replace your current recipe(s) and any steps you have added. Continue? ' +
          'Choose "Add to existing" instead to keep your current config.'
      );
      if (!proceed) return;
    }

    const allModelDefs = MODEL_CATEGORIES.flatMap((c) => c.models);

    const selectedWorkflows = result.workflows.filter((_, i) => selectedIndices.has(i));

    const newRecipes: RecipeConfig[] = selectedWorkflows.map((wf) => {
      // Build formula: exclude vars are embedded in "outcome ~ . - var1 - var2" pattern
      let formula = `${targetFromStore} ~ .`;
      if (wf.excluded_vars.length > 0) {
        formula += ' - ' + wf.excluded_vars.join(' - ');
      }

      const VALID_COLUMN_SELECTORS = new Set([
        'all_numeric',
        'all_numeric_predictors',
        'all_predictors',
        'all_nominal',
        'all_outcomes',
      ]);

      const steps: StepConfig[] = wf.recipe_steps.map((s) => {
        let columns: StepConfig['columns'];
        if (Array.isArray(s.columns)) {
          columns = s.columns as string[];
        } else if (typeof s.columns === 'string' && VALID_COLUMN_SELECTORS.has(s.columns)) {
          columns = s.columns as 'all_numeric' | 'all_numeric_predictors' | 'all_predictors' | 'all_nominal' | 'all_outcomes';
        } else {
          // Unrecognised string selector — default to empty array (user can configure manually)
          columns = [];
        }
        return {
          id: genId(),
          type: s.type,
          name: s.type,
          category: 'wizard',
          columns,
          params: s.params,
          enabled: true,
        };
      });

      return {
        id: genId(),
        name: wf.name,
        formula,
        steps,
      };
    });

    const newModels: ModelConfig[] = selectedWorkflows.map((wf) => {
      const modelDef = allModelDefs.find((m) => m.type === wf.model.type);
      return {
        id: genId(),
        name: `${wf.name} — ${wf.model.type}`,
        type: wf.model.type,
        engine: wf.model.engine,
        params: (modelDef?.params ?? []).map((p) => ({
          name: p.name,
          value: p.default ?? null,
          tune: false,
        })),
        enabled: true,
      };
    });

    if (applyMode === 'append' && hasExistingConfig) {
      newRecipes.forEach((r) => addRecipe(r));
      newModels.forEach((m) => addModel(m));
    } else {
      setRecipes(newRecipes);
      setModels(newModels);
    }
    setWorkflowSetConfig({ mode: 'individual' });
    onApply();
    // A-1: both doors end at results. After the config is applied and the wizard
    // closes, request the run via the shared store contract (added in parallel by
    // another agent). Optional-chained so it is safe if types lag during the
    // parallel work — if requestRun isn't present yet, apply still succeeds. The
    // cast is only needed until WorkflowState declares requestRun.
    (useWorkflowStore.getState() as { requestRun?: () => void }).requestRun?.();
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="px-6 py-4 border-b border-[var(--border)]">
        <div className="flex items-center gap-2 flex-wrap">
          <h3 className="text-base font-semibold text-[var(--on-surface)]">
            <span className="tabular-nums">{result.total}</span> setup{result.total !== 1 ? 's' : ''} suggested
          </h3>
          <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-medium bg-[var(--surface-2)] text-[var(--on-surface-muted)] border border-[var(--border)] capitalize">
            {result.modeling_goal}
          </span>
        </div>
        <p className="text-sm text-[var(--on-surface-muted)] mt-0.5">
          Pick the ones you want to run.
        </p>
      </div>

      {/* Workflow cards */}
      <div className="flex-1 overflow-y-auto px-6 py-4">
        {result.workflows.map((wf, i) => (
          <WorkflowCard
            key={i}
            workflow={wf}
            index={i}
            selected={selectedIndices.has(i)}
            onToggle={() => toggleWorkflow(i)}
            runtimeCtx={runtimeCtx}
          />
        ))}
      </div>

      {/* F-26: explicit replace-vs-append choice (only when there's work to lose) */}
      {hasExistingConfig && (
        <div className="px-6 pt-3 border-t border-[var(--border)]">
          <p className="text-xs font-medium text-[var(--on-surface-muted)] mb-1.5">
            You already have <span className="tabular-nums">{recipes.length}</span> recipe
            {recipes.length !== 1 ? 's' : ''} and{' '}
            <span className="tabular-nums">{models.length}</span> model
            {models.length !== 1 ? 's' : ''} configured.
          </p>
          <div
            className="inline-flex rounded-lg border border-[var(--border)] overflow-hidden"
            role="radiogroup"
            aria-label="How to apply the selected configurations"
          >
            {(['replace', 'append'] as const).map((mode) => (
              <button
                key={mode}
                type="button"
                role="radio"
                aria-checked={applyMode === mode}
                onClick={() => setApplyMode(mode)}
                className={`
                  px-3 py-1.5 text-xs font-medium transition-colors focus:outline-none
                  focus:ring-2 focus:ring-inset focus:ring-[var(--primary)]
                  ${
                    applyMode === mode
                      ? 'bg-[var(--primary)] text-[var(--on-primary)]'
                      : 'bg-[var(--surface)] text-[var(--on-surface-muted)] hover:bg-[var(--state-hover)]'
                  }
                `}
              >
                {mode === 'replace' ? 'Replace existing' : 'Add to existing'}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Footer buttons */}
      <div className="px-6 py-4 border-t border-[var(--border)] flex items-center justify-between gap-3">
        <button
          type="button"
          onClick={onBack}
          className="
            flex items-center gap-1.5 px-4 py-2 rounded-lg text-sm font-medium
            text-[var(--on-surface-muted)] bg-[var(--surface)]
            border border-[var(--border)]
            hover:bg-[var(--state-hover)] hover:text-[var(--on-surface)]
            focus:outline-none focus:ring-2 focus:ring-inset focus:ring-[var(--primary)]
            transition-colors
          "
        >
          <ArrowLeft className="w-4 h-4" />
          Back
        </button>

        <button
          type="button"
          onClick={handleApply}
          disabled={selectedCount === 0}
          className={`
            flex items-center gap-2 px-5 py-2 rounded-lg text-sm font-semibold
            transition-colors duration-[var(--motion-base)] ease-[var(--ease-standard)]
            focus:outline-none focus:ring-2 focus:ring-inset focus:ring-[var(--primary)]
            ${
              selectedCount > 0
                ? 'bg-[var(--primary)] hover:bg-[var(--primary-hover)] text-[var(--on-primary)] shadow-sm cursor-pointer'
                : 'bg-[var(--surface-2)] text-[var(--on-surface-muted)] border border-[var(--border)] cursor-not-allowed'
            }
          `}
        >
          <CheckCircle2 className="w-4 h-4" />
          Apply &amp; Run (<span className="tabular-nums">{selectedCount}</span> config
          {selectedCount !== 1 ? 's' : ''})
        </button>
      </div>
    </div>
  );
}
