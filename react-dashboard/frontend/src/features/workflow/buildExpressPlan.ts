/**
 * buildExpressPlan (P2-3 · GRAFT-EXPRESS-TIERS) — the opinionated, deterministic
 * recommender behind the Guided depth.
 *
 * It is a PURE function over the SmartPreset roster that `detectDataPresets()`
 * already produces (`utils/dataPresetDetector.ts`) plus a couple of data
 * characteristics. Given a tier — Quick · Balanced · Thorough — it returns a
 * roster of recipe steps + a model set ready to drop into the store via the
 * EXISTING setters (`setRecipes` / `setModels`). It introduces NO new ML logic
 * and NO second write path: it just reorganises the data-aware templates the
 * detector already ranks into three priced effort tiers.
 *
 * Determinism is the contract: the same characteristics + tier always yield the
 * same roster (no Date.now()/random in the pure core — IDs are positional), so
 * it is fully unit-testable and the GRAFT-PLAINSPEAK sentence derived from the
 * emitted objects can never diverge from what runs.
 */

import type { RecipeConfig, ModelConfig, StepConfig, WorkflowSetConfig } from '../../store/workflowStore';
import { detectDataPresets, type DataCharacteristics, type SmartPreset } from '../../utils/dataPresetDetector';
import { generateRecipe, generateModel } from '../../utils/codeGenerator';

// ============================================
// Types
// ============================================

export type ExpressTier = 'quick' | 'balanced' | 'thorough';

export interface ExpressPlan {
  tier: ExpressTier;
  /** Human label for the tier (e.g. "Quick check"). */
  label: string;
  /** One-line plain-English rationale shown under the tier chip. */
  rationale: string;
  /** Recipe rosters — already shaped for `setRecipes` (positional, stable ids). */
  recipes: RecipeConfig[];
  /** Model roster — already shaped for `setModels` (positional, stable ids). */
  models: ModelConfig[];
}

export const EXPRESS_TIER_ORDER: ExpressTier[] = ['quick', 'balanced', 'thorough'];

export const EXPRESS_TIER_LABELS: Record<ExpressTier, string> = {
  quick: 'Quick check',
  balanced: 'Balanced',
  thorough: 'Thorough',
};

// How many ranked models each tier admits. The detector already sorts presets
// by priority (lowest = most relevant first), so a tier is just a prefix-count
// over the union of model specs the matching templates contribute.
const TIER_MODEL_BUDGET: Record<ExpressTier, number> = {
  quick: 1,
  balanced: 3,
  thorough: 5,
};

// ============================================
// Roster builders (pure)
// ============================================

interface ModelSpecLite {
  type: string;
  name: string;
  engine: string;
}

interface StepSpecLite {
  type: string;
  name: string;
  category: string;
  columns: StepConfig['columns'];
  params: Record<string, unknown>;
}

/**
 * Collect a de-duplicated, priority-ordered union of model specs across the
 * matched presets. The first occurrence of a `type` wins (presets are already
 * sorted highest-relevance first), so the prefix a tier takes is deterministic.
 */
function collectModelSpecs(presets: SmartPreset[]): ModelSpecLite[] {
  const seen = new Set<string>();
  const specs: ModelSpecLite[] = [];
  for (const preset of presets) {
    for (const m of preset.template.models) {
      if (!m.enabled && m.enabled !== undefined) continue;
      if (seen.has(m.type)) continue;
      seen.add(m.type);
      specs.push({ type: m.type, name: m.name, engine: m.engine });
    }
  }
  return specs;
}

/**
 * Collect a de-duplicated, priority-ordered union of recipe steps across the
 * matched presets. De-dup key is `type` + serialized columns so a lag on the
 * target and a lag on predictors are kept distinct. First occurrence wins.
 */
function collectStepSpecs(presets: SmartPreset[]): StepSpecLite[] {
  const seen = new Set<string>();
  const specs: StepSpecLite[] = [];
  for (const preset of presets) {
    for (const recipe of preset.template.recipes) {
      for (const s of recipe.steps) {
        if (s.enabled === false) continue;
        const colKey = Array.isArray(s.columns) ? s.columns.join('|') : String(s.columns);
        const key = `${s.type}::${colKey}`;
        if (seen.has(key)) continue;
        seen.add(key);
        specs.push({
          type: s.type,
          name: s.name,
          category: s.category,
          columns: s.columns,
          params: { ...s.params },
        });
      }
    }
  }
  return specs;
}

// A leak-safe fallback model when the data has no outcome / no presets matched.
// linear_reg/sklearn mirrors the store's own default model, so the plan is never
// empty and always references a real, fittable engine.
const FALLBACK_MODEL: ModelSpecLite = {
  type: 'linear_reg',
  name: 'Linear Regression',
  engine: 'sklearn',
};

function makeModels(specs: ModelSpecLite[], tier: ExpressTier): ModelConfig[] {
  const budget = TIER_MODEL_BUDGET[tier];
  const chosen = (specs.length > 0 ? specs : [FALLBACK_MODEL]).slice(0, budget);
  // Always keep at least one model so the plan is runnable.
  const safe = chosen.length > 0 ? chosen : [FALLBACK_MODEL];
  return safe.map((m, i) => ({
    id: `express-model-${i + 1}`,
    name: m.name,
    type: m.type,
    engine: m.engine,
    params: [],
    enabled: true,
  }));
}

function makeRecipe(
  steps: StepSpecLite[],
  tier: ExpressTier,
  outcomeColumn: string | null,
): RecipeConfig {
  const outcome = outcomeColumn || 'outcome';
  // Quick takes only the leak-safe normalize-class steps (a minimal prep);
  // Balanced takes the typical feature set; Thorough keeps the full union.
  const tierSteps =
    tier === 'quick'
      ? steps.filter((s) => s.type === 'step_normalize')
      : tier === 'balanced'
        ? steps.slice(0, Math.min(steps.length, 4))
        : steps;
  const recipeSteps: StepConfig[] = tierSteps.map((s, i) => ({
    id: `express-step-${i + 1}`,
    type: s.type,
    name: s.name,
    category: s.category,
    columns: s.columns,
    params: { ...s.params },
    enabled: true,
  }));
  return {
    id: 'express-recipe-1',
    name: 'Express Recipe',
    formula: `${outcome} ~ .`,
    steps: recipeSteps,
  };
}

const TIER_RATIONALES: Record<ExpressTier, string> = {
  quick: 'One model, minimal prep — a fast sanity check.',
  balanced: 'A small model set with the usual features — a sensible default.',
  thorough: 'A wider model set with the full feature roster — slower, more thorough.',
};

// ============================================
// Public entry point
// ============================================

/**
 * Build the roster for ONE tier from the data characteristics. Pure &
 * deterministic — no Date.now / Math.random in the result (ids are positional).
 */
export function buildExpressPlan(
  chars: DataCharacteristics,
  tier: ExpressTier,
): ExpressPlan {
  const presets = detectDataPresets(chars);
  const modelSpecs = collectModelSpecs(presets);
  const stepSpecs = collectStepSpecs(presets);

  return {
    tier,
    label: EXPRESS_TIER_LABELS[tier],
    rationale: TIER_RATIONALES[tier],
    recipes: [makeRecipe(stepSpecs, tier, chars.outcomeColumn)],
    models: makeModels(modelSpecs, tier),
  };
}

/** Convenience: build all three tiers at once (e.g. for a tier picker). */
export function buildAllExpressPlans(
  chars: DataCharacteristics,
): Record<ExpressTier, ExpressPlan> {
  return {
    quick: buildExpressPlan(chars, 'quick'),
    balanced: buildExpressPlan(chars, 'balanced'),
    thorough: buildExpressPlan(chars, 'thorough'),
  };
}

// ============================================
// GRAFT-PLAINSPEAK (P2-3) — derive editable plain-English sentences
// --------------------------------------------------------------------------
// Two surfaces at depth 1 (Guided): the Recipe prep line and the Execute
// "Will do" line. Both are mechanically derived from the EMITTED store objects
// (recipes / models / workflowSetConfig), so they cannot diverge from what runs.
//
// The CT-1 rule (load-bearing): every phrase must be derivable from — and parse
// back into — the emitted objects. On ANYTHING malformed (formula doesn't
// parse; no enabled model/recipe; an unknown step verb) we DO NOT fabricate a
// lossy sentence — we fall back to echoing the raw generated Python so the
// novice never reads a lie. The component layer wires the editable spans back
// through the SAME store setters the panels use (never a second write path).
// ============================================

/** Result of a derivation: either a valid sentence or a raw-code fallback. */
export type PlainSpeakResult =
  | { valid: true; sentence: string; rawCode?: undefined }
  | { valid: false; sentence?: undefined; rawCode: string };

/**
 * A formula parses iff it has the shape `LHS ~ RHS` with a non-empty,
 * whitespace-trimmed LHS and a non-empty RHS. Deliberately strict: a
 * malformed/empty formula is the canonical CT-1 trigger.
 */
export function formulaParses(formula: string | undefined | null): boolean {
  if (typeof formula !== 'string') return false;
  const m = formula.match(/^\s*([^~]+?)\s*~\s*(.+?)\s*$/);
  if (!m) return false;
  const [, lhs, rhs] = m;
  return lhs.trim().length > 0 && rhs.trim().length > 0;
}

// Map each step `type` to a short plain-English verb. Anything not in this
// table is unknown → CT-1 fallback (never invent a phrase for an unnameable step).
const STEP_VERB: Record<string, string> = {
  step_lag: 'lag',
  step_lead: 'lead',
  step_rolling: 'rolling',
  step_ewm: 'exponential-moving',
  step_expanding: 'expanding',
  step_date: 'calendar',
  step_fourier: 'Fourier',
  step_normalize: 'normalize',
  step_scale: 'scale',
  step_center: 'center',
  step_dummy: 'one-hot encode',
  step_impute: 'impute missing values',
  step_impute_mean: 'impute missing values',
  step_impute_median: 'impute missing values',
  step_log: 'log-transform',
  step_boxcox: 'Box-Cox transform',
  step_pca: 'PCA',
  step_stationary: 'difference',
  step_diff: 'difference',
};

const FEATURE_VERBS = new Set([
  'lag', 'lead', 'rolling', 'exponential-moving', 'expanding', 'calendar', 'Fourier',
]);

function uniqueInOrder(items: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of items) {
    if (seen.has(item)) continue;
    seen.add(item);
    out.push(item);
  }
  return out;
}

/**
 * Recipe plain-English sentence from the emitted recipes.
 * Round-trippable: the leading recipe's formula must parse, and every enabled
 * step must have a known verb. "Feature" verbs are joined with " + "; a trailing
 * "then normalize/…" clause is appended when present.
 */
export function deriveRecipeSentence(recipes: RecipeConfig[]): PlainSpeakResult {
  const recipe = recipes[0];
  // CT-1: no recipe or unparseable formula → raw-code echo.
  if (!recipe || !formulaParses(recipe.formula)) {
    return { valid: false, rawCode: generateRecipe(recipes).code };
  }

  const enabledSteps = recipe.steps.filter((s) => s.enabled !== false);
  if (enabledSteps.length === 0) {
    return { valid: true, sentence: 'No preprocessing — models train on the raw columns.' };
  }

  // CT-1: any unknown step type → cannot describe it honestly → raw echo.
  const verbs: string[] = [];
  for (const step of enabledSteps) {
    const verb = STEP_VERB[step.type];
    if (!verb) {
      return { valid: false, rawCode: generateRecipe(recipes).code };
    }
    verbs.push(verb);
  }

  const featureVerbs: string[] = [];
  const transformVerbs: string[] = [];
  for (const v of verbs) {
    if (FEATURE_VERBS.has(v)) featureVerbs.push(v);
    else transformVerbs.push(v);
  }

  const parts: string[] = [];
  if (featureVerbs.length > 0) {
    parts.push(`Add ${uniqueInOrder(featureVerbs).join(' + ')} features`);
  }
  if (transformVerbs.length > 0) {
    const lead = parts.length > 0 ? ', then ' : '';
    parts.push(`${lead}${uniqueInOrder(transformVerbs).join(', ')}`);
  }
  const sentence = `${parts.join('')}.`;
  return { valid: true, sentence };
}

export interface ExecuteSplitInfo {
  cvEnabled: boolean;
  cumulative: boolean;
  folds: number;
}

/**
 * Execute "Will do" sentence from the emitted models + WorkflowSet config + the
 * split shape. Round-trippable: the model count and CV-fold count come straight
 * off the emitted objects; the validation phrase is a fixed mapping of the split
 * flags.
 *
 * CT-1: zero enabled models OR zero parseable recipes → raw-code echo, never a
 * fabricated "fit 0 models" sentence.
 */
export function deriveWillDoSentence(
  recipes: RecipeConfig[],
  models: ModelConfig[],
  workflowSetConfig: Pick<WorkflowSetConfig, 'tuningMethod'>,
  split: ExecuteSplitInfo,
): PlainSpeakResult {
  const enabledModels = models.filter((m) => m.enabled);
  const runnableRecipes = recipes.filter((r) => formulaParses(r.formula));

  if (enabledModels.length === 0 || runnableRecipes.length === 0) {
    const code =
      enabledModels.length === 0
        ? generateModel(models).code
        : generateRecipe(recipes).code;
    return { valid: false, rawCode: code };
  }

  const m = enabledModels.length;
  const modelPart = `fit ${m} model${m !== 1 ? 's' : ''}`;

  let validationPhrase: string;
  if (split.cvEnabled) {
    const kind = split.cumulative ? 'expanding-window' : 'walk-forward';
    const folds = Number.isFinite(split.folds) && split.folds > 0 ? split.folds : 0;
    validationPhrase = folds > 0 ? `with ${folds}-fold ${kind} CV` : `with ${kind} CV`;
  } else {
    validationPhrase = 'with a hold-out split';
  }

  const tuningClause =
    workflowSetConfig.tuningMethod && workflowSetConfig.tuningMethod !== 'none'
      ? `, tuning via ${workflowSetConfig.tuningMethod}`
      : '';

  return {
    valid: true,
    sentence: `Will do: ${modelPart} ${validationPhrase}${tuningClause}.`,
  };
}
