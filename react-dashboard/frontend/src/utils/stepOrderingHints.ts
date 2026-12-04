/**
 * Recipe pipeline STAGE MODEL + per-step ordering hints (review finding ST3).
 *
 * The dashboard lets you reorder recipe steps freely. Most orderings are fine,
 * but some produce silently-wrong results (target leakage, NaN rows dropped
 * before the steps that create them, scaling that changes a downstream
 * selector's survivor set). This module encodes a canonical pipeline stage
 * order and flags *out-of-stage* placement as a NON-BLOCKING hint on the
 * offending step card. It never reorders or blocks — it advises only.
 *
 * Canonical stage order:
 *   impute → encode → ts (lag/rolling/fourier/date) → naomit
 *         → transform (normalize/log/boxcox/scale) → select (FS) → reduce (PCA)
 *
 * Rationale per boundary:
 *   - impute before naomit/ts: fill gaps before you create or drop rows.
 *   - encode before transform/select: turn categoricals numeric before you
 *     scale or select on them.
 *   - ts before naomit: lag/rolling introduce edge NaNs; naomit should drop
 *     THOSE rows, so naomit must come AFTER the TS features, not before.
 *   - transform before select: scaling changes variance/collinearity, which
 *     changes which predictors a variance-sensitive selector keeps (the
 *     original normalize ↔ VIF/Boruta finding — now a case of this model).
 *   - select before reduce: prune features before projecting them.
 *
 * The original `normalize ↔ feature-selection` guidance (M-P4-1) is preserved
 * as the transform→select boundary plus a dedicated, more specific message
 * for the variance-sensitive FS steps in `ORDERING_SENSITIVE_FS_STEPS`.
 */

/** Pipeline stages in canonical execution order. Lower index = earlier. */
export const PIPELINE_STAGES = [
  'impute',
  'encode',
  'ts',
  'naomit',
  'transform',
  'select',
  'reduce',
] as const;

export type PipelineStage = (typeof PIPELINE_STAGES)[number];

/**
 * Human labels for each stage, used in hint messages AND as the band header
 * labels in the dashboard's stage-banded recipe pipeline (ST3 layout). Exported
 * so the builder can title each canonical band without duplicating the copy.
 */
export const STAGE_LABELS: Record<PipelineStage, string> = {
  impute: 'imputation',
  encode: 'encoding',
  ts: 'time-series features',
  naomit: 'row drop (naomit)',
  transform: 'transform/scale',
  select: 'feature selection',
  reduce: 'dimensionality reduction',
};

const STAGE_ORDER: Record<PipelineStage, number> = PIPELINE_STAGES.reduce(
  (acc, stage, idx) => {
    acc[stage] = idx;
    return acc;
  },
  {} as Record<PipelineStage, number>,
);

/**
 * Feature-selection steps whose output depends on whether normalize ran first
 * (variance / scale sensitive). Kept exported for back-compat with existing
 * callers and tests; these are the `select`-stage steps that get the dedicated
 * normalize-ordering message.
 */
export const ORDERING_SENSITIVE_FS_STEPS = new Set<string>([
  'step_vif',
  'step_boruta',
  'step_rfe',
  'step_pvalue',
  'step_vip',
  // Phase 2+3 supervised FS steps (position-sensitive: after lag/rolling, before normalize)
  'step_select_fold_aware_importance',
  'step_select_block_permutation',
  'step_select_ts_stability',
  'step_select_hsic_lasso',
  'step_select_knockoff',
  'step_select_grouped',
  'step_select_for_model',
]);

/** Transform/scale steps (variance-changing) that the FS hint is paired with. */
const TRANSFORM_STEPS = new Set<string>([
  'step_normalize',
  'step_center',
  'step_scale',
  'step_range',
  'step_log',
  'step_sqrt',
  'step_boxcox',
  'step_yeojohnson',
  'step_inverse',
  'step_percentile',
  'step_best_normalize',
]);

/** Imputation steps — fill missing values first. */
const IMPUTE_STEPS = new Set<string>([
  'step_impute_mean',
  'step_impute_median',
  'step_impute_mode',
  'step_impute_knn',
  'step_impute_bag',
  'step_impute_linear',
  'step_impute_roll',
  'step_impute_mice',
  'step_indicate_na',
]);

/** Encoding steps — categoricals → numeric. */
const ENCODE_STEPS = new Set<string>([
  'step_dummy',
  'step_one_hot',
  'step_integer',
  'step_other',
  'step_novel',
  'step_unknown',
  'step_target_encode',
  'step_lencode_bayes',
  'step_lencode_glm',
  'step_lencode_mixed',
  'step_target',
  'step_ordinal',
  'step_woe',
  'step_quantile_encode',
  'step_bin',
  'step_discretize',
  'step_cut',
  'step_dt_discretiser',
  'step_optimal_bin',
]);

/**
 * Time-series feature steps that build columns from row position (lag/rolling/
 * fourier/date). These introduce edge NaNs, so naomit must follow them.
 */
const TS_FEATURE_STEPS = new Set<string>([
  'step_lag',
  'step_lead',
  'step_diff',
  'step_pct_change',
  'step_rolling',
  'step_ewm',
  'step_expanding',
  'step_date',
  'step_holiday',
  'step_fourier',
  'step_timeseries_signature',
  'step_detrend',
  'step_deseasonalize',
  'step_best_lag',
  'step_weight_time_decay',
]);

/** Row-removal step that drops NaN rows. */
const NAOMIT_STEPS = new Set<string>(['step_naomit']);

/** Dimensionality-reduction steps — project after selecting. */
const REDUCE_STEPS = new Set<string>([
  'step_pca',
  'step_ica',
  'step_kpca',
  'step_pca_sparse',
  'step_umap',
  'step_pls',
  'step_scaled_pca',
  'step_fpca',
]);

/** Feature-selection steps that don't share the `step_select_`/`step_filter_` prefix. */
const FS_SHORT_NAME_STEPS = new Set<string>([
  'step_zv',
  'step_nzv',
  'step_corr',
  'step_lincomb',
  'step_vif',
  'step_pvalue',
  'step_boruta',
  'step_rfe',
  'step_vip',
  'step_mrmr',
]);

/**
 * Map a step type to its pipeline stage, or `null` if the step has no strong
 * ordering opinion (e.g. mutate, ratio, financial indicators, slice/arrange).
 *
 * `step_select_*` is matched generically by name so any new feature-selection
 * step another agent adds maps to the `select` stage automatically. The same
 * generic prefixes cover the legacy short-name FS steps via explicit sets.
 */
export function getStepStage(stepType: string): PipelineStage | null {
  if (IMPUTE_STEPS.has(stepType)) return 'impute';
  if (ENCODE_STEPS.has(stepType)) return 'encode';
  if (TS_FEATURE_STEPS.has(stepType)) return 'ts';
  if (NAOMIT_STEPS.has(stepType)) return 'naomit';
  if (TRANSFORM_STEPS.has(stepType)) return 'transform';
  if (REDUCE_STEPS.has(stepType)) return 'reduce';
  // Feature selection: generic `step_select_*`, `step_filter_*` plus the
  // legacy short names. Keep this AFTER reduce so step_pls/step_pca win.
  if (
    stepType.startsWith('step_select_') ||
    stepType.startsWith('step_filter_') ||
    ORDERING_SENSITIVE_FS_STEPS.has(stepType) ||
    FS_SHORT_NAME_STEPS.has(stepType)
  ) {
    return 'select';
  }
  return null;
}

export interface StepOrderingHint {
  /** The hint text to show on a tooltip/helper element. */
  message: string;
  /** Which step types are affected by this hint (lowercase, for test keying). */
  affects: string[];
}

/**
 * Return a step-ordering hint for the step at `index` in `allStepTypes`
 * (ordered as the recipe runs), or `null` if its placement is consistent with
 * the stage model.
 *
 * Back-compat: callers may pass the step's TYPE as the first argument and the
 * full ordered type list as the second (the original M-P4-1 signature). In
 * that 2-arg form the function locates the first occurrence of that type and
 * evaluates its placement. Passing an explicit numeric `index` is preferred
 * when the same step type appears more than once.
 *
 * The hint is purely advisory — it does NOT block or reorder anything.
 */
export function getStepOrderingHint(
  stepTypeOrIndex: string | number,
  allStepTypes: string[],
  maybeIndex?: number,
): StepOrderingHint | null {
  // Resolve (index, stepType) from either calling convention.
  let index: number;
  let stepType: string;
  if (typeof stepTypeOrIndex === 'number') {
    index = stepTypeOrIndex;
    stepType = allStepTypes[index];
  } else {
    stepType = stepTypeOrIndex;
    index = typeof maybeIndex === 'number' ? maybeIndex : allStepTypes.indexOf(stepType);
  }
  if (index < 0 || stepType == null) return null;

  const stage = getStepStage(stepType);
  if (stage === null) return null;
  const myOrder = STAGE_ORDER[stage];

  // 1) Dedicated, more-specific normalize ↔ variance-sensitive-FS message
  //    (preserves the original M-P4-1 guidance as a case of the model).
  const haveTransform = allStepTypes.some(t => TRANSFORM_STEPS.has(t));
  const sensitiveFS = allStepTypes.filter(t => ORDERING_SENSITIVE_FS_STEPS.has(t));
  if (haveTransform && sensitiveFS.length > 0) {
    if (TRANSFORM_STEPS.has(stepType)) {
      return {
        message:
          'Order affects selection: scaling before VIF/Boruta/RFE/pvalue/VIP → ' +
          'a different predictor survivor set than feature selection before scaling.',
        affects: sensitiveFS,
      };
    }
    if (ORDERING_SENSITIVE_FS_STEPS.has(stepType)) {
      return {
        message:
          'Order affects selection: scaling before this feature-selection step → ' +
          'a different survivor set than placing the scale/transform step after it.',
        affects: allStepTypes.filter(t => TRANSFORM_STEPS.has(t)),
      };
    }
  }

  // 2) General out-of-stage detection. A step is out of stage when an
  //    earlier-stage step appears AFTER it, or a later-stage step appears
  //    BEFORE it — i.e. the staged steps around it are not in canonical order
  //    relative to this one. We report the nearest conflicting neighbour.
  const offenders: { type: string; stage: PipelineStage; dir: 'after' | 'before' }[] = [];
  for (let i = 0; i < allStepTypes.length; i++) {
    if (i === index) continue;
    const otherStage = getStepStage(allStepTypes[i]);
    if (otherStage === null) continue;
    const otherOrder = STAGE_ORDER[otherStage];
    if (otherOrder === myOrder) continue;
    if (i > index && otherOrder < myOrder) {
      // An earlier-stage step sits after me → I am too early.
      offenders.push({ type: allStepTypes[i], stage: otherStage, dir: 'after' });
    } else if (i < index && otherOrder > myOrder) {
      // A later-stage step sits before me → I am too late.
      offenders.push({ type: allStepTypes[i], stage: otherStage, dir: 'before' });
    }
  }
  if (offenders.length === 0) return null;

  // Compose a single, clear message about the most significant offender
  // (largest stage gap), naming the canonical relationship.
  offenders.sort(
    (a, b) =>
      Math.abs(STAGE_ORDER[b.stage] - myOrder) - Math.abs(STAGE_ORDER[a.stage] - myOrder),
  );
  const worst = offenders[0];
  const myLabel = STAGE_LABELS[stage];
  const otherLabel = STAGE_LABELS[worst.stage];
  const earlier = STAGE_ORDER[worst.stage] < myOrder ? worst.stage : stage;
  const later = earlier === stage ? worst.stage : stage;

  // A couple of high-value, plain-language special cases.
  let message: string;
  if (
    (stage === 'naomit' && offenders.some(o => o.stage === 'ts' && o.dir === 'after')) ||
    (stage === 'ts' && worst.stage === 'naomit' && worst.dir === 'before')
  ) {
    message =
      'Out of stage: naomit should run AFTER time-series features (lag/rolling/' +
      'fourier) — those create the edge NaNs naomit is meant to drop. Dropping ' +
      'rows first removes data the lag/rolling steps then need.';
  } else if (later === 'select' && earlier === 'transform') {
    message =
      'Out of stage: run transform/scale BEFORE feature selection — scaling ' +
      'changes which predictors a variance-sensitive selector keeps.';
  } else {
    message =
      `Out of stage: ${STAGE_LABELS[earlier]} normally runs before ` +
      `${STAGE_LABELS[later]} (canonical order: impute → encode → time-series ` +
      `→ naomit → transform → select → reduce). This ${myLabel} step is ` +
      `placed ${worst.dir} a ${otherLabel} step.`;
  }

  return {
    message,
    affects: offenders.map(o => o.type),
  };
}
