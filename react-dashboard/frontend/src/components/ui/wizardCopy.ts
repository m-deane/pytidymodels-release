/**
 * Getting-started wizard copy that quotes catalogue sizes.
 *
 * The numbers are read from the catalogues the builder itself renders (the
 * Step Library, the model gallery and the Tuning section's method list), so
 * the wizard cannot drift from them. The catalogues are large, so they are
 * loaded on demand; until they arrive the wizard shows the same sentences
 * without a number.
 */

export interface WizardCounts {
  /** Recipe steps in the Step Library. */
  steps: number;
  /** Models the gallery offers (deprecated ones left out). */
  models: number;
  /** Tuning methods that search hyperparameters. */
  tuningMethods: number;
}

export async function loadWizardCounts(): Promise<WizardCounts> {
  const [steps, models, tuning] = await Promise.all([
    import('../../data/recipeSteps'),
    import('../../data/modelDefinitions'),
    import('../../data/tuningMethods'),
  ]);
  return {
    steps: steps.TOTAL_STEP_COUNT,
    models: models.SELECTABLE_MODEL_COUNT,
    tuningMethods: tuning.SEARCH_TUNING_METHOD_COUNT,
  };
}

/** The step's description, with the live count when the catalogues have loaded. */
export function wizardStepDescription(
  step: { id: string; description: string },
  counts: WizardCounts | null,
): string {
  if (!counts) return step.description;
  if (step.id === 'recipe') {
    return `Create feature engineering pipelines with ${counts.steps} preprocessing steps including lag features, normalization, and encoding.`;
  }
  if (step.id === 'models') {
    return `Choose from ${counts.models} model types including ARIMA, Prophet, XGBoost, Random Forest, and more. Enable hyperparameter tuning for optimal performance.`;
  }
  return step.description;
}

/** The welcome step's line about tuning. */
export function wizardTuningFeature(counts: WizardCounts | null): string {
  return counts
    ? `${counts.tuningMethods} hyperparameter tuning methods`
    : 'Hyperparameter tuning, from grid search to Bayesian optimization';
}
