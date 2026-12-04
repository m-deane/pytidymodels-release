/**
 * The tuning methods the builder offers, in the order the Tuning section
 * lists them. TuningConfigPanel attaches an icon to each entry; anything that
 * quotes how many methods there are reads the count from here.
 */
export const TUNING_METHOD_DEFS = [
  {
    value: 'grid',
    label: 'Grid Search',
    description: 'Exhaustive search over parameter grid - thorough but slow',
  },
  {
    value: 'random',
    label: 'Random Search',
    description: 'Random sampling of parameter space - faster than grid for many parameters',
  },
  {
    value: 'bayes',
    label: 'Bayesian Optimization',
    description: 'Gaussian process-based search - efficient for expensive models',
  },
  {
    value: 'race_anova',
    label: 'Racing (ANOVA)',
    description: 'Statistical racing - eliminates poor candidates early',
  },
  {
    value: 'race_win_loss',
    label: 'Racing (Win/Loss)',
    description: 'Bradley-Terry racing - fast elimination of underperformers',
  },
  {
    value: 'sim_anneal',
    label: 'Simulated Annealing',
    description: 'Stochastic optimization - good for complex parameter spaces',
  },
  {
    value: 'genetic',
    label: 'Genetic Algorithm',
    description: 'Evolutionary optimization with selection, crossover, and mutation',
  },
  {
    value: 'fit_resamples',
    label: 'Fit Resamples (CV only)',
    description: 'Evaluate each model across CV folds without hyperparameter search — cross-validated metrics at default params',
  },
] as const;

export type TuningMethodId = (typeof TUNING_METHOD_DEFS)[number]['value'];

/** Methods that search hyperparameters ("Fit Resamples" only scores the defaults). */
export const SEARCH_TUNING_METHOD_COUNT = TUNING_METHOD_DEFS.filter(
  (m) => m.value !== 'fit_resamples',
).length;
