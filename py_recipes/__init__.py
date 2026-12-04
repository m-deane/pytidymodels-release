"""
py-recipes: Feature engineering and preprocessing for py-tidymodels

Provides tools for specifying preprocessing pipelines that:
- Are fitted on training data (prep)
- Can be applied to new data (bake)
- Prevent data leakage
- Integrate with py-workflows

Main Components:
    recipe(): Create a new recipe
    Recipe: Recipe specification
    PreparedRecipe: Fitted recipe

Recipe Steps:
    step_normalize(): Normalize numeric columns
    step_dummy(): Create dummy variables
    step_impute_mean(): Impute missing values with mean
    step_impute_median(): Impute missing values with median
    step_mutate(): Custom transformations

Example:
    >>> from py_recipes import recipe
    >>> from py_workflows import workflow
    >>> from py_parsnip import linear_reg
    >>>
    >>> # Create recipe
    >>> rec = (
    ...     recipe()
    ...     .step_impute_mean()
    ...     .step_normalize()
    ...     .step_dummy(["category"])
    ... )
    >>>
    >>> # Use in workflow
    >>> wf = (
    ...     workflow()
    ...     .add_recipe(rec)
    ...     .add_model(linear_reg().set_engine("sklearn"))
    ... )
    >>> wf_fit = wf.fit(train_data)
    >>> predictions = wf_fit.predict(test_data)
"""

from py_recipes.recipe import (
    Recipe,
    PreparedRecipe,
    recipe,
    StepDescription,
    RecipePreview,
    StepTrace,
)
from py_recipes.auto_recipe import suggest_recipe, RecipeSuggestion
from py_recipes.fold_context import FoldContext, VintageContext
from py_recipes.errors import MissingOutcomeError

# Import steps for convenience
from py_recipes.steps import (
    StepDegreeDays,
    degree_day_diagnostics,
    StepRaggedEdge,
    StepInverseLog,
    smearing_factor,
    chow_test,
    cusum_test,
    sup_f_test,
    StepNormalize,
    StepDummy,
    StepImputeMean,
    StepImputeMedian,
    StepMutate,
    StepArrange,
    StepCorr,
    desc,
)

# Import time series steps
from py_recipes.steps.timeseries import (
    StepLag,
    StepDate,
)

# Import supervised filter steps
from py_recipes.steps.filter_supervised import (
    step_filter_anova,
    step_filter_rf_importance,
    step_filter_mutual_info,
    step_filter_roc_auc,
    step_filter_chisq,
    step_select_shap,
    step_select_permutation,
    StepFilterAnova,
    StepFilterRfImportance,
    StepFilterMutualInfo,
    StepFilterRocAuc,
    StepFilterChisq,
    StepSelectShap,
    StepSelectPermutation,
)

# Import feature extraction steps
from py_recipes.steps.feature_extraction import (
    step_safe_v2,
    StepSafeV2,
)

# Import causal selection steps
from py_recipes.steps.causal_selection import (
    StepSelectPCMCI,
    StepSelectVARLiNGAM,
)

# Import extended causal selection steps
from py_recipes.steps.causal_selection_extended import (
    StepSelectTransferEntropy,
    StepSelectCausalImpact,
    StepSelectCCM,
)

# Import advanced causal selection steps
from py_recipes.steps.causal_selection_advanced import (
    StepSelectCITests,
    StepSelectGES,
    StepSelectDYNOTEARS,
    StepSelectDoWhy,
    StepSelectIV,
)

# Import Phase 2+3 advanced selection steps
from py_recipes.steps.fold_aware_selection import StepSelectFoldAwareImportance
from py_recipes.steps.purged_background_shap import StepSelectPurgedBackgroundSHAP
from py_recipes.steps.ts_stability_selection import StepSelectTsStability
from py_recipes.steps.grouped_selection import StepSelectGrouped
from py_recipes.steps.domain_constraints import StepSelectDomainConstraints
from py_recipes.steps.block_permutation import StepSelectBlockPermutation
from py_recipes.steps.sage_selection import StepSelectSAGE
from py_recipes.steps.advanced_selection import StepSelectLofo
from py_recipes.steps.hsic_lasso_selection import StepSelectHsicLasso
from py_recipes.steps.knockoff_selection import StepSelectKnockoff
from py_recipes.steps.model_coupling import StepSelectForModel
from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter
from py_recipes.steps.predictor_retain import StepPredictorRetain
from py_recipes.steps.select_auto import (
    ScoreResult,
    StepSelectAuto,
    score_corr,
    score_mutual_info,
    score_variance,
)
from py_recipes.selection.model_type import suggest_model_type

# Import selectors
from py_recipes.selectors import (
    # Type selectors
    all_numeric,
    all_nominal,
    all_integer,
    all_float,
    all_string,
    all_datetime,
    # Predictor/Outcome selectors
    all_predictors,
    all_outcomes,
    all_numeric_predictors,
    all_nominal_predictors,
    # Pattern selectors
    starts_with,
    ends_with,
    contains,
    matches,
    # Utility selectors
    everything,
    one_of,
    none_of,
    where,
    # Combination selectors
    union,
    intersection,
    difference,
    # Role selector
    has_role as has_role_selector,
    # Helper
    resolve_selector,
    resolve_step_columns,
)

# Selector factory + dataset-variant helpers
from py_recipes.selector_factory import (
    make_selector,
    make_pattern_selector,
    DatasetVariant,
)
from py_recipes.filter_scores import bind_scores, fill_safe_values, rank_best_score
from py_recipes.tidy import tidy_step

__all__ = [
    "StepDegreeDays",
    "degree_day_diagnostics",
    "StepRaggedEdge",
    "StepInverseLog",
    "smearing_factor",
    "chow_test",
    "cusum_test",
    "sup_f_test",
    "recipe",
    "Recipe",
    "PreparedRecipe",
    "StepDescription",
    "RecipePreview",
    "StepTrace",
    "FoldContext",
    "MissingOutcomeError",
    "VintageContext",
    "suggest_recipe",
    "RecipeSuggestion",
    "StepNormalize",
    "StepDummy",
    "StepImputeMean",
    "StepImputeMedian",
    "StepMutate",
    "StepArrange",
    "StepCorr",
    "desc",
    "StepLag",
    "StepDate",
    # Supervised filter steps
    "step_filter_anova",
    "step_filter_rf_importance",
    "step_filter_mutual_info",
    "step_filter_roc_auc",
    "step_filter_chisq",
    "StepFilterAnova",
    "StepFilterRfImportance",
    "StepFilterMutualInfo",
    "StepFilterRocAuc",
    "StepFilterChisq",
    "step_select_shap",
    "step_select_permutation",
    "StepSelectShap",
    "StepSelectPermutation",
    # Feature extraction steps
    "step_safe_v2",
    "StepSafeV2",
    # Causal selection steps
    "StepSelectPCMCI",
    "StepSelectVARLiNGAM",
    # Extended causal selection steps
    "StepSelectTransferEntropy",
    "StepSelectCausalImpact",
    "StepSelectCCM",
    # Advanced causal selection steps
    "StepSelectCITests",
    "StepSelectGES",
    "StepSelectDYNOTEARS",
    "StepSelectDoWhy",
    "StepSelectIV",
    # Phase 2+3 advanced selection steps
    "StepSelectFoldAwareImportance",
    "StepSelectPurgedBackgroundSHAP",
    "StepSelectTsStability",
    "StepSelectGrouped",
    "StepSelectDomainConstraints",
    "StepSelectBlockPermutation",
    "StepSelectSAGE",
    "StepSelectLofo",
    "StepSelectHsicLasso",
    "StepSelectKnockoff",
    "StepSelectForModel",
    "StepSelectAutocorrFilter",
    "StepSelectAuto",
    "StepPredictorRetain",
    "ScoreResult",
    "score_corr",
    "score_variance",
    "score_mutual_info",
    "suggest_model_type",
    # Selectors
    "all_numeric",
    "all_nominal",
    "all_integer",
    "all_float",
    "all_string",
    "all_datetime",
    "all_predictors",
    "all_outcomes",
    "all_numeric_predictors",
    "all_nominal_predictors",
    "starts_with",
    "ends_with",
    "contains",
    "matches",
    "everything",
    "one_of",
    "none_of",
    "where",
    "union",
    "intersection",
    "difference",
    "has_role_selector",
    "resolve_selector",
    "resolve_step_columns",
    # Selector factory + dataset-variant helpers
    "make_selector",
    "make_pattern_selector",
    "DatasetVariant",
    "bind_scores",
    "fill_safe_values",
    "rank_best_score",
    "tidy_step",
]

__version__ = "1.1.0"
