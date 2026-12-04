"""Recipe steps for py-recipes"""

from py_recipes.steps.remove import StepRm, StepSelect, StepRemoveOriginalPredictors
from py_recipes.steps.normalize import StepNormalize, PreparedStepNormalize
from py_recipes.steps.dummy import StepDummy, PreparedStepDummy
from py_recipes.steps.impute import (
    StepImputeMean,
    PreparedStepImputeMean,
    StepImputeMedian,
    PreparedStepImputeMedian,
    StepImputeMode,
    PreparedStepImputeMode,
    StepImputeKnn,
    PreparedStepImputeKnn,
    StepImputeLinear,
    PreparedStepImputeLinear,
    StepImputeLocf,
    PreparedStepImputeLocf,
)
from py_recipes.steps.cumcount_sign import (
    StepCumcountSign,
    PreparedStepCumcountSign,
)
from py_recipes.steps.hampel import StepHampel, PreparedStepHampel
from py_recipes.steps.mutate import StepMutate, PreparedStepMutate
from py_recipes.steps.timeseries import (
    StepLag,
    PreparedStepLag,
    StepDiff,
    PreparedStepDiff,
    StepPctChange,
    PreparedStepPctChange,
    StepRolling,
    PreparedStepRolling,
    StepDate,
    PreparedStepDate,
)
from py_recipes.steps.feature_selection import (
    StepPCA,
    PreparedStepPCA,
    StepSelectCorr,
    PreparedStepSelectCorr,
)
from py_recipes.steps.transformations import (
    StepLog,
    PreparedStepLog,
    StepSqrt,
    PreparedStepSqrt,
    StepBoxCox,
    PreparedStepBoxCox,
    StepYeoJohnson,
    PreparedStepYeoJohnson,
)
from py_recipes.steps.scaling import (
    StepCenter,
    PreparedStepCenter,
    StepScale,
    PreparedStepScale,
    StepRange,
    PreparedStepRange,
)
from py_recipes.steps.arrange import (
    Desc,
    PreparedStepArrange,
    StepArrange,
    desc,
)
from py_recipes.steps.corr import PreparedStepCorr, StepCorr
from py_recipes.steps.filters import (
    StepZv,
    PreparedStepZv,
    StepNzv,
    PreparedStepNzv,
    StepLinComb,
    PreparedStepLinComb,
    StepFilterMissing,
    PreparedStepFilterMissing,
)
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
from py_recipes.steps.genetic_selection import (
    step_select_genetic_algorithm,
    StepSelectGeneticAlgorithm,
)
from py_recipes.steps.genetic_rl_selection import (
    step_select_genetic_rl,
    StepSelectGeneticRL,
)
from py_recipes.steps.splitwise import (
    StepSplitwise,
)
from py_recipes.steps.feature_extraction import (
    StepSafe,
    StepSafeV2,
)
from py_recipes.steps.interaction_detection import (
    StepEIX,
)
from py_recipes.steps.naomit import (
    StepNaOmit,
    PreparedStepNaOmit,
)
from py_recipes.steps.categorical_extended import (
    StepOther,
    PreparedStepOther,
    StepNovel,
    PreparedStepNovel,
    StepIndicateNa,
    PreparedStepIndicateNa,
    StepInteger,
    PreparedStepInteger,
)
from py_recipes.steps.basis import (
    StepBs,
    PreparedStepBs,
    StepNs,
    PreparedStepNs,
    StepPoly,
    PreparedStepPoly,
    StepHarmonic,
    PreparedStepHarmonic,
)
from py_recipes.steps.interactions import (
    StepInteract,
    PreparedStepInteract,
    StepRatio,
    PreparedStepRatio,
)
from py_recipes.steps.discretization import (
    StepDiscretize,
    PreparedStepDiscretize,
    StepCut,
    PreparedStepCut,
)
from py_recipes.steps.reduction import (
    StepIca,
    PreparedStepIca,
    StepKpca,
    PreparedStepKpca,
    StepPls,
    PreparedStepPls,
)
from py_recipes.steps.timeseries_extended import (
    StepHoliday,
    PreparedStepHoliday,
    StepFourier,
    PreparedStepFourier,
    StepTimeseriesSignature,
    PreparedStepTimeseriesSignature,
    StepLead,
    PreparedStepLead,
    StepEwm,
    PreparedStepEwm,
    StepExpanding,
    PreparedStepExpanding,
)
from py_recipes.steps.feature_selection_advanced import (
    StepVip,
    PreparedStepVip,
    StepBoruta,
    PreparedStepBoruta,
    StepRfe,
    PreparedStepRfe,
)
from py_recipes.steps.financial_oscillators import (
    StepOscillators,
    PreparedStepOscillators,
)
from py_recipes.steps.financial_volatility import (
    StepVolatility,
    PreparedStepVolatility,
)
from py_recipes.steps.financial_trend import (
    StepTrend,
    PreparedStepTrend,
)
from py_recipes.steps.financial_risk import (
    StepRisk,
    PreparedStepRisk,
)
from py_recipes.steps.financial_ml import (
    StepFractionalDiff,
    PreparedStepFractionalDiff,
    StepVolatilityEWM,
    PreparedStepVolatilityEWM,
    StepPermutationEntropy,
    PreparedStepPermutationEntropy,
    StepWeightTimeDecay,
    PreparedStepWeightTimeDecay,
)
from py_recipes.steps.feature_engine_steps import (
    StepDtDiscretiser,
    StepWinsorizer,
    StepOutlierTrimmer,
    StepDtFeatures,
    StepSelectSmartCorr,
    StepSelectPsi,
)
from py_recipes.steps.timeseries_transformations import (
    StepCleanAnomalies,
    StepStationary,
    StepDeseasonalize,
    StepDetrend,
    StepHStat,
    StepBestLag,
)
from py_recipes.steps.advanced_selection import (
    StepVif,
    StepPvalue,
    StepSelectStability,
    StepSelectLofo,
    StepSelectGranger,
    StepSelectStepwise,
    StepSelectProbe,
)
from py_recipes.steps.lasso_selection import (
    StepSelectLasso,
)
from py_recipes.steps.practical_selection import (
    StepSelectRidge,
    StepSelectElasticNet,
    StepSelectUnivariate,
    StepSelectVarianceThreshold,
    StepSelectStationary,
    StepSelectCointegration,
    StepSelectSeasonal,
)
from py_recipes.steps.ensemble_selection import (
    StepSelectMonotonic,
    StepSelectEnsemble,
    StepSelectConsensusBoruta,
    StepSelectAggregator,
    StepSelectScreening,
    StepSelectRegimeAware,
)
from py_recipes.steps.causal_selection import (
    StepSelectPCMCI,
    PreparedStepSelectPCMCI,
    StepSelectVARLiNGAM,
    PreparedStepSelectVARLiNGAM,
)
from py_recipes.steps.step_regime import (
    StepDetectRegime,
)
from py_recipes.steps.step_regime_causal import (
    StepDetectRegimeCausal,
)
from py_recipes.steps.outlier import (
    StepOutlier,
    PreparedStepOutlier,
)
from py_recipes.steps.sir import (
    StepSIR,
)
from py_recipes.steps.scaled_pca import (
    StepScaledPCA,
)
from py_recipes.steps.fpca import (
    StepFPCA,
)
from py_recipes.steps.quantile_encode import (
    StepQuantileEncode,
)
from py_recipes.steps.optimal_bin import (
    StepOptimalBin,
)
from py_recipes.steps.mrmr import (
    StepMRMR,
)
from py_recipes.steps.vmd import (
    StepVMD,
)
from py_recipes.steps.best_normalize import (
    StepBestNormalize,
)
from py_recipes.steps.degree_days import StepDegreeDays, degree_day_diagnostics
from py_recipes.steps.ragged_edge import StepRaggedEdge
from py_recipes.steps.smearing import StepInverseLog, smearing_factor
from py_recipes.steps.break_tests import chow_test, cusum_test, sup_f_test
from py_recipes.steps.breakpoint_dummies import (
    StepBreakpointDummies,
)
from py_recipes.steps.math_features import (
    StepMathFeatures,
)
from py_recipes.steps.relative_features import (
    StepRelativeFeatures,
)
from py_recipes.steps.dt_pred_features import (
    StepDtPredFeatures,
)
from py_recipes.steps.powershap_selection import (
    StepSelectPowershap,
)
from py_recipes.steps.shaprfecv_selection import (
    StepSelectShapRFECV,
)
from py_recipes.steps.sparse_group_lasso import (
    StepSelectSGL,
)
from py_recipes.steps.fold_aware_selection import (
    StepSelectFoldAwareImportance,
)
from py_recipes.steps.ts_cv_selection import (
    StepSelectTsCv,
)
from py_recipes.steps.corr_cluster_selection import (
    StepSelectCorrCluster,
)
from py_recipes.steps.block_permutation import (
    StepSelectBlockPermutation,
)
from py_recipes.steps.purged_background_shap import (
    StepSelectPurgedBackgroundSHAP,
)
from py_recipes.steps.autocorr_filter import (
    StepSelectAutocorrFilter,
)
from py_recipes.steps.ts_stability_selection import (
    StepSelectTsStability,
)
from py_recipes.steps.hsic_lasso_selection import (
    StepSelectHsicLasso,
)
from py_recipes.steps.domain_constraints import (
    StepSelectDomainConstraints,
)
from py_recipes.steps.model_coupling import (
    StepSelectForModel,
)
from py_recipes.steps.knockoff_selection import (
    StepSelectKnockoff,
)
from py_recipes.steps.grouped_selection import (
    StepSelectGrouped,
)
from py_recipes.steps.sage_selection import (
    StepSelectSAGE,
)

__all__ = [
    # Row order
    "StepArrange",
    "PreparedStepArrange",
    "Desc",
    "desc",
    # Unsupervised correlation filter (recipes::step_corr)
    "StepCorr",
    "PreparedStepCorr",
    # Column selection steps
    "StepRm",
    "StepSelect",
    "StepRemoveOriginalPredictors",
    # Basic steps
    "StepNormalize",
    "PreparedStepNormalize",
    "StepDummy",
    "PreparedStepDummy",
    "StepMutate",
    "PreparedStepMutate",
    # Imputation steps
    "StepImputeMean",
    "PreparedStepImputeMean",
    "StepImputeMedian",
    "PreparedStepImputeMedian",
    "StepImputeMode",
    "PreparedStepImputeMode",
    "StepImputeKnn",
    "PreparedStepImputeKnn",
    "StepImputeLinear",
    "PreparedStepImputeLinear",
    "StepImputeLocf",
    "PreparedStepImputeLocf",
    "StepCumcountSign",
    "PreparedStepCumcountSign",
    "StepHampel",
    "PreparedStepHampel",
    # Time series steps
    "StepLag",
    "PreparedStepLag",
    "StepDiff",
    "PreparedStepDiff",
    "StepPctChange",
    "PreparedStepPctChange",
    "StepRolling",
    "PreparedStepRolling",
    "StepDate",
    "PreparedStepDate",
    # Feature selection steps
    "StepPCA",
    "PreparedStepPCA",
    "StepSelectCorr",
    "PreparedStepSelectCorr",
    # Transformation steps
    "StepLog",
    "PreparedStepLog",
    "StepSqrt",
    "PreparedStepSqrt",
    "StepBoxCox",
    "PreparedStepBoxCox",
    "StepYeoJohnson",
    "PreparedStepYeoJohnson",
    # Scaling steps
    "StepCenter",
    "PreparedStepCenter",
    "StepScale",
    "PreparedStepScale",
    "StepRange",
    "PreparedStepRange",
    # Filter steps
    "StepZv",
    "PreparedStepZv",
    "StepNzv",
    "PreparedStepNzv",
    "StepLinComb",
    "PreparedStepLinComb",
    "StepFilterMissing",
    "PreparedStepFilterMissing",
    "StepNaOmit",
    "PreparedStepNaOmit",
    # Supervised filter steps
    "StepFilterAnova",
    "StepFilterRfImportance",
    "StepFilterMutualInfo",
    "StepFilterRocAuc",
    "StepFilterChisq",
    "StepSelectShap",
    "StepSelectPermutation",
    # Adaptive transformation steps
    "StepSplitwise",
    # Feature extraction steps
    "StepSafe",
    "StepSafeV2",
    "StepEIX",
    # Extended categorical steps
    "StepOther",
    "PreparedStepOther",
    "StepNovel",
    "PreparedStepNovel",
    "StepIndicateNa",
    "PreparedStepIndicateNa",
    "StepInteger",
    "PreparedStepInteger",
    # Basis function steps
    "StepBs",
    "PreparedStepBs",
    "StepNs",
    "PreparedStepNs",
    "StepPoly",
    "PreparedStepPoly",
    "StepHarmonic",
    "PreparedStepHarmonic",
    # Interaction steps
    "StepInteract",
    "PreparedStepInteract",
    "StepRatio",
    "PreparedStepRatio",
    # Discretization steps
    "StepDiscretize",
    "PreparedStepDiscretize",
    "StepCut",
    "PreparedStepCut",
    # Advanced dimensionality reduction steps
    "StepIca",
    "PreparedStepIca",
    "StepKpca",
    "PreparedStepKpca",
    "StepPls",
    "PreparedStepPls",
    # Extended time series steps
    "StepHoliday",
    "PreparedStepHoliday",
    "StepFourier",
    "PreparedStepFourier",
    "StepTimeseriesSignature",
    "PreparedStepTimeseriesSignature",
    "StepLead",
    "PreparedStepLead",
    "StepEwm",
    "PreparedStepEwm",
    "StepExpanding",
    "PreparedStepExpanding",
    # Advanced feature selection steps
    "StepVip",
    "PreparedStepVip",
    "StepBoruta",
    "PreparedStepBoruta",
    "StepRfe",
    "PreparedStepRfe",
    # Financial indicator steps
    "StepOscillators",
    "PreparedStepOscillators",
    "StepVolatility",
    "PreparedStepVolatility",
    "StepTrend",
    "PreparedStepTrend",
    "StepRisk",
    "PreparedStepRisk",
    # Financial ML steps
    "StepFractionalDiff",
    "PreparedStepFractionalDiff",
    "StepVolatilityEWM",
    "PreparedStepVolatilityEWM",
    "StepPermutationEntropy",
    "PreparedStepPermutationEntropy",
    "StepWeightTimeDecay",
    "PreparedStepWeightTimeDecay",
    # Feature-engine steps (Phase 1)
    "StepDtDiscretiser",
    "StepWinsorizer",
    "StepOutlierTrimmer",
    "StepDtFeatures",
    "StepSelectSmartCorr",
    "StepSelectPsi",
    # Time series transformation steps (Phase 2)
    "StepCleanAnomalies",
    "StepStationary",
    "StepDeseasonalize",
    "StepDetrend",
    "StepHStat",
    "StepBestLag",
    # Advanced selection steps (Phase 3)
    "StepVif",
    "StepPvalue",
    "StepSelectStability",
    "StepSelectLofo",
    "StepSelectGranger",
    "StepSelectStepwise",
    "StepSelectProbe",
    # Practical selection steps (Phase 4)
    "StepSelectLasso",
    "StepSelectRidge",
    "StepSelectElasticNet",
    "StepSelectUnivariate",
    "StepSelectVarianceThreshold",
    "StepSelectStationary",
    "StepSelectCointegration",
    "StepSelectSeasonal",
    # Ensemble selection steps (Phase 5)
    "StepSelectMonotonic",
    "StepSelectEnsemble",
    "StepSelectConsensusBoruta",
    "StepSelectAggregator",
    "StepSelectScreening",
    "StepSelectRegimeAware",
    # Causal selection steps
    "StepSelectPCMCI",
    "PreparedStepSelectPCMCI",
    "StepSelectVARLiNGAM",
    "PreparedStepSelectVARLiNGAM",
    # Regime detection steps
    "StepDetectRegime",
    "StepDetectRegimeCausal",
    # Outlier detection steps
    "StepOutlier",
    "PreparedStepOutlier",
    # Supervised dimension reduction
    "StepSIR",
    "StepScaledPCA",
    "StepFPCA",
    # Encoding and binning
    "StepQuantileEncode",
    "StepOptimalBin",
    # Feature selection (MRMR)
    "StepMRMR",
    # Signal decomposition
    "StepVMD",
    # Normalization
    "StepBestNormalize",
    # Breakpoint features
    "StepBreakpointDummies",
    "StepDegreeDays",
    "degree_day_diagnostics",
    "StepRaggedEdge",
    "StepInverseLog",
    "smearing_factor",
    "chow_test",
    "cusum_test",
    "sup_f_test",
    # Math and relative features
    "StepMathFeatures",
    "StepRelativeFeatures",
    "StepDtPredFeatures",
    # SplitWise
    "StepSplitwise",
    # PowerSHAP feature selection
    "StepSelectPowershap",
    # ShapRFECV feature selection
    "StepSelectShapRFECV",
    # Sparse Group LASSO feature selection
    "StepSelectSGL",
    # Fold-aware leakage-safe feature selection
    "StepSelectFoldAwareImportance",
    # Time-series CV-aligned feature selection
    "StepSelectTsCv",
    # Correlation-cluster feature selection (order-independent)
    "StepSelectCorrCluster",
    # Block permutation importance feature selection
    "StepSelectBlockPermutation",
    "StepSelectPurgedBackgroundSHAP",
    # Autocorrelation-confounded feature filter
    "StepSelectAutocorrFilter",
    # Time-series stability selection (frequency-based across rolling folds)
    "StepSelectTsStability",
    # HSIC Lasso nonlinear relevance-redundancy feature selection
    "StepSelectHsicLasso",
    # Domain constraint gate (must-keep / forbidden / monotonicity)
    "StepSelectDomainConstraints",
    # Model-type-aware automatic selection routing
    "StepSelectForModel",
    # Knockoff FDR-controlled feature selection
    "StepSelectKnockoff",
    # Grouped/panel two-phase pooled-then-prune selection
    "StepSelectGrouped",
    # SAGE (Shapley Additive Global importancE) feature selection
    "StepSelectSAGE",
]
