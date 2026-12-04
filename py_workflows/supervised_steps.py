"""Supervised-step detection helpers for Workflow prep/bake routing.

LIB-GOD-WF slice 1: extracted from ``workflow.py``. The public Workflow API
is unchanged; ``workflow.py`` re-exports these names so existing imports
(``from py_workflows.workflow import _step_is_supervised`` /
``_SUPERVISED_STEP_TYPE_NAMES``) keep working.

Preferred mechanism (ARCH-02): a step declares ``is_supervised`` as a class
attribute on the Step base (added by the recipes domain). This allowlist is
only consulted as a behaviour-preserving fallback for steps that have not
yet declared the attribute.
"""

from __future__ import annotations

from typing import Any

# Fallback allowlist of supervised recipe-step class names.
#
# Preferred mechanism (ARCH-02): a step declares ``is_supervised`` as a class
# attribute on the Step base (added by the recipes domain). When that attribute
# is present we trust it directly. This allowlist is only consulted as a
# behaviour-preserving fallback for steps that have not yet declared the
# attribute, so a newly added supervised step that forgets to set it (and is not
# listed here) will at least be flagged if its name is already known.
_SUPERVISED_STEP_TYPE_NAMES = frozenset(
    {
        # Phase 2 Supervised Selection Steps
        "StepFilterAnova",
        "StepDegreeDays",
        "StepFilterRfImportance",
        "StepFilterMutualInfo",
        "StepFilterRocAuc",
        "StepFilterChisq",
        "StepSelectCorr",
        "StepSelectShap",
        "StepSelectPermutation",
        "StepSafe",
        "StepSafeV2",
        "StepSplitwise",
        "StepEIX",
        # Phase 3 Advanced Selection Steps
        "StepPvalue",
        "StepSelectStability",
        "StepSelectLofo",
        "StepSelectGranger",
        "StepSelectStepwise",
        "StepSelectProbe",
        # Phase 4 Practical Selection Steps
        "StepSelectLasso",
        "StepSelectAuto",
        "StepPredictorRetain",
        "StepSelectTwoStage",
        "StepSelectRidge",
        "StepSelectElasticNet",
        "StepSelectUnivariate",
        "StepSelectCointegration",
        # Feature Engineering Steps
        "StepDtDiscretiser",
        "StepDtFeatures",
        "StepSelectSmartCorr",
        # Interaction Detection Steps
        "StepHStat",
        # Time Series Lag Selection Steps
        "StepBestLag",
        # ACF/PACF/CCF auto-lag selection (supervised only when method='ccf')
        "StepLagAuto",
        # tsfresh automated feature extraction (supervised when select_features=True)
        "StepTsfresh",
        # Advanced Feature Selection Steps
        "StepVip",
        "StepBoruta",
        "StepRfe",
        # Genetic Algorithm Selection Steps
        "StepSelectGeneticAlgorithm",
        "StepSelectGeneticRL",
        # Supervised Encoding Steps
        "StepTargetEncode",
        "StepWoe",
        "StepLencodeBayes",
        "StepLencodeGLM",
        "StepLencodeMixed",
        # New Supervised Steps (Phase 13)
        "StepSIR",
        "StepScaledPCA",
        "StepQuantileEncode",
        "StepOptimalBin",
        "StepMRMR",
        "StepDtPredFeatures",
        # Sparse Group LASSO feature selection
        "StepSelectSGL",
        # PowerSHAP feature selection
        "StepSelectPowershap",
        # ShapRFECV feature selection
        "StepSelectShapRFECV",
        # Ensemble Selection Steps (require outcome — pass through to inner supervised steps)
        "StepSelectMonotonic",
        "StepSelectEnsemble",
        "StepSelectConsensusBoruta",
        "StepSelectAggregator",
        "StepSelectScreening",
        "StepSelectRegimeAware",
        # Causal Selection Steps (require outcome for causal discovery)
        "StepSelectPCMCI",
        "StepSelectVARLiNGAM",
        # Extended causal selection steps (all require outcome)
        "StepSelectTransferEntropy",
        "StepSelectCausalImpact",
        "StepSelectCCM",
        # Advanced causal selection steps (all require outcome)
        "StepSelectCITests",
        "StepSelectGES",
        "StepSelectDYNOTEARS",
        "StepSelectDoWhy",
        "StepSelectIV",
        # Fold-aware leakage-safe selection
        "StepSelectFoldAwareImportance",
        # Time-series CV-aligned feature selection
        "StepSelectTsCv",
        # Correlation-cluster feature selection (order-independent)
        "StepSelectCorrCluster",
        # Block permutation importance feature selection
        "StepSelectBlockPermutation",
        # Autocorrelation-confounded filter (requires outcome for AR residual CCF)
        "StepSelectAutocorrFilter",
        # Time-series stability selection (frequency-based across rolling folds)
        "StepSelectTsStability",
        # HSIC Lasso nonlinear relevance-redundancy selection (requires outcome)
        "StepSelectHsicLasso",
        # Model-type-aware automatic selection routing (requires outcome)
        "StepSelectForModel",
        # Knockoff FDR-controlled selection (requires outcome)
        "StepSelectKnockoff",
        # Grouped/panel two-phase pooled-then-prune selection (requires outcome)
        "StepSelectGrouped",
        # SAGE values-based feature selection (requires outcome)
        "StepSelectSAGE",
        # Purged-background SHAP feature selection (requires outcome)
        "StepSelectPurgedBackgroundSHAP",
    }
)


def _step_is_supervised(step: Any) -> bool:
    """
    Determine whether a recipe step requires the outcome column during prep/bake.

    Resolution order (ARCH-02):
      1. If the step declares an ``is_supervised`` attribute (the contract added
         on the Step base by the recipes domain), trust it directly.
      2. Otherwise fall back to the hand-maintained class-name allowlist
         (``_SUPERVISED_STEP_TYPE_NAMES``) so behaviour is unchanged for steps
         that have not yet adopted the attribute.

    Args:
        step: A recipe step (or prepared step) instance.

    Returns:
        True if the step is supervised (needs the outcome), False otherwise.
    """
    declared = getattr(step, "is_supervised", None)
    if declared is not None:
        return bool(declared)
    return step.__class__.__name__ in _SUPERVISED_STEP_TYPE_NAMES
