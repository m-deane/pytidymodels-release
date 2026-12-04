"""
Metric Registry and Normalization

Provides unified metric naming with alias support for the react-dashboard.
Maps frontend metric names to py_yardstick metric functions.
"""

from typing import Dict, List, Callable, Optional
from py_yardstick import (
    metric_set, rmse, mse, mae, mape, smape, r_squared,
    adjusted_r_squared, rse, mase, mda, rsq_trad, durbin_watson,
    crps, pinball_loss,
    interval_coverage, winkler_score,
    accuracy, precision, recall, f_meas, roc_auc,
    specificity, bal_accuracy, mcc, log_loss, brier_score,
    ljung_box, shapiro_wilk, adf_test, runs_test,
    gini,
    rmsse, wape,
    aic, bic, hqic,
)


# ============================================================================
# Metric Metadata
# ============================================================================

class MetricInfo:
    """Information about a metric including aliases and metadata."""

    def __init__(
        self,
        canonical_name: str,
        metric_fn: Callable,
        aliases: List[str],
        description: str,
        minimize: bool = True,
        category: str = "regression",
        rankable: bool = True,
    ):
        self.canonical_name = canonical_name
        self.metric_fn = metric_fn
        self.aliases = aliases
        self.description = description
        self.minimize = minimize  # True if lower is better
        self.category = category
        # False for diagnostic tests (a statistic + p-value, not a score):
        # still computed and displayed, never used to rank or pick a best model.
        self.rankable = rankable

    def to_dict(self) -> dict:
        """Convert to dictionary for API responses."""
        return {
            "name": self.canonical_name,
            "aliases": self.aliases,
            "description": self.description,
            "minimize": self.minimize,
            "category": self.category,
            "rankable": self.rankable,
        }


# ============================================================================
# Metric Registry
# ============================================================================

# Define all available metrics with their aliases and metadata
METRIC_REGISTRY: Dict[str, MetricInfo] = {
    "rmse": MetricInfo(
        canonical_name="rmse",
        metric_fn=rmse,
        aliases=["rmse", "RMSE", "root_mean_squared_error"],
        description="Root Mean Squared Error",
        minimize=True,
        category="regression"
    ),
    "mse": MetricInfo(
        canonical_name="mse",
        metric_fn=mse,
        aliases=["mse", "MSE", "mean_squared_error"],
        description="Mean Squared Error",
        minimize=True,
        category="regression"
    ),
    "gini": MetricInfo(
        canonical_name="gini",
        metric_fn=gini,
        aliases=["gini", "Gini", "normalized_gini"],
        description="Normalized Gini coefficient (ranking quality of predictions)",
        minimize=False,
        category="regression"
    ),
    "mae": MetricInfo(
        canonical_name="mae",
        metric_fn=mae,
        aliases=["mae", "MAE", "mean_absolute_error"],
        description="Mean Absolute Error",
        minimize=True,
        category="regression"
    ),
    "mape": MetricInfo(
        canonical_name="mape",
        metric_fn=mape,
        aliases=["mape", "MAPE", "mean_absolute_percentage_error"],
        description="Mean Absolute Percentage Error",
        minimize=True,
        category="regression"
    ),
    "smape": MetricInfo(
        canonical_name="smape",
        metric_fn=smape,
        aliases=["smape", "SMAPE", "symmetric_mape"],
        description="Symmetric Mean Absolute Percentage Error",
        minimize=True,
        category="regression"
    ),
    "r_squared": MetricInfo(
        canonical_name="r_squared",
        metric_fn=r_squared,
        aliases=["r_squared", "rsq", "r2", "R2", "R²", "r_sq", "rsquared"],
        description="Coefficient of Determination (R²)",
        minimize=False,  # Higher is better
        category="regression"
    ),
    "mda": MetricInfo(
        canonical_name="mda",
        metric_fn=mda,
        aliases=["mda", "MDA", "mean_directional_accuracy"],
        description="Mean Directional Accuracy",
        minimize=False,  # Higher is better
        category="time_series"
    ),
    "adjusted_r_squared": MetricInfo(
        canonical_name="adjusted_r_squared",
        metric_fn=adjusted_r_squared,
        aliases=["adjusted_r_squared", "rsq_adj", "adj_r_squared", "adj_rsq", "adj_r2", "adjusted_r2"],
        description="Adjusted R-squared (penalizes model complexity)",
        minimize=False,
        category="regression"
    ),
    "rse": MetricInfo(
        canonical_name="rse",
        metric_fn=rse,
        aliases=["rse", "RSE", "relative_squared_error"],
        description="Relative Squared Error",
        minimize=True,
        category="regression"
    ),
    "mase": MetricInfo(
        canonical_name="mase",
        metric_fn=mase,
        aliases=["mase", "MASE", "mean_absolute_scaled_error"],
        description="Mean Absolute Scaled Error",
        minimize=True,
        category="time_series"
    ),
    "rsq_trad": MetricInfo(
        canonical_name="rsq_trad",
        metric_fn=rsq_trad,
        aliases=["rsq_trad", "r_squared_traditional", "r2_traditional"],
        description="Traditional R-squared (1 - SS_res/SS_tot with mean of training)",
        minimize=False,
        category="regression"
    ),
    "durbin_watson": MetricInfo(
        canonical_name="durbin_watson",
        metric_fn=durbin_watson,
        aliases=["durbin_watson", "dw", "DW", "durbin_watson_test"],
        description="Durbin-Watson statistic for autocorrelation in residuals",
        minimize=False,
        category="diagnostic"
    ),
    "crps": MetricInfo(
        canonical_name="crps",
        metric_fn=crps,
        aliases=["crps", "CRPS", "continuous_ranked_probability_score"],
        description="Continuous Ranked Probability Score (probabilistic forecast quality)",
        minimize=True,
        category="probabilistic"
    ),
    "pinball_loss": MetricInfo(
        canonical_name="pinball_loss",
        metric_fn=pinball_loss,
        aliases=["pinball_loss", "pinball", "quantile_loss"],
        description="Pinball Loss (quantile regression evaluation)",
        minimize=True,
        category="probabilistic"
    ),
    "interval_coverage": MetricInfo(
        canonical_name="interval_coverage",
        metric_fn=interval_coverage,
        aliases=["interval_coverage", "coverage", "picp"],
        description="Empirical prediction-interval coverage (higher is better; needs a model with pred_int)",
        minimize=False,
        category="probabilistic"
    ),
    "winkler_score": MetricInfo(
        canonical_name="winkler_score",
        metric_fn=winkler_score,
        aliases=["winkler_score", "winkler", "interval_score"],
        description="Winkler interval score (lower is better; needs a model with pred_int)",
        minimize=True,
        category="probabilistic"
    ),
    # Information Criteria
    "aic": MetricInfo(
        canonical_name="aic",
        metric_fn=aic,
        aliases=["aic", "AIC", "akaike_information_criterion"],
        description="Akaike Information Criterion (lower is better)",
        minimize=True,
        category="information_criteria"
    ),
    "bic": MetricInfo(
        canonical_name="bic",
        metric_fn=bic,
        aliases=["bic", "BIC", "bayesian_information_criterion"],
        description="Bayesian Information Criterion (lower is better)",
        minimize=True,
        category="information_criteria"
    ),
    "hqic": MetricInfo(
        canonical_name="hqic",
        metric_fn=hqic,
        aliases=["hqic", "HQIC", "hannan_quinn_information_criterion"],
        description="Hannan-Quinn Information Criterion (lower is better)",
        minimize=True,
        category="information_criteria"
    ),
    # Classification Metrics
    "accuracy": MetricInfo(
        canonical_name="accuracy",
        metric_fn=accuracy,
        aliases=["accuracy", "acc", "Accuracy"],
        description="Proportion of correct predictions",
        minimize=False,
        category="classification"
    ),
    "precision": MetricInfo(
        canonical_name="precision",
        metric_fn=precision,
        aliases=["precision", "Precision", "ppv", "positive_predictive_value"],
        description="Positive Predictive Value (precision)",
        minimize=False,
        category="classification"
    ),
    "recall": MetricInfo(
        canonical_name="recall",
        metric_fn=recall,
        aliases=["recall", "Recall", "sensitivity", "tpr", "true_positive_rate"],
        description="True Positive Rate (recall/sensitivity)",
        minimize=False,
        category="classification"
    ),
    "f_meas": MetricInfo(
        canonical_name="f_meas",
        metric_fn=f_meas,
        aliases=["f_meas", "f1", "F1", "f1_score", "f_measure"],
        description="F1 Score (harmonic mean of precision and recall)",
        minimize=False,
        category="classification"
    ),
    "roc_auc": MetricInfo(
        canonical_name="roc_auc",
        metric_fn=roc_auc,
        aliases=["roc_auc", "auc", "AUC", "auroc", "AUROC", "auc_roc"],
        description="Area Under the ROC Curve",
        minimize=False,
        category="classification"
    ),
    "specificity": MetricInfo(
        canonical_name="specificity",
        metric_fn=specificity,
        aliases=["specificity", "Specificity", "tnr", "true_negative_rate"],
        description="True Negative Rate (specificity)",
        minimize=False,
        category="classification"
    ),
    "bal_accuracy": MetricInfo(
        canonical_name="bal_accuracy",
        metric_fn=bal_accuracy,
        aliases=["bal_accuracy", "balanced_accuracy", "balanced_acc"],
        description="Balanced Accuracy (mean of sensitivity and specificity)",
        minimize=False,
        category="classification"
    ),
    "mcc": MetricInfo(
        canonical_name="mcc",
        metric_fn=mcc,
        aliases=["mcc", "MCC", "matthews_correlation_coefficient"],
        description="Matthews Correlation Coefficient",
        minimize=False,
        category="classification"
    ),
    "log_loss": MetricInfo(
        canonical_name="log_loss",
        metric_fn=log_loss,
        aliases=["log_loss", "logloss", "cross_entropy"],
        description="Logarithmic Loss (cross-entropy)",
        minimize=True,
        category="classification"
    ),
    "brier_score": MetricInfo(
        canonical_name="brier_score",
        metric_fn=brier_score,
        aliases=["brier_score", "brier", "Brier"],
        description="Brier Score (mean squared error of probability predictions)",
        minimize=True,
        category="classification"
    ),
    # Diagnostic Tests
    "ljung_box": MetricInfo(
        canonical_name="ljung_box",
        metric_fn=ljung_box,
        aliases=["ljung_box", "ljung_box_test", "lb_test"],
        description="Ljung-Box test for residual autocorrelation",
        minimize=False,
        category="diagnostic",
        rankable=False,
    ),
    "runs_test": MetricInfo(
        canonical_name="runs_test",
        metric_fn=runs_test,
        aliases=["runs_test", "wald_wolfowitz", "runs"],
        description="Wald-Wolfowitz runs test for randomness of residual signs",
        minimize=False,
        category="diagnostic",
        rankable=False,
    ),
    "shapiro_wilk": MetricInfo(
        canonical_name="shapiro_wilk",
        metric_fn=shapiro_wilk,
        aliases=["shapiro_wilk", "shapiro", "shapiro_wilk_test"],
        description="Shapiro-Wilk test for normality of residuals",
        minimize=False,
        category="diagnostic",
        rankable=False,
    ),
    "adf_test": MetricInfo(
        canonical_name="adf_test",
        metric_fn=adf_test,
        aliases=["adf_test", "adf", "augmented_dickey_fuller"],
        description="Augmented Dickey-Fuller test for stationarity",
        minimize=True,
        category="diagnostic",
        rankable=False,
    ),
    # Additional Regression Metrics
    "rmsse": MetricInfo(
        canonical_name="rmsse",
        metric_fn=rmsse,
        aliases=["rmsse", "RMSSE", "root_mean_squared_scaled_error"],
        description="Root Mean Squared Scaled Error (M5 competition metric)",
        minimize=True,
        category="time_series"
    ),
    "wape": MetricInfo(
        canonical_name="wape",
        metric_fn=wape,
        aliases=["wape", "WAPE", "weighted_absolute_percentage_error"],
        description="Weighted Absolute Percentage Error",
        minimize=True,
        category="regression"
    ),
}

# Create reverse lookup: alias -> canonical name
ALIAS_TO_CANONICAL: Dict[str, str] = {}
for canonical, info in METRIC_REGISTRY.items():
    for alias in info.aliases:
        ALIAS_TO_CANONICAL[alias.lower()] = canonical


# ============================================================================
# Public API
# ============================================================================

def normalize_metric_name(name: str) -> Optional[str]:
    """
    Normalize a metric name to its canonical form.

    Args:
        name: Metric name or alias (case-insensitive)

    Returns:
        Canonical metric name, or None if not found

    Examples:
        >>> normalize_metric_name("rsq")
        'r_squared'
        >>> normalize_metric_name("R2")
        'r_squared'
        >>> normalize_metric_name("RMSE")
        'rmse'
    """
    return ALIAS_TO_CANONICAL.get(name.lower())


def get_metric_function(name: str) -> Optional[Callable]:
    """
    Get the metric function for a given name or alias.

    Args:
        name: Metric name or alias (case-insensitive)

    Returns:
        Metric function, or None if not found

    Examples:
        >>> fn = get_metric_function("rsq")
        >>> fn.__name__
        'r_squared'
    """
    canonical = normalize_metric_name(name)
    if canonical and canonical in METRIC_REGISTRY:
        return METRIC_REGISTRY[canonical].metric_fn
    return None


def get_metric_info(name: str) -> Optional[MetricInfo]:
    """
    Get full metadata for a metric.

    Args:
        name: Metric name or alias (case-insensitive)

    Returns:
        MetricInfo object, or None if not found
    """
    canonical = normalize_metric_name(name)
    if canonical:
        return METRIC_REGISTRY.get(canonical)
    return None


def get_all_metrics() -> List[dict]:
    """
    Get list of all available metrics with their metadata.

    Returns:
        List of metric dictionaries suitable for API responses
    """
    return [info.to_dict() for info in METRIC_REGISTRY.values()]


def is_rankable_metric(name: str) -> bool:
    """True unless ``name`` resolves to a metric flagged ``rankable=False``.

    Diagnostic tests (ljung_box, runs_test, shapiro_wilk, adf_test) report a
    test statistic and a p-value, not a score, so they must not rank models or
    pick a best one. Unknown names return True (other checks reject them).
    """
    info = get_metric_info(name)
    return True if info is None else bool(info.rankable)


def validate_metrics(metric_names: List[str]) -> tuple[List[str], List[str]]:
    """
    Validate a list of metric names and return canonical names and errors.

    Args:
        metric_names: List of metric names or aliases

    Returns:
        Tuple of (canonical_names, errors)
        - canonical_names: List of valid canonical metric names
        - errors: List of error messages for invalid metrics

    Examples:
        >>> validate_metrics(["rmse", "rsq", "invalid"])
        (['rmse', 'r_squared'], ['Invalid metric: invalid'])
    """
    canonical_names = []
    errors = []

    for name in metric_names:
        canonical = normalize_metric_name(name)
        if canonical:
            canonical_names.append(canonical)
        else:
            errors.append(f"Invalid metric: {name}")

    return canonical_names, errors


def create_metric_set_from_names(
    metric_names: List[str], has_train_series: bool = False
) -> Optional[Callable]:
    """
    Create a metric_set from a list of metric names/aliases.

    Scale-free time-series metrics (mase, rmsse) require the fold's
    training-outcome series to compute their naive scaling factor. When the
    caller has no training series to supply (``has_train_series=False``, the
    default for the dashboard evaluate path), these metrics are filtered out
    with a clear warning rather than included — otherwise every fold would crash
    and the metrics frame would come back empty.

    Args:
        metric_names: List of metric names or aliases
        has_train_series: True if the caller will thread a training-outcome
            series into the metric set (e.g. ``metrics(truth, estimate,
            train=...)``). When False, train-requiring metrics are dropped.

    Returns:
        metric_set function, or None if any metrics are invalid or every
        requested metric was filtered out as train-requiring.

    Examples:
        >>> metrics = create_metric_set_from_names(["rmse", "rsq"])
        >>> # Can now call: metrics(truth, estimate)
    """
    import warnings

    metric_fns = []
    skipped_train_required = []

    for name in metric_names:
        fn = get_metric_function(name)
        if fn is None:
            return None
        if not has_train_series and getattr(fn, "requires_train", False):
            # No training series available — this metric would crash every fold.
            skipped_train_required.append(getattr(fn, "__name__", name))
            continue
        metric_fns.append(fn)

    if skipped_train_required:
        warnings.warn(
            "Metric(s) "
            + ", ".join(sorted(set(skipped_train_required)))
            + " require a training series and were skipped because none is "
            "available for this evaluation. Provide a training outcome series "
            "to enable them.",
            RuntimeWarning,
            stacklevel=2,
        )

    if not metric_fns:
        return None

    return metric_set(*metric_fns)


def get_valid_metric_names() -> List[str]:
    """
    Get list of all valid canonical metric names.

    Returns:
        List of canonical metric names
    """
    return list(METRIC_REGISTRY.keys())


def get_all_aliases() -> List[str]:
    """
    Get list of all valid metric aliases (including canonical names).

    Returns:
        List of all valid metric name aliases
    """
    return list(ALIAS_TO_CANONICAL.keys())
