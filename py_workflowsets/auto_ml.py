"""
AutoML algorithm selection for py-tidymodels.

Provides preset workflow collections for common modeling scenarios,
with automatic data analysis to suggest appropriate models and recipes.

The main entry point is :func:`auto_ml`, which analyzes the input data,
creates a WorkflowSet from the chosen preset, evaluates it via
cross-validation, and returns an :class:`AutoMLResults` with convenience
methods such as ``leaderboard()``, ``best_model()``, and ``predict()``.
"""

import re
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from py_workflowsets.workflowset import WorkflowSet, WorkflowSetResults

# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------


def _build_quick_models() -> Dict[str, Any]:
    """3-5 fast, lightweight models for a quick scan."""
    from py_parsnip.models.linear_reg import linear_reg
    from py_parsnip.models.rand_forest import rand_forest
    from py_parsnip.models.boost_tree import boost_tree

    return {
        "linear_reg": linear_reg(),
        "rand_forest": rand_forest(trees=200).set_mode("regression"),
        "xgboost": boost_tree(trees=200, tree_depth=6, learn_rate=0.1).set_engine("xgboost"),
    }


def _build_interpretable_models() -> Dict[str, Any]:
    """Models that provide coefficients or feature importance."""
    from py_parsnip.models.linear_reg import linear_reg
    from py_parsnip.models.decision_tree import decision_tree
    from py_parsnip.models.nearest_neighbor import nearest_neighbor
    from py_parsnip.models.gen_additive_mod import gen_additive_mod
    from py_parsnip.models.rand_forest import rand_forest

    return {
        "linear_reg": linear_reg(),
        "ridge": linear_reg(penalty=1.0, mixture=0.0),
        "lasso": linear_reg(penalty=1.0, mixture=1.0),
        "decision_tree": decision_tree(tree_depth=8),
        "nearest_neighbor": nearest_neighbor(neighbors=5),
        "gam": gen_additive_mod(),
    }


def _build_full_models() -> Dict[str, Any]:
    """Comprehensive set of models for thorough comparison (8-12)."""
    from py_parsnip.models.linear_reg import linear_reg
    from py_parsnip.models.decision_tree import decision_tree
    from py_parsnip.models.rand_forest import rand_forest
    from py_parsnip.models.boost_tree import boost_tree
    from py_parsnip.models.svm_rbf import svm_rbf
    from py_parsnip.models.nearest_neighbor import nearest_neighbor
    from py_parsnip.models.mlp import mlp
    from py_parsnip.models.bag_tree import bag_tree
    from py_parsnip.models.extra_trees import extra_trees
    from py_parsnip.models.pls import pls

    return {
        "linear_reg": linear_reg(),
        "elastic_net": linear_reg(penalty=1.0, mixture=0.5),
        "decision_tree": decision_tree(tree_depth=8),
        "rand_forest": rand_forest(trees=300).set_mode("regression"),
        "bag_tree": bag_tree(trees=200).set_mode("regression"),
        "extra_trees": extra_trees(trees=200).set_mode("regression"),
        "xgboost": boost_tree(trees=200, tree_depth=6, learn_rate=0.1).set_engine("xgboost"),
        "lightgbm": boost_tree(trees=200, tree_depth=6, learn_rate=0.1).set_engine("lightgbm"),
        "svm_rbf": svm_rbf(),
        "knn": nearest_neighbor(neighbors=5),
        "mlp": mlp(hidden_units=64, epochs=100),
        "pls": pls(num_comp=5),
    }


def _build_time_series_models() -> Dict[str, Any]:
    """Models suited for time series regression (5-8)."""
    from py_parsnip.models.arima_reg import arima_reg
    from py_parsnip.models.exp_smoothing import exp_smoothing
    from py_parsnip.models.prophet_reg import prophet_reg
    from py_parsnip.models.theta_reg import theta_reg
    from py_parsnip.models.naive_reg import naive_reg
    from py_parsnip.models.linear_reg import linear_reg
    from py_parsnip.models.boost_tree import boost_tree

    return {
        "arima": arima_reg(),
        "ets": exp_smoothing(),
        "prophet": prophet_reg(),
        "theta": theta_reg(),
        "naive": naive_reg(),
        "linear_reg": linear_reg(),
        "xgboost": boost_tree(trees=200, tree_depth=6, learn_rate=0.1).set_engine("xgboost"),
    }


def _build_boosting_models() -> Dict[str, Any]:
    """All gradient boosting variants (3 engines)."""
    from py_parsnip.models.boost_tree import boost_tree

    return {
        "xgboost": boost_tree(trees=300, tree_depth=6, learn_rate=0.1).set_engine("xgboost"),
        "lightgbm": boost_tree(trees=300, tree_depth=6, learn_rate=0.1).set_engine("lightgbm"),
        "catboost": boost_tree(trees=300, tree_depth=6, learn_rate=0.1).set_engine("catboost"),
    }


_PRESET_BUILDERS = {
    "quick": _build_quick_models,
    "interpretable": _build_interpretable_models,
    "full": _build_full_models,
    "time_series": _build_time_series_models,
    "boosting": _build_boosting_models,
}

VALID_PRESETS = tuple(_PRESET_BUILDERS.keys())


# ---------------------------------------------------------------------------
# Data analysis / auto-detection helpers
# ---------------------------------------------------------------------------

_DATE_NAME_PATTERN = re.compile(r"(?:^|_)(date|time|timestamp|datetime|dt)(?:$|_)", re.IGNORECASE)


def _detect_date_column(data: pd.DataFrame, outcome: str) -> Optional[str]:
    """Detect the most likely date/datetime column.

    1. First check for columns with datetime dtype.
    2. Fall back to column names matching date/time/timestamp patterns.

    Returns the column name or ``None``.
    """
    predictors = [c for c in data.columns if c != outcome]

    # 1. Datetime dtype
    dt_cols = data[predictors].select_dtypes(include="datetime").columns.tolist()
    if dt_cols:
        return dt_cols[0]

    # 2. Name heuristic
    for col in predictors:
        if _DATE_NAME_PATTERN.search(col):
            return col

    return None


def _analyze_data(
    data: pd.DataFrame,
    outcome: str,
    date_column: Optional[str],
) -> Dict[str, Any]:
    """Analyze a DataFrame and return characteristics for preset selection.

    Returns a dict with keys:
        n_rows, n_cols, n_numeric, n_categorical, n_datetime,
        has_datetime, detected_date_column, is_small, is_high_dim,
        suggested_preset
    """
    predictors = [c for c in data.columns if c != outcome]

    n_numeric = data[predictors].select_dtypes(include="number").shape[1]
    n_categorical = data[predictors].select_dtypes(include=["object", "category"]).shape[1]
    n_datetime = data[predictors].select_dtypes(include="datetime").shape[1]

    n_rows = len(data)
    n_cols = len(predictors)
    has_datetime = date_column is not None
    is_small = n_rows < 1000
    is_high_dim = n_cols > 50

    # Suggest a preset
    if has_datetime and pd.api.types.is_numeric_dtype(data[outcome]):
        suggested_preset = "time_series"
    elif is_small:
        suggested_preset = "quick"
    else:
        suggested_preset = "full"

    return {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "n_numeric": n_numeric,
        "n_categorical": n_categorical,
        "n_datetime": n_datetime,
        "has_datetime": has_datetime,
        "detected_date_column": date_column,
        "is_small": is_small,
        "is_high_dim": is_high_dim,
        "suggested_preset": suggested_preset,
    }


# ---------------------------------------------------------------------------
# Recipe builders
# ---------------------------------------------------------------------------


def _build_recipes(
    data_info: Dict[str, Any],
    preset: str,
    outcome: str,
    formula: Optional[str] = None,
) -> Dict[str, Any]:
    """Build recipe(s) appropriate for the data characteristics and preset.

    Every recipe carries ``formula`` (default ``"<outcome> ~ ."``), so a user
    formula restricts the recipe workflows as it does the formula ones. A recipe with no
    formula leaves the workflow to guess the outcome (the first numeric
    column), which models the wrong column whenever the outcome is not
    first, and lets the default selectors scale the real outcome as if it
    were a predictor.

    Returns a dict of {name: recipe} (may be empty for time_series).
    """
    from py_recipes import recipe

    if preset == "time_series":
        # Time series models mostly use raw path; no recipes needed
        return {}

    recipes = {}
    rec_formula = formula if formula is not None else f"{outcome} ~ ."

    # Minimal recipe: impute + normalize
    rec_basic = recipe(rec_formula).step_impute_median().step_normalize()
    recipes["basic"] = rec_basic

    if preset in ("full", "boosting"):
        # Dummy encoding for categoricals
        if data_info["n_categorical"] > 0:
            from py_recipes.selectors import all_nominal_predictors

            rec_dummy = (
                recipe(rec_formula)
                .step_impute_median()
                .step_normalize()
                .step_dummy(all_nominal_predictors())
            )
            recipes["dummy"] = rec_dummy

    if preset == "full" and data_info["is_high_dim"]:
        # Dimensionality reduction
        rec_pca = (
            recipe(rec_formula)
            .step_impute_median()
            .step_normalize()
            .step_pca(num_comp=min(20, data_info["n_numeric"]))
        )
        recipes["pca"] = rec_pca

    return recipes


# ---------------------------------------------------------------------------
# AutoMLResults
# ---------------------------------------------------------------------------


class AutoMLResults:
    """Results from :func:`auto_ml`.

    Wraps a :class:`WorkflowSet` together with the fitted
    :class:`WorkflowSetResults` and data characteristics detected during
    analysis.  Provides convenience methods for inspecting the leaderboard,
    extracting the best model, and generating predictions.

    Attributes:
        workflow_set: The underlying WorkflowSet.
        results: The WorkflowSetResults from cross-validation.
        preset: Name of the preset used.
        data_info: Dict of data characteristics.
    """

    def __init__(
        self,
        workflow_set: WorkflowSet,
        ws_results: WorkflowSetResults,
        preset: str,
        data_info: Dict[str, Any],
        training_data: pd.DataFrame,
        outcome: str,
        formula: str,
        metric: str,
        suggested_model_type: Optional[Dict[str, Any]] = None,
    ):
        self._workflow_set = workflow_set
        self._ws_results = ws_results
        self._preset = preset
        self._data_info = data_info
        self._training_data = training_data
        self._outcome = outcome
        self._formula = formula
        self._metric = metric
        self.suggested_model_type = suggested_model_type
        # Lazily populated
        self._best_wf_fit = None

    # -- properties ---------------------------------------------------------

    @property
    def workflow_set(self) -> WorkflowSet:
        """Return the underlying WorkflowSet."""
        return self._workflow_set

    @property
    def results(self) -> WorkflowSetResults:
        """Return the WorkflowSetResults from cross-validation."""
        return self._ws_results

    @property
    def preset(self) -> str:
        """Return the name of the preset used."""
        return self._preset

    @property
    def data_info(self) -> Dict[str, Any]:
        """Return data characteristics detected during analysis."""
        return dict(self._data_info)

    @property
    def preset_info(self) -> str:
        """Human-readable description of what was selected and why."""
        info = self._data_info
        n_wf = len(self._workflow_set)
        lines = [
            f"Preset: {self._preset}",
            f"Workflows: {n_wf}",
            f"Data: {info['n_rows']} rows, {info['n_cols']} predictors "
            f"({info['n_numeric']} numeric, {info['n_categorical']} categorical, "
            f"{info['n_datetime']} datetime)",
        ]
        if info["detected_date_column"]:
            lines.append(f"Date column: {info['detected_date_column']}")
        if info["suggested_preset"] != self._preset:
            lines.append(
                f"Note: auto-detection suggested '{info['suggested_preset']}' "
                f"but '{self._preset}' was explicitly requested."
            )
        if info["is_high_dim"]:
            lines.append("High-dimensional data detected (>50 features).")
        if info["is_small"]:
            lines.append("Small dataset detected (<1000 rows).")
        if info["has_datetime"]:
            lines.append("Datetime column(s) detected.")
        return "\n".join(lines)

    # -- convenience methods ------------------------------------------------

    def leaderboard(self, metric: Optional[str] = None, n: int = 10) -> pd.DataFrame:
        """Return a ranked DataFrame of workflow performance.

        Args:
            metric: Metric to rank by (default: the metric used during fitting).
            n: Number of top workflows to return.

        Returns:
            DataFrame with columns ``rank``, ``wflow_id``, ``model``, etc.
        """
        m = metric or self._metric
        return self._ws_results.rank_results(metric=m, n=n)

    def best_workflow(self, metric: Optional[str] = None) -> Any:
        """Return the best (unfitted) Workflow object.

        Args:
            metric: Metric to rank by (default: the metric used during fitting).
        """
        m = metric or self._metric
        lb = self._ws_results.rank_results(metric=m, n=1)
        best_id = lb["wflow_id"].iloc[0]
        return self._workflow_set.workflows[best_id]

    def best_model(self, metric: Optional[str] = None) -> Any:
        """Fit the best workflow on the full training data and return it.

        The fitted workflow is cached so subsequent calls are free.

        Args:
            metric: Metric to rank by (default: the metric used during fitting).

        Returns:
            A fitted WorkflowFit (or NestedWorkflowFit).
        """
        if self._best_wf_fit is not None:
            return self._best_wf_fit

        wf = self.best_workflow(metric=metric)
        self._best_wf_fit = wf.fit(self._training_data)
        return self._best_wf_fit

    def predict(self, new_data: pd.DataFrame, metric: Optional[str] = None) -> pd.DataFrame:
        """Generate predictions from the best model.

        Fits the best workflow on the training data (if not already fitted)
        and calls ``predict()`` on the new data.

        Args:
            new_data: DataFrame to predict on.
            metric: Metric to rank by when selecting the best model.

        Returns:
            DataFrame with predictions.
        """
        fitted = self.best_model(metric=metric)
        return fitted.predict(new_data)

    def explain(self, **kwargs) -> Any:
        """Run SHAP explanation on the best fitted model.

        Requires py_interpret to be installed.  All keyword arguments are
        forwarded to ``WorkflowFit.explain()``.

        Returns:
            SHAP explanation object, or raises ImportError if py_interpret
            is not available.
        """
        fitted = self.best_model()
        if not hasattr(fitted, "explain"):
            raise AttributeError(
                "The best fitted model does not support explain(). "
                "This may happen with time-series models."
            )
        return fitted.explain(**kwargs)

    def fit_resamples(self, resamples: Any, metrics: Any = None, **kwargs) -> WorkflowSetResults:
        """Re-run fit_resamples with different CV or metrics.

        All keyword arguments are forwarded to
        ``WorkflowSet.fit_resamples()``.
        """
        return self._workflow_set.fit_resamples(resamples=resamples, metrics=metrics, **kwargs)

    def rank_results(
        self,
        results: Optional[WorkflowSetResults] = None,
        metric: Optional[str] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """Rank workflows from a WorkflowSetResults.

        Args:
            results: A WorkflowSetResults. If ``None``, uses the results
                from the initial fit.
            metric: Metric to rank by (default: the metric used during fitting).
            **kwargs: Forwarded to ``WorkflowSetResults.rank_results()``.
        """
        r = results or self._ws_results
        m = metric or self._metric
        return r.rank_results(metric=m, **kwargs)

    # -- dunder methods -----------------------------------------------------

    def __repr__(self) -> str:
        return f"AutoMLResults(preset='{self._preset}', " f"workflows={len(self._workflow_set)})"

    def __len__(self) -> int:
        return len(self._workflow_set)


# ---------------------------------------------------------------------------
# Default metric
# ---------------------------------------------------------------------------


def _default_metric_name() -> str:
    return "rmse"


def _extract_primary_metric_name(metrics: Any) -> str:
    """Extract the first metric name from a metric_set or callable.

    Falls back to "rmse" if introspection fails.
    """
    # metric_set objects have a .metrics list attribute
    if hasattr(metrics, "metrics") and metrics.metrics:
        return metrics.metrics[0]
    # Single metric function
    if callable(metrics) and hasattr(metrics, "__name__"):
        return metrics.__name__
    return _default_metric_name()


def _default_metrics(mode: str = "regression") -> Any:
    """``metric_set(rmse, mae, r_squared)``, or ``metric_set(accuracy, roc_auc,
    log_loss)`` when ``mode == "classification"``."""
    from py_tune.tune import _default_metric_set_for_mode

    return _default_metric_set_for_mode(mode)


# Model types in the presets that fit in classification mode. ``linear_reg``
# specs are swapped for the matching ``logistic_reg`` (same penalty/mixture);
# preset models outside this set (gen_additive_mod, pls) are left out.
_CLASSIFICATION_MODEL_TYPES = frozenset(
    {
        "logistic_reg",
        "decision_tree",
        "rand_forest",
        "bag_tree",
        "extra_trees",
        "boost_tree",
        "svm_rbf",
        "nearest_neighbor",
        "mlp",
    }
)


def _models_for_mode(models: Dict[str, Any], mode: str, preset: str) -> Dict[str, Any]:
    """Set every preset model to ``mode``.

    For ``mode="classification"``, ``linear_reg`` becomes ``logistic_reg`` with
    the same ``penalty``/``mixture``, and models with no classification mode are
    dropped. The ``time_series`` preset has no classifiers and raises.
    """
    if mode != "classification":
        out = {}
        for name, spec in models.items():
            if spec.mode != mode:
                spec = spec.set_mode(mode)
            out[name] = spec
        return out

    if preset == "time_series":
        raise ValueError(
            "auto_ml(mode='classification') does not support preset='time_series' "
            "(its models are regression forecasters). Use 'quick', "
            "'interpretable', 'full' or 'boosting'."
        )
    from py_parsnip.models.logistic_reg import logistic_reg

    out = {}
    for name, spec in models.items():
        if spec.model_type == "linear_reg":
            args = dict(spec.args or {})
            spec = logistic_reg(penalty=args.get("penalty"), mixture=args.get("mixture"))
            if name == "linear_reg":
                name = "logistic_reg"
        elif spec.model_type not in _CLASSIFICATION_MODEL_TYPES:
            continue
        if spec.mode != "classification":
            spec = spec.set_mode("classification")
        out[name] = spec
    return out


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def auto_ml(
    data: pd.DataFrame,
    outcome: str,
    *,
    preset: str = "quick",
    date_column: Optional[str] = None,
    group_column: Optional[str] = None,
    cv: Any = None,
    metrics: Any = None,
    n_jobs: int = -1,
    verbose: bool = True,
    mode: str = "regression",
    formula: Optional[str] = None,
    suppress_warnings: bool = False,
    model_type: Optional[str] = None,
    seed: Optional[int] = 42,
) -> "AutoMLResults":
    """Create, evaluate, and rank a set of workflows automatically.

    Analyzes the input data, selects appropriate models and recipes for
    the chosen *preset*, builds a :class:`WorkflowSet`, runs
    cross-validated evaluation, and returns an :class:`AutoMLResults`
    with leaderboard, best-model extraction, and prediction helpers.

    Args:
        data: Input DataFrame.
        outcome: Name of the outcome (target) column.
        preset: One of ``"quick"``, ``"interpretable"``, ``"full"``,
            ``"time_series"``, or ``"boosting"``.
        date_column: Name of the datetime column.  Auto-detected if
            ``None`` (looks for datetime dtype or name patterns such as
            ``date``, ``time``, ``timestamp``).
        group_column: Name of a grouping column for nested modeling
            (not yet wired to ``fit_nested``; reserved for future use).
        cv: A resampling object (e.g. ``vfold_cv``, ``time_series_cv``).
            If ``None``, one is created automatically
            (``vfold_cv(v=5, seed=seed)``, or ``time_series_cv`` for
            time-series presets).
        metrics: A ``metric_set`` for evaluation.  Default:
            ``metric_set(rmse, mae, r_squared)``, or
            ``metric_set(accuracy, roc_auc, log_loss)`` when
            ``mode="classification"``.
        n_jobs: Number of parallel jobs (``-1`` = all cores).
        verbose: Print progress messages.
        mode: Model mode (default ``"regression"``).  With
            ``"classification"`` the preset's ``linear_reg`` models become
            ``logistic_reg`` (same penalty/mixture), models with no
            classification mode (``gen_additive_mod``, ``pls``) are left out,
            and ``preset="time_series"`` raises ``ValueError``.
        formula: Explicit formula (e.g. ``"y ~ x1 + x2"``).  If ``None``,
            ``"<outcome> ~ ."`` is generated.
        suppress_warnings: Suppress fitting warnings.
        model_type: ``None`` leaves model choice to ``preset`` and ``mode``.
            ``"auto"`` records :func:`suggest_model_type` on the result
            (``suggested_model_type``) without changing the fitted preset.
        seed: Seed for the fold assignment of the automatic ``vfold_cv``
            (default ``42``, so two identical calls give the same
            leaderboard).  ``None`` draws new folds on every call.  Ignored
            when ``cv`` is passed, and by the automatic ``time_series_cv``,
            which has no random component.  It does not seed the models.

    Returns:
        :class:`AutoMLResults` with ``.leaderboard()``,
        ``.best_model()``, ``.predict()``, ``.explain()`` methods.

    Raises:
        ValueError: If *outcome* not in *data*, or *preset* is invalid.

    Examples:
        >>> import pandas as pd, numpy as np
        >>> data = pd.DataFrame({
        ...     "x1": np.random.randn(200),
        ...     "x2": np.random.randn(200),
        ...     "y": np.random.randn(200),
        ... })
        >>> result = auto_ml(data, outcome="y", preset="quick")
        >>> result.leaderboard()
        >>> preds = result.predict(data)
    """
    # --- validation --------------------------------------------------------
    if outcome not in data.columns:
        raise ValueError(
            f"Outcome column '{outcome}' not found in data. "
            f"Available columns: {list(data.columns)}"
        )

    if preset not in VALID_PRESETS:
        raise ValueError(f"Invalid preset '{preset}'. Must be one of {VALID_PRESETS}.")

    suggested_model_type = None
    if model_type == "auto":
        from py_recipes.selection.model_type import suggest_model_type

        suggested_model_type = suggest_model_type(data, outcome)
    elif model_type is not None:
        from py_recipes.selection.model_type import known_model_types

        if model_type not in known_model_types():
            raise ValueError(
                "model_type must be 'auto' or one of {0}, got {1!r}".format(
                    ", ".join(known_model_types()), model_type
                )
            )
        suggested_model_type = {"model_type": model_type, "evidence": {"rule": "caller"}}

    # --- auto-detect date column -------------------------------------------
    if date_column is None:
        date_column = _detect_date_column(data, outcome)

    # --- coerce date column to datetime if needed --------------------------
    if date_column is not None and not pd.api.types.is_datetime64_any_dtype(data[date_column]):
        try:
            data = data.copy()
            data[date_column] = pd.to_datetime(data[date_column])
        except (ValueError, TypeError):
            # If conversion fails, treat as non-date column
            if verbose:
                print(f"auto_ml: Could not parse '{date_column}' as datetime, ignoring.")
            date_column = None

    # --- analyse data ------------------------------------------------------
    data_info = _analyze_data(data, outcome, date_column)

    # --- build formula -----------------------------------------------------
    if formula is None:
        formula = f"{outcome} ~ ."

    # --- build models ------------------------------------------------------
    models = _PRESET_BUILDERS[preset]()

    model_dict = _models_for_mode(models, mode, preset)

    # --- build recipes / formulas ------------------------------------------
    recipe_dict = _build_recipes(data_info, preset, outcome, formula)

    formulas_list = [formula]
    recipes_arg = recipe_dict if recipe_dict else None

    wf_set = WorkflowSet.from_cross(
        formulas=formulas_list,
        recipes=recipes_arg,
        models=model_dict,
    )

    # --- build CV if not provided ------------------------------------------
    if cv is None:
        cv = _auto_cv(data, date_column, preset, seed)

    # --- build metrics if not provided -------------------------------------
    if metrics is None:
        metrics = _default_metrics(mode)

    # --- fit resamples -----------------------------------------------------
    if verbose:
        print(
            f"auto_ml: preset='{preset}', "
            f"{len(wf_set)} workflows, "
            f"{data_info['n_rows']} rows"
        )

    ws_results = wf_set.fit_resamples(
        resamples=cv,
        metrics=metrics,
        n_jobs=n_jobs,
        verbose=verbose,
        suppress_warnings=suppress_warnings,
    )

    # Derive the primary metric name from the actual metrics used.
    # metric_set objects expose their metric functions; extract the first name.
    primary_metric = _extract_primary_metric_name(metrics)

    return AutoMLResults(
        workflow_set=wf_set,
        ws_results=ws_results,
        preset=preset,
        data_info=data_info,
        training_data=data,
        outcome=outcome,
        formula=formula,
        metric=primary_metric,
        suggested_model_type=suggested_model_type,
    )


# ---------------------------------------------------------------------------
# Auto-CV helper
# ---------------------------------------------------------------------------


def _auto_cv(
    data: pd.DataFrame,
    date_column: Optional[str],
    preset: str,
    seed: Optional[int] = None,
) -> Any:
    """Create an appropriate CV object automatically.

    ``seed`` fixes the fold assignment of the ``vfold_cv`` branch.
    """
    if preset == "time_series" and date_column is not None:
        from py_rsample import time_series_cv

        n = len(data)
        initial = max(int(n * 0.6), 10)
        assess = max(int(n * 0.1), 5)
        return time_series_cv(
            data,
            date_column=date_column,
            initial=initial,
            assess=assess,
            cumulative=True,
            slice_limit=5,
        )
    else:
        from py_rsample import vfold_cv

        return vfold_cv(data, v=5, seed=seed)
