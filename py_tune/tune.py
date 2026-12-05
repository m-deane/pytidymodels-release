"""
Hyperparameter tuning for py-tidymodels

Provides tidymodels-style hyperparameter optimization with grid search and
cross-validation evaluation.
"""

from pathlib import Path
from typing import Optional, Union, Dict, Any, List
from dataclasses import dataclass, field
import warnings
import builtins
import pandas as pd
import numpy as np
import itertools

from py_parsnip.utils.time_series_utils import _unwrap_q_term

from .parallel_utils import (
    validate_n_jobs,
    check_windows_compatibility,
    format_parallel_info,
    parallel_map,
)
from .racing import _is_maximize_metric
from .resample_weights import extract_resample_weights, summarize_config_metrics

# Sentinel for the ``maximize`` argument of show_best/select_best/
# select_by_one_std_err. When a caller does not pass ``maximize`` explicitly,
# the direction is inferred from the metric name (F-089): minimize for
# error-style metrics (rmse, mae, mape, ...) and maximize for skill-style
# metrics (r2/r_squared, accuracy, roc_auc, ...). Passing an explicit
# ``maximize=True``/``maximize=False`` always overrides the inference.
_INFER = object()


def _resolve_maximize(metric: str, maximize) -> bool:
    """Resolve the optimization direction for a ranking call.

    An explicit boolean ``maximize`` is honoured unchanged. If it is the
    ``_INFER`` sentinel, the direction comes from
    :func:`py_tune.racing._is_maximize_metric`, which delegates to
    ``py_yardstick.directions.resolve_metric_direction``.
    """
    if maximize is not _INFER:
        return bool(maximize)
    return _is_maximize_metric(metric)


# ============================================================================
# Integer Parameter Names (used by grid_regular, grid_random, sim_anneal, bayes)
# ============================================================================

INT_PARAMS = {
    # Tree-based & ensemble
    "trees",
    "tree_depth",
    "min_n",
    "stop_iter",
    "mtry",
    "neighbors",
    "n_estimators",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf",
    "n_neighbors",
    # Neural / MLP
    "epochs",
    "hidden_units",
    "num_hidden_layers",
    "d_hidden",
    "batch_size",
    # ARIMA / SARIMA orders
    "non_seasonal_ar",
    "non_seasonal_differences",
    "non_seasonal_ma",
    "seasonal_ar",
    "seasonal_differences",
    "seasonal_ma",
    # Time series general
    "seasonal_period",
    "seasonal_period_1",
    "seasonal_period_2",
    "seasonal_period_3",
    "seasonal_periods",
    "n_changepoints",
    "window_size",
    "n_lags",
    "lags",
    "differentiation",
    "min_periods",
    # STL LOESS degrees (0 or 1)
    "trend_deg",
    "seasonal_deg",
    "low_pass_deg",
    # Other models
    "max_rules",
    "num_comp",
    "num_terms",
    "prod_degree",
    "degree",
    "n_splines",
    # Bayesian
    "chains",
    "draws",
}


# ============================================================================
# Default parameter ranges — used by tune_random auto-discovery (NB-F3)
# ============================================================================
# Conservative, tidymodels-inspired defaults. Callers should pass explicit
# `param_info` for production tuning; these exist only so the no-arg call
# `tune_random(wf, cv, size=N)` (back-compat path) has a sensible grid.
_DEFAULT_PARAM_RANGES = {
    # Regularisation / penalties
    "penalty": {"range": (1e-10, 1.0), "trans": "log"},
    "mixture": {"range": (0.0, 1.0)},
    # Tree / ensemble
    "trees": {"range": (50, 1000), "type": "int"},
    "tree_depth": {"range": (2, 15), "type": "int"},
    "min_n": {"range": (2, 40), "type": "int"},
    "learn_rate": {"range": (1e-3, 0.3), "trans": "log"},
    "stop_iter": {"range": (3, 50), "type": "int"},
    "loss_reduction": {"range": (0.0, 10.0)},
    "sample_size": {"range": (0.3, 1.0)},
    "mtry": {"range": (1, 20), "type": "int"},
    # kNN / SVM
    "neighbors": {"range": (1, 30), "type": "int"},
    "cost": {"range": (1e-3, 32.0), "trans": "log"},
    "rbf_sigma": {"range": (1e-5, 1.0), "trans": "log"},
    "degree": {"range": (1, 5), "type": "int"},
    # MLP
    "hidden_units": {"range": (2, 64), "type": "int"},
    "epochs": {"range": (50, 500), "type": "int"},
    "dropout": {"range": (0.0, 0.5)},
    # ARIMA orders
    "non_seasonal_ar": {"range": (0, 5), "type": "int"},
    "non_seasonal_ma": {"range": (0, 5), "type": "int"},
    "non_seasonal_differences": {"range": (0, 2), "type": "int"},
    "seasonal_ar": {"range": (0, 2), "type": "int"},
    "seasonal_ma": {"range": (0, 2), "type": "int"},
    "seasonal_differences": {"range": (0, 1), "type": "int"},
}

# Recipe-step fields marked with tune(). Keys written onto the workflow are
# ``recipe_{step_index}_{field}`` so they do not collide with model args.
_RECIPE_PARAM_RANGES = {
    "num_comp": {"range": (1, 5), "type": "int"},
    "n_components": {"range": (1, 5), "type": "int"},
    "threshold": {"range": (0.5, 0.99)},
    "window": {"range": (3, 30), "type": "int"},
    "span": {"range": (2, 30), "type": "int"},
    "d": {"range": (0.1, 0.9)},
    "n_neighbors": {"range": (2, 30), "type": "int"},
    "neighbors": {"range": (1, 30), "type": "int"},
    "min_dist": {"range": (0.0, 0.9)},
    "prior_count": {"range": (1.0, 50.0)},
    "alpha": {"range": (1e-3, 10.0), "trans": "log"},
    "prop_terms": {"range": (0.1, 1.0)},
    "top_n": {"range": (1, 20), "type": "int"},
    "top_p": {"range": (0.1, 1.0)},
}


def _recipe_steps(workflow):
    """Return the recipe step list, or an empty list when there is no recipe."""
    preprocessor = getattr(workflow, "preprocessor", None)
    steps = getattr(preprocessor, "steps", None)
    if isinstance(steps, (list, tuple)):
        return list(steps)
    return []


def _step_field_items(step):
    """Yield ``(field_name, value)`` for a dataclass recipe step."""
    fields = getattr(step, "__dataclass_fields__", None)
    if not fields:
        return []
    return [(name, getattr(step, name)) for name in fields]


def _split_recipe_param_key(key):
    """Parse ``recipe_{index}_{attr}`` into ``(index, attr)``, or None."""
    if not isinstance(key, str) or not key.startswith("recipe_"):
        return None
    rest = key[len("recipe_") :]
    idx_str, sep, attr = rest.partition("_")
    if sep != "_" or not idx_str.isdigit() or not attr:
        return None
    return int(idx_str), attr


def _param_is_int(param_name, param_type) -> bool:
    """True when a grid value must be an integer.

    ``recipe_1_num_comp`` is not itself in ``INT_PARAMS``, but the field
    ``num_comp`` is. sklearn PCA rejects ``n_components=1.0``.
    """
    if param_type == "int" or param_name in INT_PARAMS:
        return True
    parsed = _split_recipe_param_key(param_name)
    return parsed is not None and parsed[1] in INT_PARAMS


def _coerce_integral(value):
    """Cast an integral float or numpy integer to ``int``. Leave other values."""
    if isinstance(value, (bool, np.bool_)):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return int(value)
    return value


def _lhs_outcome(formula):
    """Outcome column from a formula, unwrapping a single ``Q()`` term."""
    if not isinstance(formula, str) or "~" not in formula:
        return None
    outcome = formula.split("~", 1)[0].strip()
    if not outcome:
        return None
    return _unwrap_q_term(outcome)


def _outcome_from_blueprint(blueprint):
    if blueprint is None:
        return None
    if isinstance(blueprint, dict):
        outcome = blueprint.get("outcome_name") or blueprint.get("y_name")
        if outcome is None:
            outcome = _lhs_outcome(str(blueprint.get("formula", "")))
        return _unwrap_q_term(outcome) if isinstance(outcome, str) else outcome
    if getattr(blueprint, "outcome_name", None):
        return _unwrap_q_term(str(blueprint.outcome_name))
    roles = getattr(blueprint, "roles", None)
    if isinstance(roles, dict) and roles.get("outcome"):
        name = roles["outcome"][0]
        return _unwrap_q_term(name) if isinstance(name, str) else name
    return None


def _fold_outcome(workflow, wf_fit):
    """Outcome column used to score one tune fold.

    A recipe with no formula gets its outcome from the formula ``Workflow.fit``
    built after baking. That name is also unwrapped when it is ``Q("col")``.
    """
    preprocessor = getattr(workflow, "preprocessor", None)
    if isinstance(preprocessor, str):
        return _lhs_outcome(preprocessor)
    if preprocessor is not None:
        recipe_formula = getattr(preprocessor, "formula", None)
        if isinstance(recipe_formula, str) and "~" in recipe_formula:
            return _lhs_outcome(recipe_formula)
        fitted = _lhs_outcome(getattr(wf_fit, "formula", None))
        if fitted is not None:
            return fitted
    blueprint = getattr(getattr(wf_fit, "fit", None), "blueprint", None)
    return _outcome_from_blueprint(blueprint)


def _discover_tunables_from_workflow(workflow) -> Dict[str, Dict[str, Any]]:
    """Scan model args and recipe-step fields for ``tune()`` markers.

    Recipe tunables are returned under ``recipe_{index}_{field}`` and use
    ``_RECIPE_PARAM_RANGES`` (falling back to the model range table).

    Raises
    ------
    ValueError
        If no tunable parameters with a known default range are found.
    """
    spec = getattr(workflow, "spec", None) or getattr(workflow, "_model_spec", None)
    if spec is None or not hasattr(spec, "args"):
        raise ValueError(
            "Cannot auto-discover tunables: workflow has no model spec. "
            "Pass `param_info=` explicitly."
        )

    discovered: Dict[str, Dict[str, Any]] = {}
    unknown_names: list = []
    for name, value in spec.args.items():
        if isinstance(value, TuneParameter):
            default_spec = _DEFAULT_PARAM_RANGES.get(name)
            if default_spec is None:
                unknown_names.append(name)
            else:
                # Copy to avoid caller mutations bleeding into the module-level dict
                discovered[name] = dict(default_spec)

    for index, step in enumerate(_recipe_steps(workflow)):
        for name, value in _step_field_items(step):
            if not isinstance(value, TuneParameter):
                continue
            key = "recipe_{0}_{1}".format(index, name)
            default_spec = _RECIPE_PARAM_RANGES.get(name)
            if default_spec is None:
                default_spec = _DEFAULT_PARAM_RANGES.get(name)
            if default_spec is None:
                unknown_names.append(key)
            else:
                discovered[key] = dict(default_spec)

    if not discovered:
        if unknown_names:
            raise ValueError(
                "tune_random() could not auto-discover parameter ranges for "
                f"tunables: {unknown_names}. Pass `param_info=` explicitly with "
                "a `range` for each parameter, e.g. "
                "{'" + unknown_names[0] + "': {'range': (lo, hi)}}."
            )
        raise ValueError(
            "tune_random() found no tunable parameters on the workflow. "
            "Mark model parameters with `tune()` (e.g. `linear_reg(penalty=tune())`) "
            "or recipe-step fields (e.g. `recipe().step_pca(num_comp=tune())`) "
            "OR pass `param_info=` explicitly."
        )

    if unknown_names:
        warnings.warn(
            f"tune_random() auto-discovered ranges for {list(discovered)} but "
            f"has no default range for {unknown_names}; pass `param_info=` "
            "explicitly to tune those parameters.",
            UserWarning,
            stacklevel=3,
        )

    return discovered


# ============================================================================
# Parameter Marker
# ============================================================================


class TuneParameter:
    """
    Marker for parameters to be tuned.

    Use tune() to mark model or recipe parameters for hyperparameter optimization.

    Examples:
        >>> from py_parsnip import linear_reg
        >>> from py_tune import tune
        >>>
        >>> # Mark penalty parameter for tuning
        >>> spec = linear_reg(penalty=tune())
    """

    def __init__(self, id: Optional[str] = None):
        # Use builtins.id() since the parameter name 'id' shadows the builtin.
        # (Avoid __builtins__, which is a dict in __main__ but a module when
        # imported — the subscript form is non-portable.)
        if id is None:
            self.id = f"tune_{builtins.id(self)}"
        else:
            self.id = id

    def __repr__(self):
        return f"tune(id='{self.id}')"


def tune(id: Optional[str] = None) -> TuneParameter:
    """
    Mark a parameter for tuning.

    Args:
        id: Optional identifier for the parameter

    Returns:
        TuneParameter marker object

    Examples:
        >>> spec = linear_reg(penalty=tune(), mixture=tune())
    """
    return TuneParameter(id=id)


# ============================================================================
# Parameter Grid Generation
# ============================================================================


def grid_regular(param_info: Dict[str, Dict[str, Any]], levels: int = 3) -> pd.DataFrame:
    """
    Create a regular grid of parameter values.

    Args:
        param_info: Dictionary mapping parameter names to their specifications
                   Each spec should have 'range' or 'values' key
                   Optionally include 'type': 'int' to convert to integers
        levels: Number of levels for each parameter (default: 3)

    Returns:
        DataFrame with one row per parameter combination

    Examples:
        >>> param_info = {
        ...     'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
        ...     'mixture': {'range': (0, 1)},
        ...     'trees': {'range': (50, 200), 'type': 'int'}
        ... }
        >>> grid = grid_regular(param_info, levels=3)
    """
    param_values = {}

    for param_name, spec in param_info.items():
        if "values" in spec:
            # Use explicitly provided values
            param_values[param_name] = spec["values"]
        elif "range" in spec:
            # Generate values from range
            min_val, max_val = spec["range"]
            trans = spec.get("trans", "identity")
            param_type = spec.get("type", "auto")

            if trans == "log":
                # Log transformation for penalty-like parameters
                values = np.logspace(np.log10(min_val), np.log10(max_val), levels)
            else:
                # Linear spacing
                values = np.linspace(min_val, max_val, levels)

            # Convert to integers if specified or auto-detected
            if param_type == "int" or (
                param_type == "auto" and _param_is_int(param_name, param_type)
            ):
                values = np.round(values).astype(int)

            param_values[param_name] = values
        else:
            raise ValueError(f"Parameter '{param_name}' must have 'range' or 'values' key")

    # Create all combinations
    param_names = list(param_values.keys())
    combinations = list(itertools.product(*[param_values[name] for name in param_names]))

    # Convert to DataFrame
    grid = pd.DataFrame(combinations, columns=param_names)
    grid[".config"] = [f"config_{i+1:03d}" for i in range(len(grid))]

    return grid


def grid_random(
    param_info: Dict[str, Dict[str, Any]], size: int = 10, seed: Optional[int] = None
) -> pd.DataFrame:
    """
    Create a random grid of parameter values.

    Args:
        param_info: Dictionary mapping parameter names to their specifications
        size: Number of random combinations to generate
        seed: Random seed for reproducibility

    Returns:
        DataFrame with one row per parameter combination

    Examples:
        >>> param_info = {
        ...     'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
        ...     'trees': {'range': (10, 1000), 'type': 'int'}
        ... }
        >>> grid = grid_random(param_info, size=20, seed=42)
    """
    rng = np.random.default_rng(seed)

    param_values = {}

    for param_name, spec in param_info.items():
        if "range" in spec:
            min_val, max_val = spec["range"]
            trans = spec.get("trans", "identity")
            param_type = spec.get("type", "auto")

            if trans == "log":
                # Log-uniform sampling
                values = np.exp(rng.uniform(np.log(min_val), np.log(max_val), size))
            else:
                # Uniform sampling
                values = rng.uniform(min_val, max_val, size)

            # Convert to integers if specified or auto-detected
            if param_type == "int" or (
                param_type == "auto" and _param_is_int(param_name, param_type)
            ):
                values = np.round(values).astype(int)

            param_values[param_name] = values
        else:
            raise ValueError(f"Parameter '{param_name}' must have 'range' key for random grid")

    # Convert to DataFrame
    grid = pd.DataFrame(param_values)
    grid[".config"] = [f"config_{i+1:03d}" for i in range(len(grid))]

    return grid


# ============================================================================
# Tune Results
# ============================================================================


@dataclass
class TuneResults:
    """
    Results from hyperparameter tuning.

    Stores metrics, predictions, and parameter configurations from tuning.

    Attributes:
        metrics: DataFrame with performance metrics
        predictions: DataFrame with out-of-sample predictions
        workflow: Original workflow object
        resamples: Resampling specification
        grid: Parameter grid
        method: Tuning method used ('grid', 'race_anova', 'race_wl', 'sim_anneal', 'bayes')
    """

    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)
    predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    workflow: Any = None
    resamples: Any = None
    grid: pd.DataFrame = field(default_factory=pd.DataFrame)
    method: str = "grid"

    def collect_metrics(self) -> pd.DataFrame:
        """
        Collect all metrics from tuning.

        Returns:
            DataFrame with metrics for each configuration
        """
        return self.metrics.copy()

    def collect_predictions(self) -> pd.DataFrame:
        """
        Collect all predictions from tuning.

        Returns:
            DataFrame with predictions for each configuration
        """
        return self.predictions.copy()

    def show_best(self, metric: str, n: int = 5, maximize=_INFER) -> pd.DataFrame:
        """
        Show the best n parameter configurations.

        Args:
            metric: Metric name to rank by
            n: Number of top configurations to show
            maximize: Whether to maximize the metric (False to minimize).
                When omitted, the direction is inferred from the metric name
                (F-089): error metrics such as ``rmse``/``mae``/``mape`` are
                minimized, while ``r2``/``r_squared``/``accuracy``/``roc_auc``
                are maximized. Pass ``True``/``False`` explicitly to override.

        Returns:
            DataFrame with top n configurations
        """
        maximize = _resolve_maximize(metric, maximize)
        weights = extract_resample_weights(self)

        # Check if data is in long format (has 'metric' column) or wide format
        if "metric" in self.metrics.columns:
            # Long format: filter for the specified metric
            metric_data = self.metrics[self.metrics["metric"] == metric]
            summary = summarize_config_metrics(
                metric_data, "value", weights, label_frame=self.metrics
            )
        else:
            # Wide format: metric is already a column
            summary = summarize_config_metrics(self.metrics, metric, weights)

        # Sort and get top n
        summary = summary.sort_values("mean", ascending=not maximize).head(n)

        # Merge with grid to get parameter values
        result = summary.merge(self.grid, on=".config")

        return result

    def select_best(self, metric: str, maximize=_INFER) -> Dict[str, Any]:
        """
        Select the best parameter configuration.

        Args:
            metric: Metric name to rank by
            maximize: Whether to maximize the metric (False to minimize).
                When omitted, the direction is inferred from the metric name
                (F-089): error metrics such as ``rmse``/``mae``/``mape`` are
                minimized, while ``r2``/``r_squared``/``accuracy``/``roc_auc``
                are maximized. Pass ``True``/``False`` explicitly to override.
                This prevents the historical footgun where
                ``select_best('rmse')`` silently returned the WORST config.

        Returns:
            Dictionary of best parameters

        Raises:
            ValueError: If no valid tuning results are available
        """
        maximize = _resolve_maximize(metric, maximize)
        best_config = self.show_best(metric, n=1, maximize=maximize)

        if best_config.empty:
            raise ValueError(
                f"No valid tuning results found for metric '{metric}'. "
                "Check that the workflow executed successfully and produced metrics. "
                "Common causes: missing formula, incompatible recipe/model, or all configurations failed."
            )

        # Extract parameter values
        param_cols = [col for col in best_config.columns if col not in [".config", "mean"]]
        params = best_config[param_cols].iloc[0].to_dict()

        return params

    def select_by_one_std_err(
        self,
        metric: str,
        maximize=_INFER,
        order_by: Optional[Union[str, List[str]]] = None,
        desc: Union[bool, List[bool]] = False,
    ) -> Dict[str, Any]:
        """
        Select best configuration using the one-standard-error rule.

        M-W5: uses the **standard error of the mean** (SEM = std / sqrt(n))
        as the tolerance, not the raw standard deviation. This is the
        canonical definition of Breiman's one-standard-error rule: pick
        the simplest model whose mean performance lies within one SEM of
        the best observed mean. Using raw std instead of SEM admits ~sqrt(n)
        times more candidates and defeats the parsimony purpose of the rule.

        Args:
            metric: Metric name to rank by
            maximize: Whether to maximize the metric (False to minimize).
                When omitted, the direction is inferred from the metric name
                (F-089). Pass ``True``/``False`` explicitly to override.
            order_by: Parameter column(s) that measure model complexity, used
                to pick the simplest candidate within one SEM of the best. This
                mirrors the ``...`` argument of R's
                ``tune::select_by_one_std_err()``. When omitted, candidates are
                sorted by the first grid column (legacy behaviour, which only
                makes sense when that column is a complexity measure where
                lower = simpler).
            desc: Sort direction for ``order_by``: ``False`` (default) sorts
                ascending (lower = simpler), ``True`` sorts descending (higher
                = simpler, e.g. ``penalty``), like wrapping a column in R's
                ``desc()``. Pass a list to set the direction per column.

        Returns:
            Dictionary of selected parameters

        Examples:
            >>> # larger penalty = simpler model
            >>> results.select_by_one_std_err("rmse", order_by="penalty", desc=True)
        """
        maximize = _resolve_maximize(metric, maximize)
        weights = extract_resample_weights(self)

        # Check if data is in long format (has 'metric' column) or wide format.
        # Unweighted SEM stays std / sqrt(n). Weighted summaries already carry
        # tune's std_err (unbiased weighted sd / sqrt(effective_n)).
        if "metric" in self.metrics.columns:
            metric_data = self.metrics[self.metrics["metric"] == metric]
            summary = summarize_config_metrics(
                metric_data,
                "value",
                weights,
                label_frame=self.metrics,
                with_spread=True,
            )
        else:
            summary = summarize_config_metrics(self.metrics, metric, weights, with_spread=True)
        if "sem" not in summary.columns:
            summary["sem"] = summary["std"] / np.sqrt(summary["n"].clip(lower=1))

        # Find best mean
        best_idx = summary["mean"].idxmax() if maximize else summary["mean"].idxmin()
        best_mean = summary.loc[best_idx, "mean"]
        best_sem = summary.loc[best_idx, "sem"]
        # Treat NaN SEM (single observation, zero variance) as 0 tolerance.
        if pd.isna(best_sem):
            best_sem = 0.0

        # Find configs within one standard error of the best mean
        if maximize:
            threshold = best_mean - best_sem
            candidates = summary[summary["mean"] >= threshold]
        else:
            threshold = best_mean + best_sem
            candidates = summary[summary["mean"] <= threshold]

        # Among candidates, select simplest (assume first parameter is complexity)
        # Merge with grid to get parameter values
        candidates = candidates.merge(self.grid, on=".config")
        param_cols = [
            col for col in candidates.columns if col not in [".config", "mean", "std", "n", "sem"]
        ]

        if order_by is not None:
            sort_cols = [order_by] if isinstance(order_by, str) else list(order_by)
            if len(sort_cols) == 0:
                raise ValueError("order_by must name at least one parameter column")
            unknown = [c for c in sort_cols if c not in param_cols]
            if unknown:
                raise ValueError(
                    f"order_by column(s) {unknown} not found in the tuning grid; "
                    f"available parameter columns: {param_cols}"
                )
            if isinstance(desc, bool):
                desc_list = [desc] * len(sort_cols)
            else:
                desc_list = [bool(d) for d in desc]
                if len(desc_list) != len(sort_cols):
                    raise ValueError(
                        f"desc has {len(desc_list)} entries but order_by has "
                        f"{len(sort_cols)}; pass one direction per column or a single bool"
                    )
            candidates = candidates.sort_values(
                sort_cols, ascending=[not d for d in desc_list], kind="mergesort"
            )
        elif len(param_cols) > 0:
            # Legacy default: sort by first parameter (ascending assumes lower = simpler)
            candidates = candidates.sort_values(param_cols[0])

        # Select first (simplest)
        params = candidates[param_cols].iloc[0].to_dict()

        return params

    def select_by_pct_loss(
        self,
        metric: str,
        maximize=_INFER,
        order_by: Optional[Union[str, List[str]]] = None,
        desc: Union[bool, List[bool]] = False,
        limit: float = 2,
    ) -> Dict[str, Any]:
        """
        Select the simplest configuration within ``limit`` percent loss of the best.

        Mirrors R's ``tune::select_by_pct_loss()``. Each candidate's loss is
        ``abs(mean - best) / abs(best) * 100``, where ``best`` is the best mean
        of ``metric``. The candidates are sorted by ``order_by`` from simplest
        to most complex; those more complex than the best are discarded, and
        the first remaining candidate whose loss is strictly below ``limit``
        is chosen.

        Args:
            metric: Metric name to rank by.
            maximize: Direction; inferred from the metric name when omitted.
            order_by: Parameter column(s) that order the candidates from
                simplest to most complex (required, as R requires ``...``).
            desc: ``True`` where a larger value is simpler (R's ``desc()``);
                a single bool or one per ``order_by`` column.
            limit: Acceptable loss in percent (non-negative; default 2).

        Returns:
            Dictionary of selected parameters.

        Raises:
            ValueError: on a missing/unknown ``order_by``, a bad ``limit``, or
                when no candidate is under ``limit`` (for example ``limit=0``).
        """
        if isinstance(limit, bool) or not isinstance(limit, (int, float, np.integer, np.floating)):
            raise ValueError(f"limit must be a single non-negative number, got {limit!r}")
        if not np.isfinite(limit) or limit < 0:
            raise ValueError(f"limit must be a single non-negative number, got {limit!r}")
        if order_by is None:
            raise ValueError(
                "select_by_pct_loss needs order_by: the parameter column(s) that order "
                "the candidates from simplest to most complex"
            )
        sort_cols = [order_by] if isinstance(order_by, str) else list(order_by)
        if len(sort_cols) == 0:
            raise ValueError("order_by must name at least one parameter column")
        maximize = _resolve_maximize(metric, maximize)

        weights = extract_resample_weights(self)
        if "metric" in self.metrics.columns:
            metric_data = self.metrics[self.metrics["metric"] == metric]
            summary = summarize_config_metrics(
                metric_data, "value", weights, label_frame=self.metrics
            )
        else:
            if metric not in self.metrics.columns:
                summary = pd.DataFrame(columns=[".config", "mean"])
            else:
                summary = summarize_config_metrics(self.metrics, metric, weights)
        summary.columns = [".config", "mean"]
        summary = summary[summary["mean"].notna()]
        if summary.empty:
            raise ValueError(f"No valid tuning results found for metric '{metric}'.")

        candidates = summary.merge(self.grid, on=".config")
        param_cols = [c for c in candidates.columns if c not in (".config", "mean")]
        unknown = [c for c in sort_cols if c not in param_cols]
        if unknown:
            raise ValueError(
                f"order_by column(s) {unknown} not found in the tuning grid; "
                f"available parameter columns: {param_cols}"
            )
        if isinstance(desc, bool):
            desc_list = [desc] * len(sort_cols)
        else:
            desc_list = [bool(d) for d in desc]
            if len(desc_list) != len(sort_cols):
                raise ValueError(
                    f"desc has {len(desc_list)} entries but order_by has "
                    f"{len(sort_cols)}; pass one direction per column or a single bool"
                )

        best = candidates["mean"].max() if maximize else candidates["mean"].min()
        diff = (candidates["mean"] - best).abs()
        if best == 0:
            loss = np.where(diff == 0, 0.0, np.inf)
        else:
            loss = diff / abs(best) * 100
        candidates = candidates.assign(_loss=np.asarray(loss, dtype=float))
        candidates = candidates.sort_values(
            sort_cols, ascending=[not d for d in desc_list], kind="mergesort"
        ).reset_index(drop=True)
        # Discard candidates more complex than the (first) best, as tune does.
        best_pos = int(np.flatnonzero(candidates["mean"].to_numpy() == best)[0])
        candidates = candidates.iloc[: best_pos + 1]
        candidates = candidates[candidates["_loss"] < limit]
        if candidates.empty:
            raise ValueError(
                f"select_by_pct_loss chose no candidate: none has a loss below "
                f"limit={limit} percent (the best itself has loss 0, so limit must be > 0)"
            )
        return candidates[param_cols].iloc[0].to_dict()


# ============================================================================
# Tuning Functions
# ============================================================================


def fit_resamples(
    workflow,
    resamples,
    metrics=None,
    control: Optional[Dict[str, Any]] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False,
    suppress_warnings: bool = False,
    mlflow_tracking: bool = False,
    mlflow_experiment_name: Optional[str] = None,
) -> TuneResults:
    """
    Fit a workflow to resamples without tuning.

    Evaluates a single workflow configuration across multiple resamples
    (e.g., cross-validation folds).

    Args:
        workflow: Workflow object to fit
        resamples: Resampling object (from py_rsample)
        metrics: Metric set or list of metrics (from py_yardstick)
        control: Optional control parameters
        n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                -1 for all CPU cores, or positive integer for specific number of cores.
        verbose: If True, display progress messages
        suppress_warnings: If True, suppress fit warnings during resampling
        mlflow_tracking: If True, enable MLflow experiment tracking
        mlflow_experiment_name: Name for MLflow experiment (defaults to "fit_resamples")

    Returns:
        TuneResults object with metrics and predictions

    Examples:
        >>> from py_workflows import workflow
        >>> from py_parsnip import linear_reg
        >>> from py_rsample import vfold_cv
        >>> from py_yardstick import metric_set, rmse, mae
        >>>
        >>> wf = workflow().add_formula("y ~ x").add_model(linear_reg())
        >>> folds = vfold_cv(data, v=5)
        >>> my_metrics = metric_set(rmse, mae)
        >>>
        >>> # Sequential execution
        >>> results = fit_resamples(wf, folds, metrics=my_metrics)
        >>>
        >>> # Parallel execution with all cores
        >>> results = fit_resamples(wf, folds, metrics=my_metrics, n_jobs=-1, verbose=True)
        >>>
        >>> # With MLflow tracking
        >>> results = fit_resamples(wf, folds, metrics=my_metrics,
        ...                         mlflow_tracking=True, mlflow_experiment_name="cv_evaluation")
    """
    control = control or {}
    save_pred = control.get("save_pred", False)

    # Setup MLflow tracking if enabled
    mlflow_run = None
    if mlflow_tracking:
        try:
            import mlflow

            experiment_name = mlflow_experiment_name or "fit_resamples"
            mlflow.set_experiment(experiment_name)
            mlflow_run = mlflow.start_run(
                run_name=f"cv_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
            )

            # Log workflow metadata
            if hasattr(workflow, "spec") and workflow.spec:
                mlflow.log_param("model_type", workflow.spec.model_type)
                mlflow.log_param("engine", workflow.spec.engine)
                mlflow.log_param("mode", workflow.spec.mode)

            mlflow.log_param("n_folds", len(list(resamples)))

        except ImportError:
            warnings.warn(
                "MLflow not installed. Tracking disabled. Install with: pip install mlflow"
            )
            mlflow_tracking = False
        except Exception as e:
            warnings.warn(f"MLflow tracking setup failed: {str(e)}. Continuing without tracking.")
            mlflow_tracking = False

    # Convert resamples to list for iteration
    resample_splits = list(enumerate(resamples))
    n_folds = len(resample_splits)

    # Validate and resolve n_jobs with warnings
    effective_n_jobs = validate_n_jobs(n_jobs, len(resample_splits), verbose=verbose)

    # Windows compatibility check
    if effective_n_jobs > 1:
        check_windows_compatibility(verbose=verbose and n_jobs is not None)

    # Define worker function for parallel_map
    def fit_fold(args):
        fold_idx, split = args
        return _fit_single_fold(workflow, split, fold_idx, metrics, save_pred, n_folds=n_folds)

    if verbose:
        info = format_parallel_info(effective_n_jobs, len(resample_splits), "CV folds")
        print(f"{info}...")

    # Execute with parallel_map (handles both sequential and parallel)
    if suppress_warnings:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = parallel_map(
                fit_fold,
                resample_splits,
                n_jobs=effective_n_jobs,
                verbose=verbose,
                desc="Fitting fold",
            )
    else:
        results = parallel_map(
            fit_fold, resample_splits, n_jobs=effective_n_jobs, verbose=verbose, desc="Fitting fold"
        )

    # Process results
    all_metrics = []
    all_predictions = []
    errors = []

    for metrics_df, predictions_df, error_msg in results:
        if error_msg:
            errors.append(error_msg)

        if not metrics_df.empty:
            all_metrics.append(metrics_df)

        if not predictions_df.empty:
            all_predictions.append(predictions_df)

    # Report errors as warnings
    for error in errors:
        warnings.warn(f"fit_resamples() fold failure: {error}", RuntimeWarning, stacklevel=2)

    # Ultrareview TUNE-EMPTY: an empty metrics frame with every fold failed is not
    # a successful result — callers that ignore warnings would otherwise rank /
    # select models on zero rows. Fail loudly once all folds have failed.
    if n_folds > 0 and not all_metrics and errors:
        preview = "; ".join(errors[:3])
        more = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
        raise RuntimeError(
            f"fit_resamples() failed on all {n_folds} fold(s); no metrics produced. "
            f"First errors: {preview}{more}"
        )

    # Combine results
    if all_metrics:
        metrics_df = pd.concat(all_metrics, ignore_index=True)
    else:
        metrics_df = pd.DataFrame(columns=["metric", "value", ".resample", ".config"])

    if all_predictions:
        predictions_df = pd.concat(all_predictions, ignore_index=True)
    else:
        predictions_df = pd.DataFrame()

    # Create grid with single configuration
    grid = pd.DataFrame({".config": ["config_001"]})

    if verbose:
        print(f"✓ Evaluation complete: {len(all_metrics)} successful folds")

    # Log to MLflow if tracking enabled
    if mlflow_tracking and mlflow_run is not None:
        try:
            import mlflow

            # Compute and log aggregated metrics
            if not metrics_df.empty:
                # Check format (long vs wide)
                if "metric" in metrics_df.columns:
                    # Long format
                    for metric_name in metrics_df["metric"].unique():
                        metric_values = metrics_df[metrics_df["metric"] == metric_name]["value"]
                        mlflow.log_metric(f"{metric_name}_mean", float(metric_values.mean()))
                        mlflow.log_metric(f"{metric_name}_std", float(metric_values.std()))
                else:
                    # Wide format - each column is a metric
                    for col in metrics_df.columns:
                        if col not in [".resample", ".config"]:
                            mlflow.log_metric(f"{col}_mean", float(metrics_df[col].mean()))
                            mlflow.log_metric(f"{col}_std", float(metrics_df[col].std()))

            # Log metrics as artifact
            import tempfile

            with tempfile.TemporaryDirectory() as tmpdir:
                metrics_path = str(Path(tmpdir) / "cv_metrics.csv")
                metrics_df.to_csv(metrics_path, index=False)
                mlflow.log_artifact(metrics_path, "metrics")

                if not predictions_df.empty:
                    preds_path = str(Path(tmpdir) / "cv_predictions.csv")
                    predictions_df.to_csv(preds_path, index=False)
                    mlflow.log_artifact(preds_path, "predictions")

        except Exception as e:
            warnings.warn(f"MLflow logging failed: {str(e)}")
        finally:
            mlflow.end_run()

    return TuneResults(
        metrics=metrics_df,
        predictions=predictions_df,
        workflow=workflow,
        resamples=resamples,
        grid=grid,
    )


def tune_grid(
    workflow,
    resamples,
    grid: Optional[Union[int, pd.DataFrame]] = None,
    metrics=None,
    param_info: Optional[Dict[str, Dict[str, Any]]] = None,
    control: Optional[Dict[str, Any]] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False,
    suppress_warnings: bool = False,
    mlflow_tracking: bool = False,
    mlflow_experiment_name: Optional[str] = None,
    fold_offset: int = 0,
    raise_on_all_failed: bool = True,
) -> TuneResults:
    """
    Tune workflow hyperparameters via grid search.

    Args:
        workflow: Workflow object with tune() placeholders
        resamples: Resampling object
        grid: Either integer (number of levels) or DataFrame of parameter combinations
        metrics: Metric set or list of metrics
        param_info: Parameter information for grid generation (required if grid is int)
        control: Optional control parameters
        n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                -1 for all CPU cores, or positive integer for specific number of cores.
        verbose: If True, display progress messages
        suppress_warnings: If True, suppress fit warnings during grid search
        mlflow_tracking: If True, enable MLflow experiment tracking
        mlflow_experiment_name: Name for MLflow experiment (defaults to "tune_grid")
        fold_offset: Offset added to each fold's positional index when building its
                ``.resample`` label (e.g. ``Fold{idx + fold_offset + 1:02d}``). Defaults
                to ``0`` so a stand-alone ``tune_grid`` call labels folds
                ``Fold01..Fold0N`` exactly as before. Racing methods pass the true
                position of the resample being evaluated here so that each post-burn-in
                fold keeps its real identity (``Fold04``, ``Fold05``, ...) instead of
                collapsing to ``Fold01``. This only affects the ``.resample`` label used
                as the ANOVA blocking factor / win-loss key; it never changes the
                ``FoldContext.fold_index`` (which stays positional within the passed
                resample list).
        raise_on_all_failed: If True (default), raise ``RuntimeError`` when every
                config x fold combination fails to fit (mirrors ``fit_resamples()``'s
                identical guard) instead of silently returning an empty ``.metrics``
                frame. Internal per-candidate callers (``tune_genetic``,
                ``tune_bayes``, ``tune_sim_anneal``) that already treat a single
                candidate's total failure as an expected, gracefully-handled outcome
                (skip the candidate / mark its fitness NaN) pass ``False`` to keep
                that behavior.

    Returns:
        TuneResults object with metrics across all configurations

    Examples:
        >>> from py_tune import tune, tune_grid, grid_regular
        >>>
        >>> # Create workflow with tunable parameters
        >>> spec = linear_reg(penalty=tune(), mixture=tune())
        >>> wf = workflow().add_formula("y ~ x").add_model(spec)
        >>>
        >>> # Define parameter space
        >>> param_info = {
        ...     'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
        ...     'mixture': {'range': (0, 1)}
        ... }
        >>>
        >>> # Run grid search (sequential)
        >>> results = tune_grid(wf, folds, param_info=param_info, grid=5)
        >>>
        >>> # Run grid search (parallel)
        >>> results = tune_grid(wf, folds, param_info=param_info, grid=5, n_jobs=-1, verbose=True)
        >>>
        >>> # With MLflow tracking
        >>> results = tune_grid(wf, folds, param_info=param_info, grid=5,
        ...                     mlflow_tracking=True, mlflow_experiment_name="hyperparameter_tuning")
    """
    control = control or {}
    save_pred = control.get("save_pred", False)

    # Setup MLflow tracking if enabled
    mlflow_parent_run = None
    if mlflow_tracking:
        try:
            import mlflow

            experiment_name = mlflow_experiment_name or "tune_grid"
            mlflow.set_experiment(experiment_name)
            mlflow_parent_run = mlflow.start_run(
                run_name=f"tuning_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
            )

            # Log workflow metadata
            if hasattr(workflow, "spec") and workflow.spec:
                mlflow.log_param("model_type", workflow.spec.model_type)
                mlflow.log_param("engine", workflow.spec.engine)
                mlflow.log_param("mode", workflow.spec.mode)

        except ImportError:
            warnings.warn(
                "MLflow not installed. Tracking disabled. Install with: pip install mlflow"
            )
            mlflow_tracking = False
        except Exception as e:
            warnings.warn(f"MLflow tracking setup failed: {str(e)}. Continuing without tracking.")
            mlflow_tracking = False

    # Generate grid if not provided
    if grid is None or isinstance(grid, int):
        if param_info is None:
            raise ValueError("param_info required when grid is an integer or None")
        levels = grid if isinstance(grid, int) else 3
        grid_df = grid_regular(param_info, levels=levels)
    else:
        grid_df = grid.copy()
        if ".config" not in grid_df.columns:
            grid_df[".config"] = [f"config_{i+1:03d}" for i in range(len(grid_df))]

    # Log grid info if tracking enabled
    if mlflow_tracking and mlflow_parent_run is not None:
        try:
            import mlflow

            mlflow.log_param("n_configs", len(grid_df))
            mlflow.log_param("n_folds", len(list(resamples)))
            mlflow.log_param("n_fits", len(grid_df) * len(list(resamples)))
        except Exception:
            pass

    # NOTE: n_folds is 1 when called from racing methods (tune_race_anova/win_loss),
    # which pass a single-element resample list. fold_index=0 in that case is correct
    # but doesn't reflect global position. Steps must not gate on fold_index==0.
    n_folds = len(list(resamples))

    # Create list of all config × fold combinations
    config_fold_combinations = []
    for config_idx, row in grid_df.iterrows():
        config_name = row[".config"]
        params = {k: v for k, v in row.items() if k != ".config"}

        for fold_idx, split in enumerate(resamples):
            config_fold_combinations.append((params, config_name, split, fold_idx))

    # The ``.resample`` label for the k-th fold is ``Fold{k + fold_offset + 1:02d}``.
    # ``fold_offset`` is 0 for a normal call (labels Fold01..Fold0N) and is set by the
    # racing methods to the true position of the resample being evaluated so each
    # post-burn-in fold keeps a UNIQUE, correct label instead of collapsing to Fold01.

    # Validate and resolve n_jobs with warnings
    effective_n_jobs = validate_n_jobs(n_jobs, len(config_fold_combinations), verbose=verbose)

    # Windows compatibility check
    if effective_n_jobs > 1:
        check_windows_compatibility(verbose=verbose and n_jobs is not None)

    # Define worker function for parallel_map
    def fit_config_fold(args):
        params, config_name, split, fold_idx = args
        return _fit_single_config_fold(
            workflow,
            params,
            config_name,
            split,
            fold_idx,
            metrics,
            save_pred,
            n_folds=n_folds,
            label_idx=fold_idx + fold_offset,
        )

    if verbose:
        info = format_parallel_info(effective_n_jobs, len(config_fold_combinations), "grid fits")
        print(f"Tuning grid: {len(grid_df)} configs × {len(list(resamples))} folds = {info}...")

    # Execute with parallel_map (handles both sequential and parallel)
    if suppress_warnings:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = parallel_map(
                fit_config_fold,
                config_fold_combinations,
                n_jobs=effective_n_jobs,
                verbose=verbose,
                desc="Fitting config/fold",
            )
    else:
        results = parallel_map(
            fit_config_fold,
            config_fold_combinations,
            n_jobs=effective_n_jobs,
            verbose=verbose,
            desc="Fitting config/fold",
        )

    # Process results
    all_metrics = []
    all_predictions = []
    errors = []

    for metrics_df, predictions_df, error_msg in results:
        if error_msg:
            errors.append(error_msg)

        if not metrics_df.empty:
            all_metrics.append(metrics_df)

        if not predictions_df.empty:
            all_predictions.append(predictions_df)

    # Report errors as warnings
    for error in errors:
        warnings.warn(f"tune_grid() fit failure: {error}", RuntimeWarning, stacklevel=2)

    # Ultrareview TUNE-EMPTY (parity with fit_resamples): an empty metrics frame
    # with every config x fold combination failed is not a successful result --
    # callers that inspect .metrics/.grid directly (or don't immediately call
    # select_best(), which does raise) would otherwise silently rank/select on
    # zero rows. Fail loudly once every combination has failed, exactly like
    # fit_resamples' identical guard. raise_on_all_failed=False lets internal
    # per-candidate callers (tune_genetic/tune_bayes/tune_sim_anneal) keep their
    # existing, tested graceful degradation for a single candidate's total failure.
    if raise_on_all_failed and config_fold_combinations and not all_metrics and errors:
        preview = "; ".join(errors[:3])
        more = f" (+{len(errors) - 3} more)" if len(errors) > 3 else ""
        raise RuntimeError(
            f"tune_grid() failed on all {len(config_fold_combinations)} config x fold "
            f"combination(s); no metrics produced. First errors: {preview}{more}"
        )

    # Combine results
    if all_metrics:
        metrics_df = pd.concat(all_metrics, ignore_index=True)
    else:
        metrics_df = pd.DataFrame(columns=["metric", "value", ".resample", ".config"])

    if all_predictions:
        predictions_df = pd.concat(all_predictions, ignore_index=True)
    else:
        predictions_df = pd.DataFrame()

    if verbose:
        print(f"✓ Grid search complete: {len(all_metrics)} successful fits")

    # Log to MLflow if tracking enabled
    if mlflow_tracking and mlflow_parent_run is not None:
        try:
            import mlflow

            # Log each configuration as a nested run
            if not metrics_df.empty:
                for config_name in grid_df[".config"].values:
                    with mlflow.start_run(nested=True, run_name=config_name):
                        # Log parameters for this config
                        config_params = grid_df[grid_df[".config"] == config_name].iloc[0]
                        for param_name, param_value in config_params.items():
                            if param_name != ".config":
                                mlflow.log_param(param_name, param_value)

                        # Log metrics for this config
                        if "metric" in metrics_df.columns:
                            # Long format
                            config_metrics = metrics_df[metrics_df[".config"] == config_name]
                            for metric_name in config_metrics["metric"].unique():
                                metric_values = config_metrics[
                                    config_metrics["metric"] == metric_name
                                ]["value"]
                                mlflow.log_metric(
                                    f"{metric_name}_mean", float(metric_values.mean())
                                )
                                mlflow.log_metric(f"{metric_name}_std", float(metric_values.std()))
                        else:
                            # Wide format
                            config_metrics = metrics_df[metrics_df[".config"] == config_name]
                            for col in config_metrics.columns:
                                if col not in [".resample", ".config"]:
                                    mlflow.log_metric(
                                        f"{col}_mean", float(config_metrics[col].mean())
                                    )
                                    mlflow.log_metric(
                                        f"{col}_std", float(config_metrics[col].std())
                                    )

            # Log best results to parent run
            if not metrics_df.empty:
                # Use first metric as default for "best"
                if "metric" in metrics_df.columns:
                    first_metric = metrics_df["metric"].iloc[0]
                    # Determine if higher is better (r_squared) or lower is better (rmse, mae)
                    maximize = first_metric in [
                        "r_squared",
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                    ]

                    # Get best config
                    metric_summary = (
                        metrics_df[metrics_df["metric"] == first_metric]
                        .groupby(".config")["value"]
                        .mean()
                    )
                    best_config_name = (
                        metric_summary.idxmax() if maximize else metric_summary.idxmin()
                    )
                    best_value = metric_summary.max() if maximize else metric_summary.min()

                    mlflow.log_metric(f"best_{first_metric}", float(best_value))
                    mlflow.log_param("best_config", best_config_name)

                    # Log best parameters
                    best_params = grid_df[grid_df[".config"] == best_config_name].iloc[0]
                    for param_name, param_value in best_params.items():
                        if param_name != ".config":
                            mlflow.log_param(f"best_{param_name}", param_value)

            # Log artifacts
            import tempfile

            with tempfile.TemporaryDirectory() as tmpdir:
                # Save all metrics
                metrics_path = str(Path(tmpdir) / "all_metrics.csv")
                metrics_df.to_csv(metrics_path, index=False)
                mlflow.log_artifact(metrics_path, "metrics")

                # Save grid
                grid_path = str(Path(tmpdir) / "parameter_grid.csv")
                grid_df.to_csv(grid_path, index=False)
                mlflow.log_artifact(grid_path, "grid")

                if not predictions_df.empty:
                    preds_path = str(Path(tmpdir) / "all_predictions.csv")
                    predictions_df.to_csv(preds_path, index=False)
                    mlflow.log_artifact(preds_path, "predictions")

        except Exception as e:
            warnings.warn(f"MLflow logging failed: {str(e)}")
        finally:
            mlflow.end_run()

    return TuneResults(
        metrics=metrics_df,
        predictions=predictions_df,
        workflow=workflow,
        resamples=resamples,
        grid=grid_df,
    )


def tune_random(
    workflow,
    resamples,
    param_info: Optional[Dict[str, Dict[str, Any]]] = None,
    size: int = 20,
    metrics=None,
    n_jobs: Optional[int] = None,
    verbose: bool = False,
    seed: Optional[int] = None,
    *,
    n: Optional[int] = None,
) -> TuneResults:
    """
    Tune workflow hyperparameters with a random parameter grid.

    Convenience wrapper that combines ``grid_random()`` and ``tune_grid()``
    into a single call. Generates ``size`` random parameter combinations and
    evaluates each across the supplied resamples. When ``param_info`` is
    omitted, tunables are auto-discovered from the workflow's ModelSpec and
    from recipe-step fields (any value marked with :func:`py_tune.tune`)
    using sensible default ranges. Recipe fields are keyed
    ``recipe_{index}_{field}``.

    Args:
        workflow: Workflow object with ``tune()`` placeholders.
        resamples: Resampling object (from py_rsample).
        param_info: Dictionary mapping parameter names to their specifications.
                    Each entry must have a ``'range'`` key of the form
                    ``(min_val, max_val)`` and may include:
                    - ``'trans'``: ``'log'`` for log-uniform sampling (default ``'identity'``)
                    - ``'type'``: ``'int'`` to round values to integers
                    If ``None`` (default), auto-discovers tunables from the
                    workflow's model spec using default ranges; raises
                    :class:`ValueError` if no tunables or unknown parameter
                    names are found.
        size: Number of random parameter combinations to evaluate (default: 20).
        metrics: Metric set or list of metric functions (from py_yardstick).
                 When ``None`` the default metric for the workflow mode is used.
        n_jobs: Number of parallel jobs.  ``None`` or ``1`` for sequential
                execution, ``-1`` for all CPU cores, or a positive integer for
                a specific number of workers.
        verbose: If ``True``, display progress messages.
        seed: Random seed passed to ``grid_random()`` for reproducibility.
        n: Deprecated alias for ``size``. Kept for back-compat with pre-v0.9.8
            call sites (e.g. ``tune_random(wf, cv, n=20)``). Emits
            :class:`DeprecationWarning` when used.

    Returns:
        TuneResults object with metrics across all random configurations.

    Raises:
        ValueError: If ``param_info`` is empty, or (when omitted) no tunables
                    are found on the workflow, or any parameter specification
                    is missing the required ``'range'`` key.

    Examples:
        >>> from py_tune import tune, tune_random
        >>> from py_parsnip import linear_reg
        >>> from py_workflows import workflow
        >>> from py_rsample import vfold_cv
        >>>
        >>> spec = linear_reg(penalty=tune(), mixture=tune())
        >>> wf = workflow().add_formula("y ~ x").add_model(spec)
        >>> folds = vfold_cv(data, v=5)
        >>>
        >>> # Explicit param_info (recommended for production)
        >>> param_info = {
        ...     'penalty': {'range': (0.001, 1.0), 'trans': 'log'},
        ...     'mixture': {'range': (0.0, 1.0)},
        ... }
        >>> results = tune_random(wf, folds, param_info, size=20, seed=42)
        >>>
        >>> # Auto-discovered param_info (back-compat, uses sensible defaults)
        >>> results = tune_random(wf, folds, size=20, seed=42)
    """
    # NB-F3 (a): accept `n=` as a deprecated alias for `size=`
    if n is not None:
        warnings.warn(
            "`n` is deprecated; use `size` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        size = n

    # NB-F3 (b): auto-discover param_info from workflow tunables when omitted
    if param_info is None:
        param_info = _discover_tunables_from_workflow(workflow)

    if not param_info:
        raise ValueError("param_info must not be empty.")

    random_grid = grid_random(param_info, size=size, seed=seed)

    results = tune_grid(
        workflow=workflow,
        resamples=resamples,
        grid=random_grid,
        metrics=metrics,
        n_jobs=n_jobs,
        verbose=verbose,
    )

    # Tag the method so callers can distinguish random from grid search
    results.method = "random"

    return results


# ============================================================================
# Helper Functions
# ============================================================================


def _extract_train_outcome(train_data, outcome):
    """Return the fold's training-outcome series (NaNs preserved), or None.

    Scale-free TS metrics (mase/rmsse) need the training outcome to compute the
    naive scaling factor; this pulls it from the fold's training frame.
    """
    if outcome is None:
        return None
    if train_data is None or not hasattr(train_data, "columns"):
        return None
    if outcome not in train_data.columns:
        return None
    return train_data[outcome].reset_index(drop=True)


def _guard_truth_estimate_lengths(truth, estimate):
    """Trim ``truth``/``estimate`` to their common leading length when they differ.

    Index-based alignment (``align_truth_to_baked``) covers the case where a
    recipe drops rows and the prediction vector is *shorter* than the test split.
    It does **not** cover the opposite case where a raw-path time-series model
    forecasts a horizon and produces *more* predictions than there are test rows.
    In that case ``truth`` (one value per test row) and ``estimate`` (one value
    per forecast step) have different lengths, and passing them straight to
    yardstick crashes the whole fold (``np.asarray(truth) - np.asarray(estimate)``
    raises on a shape mismatch), which silently zeroes out CV metrics.

    The CV test rows are contiguous and time-ordered, so the leading ``min(len)``
    rows of each vector correspond one-to-one. We align by truncating both to
    that common prefix; the surplus forecast steps beyond the test window simply
    have no truth and are dropped. When the lengths already match this is a
    no-op, so the already-correct shorter/equal paths are untouched.
    """
    n_truth = len(truth)
    n_est = len(estimate)
    if n_truth == n_est:
        return truth, estimate
    n = min(n_truth, n_est)
    truth_aligned = truth.iloc[:n] if hasattr(truth, "iloc") else truth[:n]
    estimate_aligned = estimate.iloc[:n] if hasattr(estimate, "iloc") else estimate[:n]
    return truth_aligned, estimate_aligned


_INTERVAL_METRIC_NAMES = frozenset(
    {"interval_coverage", "interval_width", "winkler_score", "weighted_interval_score"}
)


def _metric_names(metrics):
    """Names of the metrics in ``metrics`` (callable, metric_set, list, or None)."""
    if metrics is None:
        return []
    if callable(metrics) and hasattr(metrics, "metrics"):
        return list(metrics.metrics)
    if callable(metrics):
        return [getattr(metrics, "__name__", str(metrics))]
    return [getattr(m, "__name__", str(m)) for m in metrics]


def _interval_metric_names(metrics):
    """Interval-calibration metrics present in ``metrics``, in order."""
    return [n for n in _metric_names(metrics) if n in _INTERVAL_METRIC_NAMES]


def _fold_spec(wf_fit):
    """Model spec of a fitted workflow (``wf_fit.fit.spec``, else the workflow's)."""
    spec = getattr(getattr(wf_fit, "fit", None), "spec", None)
    if spec is None:
        spec = getattr(getattr(wf_fit, "workflow", None), "spec", None)
    return spec


def _is_classification_fit(wf_fit):
    """True when the fitted workflow is a classification model scored on classes.

    ``logistic_bayes`` keeps its own convention (posterior-mean probability as a
    numeric ``.pred``, see :func:`_predict_fold`), so it is not routed through the
    class/probability scoring below.
    """
    spec = _fold_spec(wf_fit)
    return (
        getattr(spec, "mode", None) == "classification"
        and getattr(spec, "model_type", None) != "logistic_bayes"
    )


def _predict_fold(wf_fit, test_data):
    """Predictions for one resample fold, as a frame with a ``.pred`` column.

    Regression fits return ``wf_fit.predict(test_data)`` unchanged.

    Classification fits are predicted with ``type="class"`` (``.pred_class``,
    copied to ``.pred`` so saved predictions and downstream readers keep one
    point column) and, when the engine supports it, ``type="prob"`` (one
    ``.pred_<level>`` column per class). The default ``type="numeric"`` raises
    for most classifiers and returns a probability for ``logistic_reg``, which
    class metrics then scored as 0 on every fold.

    ``logistic_bayes`` predicts only ``type="prob"``/``"class"`` (no ``"numeric"``),
    so the default call fails on every fold. For it the posterior-mean success
    probability is used as the estimate, the same convention as binomial ``glm``
    (``type="numeric"`` is the mean probability). Metrics that need a probability
    or a numeric truth/estimate pair (rmse, mae, ...) then score it directly.
    """
    spec = _fold_spec(wf_fit)
    if getattr(spec, "model_type", None) == "logistic_bayes":
        preds = wf_fit.predict(test_data, type="prob")
        return preds.rename(columns={".pred_prob": ".pred"})
    if _is_classification_fit(wf_fit):
        class_preds = wf_fit.predict(test_data, type="class")
        out = pd.DataFrame(
            {".pred": class_preds[".pred_class"].to_numpy()}, index=class_preds.index
        )
        out[".pred_class"] = class_preds[".pred_class"].to_numpy()
        try:
            prob_preds = wf_fit.predict(test_data, type="prob")
        except Exception:  # engine without probabilities: class metrics still work
            prob_preds = None
        if prob_preds is not None and len(prob_preds) == len(out):
            for col in prob_preds.columns:
                if str(col).startswith(".pred_") and col not in out.columns:
                    out[col] = prob_preds[col].to_numpy()
        return out
    return wf_fit.predict(test_data)


# Class-label metrics: scored on the predicted class.
_CLASS_LABEL_METRIC_NAMES = frozenset(
    {"accuracy", "precision", "recall", "f_meas", "specificity", "bal_accuracy", "mcc"}
)


def _default_metric_set_for_mode(mode=None):
    """Default metric set: rmse/mae/r_squared, or accuracy/roc_auc/log_loss for
    ``mode == "classification"`` (accuracy first, so it is the primary metric)."""
    if mode == "classification":
        from py_yardstick import metric_set, accuracy, roc_auc, log_loss

        return metric_set(accuracy, roc_auc, log_loss)
    from py_yardstick import metric_set, rmse, mae, r_squared

    return metric_set(rmse, mae, r_squared)


def _metric_functions(metrics):
    """The member functions of ``metrics`` (metric_set, single callable or list)."""
    if metrics is None:
        return []
    if callable(metrics) and hasattr(metrics, "metrics"):
        import inspect

        try:
            fns = inspect.getclosurevars(metrics).nonlocals.get("metrics")
        except (TypeError, ValueError):
            fns = None
        if isinstance(fns, (tuple, list)) and all(callable(f) for f in fns):
            return list(fns)
        import py_yardstick

        resolved = []
        for name in metrics.metrics:
            fn = getattr(py_yardstick, name, None)
            if fn is None:
                raise ValueError(
                    f"Cannot score classification metric '{name}': pass the metric "
                    f"functions as a list instead of an opaque metric set."
                )
            resolved.append(fn)
        return resolved
    if callable(metrics):
        return [metrics]
    return list(metrics)


def _classification_metric_kind(fn):
    """``"class"``, ``"prob"`` or ``"numeric"`` for a metric function.

    Probability metrics are recognised by an ``estimate_prob``-style second
    parameter (roc_auc, log_loss, brier_score, expected_calibration_error,
    pr_auc, ...). Known class-label metrics and unknown custom metrics get the
    predicted class. Other py_yardstick metrics (rmse, mae, ...) get the
    positive-class probability against a 0/1 truth, which is what the numeric
    ``.pred`` of ``logistic_reg`` used to give them.
    """
    import inspect

    name = getattr(fn, "__name__", "")
    if name in _CLASS_LABEL_METRIC_NAMES:
        return "class"
    try:
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        params = []
    if len(params) >= 2 and "prob" in params[1].name:
        return "prob"
    if getattr(fn, "__module__", "").startswith("py_yardstick"):
        return "numeric"
    return "class"


def _positive_level(levels):
    """Event level for binary scoring: ``1`` when present (py_yardstick's
    ``positive_class=1`` default), else the second level in sorted order."""
    for lvl in levels:
        try:
            if lvl == 1 and not isinstance(lvl, bool):
                return lvl
        except Exception:
            continue
    return levels[1]


def _sorted_levels(values):
    uniq = pd.unique(pd.Series(values).dropna())
    try:
        return sorted(uniq.tolist())
    except TypeError:
        return sorted(uniq.tolist(), key=str)


def _score_classification_fold(metrics, truth, predictions, train_outcome=None):
    """Score one classification fold.

    Class metrics get the predicted class; probability metrics get the
    probability of the positive level (``_positive_level``) against a 0/1
    truth. For a two-class outcome the labels are also coded 0/1 (positive
    level = 1) so ``precision``/``recall``/``f_meas``/``specificity`` score the
    same event as ``roc_auc``. With more than two classes, class metrics use the
    raw labels and probability/numeric metrics return NaN with a warning.
    """
    fns = _metric_functions(metrics)
    truth = pd.Series(np.asarray(truth)).reset_index(drop=True)
    class_est = pd.Series(np.asarray(predictions[".pred_class"])).reset_index(drop=True)
    truth, class_est = _guard_truth_estimate_lengths(truth, class_est)
    n = len(truth)

    level_source = [truth, class_est]
    if train_outcome is not None:
        level_source.append(pd.Series(np.asarray(train_outcome)))
    levels = _sorted_levels(pd.concat(level_source, ignore_index=True))
    binary = len(levels) == 2

    prob_pos = None
    positive = None
    if binary:
        positive = _positive_level(levels)
        col = f".pred_{positive}"
        if col in predictions.columns:
            prob_pos = pd.Series(np.asarray(predictions[col], dtype=float)[:n]).reset_index(
                drop=True
            )
        truth_code = (truth == positive).astype(int)
        class_code = (class_est == positive).astype(int)
        # Keep missing labels missing (the metrics drop NaN pairs).
        truth_code = truth_code.where(truth.notna())
        class_code = class_code.where(class_est.notna())

    results = []
    for fn in fns:
        name = getattr(fn, "__name__", str(fn))
        kind = _classification_metric_kind(fn)
        if kind == "class":
            t, e = (truth_code, class_code) if binary else (truth, class_est)
        else:
            reason = None
            if not binary:
                reason = f"it needs a two-class outcome, found {len(levels)} classes"
            elif prob_pos is None:
                reason = "the model returned no class probabilities (type='prob')"
            if reason is not None:
                warnings.warn(
                    f"Metric '{name}' returned NaN: {reason}.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                results.append(pd.DataFrame({"metric": [name], "value": [np.nan]}))
                continue
            t, e = truth_code, prob_pos
        try:
            results.append(fn(t, e))
        except (TypeError, ValueError):
            raise
        except Exception as exc:
            warnings.warn(
                f"Metric '{name}' failed with error: {exc}. Returning NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            results.append(pd.DataFrame({"metric": [name], "value": [np.nan]}))
    if not results:
        return pd.DataFrame(columns=["metric", "value"])
    return pd.concat(results, ignore_index=True)


def _attach_interval_bounds(wf_fit, test_data, predictions, metrics):
    """Merge ``.pred_lower`` / ``.pred_upper`` into fold predictions when needed.

    Only acts when ``metrics`` contains an interval metric and ``predictions``
    carries no bounds yet; point-only metric sets are returned untouched. Bounds
    come from ``predict(type="pred_int")`` (true prediction intervals; a mean
    ``conf_int`` is deliberately not substituted because coverage / Winkler of a
    mean CI against observed truth would be a mislabelled number).

    When the model cannot produce intervals: if the FIRST metric (the primary
    one) is an interval metric, raise ``ValueError`` naming the metric and model;
    otherwise return ``predictions`` unchanged so ``metric_set`` skips the
    interval metric with its existing ``RuntimeWarning``.
    """
    interval_names = _interval_metric_names(metrics)
    if not interval_names:
        return predictions
    lower, upper = _extract_interval_bounds(predictions)
    if lower is not None and upper is not None:
        return predictions

    failure = None
    try:
        intervals = wf_fit.predict(test_data, type="pred_int")
        lo, hi = _extract_interval_bounds(intervals)
        if lo is not None and hi is not None and len(lo) == len(predictions):
            merged = predictions.copy()
            merged[".pred_lower"] = np.asarray(lo, dtype=float)
            merged[".pred_upper"] = np.asarray(hi, dtype=float)
            return merged
        failure = "predict(type='pred_int') returned no usable .pred_lower/.pred_upper"
    except Exception as e:  # engine rejects type="pred_int"
        failure = str(e)

    primary = _metric_names(metrics)[0]
    if primary in _INTERVAL_METRIC_NAMES:
        spec = getattr(getattr(wf_fit, "workflow", None), "spec", None)
        model = getattr(spec, "model_type", None) or "unknown model"
        engine = getattr(spec, "engine", None)
        label = f"{model} (engine '{engine}')" if engine else str(model)
        raise ValueError(
            f"Primary metric '{primary}' needs prediction intervals, but model "
            f"{label} cannot produce them: {failure}. Choose a point metric or a "
            f"model with pred_int support (e.g. rand_forest, decision_tree)."
        )
    return predictions


def _extract_interval_bounds(predictions):
    """Return ``(lower, upper)`` series from a prediction frame, or ``(None, None)``.

    Looks for the canonical conformal / ``conf_int`` columns
    (``.pred_lower`` / ``.pred_upper``) first, then a few common aliases.
    """
    if predictions is None or not hasattr(predictions, "columns"):
        return None, None
    pairs = (
        (".pred_lower", ".pred_upper"),
        ("pred_lower", "pred_upper"),
        (".lower", ".upper"),
        ("lower", "upper"),
    )
    cols = set(predictions.columns)
    for lo, hi in pairs:
        if lo in cols and hi in cols:
            return predictions[lo], predictions[hi]
    return None, None


def _compute_fold_metrics(metric_fn, truth, estimate, train=None, lower=None, upper=None):
    """Call ``metric_fn(truth, estimate)`` threading optional kwargs.

    ``metric_set`` results and individual scale-free metrics accept a ``train``
    keyword; interval metrics accept ``lower`` / ``upper``. Plain metrics
    (rmse, mae, ...) do not. We only pass keywords the callable can accept
    so a mixed set never raises ``TypeError``.

    ``import inspect`` stays inside this function: the interval-bounds test
    execs the function body from an AST slice that does not include module
    imports.
    """
    import inspect

    kwargs = {}
    try:
        sig = inspect.signature(metric_fn)
        params = sig.parameters
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        params = {}
        accepts_var_kw = False

    def _accepts(name):
        return name in params or accepts_var_kw

    if train is not None and _accepts("train"):
        kwargs["train"] = train
    if lower is not None and upper is not None and (_accepts("lower") or _accepts("upper")):
        kwargs["lower"] = lower
        kwargs["upper"] = upper
    if kwargs:
        return metric_fn(truth, estimate, **kwargs)
    return metric_fn(truth, estimate)


def _split_member_indices(split):
    """Analysis and assessment index arrays for ``FoldContext``.

    ``RSplit`` stores them on the inner ``Split`` (``.split.in_id`` /
    ``.split.out_id``). Objects that already expose ``in_id`` / ``out_id``
    (including test doubles) are used as-is. Missing indices stay ``None``.
    """
    in_id = getattr(split, "in_id", None)
    out_id = getattr(split, "out_id", None)
    if in_id is None or out_id is None:
        inner = getattr(split, "split", None)
        if inner is not None:
            if in_id is None:
                in_id = getattr(inner, "in_id", None)
            if out_id is None:
                out_id = getattr(inner, "out_id", None)
    return in_id, out_id


def _finalize_saved_predictions(
    predictions, row_labels, split, test_data, outcome, parent_rows=True
):
    """Add the outcome column and map ``.row`` to the parent data row.

    ``row_labels`` are positions inside the fold's assessment frame
    (``RSplit.testing()`` resets the index). The outcome column holds the
    observed value for each saved prediction (as in R's ``tune``), and ``.row``
    becomes the row of the parent data the prediction belongs to (the split's
    ``out_id``). Both steps are skipped when the positions cannot be trusted
    (a raw-path model that forecasts past the assessment frame, a split that
    exposes no ``out_id``).
    """
    positions = list(row_labels)
    n_test = len(test_data)
    in_range = all(
        isinstance(pos, (int, np.integer)) and 0 <= int(pos) < n_test for pos in positions
    )
    if in_range and outcome and outcome in test_data.columns and outcome not in predictions.columns:
        predictions[outcome] = test_data[outcome].iloc[[int(p) for p in positions]].to_numpy()
    if parent_rows and in_range:
        _, out_id = _split_member_indices(split)
        if out_id is not None:
            source = np.asarray(out_id)
            if len(source) == n_test:
                positions = [int(source[int(p)]) for p in positions]
    predictions[".row"] = positions
    return predictions


def _fit_single_fold(
    workflow,
    split,
    fold_idx,
    metrics,
    save_pred,
    n_folds=1,
    *,
    resample_label=None,
    config_name="config_001",
    return_fit=False,
    parent_rows=True,
):
    """
    Fit workflow on a single fold.

    Helper function for parallel execution in fit_resamples.

    Args:
        workflow: Workflow to fit
        split: Train/test split
        fold_idx: Fold index
        metrics: Metric function or list
        save_pred: Whether to save predictions
        n_folds: Total number of folds in the CV scheme (used to build FoldContext)
        resample_label: Label written to ``.resample``. Defaults to ``Fold{n}``.
        config_name: Label written to ``.config``.
        return_fit: When True, also return the fitted workflow (4-tuple).

    Returns:
        Tuple of (metrics_df, predictions_df, error_msg), or a 4-tuple with the
        fitted workflow when ``return_fit`` is True.
    """
    from py_rsample import training, testing

    resample_id = resample_label if resample_label is not None else f"Fold{fold_idx+1:02d}"
    try:
        train_data = training(split)
        test_data = testing(split)

        # Build FoldContext so fold-aware recipe steps can adapt their behaviour
        from py_recipes.fold_context import FoldContext

        train_indices, test_indices = _split_member_indices(split)
        fold_ctx = FoldContext(
            fold_index=fold_idx,
            n_folds=n_folds,
            train_indices=train_indices,
            test_indices=test_indices,
        )

        # Fit workflow
        wf_fit = workflow.fit(train_data, _fold_context=fold_ctx)

        # Propagate fold context to the prepared recipe so bake() can stamp it
        # onto data.attrs as well (used by selection steps during prediction path).
        # Guard: wf_fit.pre is a PreparedRecipe only for recipe-based workflows;
        # for formula workflows it is a string, so we check for the attribute first.
        if (
            hasattr(wf_fit, "pre")
            and wf_fit.pre is not None
            and hasattr(wf_fit.pre, "fold_context")
        ):
            wf_fit.pre.fold_context = fold_ctx

        # Predict on test set
        predictions = _predict_fold(wf_fit, test_data)
        predictions = _attach_interval_bounds(wf_fit, test_data, predictions, metrics)

        # Calculate metrics
        outcome = _fold_outcome(workflow, wf_fit)

        metrics_df = pd.DataFrame()
        predictions_df = pd.DataFrame()

        # When a recipe drops rows (e.g. step_lag + step_naomit, step_rolling,
        # step_outlier(strategy='remove')) the prediction vector is SHORTER than
        # test_data, and predict() resets its own index to 0..len(preds)-1.  We
        # must recover the ORIGINAL row labels of the rows that survived baking so
        # that (a) truth is aligned to predictions for metrics, and (b) the
        # save_pred ".row" column is assigned a list whose length matches the
        # predictions (not the full test_data.index, which would raise
        # "Length of values (N) does not match length of index (M)" and silently
        # fail every fold -> zero CV metrics).
        from py_recipes.recipe import PreparedRecipe

        surviving_row_labels = None
        if (
            len(predictions) < len(test_data)
            and hasattr(wf_fit, "pre")
            and isinstance(wf_fit.pre, PreparedRecipe)
        ):
            # Bake WITHOUT outcome to avoid normalising the truth vector; the
            # baked index carries the original labels of the surviving rows.
            test_pred_only = (
                test_data.drop(columns=[outcome], errors="ignore") if outcome else test_data
            )
            baked_test = wf_fit.pre.bake(test_pred_only)
            if len(baked_test) == len(predictions):
                surviving_row_labels = baked_test.index

        if outcome and outcome in test_data.columns:
            estimate = predictions[".pred"]

            # Index-based truth alignment: use the index that the recipe preserved
            # so that rows dropped anywhere (start, interior, or arbitrary) are
            # always correctly matched to their predictions.
            from .parallel_utils import align_truth_to_baked

            if surviving_row_labels is not None:
                # align by the surviving index
                truth = align_truth_to_baked(test_data, baked_test, outcome)
            else:
                truth = test_data[outcome].reset_index(drop=True)

            # Guard the case index-based alignment does not cover: a raw-path TS
            # model may forecast MORE steps than there are test rows, leaving
            # truth/estimate with different lengths. Trim to their common prefix
            # so metrics are computed on aligned vectors instead of crashing the
            # fold. No-op when lengths already match (the corrected paths above).
            truth, estimate = _guard_truth_estimate_lengths(truth, estimate)

            # Pull the fold's training-outcome series for scale-free TS metrics
            # (mase/rmsse). Threaded through metric_set; ignored by other metrics.
            train_outcome = _extract_train_outcome(train_data, outcome)
            lower, upper = _extract_interval_bounds(predictions)
            if lower is not None and upper is not None and len(lower) != len(estimate):
                n = min(len(lower), len(estimate))
                lower = lower.iloc[:n] if hasattr(lower, "iloc") else lower[:n]
                upper = upper.iloc[:n] if hasattr(upper, "iloc") else upper[:n]

            # Compute metrics
            if _is_classification_fit(wf_fit):
                metric_results = _score_classification_fold(
                    (
                        metrics
                        if metrics is not None
                        else _default_metric_set_for_mode("classification")
                    ),
                    truth,
                    predictions,
                    train_outcome,
                )
            elif metrics is None:
                from py_yardstick import metric_set, rmse, mae, r_squared

                metric_fn = metric_set(rmse, mae, r_squared)
                metric_results = _compute_fold_metrics(
                    metric_fn, truth, estimate, train_outcome, lower, upper
                )
            elif callable(metrics):
                metric_results = _compute_fold_metrics(
                    metrics, truth, estimate, train_outcome, lower, upper
                )
            else:
                from py_yardstick import metric_set

                metric_fn = metric_set(*metrics)
                metric_results = _compute_fold_metrics(
                    metric_fn, truth, estimate, train_outcome, lower, upper
                )

            # Add fold identifier
            metric_results[".resample"] = resample_id
            metric_results[".config"] = config_name
            metrics_df = metric_results

        # Save predictions if requested
        if save_pred:
            predictions[".resample"] = resample_id
            predictions[".config"] = config_name
            # The ".row" column records each prediction's row position inside its
            # fold's assessment frame (RSplit.testing() resets the index, so it
            # restarts at 0 in every fold; it is NOT a row label of the parent
            # data -- last_fit maps it through out_id).  It MUST be the same
            # length as ``predictions``; using
            # the full ``test_data.index`` breaks whenever a recipe dropped rows
            # (3 preds vs 6 test rows -> "Length of values (6) does not match
            # length of index (3)") and fails the whole fold.
            if surviving_row_labels is not None:
                row_labels = list(surviving_row_labels)
            elif len(predictions) == len(test_data):
                row_labels = test_data.index.tolist()
            else:
                # No recipe metadata to recover the surviving labels: fall back to
                # the (reset) prediction index so the assignment is always
                # length-consistent rather than crashing the fold.
                row_labels = list(predictions.index)
            predictions = _finalize_saved_predictions(
                predictions, row_labels, split, test_data, outcome, parent_rows=parent_rows
            )
            predictions_df = predictions

        if return_fit:
            return (metrics_df, predictions_df, None, wf_fit)
        return (metrics_df, predictions_df, None)

    except Exception as e:
        error_msg = f"Fold {fold_idx+1} failed with error: {str(e)}"
        if return_fit:
            return (pd.DataFrame(), pd.DataFrame(), error_msg, None)
        return (pd.DataFrame(), pd.DataFrame(), error_msg)


def _fit_single_config_fold(
    workflow, params, config_name, split, fold_idx, metrics, save_pred, n_folds=1, label_idx=None
):
    """
    Fit workflow with specific parameters on a single fold.

    Helper function for parallel execution in tune_grid.

    Args:
        workflow: Base workflow
        params: Parameter dictionary
        config_name: Configuration name
        split: Train/test split
        fold_idx: Fold index (positional within the passed resample list; drives
            ``FoldContext.fold_index``)
        metrics: Metric function or list
        save_pred: Whether to save predictions
        n_folds: Total number of folds in the CV scheme (used to build FoldContext)
        label_idx: Index used to build the ``.resample`` label
            (``Fold{label_idx + 1:02d}``). Defaults to ``fold_idx`` when ``None``.
            Racing methods set this to the resample's TRUE position so each
            post-burn-in fold gets a unique label instead of collapsing to ``Fold01``.
            Decoupled from ``fold_idx`` so the FoldContext positional index is never
            perturbed by the racing offset.

    Returns:
        Tuple of (metrics_df, predictions_df, error_msg)
    """
    if label_idx is None:
        label_idx = fold_idx
    from py_rsample import training, testing

    try:
        # Update workflow with current parameters
        current_wf = _update_workflow_params(workflow, params)

        train_data = training(split)
        test_data = testing(split)

        # Build FoldContext so fold-aware recipe steps can adapt their behaviour
        from py_recipes.fold_context import FoldContext

        train_indices, test_indices = _split_member_indices(split)
        fold_ctx = FoldContext(
            fold_index=fold_idx,
            n_folds=n_folds,
            train_indices=train_indices,
            test_indices=test_indices,
        )

        # Fit and predict
        wf_fit = current_wf.fit(train_data, _fold_context=fold_ctx)
        predictions = _predict_fold(wf_fit, test_data)
        predictions = _attach_interval_bounds(wf_fit, test_data, predictions, metrics)

        # Calculate metrics
        metrics_df = pd.DataFrame()
        predictions_df = pd.DataFrame()

        # Get outcome column name from preprocessor
        outcome = _fold_outcome(current_wf, wf_fit)

        # Recover the original labels of the rows that survived recipe baking so
        # that truth aligns to predictions and the save_pred ".row" column is
        # length-consistent.  See _fit_single_fold for the full rationale (a
        # row-dropping recipe otherwise raises "Length of values (N) does not
        # match length of index (M)" and silently fails every fold).
        from py_recipes.recipe import PreparedRecipe

        surviving_row_labels = None
        if (
            len(predictions) < len(test_data)
            and hasattr(wf_fit, "pre")
            and isinstance(wf_fit.pre, PreparedRecipe)
        ):
            test_pred_only = (
                test_data.drop(columns=[outcome], errors="ignore") if outcome else test_data
            )
            baked_test = wf_fit.pre.bake(test_pred_only)
            if len(baked_test) == len(predictions):
                surviving_row_labels = baked_test.index

        if outcome and outcome in test_data.columns:
            estimate = predictions[".pred"]

            # Index-based truth alignment: use the index that the recipe preserved
            # so that rows dropped anywhere (start, interior, or arbitrary) are
            # always correctly matched to their predictions.
            from .parallel_utils import align_truth_to_baked

            if surviving_row_labels is not None:
                truth = align_truth_to_baked(test_data, baked_test, outcome)
            else:
                truth = test_data[outcome].reset_index(drop=True)

            # Guard the case index-based alignment does not cover: a raw-path TS
            # model may forecast MORE steps than there are test rows, leaving
            # truth/estimate with different lengths. Trim to their common prefix
            # so metrics are computed on aligned vectors instead of crashing the
            # fold. No-op when lengths already match (the corrected paths above).
            truth, estimate = _guard_truth_estimate_lengths(truth, estimate)

            # Pull the fold's training-outcome series for scale-free TS metrics
            # (mase/rmsse). Threaded through metric_set; ignored by other metrics.
            train_outcome = _extract_train_outcome(train_data, outcome)
            lower, upper = _extract_interval_bounds(predictions)
            if lower is not None and upper is not None and len(lower) != len(estimate):
                n = min(len(lower), len(estimate))
                lower = lower.iloc[:n] if hasattr(lower, "iloc") else lower[:n]
                upper = upper.iloc[:n] if hasattr(upper, "iloc") else upper[:n]

            # Compute metrics
            if _is_classification_fit(wf_fit):
                metric_results = _score_classification_fold(
                    (
                        metrics
                        if metrics is not None
                        else _default_metric_set_for_mode("classification")
                    ),
                    truth,
                    predictions,
                    train_outcome,
                )
            elif metrics is None:
                from py_yardstick import metric_set, rmse, mae, r_squared

                metric_fn = metric_set(rmse, mae, r_squared)
                metric_results = _compute_fold_metrics(
                    metric_fn, truth, estimate, train_outcome, lower, upper
                )
            elif callable(metrics):
                metric_results = _compute_fold_metrics(
                    metrics, truth, estimate, train_outcome, lower, upper
                )
            else:
                from py_yardstick import metric_set

                metric_fn = metric_set(*metrics)
                metric_results = _compute_fold_metrics(
                    metric_fn, truth, estimate, train_outcome, lower, upper
                )

            metric_results[".resample"] = f"Fold{label_idx+1:02d}"
            metric_results[".config"] = config_name
            metrics_df = metric_results
        else:
            return (pd.DataFrame(), pd.DataFrame(), None)

        # Save predictions
        if save_pred:
            predictions[".resample"] = f"Fold{label_idx+1:02d}"
            predictions[".config"] = config_name
            if surviving_row_labels is not None:
                row_labels = list(surviving_row_labels)
            elif len(predictions) == len(test_data):
                row_labels = test_data.index.tolist()
            else:
                row_labels = list(predictions.index)
            predictions = _finalize_saved_predictions(
                predictions, row_labels, split, test_data, outcome
            )
            predictions_df = predictions

        return (metrics_df, predictions_df, None)

    except Exception as e:
        error_msg = f"Config {config_name}, Fold {fold_idx+1} failed: {str(e)}"
        return (pd.DataFrame(), pd.DataFrame(), error_msg)


def _update_workflow_params(workflow, params: Dict[str, Any]):
    """
    Update workflow parameters.

    Creates a new workflow with updated parameter values.

    Args:
        workflow: Original workflow
        params: Dictionary of parameter values

    Returns:
        Updated workflow
    """
    # Recipe keys (recipe_{index}_{field}) update a copied recipe. Everything
    # else is a model-spec arg. The original workflow is not mutated.
    model_params: Dict[str, Any] = {}
    recipe_updates: Dict[int, Dict[str, Any]] = {}
    for key, value in params.items():
        parsed = _split_recipe_param_key(key)
        if parsed is None:
            model_params[key] = value
        else:
            index, attr = parsed
            if attr in INT_PARAMS:
                value = _coerce_integral(value)
            recipe_updates.setdefault(index, {})[attr] = value

    # Get model spec
    spec = workflow.spec

    # Handle both dictionary/mappingproxy and tuple formats for spec.args
    from collections.abc import Mapping

    if isinstance(spec.args, Mapping):
        # Modern format: spec.args is a dict or MappingProxyType
        new_args = dict(spec.args)
        for key, value in model_params.items():
            new_args[key] = value
    else:
        # Legacy/test format: spec.args is tuple of tuples
        new_args = []
        for key, value in spec.args:
            if key in model_params:
                new_args.append((key, model_params[key]))
            else:
                new_args.append((key, value))

        # Add any new parameters
        for key, value in model_params.items():
            if key not in [k for k, _ in spec.args]:
                new_args.append((key, value))

        new_args = tuple(new_args)

    # Create new spec
    from dataclasses import is_dataclass, replace

    new_spec = replace(spec, args=new_args)
    new_preprocessor = None
    if recipe_updates:
        preprocessor = getattr(workflow, "preprocessor", None)
        steps = getattr(preprocessor, "steps", None)
        if not isinstance(steps, list):
            raise ValueError(
                "tune() produced recipe parameters but the workflow has no recipe steps"
            )
        new_steps = []
        for index, step in enumerate(steps):
            updates = recipe_updates.get(index)
            if not updates:
                new_steps.append(step)
                continue
            if is_dataclass(step):
                new_steps.append(replace(step, **updates))
            else:
                raise TypeError(
                    "Cannot apply recipe tuning to non-dataclass step "
                    "{0} at index {1}".format(type(step).__name__, index)
                )
        missing = sorted(index for index in recipe_updates if index >= len(steps) or index < 0)
        if missing:
            raise ValueError(
                "recipe tuning index out of range for {0} steps: {1}".format(len(steps), missing)
            )
        new_preprocessor = replace(preprocessor, steps=new_steps)

    # Create new workflow with updated spec (and recipe, when tuned)
    if new_preprocessor is None:
        new_wf = replace(workflow, spec=new_spec)
    else:
        new_wf = replace(workflow, spec=new_spec, preprocessor=new_preprocessor)

    return new_wf


def finalize_workflow(workflow, best_params: Dict[str, Any]):
    """
    Finalize a workflow with the best parameters.

    Args:
        workflow: Original workflow with tune() placeholders
        best_params: Dictionary or one-row DataFrame of best parameter values.
            ``tune()`` ids are accepted as well as argument names.

    Returns:
        Finalized workflow ready for fitting

    Examples:
        >>> results = tune_grid(wf, folds, grid=grid)
        >>> best = results.select_best('rmse', maximize=False)
        >>> final_wf = finalize_workflow(wf, best)
        >>> final_fit = final_wf.fit(train_data)
    """
    # Imported here so py_tune.finalize can import this module's helpers
    # without a cycle while the package is loading.
    from .finalize import finalize_workflow as _finalize_workflow

    return _finalize_workflow(workflow, best_params)
