"""
Hyperparameter tuning and multi-workflow comparison tools.

Provides tools for tuning model hyperparameters via grid/random/racing/Bayesian
search and comparing multiple model specifications side-by-side.
"""

import logging
from typing import Literal, Optional

import numpy as np
import pandas as pd
from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.serialization import dataframe_to_markdown
from py_mcp.server import mcp
from py_mcp.tools.model_params import build_model_spec


def _import_metric_func(name):
    # Lazy import to break circular dependency:
    # py_mcp.tools.modeling → py_mcp.server → py_mcp.tools.tuning.
    from py_mcp.tools.modeling import _import_metric_func as _impl

    return _impl(name)


def _import_model_func(model_type):
    from py_mcp.tools.modeling import _import_model_func as _impl

    return _impl(model_type)


logger = logging.getLogger("py_mcp.tools.tuning")

# Back-compat alias derived from the shared direction table. Direction itself is
# resolved by ``_is_minimize`` via ``py_yardstick.resolve_metric_direction``.
from py_yardstick.directions import BUILTIN_METRIC_DIRECTIONS as _BUILTIN_DIRECTIONS

_MINIMIZE_METRICS = frozenset(n for n, d in _BUILTIN_DIRECTIONS.items() if d == "minimize")

# Default param_info grids keyed by model_type.
# Uses the param_info format expected by grid_regular() / tune_grid():
#   'values' → explicit list, 'range' → (min, max) with optional 'trans'/'type'
DEFAULT_PARAM_INFO = {
    "linear_reg": {
        "penalty": {"values": [0.001, 0.01, 0.1, 1.0]},
    },
    "boost_tree": {
        "trees": {"values": [50, 100, 200]},
        "tree_depth": {"values": [3, 5, 7]},
        "learn_rate": {"values": [0.01, 0.1, 0.3]},
    },
    "rand_forest": {
        "trees": {"values": [100, 200, 500]},
        "mtry": {"values": [2, 3, 5]},
    },
    "decision_tree": {
        "tree_depth": {"values": [3, 5, 10, 15]},
    },
    "svm_rbf": {
        "cost": {"values": [0.1, 1.0, 10.0]},
        "rbf_sigma": {"values": [0.01, 0.1, 1.0]},
    },
}


# Upper bounds on the tuning knobs (F-6). One call must not be able to queue an
# unbounded search; the computation timeout is the second line of defence.
TUNING_LIMITS = {
    "cv_folds": (2, 20),
    "race_burn_in": (2, 20),
    "bayes_n_initial": (1, 50),
    "bayes_n_iter": (1, 200),
    "genetic_population_size": (2, 200),
    "genetic_n_generations": (1, 100),
    "sim_anneal_max_iter": (1, 500),
    # run_nested_tuning: outer x inner folds multiply the number of tuning runs
    "outer_folds": (2, 10),
    "inner_folds": (2, 10),
    "random_size": (1, 100),
}
MAX_GRID_CONFIGS = 500


# compare_workflows fits every spec on every fold inside one call.
MAX_COMPARE_MODELS = 20


def _check_tuning_limits(values: dict) -> None:
    """Raise a clear MCPToolError for any knob outside TUNING_LIMITS."""
    for name, value in values.items():
        lo, hi = TUNING_LIMITS[name]
        if not isinstance(value, int) or isinstance(value, bool) or not lo <= value <= hi:
            raise MCPToolError(
                f"{name}={value!r} is out of range",
                f"{name} must be an integer between {lo} and {hi}",
                "Lower the search size; the server also stops any tune that exceeds "
                "COMPUTATION_TIMEOUT_SECONDS",
            )


def _check_grid_size(param_grid: dict | None) -> None:
    if not param_grid:
        return
    n = 1
    for name, vals in param_grid.items():
        if not isinstance(vals, (list, tuple)) or len(vals) == 0:
            raise MCPToolError(
                f"param_grid['{name}'] must be a non-empty list of values",
                f"Got {vals!r}",
                'Example: param_grid={"penalty": [0.01, 0.1, 1.0]}',
            )
        n *= len(vals)
    if n > MAX_GRID_CONFIGS:
        raise MCPToolError(
            f"param_grid has {n} combinations",
            f"At most {MAX_GRID_CONFIGS} parameter combinations are allowed per call",
            "Use fewer values per parameter, or method='bayes'/'random' with ranges",
        )


def _is_minimize(metric_name: str) -> bool:
    """Return True if the metric should be minimized.

    Delegates to ``py_yardstick.resolve_metric_direction`` (registry, metric
    ``.direction`` attribute, shared table) so MCP tools rank metrics the same
    way as py_tune, py_workflowsets and py_backtest. Unknown names minimise
    with a ``UserWarning``; target-valued metrics raise ``ValueError``.
    """
    from py_yardstick.directions import resolve_metric_direction

    return resolve_metric_direction(metric_name) == "minimize"


def _build_cv(train_df: pd.DataFrame, cv_folds: int, date_column: Optional[str]):
    """Build cross-validation splits from training data.

    Returns an iterable of splits (VFoldCV or TimeSeriesCV).
    """
    if date_column:
        from py_rsample.time_series_cv import time_series_cv

        n = len(train_df)
        # Allocate ~20% of data per assessment window; initial gets the rest
        assess = max(1, n // (cv_folds + 1))
        initial = max(assess, n - assess * cv_folds)
        return time_series_cv(
            train_df,
            date_column=date_column,
            initial=initial,
            assess=assess,
            slice_limit=cv_folds,
        )
    else:
        from py_rsample.vfold_cv import vfold_cv

        return vfold_cv(train_df, v=cv_folds, seed=42)


def _split_train_test(df: pd.DataFrame, test_prop: float, date_column: Optional[str]):
    """Split data into train/test, respecting time ordering if date_column given."""
    if date_column:
        from py_rsample.initial_split import initial_time_split

        split = initial_time_split(df, prop=1 - test_prop, date_column=date_column)
        return split.training(), split.testing()
    else:
        n = int(len(df) * (1 - test_prop))
        return df.iloc[:n].copy(), df.iloc[n:].copy()


def _param_grid_to_dataframe(param_grid: dict) -> pd.DataFrame:
    """Convert a simple dict of lists to a grid DataFrame with .config column.

    Input:  {"trees": [50, 100], "tree_depth": [3, 5]}
    Output: DataFrame with all combinations + .config column
    """
    import itertools

    keys = list(param_grid.keys())
    combos = list(itertools.product(*[param_grid[k] for k in keys]))
    grid_df = pd.DataFrame(combos, columns=keys)
    grid_df[".config"] = [f"config_{i + 1:03d}" for i in range(len(grid_df))]
    return grid_df


def _param_grid_to_param_info(param_grid: dict) -> dict:
    """Convert a simple {name: [values]} dict to param_info format for tune_grid."""
    return {name: {"values": vals} for name, vals in param_grid.items()}


def _ensure_range_param_info(param_info: dict) -> dict:
    """Convert values-based param_info to range-based for Bayesian optimization.

    Bayesian optimization needs continuous ranges, not discrete value lists.
    Converts {"values": [0.01, 0.1, 1.0]} → {"range": (0.01, 1.0)}.
    If param_info already has "range", passes through unchanged.
    """
    result = {}
    for name, spec in param_info.items():
        if "range" in spec:
            result[name] = spec
        elif "values" in spec:
            vals = spec["values"]
            if len(vals) >= 2:
                result[name] = {
                    "range": (min(vals), max(vals)),
                }
                # Detect integer params (all values are int)
                if all(isinstance(v, int) for v in vals):
                    result[name]["type"] = "int"
            else:
                result[name] = spec
        else:
            result[name] = spec
    return result


# ============================================================================
# Tool 1: tune_hyperparameters
# ============================================================================


@mcp.tool()
@handle_tool_error
def tune_hyperparameters(
    ctx: Context,
    dataset_id: str,
    formula: str,
    model_type: str,
    engine: str = "sklearn",
    param_grid: dict | None = None,
    method: Literal[
        "grid", "random", "race_anova", "bayes", "resamples", "genetic", "sim_anneal"
    ] = "grid",
    cv_folds: int = 5,
    metric: str = "rmse",
    date_column: str | None = None,
    test_prop: float = 0.2,
    race_burn_in: int = 3,
    bayes_n_initial: int = 5,
    bayes_n_iter: int = 25,
    genetic_population_size: int = 30,
    genetic_n_generations: int = 15,
    sim_anneal_max_iter: int = 50,
    sim_anneal_initial_temp: float = 1.0,
) -> str:
    """Tune model hyperparameters with cross-validation.

    Use after identifying a promising model to optimize its parameters. Run
    build_and_fit_workflow or compare_workflows first to select the best
    model type.

    Creates a workflow with the given formula and model, then searches over the
    parameter grid using the specified tuning method.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    formula : str
        R-style formula, e.g. "y ~ x1 + x2" or "y ~ .".
    model_type : str
        Model type name, e.g. "linear_reg", "boost_tree", "rand_forest".
    engine : str
        Engine backend, e.g. "sklearn", "xgboost", "lightgbm".
    param_grid : dict, optional
        Parameter grid as {param_name: [values]}.
        Example: {"trees": [50, 100, 200], "tree_depth": [3, 5, 7]}.
        If omitted, a sensible default grid is used for the model type.
        Not required for method="resamples".
    method : str
        Tuning method:
        - "grid": Exhaustive grid search
        - "random": Random search (samples from parameter space)
        - "race_anova": Racing with ANOVA elimination (faster than grid)
        - "bayes": Bayesian optimization with Gaussian Process surrogate
        - "resamples": CV evaluation only (no tuning, ignores param_grid)
        - "genetic": Genetic algorithm with population-based evolutionary search
        - "sim_anneal": Simulated annealing sequential search
    cv_folds : int
        Number of cross-validation folds (default 5).
    metric : str
        Metric to optimize, e.g. "rmse", "mae", "r_squared" (default "rmse").
    date_column : str, optional
        Date column for time series cross-validation.
    test_prop : float
        Proportion reserved for test holdout (default 0.2).
    race_burn_in : int
        Racing ANOVA: initial resamples before elimination (default 3).
    bayes_n_initial : int
        Bayesian: initial random samples before optimization (default 5).
    bayes_n_iter : int
        Bayesian: optimization iterations after initial sampling (default 25).
    genetic_population_size : int
        Genetic: individuals per generation (default 30).
    genetic_n_generations : int
        Genetic: maximum generations (default 15).
    sim_anneal_max_iter : int
        Simulated annealing: maximum iterations (default 50).
    sim_anneal_initial_temp : float
        Simulated annealing: starting temperature (default 1.0).

    Returns
    -------
    str
        Markdown summary with best parameters, top configurations, and CV metrics.
    """
    _check_tuning_limits(
        {
            "cv_folds": cv_folds,
            "race_burn_in": race_burn_in,
            "bayes_n_initial": bayes_n_initial,
            "bayes_n_iter": bayes_n_iter,
            "genetic_population_size": genetic_population_size,
            "genetic_n_generations": genetic_n_generations,
            "sim_anneal_max_iter": sim_anneal_max_iter,
        }
    )
    _check_grid_size(param_grid)
    valid_methods = ("grid", "random", "race_anova", "bayes", "resamples", "genetic", "sim_anneal")
    if method not in valid_methods:
        raise MCPToolError(
            f"Unknown tuning method '{method}'",
            "Valid methods: 'grid', 'random', 'race_anova', 'bayes', 'resamples', 'genetic', 'sim_anneal'",
            "Use 'grid' for exhaustive search, 'bayes'/'genetic' for efficient optimization, 'resamples' for CV-only evaluation",
        )
    if method == "race_anova" and cv_folds <= race_burn_in:
        # Racing evaluates every configuration on the first race_burn_in folds
        # and needs at least one further fold to eliminate anything.
        raise MCPToolError(
            f"method='race_anova' needs cv_folds > race_burn_in "
            f"(got cv_folds={cv_folds}, race_burn_in={race_burn_in})",
            f"Racing needs at least {race_burn_in + 1} folds when race_burn_in={race_burn_in}",
            f"Set cv_folds to at least {race_burn_in + 1}, lower race_burn_in to at most "
            f"{max(cv_folds - 1, 1)}, or use method='grid'",
        )

    df = ctx.lifespan_context.datasets.get(dataset_id)

    # Validate the model type and resolve the grid here (cheap, clear errors)
    # before paying for a worker process.
    _import_model_func(model_type)
    if method != "resamples" and param_grid is None and model_type not in DEFAULT_PARAM_INFO:
        raise MCPToolError(
            f"No default parameter grid for model_type '{model_type}'",
            "Supply param_grid explicitly",
            f'Example: param_grid={{"penalty": [0.01, 0.1, 1.0]}}',
        )

    # The search itself runs in a killable worker process bounded by
    # COMPUTATION_TIMEOUT_SECONDS (a thread could not be stopped).
    # Progress notifications (elapsed time against the budget) and client
    # cancellation, which terminates the worker (F-31).
    from py_mcp.progress import mcp_progress
    from py_mcp.timeouts import current_timeout_seconds, run_with_timeout

    on_progress, heartbeat = mcp_progress(ctx, "tune_hyperparameters")
    on_progress(
        0.0, current_timeout_seconds() or None, f"tune_hyperparameters: starting {method} search"
    )
    return run_with_timeout(
        _run_tuning,
        dict(
            df=df,
            formula=formula,
            model_type=model_type,
            engine=engine,
            param_grid=param_grid,
            method=method,
            cv_folds=cv_folds,
            metric=metric,
            date_column=date_column,
            test_prop=test_prop,
            race_burn_in=race_burn_in,
            bayes_n_initial=bayes_n_initial,
            bayes_n_iter=bayes_n_iter,
            genetic_population_size=genetic_population_size,
            genetic_n_generations=genetic_n_generations,
            sim_anneal_max_iter=sim_anneal_max_iter,
            sim_anneal_initial_temp=sim_anneal_initial_temp,
        ),
        tool_name="tune_hyperparameters",
        on_progress=on_progress,
        heartbeat=heartbeat,
    )


def _run_tuning(
    df: pd.DataFrame,
    formula: str,
    model_type: str,
    engine: str,
    param_grid: dict | None,
    method: str,
    cv_folds: int,
    metric: str,
    date_column: str | None,
    test_prop: float,
    race_burn_in: int,
    bayes_n_initial: int,
    bayes_n_iter: int,
    genetic_population_size: int,
    genetic_n_generations: int,
    sim_anneal_max_iter: int,
    sim_anneal_initial_temp: float,
) -> str:
    """Run the tuning search and format the Markdown result.

    Module-level (picklable) so ``run_with_timeout`` can execute it in a worker
    process. Arguments were validated by ``tune_hyperparameters``.
    """
    # 2. Split train/test
    train_df, test_df = _split_train_test(df, test_prop, date_column)

    # 3. Validate model type exists (early check before grid resolution)
    model_func = _import_model_func(model_type)

    # 4. Resolve param grid (not needed for "resamples" method)
    if method == "resamples":
        param_info = None
    elif param_grid is None:
        param_info = DEFAULT_PARAM_INFO.get(model_type)
        if param_info is None:
            raise MCPToolError(
                f"No default parameter grid for model_type '{model_type}'",
                "Supply param_grid explicitly",
                f'Example: param_grid={{"penalty": [0.01, 0.1, 1.0]}}',
            )
    else:
        param_info = _param_grid_to_param_info(param_grid)

    # 5. Create model spec with tune() markers for tunable parameters
    #    tune() markers signal which parameters are subject to tuning.
    #    _update_workflow_params in py_tune replaces these with grid values.
    try:
        from py_tune.tune import tune as _tune

        tune_kwargs = {}
        if param_info:
            for param_name in param_info:
                tune_kwargs[param_name] = _tune(id=param_name)
        spec = model_func(engine=engine, **tune_kwargs)
    except Exception as exc:
        # Fallback: some model functions have validation that rejects tune()
        # objects (e.g., numeric comparisons). Create without markers — the
        # tune machinery will still inject grid values via _update_workflow_params.
        try:
            spec = model_func(engine=engine)
        except Exception as inner_exc:
            raise MCPToolError(
                f"Failed to create {model_type} with engine={engine}",
                str(inner_exc),
                "Check model_type and engine are valid",
            ) from inner_exc

    # 6. Build workflow
    from py_workflows.workflow import Workflow

    wf = Workflow().add_formula(formula).add_model(spec)

    # 6. Build CV splits
    cv = _build_cv(train_df, cv_folds, date_column)

    # 7. Build metric set
    from py_yardstick.metrics import metric_set

    metric_func = _import_metric_func(metric)
    ms = metric_set(metric_func)

    # 8. Run tuning
    try:
        if method == "grid":
            from py_tune.tune import tune_grid

            grid_df = _param_grid_to_dataframe(
                {k: v.get("values", []) for k, v in param_info.items() if "values" in v}
            )
            # Fallback: if param_info uses range, use tune_grid with param_info
            if grid_df.empty or len(grid_df.columns) <= 1:
                results = tune_grid(wf, resamples=cv, grid=3, param_info=param_info, metrics=ms)
            else:
                results = tune_grid(wf, resamples=cv, grid=grid_df, metrics=ms)
        elif method == "random":
            from py_tune.tune import tune_random

            results = tune_random(
                wf,
                resamples=cv,
                param_info=param_info,
                size=10,
                metrics=ms,
                seed=42,
            )
        elif method == "race_anova":
            from py_tune.tune_race_anova import tune_race_anova
            from py_tune.racing import control_race

            ctrl = control_race(burn_in=race_burn_in, alpha=0.05)
            grid_df = _param_grid_to_dataframe(
                {k: v.get("values", []) for k, v in param_info.items() if "values" in v}
            )
            if grid_df.empty or len(grid_df.columns) <= 1:
                results = tune_race_anova(
                    wf,
                    resamples=cv,
                    grid=3,
                    param_info=param_info,
                    metrics=ms,
                    control=ctrl,
                )
            else:
                results = tune_race_anova(
                    wf,
                    resamples=cv,
                    grid=grid_df,
                    metrics=ms,
                    control=ctrl,
                )
        elif method == "bayes":
            from py_tune.bayes import tune_bayes, control_bayes

            ctrl = control_bayes(n_initial=bayes_n_initial, n_iter=bayes_n_iter)
            bayes_info = _ensure_range_param_info(param_info)
            results = tune_bayes(
                wf,
                resamples=cv,
                param_info=bayes_info,
                metrics=ms,
                control=ctrl,
            )
        elif method == "genetic":
            from py_tune.genetic import tune_genetic, control_genetic

            ctrl = control_genetic(
                population_size=genetic_population_size,
                n_generations=genetic_n_generations,
            )
            genetic_info = _ensure_range_param_info(param_info)
            results = tune_genetic(
                wf,
                resamples=cv,
                param_info=genetic_info,
                metrics=ms,
                control=ctrl,
                seed=42,
            )
        elif method == "sim_anneal":
            from py_tune.sim_anneal import tune_sim_anneal, control_sim_anneal

            ctrl = control_sim_anneal(
                initial_temp=sim_anneal_initial_temp,
                max_iter=sim_anneal_max_iter,
            )
            sa_info = _ensure_range_param_info(param_info)
            results = tune_sim_anneal(
                wf,
                resamples=cv,
                param_info=sa_info,
                metrics=ms,
                control=ctrl,
            )
        elif method == "resamples":
            from py_tune.tune import fit_resamples

            results = fit_resamples(wf, resamples=cv, metrics=ms)
        else:
            raise MCPToolError(
                f"Unknown tuning method '{method}'",
                "Valid methods: 'grid', 'random', 'race_anova', 'bayes', 'resamples', 'genetic', 'sim_anneal'",
                "Use 'grid' for exhaustive search, 'bayes'/'genetic' for efficient optimization, 'resamples' for CV-only evaluation",
            )
    except MCPToolError:
        raise
    except Exception as exc:
        raise MCPToolError(
            f"Tuning failed for {model_type}/{engine}",
            str(exc),
            "Check that param_grid values are compatible with the model",
        ) from exc

    # 9. Extract best results
    maximize = not _is_minimize(metric)

    if method == "resamples":
        # No hyperparameter tuning — just show CV metrics
        metrics_df = results.collect_metrics()
        parts = [
            "### Cross-Validation Results (fit_resamples)",
            "",
            f"**Model**: {model_type} / {engine}",
            f"**Formula**: `{formula}`",
            f"**Method**: resamples (no tuning)",
            f"**CV folds**: {cv_folds} | **Metric**: {metric}",
            f"**Train rows**: {len(train_df)} | **Test rows**: {len(test_df)}",
            "",
            "#### CV Metrics",
            dataframe_to_markdown(metrics_df),
        ]
        return "\n".join(parts)

    best_df = results.show_best(metric=metric, n=5, maximize=maximize)
    best_params = results.select_best(metric=metric, maximize=maximize)

    # 10. Build response
    n_configs = len(results.grid) if hasattr(results, "grid") and results.grid is not None else "?"
    parts = [
        "### Hyperparameter Tuning Results",
        "",
        f"**Model**: {model_type} / {engine}",
        f"**Formula**: `{formula}`",
        f"**Method**: {method} search",
        f"**CV folds**: {cv_folds} | **Metric**: {metric}",
        f"**Configurations tested**: {n_configs}",
        f"**Train rows**: {len(train_df)} | **Test rows**: {len(test_df)}",
        "",
        "#### Best Parameters",
        "",
    ]

    for k, v in best_params.items():
        parts.append(f"- **{k}**: {v}")

    parts.append("")
    parts.append("#### Top 5 Configurations")
    parts.append(dataframe_to_markdown(best_df))

    parts.append("")
    parts.extend(
        _held_out_test_section(wf, best_params, best_df, train_df, test_df, formula, metric, ms)
    )

    return "\n".join(parts)


def _held_out_test_section(wf, best_params, best_df, train_df, test_df, formula, metric, ms):
    """Refit the selected configuration on the training rows and score the test split.

    The inner CV score of the winning configuration is the value that was
    optimised, so it is optimistically biased as a performance estimate. The
    test split was never seen during tuning, so its score is not. Both are
    reported, each labelled, so existing readers of the CV tables are unaffected.
    """
    lines = ["#### Held-out Test Performance", ""]
    cv_score = None
    if best_df is not None and len(best_df) > 0 and "mean" in best_df.columns:
        cv_score = best_df["mean"].iloc[0]
    if cv_score is not None and pd.notna(cv_score):
        lines.append(f"- **Inner CV {metric} (best config)**: {float(cv_score):.6g}")

    if test_df is None or len(test_df) == 0:
        lines.append(f"- **Held-out test {metric}**: unavailable (test split is empty)")
        return lines

    try:
        from py_tune.tune import finalize_workflow

        outcome = formula.split("~", 1)[0].strip()
        final_fit = finalize_workflow(wf, best_params).fit(train_df)
        truth = test_df[outcome].reset_index(drop=True)
        from py_tune.tune import (
            _is_classification_fit,
            _predict_fold,
            _score_classification_fold,
        )

        if _is_classification_fit(final_fit):
            # Same scoring as the tuning folds: class metrics on the predicted
            # class, probability metrics on the positive-class probability.
            # The default numeric predict() gives logistic_reg a probability,
            # which class metrics scored as 0.
            preds = _predict_fold(final_fit, test_df)
            scored = _score_classification_fold(ms, truth, preds, train_df[outcome])
        else:
            preds = final_fit.predict(test_df)
            pred_col = ".pred" if ".pred" in preds.columns else ".pred_class"
            estimate = preds[pred_col].reset_index(drop=True)
            from py_mcp.tools.modeling import _call_metric_set

            scored = _call_metric_set(ms, truth, estimate, train=train_df[outcome])
        row = scored[scored["metric"] == metric] if "metric" in scored.columns else scored
        test_score = float(row["value"].iloc[0])
    except Exception as exc:  # report, do not fail the whole tuning response
        lines.append(f"- **Held-out test {metric}**: unavailable ({type(exc).__name__}: {exc})")
        return lines

    lines.append(f"- **Held-out test {metric}**: {test_score:.6g}")
    lines.append("")
    lines.append(
        f"The best configuration was refit on the {len(train_df)} training rows and "
        f"scored on the {len(test_df)} test rows that tuning never saw. The inner CV "
        "score was used to choose the configuration, so it is optimistically biased; "
        "the held-out test score is the less biased estimate."
    )
    return lines


# ============================================================================
# Tool 2: compare_workflows
# ============================================================================


@mcp.tool()
@handle_tool_error
def compare_workflows(
    ctx: Context,
    dataset_id: str,
    formula: str,
    model_specs: list[dict],
    cv_folds: int = 5,
    metrics: list[str] | None = None,
    date_column: str | None = None,
    test_prop: float = 0.2,
) -> str:
    """Compare multiple model specifications on the same data using cross-validation.

    Use for quick 2-step comparison. For more control, use
    from_cross_workflowset + fit_workflowset + rank_workflowset.

    Creates workflows for each model specification, evaluates them all with
    cross-validation, and returns a ranked comparison table.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset.
    formula : str
        R-style formula applied to all models.
    model_specs : list[dict]
        List of model specifications. Each dict has:
        - model_type (str): e.g. "linear_reg", "boost_tree"
        - engine (str, optional): e.g. "sklearn", "xgboost" (default "sklearn")
        - params (dict, optional): model hyperparameters, e.g. {"trees": 100}.
          ``mode`` and ``quantile_levels`` in that dict are applied with
          ``set_mode`` and are not factory arguments.
    cv_folds : int
        Number of cross-validation folds (default 5).
    metrics : list[str], optional
        Metric names to evaluate. Defaults to ["rmse", "mae", "r_squared"].
    date_column : str, optional
        Date column for time series cross-validation.
    test_prop : float
        Proportion reserved for test holdout (default 0.2).

    Returns
    -------
    str
        Markdown table ranking all models by the first metric, with CV performance.
    """
    if not model_specs or len(model_specs) == 0:
        raise MCPToolError(
            "model_specs must contain at least one model specification",
            "Each spec needs 'model_type' and optionally 'engine' and 'params'",
            'Example: [{"model_type": "linear_reg"}, {"model_type": "boost_tree", "engine": "xgboost"}]',
        )

    _check_tuning_limits({"cv_folds": cv_folds})
    if len(model_specs) > MAX_COMPARE_MODELS:
        raise MCPToolError(
            f"model_specs has {len(model_specs)} entries (limit {MAX_COMPARE_MODELS})",
            "compare_workflows fits every spec on every fold in one call",
            "Compare fewer models per call, or use from_cross_workflowset + fit_workflowset",
        )
    for spec_dict in model_specs:
        mt = spec_dict.get("model_type") if isinstance(spec_dict, dict) else None
        if not mt:
            raise MCPToolError(
                "Each model_spec must have a 'model_type' key",
                f"Got spec: {spec_dict}",
                'Example: {"model_type": "linear_reg", "engine": "sklearn"}. Use list_models to see available types',
            )
        _import_model_func(mt)
    if metrics is None:
        metrics = ["rmse", "mae", "r_squared"]
    for name in metrics:
        _import_metric_func(name)

    df = ctx.lifespan_context.datasets.get(dataset_id)

    # The CV fits run in a killable worker bounded by COMPUTATION_TIMEOUT_SECONDS
    # (F-6), with progress notifications and client cancellation (F-31).
    from py_mcp.progress import mcp_progress
    from py_mcp.timeouts import current_timeout_seconds, run_with_timeout

    on_progress, heartbeat = mcp_progress(ctx, "compare_workflows")
    on_progress(
        0.0,
        current_timeout_seconds() or None,
        f"compare_workflows: fitting {len(model_specs)} model(s)",
    )
    return run_with_timeout(
        _run_compare,
        dict(
            df=df,
            formula=formula,
            model_specs=model_specs,
            cv_folds=cv_folds,
            metrics=metrics,
            date_column=date_column,
            test_prop=test_prop,
        ),
        tool_name="compare_workflows",
        on_progress=on_progress,
        heartbeat=heartbeat,
    )


def _run_compare(
    df: pd.DataFrame,
    formula: str,
    model_specs: list[dict],
    cv_folds: int,
    metrics: list[str],
    date_column: str | None,
    test_prop: float,
) -> str:
    """Fit and rank the workflows (module-level so a worker process can run it)."""
    # 1. Split
    train_df, test_df = _split_train_test(df, test_prop, date_column)

    # 2. Resolve metrics
    metric_funcs = [_import_metric_func(name) for name in metrics]

    from py_yardstick.metrics import metric_set

    ms = metric_set(*metric_funcs)

    # 3. Build CV splits
    cv = _build_cv(train_df, cv_folds, date_column)

    # 4. Build workflows for each model spec
    from py_workflows.workflow import Workflow

    workflows = []
    for spec_dict in model_specs:
        mt = spec_dict.get("model_type")
        if not mt:
            raise MCPToolError(
                "Each model_spec must have a 'model_type' key",
                f"Got spec: {spec_dict}",
                'Example: {"model_type": "linear_reg", "engine": "sklearn"}. Use list_models to see available types',
            )
        eng = spec_dict.get("engine", "sklearn")
        params = spec_dict.get("params", {})

        model_func = _import_model_func(mt)
        try:
            model = build_model_spec(model_func, eng, params, default_unknown=False)
        except Exception as exc:
            raise MCPToolError(
                f"Failed to create {mt} with engine={eng}",
                str(exc),
                "Check the model_type, engine, and params",
            ) from exc

        wf = Workflow().add_formula(formula).add_model(model)
        wf_id = f"{mt}/{eng}"
        workflows.append((wf_id, wf))

    # 5. Compare using WorkflowSet
    from py_workflowsets.workflowset import WorkflowSet

    try:
        wf_set = WorkflowSet.from_workflows(workflows)
        wf_set_results = wf_set.fit_resamples(cv, metrics=ms, suppress_warnings=True)
    except Exception as exc:
        raise MCPToolError(
            "WorkflowSet comparison failed",
            str(exc),
            "Check that all model specs are valid and compatible with the formula/data",
        ) from exc

    # 6. Collect metrics and rank
    metrics_df = wf_set_results.collect_metrics(summarize=True)
    rank_metric = metrics[0]
    ranked = wf_set_results.rank_results(metric=rank_metric, n=len(model_specs))

    # 7. Format response
    parts = [
        "### Workflow Comparison Results",
        "",
        f"**Formula**: `{formula}`",
        f"**Models compared**: {len(model_specs)}",
        f"**CV folds**: {cv_folds}",
        f"**Train rows**: {len(train_df)} | **Test rows**: {len(test_df)}",
        "",
        "#### Rankings (by {})".format(rank_metric),
        dataframe_to_markdown(ranked),
        "",
        "#### All Metrics (CV mean +/- std)",
        dataframe_to_markdown(metrics_df),
    ]

    # Say so when a model produced no CV metrics (e.g. an unregistered engine)
    # or fewer folds than requested -- fit_resamples drops failures silently.
    ids_with_metrics = set(metrics_df["wflow_id"]) if "wflow_id" in metrics_df else set()
    missing = [wf_id for wf_id, _ in workflows if wf_id not in ids_with_metrics]
    if missing:
        parts += [
            "",
            f"**Warning**: {len(missing)} model(s) produced no CV metrics and are missing "
            f"from the ranking: {', '.join(f'`{m}`' for m in missing)}. Check the engine "
            "with list_engines and the formula/data with validate_workflow.",
        ]
    if "n" in metrics_df and len(metrics_df):
        n_folds = int(metrics_df["n"].max())
        short = sorted(set(metrics_df.loc[metrics_df["n"] < n_folds, "wflow_id"]))
        if short:
            parts += [
                "",
                f"**Warning**: some folds failed for {', '.join(f'`{m}`' for m in short)}; "
                f"their means use fewer than {n_folds} folds.",
            ]

    return "\n".join(parts)


# ============================================================================
# Tool 3: run_nested_tuning
# ============================================================================

NESTED_TUNERS = ("grid", "random", "bayes", "race_anova", "race_win_loss", "sim_anneal", "genetic")
NESTED_SELECT_RULES = ("best", "one_std_err")


@mcp.tool()
@handle_tool_error
def run_nested_tuning(
    ctx: Context,
    dataset_id: str,
    formula: str,
    model_type: str,
    engine: str = "sklearn",
    param_grid: dict | None = None,
    tuner: Literal[
        "grid", "random", "bayes", "race_anova", "race_win_loss", "sim_anneal", "genetic"
    ] = "grid",
    outer_folds: int = 3,
    inner_folds: int = 3,
    metric: str = "rmse",
    date_column: str | None = None,
    select_rule: Literal["best", "one_std_err"] = "best",
    seed: int = 42,
    random_size: int = 10,
    race_burn_in: int = 3,
    bayes_n_initial: int = 5,
    bayes_n_iter: int = 10,
    genetic_population_size: int = 20,
    genetic_n_generations: int = 10,
    sim_anneal_max_iter: int = 20,
    sim_anneal_initial_temp: float = 1.0,
) -> str:
    """Estimate how well a tuning procedure generalises, with nested cross-validation.

    Use when you need an honest performance number for "tune this model, then
    pick the best parameters". ``tune_hyperparameters`` reports the inner CV
    score of the winning configuration, which is optimistically biased because
    the same folds chose it. Here every outer fold tunes on its own inner
    resamples (inside the outer analysis set only), selects a configuration,
    refits it on the whole outer analysis set and scores it on the untouched
    outer assessment set. The outer mean is the unbiased estimate of the tuning
    procedure — not of any single fitted model or parameter set.

    Design: with ``date_column`` both levels are ``time_series_cv`` (expanding
    window, no future rows in training); otherwise both are ``vfold_cv``.

    Parameters
    ----------
    dataset_id : str
        ID of a previously loaded dataset. All rows are used (no extra holdout:
        the outer folds are the holdout).
    formula : str
        R-style formula, e.g. "y ~ x1 + x2".
    model_type, engine : str
        Model to tune, e.g. "linear_reg" / "sklearn".
    param_grid : dict, optional
        {param_name: [values]}; defaults to the same grids as tune_hyperparameters.
    tuner : str
        Inner tuner: "grid", "random", "bayes", "race_anova", "race_win_loss",
        "sim_anneal" or "genetic".
    outer_folds, inner_folds : int
        Number of outer and inner splits (2-10 each). Cost grows as
        outer_folds x inner_folds x candidates.
    metric : str
        Metric used for inner selection and the outer estimate (default "rmse").
    date_column : str, optional
        Date column; switches both levels to time_series_cv.
    select_rule : str
        "best" or "one_std_err" (simplest candidate within one SE of the best).
    seed : int
        Master seed; per-fold seeds are derived from it and recorded.
    random_size : int
        Random tuner: candidates per inner run.
    race_burn_in : int
        Racing tuners: inner splits evaluated before elimination (needs
        inner_folds > race_burn_in).
    bayes_n_initial, bayes_n_iter, genetic_population_size, genetic_n_generations,
    sim_anneal_max_iter, sim_anneal_initial_temp
        Per-tuner search sizes (as in tune_hyperparameters).

    Returns
    -------
    str
        Markdown with the nested estimate (outer mean, std_err, n), per-fold
        selections and outer scores, and how often the folds agreed.
    """
    _check_tuning_limits(
        {
            "outer_folds": outer_folds,
            "inner_folds": inner_folds,
            "random_size": random_size,
            "race_burn_in": race_burn_in,
            "bayes_n_initial": bayes_n_initial,
            "bayes_n_iter": bayes_n_iter,
            "genetic_population_size": genetic_population_size,
            "genetic_n_generations": genetic_n_generations,
            "sim_anneal_max_iter": sim_anneal_max_iter,
        }
    )
    _check_grid_size(param_grid)
    if tuner not in NESTED_TUNERS:
        raise MCPToolError(
            f"Unknown nested tuner '{tuner}'",
            f"Valid tuners: {', '.join(repr(t) for t in NESTED_TUNERS)}",
            "Use 'grid' for small explicit grids, 'random'/'bayes' for larger spaces. "
            "For an untuned model use compare_workflows.",
        )
    if select_rule not in NESTED_SELECT_RULES:
        raise MCPToolError(
            f"Unknown select_rule '{select_rule}'",
            f"Valid select_rule values: {', '.join(repr(r) for r in NESTED_SELECT_RULES)}",
            "Use 'best', or 'one_std_err' to prefer a simpler candidate within one SE",
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise MCPToolError(
            f"seed={seed!r} is not an integer", "seed must be an int", "e.g. seed=42"
        )
    if tuner in ("race_anova", "race_win_loss") and inner_folds <= race_burn_in:
        raise MCPToolError(
            f"tuner='{tuner}' needs inner_folds > race_burn_in "
            f"(got inner_folds={inner_folds}, race_burn_in={race_burn_in})",
            f"Racing needs at least {race_burn_in + 1} inner folds when race_burn_in={race_burn_in}",
            f"Set inner_folds to at least {race_burn_in + 1}, lower race_burn_in, or use tuner='grid'",
        )

    df = ctx.lifespan_context.datasets.get(dataset_id)
    if date_column is not None and date_column not in df.columns:
        raise MCPToolError(
            f"date_column '{date_column}' not found in dataset",
            f"Available columns: {', '.join(map(str, df.columns))}",
            "Pass an existing date column, or omit date_column for vfold_cv",
        )

    _import_model_func(model_type)
    if param_grid is None and model_type not in DEFAULT_PARAM_INFO:
        raise MCPToolError(
            f"No default parameter grid for model_type '{model_type}'",
            "Supply param_grid explicitly",
            f'Example: param_grid={{"penalty": [0.01, 0.1, 1.0]}}',
        )

    from py_mcp.progress import mcp_progress
    from py_mcp.timeouts import current_timeout_seconds, run_with_timeout

    on_progress, heartbeat = mcp_progress(ctx, "run_nested_tuning")
    on_progress(
        0.0,
        current_timeout_seconds() or None,
        f"run_nested_tuning: {outer_folds} outer x {inner_folds} inner folds, tuner={tuner}",
    )
    return run_with_timeout(
        _run_nested_tuning,
        dict(
            df=df,
            formula=formula,
            model_type=model_type,
            engine=engine,
            param_grid=param_grid,
            tuner=tuner,
            outer_folds=outer_folds,
            inner_folds=inner_folds,
            metric=metric,
            date_column=date_column,
            select_rule=select_rule,
            seed=seed,
            random_size=random_size,
            race_burn_in=race_burn_in,
            bayes_n_initial=bayes_n_initial,
            bayes_n_iter=bayes_n_iter,
            genetic_population_size=genetic_population_size,
            genetic_n_generations=genetic_n_generations,
            sim_anneal_max_iter=sim_anneal_max_iter,
            sim_anneal_initial_temp=sim_anneal_initial_temp,
        ),
        tool_name="run_nested_tuning",
        on_progress=on_progress,
        heartbeat=heartbeat,
    )


def _nested_ts_cv(data: pd.DataFrame, date_column: str, folds: int):
    """Expanding-window ``time_series_cv`` with ``folds`` splits sized to ``data``.

    Module-level so the nested design can call it on every outer analysis set
    (whose size differs per fold) inside a worker process.
    """
    from py_rsample.time_series_cv import time_series_cv

    n = len(data)
    assess = max(1, n // (folds + 1))
    initial = max(assess, n - assess * folds)
    return time_series_cv(
        data, date_column=date_column, initial=initial, assess=assess, slice_limit=folds
    )


def _build_nested_design(
    df: pd.DataFrame, outer_folds: int, inner_folds: int, date_column: Optional[str], seed: int
):
    from py_rsample import nested_resamples

    if date_column:
        data = df.sort_values(date_column, kind="stable").reset_index(drop=True)
        args_out = dict(date_column=date_column, folds=outer_folds)
        args_in = dict(date_column=date_column, folds=inner_folds)
        nr = nested_resamples(
            data,
            outside=_nested_ts_cv,
            outside_args=args_out,
            inside=_nested_ts_cv,
            inside_args=args_in,
            date_column=date_column,
        )
        return nr, "time_series_cv"
    from py_rsample.vfold_cv import vfold_cv

    data = df.reset_index(drop=True)
    nr = nested_resamples(
        data,
        outside=vfold_cv,
        outside_args=dict(v=outer_folds, seed=seed),
        inside=vfold_cv,
        inside_args=dict(v=inner_folds, seed=seed),
    )
    return nr, "vfold_cv"


def _nested_tuner_args(
    tuner: str,
    param_info: dict,
    *,
    random_size: int,
    race_burn_in: int,
    bayes_n_initial: int,
    bayes_n_iter: int,
    genetic_population_size: int,
    genetic_n_generations: int,
    sim_anneal_max_iter: int,
    sim_anneal_initial_temp: float,
) -> dict:
    """Translate the tool's knobs into ``nested_tune(tuner_args=...)``."""
    explicit = {k: v["values"] for k, v in param_info.items() if "values" in v}
    has_full_grid = len(explicit) == len(param_info) and len(explicit) > 0

    def _grid_args():
        if has_full_grid:
            return {
                "grid": _param_grid_to_dataframe(explicit).drop(columns=".config", errors="ignore")
            }
        return {"grid": 3, "param_info": param_info}

    if tuner == "grid":
        return _grid_args()
    if tuner == "random":
        return {"param_info": _ensure_range_param_info(param_info), "size": random_size}
    if tuner in ("race_anova", "race_win_loss"):
        from py_tune.racing import control_race

        return {**_grid_args(), "control": control_race(burn_in=race_burn_in, alpha=0.05)}
    if tuner == "bayes":
        from py_tune.bayes import control_bayes

        return {
            "param_info": _ensure_range_param_info(param_info),
            "control": control_bayes(n_initial=bayes_n_initial, n_iter=bayes_n_iter),
        }
    if tuner == "genetic":
        from py_tune.genetic import control_genetic

        return {
            "param_info": _ensure_range_param_info(param_info),
            "control": control_genetic(
                population_size=genetic_population_size, n_generations=genetic_n_generations
            ),
        }
    if tuner == "sim_anneal":
        from py_tune.sim_anneal import control_sim_anneal

        return {
            "param_info": _ensure_range_param_info(param_info),
            "control": control_sim_anneal(
                initial_temp=sim_anneal_initial_temp, max_iter=sim_anneal_max_iter
            ),
        }
    raise MCPToolError(f"Unknown nested tuner '{tuner}'", "", "")


def _fmt_value(v) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.6g}"
    return str(v)


def _run_nested_tuning(
    df: pd.DataFrame,
    formula: str,
    model_type: str,
    engine: str,
    param_grid: dict | None,
    tuner: str,
    outer_folds: int,
    inner_folds: int,
    metric: str,
    date_column: str | None,
    select_rule: str,
    seed: int,
    random_size: int,
    race_burn_in: int,
    bayes_n_initial: int,
    bayes_n_iter: int,
    genetic_population_size: int,
    genetic_n_generations: int,
    sim_anneal_max_iter: int,
    sim_anneal_initial_temp: float,
) -> str:
    """Build the nested design, run ``nested_tune`` and format the Markdown result.

    Module-level (picklable) so ``run_with_timeout`` can run it in a worker.
    """
    import warnings

    from py_rsample import NestedDesignError
    from py_tune import SelectionRule, nested_tune
    from py_tune.tune import tune as _tune
    from py_workflows.workflow import Workflow
    from py_yardstick.metrics import metric_set

    model_func = _import_model_func(model_type)
    param_info = (
        DEFAULT_PARAM_INFO[model_type]
        if param_grid is None
        else _param_grid_to_param_info(param_grid)
    )

    # nested_tune needs real tune() placeholders: it refuses an untuned workflow.
    try:
        spec = model_func(engine=engine, **{p: _tune(id=p) for p in param_info})
    except Exception as exc:
        raise MCPToolError(
            f"Could not mark {list(param_info)} for tuning on {model_type}/{engine}",
            str(exc),
            "Check the parameter names in param_grid (see get_model_info)",
        ) from exc
    wf = Workflow().add_formula(formula).add_model(spec)

    try:
        nr, design = _build_nested_design(df, outer_folds, inner_folds, date_column, seed)
    except (NestedDesignError, ValueError) as exc:
        raise MCPToolError(
            "Could not build the nested resampling design",
            str(exc),
            "Use fewer outer_folds/inner_folds, or a larger dataset",
        ) from exc

    ms = metric_set(_import_metric_func(metric))
    maximize = not _is_minimize(metric)
    rule = SelectionRule(select_rule, metric=metric, maximize=maximize)
    tuner_args = _nested_tuner_args(
        tuner,
        param_info,
        random_size=random_size,
        race_burn_in=race_burn_in,
        bayes_n_initial=bayes_n_initial,
        bayes_n_iter=bayes_n_iter,
        genetic_population_size=genetic_population_size,
        genetic_n_generations=genetic_n_generations,
        sim_anneal_max_iter=sim_anneal_max_iter,
        sim_anneal_initial_temp=sim_anneal_initial_temp,
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = nested_tune(
                wf, nr, tuner=tuner, tuner_args=tuner_args, metrics=ms, select=rule, seed=seed
            )
        except MCPToolError:
            raise
        except Exception as exc:
            raise MCPToolError(
                f"Nested tuning failed for {model_type}/{engine} (tuner={tuner})",
                str(exc),
                "Check that param_grid values are compatible with the model",
            ) from exc

    completed = res.completed
    n_done = int(sum(completed))
    n_total = len(completed)
    if n_done == 0:
        notes = res.collect_notes()
        detail = "; ".join(notes["message"].astype(str).head(3)) if not notes.empty else ""
        raise MCPToolError(
            f"Every outer fold failed ({n_total} of {n_total})",
            detail or "No outer fold completed tuning, selection and the outer fit",
            "Check the formula, param_grid and data size per fold",
        )

    summary = res.collect_metrics()
    per_fold = res.collect_metrics(summarize=False)
    selections = res.collect_selections()
    agreement = res.agreement()

    parts = [
        "### Nested Cross-Validation Results",
        "",
        "> **This is the unbiased estimate of the tuning procedure** (tune on the inner "
        "folds, select, refit on the outer analysis set, score on the untouched outer "
        "fold). It is an estimate of the procedure, not of any single fitted model or "
        "parameter set. To get a deployable model, run the procedure once on all the data "
        "(e.g. tune_hyperparameters).",
        "",
        f"**Model**: {model_type} / {engine}",
        f"**Formula**: `{formula}`",
        f"**Tuner**: {tuner} | **Selection rule**: {select_rule} | **Metric**: {metric}",
        f"**Outer folds**: {outer_folds} ({design})",
        f"**Inner folds**: {inner_folds} ({design})",
        f"**Completed folds**: {n_done} of {n_total}",
        f"**Rows**: {len(df)} | **Seed**: {seed}",
        "",
        "#### Nested Estimate (outer folds)",
        "",
    ]
    row = summary[summary["metric"] == metric]
    if not row.empty:
        r = row.iloc[0]
        parts.append(
            f"**Nested estimate {metric}**: {float(r['mean']):.6g} "
            f"(std_err {float(r['std_err']):.6g}, n={int(r['n'])})"
        )
        parts.append("")
    parts.append(dataframe_to_markdown(summary))
    if n_done < n_total:
        parts.append("")
        parts.append(
            f"**Warning**: {n_total - n_done} outer fold(s) failed and are excluded from the "
            "estimate; it describes only the folds that completed."
        )
    if 0 < n_done < 5:
        parts.append("")
        parts.append(f"_With {n_done} outer folds the standard error is itself very noisy._")

    parts.extend(["", "#### Per-fold Selections", ""])
    fold_scores = per_fold[per_fold["metric"] == metric][["outer_id", "value"]].rename(
        columns={"value": f"outer_{metric}"}
    )
    sel_table = selections.rename(columns={"mean": f"inner_{metric}"}).drop(
        columns=["metric"], errors="ignore"
    )
    sel_table = sel_table.merge(fold_scores, on="outer_id", how="left")
    parts.append(dataframe_to_markdown(sel_table))
    parts.append("")
    parts.append(
        f"`inner_{metric}` is the selected candidate's inner-CV score (optimistic: it was "
        f"chosen on those folds); `outer_{metric}` is its score on the held-out outer fold."
    )

    parts.extend(["", "#### Selection Agreement", ""])
    if not agreement.empty:
        top = agreement.iloc[0]
        param_cols = [c for c in agreement.columns if c not in ("n", "prop")]
        combo = ", ".join(f"{c}={_fmt_value(top[c])}" for c in param_cols)
        parts.append(f"**Most frequent selection**: {combo} ({int(top['n'])} of {n_done} folds)")
        parts.append("")
        parts.append(dataframe_to_markdown(agreement))
        if int(top["n"]) < n_done:
            parts.append("")
            parts.append(
                "_The folds disagree on the best parameters: the selection is unstable, "
                "so the estimate covers the procedure rather than one parameter set._"
            )

    msgs = sorted({str(w.message) for w in caught if issubclass(w.category, UserWarning)})
    if msgs:
        parts.extend(["", "#### Warnings", ""])
        parts.extend(f"- {m}" for m in msgs[:5])

    return "\n".join(parts)
