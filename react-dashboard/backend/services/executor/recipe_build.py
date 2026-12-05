"""Build a py_recipes Recipe from a dashboard recipe config.

The body is WorkflowExecutor._create_recipe, moved here so the executor module
can stay an orchestrator. Behavior is unchanged.
"""

from __future__ import annotations

import math
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from py_recipes import Recipe


# Steps whose output reads earlier or later rows. On a stacked panel fitted as
# one frame (global or standard fit mode) they must run within each series,
# or the first rows of one series read the last rows of the previous one.
ORDER_DEPENDENT_STEPS = (
    "step_lag",
    "step_lead",
    "step_diff",
    "step_pct_change",
    "step_rolling",
    "step_ewm",
    "step_expanding",
)


def resolve_fit_mode(fit_mode: Optional[str], has_group: bool) -> str:
    """The executor's fit mode: ``auto`` is nested with a group column, else standard."""
    mode = fit_mode or "auto"
    if mode == "auto":
        return "nested" if has_group else "standard"
    return mode


def stacked_panel_group(
    group_col: Optional[str], fit_mode: Optional[str], columns
) -> Optional[str]:
    """The group column when a panel is fitted as one stacked frame, else None.

    A nested fit splits the panel before the recipe sees it, so it needs no
    grouping inside the recipe (and its per-group frames have no group column).
    """
    has_group = bool(group_col) and group_col in set(columns)
    if not has_group:
        return None
    if resolve_fit_mode(fit_mode, has_group) == "nested":
        return None
    return group_col


def panel_group_by_notes(recipes: List[Any], group_col: str) -> List[str]:
    """One note per order-dependent step the run groups by ``group_col``.

    ``recipes`` holds dicts or objects with ``name`` and ``steps`` (each step a
    dict or object with ``type`` and ``params``). A step with its own Group By
    is left alone and gets no note.
    """

    def _get(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    notes: List[str] = []
    for rec in recipes or []:
        for step in _get(rec, "steps", None) or []:
            step_type = _get(step, "type")
            if step_type not in ORDER_DEPENDENT_STEPS:
                continue
            params = _get(step, "params", None) or {}
            if params.get("group_by"):
                continue
            notes.append(
                f"Recipe '{_get(rec, 'name', 'recipe')}': {step_type} has no Group By on a "
                f"stacked panel, so the run computes it within each '{group_col}' series "
                f"(Group By = {group_col}). Without it the first rows of each series would "
                f"read the previous series."
            )
    return notes


def apply_panel_group_by(recipe: Recipe, group_col: Optional[str]) -> Recipe:
    """Set ``group_by`` on order-dependent steps that have none.

    A recipe the dashboard runs on a stacked panel (global or standard fit with
    a group column) would otherwise lag, difference and roll across series.
    """
    if not group_col:
        return recipe
    for step in getattr(recipe, "steps", None) or []:
        name = type(step).__name__
        if name not in _ORDER_DEPENDENT_STEP_CLASSES:
            continue
        if getattr(step, "group_by", None) in (None, "", []):
            step.group_by = group_col
    return recipe


_ORDER_DEPENDENT_STEP_CLASSES = {
    "StepLag",
    "StepLead",
    "StepDiff",
    "StepPctChange",
    "StepRolling",
    "StepEwm",
    "StepExpanding",
}


def _passthrough(step_params: Dict[str, Any], *names: str) -> Dict[str, Any]:
    """Return {name: value} for the UI params the user actually set.

    None and "" mean "unset": the library default stays in force.
    """
    return {
        n: step_params[n] for n in names if step_params.get(n, None) not in (None, "")
    }


def create_recipe(
    self, recipe_config: Dict[str, Any], exclude_columns: Optional[List[str]] = None
) -> Recipe:
    """Create a Recipe from config.

    Args:
        recipe_config: Recipe configuration dict
        exclude_columns: Optional list of columns to exclude from predictors.
                        Used to exclude group column during nested fitting.
                        These columns are also removed from the template to prevent
                        recipe steps (like step_dummy) from auto-selecting them.
    """

    # workflow_executor imports this module at load time. These names still live
    # there; importing them at module level would cycle.
    from services import workflow_executor as _executor

    _ExpressionTransform = _executor._ExpressionTransform
    _RecipeStepConfigError = _executor._RecipeStepConfigError
    _build_eix_booster = _executor._build_eix_booster
    _generic_recipe_step = _executor._generic_recipe_step
    _instantiate_two_stage_selector = _executor._instantiate_two_stage_selector
    _ts_cv_window_kwargs = _executor._ts_cv_window_kwargs
    resolve_step_date_features = _executor.resolve_step_date_features
    logger = _executor.logger

    # Preserve dot notation (target ~ .) so that mold() expands it at bake
    # time against post-recipe columns.  Expanding here against raw data
    # breaks when recipe steps rename/remove columns (PCA, VIF, corr, etc.).
    # Date/datetime columns are already excluded from the recipe template
    # below, so dot expansion at bake time is safe.
    formula = self._create_formula(
        recipe_config, exclude_columns=exclude_columns, preserve_dot=True
    )

    # Exclude group column, date column, and ALL datetime-typed columns
    # from recipe template so recipe steps don't auto-select them
    # (prevents DateTime64DType errors in step_poly, step_ns, etc.)
    template_data = self.data
    date_col = self.config.get("column_roles", {}).get("date")
    cols_to_exclude = list(exclude_columns or [])
    if date_col and date_col not in cols_to_exclude:
        cols_to_exclude.append(date_col)
    # Also exclude any datetime-typed columns not already in the list
    for c in template_data.columns:
        if pd.api.types.is_datetime64_any_dtype(template_data[c]) and c not in cols_to_exclude:
            cols_to_exclude.append(c)
    if cols_to_exclude:
        cols_to_remove = [c for c in cols_to_exclude if c in template_data.columns]
        if cols_to_remove:
            template_data = template_data.drop(columns=cols_to_remove)
            logger.info(f"Excluded columns from recipe template: {cols_to_remove}")

    # Drop constant single-level columns from the recipe template so a `~ .`
    # expansion never admits a degenerate predictor (finding 20#2). The
    # outcome is preserved even if (pathologically) constant.
    roles_target_for_const = (
        self.config.get("column_roles", {}).get("target") or formula.split("~")[0].strip()
    )
    const_cols = [
        c
        for c in self._constant_columns()
        if c in template_data.columns and c != roles_target_for_const
    ]
    if const_cols:
        template_data = template_data.drop(columns=const_cols)
        logger.info(
            f"Dropped constant single-level columns from recipe template "
            f"(finding 20#2): {const_cols}"
        )

    # Honour the config's predictor allowlist (findings 18#2/18#3, 20#1, 20#2,
    # 21#1).  When `column_roles.predictors` declares a specific set AND the
    # recipe uses a `~ .` formula, the dot must expand to *only* those declared
    # predictors (plus features the recipe derives from them), NOT every column
    # in the wide dataset.  Restricting the template here keeps dot-expansion
    # confined to the declared predictors while still letting derived-feature
    # steps (step_lag, step_fourier, step_date, step_pca, ...) add columns.
    declared_predictors = self.config.get("column_roles", {}).get("predictors", []) or []
    formula_is_dot = formula.endswith("~ .") or formula.endswith("~.")
    if declared_predictors and formula_is_dot:
        roles = self.config.get("column_roles", {})
        target_col = roles.get("target") or formula.split("~")[0].strip()
        group_col = roles.get("group")
        # Columns to keep: declared predictors + outcome + (group if present)
        keep = set(declared_predictors)
        if target_col:
            keep.add(target_col)
        if group_col:
            keep.add(group_col)
        # Validate the allowlist references real columns; a typo'd predictor
        # name is a config error we surface rather than silently ignore.
        missing = [p for p in declared_predictors if p not in self.data.columns]
        if missing:
            logger.warning(
                f"column_roles.predictors lists columns not in the data and "
                f"they will be ignored: {missing}"
            )
        drop_undeclared = [c for c in template_data.columns if c not in keep]
        if drop_undeclared:
            template_data = template_data.drop(columns=drop_undeclared)
            logger.info(
                f"Restricted recipe template to declared predictors "
                f"{sorted(declared_predictors)} (dropped {len(drop_undeclared)} "
                f"undeclared columns from '~ .' expansion)"
            )

        # Restricting the template alone is INSUFFICIENT: Workflow.fit() bakes
        # and molds the `~ .` formula against the data passed to .fit(), not the
        # recipe template, so an unrestricted train_data re-admits every column.
        # Record the undeclared columns (excluding the date column, which the
        # split / time-series engines still need) so _restrict_to_allowlist()
        # can drop them from the real fit/predict frames and keep the dot
        # expansion confined to the declared predictors on the actual fit path.
        date_keep = self.config.get("column_roles", {}).get("date")
        undeclared_for_fit = {c for c in self.data.columns if c not in keep and c != date_keep}
        self._recipe_dropped_undeclared |= undeclared_for_fit

    recipe = Recipe(formula=formula, template=template_data)

    # Extract outcome column for supervised feature selection methods
    outcome_col = self.config.get("column_roles", {}).get("target") or formula.split("~")[0].strip()
    logger.info(f"Recipe created: formula={formula}, outcome={outcome_col}")

    # GAP-03/USE-01: a configured recipe step that cannot be constructed must
    # not be silently dropped (which would run a *different* recipe than the
    # user configured).  In strict mode (default) such failures hard-fail the
    # run; set execution.strict_recipe_steps=false to downgrade to
    # completed_with_errors (steps recorded in workflow_errors instead).
    strict_recipe_steps = bool(self.config.get("execution", {}).get("strict_recipe_steps", True))

    # Track skipped steps so callers can surface warnings
    skipped_steps = []

    # Add steps from config
    for step in recipe_config.get("steps", []):
        step_type = step.get("type", "")
        step_params = step.get("params", {})
        columns_config = step.get("columns", {})

        # Convert frontend column format to py_recipes format
        cols = self._parse_columns(columns_config)

        # Pre-check: if cols is None (meaning "use all numeric/nominal"),
        # verify that the template data actually has matching columns.
        # Steps like step_deseasonalize, step_stationary, step_detrend will
        # raise "No columns to transform" during prep() if no numeric columns
        # exist. Better to skip the step here with a warning.
        numeric_auto_steps = {
            "step_deseasonalize",
            "step_detrend",
            "step_stationary",
            "step_normalize",
            "step_center",
            "step_scale",
            "step_range",
            "step_log",
            "step_sqrt",
            "step_boxcox",
            "step_yeojohnson",
            "step_percentile",
            "step_pca",
            "step_ica",
            "step_kpca",
            "step_pls",
            "step_corr",
            "step_lincomb",
            "step_vif",
            "step_risk",
            "step_fractional_diff",
            "step_volatility_ewm",
            "step_harmonic",
            "step_trend",
            "step_volatility",
            "step_oscillators",
            "step_poly",
            "step_ns",
            # New feature-selection steps (2026-05-10)
            "step_select_autocorr_filter",
            "step_select_ts_stability",
            "step_select_fold_aware_importance",
            "step_select_block_permutation",
            "step_select_hsic_lasso",
            "step_select_domain_constraints",
            "step_select_for_model",
            "step_select_knockoff",
            "step_select_grouped",
            "step_select_sage",
        }
        if cols is None and step_type in numeric_auto_steps:
            numeric_cols = list(template_data.select_dtypes(include=[np.number]).columns)
            # Exclude outcome column from auto-selection (it's in the data but
            # context-aware selectors would exclude it)
            if outcome_col and outcome_col in numeric_cols:
                numeric_cols = [c for c in numeric_cols if c != outcome_col]
            if not numeric_cols:
                msg = (
                    f"Step '{step_type}' skipped: no numeric predictor columns "
                    f"found in template data for auto-selection"
                )
                logger.warning(msg)
                skipped_steps.append({"step": step_type, "error": msg})
                continue

        logger.info(f"Processing recipe step: {step_type} with params={step_params}")

        try:
            # ============================================
            # Imputation Steps
            # ============================================
            if step_type == "step_impute_mean":
                recipe = recipe.step_impute_mean(columns=cols)
            elif step_type == "step_impute_median":
                recipe = recipe.step_impute_median(columns=cols)
            elif step_type == "step_impute_mode":
                recipe = recipe.step_impute_mode(columns=cols)
            elif step_type == "step_impute_knn":
                neighbors = step_params.get("neighbors", 5)
                recipe = recipe.step_impute_knn(columns=cols, neighbors=neighbors)
            elif step_type == "step_impute_bag":
                trees = step_params.get("trees", 25)
                recipe = recipe.step_impute_bag(columns=cols, trees=trees)
            elif step_type == "step_impute_linear":
                limit = step_params.get("limit")
                limit_direction = step_params.get("limit_direction", "both")
                recipe = recipe.step_impute_linear(
                    columns=cols, limit=limit, limit_direction=limit_direction
                )
            elif step_type == "step_impute_roll":
                window = step_params.get("window", 5)
                stat_name = step_params.get("statistic", "median")
                import numpy as _np

                stat_fn = _np.nanmean if stat_name == "mean" else _np.nanmedian
                recipe = recipe.step_impute_roll(columns=cols, window=window, statistic=stat_fn)

            # ============================================
            # Normalization & Scaling Steps
            # ============================================
            elif step_type == "step_normalize":
                recipe = recipe.step_normalize(columns=cols)
            elif step_type == "step_center":
                recipe = recipe.step_center(columns=cols)
            elif step_type == "step_scale":
                recipe = recipe.step_scale(columns=cols)
            elif step_type == "step_range":
                min_val = step_params.get("min_val", step_params.get("min", 0))
                max_val = step_params.get("max_val", step_params.get("max", 1))
                recipe = recipe.step_range(columns=cols, min_val=min_val, max_val=max_val)
            elif step_type == "step_log":
                # PM-06: the UI `base` is a select of 'natural'/'10'/'2'
                # strings, but the library param is a float. Map the string
                # to its numeric base before calling — passing the raw string
                # crashes np.log with "ufunc 'log' not supported".
                offset = step_params.get("offset", 0)
                base_raw = str(step_params.get("base", "natural"))
                base_map = {"natural": math.e, "10": 10.0, "2": 2.0}
                base = base_map.get(base_raw, math.e)
                inplace = bool(step_params.get("inplace", False))
                recipe = recipe.step_log(columns=cols, offset=offset, base=base, inplace=inplace)
            elif step_type == "step_sqrt":
                inplace = bool(step_params.get("inplace", False))
                recipe = recipe.step_sqrt(columns=cols, inplace=inplace)
            elif step_type == "step_boxcox":
                inplace = bool(step_params.get("inplace", False))
                recipe = recipe.step_boxcox(columns=cols, inplace=inplace)
            elif step_type == "step_yeojohnson":
                inplace = bool(step_params.get("inplace", False))
                recipe = recipe.step_yeojohnson(columns=cols, inplace=inplace)

            # ============================================
            # Encoding Steps
            # ============================================
            elif step_type == "step_dummy":
                one_hot = step_params.get("one_hot", False)
                contrasts = step_params.get("contrasts", "treatment")
                logger.debug(f"step_dummy: cols={cols}, one_hot={one_hot}, contrasts={contrasts}")
                recipe = recipe.step_dummy(columns=cols, one_hot=one_hot, contrasts=contrasts)
            elif step_type == "step_one_hot":
                recipe = recipe.step_dummy(columns=cols, one_hot=True)
            elif step_type == "step_ordinal":
                recipe = recipe.step_integer(columns=cols)
            elif step_type in ("step_target", "step_target_encode"):
                # Signature: step_target_encode(columns, outcome, smooth).
                # outcome is required (04-H2: previously omitted) and
                # columns may not be None — default to all_nominal().
                from py_recipes.selectors import all_nominal

                smooth = step_params.get("smooth", "auto")
                recipe = recipe.step_target_encode(
                    columns=cols if cols is not None else all_nominal(),
                    outcome=outcome_col,
                    smooth=smooth,
                )

            elif step_type == "step_impute_mice":
                max_iter = int(step_params.get("max_iter", 10))
                random_state = step_params.get("random_state", 42)
                if random_state is not None:
                    random_state = int(random_state)
                recipe = recipe.step_impute_mice(
                    columns=cols if cols else None, max_iter=max_iter, random_state=random_state
                )

            elif step_type == "step_woe":
                # PM-01: step_woe requires an explicit `outcome` (supervised
                # binning). Forward the resolved outcome_col — without it the
                # library raises TypeError and the step never builds.
                min_bin_size = int(step_params.get("min_bin_size", 10))
                recipe = recipe.step_woe(
                    columns=cols if cols else None,
                    outcome=outcome_col,
                    min_bin_size=min_bin_size,
                )
            elif step_type == "step_bin":
                # Map step_bin to step_discretize (the Python equivalent)
                num_breaks = step_params.get("num_breaks", step_params.get("num_bins", 5))
                bin_method = step_params.get("method", "quantile")
                recipe = recipe.step_discretize(
                    columns=cols, num_breaks=num_breaks, method=bin_method
                )

            # ============================================
            # Feature Engineering Steps
            # ============================================
            elif step_type == "step_poly":
                degree = step_params.get("degree", 2)
                recipe = recipe.step_poly(
                    columns=cols,
                    degree=degree,
                    include_interactions=bool(step_params.get("include_interactions", False)),
                )
            elif step_type == "step_interact":
                # step_interact takes 'interactions' not columns
                # Build interactions from column pairs if provided
                if cols and len(cols) >= 2:
                    interactions = [(cols[i], cols[i + 1]) for i in range(0, len(cols) - 1, 2)]
                    recipe = recipe.step_interact(interactions=interactions)
                else:
                    logger.warning("step_interact requires at least 2 columns for interaction")
            elif step_type == "step_ratio":
                numerator = step_params.get("numerator")
                denominator = step_params.get("denominator")
                if numerator and denominator:
                    recipe = recipe.step_ratio(ratios=[(numerator, denominator)])
            elif step_type == "step_spline":
                deg_free = step_params.get("deg_free", 3)
                # step_ns takes a single column; resolve selector callables
                # to concrete names first (iterating a selector raises).
                for col in self._resolve_cols_to_list(cols, template_data, outcome_col):
                    recipe = recipe.step_ns(column=col, df=deg_free)
            elif step_type in ("step_bs", "step_spline_b"):
                # step_spline_b is the catalog alias for step_bs (04-H3).
                deg_free = step_params.get("deg_free", step_params.get("df", 3))
                degree = step_params.get("degree", 3)
                # step_bs takes a single column; resolve selector callables
                # to concrete names first (iterating a selector raises).
                for col in self._resolve_cols_to_list(cols, template_data, outcome_col):
                    recipe = recipe.step_bs(column=col, df=deg_free, degree=degree)
            elif step_type == "step_harmonic":
                frequency = step_params.get("frequency", 1)
                period = step_params.get("period", step_params.get("cycle_size", 12))
                for col in self._resolve_cols_to_list(cols, template_data, outcome_col):
                    recipe = recipe.step_harmonic(column=col, frequency=frequency, period=period)

            # ============================================
            # Dimension Reduction Steps
            # ============================================
            elif step_type == "step_pca":
                num_comp = step_params.get("num_comp", step_params.get("n_components", 5))
                threshold = step_params.get("threshold", 0)
                recipe = recipe.step_pca(
                    columns=cols,
                    num_comp=num_comp,
                    threshold=threshold if threshold > 0 else None,
                )
            elif step_type == "step_ica":
                num_comp = step_params.get("num_comp", 5)
                recipe = recipe.step_ica(columns=cols, num_comp=num_comp)
            elif step_type == "step_kpca":
                num_comp = step_params.get("num_comp", 5)
                kernel = step_params.get("kernel", "rbf")
                recipe = recipe.step_kpca(columns=cols, num_comp=num_comp, kernel=kernel)
            elif step_type == "step_pls":
                num_comp = step_params.get("num_comp", 5)
                recipe = recipe.step_pls(columns=cols, num_comp=num_comp)

            # ============================================
            # Time Series Steps
            # ============================================
            elif step_type == "step_lag":
                lags_raw = step_params.get("lags", step_params.get("lag", "1"))
                if isinstance(lags_raw, str):
                    # Strip brackets for JSON-stringified arrays like "[1, 3, 6]"
                    lags_str = lags_raw.strip().strip("[]")
                    lags = [int(x.strip()) for x in lags_str.split(",") if x.strip()]
                elif isinstance(lags_raw, (int, float)):
                    lags = [int(lags_raw)]
                else:
                    lags = [int(x) for x in lags_raw]
                group_by = step_params.get("group_by") or None
                recipe = recipe.step_lag(columns=cols, lags=lags, group_by=group_by)
            elif step_type == "step_lead":
                leads_raw = step_params.get("leads", step_params.get("lead", "1"))
                if isinstance(leads_raw, str):
                    # Strip brackets for JSON-stringified arrays like "[1, 3, 6]"
                    leads_str = leads_raw.strip().strip("[]")
                    leads = [int(x.strip()) for x in leads_str.split(",") if x.strip()]
                elif isinstance(leads_raw, (int, float)):
                    leads = [int(leads_raw)]
                else:
                    leads = [int(x) for x in leads_raw]
                recipe = recipe.step_lead(columns=cols, leads=leads)
            elif step_type == "step_diff":
                lag = step_params.get("lag", 1)
                differences = step_params.get("differences", 1)
                recipe = recipe.step_diff(columns=cols, lag=lag, differences=differences)
            elif step_type == "step_pct_change":
                periods = step_params.get("periods", step_params.get("lag", 1))
                recipe = recipe.step_pct_change(columns=cols, periods=periods)
            elif step_type == "step_rolling":
                window = step_params.get("window", 7)
                # The UI sends `stats` as a comma-joined string ("mean" /
                # "mean,std" — mapEngineStepConfig.ts). CSV-parse it into a
                # list like the adjacent step_ewm/step_expanding branches so
                # StepRolling.prep does not iterate the string char-by-char.
                # Lists pass through unchanged; None falls back to the step
                # default (["mean"]). Also accept `statistics` as an alias
                # (some callers -- the wizard's older prompt hint, hand-
                # edited configs -- send it under that name, matching the
                # step_ewm/step_expanding branches' own kwarg name).
                stats_raw = step_params.get("stats", step_params.get("statistics"))
                if isinstance(stats_raw, str):
                    stats_str = stats_raw.strip().strip("[]")
                    stats = [
                        s.strip().strip("'\"") for s in stats_str.split(",") if s.strip()
                    ] or None
                elif stats_raw is None:
                    stats = None
                else:
                    stats = list(stats_raw)
                closed = step_params.get("closed", "left")
                group_by = step_params.get("group_by") or None
                recipe = recipe.step_rolling(
                    columns=cols, window=window, stats=stats, closed=closed, group_by=group_by
                )
            elif step_type == "step_ewm":
                stats_raw = step_params.get("statistics", step_params.get("statistic", "mean"))
                if isinstance(stats_raw, str):
                    stats_str = stats_raw.strip().strip("[]")
                    stats_list = [s.strip().strip("'\"") for s in stats_str.split(",") if s.strip()]
                else:
                    stats_list = list(stats_raw)
                span = step_params.get("span", 10)
                recipe = recipe.step_ewm(columns=cols, span=span, statistics=stats_list)
            elif step_type == "step_expanding":
                stats_raw = step_params.get("statistics", step_params.get("statistic", "mean"))
                if isinstance(stats_raw, str):
                    stats_str = stats_raw.strip().strip("[]")
                    stats_list = [s.strip().strip("'\"") for s in stats_str.split(",") if s.strip()]
                else:
                    stats_list = list(stats_raw)
                exclude_current = step_params.get("exclude_current", True)
                min_periods = step_params.get("min_periods", 1)
                recipe = recipe.step_expanding(
                    columns=cols,
                    statistics=stats_list,
                    exclude_current=exclude_current,
                    min_periods=min_periods,
                )
            elif step_type == "step_date":
                # step_date extracts features from a datetime column
                date_col_for_step = step_params.get("column") or self.config.get(
                    "column_roles", {}
                ).get("date")
                if date_col_for_step:
                    features = resolve_step_date_features(step_params.get("features"))
                    keep_original = step_params.get("keep_original_date", False)
                    recipe = recipe.step_date(
                        column=date_col_for_step,
                        features=features,
                        keep_original_date=keep_original,
                    )
                else:
                    logger.warning("step_date requires a date column; skipping")
            elif step_type == "step_holiday":
                date_col_for_step = step_params.get("date_column") or self.config.get(
                    "column_roles", {}
                ).get("date")
                if date_col_for_step:
                    country = step_params.get("country", "US")
                    recipe = recipe.step_holiday(date_column=date_col_for_step, country=country)
                else:
                    logger.warning("step_holiday requires a date column; skipping")
            elif step_type == "step_fourier":
                date_col_for_step = step_params.get("date_column") or self.config.get(
                    "column_roles", {}
                ).get("date")
                if date_col_for_step:
                    period = step_params.get("period", 365)
                    K = step_params.get("K", 3)
                    recipe = recipe.step_fourier(date_column=date_col_for_step, period=period, K=K)
                else:
                    logger.warning("step_fourier requires a date column; skipping")
            elif step_type == "step_timeseries_signature":
                date_col_for_step = step_params.get("date_column") or self.config.get(
                    "column_roles", {}
                ).get("date")
                if date_col_for_step:
                    recipe = recipe.step_timeseries_signature(date_column=date_col_for_step)
                else:
                    logger.warning("step_timeseries_signature requires a date column; skipping")
            elif step_type == "step_cyclic_encode":
                # step_cyclic_encode requires a single 'column' (like step_date/
                # step_holiday/step_fourier/step_timeseries_signature above) and a
                # real List[str] for 'features'. Without this branch the generic
                # dispatcher forwards the catalog's raw CSV string ("month,dayofweek,
                # hour") straight through: StepCyclicEncode.__post_init__ iterates
                # whatever it receives verbatim, so a bare string gets walked
                # character-by-character and raises
                # ValueError("Invalid cyclic features: ['m','o','n',...]"). It would
                # also never resolve a 'column', since the generic dispatcher only
                # maps a resolved multi-column selector to a singular 'column' param
                # when exactly one column resolves.
                date_col_for_step = step_params.get("column") or self.config.get(
                    "column_roles", {}
                ).get("date")
                if date_col_for_step:
                    features_raw = step_params.get("features")
                    if isinstance(features_raw, str):
                        features = [f.strip() for f in features_raw.split(",") if f.strip()]
                    elif isinstance(features_raw, list):
                        features = features_raw
                    else:
                        features = None
                    recipe = recipe.step_cyclic_encode(
                        column=date_col_for_step,
                        features=features,
                        include_original=bool(step_params.get("include_original", False)),
                        keep_original_date=bool(step_params.get("keep_original_date", False)),
                    )
                else:
                    logger.warning("step_cyclic_encode requires a date column; skipping")

            # ============================================
            # Feature Selection Steps
            # ============================================
            elif step_type == "step_zv":
                recipe = recipe.step_zv()
            elif step_type == "step_nzv":
                freq_cut = step_params.get("freq_cut", 19)
                unique_cut = step_params.get("unique_cut", 10)
                recipe = recipe.step_nzv(freq_cut=freq_cut, unique_cut=unique_cut)
            elif step_type == "step_corr":
                threshold = step_params.get("threshold", 0.9)
                # step_corr maps to step_select_corr in py_recipes
                recipe = recipe.step_select_corr(outcome=outcome_col, threshold=threshold)
            elif step_type == "step_lincomb":
                recipe = recipe.step_lincomb()
            elif step_type == "step_filter_missing":
                threshold = step_params.get("threshold", 50) / 100  # Convert percentage
                recipe = recipe.step_filter_missing(threshold=threshold)
            elif step_type == "step_select_shap":
                from sklearn.ensemble import RandomForestRegressor

                top_n = step_params.get("top_n", None)
                threshold = step_params.get("threshold", None)
                # User-controllable internal RF size (M-P4-6).
                n_estimators = int(step_params.get("n_estimators", 50))
                shap_model = RandomForestRegressor(
                    n_estimators=n_estimators, random_state=42, n_jobs=-1
                )
                # Only pass one of top_n/threshold (not both)
                shap_kwargs = {"outcome": outcome_col, "model": shap_model}
                if top_n is not None:
                    shap_kwargs["top_n"] = top_n
                elif threshold is not None:
                    shap_kwargs["threshold"] = threshold
                else:
                    shap_kwargs["top_n"] = 10  # default
                # Time-series CV controls (cv_type/folds/gap + windowing).
                for _k in ("cv_type", "cv_folds", "cv_gap"):
                    if step_params.get(_k, None) not in (None, ""):
                        shap_kwargs[_k] = step_params[_k]
                shap_kwargs.update(_ts_cv_window_kwargs(step_params))
                recipe = recipe.step_select_shap(**shap_kwargs)
            elif step_type == "step_select_permutation":
                from sklearn.ensemble import RandomForestRegressor

                top_n = step_params.get("top_n", 10)
                n_repeats = step_params.get("n_repeats", 10)
                cv_folds = step_params.get("cv_folds", 5)
                cv_type = step_params.get("cv_type", "timeseries")
                cv_gap = step_params.get("cv_gap", 0)
                # Auto-reduce cv_folds if training data is too small
                n_rows = len(template_data)
                min_per_fold = 10  # minimum samples per fold
                max_folds = max(2, n_rows // min_per_fold)
                if cv_folds > max_folds:
                    logger.warning(
                        f"step_select_permutation: reducing cv_folds from {cv_folds} to {max_folds} (only {n_rows} rows)"
                    )
                    cv_folds = max_folds
                # User-controllable internal RF size (M-P4-6).
                perm_n_estimators = int(step_params.get("n_estimators", 50))
                perm_model = RandomForestRegressor(
                    n_estimators=perm_n_estimators, random_state=42, n_jobs=-1
                )
                recipe = recipe.step_select_permutation(
                    outcome=outcome_col,
                    model=perm_model,
                    top_n=top_n,
                    n_repeats=n_repeats,
                    cv_folds=cv_folds,
                    cv_type=cv_type,
                    cv_gap=cv_gap,
                    random_state=42,
                    n_jobs=-1,
                    **_ts_cv_window_kwargs(step_params),
                )
            elif step_type in ("step_select_genetic", "step_select_genetic_algorithm"):
                from py_parsnip import rand_forest

                # Accept both top_n (frontend) and n_features (legacy)
                n_features = step_params.get("top_n", step_params.get("n_features", 10))
                generations = step_params.get("generations", 20)
                population_size = step_params.get("population_size", 50)
                mutation_rate = step_params.get("mutation_rate", 0.1)
                crossover_rate = step_params.get("crossover_rate", 0.8)
                cv_folds = step_params.get("cv_folds", 5)
                # Accept both scoring_metric (frontend) and metric (Python API)
                metric = step_params.get("scoring_metric", step_params.get("metric", "rmse"))
                maximize = step_params.get("maximize", False)
                use_nsga2 = step_params.get("use_nsga2", False)
                nan_handling = step_params.get("nan_handling", "drop")
                # Auto-reduce cv_folds if training data is too small
                # Genetic step requires 5 × cv_folds minimum samples
                n_rows = len(template_data)
                min_per_fold = 10
                max_folds = max(2, n_rows // (min_per_fold * 5))
                if cv_folds > max_folds:
                    logger.warning(
                        f"step_select_genetic_algorithm: reducing cv_folds from {cv_folds} to {max_folds} (only {n_rows} rows)"
                    )
                    cv_folds = max(2, max_folds)
                genetic_model = rand_forest(trees=50).set_engine("sklearn")
                recipe = recipe.step_select_genetic_algorithm(
                    outcome=outcome_col,
                    model=genetic_model,
                    top_n=n_features,
                    generations=generations,
                    population_size=population_size,
                    mutation_rate=mutation_rate,
                    crossover_rate=crossover_rate,
                    cv_folds=cv_folds,
                    metric=metric,
                    maximize=maximize,
                    use_nsga2=use_nsga2,
                    nan_handling=nan_handling,
                    random_state=42,
                    verbose=True,
                    # Genetic has a dedicated branch (it does NOT fall through to
                    # the generic signature-introspecting dispatcher), so the
                    # time_series_cv-style windowing controls advertised by the
                    # dashboard catalog must be forwarded explicitly here — else
                    # they render but silently no-op (review 2026-06-23, HIGH).
                    **_ts_cv_window_kwargs(step_params),
                )
            elif step_type in ("step_select_genetic_rl", "step_select_genetic_reinforcement"):
                # GAP-05: GA+RL hybrid feature selection (notebook 09).
                # Wraps a StepSelectGeneticAlgorithm and replaces uniform
                # bit-flip mutation with a learned RL policy. The RL training
                # path requires PyTorch; when rl_offline_train/rl_online_train
                # are off the step falls back to a randomly-initialised policy.
                from py_parsnip import rand_forest, linear_reg
                from py_recipes.steps import StepSelectGeneticRL

                # --- Underlying GA configuration --------------------------
                n_features = step_params.get("top_n", step_params.get("n_features", 10))
                generations = step_params.get("generations", 20)
                population_size = step_params.get("population_size", 50)
                mutation_rate = step_params.get("mutation_rate", 0.1)
                crossover_rate = step_params.get("crossover_rate", 0.8)
                cv_folds = step_params.get("cv_folds", 5)
                cv_type = step_params.get("cv_type", "timeseries")
                metric = step_params.get("scoring_metric", step_params.get("metric", "rmse"))
                maximize = step_params.get("maximize", False)
                nan_handling = step_params.get("nan_handling", "drop")
                max_features = step_params.get("max_features", None)
                mandatory_features = step_params.get("mandatory_features", None)
                constraints = step_params.get("constraints", None)

                # Auto-reduce cv_folds when training data is small (same
                # guard as the vanilla genetic branch: 5 x cv_folds minimum).
                n_rows = len(template_data)
                min_per_fold = 10
                max_folds = max(2, n_rows // (min_per_fold * 5))
                if cv_folds > max_folds:
                    logger.warning(
                        f"step_select_genetic_rl: reducing cv_folds from {cv_folds} "
                        f"to {max_folds} (only {n_rows} rows)"
                    )
                    cv_folds = max(2, max_folds)

                # Surrogate model used by the GA fitness function. Default to a
                # cheap linear model (matches notebook 09); allow a tree-based
                # override via model_type for non-linear relationships.
                rl_model_type = step_params.get("model_type", "linear")
                if rl_model_type in ("rf", "rand_forest", "tree", "random_forest"):
                    rl_ga_model = rand_forest(trees=50).set_engine("sklearn")
                else:
                    rl_ga_model = linear_reg().set_engine("sklearn")

                ga_config = {
                    "outcome": outcome_col,
                    "model": rl_ga_model,
                    "top_n": n_features,
                    "generations": generations,
                    "population_size": population_size,
                    "mutation_rate": mutation_rate,
                    "crossover_rate": crossover_rate,
                    "cv_folds": cv_folds,
                    "cv_type": cv_type,
                    "metric": metric,
                    "maximize": maximize,
                    "nan_handling": nan_handling,
                    # RL training requires sequential evaluation (the step
                    # rejects n_jobs > 1 while RL training is enabled).
                    "n_jobs": 1,
                    "random_state": 42,
                    "verbose": False,
                }
                if max_features is not None:
                    ga_config["max_features"] = max_features
                if mandatory_features:
                    ga_config["mandatory_features"] = mandatory_features
                if constraints:
                    ga_config["constraints"] = constraints

                # --- RL policy / offline-training configuration -----------
                rl_offline_train = bool(step_params.get("rl_offline_train", True))
                rl_online_train = bool(step_params.get("rl_online_train", False))
                rl_step = StepSelectGeneticRL(
                    ga_config=ga_config,
                    rl_policy_class=step_params.get("rl_policy_class", "MLPPolicy"),
                    rl_offline_algorithm=step_params.get("rl_offline_algorithm", "cql"),
                    rl_offline_train=rl_offline_train,
                    rl_offline_epochs=int(step_params.get("rl_offline_epochs", 50)),
                    rl_offline_batch_size=int(step_params.get("rl_offline_batch_size", 32)),
                    rl_replay_buffer_size=int(step_params.get("rl_replay_buffer_size", 10_000)),
                    rl_cql_alpha=float(step_params.get("rl_cql_alpha", 1.0)),
                    rl_iql_expectile=float(step_params.get("rl_iql_expectile", 0.7)),
                    rl_iql_temperature=float(step_params.get("rl_iql_temperature", 3.0)),
                    rl_online_train=rl_online_train,
                    rl_importance_method=step_params.get("rl_importance_method", "permutation"),
                    rl_seed=int(step_params.get("rl_seed", 42)),
                )
                recipe = recipe.add_step(rl_step)
            elif step_type == "step_filter_anova":
                top_n = step_params.get("top_n", 10)
                recipe = recipe.step_filter_anova(outcome=outcome_col, top_n=top_n)
            elif step_type == "step_filter_rf_importance":
                top_n = step_params.get("top_n", 10)
                trees = step_params.get("trees", step_params.get("n_estimators", 100))
                recipe = recipe.step_filter_rf_importance(
                    outcome=outcome_col, top_n=top_n, trees=trees
                )
            elif step_type == "step_filter_mutual_info":
                top_n = step_params.get("top_n", 10)
                recipe = recipe.step_filter_mutual_info(outcome=outcome_col, top_n=top_n)
            elif step_type == "step_select_autocorr_filter":
                # Signature: (outcome, p=None, threshold=0.1, max_lag_ccf=5,
                # columns=None, ..., random_state=None). The old branch
                # passed invalid lags=/method= kwargs (04-H2); map the
                # legacy `lags` list onto max_lag_ccf.
                lags = step_params.get("lags")
                if isinstance(lags, (list, tuple)) and lags:
                    legacy_max_lag = max(int(v) for v in lags)
                elif lags:
                    legacy_max_lag = int(lags)
                else:
                    legacy_max_lag = 5
                recipe = recipe.step_select_autocorr_filter(
                    outcome=outcome_col,
                    threshold=float(step_params.get("threshold", 0.1)),
                    max_lag_ccf=int(step_params.get("max_lag_ccf", legacy_max_lag)),
                    columns=cols if isinstance(cols, (list, str)) or callable(cols) else None,
                    random_state=step_params.get("random_state"),
                )
            elif step_type == "step_select_ts_stability":
                # Signature: (outcome, base_step, cv_folds=5, initial=100,
                # assess=20, frequency_threshold=0.6, pool_mode=...). The
                # old branch omitted required outcome/base_step args and
                # passed an invalid n_splits= kwarg (04-H2).
                from py_recipes.steps.fold_aware_selection import StepSelectFoldAwareImportance

                frequency_threshold = float(step_params.get("frequency_threshold", 0.7))
                cv_folds = int(step_params.get("cv_folds", step_params.get("n_splits", 5)))
                top_n = step_params.get("top_n", 10)
                base = StepSelectFoldAwareImportance(
                    outcome=outcome_col,
                    n_features_to_select=int(top_n) if top_n else None,
                )
                _sl = step_params.get("slice_limit", None)
                recipe = recipe.step_select_ts_stability(
                    outcome=outcome_col,
                    base_step=base,
                    cv_folds=cv_folds,
                    initial=int(step_params.get("initial", 100)),
                    assess=int(step_params.get("assess", 20)),
                    skip=int(step_params.get("skip", 0)),
                    slice_limit=(int(_sl) if _sl not in (None, "") else None),
                    cumulative=bool(step_params.get("cumulative", True)),
                    frequency_threshold=frequency_threshold,
                    pool_mode=step_params.get("pool_mode", "independent"),
                )
            elif step_type == "step_select_fold_aware_importance":
                # Signature: (outcome, method, guard, n_splits, holdout_frac,
                # threshold, n_features_to_select, estimator, random_state).
                # The old branch omitted outcome and passed invalid
                # top_n=/n_estimators= kwargs (04-H2).
                top_n = step_params.get("top_n", step_params.get("n_features_to_select", 15))
                recipe = recipe.step_select_fold_aware_importance(
                    outcome=outcome_col,
                    method=step_params.get("method", "permutation"),
                    # Match the catalog + Python step default ('inner_cv'); the
                    # windowing params are only consumed on the inner_cv path, so
                    # an executor 'holdout' default left the advertised CV options
                    # inert by default (review 2026-06-23, MEDIUM).
                    guard=step_params.get("guard", "inner_cv"),
                    n_splits=int(step_params.get("n_splits", 3)),
                    holdout_frac=float(step_params.get("holdout_frac", 0.2)),
                    n_features_to_select=int(top_n) if top_n else None,
                    threshold=float(step_params.get("threshold", 0.0)),
                    random_state=step_params.get("random_state"),
                    **_ts_cv_window_kwargs(step_params),
                )
            elif step_type == "step_select_block_permutation":
                top_n = step_params.get("top_n", None)
                recipe = recipe.step_select_block_permutation(
                    outcome=outcome_col,
                    n_features_to_select=int(top_n) if top_n else None,
                    block_size=step_params.get("block_size", "auto"),
                    n_repeats=int(step_params.get("n_repeats", 30)),
                    fdr_method=step_params.get("fdr_method", "by"),
                    alpha=float(step_params.get("alpha", 0.10)),
                    feature_groups=step_params.get("feature_groups", None),
                    threshold=float(step_params.get("threshold", 0.0)),
                    random_state=step_params.get("random_state", None),
                )
            elif step_type == "step_select_hsic_lasso":
                # Signature: (outcome, n_features=10, B=20, M=3,
                # kernel='Gaussian', discrete_x=False, columns=None). The
                # old branch omitted required outcome and passed an invalid
                # kernel_type= kwarg (04-H2).
                recipe = recipe.step_select_hsic_lasso(
                    outcome=outcome_col,
                    n_features=int(step_params.get("n_features", 10)),
                    B=int(step_params.get("B", 20)),
                    M=int(step_params.get("M", 3)),
                    kernel=step_params.get("kernel", step_params.get("kernel_type", "Gaussian")),
                    columns=cols if isinstance(cols, list) else None,
                )
            elif step_type == "step_select_domain_constraints":
                # Signature: (must_keep, forbidden, monotonic_increasing,
                # monotonic_decreasing, on_violation). The old branch passed
                # an invalid monotonicity= kwarg (04-H2); accept the legacy
                # {"col": "increasing"/"decreasing"} dict and split it.
                monotonic_increasing = step_params.get("monotonic_increasing")
                monotonic_decreasing = step_params.get("monotonic_decreasing")
                monotonicity = step_params.get("monotonicity")
                if isinstance(monotonicity, dict):
                    inc = [c for c, d in monotonicity.items() if str(d).lower().startswith("inc")]
                    dec = [c for c, d in monotonicity.items() if str(d).lower().startswith("dec")]
                    monotonic_increasing = monotonic_increasing or (inc or None)
                    monotonic_decreasing = monotonic_decreasing or (dec or None)
                recipe = recipe.step_select_domain_constraints(
                    must_keep=step_params.get("must_keep"),
                    forbidden=step_params.get("forbidden"),
                    monotonic_increasing=monotonic_increasing,
                    monotonic_decreasing=monotonic_decreasing,
                    on_violation=step_params.get("on_violation", "remove"),
                )
            elif step_type == "step_select_for_model":
                # Signature: (outcome, model_type, top_n=20, vif_threshold=5.0,
                # adf_p_threshold=0.05). The old branch omitted required
                # outcome and passed an invalid threshold= kwarg (04-H2);
                # map the legacy `threshold` onto vif_threshold.
                top_n = step_params.get("top_n")
                vif_threshold = step_params.get("vif_threshold", step_params.get("threshold"))
                recipe = recipe.step_select_for_model(
                    outcome=outcome_col,
                    model_type=step_params.get("model_type", "tree"),
                    top_n=int(top_n) if top_n else 20,
                    vif_threshold=float(vif_threshold) if vif_threshold else 5.0,
                    adf_p_threshold=float(step_params.get("adf_p_threshold", 0.05)),
                )
            elif step_type == "step_select_knockoff":
                # Signature requires outcome (04-H2: previously omitted).
                fdr_level = step_params.get("fdr_level", 0.1)
                ko_type = step_params.get("ko_type", "gaussian")
                statistic = step_params.get("statistic", "lasso")
                seed = step_params.get("seed", None)
                recipe = recipe.step_select_knockoff(
                    outcome=outcome_col,
                    fdr_level=fdr_level,
                    ko_type=ko_type,
                    statistic=statistic,
                    seed=seed if seed is not None else 42,
                )
            elif step_type == "step_select_grouped":
                # Signature: (outcome, group_col, global_step, local_step=None,
                # min_global_features, min_local_features, pool_mode). The old
                # branch omitted required outcome/global_step and passed
                # invalid top_n=/local_threshold=/n_estimators= kwargs
                # (04-H2). Build a univariate global selector from the
                # legacy top_n knob.
                from py_recipes.steps.practical_selection import StepSelectUnivariate

                top_n = step_params.get("top_n")
                global_step = StepSelectUnivariate(
                    outcome=outcome_col,
                    top_n=int(top_n) if top_n else 10,
                )
                group_col = (
                    step_params.get("group_col")
                    or self.config.get("column_roles", {}).get("group")
                    or "group"
                )
                recipe = recipe.step_select_grouped(
                    outcome=outcome_col,
                    group_col=group_col,
                    global_step=global_step,
                    pool_mode=step_params.get("pool_mode", "pooled_then_prune"),
                    min_global_features=int(step_params.get("min_global_features", 3)),
                    min_local_features=int(step_params.get("min_local_features", 1)),
                )

            # ============================================
            # Causal Selection Steps
            # ============================================
            elif step_type == "step_select_pcmci":
                tau_max = step_params.get("tau_max", step_params.get("max_lag", 3))
                pc_alpha = step_params.get("pc_alpha", step_params.get("alpha", 0.05))
                top_n = step_params.get("top_n", 10)
                recipe = recipe.step_select_pcmci(
                    outcome=outcome_col, tau_max=tau_max, pc_alpha=pc_alpha, top_n=top_n
                )
            elif step_type == "step_select_varlingam":
                lags = step_params.get("lags", step_params.get("max_lag", 1))
                top_n = step_params.get("top_n", 10)
                recipe = recipe.step_select_varlingam(outcome=outcome_col, lags=lags, top_n=top_n)
            elif step_type == "step_select_corr_cluster":
                threshold = step_params.get("threshold", 0.8)
                corr_method = step_params.get("corr_method", "pearson")
                linkage = step_params.get("linkage", "ward")
                representative = step_params.get("representative", "max_target_corr")
                recipe = recipe.step_select_corr_cluster(
                    outcome=outcome_col,
                    threshold=threshold,
                    corr_method=corr_method,
                    linkage=linkage,
                    representative=representative,
                )
            elif step_type == "step_select_ts_cv":
                # Signature: (outcome, cv, importance_method='permutation',
                # threshold=0.0, n_features_to_select=None, ...). The old
                # branch omitted the required cv object and passed invalid
                # top_n=/n_splits= kwargs (04-H2). Build a TimeSeriesSplit
                # from the UI's n_splits knob and map top_n onto
                # n_features_to_select.
                from sklearn.model_selection import TimeSeriesSplit

                top_n = step_params.get("top_n", step_params.get("n_features_to_select", 10))
                recipe = recipe.step_select_ts_cv(
                    outcome=outcome_col,
                    cv=TimeSeriesSplit(n_splits=int(step_params.get("n_splits", 5))),
                    importance_method=step_params.get("importance_method", "permutation"),
                    n_features_to_select=int(top_n) if top_n else None,
                    random_state=step_params.get("random_state"),
                )

            # ============================================
            # Financial Steps
            # ============================================
            elif step_type in (
                "step_trend",
                "step_volatility",
                "step_oscillators",
                "step_risk",
                # 04-H3: individual-indicator catalog steps wired onto the
                # composite financial steps (no step_macd/... methods exist
                # in py_recipes).
                "step_macd",
                "step_rsi",
                "step_bollinger",
                "step_atr",
                "step_adx",
            ):
                # Financial OHLC steps require date_col, close_col, and
                # optionally group_col, high_col, low_col.
                # During nested fitting, the group column is dropped from
                # per-group data in Workflow.fit_nested(). The date column
                # remains available. Only suppress group_col when it was
                # explicitly excluded (i.e., nested mode).
                fin_date = step_params.get("date_col") or self.config.get("column_roles", {}).get(
                    "date"
                )

                # exclude_columns = [group_col] during nested fitting, empty otherwise
                nested_excluded = set(exclude_columns) if exclude_columns else set()

                # Selector callables cannot be indexed — resolve to a list.
                fin_cols = (
                    list(cols)
                    if isinstance(cols, (list, tuple))
                    else (
                        self._resolve_cols_to_list(cols, template_data, outcome_col)
                        if cols is not None
                        else []
                    )
                )

                if not fin_date:
                    logger.warning(f"{step_type} requires date_col; skipping")
                else:
                    # close_col: use explicit param, or first explicit column,
                    # or first numeric predictor (NOT the outcome - it may be
                    # dropped during fit_nested prep)
                    fin_close = step_params.get("close_col")
                    if not fin_close and fin_cols:
                        fin_close = fin_cols[0]
                    if not fin_close:
                        # Pick first numeric predictor from template_data
                        numeric_preds = [
                            c
                            for c in template_data.select_dtypes(include=[np.number]).columns
                            if c != outcome_col
                        ]
                        fin_close = numeric_preds[0] if numeric_preds else None
                    if not fin_close:
                        logger.warning(
                            f"{step_type} requires close_col but no numeric predictor found; skipping"
                        )
                    else:
                        # group_col: only pass if it won't be excluded
                        # During nested fitting, group column is dropped
                        # from per-group data, so don't pass it to the step.
                        fin_group = step_params.get("group_col") or self.config.get(
                            "column_roles", {}
                        ).get("group")
                        if fin_group and fin_group in nested_excluded:
                            fin_group = None

                        # high/low columns for OHLC steps
                        fin_high = step_params.get("high_col") or (
                            fin_cols[1] if len(fin_cols) > 1 else fin_close
                        )
                        fin_low = step_params.get("low_col") or (
                            fin_cols[2] if len(fin_cols) > 2 else fin_close
                        )

                        if step_type == "step_trend":
                            adx_periods = step_params.get("adx_periods") or step_params.get(
                                "periods", [14]
                            )
                            recipe = recipe.step_trend(
                                date_col=fin_date,
                                close_col=fin_close,
                                high_col=fin_high,
                                low_col=fin_low,
                                group_col=fin_group,
                                adx_periods=adx_periods,
                            )
                        elif step_type == "step_volatility":
                            window = step_params.get("window", step_params.get("bbands_period", 20))
                            recipe = recipe.step_volatility(
                                date_col=fin_date,
                                close_col=fin_close,
                                high_col=fin_high if fin_high != fin_close else None,
                                low_col=fin_low if fin_low != fin_close else None,
                                group_col=fin_group,
                                bbands_period=window,
                            )
                        elif step_type == "step_oscillators":
                            window = step_params.get("window", 14)
                            recipe = recipe.step_oscillators(
                                date_col=fin_date,
                                close_col=fin_close,
                                group_col=fin_group,
                                rsi_periods=[window],
                            )
                        elif step_type == "step_risk":
                            drawdown = step_params.get("drawdown", True)
                            hurst = step_params.get("hurst", False)
                            hurst_window = step_params.get(
                                "hurst_window", step_params.get("window", 100)
                            )
                            recipe = recipe.step_risk(
                                date_col=fin_date,
                                close_col=fin_close,
                                group_col=fin_group,
                                drawdown=drawdown,
                                hurst=hurst,
                                hurst_window=hurst_window,
                            )
                        elif step_type == "step_macd":
                            # MACD only: step_oscillators with RSI disabled
                            # (rsi_periods=None => no RSI columns).
                            recipe = recipe.step_oscillators(
                                date_col=fin_date,
                                close_col=fin_close,
                                group_col=fin_group,
                                rsi_periods=None,
                                macd=True,
                                macd_fast=int(step_params.get("fast_period", 12)),
                                macd_slow=int(step_params.get("slow_period", 26)),
                                macd_signal=int(step_params.get("signal_period", 9)),
                            )
                        elif step_type == "step_rsi":
                            # RSI only: step_oscillators with MACD disabled.
                            recipe = recipe.step_oscillators(
                                date_col=fin_date,
                                close_col=fin_close,
                                group_col=fin_group,
                                rsi_periods=[int(step_params.get("period", 14))],
                                macd=False,
                            )
                        elif step_type == "step_bollinger":
                            # Bollinger only: step_volatility with ATR off.
                            recipe = recipe.step_volatility(
                                date_col=fin_date,
                                close_col=fin_close,
                                group_col=fin_group,
                                bbands=True,
                                bbands_period=int(step_params.get("period", 20)),
                                bbands_std=float(step_params.get("std_dev", 2.0)),
                                atr=False,
                            )
                        elif step_type == "step_atr":
                            # ATR only: step_volatility with Bollinger off.
                            # ATR needs high/low; fall back to close-only
                            # series when not configured (degenerate but
                            # well-defined).
                            recipe = recipe.step_volatility(
                                date_col=fin_date,
                                close_col=fin_close,
                                high_col=fin_high if fin_high != fin_close else None,
                                low_col=fin_low if fin_low != fin_close else None,
                                group_col=fin_group,
                                atr=True,
                                atr_periods=[int(step_params.get("period", 14))],
                                bbands=False,
                            )
                        elif step_type == "step_adx":
                            # ADX: step_trend (requires high/low columns).
                            recipe = recipe.step_trend(
                                date_col=fin_date,
                                close_col=fin_close,
                                high_col=fin_high,
                                low_col=fin_low,
                                group_col=fin_group,
                                adx=True,
                                adx_periods=[int(step_params.get("period", 14))],
                            )
            elif step_type == "step_sma":
                # 04-H3: SMA catalog step — wired onto step_rolling(stats=["mean"]).
                recipe = recipe.step_rolling(
                    columns=cols,
                    window=int(step_params.get("period", step_params.get("window", 20))),
                    stats=["mean"],
                )
            elif step_type == "step_ema":
                # 04-H3: EMA catalog step — wired onto step_ewm(statistics=["mean"]).
                span = step_params.get("span") or step_params.get("period", 20)
                recipe = recipe.step_ewm(columns=cols, span=int(span), statistics=["mean"])
            elif step_type == "step_cointegration":
                # 04-H3: legacy catalog alias for step_select_cointegration.
                max_lag = step_params.get("max_lag")
                recipe = recipe.step_select_cointegration(
                    outcome=outcome_col,
                    alpha=float(step_params.get("alpha", 0.05)),
                    max_lag=int(max_lag) if max_lag else None,
                    columns=cols,
                )
            elif step_type == "step_fractional_diff":
                d = step_params.get("d", 0.5)
                threshold = step_params.get("threshold", 1e-5)
                recipe = recipe.step_fractional_diff(columns=cols, d=d, threshold=threshold)

            # ============================================
            # Row Operations Steps
            # ============================================
            elif step_type == "step_naomit":
                recipe = recipe.step_naomit()
            elif step_type == "step_sample":
                raise _RecipeStepConfigError(
                    "step_sample is not yet implemented in the Python backend."
                )
            elif step_type == "step_filter":
                raise _RecipeStepConfigError(
                    "step_filter is not yet implemented in the Python backend."
                )
            elif step_type == "step_slice":
                raise _RecipeStepConfigError(
                    "step_slice is not yet implemented in the Python backend."
                )
            elif step_type == "step_arrange":
                raise _RecipeStepConfigError(
                    "step_arrange is not yet implemented in the Python backend."
                )
            elif step_type == "step_shuffle":
                raise _RecipeStepConfigError(
                    "step_shuffle is not yet implemented in the Python backend."
                )

            # Additional preprocessing steps
            elif step_type == "step_indicate_na":
                recipe = recipe.step_indicate_na(columns=cols)
            elif step_type == "step_novel":
                recipe = recipe.step_novel(
                    columns=cols, **_passthrough(step_params, "novel_label")
                )
            elif step_type == "step_other":
                threshold = step_params.get("threshold", 0.05)
                other_value = step_params.get(
                    "other_label", step_params.get("other_value", "other")
                )
                recipe = recipe.step_other(
                    columns=cols, threshold=threshold, other_label=other_value
                )
            elif step_type == "step_unknown":
                unknown_label = step_params.get(
                    "unknown_label", step_params.get("new_level", "unknown")
                )
                recipe = recipe.step_unknown(columns=cols, unknown_label=unknown_label)
            elif step_type == "step_integer":
                recipe = recipe.step_integer(
                    columns=cols, **_passthrough(step_params, "zero_based")
                )
            elif step_type == "step_cut":
                breaks = step_params.get("breaks", 4)
                include_lowest = step_params.get("include_lowest", True)
                resolved_cols = self._resolve_cols_to_list(cols, template_data, outcome_col)
                if isinstance(breaks, (int, float)):
                    # step_cut expects dict of column→breakpoint lists;
                    # if user passes integer, use step_discretize instead
                    recipe = recipe.step_discretize(columns=cols, num_breaks=int(breaks))
                elif isinstance(breaks, dict):
                    recipe = recipe.step_cut(
                        columns=resolved_cols, breaks=breaks, include_lowest=include_lowest
                    )
                elif isinstance(breaks, str) and breaks.strip():
                    # Catalog sends a CSV string, e.g. "0,10,50,100" -- the
                    # SAME cut points applied to every resolved column.
                    # This previously fell into the `else` branch below and
                    # silently degraded to a 4-bin quantile discretize,
                    # ignoring the user's explicit cut points entirely.
                    points = [float(p.strip()) for p in breaks.split(",") if p.strip()]
                    breaks_dict = {col: points for col in resolved_cols}
                    recipe = recipe.step_cut(
                        columns=resolved_cols, breaks=breaks_dict, include_lowest=include_lowest
                    )
                else:
                    recipe = recipe.step_discretize(columns=cols, num_breaks=4)
            elif step_type == "step_discretize":
                num_breaks = step_params.get("num_breaks", 4)
                recipe = recipe.step_discretize(
                    columns=cols,
                    num_breaks=num_breaks,
                    method=step_params.get("method", "quantile"),
                )
            elif step_type == "step_percentile":
                recipe = recipe.step_percentile(
                    columns=cols,
                    num_breaks=int(step_params.get("num_breaks", 100)),
                )

            # Additional transformation steps
            elif step_type == "step_inverse":
                offset = step_params.get("offset", 0)
                inplace = bool(step_params.get("inplace", False))
                recipe = recipe.step_inverse(columns=cols, offset=offset, inplace=inplace)
            elif step_type == "step_winsorizer":
                capping_method = step_params.get("capping_method", "iqr")
                tail = step_params.get("tail", "both")
                fold = step_params.get("fold", 1.5)
                quantiles = None
                if capping_method == "quantiles":
                    lower_q = step_params.get("lower", 0.05)
                    upper_q = step_params.get("upper", 0.95)
                    quantiles = (lower_q, upper_q)
                recipe = recipe.step_winsorizer(
                    columns=cols,
                    capping_method=capping_method,
                    tail=tail,
                    fold=fold,
                    quantiles=quantiles,
                )
            elif step_type == "step_outlier_trimmer":
                capping_method = step_params.get("capping_method", "iqr")
                tail = step_params.get("tail", "both")
                fold = step_params.get("fold", 1.5)
                quantiles = None
                if capping_method == "quantiles":
                    lower_q = step_params.get("lower", 0.01)
                    upper_q = step_params.get("upper", 0.99)
                    quantiles = (lower_q, upper_q)
                recipe = recipe.step_outlier_trimmer(
                    columns=cols,
                    capping_method=capping_method,
                    tail=tail,
                    fold=fold,
                    quantiles=quantiles,
                )
            elif step_type == "step_outlier":
                method = step_params.get("method", "iqr")
                strategy = step_params.get("strategy", "flag")
                factor = step_params.get("factor", 1.5)
                threshold = step_params.get("threshold", 3.0)
                contamination = step_params.get("contamination", 0.05)
                n_neighbors = step_params.get("n_neighbors", 20)
                recipe = recipe.step_outlier(
                    columns=cols,
                    method=method,
                    strategy=strategy,
                    factor=factor,
                    threshold=threshold,
                    contamination=contamination,
                    n_neighbors=n_neighbors,
                )
            elif step_type == "step_clean_anomalies":
                # PM-05: library requires positional `date_column` and uses
                # `value_columns` (not `columns`); valid methods are
                # stl/twitter (default 'stl', NOT 'iqr'). The previous call
                # crashed with TypeError on the bogus `columns=` kwarg and an
                # invalid 'iqr' method. Forward the full UI parameter set.
                ca_date = step_params.get("date_column") or self.config.get("column_roles", {}).get(
                    "date"
                )
                if not ca_date:
                    msg = (
                        "step_clean_anomalies requires a date column; "
                        "skipping (no date role configured)"
                    )
                    logger.warning(msg)
                    skipped_steps.append({"step": step_type, "error": msg})
                else:
                    recipe = recipe.step_clean_anomalies(
                        date_column=ca_date,
                        value_columns=cols if cols else None,
                        method=step_params.get("method", "stl"),
                        decomp=step_params.get("decomp", "additive"),
                        clean=step_params.get("clean", "min_max"),
                        iqr_alpha=float(step_params.get("iqr_alpha", 0.05)),
                        max_anomalies=float(step_params.get("max_anomalies", 0.2)),
                    )

            # Advanced time series steps
            elif step_type == "step_best_lag":
                # PM-08: forward the UI `test` selection (ssr_ftest etc.) —
                # previously dropped, so the user's choice was ignored.
                max_lag = step_params.get("max_lag", 10)
                recipe = recipe.step_best_lag(
                    columns=cols,
                    max_lag=max_lag,
                    outcome=outcome_col,
                    test=step_params.get("test", "ssr_ftest"),
                    **_passthrough(step_params, "alpha"),
                )
            elif step_type == "step_detrend":
                method = step_params.get("method", "linear")
                recipe = recipe.step_detrend(
                    columns=cols,
                    method=method,
                    **_passthrough(step_params, "breakpoints"),
                )
            elif step_type == "step_deseasonalize":
                # PM-08: forward the UI `model` (additive/multiplicative) and
                # `method` (stl/...) selections — previously dropped, so the
                # step silently used library defaults regardless of the UI.
                period = step_params.get("period", 12)
                recipe = recipe.step_deseasonalize(
                    columns=cols,
                    period=period,
                    model=step_params.get("model", "additive"),
                    method=step_params.get("method", "stl"),
                )
            elif step_type == "step_stationary":
                test = step_params.get("test", step_params.get("method", "adf"))
                max_diff = step_params.get("max_diff", 2)
                alpha = step_params.get("alpha", 0.05)
                group_by = step_params.get("group_by") or None
                suffix = step_params.get("suffix", "_diff")
                if isinstance(suffix, str) and suffix.strip().lower() in ("none", ""):
                    suffix = None
                keep_original = bool(step_params.get("keep_original", True))
                recipe = recipe.step_stationary(
                    columns=cols,
                    test=test,
                    max_diff=max_diff,
                    alpha=alpha,
                    group_by=group_by,
                    suffix=suffix,
                    keep_original=keep_original,
                )
            elif step_type == "step_detect_regime":
                model = step_params.get("model", "l2")
                n_bkps = step_params.get("n_bkps", None)
                n_bkps = None if (n_bkps is None or n_bkps == 0) else int(n_bkps)
                penalty = step_params.get("penalty", 3.0)
                min_size = step_params.get("min_size", 10)
                recipe = recipe.step_detect_regime(
                    columns=cols,
                    model=model,
                    n_bkps=n_bkps,
                    penalty=float(penalty),
                    min_size=int(min_size),
                )
            elif step_type == "step_volatility_ewm":
                # step_volatility_ewm takes return_col (singular), not columns
                # Fall back to first numeric predictor (not the outcome)
                numeric_pred_cols = [
                    c
                    for c in template_data.select_dtypes(include=[np.number]).columns
                    if c != outcome_col
                ]
                return_col = step_params.get("return_col") or (
                    cols[0] if cols else (numeric_pred_cols[0] if numeric_pred_cols else None)
                )
                if not return_col:
                    msg = "step_volatility_ewm requires a return_col; skipping (no numeric predictors found)"
                    logger.warning(msg)
                    skipped_steps.append(msg)
                else:
                    span = step_params.get("span", 20)
                    use_returns = step_params.get("use_returns", True)
                    vol_date = step_params.get("date_col") or self.config.get(
                        "column_roles", {}
                    ).get("date")
                    vol_group = step_params.get("group_col") or self.config.get(
                        "column_roles", {}
                    ).get("group")
                    recipe = recipe.step_volatility_ewm(
                        return_col=return_col,
                        span=span,
                        use_returns=use_returns,
                        date_col=vol_date,
                        group_col=vol_group,
                    )
            elif step_type == "step_weight_time_decay":
                # PM-04: library requires positional `date_col` and uses
                # `decay_rate` (not `decay`); it has NO `columns` param. The
                # previous call crashed with TypeError on `columns=`. Forward
                # date_col + decay_rate + method, with the UI's 0.1 default
                # (the old backend 0.95 default also drifted from the UI).
                wtd_date = step_params.get("date_col") or self.config.get("column_roles", {}).get(
                    "date"
                )
                if not wtd_date:
                    msg = (
                        "step_weight_time_decay requires a date column; "
                        "skipping (no date role configured)"
                    )
                    logger.warning(msg)
                    skipped_steps.append({"step": step_type, "error": msg})
                else:
                    recipe = recipe.step_weight_time_decay(
                        date_col=wtd_date,
                        decay_rate=float(step_params.get("decay", 0.1)),
                        method=step_params.get("method", "exponential"),
                    )
            elif step_type == "step_permutation_entropy":
                order = step_params.get("order", 3)
                window = step_params.get("window", None)
                recipe = recipe.step_permutation_entropy(columns=cols, order=order, window=window)

            # Natural splines — step_ns takes single column, not columns
            elif step_type == "step_ns":
                deg_free = step_params.get("df", step_params.get("deg_free", 3))
                for col in self._resolve_cols_to_list(cols, template_data, outcome_col):
                    recipe = recipe.step_ns(column=col, df=deg_free)

            # Additional feature selection steps
            elif step_type == "step_select":
                recipe = recipe.step_select(columns=cols)
            elif step_type == "step_rm":
                recipe = recipe.step_rm(columns=cols)
            elif step_type == "step_select_corr":
                threshold = step_params.get("threshold", 0.9)
                recipe = recipe.step_select_corr(
                    outcome=outcome_col,
                    threshold=threshold,
                    **_passthrough(step_params, "method", "corr_method", "drop_policy"),
                )
            elif step_type == "step_select_variance_threshold":
                threshold = step_params.get("threshold", 0.0)
                recipe = recipe.step_select_variance_threshold(columns=cols, threshold=threshold)
            elif step_type == "step_select_univariate":
                # Signature uses top_n (04-H2: the old k= kwarg raised
                # TypeError). Accept the legacy `k` as an alias.
                top_n = step_params.get("top_n", step_params.get("k", 10))
                recipe = recipe.step_select_univariate(
                    outcome=outcome_col,
                    score_func=step_params.get("score_func", "f_regression"),
                    top_n=int(top_n) if top_n else 10,
                )
            elif step_type == "step_select_two_stage":
                first_name = step_params.get("first") or step_params.get("first_step") or "vif"
                second_name = step_params.get("second") or step_params.get("second_step") or "lasso"
                first_step = _instantiate_two_stage_selector(first_name, outcome_col, step_params)
                second_step = _instantiate_two_stage_selector(second_name, outcome_col, step_params)
                recipe = recipe.step_select_two_stage(first=first_step, second=second_step)
            elif step_type in (
                "step_select_auto",
                "step_predictors_best",
                "step_predictor_best",
                "step_predictors_desirability",
                "step_predictor_desirability",
            ):
                scores = step_params.get("scores") or None
                if isinstance(scores, str):
                    scores = [part.strip() for part in scores.split(",") if part.strip()]
                if (
                    step_type in ("step_predictors_desirability", "step_predictor_desirability")
                    and not scores
                ):
                    scores = ["corr", "variance", "mutual_info"]
                if not scores:
                    scores = ["corr"]
                selector = getattr(recipe, step_type)
                recipe = selector(
                    scores=list(scores),
                    prop_terms=step_params.get("prop_terms"),
                    top_n=step_params.get("top_n"),
                    outcome=outcome_col,
                )
            elif step_type == "step_predictor_retain":
                expression = step_params.get("expression")
                if not isinstance(expression, str) or not expression.strip():
                    raise _RecipeStepConfigError(
                        "step_predictor_retain requires a non-empty 'expression' "
                        "(e.g. 'cor_pearson > 0.3 | roc_auc > 0.6')"
                    )
                recipe = recipe.step_predictor_retain(
                    expression=expression,
                    outcome=step_params.get("outcome") or outcome_col,
                    columns=cols,
                    score_options=step_params.get("score_options") or None,
                )
            elif step_type == "step_select_lasso":
                alpha = step_params.get("alpha", 0.01)
                if alpha in (None, ""):
                    alpha = None  # None => LassoCV (windowed CV applies)
                lasso_kwargs = {"outcome": outcome_col, "alpha": alpha}
                for _k in ("cv", "cv_type"):
                    if step_params.get(_k, None) not in (None, ""):
                        lasso_kwargs[_k] = step_params[_k]
                lasso_kwargs.update(_ts_cv_window_kwargs(step_params))
                recipe = recipe.step_select_lasso(**lasso_kwargs)
            elif step_type == "step_select_ridge":
                alpha = step_params.get("alpha", 1.0)
                recipe = recipe.step_select_ridge(
                    outcome=outcome_col, alpha=alpha, **_passthrough(step_params, "top_n")
                )
            elif step_type == "step_select_elastic_net":
                alpha = step_params.get("alpha", 0.5)
                l1_ratio = step_params.get("l1_ratio", 0.5)
                recipe = recipe.step_select_elastic_net(
                    outcome=outcome_col, alpha=alpha, l1_ratio=l1_ratio
                )
            elif step_type == "step_select_stepwise":
                direction = step_params.get("direction", "forward")
                recipe = recipe.step_select_stepwise(
                    outcome=outcome_col,
                    direction=direction,
                    **_passthrough(step_params, "criterion"),
                )
            elif step_type == "step_select_stability":
                n_bootstrap = step_params.get("n_bootstrap", 100)
                threshold = step_params.get("threshold", 0.5)
                recipe = recipe.step_select_stability(
                    outcome=outcome_col,
                    n_bootstrap=n_bootstrap,
                    threshold=threshold,
                    **_passthrough(step_params, "sample_fraction"),
                )
            elif step_type == "step_select_probe":
                n_probes = step_params.get("n_probes", 10)
                recipe = recipe.step_select_probe(
                    outcome=outcome_col,
                    n_probes=n_probes,
                    **_passthrough(step_params, "threshold_percentile"),
                )
            elif step_type == "step_select_lofo":
                recipe = recipe.step_select_lofo(
                    outcome=outcome_col,
                    top_n=step_params.get("top_n", None),
                    threshold=step_params.get("threshold", None),
                    top_p=step_params.get("top_p", None),
                    cv_folds=int(step_params.get("cv_folds", 5)),
                    cv_type=step_params.get("cv_type", "timeseries"),
                    cv_gap=int(step_params.get("cv_gap", 0)),
                    embargo=int(step_params.get("embargo", 0)),
                    feature_groups=step_params.get("feature_groups", None),
                    scoring=step_params.get("scoring", None),
                    random_state=step_params.get("random_state", None),
                    **_ts_cv_window_kwargs(step_params),
                )

            # Time series feature selection
            elif step_type == "step_select_granger":
                max_lag = step_params.get("max_lag", 5)
                recipe = recipe.step_select_granger(
                    outcome=outcome_col,
                    max_lag=int(max_lag),
                    alpha=float(step_params.get("alpha", 0.05)),
                    bidirectional=bool(step_params.get("bidirectional", False)),
                )
            elif step_type == "step_select_cointegration":
                recipe = recipe.step_select_cointegration(
                    outcome=outcome_col,
                    columns=cols,
                    alpha=float(step_params.get("alpha", 0.05)),
                )
            elif step_type == "step_select_stationary":
                recipe = recipe.step_select_stationary(
                    columns=cols,
                    alpha=float(step_params.get("alpha", 0.05)),
                )
            elif step_type == "step_select_seasonal":
                period = step_params.get("period", 12)
                recipe = recipe.step_select_seasonal(
                    columns=cols,
                    period=period,
                    threshold=float(step_params.get("threshold", 0.1)),
                )
            elif step_type == "step_select_smart_corr":
                threshold = step_params.get("threshold", 0.9)
                recipe = recipe.step_select_smart_corr(
                    outcome=outcome_col,
                    threshold=threshold,
                    **_passthrough(step_params, "method"),
                )
            elif step_type == "step_select_psi":
                threshold = step_params.get("threshold", 0.25)
                recipe = recipe.step_select_psi(
                    columns=cols,
                    threshold=threshold,
                    bins=int(step_params.get("bins", 10)),
                )

            # Additional filter steps
            elif step_type == "step_filter_chisq":
                # Signature uses top_n (04-H2: the old k= kwarg raised
                # TypeError). Accept the legacy `k` as an alias.
                top_n = step_params.get("top_n", step_params.get("k", 10))
                recipe = recipe.step_filter_chisq(
                    outcome=outcome_col, top_n=int(top_n) if top_n else 10
                )
            elif step_type == "step_filter_roc_auc":
                # StepFilterRocAuc accepts exactly one selector. The UI always sends
                # threshold (default 0.5), so top_n / top_p win whenever the user
                # set one; threshold is only passed when neither is set.
                roc_kwargs = _passthrough(step_params, "top_n", "top_p")
                if not roc_kwargs:
                    _thr = step_params.get("threshold")
                    roc_kwargs["threshold"] = 0.5 if _thr in (None, "") else _thr
                recipe = recipe.step_filter_roc_auc(outcome=outcome_col, **roc_kwargs)

            # Interaction and feature engineering
            elif step_type == "step_h_stat":
                recipe = recipe.step_h_stat(
                    columns=cols,
                    outcome=outcome_col,
                    top_n=int(step_params.get("top_n", 10)),
                    n_estimators=int(step_params.get("n_estimators", 100)),
                    max_depth=int(step_params.get("max_depth", 5)),
                )
            elif step_type == "step_eix":
                # step_eix analyses a fitted XGBoost/LightGBM booster. A JSON
                # config cannot carry a fitted model, and fitting one here on
                # the full upload would leak test rows into feature
                # selection. Instead hand StepEIX an UNFITTED booster with
                # fit_in_prep=True: a clone is fitted inside prep() on the
                # data recipe.prep() receives, i.e. the training split only.
                from py_recipes.steps.interaction_detection import StepEIX

                recipe = recipe.add_step(
                    StepEIX(
                        tree_model=_build_eix_booster(step_params),
                        outcome=outcome_col,
                        option=step_params.get("option", "both"),
                        top_n=(
                            int(step_params["top_n"])
                            if step_params.get("top_n") not in (None, "")
                            else None
                        ),
                        min_gain=float(step_params.get("min_gain", 0.0)),
                        create_interactions=bool(step_params.get("create_interactions", True)),
                        keep_original_cols=bool(step_params.get("keep_original_cols", False)),
                        fit_in_prep=True,
                        columns=cols,
                    )
                )
            elif step_type == "step_mutate":
                # Signature: step_mutate(transformations={name: callable}).
                # The old new_name=/expression= kwargs raised TypeError
                # (04-H2). Wrap the UI expression in a picklable
                # DataFrame.eval transform.
                expression = step_params.get("expression")
                new_name = step_params.get("new_name")
                if expression and new_name:
                    recipe = recipe.step_mutate(
                        transformations={str(new_name): _ExpressionTransform(str(expression))}
                    )
            elif step_type == "step_splitwise":
                # Signature: (outcome, transformation_mode, min_support,
                # min_improvement, criterion, feature_type, exclude_vars,
                # columns). The old by= kwarg raised TypeError and the
                # required outcome was omitted (04-H2).
                recipe = recipe.step_splitwise(
                    outcome=outcome_col,
                    transformation_mode=step_params.get("transformation_mode", "univariate"),
                    min_support=float(step_params.get("min_support", 0.1)),
                    criterion=step_params.get("criterion", "AIC"),
                    feature_type=step_params.get("feature_type", "dummies"),
                    columns=cols,
                )

            # Decision-tree-derived features (supervised split features).
            elif step_type == "step_dt_features":
                # PM-02: library requires positional `outcome` and has NO
                # `features` kwarg — the old `features=` call crashed with
                # TypeError. This step creates decision-tree split features,
                # parameterised by cv/regression (the UI's real knobs).
                recipe = recipe.step_dt_features(
                    outcome=outcome_col,
                    columns=cols if cols else None,
                    cv=int(step_params.get("cv", 3)),
                    regression=bool(step_params.get("regression", True)),
                )
            elif step_type == "step_dt_discretiser":
                # PM-03: library requires positional `outcome` and has NO
                # `period` kwarg — the old `period=` call crashed with
                # TypeError. Forward the UI cv/regression params instead.
                recipe = recipe.step_dt_discretiser(
                    outcome=outcome_col,
                    columns=cols if cols else None,
                    cv=int(step_params.get("cv", 3)),
                    regression=bool(step_params.get("regression", True)),
                )

            # Safe encoding
            elif step_type in ("step_safe", "step_safe_v2"):
                # 04-H2: step_safe (v1) requires a PRE-fitted surrogate
                # model, which a JSON config cannot supply; step_safe_v2
                # accepts an UNFITTED surrogate and fits it inside prep()
                # on training data only (no leakage). Route both step
                # types to step_safe_v2. The old columns=-only calls
                # raised TypeError (missing surrogate_model/outcome).
                from sklearn.ensemble import GradientBoostingRegressor

                top_n = step_params.get("top_n")
                recipe = recipe.step_safe_v2(
                    surrogate_model=GradientBoostingRegressor(n_estimators=100, random_state=42),
                    outcome=outcome_col,
                    penalty=float(step_params.get("penalty", 10.0)),
                    top_n=int(top_n) if top_n else None,
                    max_thresholds=int(step_params.get("max_thresholds", 5)),
                    importance_method=step_params.get("importance_method", "lasso"),
                    columns=cols,
                )

            # Boruta feature selection (separate from step_select_boruta)
            elif step_type == "step_boruta":
                outcome_col = step_params.get("outcome", outcome_col)
                max_iter = step_params.get("max_iter", 100)
                perc = step_params.get("perc", 100)
                alpha = step_params.get("alpha", 0.05)
                # M-P4-6: surface the library's new n_estimators knob so
                # the UI can tune Boruta's internal RF size.
                n_estimators = step_params.get("n_estimators", "auto")
                recipe = recipe.step_boruta(
                    outcome=outcome_col,
                    max_iter=max_iter,
                    perc=perc,
                    alpha=alpha,
                    n_estimators=n_estimators,
                )

            # VIF and VIP (direct methods)
            elif step_type == "step_vif":
                threshold = step_params.get("threshold", 10.0)
                method = step_params.get("method", "standard")
                # Pass outcome so the target is excluded from the VIF prune.
                # When `cols` is a selector callable (e.g.
                # all_numeric_predictors) the selector cannot see the
                # outcome and returns it as a candidate; without outcome=
                # the target competes in the prune and can drop predictors
                # the explicit formula needs, crashing the formula parse.
                # Matches the step_corr / step_select_* convention.
                recipe = recipe.step_vif(
                    columns=cols, threshold=threshold, outcome=outcome_col, method=method
                )
            elif step_type == "step_vip":
                threshold = step_params.get("threshold", 0.8)
                # L-P4-1: thread num_comp through (library signature is
                # step_vip(outcome, threshold=1.0, num_comp=2)). Previously
                # num_comp was advertised in the UI / snippet but dropped
                # by the executor.
                num_comp = step_params.get("num_comp", 2)
                # L-P4-4: honour per-step `outcome` override when the user
                # has set it (matches the step_rfe / step_boruta pattern).
                # Falls back to the workflow's outcome_col otherwise so
                # existing single-outcome recipes keep working.
                step_outcome = step_params.get("outcome", outcome_col)
                # M-P4-6: new top_n rank-based selection (library v0.9.8).
                top_n = step_params.get("top_n")
                vip_kwargs = {
                    "outcome": step_outcome,
                    "threshold": threshold,
                    "num_comp": num_comp,
                }
                if top_n is not None:
                    vip_kwargs["top_n"] = int(top_n)
                recipe = recipe.step_vip(**vip_kwargs)

            # RFE (direct method)
            elif step_type == "step_rfe":
                outcome_col = step_params.get("outcome", outcome_col)
                n_features = step_params.get("n_features", 10)
                step_size = step_params.get("step", 1)
                recipe = recipe.step_rfe(outcome=outcome_col, n_features=n_features, step=step_size)

            # P-value selection
            elif step_type == "step_pvalue":
                recipe = recipe.step_pvalue(
                    outcome=outcome_col,
                    threshold=float(step_params.get("threshold", 0.05)),
                    fdr_method=step_params.get("fdr_method", "by"),
                    model_type=step_params.get("model_type", "auto"),
                )

            # SAGE (Shapley Additive Global importancE) selection
            elif step_type == "step_select_sage":
                recipe = recipe.step_select_sage(
                    outcome=outcome_col,
                    loss=step_params.get("loss", "mse"),
                    n_background=int(step_params.get("n_background", 256)),
                    embargo_rows=int(step_params.get("embargo_rows", 0)),
                    threshold=float(step_params.get("threshold", 0.0)),
                    top_n=step_params.get("top_n", None),
                    feature_groups=step_params.get("feature_groups", None),
                    n_permutations=int(step_params.get("n_permutations", 512)),
                    random_state=step_params.get("random_state", None),
                )

            # ============================================
            # Notebook feature-engineering / encoding / selection steps
            # (GAP-03/USE-01: previously undispatched -> silently skipped)
            # ============================================
            elif step_type == "step_math_features":
                # step_math_features computes row-wise aggregations across the
                # selected columns (mean/sum/min/max/std/range/median/prod).
                functions = step_params.get("functions") or step_params.get("stats") or ["mean"]
                recipe = recipe.step_math_features(
                    columns=cols,
                    functions=functions,
                    drop_original=bool(step_params.get("drop_original", False)),
                    prefix=step_params.get("prefix"),
                    missing_values=step_params.get("missing_values", "ignore"),
                )
            elif step_type == "step_relative_features":
                reference = step_params.get("reference") or step_params.get("reference_col")
                if not reference:
                    raise _RecipeStepConfigError(
                        "step_relative_features requires a 'reference' column param."
                    )
                # Valid functions: ratio / difference / pct_diff.
                functions = step_params.get("functions") or ["ratio", "difference"]
                recipe = recipe.step_relative_features(
                    columns=cols,
                    reference=reference,
                    functions=functions,
                    drop_original=bool(step_params.get("drop_original", False)),
                )
            elif step_type == "step_quantile_encode":
                recipe = recipe.step_quantile_encode(
                    outcome=outcome_col,
                    columns=cols,
                    quantile=float(step_params.get("quantile", 0.5)),
                    smoothing=float(step_params.get("smoothing", 1.0)),
                    handle_unknown=step_params.get("handle_unknown", "global"),
                    min_samples=int(step_params.get("min_samples", 1)),
                )
            elif step_type == "step_optimal_bin":
                recipe = recipe.step_optimal_bin(
                    outcome=outcome_col,
                    columns=cols,
                    max_n_bins=int(step_params.get("max_n_bins", 5)),
                    min_bin_size=float(step_params.get("min_bin_size", 0.05)),
                    monotonic_trend=step_params.get("monotonic_trend"),
                    strategy=step_params.get("strategy", "cart"),
                    output_type=step_params.get("output_type", "bin_index"),
                )
            elif step_type == "step_best_normalize":
                recipe = recipe.step_best_normalize(
                    columns=cols,
                    cv_folds=int(step_params.get("cv_folds", 5)),
                    **_passthrough(step_params, "cv_type", "date_col"),
                    normality_test=step_params.get("normality_test", "shapiro"),
                    transforms=step_params.get("transforms"),
                    standardize=bool(step_params.get("standardize", True)),
                )
            elif step_type == "step_mrmr":
                recipe = recipe.step_mrmr(
                    outcome=outcome_col,
                    columns=cols,
                    n_features=step_params.get("n_features", 10),
                    relevance_method=step_params.get("relevance_method", "f_regression"),
                    redundancy_method=step_params.get("redundancy_method", "correlation"),
                    scheme=step_params.get("scheme", "MID"),
                    ts_mode=bool(step_params.get("ts_mode", False)),
                )

            else:
                # GAP-07: before declaring the step unknown, try a best-effort
                # generic dispatch for steps that exist as Recipe methods but
                # lack an explicit branch above (e.g. step_rsi/step_macd/step_sma
                # and other catalog steps). Failures surface via the except
                # chain below; a genuinely-absent method falls through to the
                # hard config error so nothing is silently dropped.
                try:
                    recipe = _generic_recipe_step(
                        recipe, step_type, step_params, outcome_col, cols=cols
                    )
                except AttributeError:
                    error_msg = f"Unknown recipe step type: '{step_type}'. This step is not implemented in the backend workflow executor."
                    logger.error(error_msg)
                    raise _RecipeStepConfigError(error_msg)

        except _RecipeStepConfigError:
            # Unknown step type / missing required param: always a hard config
            # error — propagate regardless of strict/lenient policy.
            raise
        except AttributeError as e:
            # Recipe doesn't have this method.  This is a configured step
            # that cannot be constructed — do NOT silently run a different
            # recipe.  In strict mode (default) re-raise; otherwise record it
            # so the run is marked completed_with_errors.
            msg = f"Step '{step_type}' not available in py-recipes: {e}"
            logger.error(msg)
            if strict_recipe_steps:
                raise ValueError(msg) from e
            skipped_steps.append({"step": step_type, "error": msg})
        except Exception as e:
            # Other error during step construction (incl. ValueError raised by
            # the recipe step itself, e.g. a bad parameter).  Same policy: a
            # configured step that fails to build must not be silently
            # dropped, leaving a different recipe to run.
            msg = f"Step '{step_type}' failed to construct: {e}"
            logger.error(msg)
            traceback.print_exc()
            if strict_recipe_steps:
                raise ValueError(msg) from e
            skipped_steps.append({"step": step_type, "error": str(e)})

    # Surface skipped steps so callers can report them (lenient mode only —
    # strict mode raises above).
    if skipped_steps:
        recipe_name = recipe_config.get("name", "unknown")
        if not hasattr(self, "_skipped_steps"):
            self._skipped_steps = []
        for skip in skipped_steps:
            self._skipped_steps.append(
                {
                    "recipe": recipe_name,
                    "step": skip["step"],
                    "error": skip["error"],
                }
            )
        logger.warning(
            f"Recipe '{recipe_name}': {len(skipped_steps)} step(s) skipped: "
            f"{[s['step'] for s in skipped_steps]}"
        )

    roles = self.config.get("column_roles", {}) or {}
    fit_mode = (self.config.get("workflow_set", {}) or {}).get("fit_mode")
    panel_group = stacked_panel_group(roles.get("group"), fit_mode, self.data.columns)
    return apply_panel_group_by(recipe, panel_group)
