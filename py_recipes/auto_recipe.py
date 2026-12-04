"""
Automatic recipe suggestion for py-recipes.

Analyzes a DataFrame and suggests appropriate preprocessing steps based on
data characteristics like missing values, column types, scale differences,
and time series structure.
"""

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from py_recipes.recipe import Recipe, recipe


@dataclass
class RecipeSuggestion:
    """Result of suggest_recipe() containing a ready-to-use recipe and explanations.

    Attributes
    ----------
    recipe : Recipe
        A Recipe object with suggested steps already added.
    steps : list of dict
        Each dict has keys: step (str), columns (list), reason (str).
    reasoning : dict
        Maps step name to explanation string.
    """

    recipe: Recipe
    steps: List[Dict[str, Any]] = field(default_factory=list)
    reasoning: Dict[str, str] = field(default_factory=dict)

    def apply(self, data: pd.DataFrame) -> pd.DataFrame:
        """Convenience method to prep the recipe on data and bake it.

        Parameters
        ----------
        data : pd.DataFrame
            Data to prep and bake.

        Returns
        -------
        pd.DataFrame
            Transformed data.
        """
        prepared = self.recipe.prep(data)
        return prepared.bake(data)


def _is_integer_col(series: pd.Series) -> bool:
    return pd.api.types.is_integer_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _integer_id_plausible(data: pd.DataFrame, date_col: str, col: str) -> bool:
    """True when integer column ``col`` behaves like a series id, not a measure.

    A real id has few levels relative to the rows, and the same values recur
    on most dates: the (value, date) pairs fill at least half of the
    ``levels x dates`` grid. A measure that is merely unique within each date
    (a volume, a price in cents) has close to one row per level and fails.
    A within-date counter (1..k on every date) cannot be told apart from an
    integer id code, which is why choosing an integer id always warns.
    """
    n_rows = len(data)
    n_levels = data[col].nunique()
    n_dates = data[date_col].nunique()
    if n_levels == 0 or n_dates == 0 or n_levels * 2 > n_rows:
        return False
    coverage = len(data[[col, date_col]].drop_duplicates()) / (n_levels * n_dates)
    return coverage >= 0.5


def _detect_panel_ids(
    data: pd.DataFrame, date_col: str, candidates: List[str]
) -> Optional[List[str]]:
    """Find the series-id column(s) of a stacked panel.

    Returns ``None`` for a single series (``date_col`` has no duplicates).
    Otherwise returns the candidate column(s) that, together with
    ``date_col``, identify each row uniquely. Categorical/object/string
    candidates are tried first (single column with the fewest levels, then
    all of them together). Integer candidates are considered only after
    that, and only when they look like a real id (see
    :func:`_integer_id_plausible`), so an integer measure that happens to be
    unique within each date is not taken for the series id. Returns an
    empty list when the dates repeat but no candidate identifies the series.
    """
    if not data[date_col].duplicated().any():
        return None
    usable = [c for c in candidates if c != date_col and not data[c].isna().any()]
    categorical = [c for c in usable if not _is_integer_col(data[c])]
    integer = [
        c for c in usable if _is_integer_col(data[c]) and _integer_id_plausible(data, date_col, c)
    ]
    for pool in (categorical, integer):
        for c in sorted(pool, key=lambda c: data[c].nunique()):
            if not data.duplicated([date_col, c]).any():
                return [c]
    if len(categorical) > 1 and not data.duplicated([date_col] + categorical).any():
        return categorical
    combined = categorical + integer
    if len(combined) > 1 and integer and not data.duplicated([date_col] + combined).any():
        return combined
    return []


def _dates_increase_within_groups(data: pd.DataFrame, date_col: str, ids: List[str]) -> bool:
    """True when ``date_col`` is strictly increasing in row order within each series."""
    dates = data[date_col]
    if not pd.api.types.is_datetime64_any_dtype(dates):
        dates = pd.to_datetime(dates, errors="coerce")
    frame = data[ids].copy()
    frame["_date"] = dates
    for _, grp in frame.groupby(ids, sort=False)["_date"]:
        if grp.isna().any() or not grp.is_monotonic_increasing or grp.duplicated().any():
            return False
    return True


def suggest_recipe(
    data: pd.DataFrame,
    outcome: str,
    formula: Optional[str] = None,
    profile: Optional[Any] = None,
    group_by: Optional[Union[str, List[str]]] = None,
) -> RecipeSuggestion:
    """Analyze data and suggest appropriate recipe steps.

    Inspects columns for missing values, types, scale differences, datetime
    presence, and correlation structure, then builds a Recipe with suitable
    preprocessing steps.

    When the outcome is numeric and a datetime column is present, lag(1,2,3)
    and a 7-row rolling mean of the outcome are suggested. On a stacked
    panel (the date repeats across rows) these are computed within each
    series: the column that, with the date, identifies each row is used as
    ``group_by`` and the steps are placed before encoding. If no such column
    exists, or rows are not in date order within each series, no lag/rolling
    step is suggested and a ``UserWarning`` says why. Categorical/string
    columns are preferred as the series id; an integer column is used only
    when its values recur across most dates (a real id, not a measure or a
    counter), and a ``UserWarning`` names it so it can be overridden with
    ``group_by=``.

    Parameters
    ----------
    data : pd.DataFrame
        The training data to analyze.
    outcome : str
        Name of the outcome/target column.
    formula : str, optional
        Formula string (e.g. ``"y ~ x1 + x2"``). If provided, the recipe
        is created with this formula.
    profile : DataProfile, optional
        A pre-computed ``DataProfile`` instance. If ``None``, analysis is
        performed directly on ``data``.
    group_by : str or list of str, optional
        Series-id column(s) of a stacked panel. When given, series-id
        detection is skipped and the lag/rolling steps are computed within
        each of these series (rows must still be in increasing date order
        within each series). ``None`` (default) detects the id automatically.

    Returns
    -------
    RecipeSuggestion
        Contains ``.recipe``, ``.steps``, and ``.reasoning``.
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if outcome not in data.columns:
        raise ValueError(f"outcome '{outcome}' not found in data columns")
    explicit_ids: Optional[List[str]] = None
    if group_by is not None:
        explicit_ids = [group_by] if isinstance(group_by, str) else list(group_by)
        if not explicit_ids:
            raise ValueError("group_by must name at least one column")
        missing = [c for c in explicit_ids if c not in data.columns]
        if missing:
            raise ValueError(f"group_by column(s) not found in data: {missing}")
        if outcome in explicit_ids:
            raise ValueError("group_by must not include the outcome column")

    steps_info: List[Dict[str, Any]] = []
    reasoning: Dict[str, str] = {}

    # Build column profiles either from DataProfile or directly
    if profile is not None:
        col_profiles = profile.columns
    else:
        col_profiles = None

    # Identify column groups
    predictor_cols = [c for c in data.columns if c != outcome]
    numeric_predictors = [c for c in predictor_cols if pd.api.types.is_numeric_dtype(data[c])]
    categorical_predictors = [
        c
        for c in predictor_cols
        if pd.api.types.is_object_dtype(data[c])
        or pd.api.types.is_categorical_dtype(data[c])
        or pd.api.types.is_string_dtype(data[c])
    ]
    datetime_cols = [c for c in predictor_cols if pd.api.types.is_datetime64_any_dtype(data[c])]
    # Also detect string columns that look like datetimes
    if col_profiles is not None:
        for c in predictor_cols:
            if c in col_profiles and col_profiles[c].inferred_type == "datetime":
                if c not in datetime_cols:
                    datetime_cols.append(c)
    # A profile-inferred datetime column may still satisfy the object/string
    # dtype checks above (unparsed date-strings keep dtype=object). Without
    # this, such a column lands in both categorical_predictors (-> step_dummy,
    # which drops the original column) and datetime_cols (-> step_date, which
    # then can't find it at bake time). datetime_cols wins.
    categorical_predictors = [c for c in categorical_predictors if c not in datetime_cols]

    # -------------------------------------------------------------------
    # 1. Missing data analysis
    # -------------------------------------------------------------------
    cols_high_missing = []  # >50% missing -> remove
    cols_numeric_missing = []  # >5% missing, numeric -> impute median
    cols_categorical_missing = []  # >5% missing, categorical -> impute mode

    for c in predictor_cols:
        if c in datetime_cols:
            continue
        n = len(data)
        if n == 0:
            continue

        if col_profiles is not None and c in col_profiles:
            missing_pct = col_profiles[c].missing_pct
        else:
            missing_pct = data[c].isna().mean() * 100

        if missing_pct > 50:
            cols_high_missing.append(c)
        elif missing_pct > 5:
            if c in numeric_predictors:
                cols_numeric_missing.append(c)
            elif c in categorical_predictors:
                cols_categorical_missing.append(c)

    if cols_high_missing:
        steps_info.append(
            {
                "step": "step_rm",
                "columns": cols_high_missing,
                "reason": "Columns with >50% missing values removed",
            }
        )
        reasoning["step_rm"] = (
            f"Removing {len(cols_high_missing)} column(s) with >50% missing data: "
            + ", ".join(cols_high_missing)
        )

    if cols_numeric_missing:
        steps_info.append(
            {
                "step": "step_impute_median",
                "columns": cols_numeric_missing,
                "reason": "Numeric columns with >5% missing imputed with median",
            }
        )
        reasoning["step_impute_median"] = (
            f"Imputing {len(cols_numeric_missing)} numeric column(s) with median: "
            + ", ".join(cols_numeric_missing)
        )

    if cols_categorical_missing:
        steps_info.append(
            {
                "step": "step_impute_mode",
                "columns": cols_categorical_missing,
                "reason": "Categorical columns with >5% missing imputed with mode",
            }
        )
        reasoning["step_impute_mode"] = (
            f"Imputing {len(cols_categorical_missing)} categorical column(s) with mode: "
            + ", ".join(cols_categorical_missing)
        )

    # -------------------------------------------------------------------
    # Time series / panel detection (steps added in section 7, or before
    # encoding for a panel so step_dummy cannot drop the series id first)
    # -------------------------------------------------------------------
    is_ts = bool(datetime_cols) and pd.api.types.is_numeric_dtype(data[outcome])
    panel_ids: Optional[List[str]] = None
    if is_ts:
        id_candidates = list(categorical_predictors) + [
            c
            for c in numeric_predictors
            if pd.api.types.is_integer_dtype(data[c]) and not pd.api.types.is_bool_dtype(data[c])
        ]
        id_candidates = [c for c in id_candidates if c not in cols_high_missing]
        if explicit_ids is not None:
            panel_ids = explicit_ids
        else:
            panel_ids = _detect_panel_ids(data, datetime_cols[0], id_candidates)
            int_ids = [c for c in panel_ids or [] if _is_integer_col(data[c])]
            if int_ids:
                warnings.warn(
                    f"suggest_recipe: using integer column(s) {int_ids} as the series id "
                    f"for per-series lag/rolling features of '{outcome}'. If that is not "
                    "the series identifier, pass group_by= to name it.",
                    UserWarning,
                    stacklevel=2,
                )

    def _ts_steps(group_by: Optional[List[str]]) -> List[Dict[str, Any]]:
        lag_step: Dict[str, Any] = {
            "step": "step_lag",
            "columns": [outcome],
            "reason": "Lag features for time series outcome",
        }
        roll_step: Dict[str, Any] = {
            "step": "step_rolling",
            "columns": [outcome],
            "reason": "Rolling window statistics for time series outcome",
        }
        if group_by:
            lag_step["reason"] += " (within each series)"
            roll_step["reason"] += " (within each series)"
            lag_step["group_by"] = list(group_by)
            roll_step["group_by"] = list(group_by)
        return [lag_step, roll_step]

    def _ts_reasoning(group_by: Optional[List[str]]) -> Dict[str, str]:
        suffix = f", per series of {', '.join(group_by)}" if group_by else ""
        return {
            "step_lag": f"Adding lag(1,2,3) features for '{outcome}' (time series detected{suffix})",
            "step_rolling": (
                f"Adding rolling mean (window=7) for '{outcome}' (time series detected{suffix})"
            ),
        }

    if is_ts and panel_ids is not None:
        if not panel_ids:
            warnings.warn(
                f"suggest_recipe: '{datetime_cols[0]}' repeats across rows but no column "
                "identifies the individual series, so no lag/rolling features of "
                f"'{outcome}' are suggested (row-order lags would mix series).",
                UserWarning,
                stacklevel=2,
            )
        elif not _dates_increase_within_groups(data, datetime_cols[0], panel_ids):
            warnings.warn(
                f"suggest_recipe: rows are not in increasing '{datetime_cols[0]}' order "
                f"within each {', '.join(panel_ids)} series, so no lag/rolling features of "
                f"'{outcome}' are suggested. Sort by {', '.join(panel_ids)} and "
                f"'{datetime_cols[0]}' first.",
                UserWarning,
                stacklevel=2,
            )
        else:
            steps_info.extend(_ts_steps(panel_ids))
            reasoning.update(_ts_reasoning(panel_ids))

    # -------------------------------------------------------------------
    # 2. Encoding
    # -------------------------------------------------------------------
    # Remove high-missing cols from categorical list for encoding analysis
    active_categoricals = [c for c in categorical_predictors if c not in cols_high_missing]

    high_card_cols = []
    for c in active_categoricals:
        nunique = data[c].nunique()
        if nunique > 20:
            high_card_cols.append(c)

    if high_card_cols:
        steps_info.append(
            {
                "step": "step_other",
                "columns": high_card_cols,
                "reason": "High-cardinality categoricals (>20 levels) pooled before encoding",
            }
        )
        reasoning["step_other"] = (
            f"Pooling rare levels in {len(high_card_cols)} high-cardinality column(s): "
            + ", ".join(high_card_cols)
        )

    if active_categoricals:
        steps_info.append(
            {
                "step": "step_dummy",
                "columns": active_categoricals,
                "reason": "Categorical columns one-hot encoded",
            }
        )
        reasoning["step_dummy"] = (
            f"Encoding {len(active_categoricals)} categorical column(s): "
            + ", ".join(active_categoricals)
        )

    # -------------------------------------------------------------------
    # 3. Scaling
    # -------------------------------------------------------------------
    active_numeric = [c for c in numeric_predictors if c not in cols_high_missing]
    if len(active_numeric) >= 2:
        mins = data[active_numeric].min()
        maxs = data[active_numeric].max()
        ranges = maxs - mins
        # Avoid division by zero
        nonzero_ranges = ranges[ranges > 0]
        if len(nonzero_ranges) >= 2:
            ratio = nonzero_ranges.max() / nonzero_ranges.min()
            if ratio > 100:
                steps_info.append(
                    {
                        "step": "step_normalize",
                        "columns": active_numeric,
                        "reason": "Numeric columns have very different scales (ratio > 100)",
                    }
                )
                reasoning["step_normalize"] = (
                    f"Normalizing {len(active_numeric)} numeric column(s) "
                    f"(scale ratio {ratio:.0f})"
                )

    # -------------------------------------------------------------------
    # 4. Feature engineering - datetime
    # -------------------------------------------------------------------
    if datetime_cols:
        for dt_col in datetime_cols:
            steps_info.append(
                {
                    "step": "step_date",
                    "columns": [dt_col],
                    "reason": f"Extracting date features from '{dt_col}'",
                }
            )
        reasoning["step_date"] = (
            f"Extracting year/month/dayofweek from datetime column(s): " + ", ".join(datetime_cols)
        )

    # -------------------------------------------------------------------
    # 5. Feature engineering - correlation filter
    # -------------------------------------------------------------------
    if len(active_numeric) > 10:
        steps_info.append(
            {
                "step": "step_select_corr",
                "columns": active_numeric,
                "reason": "Removing highly correlated predictors (>10 numeric features)",
            }
        )
        reasoning["step_select_corr"] = (
            f"Filtering multicollinearity among {len(active_numeric)} numeric predictors "
            "(threshold=0.9)"
        )

    # -------------------------------------------------------------------
    # 6. Feature engineering - interactions
    # -------------------------------------------------------------------
    if pd.api.types.is_numeric_dtype(data[outcome]) and len(active_numeric) >= 2:
        # Find top 3 correlated pairs with outcome
        try:
            corrs = data[active_numeric].corrwith(data[outcome]).abs().dropna()
            top_cols = corrs.nlargest(min(3, len(corrs))).index.tolist()
            if len(top_cols) >= 2:
                pairs = []
                for i in range(len(top_cols)):
                    for j in range(i + 1, len(top_cols)):
                        pairs.append((top_cols[i], top_cols[j]))
                if pairs:
                    steps_info.append(
                        {
                            "step": "step_interact",
                            "columns": top_cols,
                            "reason": "Interaction terms for top correlated predictors",
                        }
                    )
                    reasoning["step_interact"] = (
                        f"Creating interactions among top {len(top_cols)} "
                        f"outcome-correlated predictors: " + ", ".join(top_cols)
                    )
        except Exception:
            pass

    # -------------------------------------------------------------------
    # 7. Time series features
    # -------------------------------------------------------------------
    # Single series: lag/rolling over row order, as before. Stacked panel
    # (dates repeat): lag/rolling within each series (group_by=id); these
    # steps were inserted before encoding above, so the id column still
    # exists when they run. Panel without an identifiable id, or with rows
    # out of date order within a series: no lag/rolling is suggested, since
    # row-order lags would mix series or reach forward in time.
    if is_ts and panel_ids is None:
        steps_info.extend(_ts_steps(None))
        reasoning.update(_ts_reasoning(None))

    # -------------------------------------------------------------------
    # Build the Recipe
    # -------------------------------------------------------------------
    if formula is not None:
        rec = recipe(formula, data)
    else:
        rec = recipe(f"{outcome} ~ .", data)

    for step in steps_info:
        step_name = step["step"]
        cols = step["columns"]

        if step_name == "step_rm":
            rec = rec.step_rm(cols)
        elif step_name == "step_impute_median":
            rec = rec.step_impute_median(cols)
        elif step_name == "step_impute_mode":
            rec = rec.step_impute_mode(cols)
        elif step_name == "step_other":
            rec = rec.step_other(cols, threshold=0.05)
        elif step_name == "step_dummy":
            rec = rec.step_dummy(cols)
        elif step_name == "step_normalize":
            rec = rec.step_normalize(cols)
        elif step_name == "step_date":
            rec = rec.step_date(cols[0], features=["year", "month", "dayofweek"])
        elif step_name == "step_select_corr":
            rec = rec.step_select_corr(outcome=outcome, threshold=0.9)
        elif step_name == "step_interact":
            # Build pairs from the listed columns
            pairs = []
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    pairs.append((cols[i], cols[j]))
            rec = rec.step_interact(pairs)
        elif step_name == "step_lag":
            rec = rec.step_lag(cols, lags=[1, 2, 3], group_by=step.get("group_by"))
        elif step_name == "step_rolling":
            rec = rec.step_rolling(cols, window=7, stats=["mean"], group_by=step.get("group_by"))

    return RecipeSuggestion(
        recipe=rec,
        steps=steps_info,
        reasoning=reasoning,
    )
