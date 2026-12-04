"""
Shared utilities for gradient boosting engines (XGBoost, LightGBM, CatBoost).

Includes:
- Column name sanitisation (characters that XGBoost/CatBoost disallow)
- extract_outputs logic for the three-DataFrame output pattern

The only engine-specific differences for extract_outputs are:
- How to get feature importance values from the model
- How to count the number of trees
"""

import re
import warnings
from collections.abc import Mapping
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


def sanitize_feature_names(columns: List[str]) -> List[str]:
    """Sanitize feature names by removing characters that XGBoost/CatBoost disallow.

    Replaces any non-word character (including ``[``, ``]``, ``<``, ``>``,
    spaces, commas, etc.) with underscores so that column names are compatible
    with all three gradient boosting backends.

    Parameters
    ----------
    columns : list of str
        Original column names.

    Returns
    -------
    list of str
        Sanitized column names.
    """
    return [re.sub(r"[^\w]", "_", col) for col in columns]


def monotone_constraints_for_columns(
    raw: Union[None, Dict[str, int], Sequence[int]],
    columns: Iterable[str],
) -> Optional[List[int]]:
    """Align a constraint spec to ``columns``.

    A dict maps feature name to -1, 0, or 1. Names are sanitized the same way
    as boosting column names. A sequence is positional and must match the
    column count. ``None`` means unconstrained.
    """
    if raw is None:
        return None
    names = list(columns)
    if isinstance(raw, Mapping):
        sanitized = {re.sub(r"[^\w]", "_", str(key)): int(value) for key, value in raw.items()}
        return [int(sanitized.get(col, 0)) for col in names]
    values = [int(value) for value in raw]
    if len(values) != len(names):
        warnings.warn(
            "monotone_constraints has length {0} but the model matrix has {1} "
            "columns; ignoring the constraint.".format(len(values), len(names)),
            UserWarning,
            stacklevel=2,
        )
        return None
    return values


def drop_intercept_for_monotone(X, spec: Any):
    """Drop a constant Intercept column when monotone constraints are set."""
    args = getattr(spec, "args", None) or {}
    if not isinstance(args, Mapping) or args.get("monotone_constraints") is None:
        return X
    columns = getattr(X, "columns", None)
    if columns is not None and "Intercept" in columns:
        return X.drop(columns=["Intercept"])
    return X


def assign_monotone_constraints(model_args: dict, spec: Any, columns, engine: str) -> dict:
    """Write engine-native monotone_constraints onto ``model_args``."""
    if getattr(spec, "mode", "regression") == "classification":
        return model_args
    args = getattr(spec, "args", None) or {}
    raw = args.get("monotone_constraints") if isinstance(args, Mapping) else None
    aligned = monotone_constraints_for_columns(raw, columns)
    if aligned is None:
        return model_args
    if engine == "xgboost":
        model_args["monotone_constraints"] = tuple(aligned)
    else:
        model_args["monotone_constraints"] = list(aligned)
    return model_args


def extract_outputs_gradient_boosting(
    fit,
    get_importance_values: Callable,
    get_n_trees: Callable,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Extract the three-DataFrame output structure for gradient boosting engines.

    Parameters
    ----------
    fit : ModelFit
        Fitted model object.
    get_importance_values : callable
        Function(model) -> np.ndarray that returns feature importance values.
    get_n_trees : callable
        Function(model) -> int that returns the number of trees.

    Returns
    -------
    tuple
        (outputs, feature_importance, stats) DataFrames.
    """
    from py_parsnip.utils.metrics_utils import calculate_engine_metrics

    model = fit.fit_data["model"]

    # ====================
    # 1. OUTPUTS DataFrame
    # ====================
    outputs_list = []

    # Training data
    y_train = fit.fit_data.get("y_train")
    fitted = fit.fit_data.get("fitted")
    residuals = fit.fit_data.get("residuals")

    if y_train is not None and fitted is not None:
        y_train_array = y_train.values if isinstance(y_train, pd.Series) else y_train
        # BOOST-S6: Use fitted values directly (combine_first always returns actuals when no NaN)
        forecast_train = np.asarray(fitted)

        train_df = pd.DataFrame(
            {
                "actuals": y_train_array,
                "fitted": fitted,
                "forecast": forecast_train,
                "residuals": residuals if residuals is not None else y_train_array - fitted,
                "split": "train",
            }
        )

        # Add model metadata
        train_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        train_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        train_df["group"] = "global"

        outputs_list.append(train_df)

    # Test data (if evaluated)
    if "test_predictions" in fit.evaluation_data:
        test_data = fit.evaluation_data["test_data"]
        test_preds = fit.evaluation_data["test_predictions"]
        outcome_col = fit.evaluation_data["outcome_col"]

        test_actuals = test_data[outcome_col].values
        test_predictions = test_preds[".pred"].values
        test_residuals = test_actuals - test_predictions

        # BOOST-S6: Use predictions directly as forecast for test split
        forecast_test = np.asarray(test_predictions)

        test_df = pd.DataFrame(
            {
                "actuals": test_actuals,
                "fitted": test_predictions,
                "forecast": forecast_test,
                "residuals": test_residuals,
                "split": "test",
            }
        )

        # Add model metadata
        test_df["model"] = fit.model_name if fit.model_name else fit.spec.model_type
        test_df["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
        test_df["group"] = "global"

        outputs_list.append(test_df)

    outputs = pd.concat(outputs_list, ignore_index=True) if outputs_list else pd.DataFrame()

    # Add date column if available in original data
    if not outputs.empty:
        _add_date_column(outputs, fit)

    # ====================
    # 2. FEATURE IMPORTANCE DataFrame
    # ====================
    feature_names = list(fit.blueprint.column_order)
    importance_values = get_importance_values(model)

    feature_importance = pd.DataFrame(
        {
            "variable": feature_names,
            "coefficient": importance_values,
            "std_error": np.nan,
            "t_stat": np.nan,
            "p_value": np.nan,
            "ci_0.025": np.nan,
            "ci_0.975": np.nan,
            "vif": np.nan,
        }
    )

    feature_importance = feature_importance.sort_values("coefficient", ascending=False).reset_index(
        drop=True
    )

    # Add model metadata
    feature_importance["model"] = fit.model_name if fit.model_name else fit.spec.model_type
    feature_importance["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
    feature_importance["group"] = "global"

    # ====================
    # 3. STATS DataFrame
    # ====================
    stats_rows = []

    # Training metrics
    if y_train is not None and fitted is not None:
        train_metrics = calculate_engine_metrics(
            y_train.values if isinstance(y_train, pd.Series) else y_train, fitted
        )

        for metric_name, value in train_metrics.items():
            stats_rows.append(
                {
                    "metric": metric_name,
                    "value": value,
                    "split": "train",
                }
            )

    # Test metrics (if evaluated)
    if "test_predictions" in fit.evaluation_data:
        test_data = fit.evaluation_data["test_data"]
        test_preds = fit.evaluation_data["test_predictions"]
        outcome_col = fit.evaluation_data["outcome_col"]

        test_actuals = test_data[outcome_col].values
        test_forecast = test_preds[".pred"].values

        test_metrics = calculate_engine_metrics(test_actuals, test_forecast)

        for metric_name, value in test_metrics.items():
            stats_rows.append(
                {
                    "metric": metric_name,
                    "value": value,
                    "split": "test",
                }
            )

    # Model information
    n_obs = fit.fit_data.get("n_obs", 0)
    stats_rows.extend(
        [
            {
                "metric": "formula",
                "value": fit.blueprint.formula if hasattr(fit.blueprint, "formula") else "",
                "split": "",
            },
            {"metric": "model_type", "value": fit.spec.model_type, "split": ""},
            {"metric": "model_class", "value": fit.fit_data.get("model_class", ""), "split": ""},
            {"metric": "n_obs_train", "value": n_obs, "split": "train"},
            {"metric": "n_trees", "value": get_n_trees(model), "split": ""},
        ]
    )

    # Add training date range
    train_dates = _get_training_dates(fit)
    if train_dates is not None and len(train_dates) > 0:
        stats_rows.extend(
            [
                {"metric": "train_start_date", "value": str(train_dates[0]), "split": "train"},
                {"metric": "train_end_date", "value": str(train_dates[-1]), "split": "train"},
            ]
        )

    stats = pd.DataFrame(stats_rows)

    # Add model metadata
    stats["model"] = fit.model_name if fit.model_name else fit.spec.model_type
    stats["model_group_name"] = fit.model_group_name if fit.model_group_name else ""
    stats["group"] = "global"

    return outputs, feature_importance, stats


def _add_date_column(outputs: pd.DataFrame, fit) -> None:
    """Add date column to outputs DataFrame if datetime data is available."""
    try:
        from py_parsnip.utils import _infer_date_column

        original_training_data = fit.fit_data.get("original_training_data")
        if original_training_data is not None:
            try:
                date_col = _infer_date_column(
                    original_training_data, spec_date_col=None, fit_date_col=None
                )

                # Extract training dates
                if date_col == "__index__":
                    train_dates = original_training_data.index.values
                else:
                    train_dates = original_training_data[date_col].values

                # For test data (if evaluated)
                test_dates = None
                original_test_data = fit.evaluation_data.get("original_test_data")
                if original_test_data is not None:
                    try:
                        if date_col == "__index__":
                            test_dates = original_test_data.index.values
                        else:
                            test_dates = original_test_data[date_col].values
                    except (KeyError, AttributeError):
                        pass

                # Combine dates based on split
                combined_dates = []
                train_count = (outputs["split"] == "train").sum()
                test_count = (outputs["split"] == "test").sum()

                # BUG-002: use a TAIL slice, not a leading one. step_lag +
                # step_naomit drops rows from the *start* of the data (NaN-padded
                # lag values), so the baked/surviving rows are the LAST N of the
                # original data. A leading slice train_dates[:train_count] would
                # shift every date earlier by the lag horizon. This matches the
                # tail-alignment used for truth/prediction at workflow.py:1872.
                if train_count > 0:
                    combined_dates.extend(train_dates[-train_count:])

                if test_count > 0 and test_dates is not None:
                    combined_dates.extend(test_dates[-test_count:])

                if len(combined_dates) == len(outputs):
                    outputs.insert(0, "date", combined_dates)

            except ValueError:
                pass
    except ImportError as e:
        # BOOST-W5: Warn instead of silently swallowing
        import warnings

        warnings.warn(
            f"Could not add date column: {e}",
            RuntimeWarning,
            stacklevel=2,
        )


def _get_training_dates(fit) -> Optional[np.ndarray]:
    """Extract training date array from fit data."""
    try:
        from py_parsnip.utils import _infer_date_column

        if fit.fit_data.get("original_training_data") is not None:
            date_col = _infer_date_column(
                fit.fit_data["original_training_data"], spec_date_col=None, fit_date_col=None
            )

            if date_col == "__index__":
                return fit.fit_data["original_training_data"].index.values  # type: ignore[no-any-return]
            else:
                return fit.fit_data["original_training_data"][date_col].values  # type: ignore[no-any-return]
    except (ValueError, ImportError, KeyError):
        pass

    return None
