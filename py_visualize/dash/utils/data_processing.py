"""Data processing utilities for the dashboard."""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any, Union

from py_visualize.dash.utils.contracts import normalize_coefficient_frame
from py_visualize.partial_residuals import partial_residuals_from_frames


def get_unique_values(df: pd.DataFrame, column: str) -> List[Any]:
    """Get unique values from a column, handling None/NaN."""
    if column not in df.columns:
        return []
    values = df[column].dropna().unique().tolist()
    return sorted([v for v in values if v is not None])


def create_model_unique_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create a unique model identifier from wflow_id, group, and model columns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'wflow_id', 'group', and 'model' columns

    Returns
    -------
    pd.DataFrame
        DataFrame with 'model_unique' column added
    """
    result = df.copy()

    if "wflow_id" in result.columns and "group" in result.columns and "model" in result.columns:
        # Create unique ID: wflow_id | group | model
        result["model_unique"] = (
            result["wflow_id"].astype(str)
            + " | "
            + result["group"].astype(str)
            + " | "
            + result["model"].astype(str)
        )
    elif "wflow_id" in result.columns and "model" in result.columns:
        # Fallback without group
        result["model_unique"] = (
            result["wflow_id"].astype(str) + " | " + result["model"].astype(str)
        )
    elif "model" in result.columns:
        # Fallback to just model if no wflow_id
        result["model_unique"] = result["model"].astype(str)

    return result


def get_model_unique_values(df: pd.DataFrame) -> List[str]:
    """
    Get unique model identifiers (wflow_id | group | model combinations).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'wflow_id', 'group', and 'model' columns

    Returns
    -------
    list
        Sorted list of unique model identifiers
    """
    if "wflow_id" in df.columns and "group" in df.columns and "model" in df.columns:
        unique_combos = df[["wflow_id", "group", "model"]].drop_duplicates()
        values = (
            unique_combos["wflow_id"].astype(str)
            + " | "
            + unique_combos["group"].astype(str)
            + " | "
            + unique_combos["model"].astype(str)
        ).tolist()
        return sorted(values)
    elif "wflow_id" in df.columns and "model" in df.columns:
        unique_combos = df[["wflow_id", "model"]].drop_duplicates()
        values = (
            unique_combos["wflow_id"].astype(str) + " | " + unique_combos["model"].astype(str)
        ).tolist()
        return sorted(values)
    elif "model" in df.columns:
        return sorted(df["model"].dropna().unique().tolist())
    return []


def filter_data(
    df: pd.DataFrame,
    model_group_name: Optional[Union[str, List[str]]] = None,
    group: Optional[Union[str, List[str]]] = None,
    model: Optional[Union[str, List[str]]] = None,
    model_type: Optional[Union[str, List[str]]] = None,
    model_unique: Optional[Union[str, List[str]]] = None,
    split: Optional[Union[str, List[str]]] = None,
    year: Optional[Union[int, List[int]]] = None,
    month: Optional[Union[int, List[int]]] = None,
    wflow_id: Optional[Union[str, List[str]]] = None,
) -> pd.DataFrame:
    """
    Filter DataFrame based on provided criteria.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to filter
    model_group_name : str or list, optional
        Filter by model group name
    group : str or list, optional
        Filter by group
    model : str or list, optional
        Filter by model name (original column)
    model_type : str or list, optional
        Filter by model type (same as model column, for renamed filter)
    model_unique : str or list, optional
        Filter by unique model ID (wflow_id | model)
    split : str or list, optional
        Filter by split (train/test/forecast)
    year : int or list, optional
        Filter by year
    month : int or list, optional
        Filter by month
    wflow_id : str or list, optional
        Filter by workflow ID

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame
    """
    filtered = df.copy()

    # Helper to convert single values to list
    def to_list(val):
        if val is None:
            return None
        if isinstance(val, (list, tuple)):
            return list(val)
        return [val]

    # Workflow ID filter (first, as it's the broadest)
    if wflow_id is not None and "wflow_id" in filtered.columns:
        vals = to_list(wflow_id)
        if vals and "All" not in vals:
            filtered = filtered[filtered["wflow_id"].isin(vals)]

    if model_group_name is not None and "model_group_name" in filtered.columns:
        vals = to_list(model_group_name)
        if vals and "All" not in vals:
            filtered = filtered[filtered["model_group_name"].isin(vals)]

    if group is not None and "group" in filtered.columns:
        vals = to_list(group)
        if vals and "All" not in vals:
            filtered = filtered[filtered["group"].isin(vals)]

    # Model unique filter (wflow_id | group | model combination)
    if model_unique is not None:
        vals = to_list(model_unique)
        if vals and "All" not in vals:
            # Create temporary model_unique column for filtering
            if (
                "wflow_id" in filtered.columns
                and "group" in filtered.columns
                and "model" in filtered.columns
            ):
                # Full format: wflow_id | group | model
                filtered["_model_unique"] = (
                    filtered["wflow_id"].astype(str)
                    + " | "
                    + filtered["group"].astype(str)
                    + " | "
                    + filtered["model"].astype(str)
                )
                filtered = filtered[filtered["_model_unique"].isin(vals)]
                filtered = filtered.drop("_model_unique", axis=1)
            elif "wflow_id" in filtered.columns and "model" in filtered.columns:
                # Fallback format: wflow_id | model
                filtered["_model_unique"] = (
                    filtered["wflow_id"].astype(str) + " | " + filtered["model"].astype(str)
                )
                filtered = filtered[filtered["_model_unique"].isin(vals)]
                filtered = filtered.drop("_model_unique", axis=1)
            elif "model" in filtered.columns:
                # Fallback to model column if no wflow_id
                filtered = filtered[filtered["model"].isin(vals)]

    # Model type filter (original model column)
    if model_type is not None and "model" in filtered.columns:
        vals = to_list(model_type)
        if vals and "All" not in vals:
            filtered = filtered[filtered["model"].isin(vals)]

    # Original model filter (for backward compatibility)
    if model is not None and "model" in filtered.columns:
        vals = to_list(model)
        if vals and "All" not in vals:
            filtered = filtered[filtered["model"].isin(vals)]

    if split is not None and "split" in filtered.columns:
        vals = to_list(split)
        if vals and "All" not in vals:
            filtered = filtered[filtered["split"].isin(vals)]

    # Date filtering
    if "date" in filtered.columns:
        if year is not None:
            vals = to_list(year)
            if vals and "All" not in [str(v) for v in vals]:
                filtered = filtered[pd.to_datetime(filtered["date"]).dt.year.isin(vals)]

        if month is not None:
            vals = to_list(month)
            if vals and "All" not in [str(v) for v in vals]:
                filtered = filtered[pd.to_datetime(filtered["date"]).dt.month.isin(vals)]

    return filtered


def aggregate_by_date(
    df: pd.DataFrame,
    freq: str = "M",
    value_columns: Optional[List[str]] = None,
    agg_func: str = "mean",
    group_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Aggregate DataFrame by date frequency.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with 'date' column
    freq : str
        Frequency for aggregation: 'D' (day), 'W' (week), 'M' (month),
        'Q' (quarter), 'Y' (year), 'ML' (month label), 'S' (split)
    value_columns : list, optional
        Columns to aggregate. If None, aggregates all numeric columns.
    agg_func : str
        Aggregation function: 'mean', 'sum', 'min', 'max'
    group_columns : list, optional
        Additional columns to group by (e.g., 'model', 'split')

    Returns
    -------
    pd.DataFrame
        Aggregated DataFrame
    """
    if "date" not in df.columns:
        return df

    result = df.copy()
    result["date"] = pd.to_datetime(result["date"])

    # Determine value columns
    if value_columns is None:
        value_columns = result.select_dtypes(include=[np.number]).columns.tolist()
        value_columns = [c for c in value_columns if c != "date"]

    # Aggregate
    agg_dict = {col: agg_func for col in value_columns if col in result.columns}

    if not agg_dict:
        return result

    # Handle special frequencies
    if freq == "S":
        # Aggregate by split (train/test)
        if "split" not in result.columns:
            return result
        groupers = ["split"]
        if group_columns:
            groupers = group_columns + groupers
        aggregated = result.groupby(groupers, as_index=False).agg(agg_dict)
        # Add a date column for plotting (use mean date per split)
        date_agg = result.groupby(groupers)["date"].mean().reset_index()
        aggregated = aggregated.merge(date_agg, on=groupers)
        return aggregated

    elif freq == "ML":
        # Month Label aggregation - aggregate by month name across all years
        result["month_label"] = result["date"].dt.strftime("%b")
        result["month_num"] = result["date"].dt.month
        groupers = ["month_label", "month_num"]
        if group_columns:
            groupers = group_columns + groupers
        aggregated = result.groupby(groupers, as_index=False).agg(agg_dict)
        # Sort by month number and drop it
        aggregated = aggregated.sort_values("month_num")
        # Create a synthetic date for plotting (use 2020 as base year)
        aggregated["date"] = pd.to_datetime("2020-" + aggregated["month_num"].astype(str) + "-15")
        aggregated = aggregated.drop(columns=["month_num"])
        return aggregated

    else:
        # Standard pandas frequency aggregation. Pandas 3 dropped the
        # uppercase month/quarter/year aliases this helper has always accepted.
        pandas_freq = {"M": "ME", "Q": "QE", "Y": "YE", "A": "YE", "H": "h"}.get(freq, freq)
        groupers = [pd.Grouper(key="date", freq=pandas_freq)]
        if group_columns:
            groupers = group_columns + groupers

        aggregated = result.groupby(groupers, as_index=False).agg(agg_dict)

        return aggregated


def pivot_outputs_to_wide(
    outputs: pd.DataFrame,
    date_freq: str = "M",
    value_column: str = "actuals",
    model_column: str = "model",
) -> pd.DataFrame:
    """
    Pivot outputs to wide format for dynamic table display.

    Parameters
    ----------
    outputs : pd.DataFrame
        Outputs from extract_outputs()
    date_freq : str
        Date frequency for columns: 'D', 'W', 'M', 'Q', 'Y', 'ML' (Month Label), 'S' (Split)
    value_column : str
        Column to use as values
    model_column : str
        Column to use for row identification

    Returns
    -------
    pd.DataFrame
        Wide-format DataFrame with dates as columns
    """
    if outputs.empty:
        return pd.DataFrame()

    df = outputs.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Create period column based on frequency
    if date_freq == "S":
        # Split aggregation: columns are train/test
        if "split" not in df.columns:
            return pd.DataFrame()
        df["period"] = df["split"].str.title()  # Train, Test
    elif date_freq == "Y":
        df["period"] = df["date"].dt.year
    elif date_freq == "Q":
        df["period"] = df["date"].dt.to_period("Q").astype(str)
    elif date_freq == "M":
        df["period"] = df["date"].dt.strftime("%Y-%m")
    elif date_freq == "W":
        df["period"] = df["date"].dt.strftime("%Y-W%W")
    elif date_freq == "ML":
        # Month Label: average over Jan, Feb, Mar, etc. (across all years)
        df["period"] = df["date"].dt.strftime("%b")  # Jan, Feb, Mar, etc.
    else:  # Daily
        df["period"] = df["date"].dt.strftime("%Y-%m-%d")

    # Aggregate by period and model
    agg_df = df.groupby([model_column, "period"])[value_column].mean().reset_index()

    # Pivot
    pivoted = agg_df.pivot(index=model_column, columns="period", values=value_column)

    # For Month Label, sort columns by month order
    if date_freq == "ML":
        month_order = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]
        existing_months = [m for m in month_order if m in pivoted.columns]
        pivoted = pivoted[existing_months]

    # For Split, ensure Train comes before Test
    if date_freq == "S":
        split_order = ["Train", "Test", "Forecast"]
        existing_splits = [s for s in split_order if s in pivoted.columns]
        pivoted = pivoted[existing_splits]

    pivoted = pivoted.reset_index()

    return pivoted


def create_model_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create unique model identifier from model name and formula.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with 'model' column and optionally 'formula'

    Returns
    -------
    pd.DataFrame
        DataFrame with 'model_id' column added
    """
    result = df.copy()

    if "formula" in result.columns:
        result["model_id"] = result["model"].astype(str) + " - " + result["formula"].astype(str)
    else:
        result["model_id"] = result["model"].astype(str)

    return result


def get_train_test_dates(outputs: pd.DataFrame) -> Dict[str, Optional[str]]:
    """
    Extract train/test date ranges from outputs.

    Parameters
    ----------
    outputs : pd.DataFrame
        Outputs from extract_outputs()

    Returns
    -------
    dict
        Dictionary with train_start, train_end, test_start, test_end, forecast_days
    """
    result = {
        "train_start": None,
        "train_end": None,
        "test_start": None,
        "test_end": None,
        "forecast_days": 0,
    }

    if outputs.empty or "date" not in outputs.columns or "split" not in outputs.columns:
        return result

    df = outputs.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Train dates
    train_data = df[df["split"] == "train"]
    if not train_data.empty:
        train_min = train_data["date"].min()
        train_max = train_data["date"].max()
        if pd.notna(train_min):
            result["train_start"] = train_min.strftime("%Y-%m-%d")
        if pd.notna(train_max):
            result["train_end"] = train_max.strftime("%Y-%m-%d")

    # Test dates
    test_data = df[df["split"] == "test"]
    if not test_data.empty:
        test_min = test_data["date"].min()
        test_max = test_data["date"].max()
        if pd.notna(test_min):
            result["test_start"] = test_min.strftime("%Y-%m-%d")
        if pd.notna(test_max):
            result["test_end"] = test_max.strftime("%Y-%m-%d")

    # Forecast days
    forecast_data = df[df["split"] == "forecast"]
    if not forecast_data.empty:
        result["forecast_days"] = len(forecast_data)

    return result


def calculate_partial_residuals(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    processed_data: pd.DataFrame,
    variable: str,
) -> pd.DataFrame:
    """
    Calculate partial residuals for a given variable.

    Partial residual = residual + coefficient * variable_value.

    The computation lives in :func:`py_visualize.partial_residuals.partial_residuals_from_frames`
    so the Dash callback and this wrapper share one implementation. ``processed_data``
    should be the baked design matrix, on the same scale as the fitted model.
    """
    return partial_residuals_from_frames(outputs, coefficients, processed_data, variable)


def prepare_scatter_data(
    outputs: pd.DataFrame,
    processed_data: pd.DataFrame,
    x_variable: str,
    y_type: str = "actuals",
) -> pd.DataFrame:
    """
    Prepare data for scatter plot visualization.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    processed_data : pd.DataFrame
        Processed input data
    x_variable : str
        Variable for x-axis
    y_type : str
        Type for y-axis: 'actuals', 'fitted', 'residuals'

    Returns
    -------
    pd.DataFrame
        Merged DataFrame ready for scatter plot
    """
    if x_variable not in processed_data.columns:
        return pd.DataFrame()

    result = outputs.copy()

    # Merge with processed data
    if "date" in processed_data.columns and "date" in result.columns:
        var_data = processed_data[["date", x_variable]].copy()
        result = result.merge(var_data, on="date", how="left")

    # Add y column based on type
    if y_type in result.columns:
        result["y_value"] = result[y_type]

    return result


# ============ Grouped Analysis Aggregation Functions ============


def aggregate_outputs_by_workflow(outputs: pd.DataFrame, agg_method: str = "sum") -> pd.DataFrame:
    """
    Aggregate outputs across groups for each workflow.

    Creates a "total" view by summing (or averaging) actuals, fitted, and forecast
    values across all groups for each workflow and date combination.

    Parameters
    ----------
    outputs : pd.DataFrame
        Outputs from extract_outputs() with columns: date, group, wflow_id, model,
        split, actuals, fitted, forecast, residuals
    agg_method : str
        Aggregation method: 'sum' (default) or 'mean'

    Returns
    -------
    pd.DataFrame
        Aggregated outputs with group='ALL' and recalculated residuals
    """
    if outputs.empty:
        return outputs

    required_cols = ["wflow_id", "model", "date", "split"]
    if not all(col in outputs.columns for col in required_cols):
        return outputs

    result = outputs.copy()

    # Define value columns to aggregate
    value_cols = ["actuals", "fitted", "forecast"]
    value_cols = [c for c in value_cols if c in result.columns]

    if not value_cols:
        return outputs

    # Group by workflow, model, date, split (aggregate across groups)
    groupby_cols = ["wflow_id", "model", "date", "split"]

    # Add model_group_name if present AND has non-null values
    # (groupby with all-NaN column returns empty result)
    if "model_group_name" in result.columns and result["model_group_name"].notna().any():
        groupby_cols.append("model_group_name")

    # Create aggregation dict
    agg_dict = {col: agg_method for col in value_cols}

    # Count groups for reference
    agg_dict["group"] = "nunique"

    aggregated = result.groupby(groupby_cols, as_index=False).agg(agg_dict)

    # Rename group count column
    aggregated = aggregated.rename(columns={"group": "group_count"})

    # Set group to 'ALL' to indicate aggregated data
    aggregated["group"] = "ALL"

    # Recalculate residuals
    if "actuals" in aggregated.columns and "fitted" in aggregated.columns:
        aggregated["residuals"] = aggregated["actuals"] - aggregated["fitted"]

    # Create new model_unique identifier
    aggregated["model_unique"] = (
        aggregated["wflow_id"].astype(str) + " | ALL | " + aggregated["model"].astype(str)
    )

    return aggregated


def aggregate_stats_by_workflow(stats: pd.DataFrame, agg_method: str = "mean") -> pd.DataFrame:
    """
    Average metrics across groups for each workflow.

    Creates workflow-level summary statistics by averaging metrics like RMSE,
    MAE, SMAPE, R², etc. across all groups.

    Parameters
    ----------
    stats : pd.DataFrame
        Stats from extract_outputs() with columns: wflow_id, group, model, split,
        metric, .estimate
    agg_method : str
        Aggregation method: 'mean' (default) or 'median'

    Returns
    -------
    pd.DataFrame
        Aggregated stats with group='ALL' and group_count column
    """
    if stats.empty:
        return stats

    required_cols = ["wflow_id", "model"]
    if not all(col in stats.columns for col in required_cols):
        return stats

    result = stats.copy()

    # Group by workflow, model, split, metric (aggregate across groups)
    groupby_cols = ["wflow_id", "model"]

    if "split" in result.columns:
        groupby_cols.append("split")
    if "metric" in result.columns:
        groupby_cols.append("metric")
    # Only add model_group_name if it has non-null values
    if "model_group_name" in result.columns and result["model_group_name"].notna().any():
        groupby_cols.append("model_group_name")

    # Create aggregation dict - handle both '.estimate' and 'value' column names
    agg_dict = {}
    if ".estimate" in result.columns:
        agg_dict[".estimate"] = agg_method
    elif "value" in result.columns:
        agg_dict["value"] = agg_method

    # Count groups
    if "group" in result.columns:
        agg_dict["group"] = "nunique"

    if not agg_dict:
        return stats

    aggregated = result.groupby(groupby_cols, as_index=False).agg(agg_dict)

    # Rename group count column if present
    if "group" in aggregated.columns:
        aggregated = aggregated.rename(columns={"group": "group_count"})

    # Set group to 'ALL'
    aggregated["group"] = "ALL"

    # Create new model_unique identifier
    aggregated["model_unique"] = (
        aggregated["wflow_id"].astype(str) + " | ALL | " + aggregated["model"].astype(str)
    )

    return aggregated


def aggregate_coefficients_by_workflow(
    coefficients: pd.DataFrame, agg_method: str = "mean"
) -> pd.DataFrame:
    """
    Average coefficients across groups for each workflow.

    Creates workflow-level coefficient summaries by averaging estimates and
    standard errors across all groups.

    Parameters
    ----------
    coefficients : pd.DataFrame
        Coefficients from extract_outputs() with columns: wflow_id, group, model,
        variable, estimate, std_error, p_value, etc.
    agg_method : str
        Aggregation method: 'mean' (default)

    Returns
    -------
    pd.DataFrame
        Aggregated coefficients with group='ALL', group_count, and significant_groups
    """
    if coefficients.empty:
        return coefficients

    coefficients = normalize_coefficient_frame(coefficients)

    required_cols = ["wflow_id", "model", "variable"]
    if not all(col in coefficients.columns for col in required_cols):
        return coefficients

    result = coefficients.copy()

    # Group by workflow, model, variable (aggregate across groups)
    groupby_cols = ["wflow_id", "model", "variable"]

    # Only add model_group_name if it has non-null values
    if "model_group_name" in result.columns and result["model_group_name"].notna().any():
        groupby_cols.append("model_group_name")

    # Create aggregation dict
    agg_dict = {}

    # Numeric columns to average (include both 'estimate' and 'coefficient' for compatibility)
    numeric_cols = [
        "estimate",
        "coefficient",
        "std_error",
        "conf_low",
        "conf_high",
        "vif",
        "importance",
        "z_stat",
    ]
    for col in numeric_cols:
        if col in result.columns:
            agg_dict[col] = agg_method

    # Count groups
    if "group" in result.columns:
        agg_dict["group"] = "nunique"

    # Count significant groups (p < 0.05)
    if "p_value" in result.columns:
        # Calculate before aggregation
        result["_is_significant"] = (result["p_value"] < 0.05).astype(int)
        agg_dict["_is_significant"] = "sum"
        agg_dict["p_value"] = agg_method

    if not agg_dict:
        return coefficients

    aggregated = result.groupby(groupby_cols, as_index=False).agg(agg_dict)

    # Rename columns
    if "group" in aggregated.columns:
        aggregated = aggregated.rename(columns={"group": "group_count"})
    if "_is_significant" in aggregated.columns:
        aggregated = aggregated.rename(columns={"_is_significant": "significant_groups"})

    # Set group to 'ALL'
    aggregated["group"] = "ALL"

    # Create new model_unique identifier
    aggregated["model_unique"] = (
        aggregated["wflow_id"].astype(str) + " | ALL | " + aggregated["model"].astype(str)
    )

    return aggregated


def get_workflow_options_for_grouped(outputs: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Get dropdown options for workflow selection in grouped analysis mode.

    Returns unique workflow + model combinations without group suffix.

    Parameters
    ----------
    outputs : pd.DataFrame
        Outputs DataFrame

    Returns
    -------
    list
        List of dicts with 'label' and 'value' keys for dropdown
    """
    if outputs.empty or "wflow_id" not in outputs.columns or "model" not in outputs.columns:
        return []

    # Get unique workflow + model combinations
    unique_combos = outputs[["wflow_id", "model"]].drop_duplicates()

    options = []
    for _, row in unique_combos.iterrows():
        value = f"{row['wflow_id']} | ALL | {row['model']}"
        label = f"{row['wflow_id']} | {row['model']} (All Groups)"
        options.append({"label": label, "value": value})

    return sorted(options, key=lambda x: x["label"])
