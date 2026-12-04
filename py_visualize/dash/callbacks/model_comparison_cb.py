"""Callbacks for Model Comparison page (Page 3) - Scalable for thousands of models."""

from dash import Input, Output, State, ctx, no_update, dash_table, dcc, ALL
from dash.exceptions import PreventUpdate
import dash_bootstrap_components as dbc
from dash import html
import pandas as pd
import numpy as np
from typing import Optional, List, Any, Dict
import logging

logger = logging.getLogger(__name__)

# Optional dependency: py_story (SHAP/PDP analysis)
try:
    from py_story import ModelStory
    from py_story.visualizations import plot_single_relationship

    HAS_STORY = True
except ImportError:
    HAS_STORY = False

from py_visualize.dash.utils.model_ids import transform_model_ids_for_grouped_analysis
from py_visualize.dash.utils.contracts import (
    canonical_metric_name,
    dedupe_canonical_metrics,
    first_present_column,
    metric_lookup_names,
    normalize_coefficient_frame,
    normalize_metric_frame,
)
from py_visualize.dash.utils.fitted_access import retrieve_fitted_model as _retrieve_fitted_model
from py_visualize.dash.utils.data_processing import (
    filter_data,
    get_model_unique_values,
    aggregate_outputs_by_workflow,
    aggregate_stats_by_workflow,
    aggregate_coefficients_by_workflow,
)
from py_visualize.partial_residuals import partial_residuals_from_frames
from py_visualize.dash.utils.metrics import (
    calculate_metric,
    AVAILABLE_METRICS,
)
from py_visualize.dash.components.plots import (
    create_multi_model_plot,
    create_multi_model_residuals_plot,
    apply_theme,
    MODEL_COLORS,
)
from py_visualize.dash.components.tables import (
    create_heatmap_style_conditions,
    create_empty_state,
)
from py_visualize.dash.components.metric_slicers import (
    calculate_model_metrics,
    create_metric_slicers_row,
    filter_models_by_slicers,
    get_available_metrics,
    format_metric_name,
    DEFAULT_SLICER_METRICS,
    CV_SLICER_METRICS,
)
from py_visualize.dash.utils.formula_parsing import (
    build_variable_index,
    filter_models_by_variables,
    filter_models_by_variable_count,
)
from py_visualize.dash.components.variable_filters import (
    create_variable_filter_panel,
    create_variable_filter_empty_state,
)


def add_hierarchy_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add all date hierarchy columns to DataFrame."""
    if "date" not in df.columns:
        return df

    result = df.copy()
    result["date"] = pd.to_datetime(result["date"])

    # Year
    result["year"] = result["date"].dt.year

    # Quarter (Q1, Q2, Q3, Q4)
    result["quarter"] = "Q" + result["date"].dt.quarter.astype(str)

    # Month (2020-01, etc.)
    result["month"] = result["date"].dt.strftime("%Y-%m")

    # Month Label (Jan, Feb, etc.)
    result["month_label"] = result["date"].dt.strftime("%b")

    # Week Number (W01, W02, etc.)
    result["week"] = "W" + result["date"].dt.isocalendar().week.astype(str).str.zfill(2)

    # Season (Winter: Dec-Feb, Spring: Mar-May, Summer: Jun-Aug, Fall: Sep-Nov)
    month = result["date"].dt.month
    result["season"] = pd.cut(
        month,
        bins=[0, 2, 5, 8, 11, 12],
        labels=["Winter", "Spring", "Summer", "Fall", "Winter"],
        ordered=False,
    )
    # Fix December -> Winter
    result.loc[month == 12, "season"] = "Winter"

    return result


def aggregate_by_hierarchy(
    df: pd.DataFrame,
    hierarchy_levels: List[str],
    value_columns: List[str],
    group_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Aggregate data by multiple hierarchy levels.

    Parameters
    ----------
    df : pd.DataFrame
        Data with hierarchy columns added
    hierarchy_levels : list
        List of hierarchy levels to group by: 'split', 'year', 'quarter', 'month', 'week', 'season', 'month_label'
    value_columns : list
        Columns to aggregate
    group_columns : list, optional
        Additional columns to group by (e.g., ['model'])

    Returns
    -------
    pd.DataFrame
        Aggregated data
    """
    if not hierarchy_levels:
        hierarchy_levels = ["month"]  # Default

    # Build group columns
    groupers = []
    if group_columns:
        groupers.extend(group_columns)

    # Add hierarchy columns that exist
    for level in hierarchy_levels:
        if level in df.columns:
            groupers.append(level)

    if not groupers:
        return df

    # Aggregate
    agg_dict = {col: "mean" for col in value_columns if col in df.columns}
    if not agg_dict:
        return df

    aggregated = df.groupby(groupers, as_index=False).agg(agg_dict)

    # Create combined period label
    if len(hierarchy_levels) > 0:
        period_parts = []
        for level in hierarchy_levels:
            if level in aggregated.columns:
                period_parts.append(aggregated[level].astype(str))
        if period_parts:
            aggregated["period"] = period_parts[0]
            for part in period_parts[1:]:
                aggregated["period"] = aggregated["period"] + " | " + part

    return aggregated


def create_summary_stats_table(
    outputs: pd.DataFrame,
    selected_models: List[str],
    stats: pd.DataFrame,
    coefficients: pd.DataFrame,
    cv_results: Optional[pd.DataFrame] = None,
    theme: str = "emerald_dark",
    selected_metrics: Optional[List[str]] = None,
    decimal_places: int = 2,
    show_formula: bool = False,
    show_parameters: bool = False,
    show_residual_stats: bool = False,
    rows_per_page: int = 10,
):
    """
    Create summary statistics table with models as rows and metrics as columns.
    Splits by train/test and includes CV metrics if available.
    Uses DataTable for sorting capability.

    Format:
    Model ID | Formula (optional) | Parameters (optional) | RMSE (Train) | RMSE (Resample) | RMSE (Test) | ...

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    selected_models : list
        List of model IDs to include
    stats : pd.DataFrame
        Model statistics
    coefficients : pd.DataFrame
        Model coefficients
    cv_results : pd.DataFrame, optional
        Cross-validation results
    theme : str, default 'emerald_dark'
        Theme name ('emerald_dark' or 'light')
    selected_metrics : list, optional
        List of metrics to show (from Model Selection filter)
        If None, shows all default metrics
    decimal_places : int, default 2
        Number of decimal places to display for numeric values
    show_formula : bool, default False
        Whether to show the formula column
    show_parameters : bool, default False
        Whether to show the parameters/hyperparameters column
    show_residual_stats : bool, default False
        Whether to show Max P-Value and Max VIF columns
    rows_per_page : int, default 10
        Number of rows to show per page (controls table height)

    Returns
    -------
    dash_table.DataTable or html.Div
        DataTable with summary statistics or message div
    """
    from py_visualize.dash.themes import get_datatable_styles

    # Get theme styles upfront
    theme_styles = get_datatable_styles(theme)

    if not selected_models:
        # Return empty DataTable so ID always exists for callbacks
        return dash_table.DataTable(
            id="compare-summary-datatable",
            data=[],
            columns=[{"name": "Message", "id": "message"}],
            row_selectable="multi",
            selected_rows=[],
            style_table=theme_styles["style_table"],
            style_cell=theme_styles["style_cell"],
            style_header=theme_styles["style_header"],
        )

    # Default metrics to show (output-based metrics calculated from actuals/fitted)
    default_metrics = ["rmse", "mae", "smape", "r_squared", "mda"]

    # Output-based metrics that can be calculated from actuals/fitted.
    # ``rsq`` remains accepted so an older selector value still resolves.
    output_based_metrics = {
        "rmse",
        "mae",
        "mape",
        "smape",
        "rsq",
        "mda",
        "r_squared",
        "adj_rsq",
        "adj_r_squared",
    }

    # Stats-based metrics that come from the stats DataFrame
    stats_based_metrics = {
        "durbin_watson",
        "ljung_box_p",
        "ljung_box_pvalue",
        "shapiro_wilk_p",
        "shapiro_wilk_stat",
        "breusch_pagan_p",
        "breusch_pagan_pvalue",
        "aic",
        "bic",
        "f_statistic",
        "f_pvalue",
        "rse",
        "log_likelihood",
        "residual_std_error",
        "jarque_bera_pvalue",
        "white_pvalue",
    }

    # Coefficient-based metrics
    coef_based_metrics = {
        "max_p_value",
        "min_p_value",
        "mean_p_value",
        "max_vif",
        "mean_vif",
        "num_significant_coefs",
        "num_coefs",
    }

    # All supported metrics
    all_supported_metrics = output_based_metrics | stats_based_metrics | coef_based_metrics

    # ALWAYS show default metrics, then ADD any additional selected metrics.
    # Base metrics (rmse, mae, smape, r_squared, mda) stay visible.
    metrics_to_show = list(default_metrics)  # Start with defaults

    if selected_metrics:
        # Add any selected metrics that aren't already in defaults
        for m in selected_metrics:
            key = canonical_metric_name(m)
            if key not in metrics_to_show and (
                key in all_supported_metrics or m in all_supported_metrics
            ):
                metrics_to_show.append(key)

    metrics_to_show = dedupe_canonical_metrics(metrics_to_show)

    # Separate metrics by type for different handling
    output_metrics = [
        m for m in metrics_to_show if m in output_based_metrics or m in default_metrics
    ]
    stat_metrics = [m for m in metrics_to_show if m in stats_based_metrics]
    coef_metrics = [m for m in metrics_to_show if m in coef_based_metrics]

    # Filter out residual diagnostics (durbin_watson, max_p_value, max_vif) unless show_residual_stats is enabled
    # These should only appear when the "Show Residual Stats" checkbox is ticked
    if not show_residual_stats:
        residual_diag_metrics = {"durbin_watson", "max_p_value", "max_vif"}
        stat_metrics = [m for m in stat_metrics if m not in residual_diag_metrics]
        coef_metrics = [m for m in coef_metrics if m not in residual_diag_metrics]

    # Determine available splits - include resample if cv_results provided
    has_cv = cv_results is not None and not cv_results.empty

    # Base splits from outputs
    available_splits = []
    if "split" in outputs.columns:
        unique_splits = outputs["split"].dropna().unique().tolist()
        # Order: train, resample, test
        for s in ["train", "test"]:
            if s in unique_splits:
                available_splits.append(s)
    else:
        available_splits = ["train", "test"]

    # Add resample if cv_results provided (insert between train and test)
    if has_cv:
        if "test" in available_splits:
            idx = available_splits.index("test")
            available_splits.insert(idx, "resample")
        else:
            available_splits.append("resample")

    splits = available_splits if available_splits else ["train", "test"]

    # Pre-compute model_unique column for coefficients DataFrame for faster, more reliable filtering
    coefs_with_unique = coefficients.copy() if not coefficients.empty else pd.DataFrame()
    if not coefs_with_unique.empty:
        if (
            "wflow_id" in coefs_with_unique.columns
            and "group" in coefs_with_unique.columns
            and "model" in coefs_with_unique.columns
        ):
            coefs_with_unique["_model_unique"] = (
                coefs_with_unique["wflow_id"].astype(str)
                + " | "
                + coefs_with_unique["group"].astype(str)
                + " | "
                + coefs_with_unique["model"].astype(str)
            )
        elif "wflow_id" in coefs_with_unique.columns and "model" in coefs_with_unique.columns:
            coefs_with_unique["_model_unique"] = (
                coefs_with_unique["wflow_id"].astype(str)
                + " | "
                + coefs_with_unique["model"].astype(str)
            )
        elif "model" in coefs_with_unique.columns:
            coefs_with_unique["_model_unique"] = coefs_with_unique["model"].astype(str)

    rows_data = []

    for model_id in selected_models:
        row = {"model_id": model_id}

        # Get model display name - use full model_id for unique identification
        display_name = str(model_id)[:40]  # Truncate for display
        if len(str(model_id)) > 40:
            display_name += "..."
        row["model"] = display_name

        # Get formula for this model from stats
        formula = ""
        parameters = ""
        if not stats.empty and "metric" in stats.columns and "value" in stats.columns:
            model_stats = filter_data(stats, model_unique=model_id)
            formula_rows = (
                model_stats[model_stats["metric"] == "formula"]
                if "metric" in model_stats.columns
                else pd.DataFrame()
            )
            if not formula_rows.empty and "value" in formula_rows.columns:
                formula = str(formula_rows["value"].iloc[0])
                if formula == "nan":
                    formula = ""

            # Get parameters/hyperparameters for this model from stats
            params_rows = (
                model_stats[model_stats["metric"] == "parameters"]
                if "metric" in model_stats.columns
                else pd.DataFrame()
            )
            if not params_rows.empty and "value" in params_rows.columns:
                parameters = str(params_rows["value"].iloc[0])
                if parameters == "nan" or parameters == "{}" or parameters == "None":
                    parameters = ""
                # Format parameters for display (compact JSON-like format)
                if parameters:
                    try:
                        import ast

                        params_dict = (
                            ast.literal_eval(parameters) if parameters.startswith("{") else {}
                        )
                        if params_dict:
                            # Format as key=value pairs, compact
                            parameters = ", ".join(f"{k}={v}" for k, v in params_dict.items())
                    except (ValueError, SyntaxError):
                        pass  # Keep original string if parsing fails

        row["_formula"] = formula  # Store formula in hidden field for tooltip
        row["_parameters"] = parameters  # Store parameters in hidden field for tooltip

        # Filter outputs for this model
        model_outputs = filter_data(outputs, model_unique=model_id)

        if model_outputs.empty:
            continue

        # Calculate metrics by split
        for split in splits:
            if split == "resample" and has_cv:
                # Get metrics from cv_results for resample split
                # Parse model_id which is formatted as: wflow_id | group | model or wflow_id | model
                parts = str(model_id).split(" | ")
                if len(parts) >= 3:
                    wflow_id_val, group_val, model_name = parts[0], parts[1], parts[2]
                elif len(parts) == 2:
                    wflow_id_val, model_name = parts[0], parts[1]
                    group_val = None
                else:
                    model_name = model_id
                    wflow_id_val = None
                    group_val = None

                # Filter cv_results for this model - try multiple matching strategies
                model_cv = cv_results.copy()

                # Match by wflow_id if available
                if wflow_id_val and "wflow_id" in model_cv.columns:
                    model_cv = model_cv[model_cv["wflow_id"] == wflow_id_val]

                # Match by group if available
                if group_val and "group" in model_cv.columns:
                    model_cv = model_cv[model_cv["group"] == group_val]

                # Match by model name if still have multiple
                if "model" in model_cv.columns and len(model_cv) > 1:
                    model_cv_filtered = model_cv[model_cv["model"] == model_name]
                    if not model_cv_filtered.empty:
                        model_cv = model_cv_filtered

                if model_cv.empty:
                    for metric in output_metrics:
                        row[f"{metric}_{split}"] = np.nan
                else:
                    # Average metrics across folds (only output-based metrics).
                    # Accept the yardstick name and the legacy ``rsq`` alias.
                    for metric in output_metrics:
                        names = metric_lookup_names(metric)
                        value = None
                        for name in names:
                            if name in model_cv.columns:
                                value = float(model_cv[name].mean())
                                break
                            if f"{name}_mean" in model_cv.columns:
                                value = float(model_cv[f"{name}_mean"].mean())
                                break
                        if (
                            value is None
                            and "mean" in model_cv.columns
                            and "metric" in model_cv.columns
                        ):
                            metric_rows = model_cv[model_cv["metric"].isin(names)]
                            if not metric_rows.empty:
                                value = float(metric_rows["mean"].mean())
                        row[f"{metric}_{split}"] = np.nan if value is None else value
            else:
                # Regular split from outputs
                split_data = (
                    model_outputs[model_outputs["split"] == split]
                    if "split" in model_outputs.columns
                    else model_outputs
                )

                if split_data.empty:
                    for metric in output_metrics:
                        row[f"{metric}_{split}"] = np.nan
                    continue

                actuals = (
                    split_data["actuals"].values
                    if "actuals" in split_data.columns
                    else np.array([])
                )
                fitted = (
                    split_data["fitted"].values if "fitted" in split_data.columns else np.array([])
                )

                if len(actuals) > 0 and len(fitted) > 0:
                    # Only calculate output-based metrics (not stats/coef metrics)
                    for metric in output_metrics:
                        try:
                            value = calculate_metric(actuals, fitted, metric)
                            row[f"{metric}_{split}"] = value
                        except Exception as e:
                            logger.warning(f"Metric calculation failed for {metric}/{split}: {e}")
                            row[f"{metric}_{split}"] = np.nan
                else:
                    for metric in output_metrics:
                        row[f"{metric}_{split}"] = np.nan

        # Get stats-based metrics from stats DataFrame (no split suffix - model-level metrics)
        if not stats.empty and "metric" in stats.columns and "value" in stats.columns:
            model_stats = filter_data(stats, model_unique=model_id)
            if "metric" in model_stats.columns:
                # Fetch all requested stat metrics
                for metric in stat_metrics:
                    # Try different name variations
                    metric_names_to_try = [
                        metric,
                        metric.replace("_p", "_pvalue"),
                        metric.replace("_pvalue", "_p"),
                    ]
                    for metric_name in metric_names_to_try:
                        metric_rows = model_stats[model_stats["metric"] == metric_name]
                        if not metric_rows.empty and "value" in metric_rows.columns:
                            val = metric_rows["value"].iloc[0]
                            if pd.notna(val):
                                try:
                                    row[metric] = float(val)
                                except (ValueError, TypeError):
                                    row[metric] = np.nan
                            break

        # Get coefficient-based metrics from coefficients DataFrame
        # Use pre-computed _model_unique column for reliable per-model filtering
        if not coefs_with_unique.empty and "_model_unique" in coefs_with_unique.columns:
            coefs_filtered = coefs_with_unique[coefs_with_unique["_model_unique"] == model_id]
        else:
            coefs_filtered = (
                filter_data(coefficients, model_unique=model_id)
                if not coefficients.empty
                else pd.DataFrame()
            )
        if not coefs_filtered.empty:
            # Fetch all requested coefficient metrics
            for metric in coef_metrics:
                if metric == "max_p_value" and "p_value" in coefs_filtered.columns:
                    p_vals = coefs_filtered["p_value"].dropna()
                    if len(p_vals) > 0:
                        row["max_p_value"] = p_vals.max()
                elif metric == "min_p_value" and "p_value" in coefs_filtered.columns:
                    p_vals = coefs_filtered["p_value"].dropna()
                    if len(p_vals) > 0:
                        row["min_p_value"] = p_vals.min()
                elif metric == "mean_p_value" and "p_value" in coefs_filtered.columns:
                    p_vals = coefs_filtered["p_value"].dropna()
                    if len(p_vals) > 0:
                        row["mean_p_value"] = p_vals.mean()
                elif metric == "max_vif" and "vif" in coefs_filtered.columns:
                    vif_vals = coefs_filtered["vif"].dropna()
                    if len(vif_vals) > 0:
                        row["max_vif"] = vif_vals.max()
                elif metric == "mean_vif" and "vif" in coefs_filtered.columns:
                    vif_vals = coefs_filtered["vif"].dropna()
                    if len(vif_vals) > 0:
                        row["mean_vif"] = vif_vals.mean()
                elif metric == "num_significant_coefs" and "p_value" in coefs_filtered.columns:
                    p_vals = coefs_filtered["p_value"].dropna()
                    if len(p_vals) > 0:
                        row["num_significant_coefs"] = (p_vals <= 0.05).sum()
                elif metric == "num_coefs":
                    row["num_coefs"] = len(coefs_filtered)

        # Also fetch residual stats if show_residual_stats is enabled (even if not in selected metrics)
        if show_residual_stats:
            # Get durbin_watson from stats if not already fetched
            if "durbin_watson" not in row and not stats.empty and "metric" in stats.columns:
                residual_model_stats = filter_data(stats, model_unique=model_id)
                if "metric" in residual_model_stats.columns:
                    dw_rows = residual_model_stats[
                        residual_model_stats["metric"] == "durbin_watson"
                    ]
                    if not dw_rows.empty and "value" in dw_rows.columns:
                        val = dw_rows["value"].iloc[0]
                        if pd.notna(val):
                            try:
                                row["durbin_watson"] = float(val)
                            except (ValueError, TypeError):
                                pass

            # Get max_p_value and max_vif from coefficients if not already fetched
            if not coefs_filtered.empty:
                if "max_p_value" not in row and "p_value" in coefs_filtered.columns:
                    p_vals = coefs_filtered["p_value"].dropna()
                    if len(p_vals) > 0:
                        row["max_p_value"] = p_vals.max()
                if "max_vif" not in row and "vif" in coefs_filtered.columns:
                    vif_vals = coefs_filtered["vif"].dropna()
                    if len(vif_vals) > 0:
                        row["max_vif"] = vif_vals.max()

        rows_data.append(row)

    if not rows_data:
        # Return empty DataTable so ID always exists for callbacks
        return dash_table.DataTable(
            id="compare-summary-datatable",
            data=[],
            columns=[{"name": "Message", "id": "message"}],
            row_selectable="multi",
            selected_rows=[],
            style_table=theme_styles["style_table"],
            style_cell=theme_styles["style_cell"],
            style_header=theme_styles["style_header"],
        )

    # Create DataFrame for DataTable
    df = pd.DataFrame(rows_data)

    # Extract formula and parameters data for tooltips
    formula_data = df["_formula"].tolist() if "_formula" in df.columns else [""] * len(df)
    parameters_data = df["_parameters"].tolist() if "_parameters" in df.columns else [""] * len(df)

    # Handle formula column based on show_formula setting
    if show_formula and "_formula" in df.columns:
        # Rename _formula to formula for display
        df = df.rename(columns={"_formula": "formula"})
    elif "_formula" in df.columns:
        # Remove _formula from DataFrame (we don't want it as a visible column)
        df = df.drop(columns=["_formula"])

    # Handle parameters column based on show_parameters setting
    if show_parameters and "_parameters" in df.columns:
        # Rename _parameters to parameters for display
        df = df.rename(columns={"_parameters": "parameters"})
    elif "_parameters" in df.columns:
        # Remove _parameters from DataFrame (we don't want it as a visible column)
        df = df.drop(columns=["_parameters"])

    # Round numeric columns to specified decimal places
    for col in df.select_dtypes(include=["number"]).columns:
        df[col] = df[col].round(decimal_places)

    # Remove columns that are completely blank (all NaN, None, or empty strings)
    # This prevents showing empty columns in the table
    cols_to_drop = []
    for col in df.columns:
        if col in ["model_id", "model", "_formula", "_parameters", "formula", "parameters"]:
            continue  # Don't drop essential columns
        # Check if column is completely blank
        col_values = df[col]
        is_blank = col_values.isna().all() or (col_values.astype(str).str.strip() == "").all()
        if is_blank:
            cols_to_drop.append(col)

    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # Define columns with proper names
    columns = [
        {"name": "Model ID", "id": "model_id"},
    ]

    # Add formula column if showing
    if show_formula:
        columns.append({"name": "Formula", "id": "formula"})

    # Add parameters column if showing
    if show_parameters:
        columns.append({"name": "Parameters", "id": "parameters"})

    # Add output-based metric columns with Train/Test subheaders
    # Only add columns that exist in the DataFrame (weren't dropped as blank)
    for metric in output_metrics:
        metric_info = AVAILABLE_METRICS.get(metric, {})
        metric_name = metric_info.get("name", format_metric_name(metric))
        for split in splits:
            col_id = f"{metric}_{split}"
            if col_id in df.columns:  # Only add if column exists
                columns.append(
                    {
                        "name": [metric_name, split.title()],
                        "id": col_id,
                    }
                )

    # Add stats-based metric columns (no split suffix - model-level metrics)
    # Only add columns that exist in the DataFrame
    for metric in stat_metrics:
        if metric in df.columns:  # Only add if column exists
            metric_name = format_metric_name(metric)
            columns.append(
                {
                    "name": metric_name,
                    "id": metric,
                }
            )

    # Add coefficient-based metric columns (no split suffix - model-level metrics)
    # Only add columns that exist in the DataFrame
    for metric in coef_metrics:
        if metric in df.columns:  # Only add if column exists
            metric_name = format_metric_name(metric)
            columns.append(
                {
                    "name": metric_name,
                    "id": metric,
                }
            )

    # Add diagnostic columns (only if show_residual_stats is enabled)
    # Skip if these metrics were already added via selected metrics
    # Only add columns that exist in the DataFrame
    if show_residual_stats:
        if "max_p_value" not in coef_metrics and "max_p_value" in df.columns:
            columns.append({"name": "Max P-Value", "id": "max_p_value"})
        if "max_vif" not in coef_metrics and "max_vif" in df.columns:
            columns.append({"name": "Max VIF", "id": "max_vif"})
        if "durbin_watson" not in stat_metrics and "durbin_watson" in df.columns:
            columns.append({"name": "Durbin-Watson", "id": "durbin_watson"})

    # Get all numeric columns for heatmap (excluding model_id)
    numeric_cols = [
        col for col in df.select_dtypes(include=["number"]).columns if col not in ["model_id"]
    ]

    # Create heatmap conditional formatting using shared helper
    style_data_conditional = create_heatmap_style_conditions(
        df,
        numeric_cols,
        reverse_cols=None,  # Auto-detect based on metric name (rsq, mda = higher is better)
        per_column=True,
    )

    # theme_styles already obtained at the top of function

    # Create tooltip data for model_id, formula, and parameters columns
    tooltip_data = [
        {
            "model_id": {
                "value": (
                    f"**Formula:**\n{formula}\n\n**Parameters:**\n{params}"
                    if formula or params
                    else "No formula or parameters available"
                ),
                "type": "markdown",
            },
            "formula": {"value": formula if formula else "No formula available", "type": "text"},
            "parameters": {
                "value": params if params else "No parameters available",
                "type": "text",
            },
        }
        for formula, params in zip(formula_data, parameters_data)
    ]

    # Table will naturally size to fit all visible rows (up to page_size)
    # No height constraints - allows the table to expand as needed

    return dash_table.DataTable(
        id="compare-summary-datatable",
        data=df.to_dict("records"),
        columns=columns,
        merge_duplicate_headers=True,
        row_selectable="multi",
        selected_rows=[],
        page_size=rows_per_page,  # Use rows_per_page for pagination
        page_action="native",  # Enable pagination
        page_current=0,
        tooltip_data=tooltip_data,
        tooltip_duration=None,  # Keep tooltip visible while hovering
        tooltip_delay=0,  # Show immediately
        css=[
            {
                "selector": ".dash-table-tooltip",
                "rule": """
                    background-color: #1e293b !important;
                    color: #e2e8f0 !important;
                    border: 1px solid #10b981 !important;
                    border-radius: 6px !important;
                    font-size: 12px !important;
                    padding: 12px !important;
                    max-width: 600px !important;
                    white-space: pre-wrap !important;
                    word-wrap: break-word !important;
                    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.4) !important;
                    z-index: 10000 !important;
                """,
            }
        ],
        style_table={**theme_styles["style_table"]},  # No height constraints - natural expansion
        style_cell={
            **theme_styles["style_cell"],
            "textAlign": "center",
            "fontSize": "12px",  # Increased from 10px to 12px (text-xs) for better readability
            "minWidth": "60px",
            "padding": "8px",  # Add more padding for better spacing
            "fontFamily": '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
        },
        style_cell_conditional=[
            {
                "if": {"column_id": "model_id"},
                "minWidth": "370px",
                "maxWidth": "560px",
                "textAlign": "left",
                "cursor": "help",
            },
            {
                "if": {"column_id": "formula"},
                "minWidth": "200px",
                "maxWidth": "350px",
                "textAlign": "left",
                "whiteSpace": "nowrap",
                "overflow": "hidden",
                "textOverflow": "ellipsis",
                "cursor": "help",
            },
            {
                "if": {"column_id": "parameters"},
                "minWidth": "150px",
                "maxWidth": "300px",
                "textAlign": "left",
                "whiteSpace": "nowrap",
                "overflow": "hidden",
                "textOverflow": "ellipsis",
                "cursor": "help",
            },
        ],
        style_header=theme_styles["style_header"],
        style_data_conditional=style_data_conditional
        + [
            {
                "if": {"state": "selected"},
                "backgroundColor": "rgba(16, 185, 129, 0.2)",  # emerald-500/20 for selection
                "border": "1px solid #10b981",  # emerald-500 border
            }
        ],
        sort_action="native",
        filter_action="native",
    )


def create_metrics_by_aggregation_table(
    outputs: pd.DataFrame,
    selected_models: List[str],
    metric_name: str,
    hierarchy_levels: List[str],
    theme: str = "emerald_dark",
    decimal_places: int = 2,
    rows_per_page: int = 10,
) -> dbc.Table:
    """
    Create metrics table with models as rows and aggregation periods as columns.

    IMPORTANT: Calculates metrics on RAW OBSERVATIONS within each period,
    NOT on aggregated sums. This ensures correct SMAPE, R², and other metric calculations.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    selected_models : list
        List of model IDs to include
    metric_name : str
        Metric to calculate
    hierarchy_levels : list
        Hierarchy levels for aggregation
    theme : str, default 'emerald_dark'
        Theme name ('emerald_dark' or 'light')
    decimal_places : int, default 2
        Number of decimal places for formatting values
    rows_per_page : int, default 10
        Number of rows to show per page (controls table height)

    Returns
    -------
    dbc.Table or html.Div
        Table with metrics by aggregation or message div
    """
    from py_visualize.dash.utils.metrics import calculate_metric, AVAILABLE_METRICS

    if not selected_models or not hierarchy_levels:
        return html.Div("Select models and aggregation levels")

    # Add hierarchy columns
    df = add_hierarchy_columns(outputs)

    # Filter for selected models
    filtered = filter_data(df, model_unique=selected_models)

    if filtered.empty:
        return create_empty_state(
            message="No data for selected models",
            icon="fas fa-chart-bar",
            hint="Select models from the table above",
            theme=theme,
        )

    # Create model_unique column if it doesn't exist
    if "model_unique" not in filtered.columns:
        if (
            "wflow_id" in filtered.columns
            and "group" in filtered.columns
            and "model" in filtered.columns
        ):
            filtered["model_unique"] = (
                filtered["wflow_id"].astype(str)
                + " | "
                + filtered["group"].astype(str)
                + " | "
                + filtered["model"].astype(str)
            )
        elif "wflow_id" in filtered.columns and "model" in filtered.columns:
            filtered["model_unique"] = (
                filtered["wflow_id"].astype(str) + " | " + filtered["model"].astype(str)
            )
        elif "model" in filtered.columns:
            filtered["model_unique"] = filtered["model"].astype(str)

    # Build period column based on hierarchy levels
    period_parts = []
    for level in hierarchy_levels:
        if level in filtered.columns:
            period_parts.append(filtered[level].astype(str))

    if not period_parts:
        return html.Div("No valid hierarchy levels selected")

    filtered["period"] = (
        period_parts[0]
        if len(period_parts) == 1
        else period_parts[0].str.cat(period_parts[1:], sep=" | ")
    )

    # Calculate metric for each model/period combination using RAW observations
    results = []

    model_col = "model_unique" if "model_unique" in filtered.columns else "model"
    for model_unique in filtered[model_col].unique():
        model_data = filtered[filtered[model_col] == model_unique]
        row = {"model_unique": model_unique}

        for period in model_data["period"].unique():
            period_data = model_data[model_data["period"] == period]

            # Extract raw observation arrays (NOT aggregated sums)
            actuals = period_data["actuals"].values
            fitted = period_data["fitted"].values

            # Calculate metric on RAW observations using correct formulas
            if len(actuals) > 0 and len(fitted) > 0:
                try:
                    value = calculate_metric(actuals, fitted, metric_name)
                    row[period] = value
                except Exception as e:
                    row[period] = np.nan

        results.append(row)

    if not results:
        return html.Div("No metrics calculated")

    # Get all periods in order (exclude model_unique from periods)
    all_periods = set(p for r in results for p in r.keys() if p != "model_unique")

    # Custom sorting for different hierarchy levels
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
    split_order = [
        "train",
        "Train",
        "TRAIN",
        "test",
        "Test",
        "TEST",
        "forecast",
        "Forecast",
        "FORECAST",
    ]

    def get_sort_key(period):
        """Get sort key for period, handling special cases."""
        period_str = str(period).lower()

        # Handle split ordering: train < test < forecast
        if "split" in hierarchy_levels:
            # Check if the period contains a split indicator
            for i, split in enumerate(["train", "test", "forecast"]):
                if split in period_str:
                    return (i, period)
            return (999, period)

        # Handle month_label ordering
        if "month_label" in hierarchy_levels:
            for i, month in enumerate(month_order):
                if month.lower() in period_str:
                    return (i, period)
            return (999, period)

        # Default alphabetical sort
        return (0, period)

    all_periods = sorted(all_periods, key=get_sort_key)

    # Calculate TOTAL (average) for each model
    for row in results:
        period_values = [
            row.get(p)
            for p in all_periods
            if row.get(p) is not None and not np.isnan(row.get(p, np.nan))
        ]
        if period_values:
            row["TOTAL"] = np.mean(period_values)
        else:
            row["TOTAL"] = np.nan

    # Build table - add TOTAL column
    # Theme-aware colors - match DataTable styles exactly
    if theme == "emerald_dark":
        header_bg = "#059669"  # emerald-600 - same as DataTable header
        header_text = "white"
        cell_bg = "#1e293b"  # slate-800 - same as DataTable cells
        cell_text = "#e2e8f0"  # slate-200
        border_color = "rgba(51, 65, 85, 0.5)"  # slate-700/50
        total_header_bg = "#047857"  # emerald-700 - slightly different for TOTAL emphasis
    else:
        header_bg = "#2e7d32"  # green-700
        header_text = "white"
        cell_bg = "#ffffff"
        cell_text = "#212529"
        border_color = "#dee2e6"
        total_header_bg = "#1b5e20"  # green-900

    # Common header style matching DataTable
    header_style = {
        "fontSize": "12px",
        "fontWeight": "bold",
        "backgroundColor": header_bg,
        "color": header_text,
        "padding": "8px",
        "textAlign": "left",
        "border": f"1px solid {border_color}",
    }

    header_cells = [html.Th("Model", style=header_style)]
    for period in all_periods:
        header_cells.append(html.Th(str(period), style={**header_style, "textAlign": "center"}))
    header_cells.append(
        html.Th(
            "TOTAL",
            style={**header_style, "textAlign": "center", "backgroundColor": total_header_bg},
        )
    )
    header = html.Thead(html.Tr(header_cells))

    # Calculate column stats for coloring
    metric_info = AVAILABLE_METRICS.get(metric_name, {})
    lower_is_better = metric_info.get("lower_is_better", True)

    # Theme-aware neutral colors for cells with no variation - match DataTable exactly
    neutral_cell_bg = cell_bg  # Use same as regular cells
    total_cell_bg = (
        "#0f172a" if theme == "emerald_dark" else "#e3f2fd"
    )  # slate-900 for dark (darker for emphasis)
    model_cell_bg = cell_bg  # Use same background as DataTable cells

    # Common cell style matching DataTable
    base_cell_style = {
        "fontSize": "12px",
        "padding": "8px",
        "backgroundColor": cell_bg,
        "color": cell_text,
        "border": f"1px solid {border_color}",
    }

    # Theme-aware gradient colors - THREE COLOR GRADIENT (green → yellow → red)
    if theme == "emerald_dark":
        # Dark theme: Vibrant three-color gradient matching reference image
        best_color = (16, 185, 129)  # emerald-500 (green)
        medium_color = (245, 158, 11)  # amber-500 (yellow/orange)
        worst_color = (239, 68, 68)  # red-500 (red)
    else:
        # Light theme: Three-color gradient
        best_color = (134, 239, 172)  # green-300
        medium_color = (252, 211, 77)  # amber-300
        worst_color = (252, 165, 165)  # red-300

    col_stats = {}
    for period in all_periods:
        values = [
            r.get(period)
            for r in results
            if r.get(period) is not None and not np.isnan(r.get(period, np.nan))
        ]
        if values:
            col_stats[period] = {"min": min(values), "max": max(values)}

    # Stats for TOTAL column
    total_values = [
        r.get("TOTAL")
        for r in results
        if r.get("TOTAL") is not None and not np.isnan(r.get("TOTAL", np.nan))
    ]
    if total_values:
        col_stats["TOTAL"] = {"min": min(total_values), "max": max(total_values)}

    body_rows = []
    for row in results:
        # Show full model_unique identifier (wflow_id | model)
        cells = [
            html.Td(
                str(row.get("model_unique", "Unknown"))[:50],
                style={**base_cell_style, "textAlign": "left"},
            )
        ]

        for period in all_periods:
            value = row.get(period)

            if value is None or np.isnan(value):
                cells.append(html.Td("-", style={**base_cell_style, "textAlign": "center"}))
                continue

            # Color
            stats = col_stats.get(period, {})
            min_val = stats.get("min", value)
            max_val = stats.get("max", value)

            if max_val == min_val or abs(max_val - min_val) < 1e-10:
                bg_color = neutral_cell_bg
            else:
                normalized = (value - min_val) / (max_val - min_val)
                normalized = max(0.0, min(1.0, normalized))  # Clamp to [0, 1]

                # Three-color gradient: green → yellow → red
                if lower_is_better:
                    # Lower is better: 0.0 = green (best), 0.5 = yellow, 1.0 = red (worst)
                    if normalized <= 0.5:
                        # Interpolate between best (green) and medium (yellow)
                        local_norm = normalized * 2  # Scale 0.0-0.5 to 0.0-1.0
                        r = int(best_color[0] + (medium_color[0] - best_color[0]) * local_norm)
                        g = int(best_color[1] + (medium_color[1] - best_color[1]) * local_norm)
                        b = int(best_color[2] + (medium_color[2] - best_color[2]) * local_norm)
                    else:
                        # Interpolate between medium (yellow) and worst (red)
                        local_norm = (normalized - 0.5) * 2  # Scale 0.5-1.0 to 0.0-1.0
                        r = int(medium_color[0] + (worst_color[0] - medium_color[0]) * local_norm)
                        g = int(medium_color[1] + (worst_color[1] - medium_color[1]) * local_norm)
                        b = int(medium_color[2] + (worst_color[2] - medium_color[2]) * local_norm)
                else:
                    # Higher is better: 0.0 = red (worst), 0.5 = yellow, 1.0 = green (best)
                    if normalized <= 0.5:
                        # Interpolate between worst (red) and medium (yellow)
                        local_norm = normalized * 2
                        r = int(worst_color[0] + (medium_color[0] - worst_color[0]) * local_norm)
                        g = int(worst_color[1] + (medium_color[1] - worst_color[1]) * local_norm)
                        b = int(worst_color[2] + (medium_color[2] - worst_color[2]) * local_norm)
                    else:
                        # Interpolate between medium (yellow) and best (green)
                        local_norm = (normalized - 0.5) * 2
                        r = int(medium_color[0] + (best_color[0] - medium_color[0]) * local_norm)
                        g = int(medium_color[1] + (best_color[1] - medium_color[1]) * local_norm)
                        b = int(medium_color[2] + (best_color[2] - medium_color[2]) * local_norm)

                bg_color = f"rgb({r}, {g}, {b})"

            formatted = f"{value:.{decimal_places}f}"
            cells.append(
                html.Td(
                    formatted,
                    style={**base_cell_style, "textAlign": "center", "backgroundColor": bg_color},
                )
            )

        # Add TOTAL column
        total_value = row.get("TOTAL")
        if total_value is None or np.isnan(total_value):
            cells.append(
                html.Td(
                    "-",
                    style={
                        **base_cell_style,
                        "textAlign": "center",
                        "fontWeight": "bold",
                        "backgroundColor": total_cell_bg,
                    },
                )
            )
        else:
            # Color for TOTAL
            stats = col_stats.get("TOTAL", {})
            min_val = stats.get("min", total_value)
            max_val = stats.get("max", total_value)

            if max_val == min_val or abs(max_val - min_val) < 1e-10:
                bg_color = total_cell_bg
            else:
                normalized = (total_value - min_val) / (max_val - min_val)
                normalized = max(0.0, min(1.0, normalized))  # Clamp to [0, 1]

                # Three-color gradient: green → yellow → red (same as period cells)
                if lower_is_better:
                    # Lower is better: 0.0 = green (best), 0.5 = yellow, 1.0 = red (worst)
                    if normalized <= 0.5:
                        local_norm = normalized * 2
                        r = int(best_color[0] + (medium_color[0] - best_color[0]) * local_norm)
                        g = int(best_color[1] + (medium_color[1] - best_color[1]) * local_norm)
                        b = int(best_color[2] + (medium_color[2] - best_color[2]) * local_norm)
                    else:
                        local_norm = (normalized - 0.5) * 2
                        r = int(medium_color[0] + (worst_color[0] - medium_color[0]) * local_norm)
                        g = int(medium_color[1] + (worst_color[1] - medium_color[1]) * local_norm)
                        b = int(medium_color[2] + (worst_color[2] - medium_color[2]) * local_norm)
                else:
                    # Higher is better: 0.0 = red (worst), 0.5 = yellow, 1.0 = green (best)
                    if normalized <= 0.5:
                        local_norm = normalized * 2
                        r = int(worst_color[0] + (medium_color[0] - worst_color[0]) * local_norm)
                        g = int(worst_color[1] + (medium_color[1] - worst_color[1]) * local_norm)
                        b = int(worst_color[2] + (medium_color[2] - worst_color[2]) * local_norm)
                    else:
                        local_norm = (normalized - 0.5) * 2
                        r = int(medium_color[0] + (best_color[0] - medium_color[0]) * local_norm)
                        g = int(medium_color[1] + (best_color[1] - medium_color[1]) * local_norm)
                        b = int(medium_color[2] + (best_color[2] - medium_color[2]) * local_norm)

                bg_color = f"rgb({r}, {g}, {b})"

            cells.append(
                html.Td(
                    f"{total_value:.{decimal_places}f}",
                    style={
                        **base_cell_style,
                        "textAlign": "center",
                        "fontWeight": "bold",
                        "backgroundColor": bg_color,
                    },
                )
            )

        body_rows.append(html.Tr(cells))

    # Return dbc.Table with the pre-built rows
    return dbc.Table(
        children=[header, html.Tbody(body_rows)],
        bordered=True,
        hover=True,
        responsive=True,
        className="metrics-aggregation-table",
    )


def register_model_comparison_callbacks(
    app,
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
    processed_data: Optional[pd.DataFrame] = None,
    cv_results: Optional[pd.DataFrame] = None,
    workflow_results: Optional[Any] = None,
):
    """
    Register all callbacks for the Model Comparison page.

    Parameters
    ----------
    workflow_results : WorkflowSetResults or similar, optional
        Workflow results object containing fitted models for SHAP/PDP analysis
    """
    # Use empty DataFrame if not provided
    if processed_data is None:
        processed_data = pd.DataFrame()
    if cv_results is None:
        cv_results = pd.DataFrame()
    if workflow_results is None:
        workflow_results = None  # Will disable SHAP/PDP features

    coefficients = normalize_coefficient_frame(coefficients)
    stats = normalize_metric_frame(stats)
    cv_results = normalize_metric_frame(cv_results)

    def retrieve_fitted_model(model_id: str):
        """Retrieve a fitted model via ``get_fit`` / ``get_group_fit``."""
        return _retrieve_fitted_model(workflow_results, model_id)

    # Normalize column names: rename 'country' to 'group' if needed
    # This ensures compatibility with data from extract_outputs() which may use either name
    for df in [outputs, coefficients, stats, processed_data, cv_results]:
        if df is not None and not df.empty:
            if "country" in df.columns:
                if "group" not in df.columns:
                    # Rename country to group
                    df.rename(columns={"country": "group"}, inplace=True)
                else:
                    # Both exist - check if they're the same, if so drop country
                    if "country" in df.columns and "group" in df.columns:
                        if df["country"].equals(df["group"]):
                            df.drop(columns=["country"], inplace=True)
                        else:
                            # They're different - keep both but rename country to geo_group
                            df.rename(columns={"country": "geo_group"}, inplace=True)

    # Debug: Log data shapes and columns to help troubleshoot
    logger.debug("=== Model Comparison Data Summary ===")
    logger.debug(f"Outputs shape: {outputs.shape if not outputs.empty else 'EMPTY'}")
    if not outputs.empty:
        logger.debug(f"  Columns: {outputs.columns.tolist()}")
        logger.debug(f"  Unique models: {len(get_model_unique_values(outputs))}")
        if "split" in outputs.columns:
            logger.debug(f"  Splits: {outputs['split'].unique().tolist()}")
    logger.debug(f"Coefficients shape: {coefficients.shape if not coefficients.empty else 'EMPTY'}")
    if not coefficients.empty:
        logger.debug(f"  Columns: {coefficients.columns.tolist()}")
    logger.debug(f"Stats shape: {stats.shape if not stats.empty else 'EMPTY'}")
    if processed_data is not None and not processed_data.empty:
        logger.debug(f"Processed data shape: {processed_data.shape}")
    logger.debug("=====================================")

    # Delegate to sub-functions for each callback group
    _callback_registrations = [
        (
            "filter_and_selection",
            lambda: _register_filter_and_selection_callbacks(
                app, outputs, coefficients, stats, processed_data, cv_results, retrieve_fitted_model
            ),
        ),
        (
            "summary_and_metrics",
            lambda: _register_summary_and_metrics_callbacks(
                app, outputs, coefficients, stats, processed_data, cv_results, retrieve_fitted_model
            ),
        ),
        (
            "view_and_visualization",
            lambda: _register_view_and_visualization_callbacks(
                app,
                outputs,
                coefficients,
                stats,
                processed_data,
                cv_results,
                retrieve_fitted_model,
                workflow_results,
            ),
        ),
        (
            "metric_slicer",
            lambda: _register_metric_slicer_callbacks(
                app, outputs, coefficients, stats, processed_data, cv_results
            ),
        ),
        (
            "variable_filter",
            lambda: _register_variable_filter_callbacks(app, outputs, coefficients, stats),
        ),
        (
            "comparison_panel",
            lambda: _register_comparison_panel_callbacks(
                app, outputs, coefficients, stats, processed_data, cv_results
            ),
        ),
        (
            "ranking_and_auxiliary",
            lambda: _register_ranking_and_auxiliary_callbacks(
                app, outputs, coefficients, stats, processed_data, cv_results
            ),
        ),
    ]
    for name, register_fn in _callback_registrations:
        try:
            register_fn()
        except Exception as e:
            logger.error(f"Failed to register {name} callbacks: {e}", exc_info=True)


def _register_filter_and_selection_callbacks(
    app, outputs, coefficients, stats, processed_data, cv_results, retrieve_fitted_model
):
    """Register grouped analysis, dynamic metric selection, and cascading filter callbacks."""

    # ===== Grouped Analysis Callbacks =====

    # Callback to sync grouped analysis toggle with store
    @app.callback(
        [
            Output("grouped-analysis-store", "data"),
            Output("compare-group-filter", "disabled"),
        ],
        Input("compare-grouped-analysis", "value"),
        prevent_initial_call=True,
    )
    def sync_grouped_analysis(grouped_value):
        """Sync grouped analysis toggle with store and disable group filter when enabled."""
        is_enabled = "enabled" in grouped_value if grouped_value else False
        return is_enabled, is_enabled

    # ===== Dynamic Metric Selection Callbacks =====

    # Callback 1: Populate metric selector dropdown options
    @app.callback(
        [Output("metric-filter-selector", "options"), Output("metric-filter-info", "children")],
        Input("compare-model-metrics-store", "data"),
        prevent_initial_call=False,
    )
    def populate_metric_options(model_metrics_data):
        """Populate metric selector dropdown with available metrics from data."""
        if not model_metrics_data:
            return [], ""

        df = pd.DataFrame(model_metrics_data)
        if df.empty:
            return [], ""

        available_metrics = get_available_metrics(df)

        options = [
            {"label": format_metric_name(metric), "value": metric} for metric in available_metrics
        ]

        info = f"{len(available_metrics)} metrics available for filtering"

        return options, info

    # Callback 2: Rebuild sliders when metric selection changes
    # NOTE: We do NOT filter by selected_models to avoid circular dependency:
    # metric slider -> filters table -> updates selected_models -> rebuilds slider -> disappears
    @app.callback(
        Output("compare-metric-slicers-container", "children"),
        [
            Input("metric-filter-selector", "value"),
            Input("compare-model-metrics-store", "data"),
            Input("theme-store", "data"),
        ],
        [
            State("compare-metric-filter-values-store", "data"),  # Get existing slider values
        ],
        prevent_initial_call=False,
    )
    def rebuild_metric_sliders(selected_metrics, model_metrics_data, theme, existing_values):
        """Rebuild metric sliders based on user selection, preserving existing values.

        Important: Sliders are NOT filtered by selected_models to avoid circular
        dependencies where adjusting a slider causes it to disappear. The slider
        ranges are based on all models from model_metrics_store (filtered by
        top-level filters only).
        """
        if not selected_metrics:
            return html.Div(
                "Select metrics above to enable filtering",
                style={
                    "textAlign": "center",
                    "padding": "20px",
                    "color": "#94a3b8",
                    "fontSize": "11px",
                },
            )

        if not model_metrics_data:
            return create_empty_state(
                message="No model metrics available",
                icon="fas fa-sliders-h",
                hint="Waiting for model data to load",
                theme="emerald_dark",
            )

        df = pd.DataFrame(model_metrics_data)
        if df.empty:
            return create_empty_state(
                message="No model metrics available",
                icon="fas fa-sliders-h",
                hint="Waiting for model data to load",
                theme="emerald_dark",
            )

        # Convert existing values to a format usable for restoring slider positions
        # existing_values is a dict like {'metric_name': [min, max], ...}
        preserved_ranges = {}
        if existing_values:
            for metric_id, range_val in existing_values.items():
                if isinstance(range_val, (list, tuple)) and len(range_val) == 2:
                    preserved_ranges[metric_id] = (range_val[0], range_val[1])

        # Create sliders with pattern-matching IDs, preserving existing values
        sliders_component, _ = create_metric_slicers_row(
            model_metrics_df=df,
            prefix="compare-",
            metrics=selected_metrics,
            use_pattern_matching=True,
            theme=theme or "emerald_dark",
            preserved_ranges=preserved_ranges,
        )

        return sliders_component

    # Callback 3: Collect slider values into Store
    @app.callback(
        Output("compare-metric-filter-values-store", "data"),
        Input({"type": "compare-metric-slider", "metric": ALL}, "value"),
        State({"type": "compare-metric-slider", "metric": ALL}, "id"),
        prevent_initial_call=True,
    )
    def collect_metric_filter_values(slider_values, slider_ids):
        """Collect all pattern-matching slider values into a dict."""
        if not slider_values or not slider_ids:
            return {}

        return {
            slider_id["metric"]: value
            for slider_id, value in zip(slider_ids, slider_values)
            if value is not None
        }

    # Callback 4: Sync slider → input boxes
    @app.callback(
        [
            Output({"type": "compare-metric-min", "metric": ALL}, "value"),
            Output({"type": "compare-metric-max", "metric": ALL}, "value"),
        ],
        Input({"type": "compare-metric-slider", "metric": ALL}, "value"),
        prevent_initial_call=True,
    )
    def sync_slider_to_inputs(slider_values):
        """Sync slider values to input boxes."""
        if not slider_values:
            return [], []

        min_values = [val[0] if val else None for val in slider_values]
        max_values = [val[1] if val else None for val in slider_values]

        return min_values, max_values

    # Callback 5: Sync input boxes → slider
    @app.callback(
        Output({"type": "compare-metric-slider", "metric": ALL}, "value", allow_duplicate=True),
        [
            Input({"type": "compare-metric-min", "metric": ALL}, "value"),
            Input({"type": "compare-metric-max", "metric": ALL}, "value"),
        ],
        State({"type": "compare-metric-slider", "metric": ALL}, "value"),
        prevent_initial_call=True,
    )
    def sync_inputs_to_slider(min_values, max_values, current_slider_values):
        """Sync input box values to slider."""
        if not min_values or not max_values or not current_slider_values:
            raise PreventUpdate

        # Build new slider values from inputs
        new_slider_values = []
        for min_val, max_val, current_val in zip(min_values, max_values, current_slider_values):
            if min_val is not None and max_val is not None:
                new_slider_values.append([min_val, max_val])
            else:
                new_slider_values.append(current_val)

        return new_slider_values

    # ===== End Dynamic Metric Selection Callbacks =====

    # ===== Cascading Filter Updates =====
    # Callback to update model filter options based on other filter selections
    @app.callback(
        Output("compare-model-filter", "options"),
        [
            Input("compare-wflow-filter", "value"),
            Input("compare-model-group-filter", "value"),
            Input("compare-group-filter", "value"),
            Input("compare-model-type-filter", "value"),
        ],
        prevent_initial_call=False,
    )
    def update_model_filter_options(
        wflow_filter: Optional[List[str]],
        model_group_filter: Optional[List[str]],
        group_filter: Optional[List[str]],
        model_type_filter: Optional[List[str]],
    ):
        """Update model filter options based on selected workflow, group, and model type."""
        # Start with all models from outputs
        filtered_outputs = outputs.copy()

        # Apply workflow filter
        if wflow_filter and len(wflow_filter) > 0 and "wflow_id" in filtered_outputs.columns:
            filtered_outputs = filtered_outputs[filtered_outputs["wflow_id"].isin(wflow_filter)]

        # Apply model group filter (workflow name/type)
        if model_group_filter and len(model_group_filter) > 0:
            if "model_group" in filtered_outputs.columns:
                filtered_outputs = filtered_outputs[
                    filtered_outputs["model_group"].isin(model_group_filter)
                ]
            elif "wflow_id" in filtered_outputs.columns:
                # Try to extract model group from workflow ID
                filtered_outputs = filtered_outputs[
                    filtered_outputs["wflow_id"].apply(
                        lambda x: any(mg in str(x) for mg in model_group_filter)
                    )
                ]

        # Apply group filter
        if group_filter and len(group_filter) > 0 and "group" in filtered_outputs.columns:
            filtered_outputs = filtered_outputs[filtered_outputs["group"].isin(group_filter)]

        # Apply model type filter
        if (
            model_type_filter
            and len(model_type_filter) > 0
            and "model_type" in filtered_outputs.columns
        ):
            filtered_outputs = filtered_outputs[
                filtered_outputs["model_type"].isin(model_type_filter)
            ]

        # Get unique model IDs from filtered outputs
        if "model_unique" in filtered_outputs.columns:
            available_models = filtered_outputs["model_unique"].unique().tolist()
        elif "model_id" in filtered_outputs.columns:
            available_models = filtered_outputs["model_id"].unique().tolist()
        else:
            available_models = []

        # Create options for the model filter
        model_options = [{"label": m, "value": m} for m in sorted(available_models)]

        return model_options

    # ===== End Cascading Filter Updates =====


def _register_summary_and_metrics_callbacks(
    app, outputs, coefficients, stats, processed_data, cv_results, retrieve_fitted_model
):
    """Register summary table, metrics aggregation, and model selection callbacks."""

    # Callback to update selected models from filtered table data
    # NOTE: Model Table no longer has checkboxes - ALL filtered models are automatically "selected"
    @app.callback(
        [
            Output("compare-selected-models", "data"),
            Output("compare-selection-count", "children"),
        ],
        [
            Input("compare-model-table", "data"),
        ],
        prevent_initial_call=False,
    )
    def update_selected_models(table_data):
        """Update selected models from filtered table data.

        All models shown in the filtered Model Table are automatically used for analysis.
        No manual selection is required.
        """
        if not table_data:
            return [], "0 models"

        # All filtered models are "selected" - use all table data
        selected_models = [row["model_id"] for row in table_data if "model_id" in row]
        count_text = f"{len(selected_models)} models"

        return selected_models, count_text

    # Callback to update model table data based on filters
    @app.callback(
        [
            Output("compare-model-table", "data"),
            Output("compare-model-table", "page_size"),
            Output("compare-model-table", "tooltip_data"),
            Output("compare-base-model-table-store", "data"),
            Output("compare-filter-model-count", "children"),
            Output("compare-filtered-models-count", "children"),  # Top-level filtered count display
        ],
        [
            Input(
                "compare-all-model-data", "data"
            ),  # Moved to Input to ensure callback fires after store is populated
            Input("compare-wflow-filter", "value"),
            Input("compare-model-group-filter", "value"),
            Input("compare-group-filter", "value"),
            Input("compare-model-filter", "value"),
            Input("compare-model-type-filter", "value"),
            Input("compare-model-search", "value"),
            Input("compare-variable-filter-selections-store", "data"),
            Input("compare-variable-quick-filter-store", "data"),
            Input("compare-model-table-page-size", "value"),
            Input("compare-best-n-filter-store", "data"),  # Best N by metric filter
        ],
        [
            State("compare-variable-index-store", "data"),
        ],
        prevent_initial_call=False,  # Run on initial load
    )
    def filter_model_table(
        all_model_data,  # Now first parameter since it's first Input
        wflow_id,
        model_group,
        group,
        model_filter,
        model_type,
        search_term,
        variable_filter_selections,
        quick_filter_state,
        page_size,
        best_n_filter,
        variable_index,
    ):
        """Filter model table based on filters and search."""
        # Use provided page size or default to 100
        if page_size is None:
            page_size = 100

        if not all_model_data:
            return [], page_size, [], [], "0", "0 / 0"

        # Ensure all values are proper strings (not None/undefined)
        def sanitize_row(row):
            return {
                "model_id": str(row.get("model_id", "")) if row.get("model_id") else "",
                "model": str(row.get("model", "")) if row.get("model") else "",
                "wflow_id": str(row.get("wflow_id", "")) if row.get("wflow_id") else "",
                "formula": (
                    str(row.get("formula", ""))
                    if row.get("formula") and str(row.get("formula")) != "nan"
                    else ""
                ),
            }

        filtered = [sanitize_row(m) for m in all_model_data]

        # Apply workflow filter (multi-select: filter if list is non-empty)
        if wflow_id and len(wflow_id) > 0:
            filtered = [m for m in filtered if m.get("wflow_id") in wflow_id]

        # Apply group filter - need to check model_id which contains group (multi-select)
        if group and len(group) > 0:
            filtered = [
                m for m in filtered if any(f" | {g} | " in m.get("model_id", "") for g in group)
            ]

        # Apply specific model filter (model_unique) (multi-select)
        if model_filter and len(model_filter) > 0:
            filtered = [m for m in filtered if m.get("model_id") in model_filter]

        # Apply model type filter (multi-select)
        if model_type and len(model_type) > 0:
            filtered = [m for m in filtered if m.get("model") in model_type]

        # Apply search
        if search_term:
            search_lower = search_term.lower()
            filtered = [
                m
                for m in filtered
                if search_lower in m.get("model_id", "").lower()
                or search_lower in m.get("model", "").lower()
            ]

        # Apply variable filters
        if variable_index and variable_index.get("variables_by_model"):
            variables_by_model = variable_index.get("variables_by_model", {})
            model_ids = [m.get("model_id") for m in filtered]

            # Check for quick filter state
            quick_filter_range = None
            if quick_filter_state:
                if quick_filter_state == "1-3":
                    quick_filter_range = (1, 3)
                elif quick_filter_state == "4-6":
                    quick_filter_range = (4, 6)
                elif quick_filter_state == "7+":
                    quick_filter_range = (7, 999)

            # Apply quick filter by variable count
            if quick_filter_range:
                filtered_ids = filter_models_by_variable_count(
                    model_ids,
                    variables_by_model,
                    min_vars=quick_filter_range[0],
                    max_vars=quick_filter_range[1],
                )
                filtered = [m for m in filtered if m.get("model_id") in filtered_ids]

            # Apply include/exclude variable filters
            elif variable_filter_selections:
                include_vars = variable_filter_selections.get("include_vars", [])
                exclude_vars = variable_filter_selections.get("exclude_vars", [])
                include_logic = variable_filter_selections.get("include_logic", "ANY")
                include_contains = variable_filter_selections.get("include_contains", "")
                exclude_contains = variable_filter_selections.get("exclude_contains", "")

                if include_vars or exclude_vars or include_contains or exclude_contains:
                    filtered_ids = filter_models_by_variables(
                        model_ids,
                        variables_by_model,
                        include_vars,
                        exclude_vars,
                        include_logic,
                        include_contains,
                        exclude_contains,
                    )
                    filtered = [m for m in filtered if m.get("model_id") in filtered_ids]

        # Apply Best N filter if set (from the Best N by metric selector)
        if best_n_filter and best_n_filter.get("model_ids"):
            best_n_model_ids = best_n_filter.get("model_ids", [])
            filtered = [m for m in filtered if m.get("model_id") in best_n_model_ids]

        total_filtered = len(filtered)
        total_models = len(all_model_data)
        result = filtered[:100]  # Limit for performance

        # Create tooltip data for model_id and formula columns (show full text on hover)
        tooltip_data = [
            {
                "model_id": {"value": str(row.get("model_id", "")), "type": "text"},
                "formula": (
                    {"value": str(row.get("formula", "")), "type": "text"}
                    if row.get("formula")
                    else {"value": "", "type": "text"}
                ),
            }
            for row in result
        ]

        # Format for top-level display: "filtered / total"
        filtered_count_display = f"{total_filtered} / {total_models}"

        return result, page_size, tooltip_data, result, str(total_filtered), filtered_count_display

    # Callback to update plots
    @app.callback(
        [
            Output("compare-time-series-plot", "figure"),
            Output("compare-residuals-plot", "figure"),
            Output("compare-model-warning", "is_open"),
            Output("compare-model-warning", "children"),
        ],
        [
            Input("compare-selected-models", "data"),
            Input("compare-plot-agg", "value"),
            Input("compare-split-filter", "value"),
            Input("compare-wflow-filter", "value"),
            Input("compare-group-filter", "value"),
            Input("compare-model-filter", "value"),
            Input("compare-model-type-filter", "value"),
            Input("compare-year-filter", "value"),  # Added Year filter
            Input("compare-month-filter", "value"),  # Added Month filter
            Input("grouped-analysis-store", "data"),  # Grouped analysis mode
            Input(
                "compare-summary-datatable", "selected_rows"
            ),  # Selected rows from Summary Statistics table
            Input("theme-store", "data"),
        ],
        [
            State(
                "compare-summary-datatable", "data"
            ),  # Get data to extract model IDs from selected rows
        ],
        prevent_initial_call=False,
    )
    def update_comparison_plots(
        selected_models: Optional[List[str]],
        plot_agg: List[str],
        split_filter: Optional[List[str]],  # Multi-select
        wflow_filter: Optional[List[str]],  # Multi-select
        group_filter: Optional[List[str]],  # Multi-select
        model_filter: Optional[List[str]],  # Multi-select
        model_type_filter: Optional[List[str]],  # Multi-select
        year_filter: Optional[List[int]],  # Year filter (multi-select)
        month_filter: Optional[List[int]],  # Month filter (multi-select)
        grouped_analysis: bool = False,  # Grouped analysis mode
        summary_selected_rows: Optional[
            List[int]
        ] = None,  # Selected row indices from Summary Statistics
        theme: str = "emerald_dark",
        summary_table_data: Optional[List[dict]] = None,  # Summary table data
    ):
        """Update comparison plots based on selected models and aggregation."""
        theme = theme or "emerald_dark"
        if not selected_models:
            empty_fig = create_multi_model_plot(pd.DataFrame(), theme=theme)
            empty_resid = create_multi_model_residuals_plot(pd.DataFrame(), theme=theme)
            return empty_fig, empty_resid, True, "Please select models to compare"

        # If rows are selected in Summary Statistics table, filter to only those models
        models_to_plot = selected_models
        if summary_selected_rows and summary_table_data:
            # Extract model IDs from selected rows
            selected_model_ids = []
            for row_idx in summary_selected_rows:
                if row_idx < len(summary_table_data):
                    row_data = summary_table_data[row_idx]
                    # Try to get model_unique or model_id from the row
                    model_id = (
                        row_data.get("model_unique")
                        or row_data.get("model_id")
                        or row_data.get("Model ID")
                    )
                    if model_id:
                        selected_model_ids.append(model_id)
            if selected_model_ids:
                models_to_plot = selected_model_ids

        # Filter data by both selected models and top-level filters (multi-select: use list if non-empty, else None)
        split_for_filter = split_filter if split_filter and len(split_filter) > 0 else None
        wflow_for_filter = wflow_filter if wflow_filter and len(wflow_filter) > 0 else None
        group_for_filter = (
            group_filter
            if group_filter and len(group_filter) > 0 and not grouped_analysis
            else None
        )
        model_type_for_filter = (
            model_type_filter if model_type_filter and len(model_type_filter) > 0 else None
        )

        # When grouped analysis is enabled, use aggregated data
        if grouped_analysis:
            agg_outputs = aggregate_outputs_by_workflow(outputs, agg_method="sum")
            # Transform selected models to aggregated model_unique format
            aggregated_model_ids = transform_model_ids_for_grouped_analysis(models_to_plot)
            filtered = filter_data(
                agg_outputs,
                model_unique=aggregated_model_ids,
                split=split_for_filter,
                wflow_id=wflow_for_filter,
                model_type=model_type_for_filter,
            )
        else:
            filtered = filter_data(
                outputs,
                model_unique=models_to_plot,
                split=split_for_filter,
                wflow_id=wflow_for_filter,
                group=group_for_filter,
                model_type=model_type_for_filter,
            )

        # Apply Year/Month filters if specified (empty list = all)
        if year_filter and len(year_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"])
            filtered = filtered[filtered["date"].dt.year.isin(year_filter)]

        if month_filter and len(month_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"])
            filtered = filtered[filtered["date"].dt.month.isin(month_filter)]

        if filtered.empty:
            empty_fig = create_multi_model_plot(pd.DataFrame(), theme=theme)
            empty_resid = create_multi_model_residuals_plot(pd.DataFrame(), theme=theme)
            return empty_fig, empty_resid, True, "No data for selected models"

        # Construct model_unique column if it doesn't exist
        if "model_unique" not in filtered.columns:
            if (
                "wflow_id" in filtered.columns
                and "group" in filtered.columns
                and "model" in filtered.columns
            ):
                filtered["model_unique"] = (
                    filtered["wflow_id"].astype(str)
                    + " | "
                    + filtered["group"].astype(str)
                    + " | "
                    + filtered["model"].astype(str)
                )
            elif "wflow_id" in filtered.columns and "model" in filtered.columns:
                filtered["model_unique"] = (
                    filtered["wflow_id"].astype(str) + " | " + filtered["model"].astype(str)
                )
            elif "model" in filtered.columns:
                filtered["model_unique"] = filtered["model"].astype(str)

        # Add hierarchy columns
        df = add_hierarchy_columns(filtered)

        # Determine primary aggregation for plotting (use first selected)
        primary_agg = plot_agg[0] if plot_agg else "month"

        # Map hierarchy to date_freq code
        freq_map = {
            "split": "S",
            "year": "Y",
            "quarter": "Q",
            "month": "M",
            "week": "W",
            "month_label": "ML",
            "season": "S",  # Will need special handling
        }
        date_freq = freq_map.get(primary_agg, "M")

        # Create plots
        time_series_fig = create_multi_model_plot(
            df, models=None, date_freq=date_freq, height=450, theme=theme
        )
        residuals_fig = create_multi_model_residuals_plot(
            df, models=None, date_freq=date_freq, height=450, theme=theme
        )

        # Warning for many models
        warning_open = len(selected_models) > 15
        warning_msg = f"Displaying {len(selected_models)} models. Consider selecting fewer for clearer visualization."

        return time_series_fig, residuals_fig, warning_open, warning_msg

    # Callback to update selection progress bar
    @app.callback(
        [
            Output("compare-selection-progress-count", "children"),
            Output("compare-selection-progress-bar", "value"),
            Output("compare-selection-progress-bar", "color"),
        ],
        Input("compare-selected-models", "data"),
        prevent_initial_call=False,
    )
    def update_selection_progress(selected_models):
        """Update the selection progress bar."""
        count = len(selected_models) if selected_models else 0

        # Determine color based on count
        if count <= 10:
            color = "success"  # Green
        elif count <= 15:
            color = "info"  # Blue
        elif count <= 20:
            color = "warning"  # Yellow
        else:
            color = "danger"  # Red

        return str(count), min(count, 25), color

    # Callback to update summary table
    @app.callback(
        Output("compare-summary-table", "children"),
        [
            Input("compare-selected-models", "data"),
            Input("compare-split-filter", "value"),
            Input("compare-wflow-filter", "value"),
            Input("compare-group-filter", "value"),
            Input("compare-model-filter", "value"),
            Input("compare-model-type-filter", "value"),
            Input("compare-year-filter", "value"),
            Input("compare-month-filter", "value"),
            Input("metric-filter-selector", "value"),  # Added: sync with Model Selection metrics
            Input("compare-decimal-places", "value"),  # Global decimal places control
            Input("compare-summary-show-formula", "value"),  # Show formula column checkbox
            Input("compare-summary-show-parameters", "value"),  # Show parameters column checkbox
            Input("compare-summary-show-residual-stats", "value"),  # Show residual stats checkbox
            Input("compare-summary-rows-per-page", "value"),  # Rows per page for Summary Statistics
            Input("theme-store", "data"),
            Input("grouped-analysis-store", "data"),  # Grouped analysis mode
        ],
        prevent_initial_call=False,
    )
    def update_summary_table(
        selected_models: Optional[List[str]],
        split_filter: Optional[List[str]],  # Multi-select
        wflow_filter: Optional[List[str]],  # Multi-select
        group_filter: Optional[List[str]],  # Multi-select
        model_filter: Optional[List[str]],  # Multi-select
        model_type_filter: Optional[List[str]],  # Multi-select
        year_filter: Optional[List[int]],
        month_filter: Optional[List[int]],
        selected_metrics: Optional[List[str]],  # Added: selected metrics from Model Selection
        decimal_places: int = 2,  # Decimal places for formatting
        show_formula_values: Optional[List[str]] = None,  # Show formula checkbox values
        show_parameters_values: Optional[List[str]] = None,  # Show parameters checkbox values
        show_residual_stats_values: Optional[
            List[str]
        ] = None,  # Show residual stats checkbox values
        rows_per_page: int = 10,  # Rows per page for Summary Statistics
        theme: str = "emerald_dark",
        grouped_analysis: bool = False,  # Grouped analysis mode
    ):
        """Update summary statistics table."""
        from py_visualize.dash.themes import get_datatable_styles

        if not selected_models:
            # Return empty DataTable so ID always exists for callbacks
            theme_styles = get_datatable_styles(theme)
            return dash_table.DataTable(
                id="compare-summary-datatable",
                data=[{"message": "Select models to see summary statistics"}],
                columns=[{"name": "Message", "id": "message"}],
                row_selectable="multi",
                selected_rows=[],
                style_table=theme_styles["style_table"],
                style_cell=theme_styles["style_cell"],
                style_header=theme_styles["style_header"],
            )

        # Determine if formula/parameters/residual_stats columns should be shown
        show_formula = show_formula_values and "show" in show_formula_values
        show_parameters = show_parameters_values and "show" in show_parameters_values
        show_residual_stats = show_residual_stats_values and "show" in show_residual_stats_values

        # Filter data using all filters (multi-select: use list if non-empty, else None)
        split_for_filter = split_filter if split_filter and len(split_filter) > 0 else None
        wflow_for_filter = wflow_filter if wflow_filter and len(wflow_filter) > 0 else None
        group_for_filter = (
            group_filter
            if group_filter and len(group_filter) > 0 and not grouped_analysis
            else None
        )
        model_type_for_filter = (
            model_type_filter if model_type_filter and len(model_type_filter) > 0 else None
        )

        # When grouped analysis is enabled, use aggregated data
        if grouped_analysis:
            # Aggregate outputs and stats across groups
            agg_outputs = aggregate_outputs_by_workflow(outputs, agg_method="sum")
            agg_stats = aggregate_stats_by_workflow(stats, agg_method="mean")
            agg_coefficients = aggregate_coefficients_by_workflow(coefficients, agg_method="mean")

            # Transform selected models to aggregated model_unique format
            aggregated_model_ids = transform_model_ids_for_grouped_analysis(selected_models)

            # Filter the aggregated data
            filtered = filter_data(
                agg_outputs,
                model_unique=aggregated_model_ids,
                split=split_for_filter,
                wflow_id=wflow_for_filter,
                model_type=model_type_for_filter,
            )
            use_stats = agg_stats
            use_coefficients = agg_coefficients
        else:
            filtered = filter_data(
                outputs,
                model_unique=selected_models,
                split=split_for_filter,
                wflow_id=wflow_for_filter,
                group=group_for_filter,
                model_type=model_type_for_filter,
            )
            use_stats = stats
            use_coefficients = coefficients

        # Apply Year/Month filters
        if year_filter and len(year_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"])
            filtered = filtered[filtered["date"].dt.year.isin(year_filter)]

        if month_filter and len(month_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"])
            filtered = filtered[filtered["date"].dt.month.isin(month_filter)]

        # When grouped analysis is enabled, pass the transformed model IDs to the table function
        models_for_table = aggregated_model_ids if grouped_analysis else selected_models
        return create_summary_stats_table(
            filtered,
            models_for_table,
            use_stats,
            use_coefficients,
            cv_results,
            theme,
            selected_metrics,
            decimal_places,
            show_formula,
            show_parameters,
            show_residual_stats,
            rows_per_page,
        )

    # Callback to update metrics by aggregation table
    @app.callback(
        Output("compare-metrics-table", "children"),
        [
            Input("compare-selected-models", "data"),
            Input("compare-table-agg", "value"),
            Input("compare-metrics-selector", "value"),
            Input("compare-split-filter", "value"),
            Input("compare-wflow-filter", "value"),
            Input("compare-group-filter", "value"),
            Input("compare-model-filter", "value"),
            Input("compare-model-type-filter", "value"),
            Input("compare-year-filter", "value"),
            Input("compare-month-filter", "value"),
            Input("compare-decimal-places", "value"),  # Global decimal places control
            Input(
                "compare-summary-rows-per-page", "value"
            ),  # Rows per page (shared with Summary Stats)
            Input("theme-store", "data"),
            Input("grouped-analysis-store", "data"),  # Grouped analysis mode
            Input(
                "compare-summary-datatable", "selected_rows"
            ),  # Selected rows from Summary Statistics table
        ],
        [
            State(
                "compare-summary-datatable", "data"
            ),  # Get data to extract model IDs from selected rows
        ],
        prevent_initial_call=False,
    )
    def update_metrics_table(
        selected_models: Optional[List[str]],
        table_agg: List[str],
        metric_name: str,
        split_filter: Optional[List[str]],  # Multi-select
        wflow_filter: Optional[List[str]],  # Multi-select
        group_filter: Optional[List[str]],  # Multi-select
        model_filter: Optional[List[str]],  # Multi-select
        model_type_filter: Optional[List[str]],  # Multi-select
        year_filter: Optional[List[int]],
        month_filter: Optional[List[int]],
        decimal_places: int = 2,
        rows_per_page: int = 10,
        theme: str = "emerald_dark",
        grouped_analysis: bool = False,  # Grouped analysis mode
        summary_selected_rows: Optional[List[int]] = None,  # Selected row indices
        summary_table_data: Optional[List[dict]] = None,  # Summary table data
    ):
        """Update metrics by aggregation table."""
        if not selected_models:
            return "Select models to see metrics"

        if not table_agg:
            return "Select at least one aggregation level"

        # If rows are selected in Summary Statistics table, filter to only those models
        models_to_show = selected_models
        if summary_selected_rows and summary_table_data:
            # Extract model IDs from selected rows
            selected_model_ids = []
            for row_idx in summary_selected_rows:
                if row_idx < len(summary_table_data):
                    row_data = summary_table_data[row_idx]
                    # Try to get model_unique or model_id from the row
                    model_id = (
                        row_data.get("model_unique")
                        or row_data.get("model_id")
                        or row_data.get("Model ID")
                    )
                    if model_id:
                        selected_model_ids.append(model_id)
            if selected_model_ids:
                models_to_show = selected_model_ids

        # Filter data using all filters (multi-select: use list if non-empty, else None)
        split_for_filter = split_filter if split_filter and len(split_filter) > 0 else None
        wflow_for_filter = wflow_filter if wflow_filter and len(wflow_filter) > 0 else None
        group_for_filter = (
            group_filter
            if group_filter and len(group_filter) > 0 and not grouped_analysis
            else None
        )
        model_type_for_filter = (
            model_type_filter if model_type_filter and len(model_type_filter) > 0 else None
        )

        # When grouped analysis is enabled, use aggregated data
        if grouped_analysis:
            agg_outputs = aggregate_outputs_by_workflow(outputs, agg_method="sum")
            # Transform selected models to aggregated model_unique format
            aggregated_model_ids = transform_model_ids_for_grouped_analysis(models_to_show)
            filtered = filter_data(
                agg_outputs,
                model_unique=aggregated_model_ids,
                split=split_for_filter,
                wflow_id=wflow_for_filter,
                model_type=model_type_for_filter,
            )
        else:
            filtered = filter_data(
                outputs,
                model_unique=models_to_show,
                split=split_for_filter,
                wflow_id=wflow_for_filter,
                group=group_for_filter,
                model_type=model_type_for_filter,
            )

        # Apply Year/Month filters
        if year_filter and len(year_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"])
            filtered = filtered[filtered["date"].dt.year.isin(year_filter)]

        if month_filter and len(month_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"])
            filtered = filtered[filtered["date"].dt.month.isin(month_filter)]

        return create_metrics_by_aggregation_table(
            filtered,
            models_to_show if not grouped_analysis else aggregated_model_ids,
            metric_name or "rmse",
            table_agg,
            theme,
            decimal_places,
            rows_per_page,
        )

    # Best N by metric filter callback - stores the best N model IDs for filtering
    @app.callback(
        Output("compare-best-n-filter-store", "data"),
        [
            Input("compare-select-best-n", "n_clicks"),
        ],
        [
            State("compare-best-n-count", "value"),
            State("compare-best-n-metric", "value"),
            State("compare-model-metrics-store", "data"),
        ],
        prevent_initial_call=True,
    )
    def handle_best_n_filter(n_clicks, best_n_count, best_n_metric, model_metrics_data):
        """Handle Best N filter - stores model IDs to filter table by.

        NOTE: Model Table no longer has checkboxes. Best N now filters the table
        to show only the top N models by the selected metric.
        """
        if not n_clicks:
            raise PreventUpdate

        if not model_metrics_data or not best_n_count or not best_n_metric:
            return None  # Clear filter

        # Convert model_metrics_data to DataFrame for sorting
        metrics_df = pd.DataFrame(model_metrics_data)
        if metrics_df.empty or best_n_metric not in metrics_df.columns:
            return None

        # Determine sort order based on metric
        # Lower is better: smape, max_p_value
        # Higher is better: rsq, mda
        # Durbin-Watson: closest to 2 is best
        if best_n_metric == "durbin_watson":
            # Sort by distance from 2
            metrics_df["_dw_dist"] = abs(metrics_df[best_n_metric] - 2)
            metrics_df = metrics_df.sort_values("_dw_dist", ascending=True)
        elif (
            "r_squared" in best_n_metric
            or str(best_n_metric).endswith("rsq")
            or "mda" in best_n_metric
        ):
            # Higher is better
            metrics_df = metrics_df.sort_values(best_n_metric, ascending=False)
        else:
            # Lower is better (smape, p_value)
            metrics_df = metrics_df.sort_values(best_n_metric, ascending=True)

        # Get top N model IDs
        top_model_ids = metrics_df.head(int(best_n_count))["model_id"].tolist()

        return {"model_ids": top_model_ids, "metric": best_n_metric, "count": best_n_count}

    # Collapse/expand callbacks for Model Selection panel
    @app.callback(
        [
            Output("compare-model-selection-collapse", "is_open"),
            Output("compare-model-selection-collapse-btn", "children"),
        ],
        Input("compare-model-selection-collapse-btn", "n_clicks"),
        State("compare-model-selection-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_model_selection_collapse(n_clicks, is_open):
        """Toggle model selection panel visibility."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)

    # Collapse/expand callbacks for Summary Statistics panel
    @app.callback(
        [
            Output("compare-summary-collapse", "is_open"),
            Output("compare-summary-collapse-btn", "children"),
        ],
        Input("compare-summary-collapse-btn", "n_clicks"),
        State("compare-summary-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_summary_collapse(n_clicks, is_open):
        """Toggle summary statistics panel visibility."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)

    # Export Summary Statistics to CSV
    @app.callback(
        Output("compare-summary-download", "data"),
        Input("compare-summary-export-btn", "n_clicks"),
        State("compare-selected-models", "data"),
        prevent_initial_call=True,
    )
    def export_summary_to_csv(n_clicks, selected_models):
        """Export summary statistics table to CSV."""
        if not n_clicks or not selected_models:
            raise PreventUpdate

        # Build the same data as the summary table
        metrics_to_show = ["rmse", "mae", "smape", "r_squared", "mda"]
        splits = ["train", "test"]

        rows_data = []
        for model_id in selected_models:
            row = {"model_id": model_id}
            model_outputs = filter_data(outputs, model_unique=model_id)

            if model_outputs.empty:
                continue

            for split in splits:
                split_data = (
                    model_outputs[model_outputs["split"] == split]
                    if "split" in model_outputs.columns
                    else model_outputs
                )
                if (
                    not split_data.empty
                    and "actuals" in split_data.columns
                    and "fitted" in split_data.columns
                ):
                    actuals = split_data["actuals"].dropna().values
                    fitted = split_data["fitted"].dropna().values
                    if len(actuals) > 0 and len(fitted) > 0:
                        min_len = min(len(actuals), len(fitted))
                        actuals = actuals[:min_len]
                        fitted = fitted[:min_len]

                        for metric in metrics_to_show:
                            val = calculate_metric(actuals, fitted, metric)
                            row[f"{split}_{metric}"] = val

            rows_data.append(row)

        if not rows_data:
            raise PreventUpdate

        export_df = pd.DataFrame(rows_data)
        return dcc.send_data_frame(export_df.to_csv, "model_summary_statistics.csv", index=False)

    # Collapse/expand callbacks for Metrics panel
    @app.callback(
        [
            Output("compare-metrics-collapse", "is_open"),
            Output("compare-metrics-collapse-btn", "children"),
        ],
        Input("compare-metrics-collapse-btn", "n_clicks"),
        State("compare-metrics-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_metrics_collapse(n_clicks, is_open):
        """Toggle metrics panel visibility."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)

    # Export Metrics by Aggregation to CSV
    @app.callback(
        Output("compare-metrics-download", "data"),
        Input("compare-metrics-export-btn", "n_clicks"),
        [
            State("compare-selected-models", "data"),
            State("compare-table-agg", "value"),
            State("compare-metrics-selector", "value"),
            State("compare-split-filter", "value"),
            State("compare-wflow-filter", "value"),
            State("compare-group-filter", "value"),
            State("compare-model-filter", "value"),
            State("compare-model-type-filter", "value"),
            State("compare-year-filter", "value"),
            State("compare-month-filter", "value"),
        ],
        prevent_initial_call=True,
    )
    def export_metrics_to_csv(
        n_clicks,
        selected_models,
        table_agg,
        metric_name,
        split_filter,
        wflow_filter,
        group_filter,
        model_filter,
        model_type_filter,
        year_filter,
        month_filter,
    ):
        """Export metrics by aggregation table to CSV."""
        if not n_clicks or not selected_models or not table_agg:
            raise PreventUpdate

        # Filter data using all filters (same as update_metrics_table)
        split_for_filter = split_filter if split_filter and len(split_filter) > 0 else None
        wflow_for_filter = wflow_filter if wflow_filter and len(wflow_filter) > 0 else None
        group_for_filter = group_filter if group_filter and len(group_filter) > 0 else None
        model_type_for_filter = (
            model_type_filter if model_type_filter and len(model_type_filter) > 0 else None
        )

        filtered = filter_data(
            outputs,
            model_unique=selected_models,
            split=split_for_filter,
            wflow_id=wflow_for_filter,
            group=group_for_filter,
            model_type=model_type_for_filter,
        )

        # Apply Year/Month filters
        if year_filter and len(year_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"])
            filtered = filtered[filtered["date"].dt.year.isin(year_filter)]

        if month_filter and len(month_filter) > 0 and "date" in filtered.columns:
            filtered["date"] = pd.to_datetime(filtered["date"])
            filtered = filtered[filtered["date"].dt.month.isin(month_filter)]

        if filtered.empty:
            raise PreventUpdate

        # Add hierarchy columns and build period column
        df = add_hierarchy_columns(filtered)

        # Create model_unique column if needed
        if "model_unique" not in df.columns:
            if "wflow_id" in df.columns and "group" in df.columns and "model" in df.columns:
                df["model_unique"] = (
                    df["wflow_id"].astype(str)
                    + " | "
                    + df["group"].astype(str)
                    + " | "
                    + df["model"].astype(str)
                )
            elif "wflow_id" in df.columns and "model" in df.columns:
                df["model_unique"] = df["wflow_id"].astype(str) + " | " + df["model"].astype(str)
            elif "model" in df.columns:
                df["model_unique"] = df["model"].astype(str)

        # Build period column based on hierarchy levels
        period_parts = []
        for level in table_agg:
            if level in df.columns:
                period_parts.append(df[level].astype(str))

        if not period_parts:
            raise PreventUpdate

        df["period"] = (
            period_parts[0]
            if len(period_parts) == 1
            else period_parts[0].str.cat(period_parts[1:], sep=" | ")
        )

        # Calculate metric for each model/period combination
        metric = metric_name or "rmse"
        results = []
        model_col = "model_unique" if "model_unique" in df.columns else "model"

        for model_unique in df[model_col].unique():
            model_data = df[df[model_col] == model_unique]
            row = {"model_unique": model_unique}

            for period in model_data["period"].unique():
                period_data = model_data[model_data["period"] == period]
                actuals = period_data["actuals"].values
                fitted = period_data["fitted"].values

                if len(actuals) > 0 and len(fitted) > 0:
                    try:
                        value = calculate_metric(actuals, fitted, metric)
                        row[period] = value
                    except Exception as e:
                        logger.warning(f"Metric calculation failed for {metric}/{period}: {e}")
                        row[period] = np.nan

            results.append(row)

        if not results:
            raise PreventUpdate

        # Build DataFrame and calculate TOTAL
        export_df = pd.DataFrame(results)

        # Get all periods (columns except model_unique)
        period_cols = [c for c in export_df.columns if c != "model_unique"]

        # Add TOTAL column (average across periods)
        if period_cols:
            export_df["TOTAL"] = export_df[period_cols].mean(axis=1)

        # Reorder columns: model_unique first, then periods, then TOTAL
        cols = (
            ["model_unique"]
            + sorted(period_cols)
            + (["TOTAL"] if "TOTAL" in export_df.columns else [])
        )
        export_df = export_df[[c for c in cols if c in export_df.columns]]

        return dcc.send_data_frame(
            export_df.to_csv, f"metrics_by_aggregation_{metric}.csv", index=False
        )

    # Show/hide advanced panels (Model Ranking, Quick Compare, Parallel Coordinates)
    @app.callback(
        Output("compare-advanced-panels-container", "style"),
        Input("compare-show-advanced-panels", "value"),
    )
    def toggle_advanced_panels(show_value):
        """Toggle visibility of advanced panels container."""
        if show_value and "show" in show_value:
            return {"display": "block"}
        return {"display": "none"}

    # Reset all filters callback
    @app.callback(
        [
            Output("compare-wflow-filter", "value"),
            Output("compare-model-group-filter", "value"),
            Output("compare-group-filter", "value"),
            Output("compare-model-filter", "value"),
            Output("compare-model-type-filter", "value"),
            Output("compare-split-filter", "value"),
            Output("compare-model-search", "value"),
            Output("compare-year-filter", "value"),
            Output("compare-month-filter", "value"),
        ],
        Input("compare-reset-all-filters", "n_clicks"),
        prevent_initial_call=True,
    )
    def reset_all_filters(n_clicks):
        """Reset all filters to default values (empty lists for multi-select)."""
        return [], [], [], [], [], [], "", [], []

    # Expand button callbacks - store expanded state
    @app.callback(
        [
            Output("compare-model-selection-collapse", "style"),
            Output("compare-summary-collapse", "style"),
            Output("compare-metrics-collapse", "style"),
        ],
        [
            Input("compare-model-selection-expand-btn", "n_clicks"),
            Input("compare-summary-expand-btn", "n_clicks"),
            Input("compare-metrics-expand-btn", "n_clicks"),
        ],
        prevent_initial_call=True,
    )
    def handle_expand_buttons(model_expand, summary_expand, metrics_expand):
        """Handle expand buttons - expand the clicked panel."""
        default_style = {}
        expanded_style = {"maxHeight": "80vh", "overflow": "auto"}

        trigger = ctx.triggered_id
        if trigger == "compare-model-selection-expand-btn":
            return expanded_style, default_style, default_style
        elif trigger == "compare-summary-expand-btn":
            return default_style, expanded_style, default_style
        elif trigger == "compare-metrics-expand-btn":
            return default_style, default_style, expanded_style

        return default_style, default_style, default_style

    # Summary table selection button callbacks
    @app.callback(
        Output("compare-summary-datatable", "selected_rows"),
        [
            Input("compare-summary-select-all", "n_clicks"),
            Input("compare-summary-select-all-filtered", "n_clicks"),
            Input("compare-summary-select-top-10", "n_clicks"),
            Input("compare-summary-clear-selection", "n_clicks"),
        ],
        [
            State("compare-summary-datatable", "data"),
            State("compare-summary-datatable", "page_current"),
            State("compare-summary-datatable", "page_size"),
        ],
        prevent_initial_call=True,
    )
    def handle_summary_selection_buttons(
        select_all, select_all_filtered, select_top, clear, table_data, page_current, page_size
    ):
        """Handle quick selection buttons for summary table."""
        if not ctx.triggered:
            raise PreventUpdate

        trigger = ctx.triggered[0]["prop_id"].split(".")[0]

        if trigger == "compare-summary-clear-selection":
            return []
        elif trigger == "compare-summary-select-top-10":
            return list(range(min(10, len(table_data) if table_data else 0)))
        elif trigger == "compare-summary-select-all":
            return list(range(len(table_data) if table_data else 0))
        elif trigger == "compare-summary-select-all-filtered":
            # Select all rows currently visible on the page (respects pagination and filtering)
            if not table_data:
                return []
            total_rows = len(table_data)
            # If pagination is enabled, select only rows on current page
            if page_size and page_current is not None:
                start_idx = page_current * page_size
                end_idx = min(start_idx + page_size, total_rows)
                return list(range(start_idx, end_idx))
            # Otherwise select all rows
            return list(range(total_rows))

        raise PreventUpdate

    # Summary table selection count callback
    @app.callback(
        Output("compare-summary-selection-count", "children"),
        Input("compare-summary-datatable", "selected_rows"),
        prevent_initial_call=False,
    )
    def update_summary_selection_count(selected_rows):
        """Update the summary table selection count display."""
        count = len(selected_rows) if selected_rows else 0
        return f"{count} rows selected"

    # Callback to update summary-selected-model store when summary table selection changes
    @app.callback(
        Output("compare-summary-selected-model", "data"),
        [
            Input("compare-summary-datatable", "selected_rows"),
            Input("compare-summary-clear-selection", "n_clicks"),
        ],
        [
            State("compare-summary-datatable", "data"),
            State("compare-summary-selected-model", "data"),
        ],
        prevent_initial_call=True,
    )
    def update_summary_selected_model(selected_rows, clear_clicks, table_data, current_store):
        """Store the selected model from summary table."""
        triggered_id = ctx.triggered_id

        # If clear button was clicked, clear the store
        if triggered_id == "compare-summary-clear-selection":
            return None

        # If no selection, keep current store (likely a re-render)
        if not selected_rows:
            if current_store:
                return no_update
            return None

        if not table_data:
            return no_update if current_store else None

        if len(selected_rows) > 1:
            return {"status": "multiple", "count": len(selected_rows)}

        selected_idx = selected_rows[0]
        if selected_idx >= len(table_data):
            return no_update if current_store else None

        model_id = table_data[selected_idx].get("model_id")
        if not model_id:
            return no_update if current_store else None

        return {"status": "single", "model_id": model_id}

    # Callback to show coefficients table based on stored selection
    @app.callback(
        Output("compare-coefficients-table", "children"),
        Input("compare-summary-selected-model", "data"),
        prevent_initial_call=False,
    )
    def update_coefficients_table(selected_model_data):
        """Show coefficients table when exactly one model is selected from summary table."""
        from py_visualize.dash.components.tables import create_coefficients_table

        # Check stored selection status
        if not selected_model_data:
            return html.Div(
                "Select a model from Summary Statistics to view coefficients",
                style={"color": "#666", "fontStyle": "italic", "padding": "10px"},
            )

        if selected_model_data.get("status") == "multiple":
            count = selected_model_data.get("count", 0)
            return html.Div(
                f"{count} models selected. Select exactly one model to view coefficients.",
                style={"color": "#666", "fontStyle": "italic", "padding": "10px"},
            )

        model_id = selected_model_data.get("model_id")
        if not model_id:
            return html.Div(
                "Model ID not found",
                style={"color": "#666", "fontStyle": "italic", "padding": "10px"},
            )

        # Filter coefficients for this model
        filtered_coefs = filter_data(coefficients, model_unique=model_id)

        # Debug logging
        logger.debug(f"[Coefficient Table] Model ID: {model_id}")
        logger.debug(f"[Coefficient Table] Coefficients shape before filter: {coefficients.shape}")
        logger.debug(f"[Coefficient Table] Coefficients shape after filter: {filtered_coefs.shape}")
        if not coefficients.empty:
            logger.debug(f"[Coefficient Table] Available columns: {coefficients.columns.tolist()}")
            if (
                "wflow_id" in coefficients.columns
                and "group" in coefficients.columns
                and "model" in coefficients.columns
            ):
                # Show a few sample model_unique values
                sample_ids = (
                    coefficients["wflow_id"].astype(str)
                    + " | "
                    + coefficients["group"].astype(str)
                    + " | "
                    + coefficients["model"].astype(str)
                ).unique()[:3]
                logger.debug(
                    f"[Coefficient Table] Sample model_unique values in data: {sample_ids.tolist()}"
                )

        if filtered_coefs.empty:
            # Provide more detailed error message
            msg = f"No coefficients available for {model_id}."
            if coefficients.empty:
                msg += " The coefficients DataFrame is empty."
            else:
                msg += f" Coefficients DataFrame has {len(coefficients)} rows but none match this model."
            return html.Div(
                msg,
                style={
                    "color": "#ff6b6b",
                    "fontStyle": "italic",
                    "padding": "10px",
                    "fontSize": "11px",
                },
            )

        # Use full model_id for display
        display_model = str(model_id)

        # Return the coefficients table with model header
        # Pass None as model parameter since data is already filtered by model_unique
        return html.Div(
            [
                html.H6(
                    f"Coefficients for: {model_id}",
                    style={"marginBottom": "10px", "color": "#2e7d32", "fontSize": "12px"},
                ),
                create_coefficients_table(filtered_coefs, model=None),
            ]
        )

    # Collapse/expand callback for Coefficients panel (hidden element)
    @app.callback(
        Output("compare-coefficients-collapse", "is_open"),
        Input("compare-coefficients-collapse-btn", "n_clicks"),
        State("compare-coefficients-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_coefficients_collapse(n_clicks, is_open):
        """Toggle coefficients panel visibility."""
        return not is_open


def _register_view_and_visualization_callbacks(
    app,
    outputs,
    coefficients,
    stats,
    processed_data,
    cv_results,
    retrieve_fitted_model,
    workflow_results=None,
):
    """Register view content switching, residual plots, and SHAP/PDP callbacks."""

    # ============ Residual Plots Panel Callbacks ============

    # View button switching callback
    @app.callback(
        [
            Output("compare-current-view", "data"),
            Output("compare-view-actualfitted-btn", "color"),
            Output("compare-view-actualfitted-btn", "outline"),
            Output("compare-view-residfitted-btn", "color"),
            Output("compare-view-residfitted-btn", "outline"),
            Output("compare-view-acf-btn", "color"),
            Output("compare-view-acf-btn", "outline"),
            Output("compare-view-residual-btn", "color"),
            Output("compare-view-residual-btn", "outline"),
            Output("compare-view-scatter-btn", "color"),
            Output("compare-view-scatter-btn", "outline"),
            Output("compare-view-partial-btn", "color"),
            Output("compare-view-partial-btn", "outline"),
            Output("compare-view-shap-summary-btn", "color"),
            Output("compare-view-shap-summary-btn", "outline"),
            Output("compare-view-shap-temporal-btn", "color"),
            Output("compare-view-shap-temporal-btn", "outline"),
            Output("compare-view-pdp-btn", "color"),
            Output("compare-view-pdp-btn", "outline"),
            Output("compare-view-intervals-btn", "color"),
            Output("compare-view-intervals-btn", "outline"),
        ],
        [
            Input("compare-view-actualfitted-btn", "n_clicks"),
            Input("compare-view-residfitted-btn", "n_clicks"),
            Input("compare-view-acf-btn", "n_clicks"),
            Input("compare-view-residual-btn", "n_clicks"),
            Input("compare-view-scatter-btn", "n_clicks"),
            Input("compare-view-partial-btn", "n_clicks"),
            Input("compare-view-shap-summary-btn", "n_clicks"),
            Input("compare-view-shap-temporal-btn", "n_clicks"),
            Input("compare-view-pdp-btn", "n_clicks"),
            Input("compare-view-intervals-btn", "n_clicks"),
        ],
        prevent_initial_call=True,
    )
    def switch_view(
        actualfitted_clicks,
        residfitted_clicks,
        acf_clicks,
        residual_clicks,
        scatter_clicks,
        partial_clicks,
        shap_summary_clicks,
        shap_temporal_clicks,
        pdp_clicks,
        intervals_clicks,
    ):
        """Switch between view types."""
        triggered_id = ctx.triggered_id

        # Define button states: (color, outline) for each button
        # Order: actualfitted, residfitted, acf, residual, scatter, partial, shap_summary, shap_temporal, pdp, intervals
        inactive = ("secondary", True)
        active = ("success", False)

        if triggered_id == "compare-view-actualfitted-btn":
            states = [
                active,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
            ]
            view = "actualfitted"
        elif triggered_id == "compare-view-residfitted-btn":
            states = [
                inactive,
                active,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
            ]
            view = "residfitted"
        elif triggered_id == "compare-view-acf-btn":
            states = [
                inactive,
                inactive,
                active,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
            ]
            view = "acf"
        elif triggered_id == "compare-view-residual-btn":
            states = [
                inactive,
                inactive,
                inactive,
                active,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
            ]
            view = "residual"
        elif triggered_id == "compare-view-scatter-btn":
            states = [
                inactive,
                inactive,
                inactive,
                inactive,
                active,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
            ]
            view = "scatter"
        elif triggered_id == "compare-view-partial-btn":
            states = [
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                active,
                inactive,
                inactive,
                inactive,
                inactive,
            ]
            view = "partial"
        elif triggered_id == "compare-view-shap-summary-btn":
            states = [
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                active,
                inactive,
                inactive,
                inactive,
            ]
            view = "shap_summary"
        elif triggered_id == "compare-view-shap-temporal-btn":
            states = [
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                active,
                inactive,
                inactive,
            ]
            view = "shap_temporal"
        elif triggered_id == "compare-view-pdp-btn":
            states = [
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                active,
                inactive,
            ]
            view = "pdp"
        elif triggered_id == "compare-view-intervals-btn":
            states = [
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                inactive,
                active,
            ]
            view = "intervals"
        else:
            return (no_update,) * 21

        # Flatten states into output tuple
        result = [view]
        for color, outline in states:
            result.extend([color, outline])
        return tuple(result)

    # View controls callback
    @app.callback(
        Output("compare-view-controls", "children"),
        [
            Input("compare-current-view", "data"),
            Input("compare-summary-selected-model", "data"),
        ],
        prevent_initial_call=False,
    )
    def update_view_controls(view_type, selected_model_data):
        """Update view-specific controls."""
        from dash import dcc

        if view_type == "actualfitted":
            # Actual vs Fitted view with prediction intervals toggle
            return html.Div(
                [
                    dbc.Checklist(
                        id="compare-actualfitted-show-intervals-visible",
                        options=[{"label": " Show Prediction Intervals (90% CI)", "value": "show"}],
                        value=[],
                        inline=True,
                        style={"fontSize": "11px"},
                        inputStyle={"marginRight": "5px"},
                    ),
                ],
                style={"display": "flex", "alignItems": "center", "gap": "15px"},
            )

        elif view_type in ["residfitted", "acf", "residual"]:
            return html.Div()  # No controls needed for these views

        elif view_type == "resample":
            return html.Div(
                [
                    html.I(
                        className="fas fa-info-circle",
                        style={"marginRight": "5px", "color": "#6c757d"},
                    ),
                    html.Span(
                        "Resampling shows model performance across CV folds",
                        style={"fontSize": "10px", "color": "#6c757d"},
                    ),
                ]
            )

        elif view_type == "scatter":
            # Get model_id from selection
            model_id = None
            if selected_model_data and selected_model_data.get("status") == "single":
                model_id = selected_model_data.get("model_id")

            # Filter processed_data by selected model to get only its variables
            model_processed = processed_data
            if model_id and not processed_data.empty:
                model_processed = filter_data(processed_data, model_unique=model_id)

            # Get numeric columns from filtered processed_data
            exclude_cols = [
                "date",
                "split",
                "model",
                "group",
                "actuals",
                "fitted",
                "residuals",
                "forecast",
                "wflow_id",
                "model_group_name",
                "model_unique",
                "country",
            ]

            if not model_processed.empty:
                numeric_cols = model_processed.select_dtypes(include=["number"]).columns
                variable_options = [
                    {"label": c, "value": c} for c in numeric_cols if c not in exclude_cols
                ]
            else:
                variable_options = []

            return dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                "X Variable:", style={"fontSize": "10px", "fontWeight": "bold"}
                            ),
                            dcc.Dropdown(
                                id="compare-scatter-x-visible",
                                options=[
                                    {"label": "Fitted", "value": "fitted"},
                                    {"label": "Actuals", "value": "actuals"},
                                ]
                                + variable_options,
                                value="fitted",
                                clearable=False,
                                style={"fontSize": "10px"},
                            ),
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            html.Label(
                                "Y Variable:", style={"fontSize": "10px", "fontWeight": "bold"}
                            ),
                            dcc.Dropdown(
                                id="compare-scatter-y-visible",
                                options=[
                                    {"label": "Actuals", "value": "actuals"},
                                    {"label": "Fitted", "value": "fitted"},
                                    {"label": "Residuals", "value": "residuals"},
                                ],
                                value="actuals",
                                clearable=False,
                                style={"fontSize": "10px"},
                            ),
                        ],
                        width=4,
                    ),
                ]
            )

        elif view_type == "partial":
            # Get model_id from selection
            model_id = None
            if selected_model_data and selected_model_data.get("status") == "single":
                model_id = selected_model_data.get("model_id")

            # Get variables from both coefficients AND processed_data (for recipe-created features)
            variable_options = []
            coef_variables = set()
            baked_variables = set()

            # Get coefficient variables
            if model_id and not coefficients.empty and "variable" in coefficients.columns:
                model_coefs = filter_data(coefficients, model_unique=model_id)
                if not model_coefs.empty:
                    coef_variables = set(model_coefs["variable"].unique().tolist())
                    coef_variables = {
                        v
                        for v in coef_variables
                        if v not in ["(Intercept)", "Intercept", "intercept", "const"]
                    }

            # Get baked/processed data columns (recipe-engineered features)
            exclude_cols = {
                "date",
                "split",
                "model",
                "group",
                "actuals",
                "fitted",
                "residuals",
                "forecast",
                "wflow_id",
                "model_group_name",
                "model_unique",
                "country",
                "observation_id",
            }
            if model_id and not processed_data.empty:
                model_processed = filter_data(processed_data, model_unique=model_id)
                if not model_processed.empty:
                    numeric_cols = model_processed.select_dtypes(include=["number"]).columns
                    baked_variables = {c for c in numeric_cols if c not in exclude_cols}

            # Combine: coefficient variables first, then additional baked variables
            all_variables = sorted(coef_variables) + sorted(baked_variables - coef_variables)
            variable_options = [{"label": v, "value": v} for v in all_variables]

            return dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                "Variable:", style={"fontSize": "10px", "fontWeight": "bold"}
                            ),
                            dcc.Dropdown(
                                id="compare-partial-variable-visible",
                                options=variable_options,
                                value=variable_options[0]["value"] if variable_options else None,
                                clearable=False,
                                style={"fontSize": "10px"},
                                placeholder="Select variable...",
                            ),
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            html.Span(
                                "Use dropdown to select variable for partial residual plot",
                                style={
                                    "fontSize": "10px",
                                    "color": "#6c757d",
                                    "fontStyle": "italic",
                                    "marginTop": "20px",
                                    "display": "block",
                                },
                            ),
                        ],
                        width=8,
                    ),
                ]
            )

        elif view_type == "shap_summary":
            # No variable dropdown needed for SHAP summary (shows all features)
            return html.Div(
                [
                    html.I(
                        className="fas fa-info-circle",
                        style={"marginRight": "5px", "color": "#6c757d"},
                    ),
                    html.Span(
                        "SHAP Summary shows global feature importance across all variables",
                        style={"fontSize": "10px", "color": "#6c757d"},
                    ),
                ]
            )

        elif view_type in ["shap_temporal", "pdp"]:
            # Get model_id from selection
            model_id = None
            if selected_model_data and selected_model_data.get("status") == "single":
                model_id = selected_model_data.get("model_id")

            # Get variables from both coefficients AND processed_data (for recipe-created features)
            variable_options = []
            coef_variables = set()
            baked_variables = set()

            # Get coefficient variables
            if model_id and not coefficients.empty and "variable" in coefficients.columns:
                model_coefs = filter_data(coefficients, model_unique=model_id)
                if not model_coefs.empty:
                    coef_variables = set(model_coefs["variable"].unique().tolist())
                    coef_variables = {
                        v
                        for v in coef_variables
                        if v not in ["(Intercept)", "Intercept", "intercept", "const"]
                    }

            # Get baked/processed data columns (recipe-engineered features)
            exclude_cols = {
                "date",
                "split",
                "model",
                "group",
                "actuals",
                "fitted",
                "residuals",
                "forecast",
                "wflow_id",
                "model_group_name",
                "model_unique",
                "country",
                "observation_id",
            }
            if model_id and not processed_data.empty:
                model_processed = filter_data(processed_data, model_unique=model_id)
                if not model_processed.empty:
                    numeric_cols = model_processed.select_dtypes(include=["number"]).columns
                    baked_variables = {c for c in numeric_cols if c not in exclude_cols}

            # Combine: coefficient variables first, then additional baked variables
            all_variables = sorted(coef_variables) + sorted(baked_variables - coef_variables)
            variable_options = [{"label": v, "value": v} for v in all_variables]

            label_text = "Variable:" if view_type == "pdp" else "Feature:"
            help_text = (
                "Select variable for partial dependence plot"
                if view_type == "pdp"
                else "Select feature for temporal SHAP values"
            )

            return dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Label(
                                label_text, style={"fontSize": "10px", "fontWeight": "bold"}
                            ),
                            dcc.Dropdown(
                                id=f"compare-{view_type.replace('_', '-')}-variable-visible",
                                options=variable_options,
                                value=variable_options[0]["value"] if variable_options else None,
                                clearable=False,
                                style={"fontSize": "10px"},
                                placeholder="Select variable...",
                            ),
                        ],
                        width=4,
                    ),
                    dbc.Col(
                        [
                            html.Span(
                                help_text,
                                style={
                                    "fontSize": "10px",
                                    "color": "#6c757d",
                                    "fontStyle": "italic",
                                    "marginTop": "20px",
                                    "display": "block",
                                },
                            ),
                        ],
                        width=8,
                    ),
                ]
            )

        elif view_type == "intervals":
            # Prediction intervals - show info about conformal method
            return html.Div(
                [
                    html.I(
                        className="fas fa-chart-area",
                        style={"marginRight": "5px", "color": "#6c757d"},
                    ),
                    html.Span(
                        "Prediction intervals show uncertainty bounds around test predictions. Uses conformal prediction when available, otherwise estimates from training residuals.",
                        style={"fontSize": "10px", "color": "#6c757d"},
                    ),
                ]
            )

        return html.Div()

    # View content callback
    @app.callback(
        Output("compare-view-content", "children"),
        [
            Input("compare-current-view", "data"),
            Input("compare-summary-selected-model", "data"),
            Input("theme-store", "data"),
            Input("compare-pdp-variable-visible", "value"),
        ],
        prevent_initial_call=False,
    )
    def update_view_content(view_type, selected_model_data, theme, pdp_variable):
        """Update view content based on view type and selected model."""
        from dash import dcc
        from py_visualize.dash.components.plots import (
            create_residual_diagnostic_plots,
            create_cv_plot,
            create_scatterplot,
            create_partial_residual_plot,
            create_actual_vs_fitted_plot,
            create_residuals_vs_fitted_plot,
            create_acf_pacf_plot,
            get_theme_colors,
        )

        # Get theme-aware colors
        theme = theme or "emerald_dark"
        colors = get_theme_colors(theme)

        # Get the selected model_id
        model_id = None
        if selected_model_data and selected_model_data.get("status") == "single":
            model_id = selected_model_data.get("model_id")

        if not model_id:
            return html.Div(
                "Select a model from Summary Statistics to view plots",
                style={
                    "color": "#666",
                    "fontStyle": "italic",
                    "padding": "20px",
                    "textAlign": "center",
                },
            )

        # Filter outputs for selected model
        model_outputs = filter_data(outputs, model_unique=model_id)

        # Debug logging
        logger.debug(f"[View Content] View type: {view_type}, Model ID: {model_id}")
        logger.debug(f"[View Content] Outputs shape before filter: {outputs.shape}")
        logger.debug(f"[View Content] Outputs shape after filter: {model_outputs.shape}")
        if not model_outputs.empty and "split" in model_outputs.columns:
            logger.debug(
                f"[View Content] Splits in filtered data: {model_outputs['split'].value_counts().to_dict()}"
            )

        if model_outputs.empty:
            # Provide more detailed error message
            msg = f"No data available for model: {model_id}."
            if outputs.empty:
                msg += " The outputs DataFrame is empty."
            else:
                msg += f" Outputs DataFrame has {len(outputs)} rows but none match this model."
            return html.Div(
                msg,
                style={
                    "color": "#ff6b6b",
                    "fontStyle": "italic",
                    "padding": "20px",
                    "textAlign": "center",
                    "fontSize": "11px",
                },
            )

        # Use full model_id for display (identifies unique model)
        display_model = str(model_id)

        if view_type == "actualfitted":
            # Actual vs Fitted time series plot with prediction intervals support
            fig = create_actual_vs_fitted_plot(model_outputs, display_model, theme=theme)
            return html.Div(
                [
                    html.P(
                        f"Actual vs Fitted - {display_model}",
                        style={
                            "fontSize": "11px",
                            "color": "#2e7d32",
                            "fontWeight": "bold",
                            "marginBottom": "5px",
                        },
                    ),
                    dcc.Graph(
                        id="compare-actualfitted-graph",
                        figure=fig,
                        config={"responsive": True},
                        style={"height": "600px"},
                    ),
                ]
            )

        elif view_type == "residfitted":
            # Residuals vs Fitted scatter plot
            fig = create_residuals_vs_fitted_plot(model_outputs, display_model, theme=theme)
            return html.Div(
                [
                    html.P(
                        f"Residuals vs Fitted - {display_model}",
                        style={
                            "fontSize": "11px",
                            "color": "#2e7d32",
                            "fontWeight": "bold",
                            "marginBottom": "5px",
                        },
                    ),
                    dcc.Graph(figure=fig, config={"responsive": True}, style={"height": "600px"}),
                ]
            )

        elif view_type == "acf":
            # ACF/PACF plot
            fig = create_acf_pacf_plot(model_outputs, display_model, theme=theme)
            return html.Div(
                [
                    html.P(
                        f"ACF/PACF of Residuals - {display_model}",
                        style={
                            "fontSize": "11px",
                            "color": "#2e7d32",
                            "fontWeight": "bold",
                            "marginBottom": "5px",
                        },
                    ),
                    dcc.Graph(figure=fig, config={"responsive": True}, style={"height": "600px"}),
                ]
            )

        elif view_type == "residual":
            # Pass model=None since data is already filtered by model_unique
            fig = create_residual_diagnostic_plots(model_outputs, model=None, theme=theme)
            return html.Div(
                [
                    html.P(
                        f"Residual Diagnostics - {display_model}",
                        style={
                            "fontSize": "11px",
                            "color": "#2e7d32",
                            "fontWeight": "bold",
                            "marginBottom": "5px",
                        },
                    ),
                    dcc.Graph(figure=fig, config={"responsive": True}, style={"height": "600px"}),
                ]
            )

        elif view_type == "resample":
            if cv_results.empty:
                return html.Div(
                    "No cross-validation results available. Pass cv_results to run_dashboard().",
                    style={
                        "color": "#666",
                        "fontStyle": "italic",
                        "padding": "20px",
                        "textAlign": "center",
                    },
                )
            fig = create_cv_plot(cv_results, model_outputs, theme=theme)
            return html.Div(
                [
                    html.P(
                        f"Resampling Results - {display_model}",
                        style={
                            "fontSize": "11px",
                            "color": "#2e7d32",
                            "fontWeight": "bold",
                            "marginBottom": "5px",
                        },
                    ),
                    dcc.Graph(figure=fig, config={"responsive": True}, style={"height": "600px"}),
                ]
            )

        elif view_type == "scatter":
            # Default scatter with fitted vs actuals
            fig = create_scatterplot(model_outputs, "fitted", "actuals", "split", theme=theme)
            return html.Div(
                [
                    html.P(
                        f"Scatterplot - {display_model}",
                        style={
                            "fontSize": "11px",
                            "color": "#2e7d32",
                            "fontWeight": "bold",
                            "marginBottom": "5px",
                        },
                    ),
                    dcc.Graph(
                        id="compare-scatter-graph",
                        figure=fig,
                        config={"responsive": True},
                        style={"height": "600px"},
                    ),
                ]
            )

        elif view_type == "partial":
            if processed_data.empty:
                return html.Div(
                    [
                        html.Div(
                            [
                                html.I(
                                    className="fas fa-info-circle",
                                    style={
                                        "fontSize": "36px",
                                        "color": "#6c757d",
                                        "marginBottom": "10px",
                                    },
                                ),
                                html.H6(
                                    "Partial Residual Analysis Unavailable",
                                    style={"color": "#6c757d"},
                                ),
                                html.P(
                                    [
                                        "Pass processed_data to run_dashboard() to enable partial residual plots."
                                    ],
                                    style={"color": "#868e96", "fontSize": "11px"},
                                ),
                            ],
                            style={
                                "display": "flex",
                                "flexDirection": "column",
                                "alignItems": "center",
                                "padding": "30px",
                            },
                        )
                    ]
                )

            # Get first variable from coefficients
            variable = None
            model_coefs = filter_data(coefficients, model_unique=model_id)
            if not model_coefs.empty and "variable" in model_coefs.columns:
                variables = model_coefs["variable"].unique().tolist()
                variables = [
                    v
                    for v in variables
                    if v not in ["(Intercept)", "Intercept", "intercept", "const"]
                ]
                if variables:
                    variable = variables[0]

            if variable:
                partial_df = partial_residuals_from_frames(
                    model_outputs, model_coefs, processed_data, variable
                )
                fig = create_partial_residual_plot(partial_df, variable, theme=theme)
            else:
                fig = create_partial_residual_plot(pd.DataFrame(), "", theme=theme)

            return html.Div(
                [
                    html.P(
                        f"Partial Residuals - {display_model}",
                        style={
                            "fontSize": "11px",
                            "color": "#2e7d32",
                            "fontWeight": "bold",
                            "marginBottom": "5px",
                        },
                    ),
                    dcc.Graph(
                        id="compare-partial-graph",
                        figure=fig,
                        config={"responsive": True},
                        style={"height": "600px"},
                    ),
                ]
            )

        elif view_type == "shap_summary":
            # SHAP Summary plot (beeswarm)
            if workflow_results is None:
                return html.Div(
                    [
                        html.Div(
                            [
                                html.I(
                                    className="fas fa-info-circle",
                                    style={
                                        "fontSize": "36px",
                                        "color": "#6c757d",
                                        "marginBottom": "10px",
                                    },
                                ),
                                html.H6("SHAP Analysis Unavailable", style={"color": "#6c757d"}),
                                html.P(
                                    [
                                        "Pass workflow_results to run_dashboard() to enable SHAP visualizations."
                                    ],
                                    style={"color": "#868e96", "fontSize": "11px"},
                                ),
                            ],
                            style={
                                "display": "flex",
                                "flexDirection": "column",
                                "alignItems": "center",
                                "padding": "30px",
                            },
                        )
                    ]
                )

            # Try to retrieve model and compute SHAP
            try:
                fitted_model = retrieve_fitted_model(model_id)

                if fitted_model is None:
                    return html.Div(
                        f"Could not retrieve fitted model for: {model_id}",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                # Compute SHAP values using explain()
                test_data = filter_data(processed_data, model_unique=model_id)
                if test_data.empty:
                    return html.Div(
                        "No processed data available for SHAP analysis. Pass processed_data to run_dashboard().",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                # Limit to 100 rows for performance
                test_subset = test_data.head(100).copy()

                # Clean data: convert stringified arrays/values to proper floats
                def clean_value(val):
                    """Convert stringified array values like '[1.5210751E2]' to float."""
                    if pd.isna(val):
                        return np.nan
                    if isinstance(val, (int, float)):
                        return float(val)
                    if isinstance(val, str):
                        # Remove brackets and convert
                        cleaned = val.strip("[]").strip()
                        try:
                            return float(cleaned)
                        except (ValueError, TypeError):
                            return np.nan
                    return val

                # Apply cleaning to all numeric-like columns
                for col in test_subset.columns:
                    if test_subset[col].dtype == "object":
                        # Check if column contains stringified numbers
                        sample_vals = test_subset[col].dropna().head(5).tolist()
                        if sample_vals and all(
                            isinstance(v, str)
                            and (
                                v.replace(".", "")
                                .replace("-", "")
                                .replace("E", "")
                                .replace("e", "")
                                .replace("[", "")
                                .replace("]", "")
                                .isdigit()
                                or v.startswith("[")
                            )
                            for v in sample_vals
                            if v
                        ):
                            test_subset[col] = test_subset[col].apply(clean_value)

                shap_df = fitted_model.explain(test_subset)

                # Create Plotly-based SHAP summary plot
                import plotly.express as px
                from py_visualize.dash.components.plots import apply_theme

                # Aggregate SHAP values by feature for bar chart
                feature_importance = (
                    shap_df.groupby("variable")
                    .agg({"abs_shap": "mean", "shap_value": ["mean", "std"]})
                    .reset_index()
                )
                feature_importance.columns = ["variable", "mean_abs_shap", "mean_shap", "std_shap"]
                feature_importance = feature_importance.sort_values(
                    "mean_abs_shap", ascending=True
                ).tail(15)

                fig = px.bar(
                    feature_importance,
                    x="mean_abs_shap",
                    y="variable",
                    orientation="h",
                    title="SHAP Feature Importance",
                    labels={"mean_abs_shap": "Mean |SHAP Value|", "variable": "Feature"},
                )
                fig.update_layout(
                    height=600,
                    showlegend=False,
                    yaxis={"categoryorder": "total ascending"},
                )
                fig = apply_theme(fig, theme)

                return html.Div(
                    [
                        html.P(
                            f"SHAP Summary (Beeswarm) - {display_model}",
                            style={
                                "fontSize": "11px",
                                "color": "#2e7d32",
                                "fontWeight": "bold",
                                "marginBottom": "5px",
                            },
                        ),
                        html.Span(
                            f"Based on {len(test_subset)} observations",
                            style={
                                "fontSize": "9px",
                                "color": "#6c757d",
                                "marginBottom": "10px",
                                "display": "block",
                            },
                        ),
                        dcc.Graph(
                            figure=fig, config={"responsive": True}, style={"height": "600px"}
                        ),
                    ]
                )

            except Exception as e:
                error_msg = str(e)
                # Provide helpful messages for common SHAP errors
                if "not yet supported" in error_msg.lower() or "TreeExplainer" in error_msg:
                    return html.Div(
                        [
                            html.I(
                                className="fas fa-info-circle",
                                style={
                                    "color": "#ffc107",
                                    "marginRight": "8px",
                                    "fontSize": "18px",
                                },
                            ),
                            html.Div(
                                [
                                    html.Span(
                                        "SHAP not available for this model type",
                                        style={
                                            "color": "#ffc107",
                                            "fontSize": "12px",
                                            "fontWeight": "bold",
                                            "display": "block",
                                        },
                                    ),
                                    html.Span(
                                        f"Model type: {error_msg.split(':')[-1].strip() if ':' in error_msg else 'Unknown'}",
                                        style={
                                            "color": "#6c757d",
                                            "fontSize": "10px",
                                            "display": "block",
                                            "marginTop": "4px",
                                        },
                                    ),
                                    html.Span(
                                        "Try linear_reg, rand_forest, boost_tree, or decision_tree models for SHAP analysis.",
                                        style={
                                            "color": "#6c757d",
                                            "fontSize": "10px",
                                            "display": "block",
                                            "marginTop": "4px",
                                        },
                                    ),
                                ],
                                style={"display": "inline-block", "verticalAlign": "middle"},
                            ),
                        ],
                        style={"padding": "20px", "textAlign": "center"},
                    )
                else:
                    return html.Div(
                        [
                            html.I(
                                className="fas fa-exclamation-triangle",
                                style={"color": "#ff6b6b", "marginRight": "5px"},
                            ),
                            html.Span(
                                f"Error computing SHAP values: {error_msg}",
                                style={"color": "#ff6b6b", "fontSize": "10px"},
                            ),
                        ],
                        style={"padding": "20px"},
                    )

        elif view_type == "shap_temporal":
            # SHAP Temporal plot (line chart over time)
            if workflow_results is None:
                return html.Div(
                    [
                        html.Div(
                            [
                                html.I(
                                    className="fas fa-info-circle",
                                    style={
                                        "fontSize": "36px",
                                        "color": "#6c757d",
                                        "marginBottom": "10px",
                                    },
                                ),
                                html.H6("SHAP Analysis Unavailable", style={"color": "#6c757d"}),
                                html.P(
                                    [
                                        "Pass workflow_results to run_dashboard() to enable SHAP visualizations."
                                    ],
                                    style={"color": "#868e96", "fontSize": "11px"},
                                ),
                            ],
                            style={
                                "display": "flex",
                                "flexDirection": "column",
                                "alignItems": "center",
                                "padding": "30px",
                            },
                        )
                    ]
                )

            # Get first variable from coefficients for default
            variable = None
            model_coefs = filter_data(coefficients, model_unique=model_id)
            if not model_coefs.empty and "variable" in model_coefs.columns:
                variables = model_coefs["variable"].unique().tolist()
                variables = [
                    v
                    for v in variables
                    if v not in ["(Intercept)", "Intercept", "intercept", "const"]
                ]
                if variables:
                    variable = variables[0]

            if not variable:
                return html.Div(
                    "No variables available for SHAP temporal plot",
                    style={
                        "color": "#666",
                        "fontStyle": "italic",
                        "padding": "20px",
                        "textAlign": "center",
                    },
                )

            # Try to retrieve model and compute SHAP
            try:
                fitted_model = retrieve_fitted_model(model_id)

                if fitted_model is None:
                    return html.Div(
                        f"Could not retrieve fitted model for: {model_id}",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                # Compute SHAP values - filter processed_data to match model's observations
                test_data = filter_data(processed_data, model_unique=model_id)

                # If filter didn't reduce data sufficiently (processed_data lacks model columns),
                # use outputs to filter by date AND group for this specific model
                if len(test_data) == len(processed_data) and len(test_data) > 0:
                    # Parse model_id to extract group (format: wflow_id | group | model)
                    parts = str(model_id).split(" | ")
                    model_group = None
                    if len(parts) >= 3:
                        model_group = parts[1]  # Middle part is group
                    elif len(parts) == 2 and "group" in model_outputs.columns:
                        # Try to get group from outputs if model_id format is wflow_id | model
                        unique_groups = model_outputs["group"].unique()
                        if len(unique_groups) == 1:
                            model_group = unique_groups[0]

                    # Filter by group first if available
                    if model_group and "group" in processed_data.columns:
                        test_data = processed_data[processed_data["group"] == model_group].copy()
                        logger.debug(
                            f"[SHAP Temporal] Filtered by group '{model_group}': {len(processed_data)} -> {len(test_data)} rows"
                        )

                    # Then filter by dates if still needed
                    if "date" in model_outputs.columns and "date" in test_data.columns:
                        model_dates = pd.to_datetime(model_outputs["date"]).unique()
                        before_date_filter = len(test_data)
                        test_data = test_data[
                            pd.to_datetime(test_data["date"]).isin(model_dates)
                        ].copy()
                        logger.debug(
                            f"[SHAP Temporal] Filtered by dates: {before_date_filter} -> {len(test_data)} rows"
                        )

                if test_data.empty:
                    return html.Div(
                        "No processed data available for SHAP analysis.",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                # Clean data: convert stringified arrays/values to proper floats
                test_data_clean = test_data.copy()

                def clean_value(val):
                    """Convert stringified array values like '[1.5210751E2]' to float."""
                    if pd.isna(val):
                        return np.nan
                    if isinstance(val, (int, float)):
                        return float(val)
                    if isinstance(val, str):
                        cleaned = val.strip("[]").strip()
                        try:
                            return float(cleaned)
                        except (ValueError, TypeError):
                            return np.nan
                    return val

                for col in test_data_clean.columns:
                    if test_data_clean[col].dtype == "object":
                        sample_vals = test_data_clean[col].dropna().head(5).tolist()
                        if sample_vals and all(
                            isinstance(v, str)
                            and (
                                v.replace(".", "")
                                .replace("-", "")
                                .replace("E", "")
                                .replace("e", "")
                                .replace("[", "")
                                .replace("]", "")
                                .isdigit()
                                or v.startswith("[")
                            )
                            for v in sample_vals
                            if v
                        ):
                            test_data_clean[col] = test_data_clean[col].apply(clean_value)

                shap_df = fitted_model.explain(test_data_clean)

                # Create Plotly-based SHAP temporal plot (avoids matplotlib/context issues)
                import plotly.express as px
                from py_visualize.dash.components.plots import apply_theme

                # Filter for the selected variable
                if variable:
                    plot_data = shap_df[shap_df["variable"] == variable]
                else:
                    plot_data = shap_df.copy()

                if plot_data.empty:
                    return html.Div(
                        f"No SHAP data available for variable: {variable}",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                # Sort by observation_id (proxy for time order)
                plot_data = plot_data.sort_values("observation_id")

                # Create line plot
                fig = px.line(
                    plot_data,
                    x="observation_id",
                    y="shap_value",
                    title=f"SHAP Values Over Time: {variable}",
                    labels={"observation_id": "Observation", "shap_value": "SHAP Value"},
                )
                fig.update_layout(height=600)
                fig = apply_theme(fig, theme)

                return html.Div(
                    [
                        html.P(
                            f"SHAP Temporal ({variable}) - {display_model}",
                            style={
                                "fontSize": "11px",
                                "color": "#2e7d32",
                                "fontWeight": "bold",
                                "marginBottom": "5px",
                            },
                        ),
                        dcc.Graph(
                            id="compare-shap-temporal-graph",
                            figure=fig,
                            config={"responsive": True},
                            style={"height": "600px"},
                        ),
                    ]
                )

            except Exception as e:
                error_msg = str(e)
                # Handle ContextVar errors (Jupyter/IPython context issues)
                if "ContextVar" in error_msg or "parent_header" in error_msg:
                    error_msg = "SHAP computation failed due to execution context. Try restarting the dashboard."
                # Provide helpful messages for common SHAP errors
                if "not yet supported" in error_msg.lower() or "TreeExplainer" in error_msg:
                    return html.Div(
                        [
                            html.I(
                                className="fas fa-info-circle",
                                style={
                                    "color": "#ffc107",
                                    "marginRight": "8px",
                                    "fontSize": "18px",
                                },
                            ),
                            html.Div(
                                [
                                    html.Span(
                                        "SHAP not available for this model type",
                                        style={
                                            "color": "#ffc107",
                                            "fontSize": "12px",
                                            "fontWeight": "bold",
                                            "display": "block",
                                        },
                                    ),
                                    html.Span(
                                        f"Model type: {error_msg.split(':')[-1].strip() if ':' in error_msg else 'Unknown'}",
                                        style={
                                            "color": "#6c757d",
                                            "fontSize": "10px",
                                            "display": "block",
                                            "marginTop": "4px",
                                        },
                                    ),
                                    html.Span(
                                        "Try linear_reg, rand_forest, boost_tree, or decision_tree models for SHAP analysis.",
                                        style={
                                            "color": "#6c757d",
                                            "fontSize": "10px",
                                            "display": "block",
                                            "marginTop": "4px",
                                        },
                                    ),
                                ],
                                style={"display": "inline-block", "verticalAlign": "middle"},
                            ),
                        ],
                        style={"padding": "20px", "textAlign": "center"},
                    )
                else:
                    return html.Div(
                        [
                            html.I(
                                className="fas fa-exclamation-triangle",
                                style={"color": "#ff6b6b", "marginRight": "5px"},
                            ),
                            html.Span(
                                f"Error computing SHAP temporal: {error_msg}",
                                style={"color": "#ff6b6b", "fontSize": "10px"},
                            ),
                        ],
                        style={"padding": "20px"},
                    )

        elif view_type == "pdp":
            # Partial Dependence Plot
            if workflow_results is None:
                return html.Div(
                    [
                        html.Div(
                            [
                                html.I(
                                    className="fas fa-info-circle",
                                    style={
                                        "fontSize": "36px",
                                        "color": "#6c757d",
                                        "marginBottom": "10px",
                                    },
                                ),
                                html.H6("PDP Analysis Unavailable", style={"color": "#6c757d"}),
                                html.P(
                                    [
                                        "Pass workflow_results to run_dashboard() to enable PDP visualizations."
                                    ],
                                    style={"color": "#868e96", "fontSize": "11px"},
                                ),
                            ],
                            style={
                                "display": "flex",
                                "flexDirection": "column",
                                "alignItems": "center",
                                "padding": "30px",
                            },
                        )
                    ]
                )

            # Use variable from dropdown if available, otherwise get first available
            variable = pdp_variable if pdp_variable else None

            if not variable:
                # Get available variables from both coefficients AND baked data
                coef_variables = set()
                baked_variables = set()

                # Get coefficient variables
                model_coefs = filter_data(coefficients, model_unique=model_id)
                if not model_coefs.empty and "variable" in model_coefs.columns:
                    coef_variables = set(model_coefs["variable"].unique().tolist())
                    coef_variables = {
                        v
                        for v in coef_variables
                        if v not in ["(Intercept)", "Intercept", "intercept", "const"]
                    }

                # Get baked/processed data columns (recipe-engineered features)
                exclude_cols = {
                    "date",
                    "split",
                    "model",
                    "group",
                    "actuals",
                    "fitted",
                    "residuals",
                    "forecast",
                    "wflow_id",
                    "model_group_name",
                    "model_unique",
                    "country",
                    "observation_id",
                }
                if model_id and not processed_data.empty:
                    model_processed = filter_data(processed_data, model_unique=model_id)
                    if not model_processed.empty:
                        numeric_cols = model_processed.select_dtypes(include=["number"]).columns
                        baked_variables = {c for c in numeric_cols if c not in exclude_cols}

                # Combine: coefficient variables first, then additional baked variables
                all_variables = sorted(coef_variables) + sorted(baked_variables - coef_variables)
                if all_variables:
                    variable = all_variables[0]

            if not variable:
                return html.Div(
                    "No variables available for PDP",
                    style={
                        "color": "#666",
                        "fontStyle": "italic",
                        "padding": "20px",
                        "textAlign": "center",
                    },
                )

            # Try to retrieve model and compute PDP
            try:
                fitted_model = retrieve_fitted_model(model_id)

                if fitted_model is None:
                    return html.Div(
                        f"Could not retrieve fitted model for: {model_id}",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                # Get training data for PDP - prioritize preprocessed data from the fitted model
                # This is crucial for recipes that create new features (step_poly, step_pca, step_lag, etc.)
                test_data = None

                # Try to get preprocessed data from the fitted model (has recipe-created features)
                try:
                    if hasattr(fitted_model, "extract_preprocessed_data"):
                        # Get the original training data from the model's stored data
                        raw_data = None
                        if hasattr(fitted_model, "fit") and hasattr(fitted_model.fit, "fit_data"):
                            raw_data = fitted_model.fit.fit_data.get("original_training_data")

                        if raw_data is not None:
                            # Apply the recipe preprocessing to get features that match the model
                            test_data = fitted_model.extract_preprocessed_data(raw_data)
                except Exception as preproc_error:
                    logger.debug(f"Preprocessing fallback: {preproc_error}")
                    test_data = None

                # Fall back to processed_data parameter if above failed
                if test_data is None or (hasattr(test_data, "empty") and test_data.empty):
                    test_data = filter_data(processed_data, model_unique=model_id)

                if test_data is None or test_data.empty:
                    return html.Div(
                        "No processed data available for PDP analysis.",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                if not HAS_STORY:
                    return html.Div(
                        "py_story package not installed. Install with: pip install py-story",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                # Determine target column from workflow/model
                target_col = None
                if hasattr(fitted_model, "workflow") and hasattr(fitted_model.workflow, "_formula"):
                    # Extract from formula (e.g., "y ~ x1 + x2" -> "y")
                    formula = fitted_model.workflow._formula
                    if formula and "~" in formula:
                        target_col = formula.split("~")[0].strip()
                if not target_col:
                    # Default to common target names
                    for col in ["actuals", "y", "target", "outcome"]:
                        if col in test_data.columns:
                            target_col = col
                            break
                if not target_col:
                    # Use first numeric column as fallback
                    numeric_cols = test_data.select_dtypes(include=["number"]).columns
                    target_col = numeric_cols[0] if len(numeric_cols) > 0 else "actuals"

                # Prepare data for PDP: drop datetime and metadata columns that aren't model features
                pdp_data = test_data.head(100).copy()
                # Drop datetime columns (causes feature mismatch due to patsy encoding)
                datetime_cols = pdp_data.select_dtypes(include=["datetime64"]).columns.tolist()
                # Drop metadata columns that aren't features
                metadata_cols = [
                    "split",
                    "model",
                    "wflow_id",
                    "group",
                    "model_group_name",
                    "model_unique",
                    "date",
                    "country",
                    "actuals",
                    "fitted",
                    "forecast",
                    "residuals",
                ]
                cols_to_drop = [
                    c
                    for c in datetime_cols + metadata_cols
                    if c in pdp_data.columns and c != target_col
                ]
                pdp_data = pdp_data.drop(columns=cols_to_drop, errors="ignore")

                story = ModelStory(fitted_model, pdp_data, target_col=target_col)
                relationships = story.analyze_relationships()

                if variable not in relationships:
                    return html.Div(
                        f"Relationship data not available for variable: {variable}",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )
                fig = plot_single_relationship(
                    relationships[variable],
                    feature_name=variable,
                    title=f"{variable} → Prediction Relationship",
                    height=600,
                )

                # Apply theme
                from py_visualize.dash.components.plots import apply_theme

                fig = apply_theme(fig, theme)

                return html.Div(
                    [
                        html.P(
                            f"Partial Dependence Plot ({variable}) - {display_model}",
                            style={
                                "fontSize": "11px",
                                "color": "#2e7d32",
                                "fontWeight": "bold",
                                "marginBottom": "5px",
                            },
                        ),
                        dcc.Graph(
                            id="compare-pdp-graph",
                            figure=fig,
                            config={"responsive": True},
                            style={"height": "600px"},
                        ),
                    ]
                )

            except Exception as e:
                return html.Div(
                    [
                        html.I(
                            className="fas fa-exclamation-triangle",
                            style={"color": "#ff6b6b", "marginRight": "5px"},
                        ),
                        html.Span(
                            f"Error computing PDP: {str(e)}",
                            style={"color": "#ff6b6b", "fontSize": "10px"},
                        ),
                    ],
                    style={"padding": "20px"},
                )

        elif view_type == "intervals":
            # Prediction Intervals (Conformal)
            if workflow_results is None:
                return html.Div(
                    [
                        html.Div(
                            [
                                html.I(
                                    className="fas fa-info-circle",
                                    style={
                                        "fontSize": "36px",
                                        "color": "#6c757d",
                                        "marginBottom": "10px",
                                    },
                                ),
                                html.H6(
                                    "Prediction Intervals Unavailable", style={"color": "#6c757d"}
                                ),
                                html.P(
                                    [
                                        "Pass workflow_results to run_dashboard() to enable conformal prediction intervals."
                                    ],
                                    style={"color": "#868e96", "fontSize": "11px"},
                                ),
                            ],
                            style={
                                "display": "flex",
                                "flexDirection": "column",
                                "alignItems": "center",
                                "padding": "30px",
                            },
                        )
                    ]
                )

            # Try to retrieve model and compute conformal intervals
            try:
                fitted_model = retrieve_fitted_model(model_id)

                if fitted_model is None:
                    return html.Div(
                        f"Could not retrieve fitted model for: {model_id}",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                # Get model outputs for this model
                model_outputs = filter_data(outputs, model_unique=model_id)
                if model_outputs.empty:
                    return html.Div(
                        "No outputs available for prediction intervals.",
                        style={
                            "color": "#ff6b6b",
                            "fontStyle": "italic",
                            "padding": "20px",
                            "textAlign": "center",
                        },
                    )

                # Get test data for conformal prediction
                test_outputs = model_outputs[model_outputs["split"] == "test"].copy()
                train_outputs = model_outputs[model_outputs["split"] == "train"].copy()

                if test_outputs.empty:
                    return html.Div(
                        [
                            html.I(
                                className="fas fa-info-circle",
                                style={"color": "#ffc107", "marginRight": "8px"},
                            ),
                            html.Span(
                                "No test data available for prediction intervals. Evaluate the model on test data first.",
                                style={"color": "#ffc107", "fontSize": "11px"},
                            ),
                        ],
                        style={"padding": "20px", "textAlign": "center"},
                    )

                # Get processed data for this model (for conformal prediction)
                model_processed = (
                    filter_data(processed_data, model_unique=model_id)
                    if not processed_data.empty
                    else None
                )

                # Try to compute conformal prediction intervals
                alpha = 0.1  # 90% confidence interval
                conf_method = "auto"

                # Check if model supports conformal_predict
                if (
                    hasattr(fitted_model, "conformal_predict")
                    and model_processed is not None
                    and not model_processed.empty
                ):
                    try:
                        # Get test portion of processed data
                        if "date" in model_processed.columns and "date" in test_outputs.columns:
                            test_dates = set(test_outputs["date"].unique())
                            test_processed = model_processed[
                                model_processed["date"].isin(test_dates)
                            ].copy()
                        else:
                            # Use last portion as test
                            test_processed = model_processed.tail(len(test_outputs)).copy()

                        if not test_processed.empty:
                            conf_preds = fitted_model.conformal_predict(
                                test_processed, alpha=alpha, method=conf_method
                            )

                            # Add interval columns to test_outputs
                            if (
                                ".pred_lower" in conf_preds.columns
                                and ".pred_upper" in conf_preds.columns
                            ):
                                test_outputs = test_outputs.reset_index(drop=True)
                                test_outputs[".pred_lower"] = conf_preds[".pred_lower"].values[
                                    : len(test_outputs)
                                ]
                                test_outputs[".pred_upper"] = conf_preds[".pred_upper"].values[
                                    : len(test_outputs)
                                ]

                    except Exception as conf_err:
                        # Fall back to simple percentile-based intervals
                        logger.warning(
                            f"Conformal prediction failed: {conf_err}, using simple intervals"
                        )

                # If conformal failed, create simple intervals from residuals
                if ".pred_lower" not in test_outputs.columns:
                    # Estimate prediction intervals from training residuals
                    train_residuals = train_outputs["residuals"].dropna()
                    if len(train_residuals) > 10:
                        resid_std = train_residuals.std()
                        z_score = 1.645  # 90% CI
                        test_outputs[".pred_lower"] = test_outputs["fitted"] - z_score * resid_std
                        test_outputs[".pred_upper"] = test_outputs["fitted"] + z_score * resid_std
                    else:
                        return html.Div(
                            [
                                html.I(
                                    className="fas fa-info-circle",
                                    style={"color": "#ffc107", "marginRight": "8px"},
                                ),
                                html.Span(
                                    "Not enough training data to estimate prediction intervals.",
                                    style={"color": "#ffc107", "fontSize": "11px"},
                                ),
                            ],
                            style={"padding": "20px", "textAlign": "center"},
                        )

                # Create plot with prediction intervals
                import plotly.graph_objects as go
                from py_visualize.dash.components.plots import apply_theme

                fig = go.Figure()

                # Combine train and test for complete time series
                all_outputs = pd.concat([train_outputs, test_outputs], ignore_index=True)
                if "date" in all_outputs.columns:
                    all_outputs = all_outputs.sort_values("date")
                    x_all = all_outputs["date"]
                    x_test = test_outputs.sort_values("date")["date"]
                else:
                    all_outputs = all_outputs.reset_index(drop=True)
                    x_all = all_outputs.index
                    x_test = range(len(train_outputs), len(all_outputs))

                # Add actuals line (theme-aware color)
                fig.add_trace(
                    go.Scatter(
                        x=x_all,
                        y=all_outputs["actuals"],
                        mode="lines",
                        name="Actuals",
                        line=dict(color=colors["actual"], width=1.5),
                    )
                )

                # Add fitted line (train)
                fig.add_trace(
                    go.Scatter(
                        x=(
                            x_all[all_outputs["split"] == "train"]
                            if "date" in all_outputs.columns
                            else train_outputs.index
                        ),
                        y=train_outputs["fitted"],
                        mode="lines",
                        name="Fitted (Train)",
                        line=dict(color=colors["train"], width=2),
                    )
                )

                # Add fitted line (test)
                test_sorted = (
                    test_outputs.sort_values("date")
                    if "date" in test_outputs.columns
                    else test_outputs
                )
                fig.add_trace(
                    go.Scatter(
                        x=x_test,
                        y=test_sorted["fitted"],
                        mode="lines",
                        name="Fitted (Test)",
                        line=dict(color=colors["test"], width=2),
                    )
                )

                # Add prediction interval band
                if ".pred_upper" in test_sorted.columns and ".pred_lower" in test_sorted.columns:
                    # Upper bound (invisible)
                    fig.add_trace(
                        go.Scatter(
                            x=x_test,
                            y=test_sorted[".pred_upper"],
                            mode="lines",
                            line=dict(width=0),
                            showlegend=False,
                            hoverinfo="skip",
                        )
                    )

                    # Lower bound with fill
                    fig.add_trace(
                        go.Scatter(
                            x=x_test,
                            y=test_sorted[".pred_lower"],
                            mode="lines",
                            line=dict(width=0),
                            fill="tonexty",
                            fillcolor="rgba(100, 149, 237, 0.3)",
                            name=f"{int((1-alpha)*100)}% Prediction Interval",
                        )
                    )

                # Calculate coverage
                if ".pred_lower" in test_sorted.columns and ".pred_upper" in test_sorted.columns:
                    in_interval = (test_sorted["actuals"] >= test_sorted[".pred_lower"]) & (
                        test_sorted["actuals"] <= test_sorted[".pred_upper"]
                    )
                    coverage = in_interval.mean() * 100
                    coverage_text = f"Coverage: {coverage:.1f}%"
                else:
                    coverage_text = ""

                fig.update_layout(
                    title=f"Prediction Intervals - {display_model}",
                    xaxis_title="Date" if "date" in all_outputs.columns else "Observation",
                    yaxis_title="Value",
                    height=600,
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )

                fig = apply_theme(fig, theme)

                return html.Div(
                    [
                        html.P(
                            f"Prediction Intervals - {display_model}",
                            style={
                                "fontSize": "11px",
                                "color": "#2e7d32",
                                "fontWeight": "bold",
                                "marginBottom": "5px",
                            },
                        ),
                        html.Span(
                            f"{int((1-alpha)*100)}% Confidence | {coverage_text}",
                            style={
                                "fontSize": "9px",
                                "color": "#6c757d",
                                "marginBottom": "10px",
                                "display": "block",
                            },
                        ),
                        dcc.Graph(
                            id="compare-intervals-graph",
                            figure=fig,
                            config={"responsive": True},
                            style={"height": "600px"},
                        ),
                    ]
                )

            except Exception as e:
                logger.warning(f"Error in view content callback: {e}", exc_info=True)
                return html.Div(
                    [
                        html.I(
                            className="fas fa-exclamation-triangle",
                            style={"color": "#ff6b6b", "marginRight": "5px"},
                        ),
                        html.Span(
                            f"Error computing prediction intervals: {str(e)}",
                            style={"color": "#ff6b6b", "fontSize": "10px"},
                        ),
                    ],
                    style={"padding": "20px"},
                )

        return html.Div("Select a view type")

    # Collapse toggle for residual panel
    @app.callback(
        [
            Output("compare-residual-panel-collapse", "is_open"),
            Output("compare-residual-panel-collapse-btn", "children"),
        ],
        Input("compare-residual-panel-collapse-btn", "n_clicks"),
        State("compare-residual-panel-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_residual_panel_collapse(n_clicks, is_open):
        """Toggle residual panel visibility."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)

    # Dynamic scatterplot update callback
    @app.callback(
        Output("compare-scatter-graph", "figure", allow_duplicate=True),
        [
            Input("compare-scatter-x-visible", "value"),
            Input("compare-scatter-y-visible", "value"),
        ],
        [
            State("compare-summary-selected-model", "data"),
            State("theme-store", "data"),
        ],
        prevent_initial_call=True,
    )
    def update_scatter_plot(x_var, y_var, selected_model_data, theme):
        """Update scatterplot when variables change."""
        from py_visualize.dash.components.plots import create_scatterplot

        theme = theme or "emerald_dark"

        model_id = None
        if selected_model_data and selected_model_data.get("status") == "single":
            model_id = selected_model_data.get("model_id")

        if not model_id or not x_var or not y_var:
            raise PreventUpdate

        model_outputs = filter_data(outputs, model_unique=model_id)

        if model_outputs.empty:
            raise PreventUpdate

        # Debug logging
        logger.debug(f"[Scatterplot Update] x_var: {x_var}, y_var: {y_var}")
        logger.debug(f"[Scatterplot Update] model_outputs shape: {model_outputs.shape}")
        if "split" in model_outputs.columns:
            logger.debug(
                f"[Scatterplot Update] Splits before merge: {model_outputs['split'].value_counts().to_dict()}"
            )

        # Handle x variable from processed_data if needed
        if (
            x_var not in model_outputs.columns
            and not processed_data.empty
            and x_var in processed_data.columns
        ):
            if "date" in model_outputs.columns and "date" in processed_data.columns:
                merge_cols = ["date"]
                if "group" in model_outputs.columns and "group" in processed_data.columns:
                    merge_cols.append("group")
                proc_subset = processed_data[merge_cols + [x_var]].drop_duplicates()
                model_outputs = model_outputs.merge(proc_subset, on=merge_cols, how="left")

                # Debug: Check if merge resulted in NaN values
                logger.debug(f"[Scatterplot Update] After merge shape: {model_outputs.shape}")
                if x_var in model_outputs.columns:
                    nan_count = model_outputs[x_var].isna().sum()
                    logger.debug(
                        f"[Scatterplot Update] NaN values in {x_var}: {nan_count}/{len(model_outputs)}"
                    )
                    if "split" in model_outputs.columns and nan_count > 0:
                        nan_by_split = (
                            model_outputs[model_outputs[x_var].isna()]["split"]
                            .value_counts()
                            .to_dict()
                        )
                        logger.debug(f"[Scatterplot Update] NaN values by split: {nan_by_split}")

        fig = create_scatterplot(model_outputs, x_var, y_var, "split", theme=theme)
        return fig

    # Dynamic Actual vs Fitted plot with prediction intervals callback
    @app.callback(
        Output("compare-actualfitted-graph", "figure", allow_duplicate=True),
        Input("compare-actualfitted-show-intervals-visible", "value"),
        [
            State("compare-summary-selected-model", "data"),
            State("theme-store", "data"),
        ],
        prevent_initial_call=True,
    )
    def update_actualfitted_with_intervals(show_intervals, selected_model_data, theme):
        """Update Actual vs Fitted plot with prediction intervals when checkbox is toggled."""
        from py_visualize.dash.components.plots import create_actual_vs_fitted_plot
        import plotly.graph_objects as go

        theme = theme or "emerald_dark"
        model_id = None
        if selected_model_data and selected_model_data.get("status") == "single":
            model_id = selected_model_data.get("model_id")

        if not model_id:
            raise PreventUpdate

        model_outputs = filter_data(outputs, model_unique=model_id)

        if model_outputs.empty:
            raise PreventUpdate

        display_model = str(model_id)

        # Check if intervals should be shown
        show_interval_bands = show_intervals and "show" in show_intervals

        if not show_interval_bands:
            # Just return the standard plot without intervals
            fig = create_actual_vs_fitted_plot(model_outputs, display_model, theme=theme)
            return fig

        # Compute prediction intervals
        test_outputs = model_outputs[model_outputs["split"] == "test"].copy()
        train_outputs = model_outputs[model_outputs["split"] == "train"].copy()

        if test_outputs.empty:
            # No test data, return standard plot
            fig = create_actual_vs_fitted_plot(model_outputs, display_model, theme=theme)
            return fig

        # Try conformal prediction if workflow_results available
        alpha = 0.1  # 90% CI
        conf_method = "auto"

        if workflow_results is not None:
            try:
                fitted_model = retrieve_fitted_model(model_id)

                if fitted_model is not None and hasattr(fitted_model, "conformal_predict"):
                    # Get processed data for conformal prediction
                    model_processed = (
                        filter_data(processed_data, model_unique=model_id)
                        if not processed_data.empty
                        else None
                    )

                    if model_processed is not None and not model_processed.empty:
                        # Get test portion of processed data
                        if "date" in model_processed.columns and "date" in test_outputs.columns:
                            test_dates = set(test_outputs["date"].unique())
                            test_processed = model_processed[
                                model_processed["date"].isin(test_dates)
                            ].copy()
                        else:
                            test_processed = model_processed.tail(len(test_outputs)).copy()

                        if not test_processed.empty:
                            try:
                                conf_preds = fitted_model.conformal_predict(
                                    test_processed, alpha=alpha, method=conf_method
                                )

                                if (
                                    ".pred_lower" in conf_preds.columns
                                    and ".pred_upper" in conf_preds.columns
                                ):
                                    test_outputs = test_outputs.reset_index(drop=True)
                                    test_outputs[".pred_lower"] = conf_preds[".pred_lower"].values[
                                        : len(test_outputs)
                                    ]
                                    test_outputs[".pred_upper"] = conf_preds[".pred_upper"].values[
                                        : len(test_outputs)
                                    ]
                            except Exception as conf_err:
                                logger.warning(
                                    f"Conformal prediction failed: {conf_err}, using residual-based intervals"
                                )
            except Exception as e:
                logger.warning(f"Error retrieving model for intervals: {e}")

        # If conformal failed, create simple intervals from residuals
        if ".pred_lower" not in test_outputs.columns:
            train_residuals = train_outputs["residuals"].dropna()
            if len(train_residuals) > 10:
                resid_std = train_residuals.std()
                z_score = 1.645  # 90% CI
                test_outputs[".pred_lower"] = test_outputs["fitted"] - z_score * resid_std
                test_outputs[".pred_upper"] = test_outputs["fitted"] + z_score * resid_std

        # Create base plot
        fig = create_actual_vs_fitted_plot(model_outputs, display_model, theme=theme)

        # Add prediction interval bands if computed
        if ".pred_lower" in test_outputs.columns and ".pred_upper" in test_outputs.columns:
            test_sorted = (
                test_outputs.sort_values("date") if "date" in test_outputs.columns else test_outputs
            )

            if "date" in test_sorted.columns:
                x_test = test_sorted["date"]
            else:
                x_test = test_sorted.index

            # Add upper bound (invisible line)
            fig.add_trace(
                go.Scatter(
                    x=x_test,
                    y=test_sorted[".pred_upper"],
                    mode="lines",
                    line=dict(width=0),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )

            # Add lower bound with fill to upper
            fig.add_trace(
                go.Scatter(
                    x=x_test,
                    y=test_sorted[".pred_lower"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(100, 149, 237, 0.25)",  # Cornflower blue with transparency
                    name=f"{int((1-alpha)*100)}% Prediction Interval",
                )
            )

            # Calculate and add coverage annotation
            in_interval = (test_sorted["actuals"] >= test_sorted[".pred_lower"]) & (
                test_sorted["actuals"] <= test_sorted[".pred_upper"]
            )
            coverage = in_interval.mean() * 100

            fig.add_annotation(
                text=f"Coverage: {coverage:.1f}%",
                xref="paper",
                yref="paper",
                x=0.02,
                y=0.98,
                showarrow=False,
                font=dict(size=10, color="#94a3b8"),
                bgcolor="rgba(30, 41, 59, 0.8)",
                borderpad=4,
            )

        return fig

    # Dynamic partial residual plot update callback
    @app.callback(
        Output("compare-partial-graph", "figure", allow_duplicate=True),
        Input("compare-partial-variable-visible", "value"),
        [
            State("compare-summary-selected-model", "data"),
            State("theme-store", "data"),
        ],
        prevent_initial_call=True,
    )
    def update_partial_plot(variable, selected_model_data, theme):
        """Update partial residual plot when variable changes."""
        from py_visualize.dash.components.plots import create_partial_residual_plot

        theme = theme or "emerald_dark"
        model_id = None
        if selected_model_data and selected_model_data.get("status") == "single":
            model_id = selected_model_data.get("model_id")

        if not model_id or not variable or processed_data.empty:
            raise PreventUpdate

        model_outputs = filter_data(outputs, model_unique=model_id)
        model_coefs = filter_data(coefficients, model_unique=model_id)

        if model_outputs.empty:
            raise PreventUpdate

        # Debug logging
        logger.debug(f"[Partial Residual Update] variable: {variable}")
        logger.debug(f"[Partial Residual Update] model_outputs shape: {model_outputs.shape}")
        if "split" in model_outputs.columns:
            logger.debug(
                f"[Partial Residual Update] Splits in model_outputs: {model_outputs['split'].value_counts().to_dict()}"
            )

        partial_df = partial_residuals_from_frames(
            model_outputs, model_coefs, processed_data, variable
        )

        # Debug: Check partial_df
        logger.debug(
            f"[Partial Residual Update] partial_df shape: {partial_df.shape if not partial_df.empty else 'EMPTY'}"
        )
        if not partial_df.empty and "split" in partial_df.columns:
            logger.debug(
                f"[Partial Residual Update] Splits in partial_df: {partial_df['split'].value_counts().to_dict()}"
            )

        fig = create_partial_residual_plot(partial_df, variable, theme=theme)
        return fig

    # Dynamic SHAP temporal plot update callback
    @app.callback(
        Output("compare-shap-temporal-graph", "figure", allow_duplicate=True),
        Input("compare-shap-temporal-variable-visible", "value"),
        State("compare-summary-selected-model", "data"),
        prevent_initial_call=True,
    )
    def update_shap_temporal_plot(variable, selected_model_data):
        """Update SHAP temporal plot when variable changes."""
        if workflow_results is None:
            raise PreventUpdate

        model_id = None
        if selected_model_data and selected_model_data.get("status") == "single":
            model_id = selected_model_data.get("model_id")

        if not model_id or not variable:
            raise PreventUpdate

        try:
            fitted_model = retrieve_fitted_model(model_id)

            if fitted_model is None:
                raise PreventUpdate

            # Compute SHAP values - filter processed_data to match model's observations
            test_data = filter_data(processed_data, model_unique=model_id)

            # If filter didn't reduce data sufficiently (processed_data lacks model columns),
            # use outputs to filter by date AND group for this specific model
            if len(test_data) == len(processed_data) and len(test_data) > 0:
                model_outputs = filter_data(outputs, model_unique=model_id)

                # Parse model_id to extract group (format: wflow_id | group | model)
                parts = str(model_id).split(" | ")
                model_group = None
                if len(parts) >= 3:
                    model_group = parts[1]  # Middle part is group
                elif len(parts) == 2 and "group" in model_outputs.columns:
                    unique_groups = model_outputs["group"].unique()
                    if len(unique_groups) == 1:
                        model_group = unique_groups[0]

                # Filter by group first if available
                if model_group and "group" in processed_data.columns:
                    test_data = processed_data[processed_data["group"] == model_group].copy()

                # Then filter by dates if still needed
                if "date" in model_outputs.columns and "date" in test_data.columns:
                    model_dates = pd.to_datetime(model_outputs["date"]).unique()
                    test_data = test_data[
                        pd.to_datetime(test_data["date"]).isin(model_dates)
                    ].copy()

            if test_data.empty:
                raise PreventUpdate

            # Clean data: convert stringified arrays/values to proper floats
            test_data_clean = test_data.copy()

            def clean_value(val):
                if pd.isna(val):
                    return np.nan
                if isinstance(val, (int, float)):
                    return float(val)
                if isinstance(val, str):
                    cleaned = val.strip("[]").strip()
                    try:
                        return float(cleaned)
                    except (ValueError, TypeError):
                        return np.nan
                return val

            for col in test_data_clean.columns:
                if test_data_clean[col].dtype == "object":
                    sample_vals = test_data_clean[col].dropna().head(5).tolist()
                    if sample_vals and all(
                        isinstance(v, str)
                        and (
                            v.replace(".", "")
                            .replace("-", "")
                            .replace("E", "")
                            .replace("e", "")
                            .replace("[", "")
                            .replace("]", "")
                            .isdigit()
                            or v.startswith("[")
                        )
                        for v in sample_vals
                        if v
                    ):
                        test_data_clean[col] = test_data_clean[col].apply(clean_value)

            shap_df = fitted_model.explain(test_data_clean)

            # Create Plotly-based SHAP temporal plot
            import plotly.express as px
            from py_visualize.dash.components.plots import apply_theme

            # Filter for the selected variable
            if variable:
                plot_data = shap_df[shap_df["variable"] == variable]
            else:
                plot_data = shap_df.copy()

            if plot_data.empty:
                raise PreventUpdate

            # Sort by observation_id (proxy for time order)
            plot_data = plot_data.sort_values("observation_id")

            # Create line plot
            fig = px.line(
                plot_data,
                x="observation_id",
                y="shap_value",
                title=f"SHAP Values Over Time: {variable}",
                labels={"observation_id": "Observation", "shap_value": "SHAP Value"},
            )
            fig.update_layout(height=600)
            fig = apply_theme(fig)

            return fig

        except Exception as e:
            logger.warning(f"Error updating SHAP temporal plot: {e}")
            raise PreventUpdate

    # Dynamic PDP plot update callback
    @app.callback(
        Output("compare-pdp-graph", "figure", allow_duplicate=True),
        Input("compare-pdp-variable-visible", "value"),
        State("compare-summary-selected-model", "data"),
        prevent_initial_call=True,
    )
    def update_pdp_plot(variable, selected_model_data):
        """Update PDP plot when variable changes."""
        if workflow_results is None:
            raise PreventUpdate

        model_id = None
        if selected_model_data and selected_model_data.get("status") == "single":
            model_id = selected_model_data.get("model_id")

        if not model_id or not variable:
            raise PreventUpdate

        try:
            fitted_model = retrieve_fitted_model(model_id)

            if fitted_model is None:
                raise PreventUpdate

            # Get training data for PDP
            test_data = filter_data(processed_data, model_unique=model_id)
            if test_data.empty:
                raise PreventUpdate

            if not HAS_STORY:
                raise PreventUpdate

            from py_visualize.dash.components.plots import apply_theme

            # Determine target column from workflow/model
            target_col = None
            if hasattr(fitted_model, "workflow") and hasattr(fitted_model.workflow, "_formula"):
                formula = fitted_model.workflow._formula
                if formula and "~" in formula:
                    target_col = formula.split("~")[0].strip()
            if not target_col:
                for col in ["actuals", "y", "target", "outcome"]:
                    if col in test_data.columns:
                        target_col = col
                        break
            if not target_col:
                numeric_cols = test_data.select_dtypes(include=["number"]).columns
                target_col = numeric_cols[0] if len(numeric_cols) > 0 else "actuals"

            # Prepare data for PDP: drop datetime and metadata columns that aren't model features
            pdp_data = test_data.head(100).copy()
            datetime_cols = pdp_data.select_dtypes(include=["datetime64"]).columns.tolist()
            metadata_cols = [
                "split",
                "model",
                "wflow_id",
                "group",
                "model_group_name",
                "model_unique",
                "date",
                "country",
                "actuals",
                "fitted",
                "forecast",
                "residuals",
            ]
            cols_to_drop = [
                c
                for c in datetime_cols + metadata_cols
                if c in pdp_data.columns and c != target_col
            ]
            pdp_data = pdp_data.drop(columns=cols_to_drop, errors="ignore")

            story = ModelStory(fitted_model, pdp_data, target_col=target_col)
            relationships = story.analyze_relationships()

            if variable not in relationships:
                raise PreventUpdate

            fig = plot_single_relationship(
                relationships[variable],
                feature_name=variable,
                title=f"{variable} → Prediction Relationship",
                height=600,
            )
            fig = apply_theme(fig)

            return fig

        except Exception as e:
            logger.warning(f"Error updating PDP plot: {e}")
            raise PreventUpdate


def _register_metric_slicer_callbacks(
    app, outputs, coefficients, stats, processed_data, cv_results
):
    """Register metric slicer (Power BI style range filter) callbacks."""

    # =========================================================================
    # Metric Slicer Callbacks - Power BI style range filters
    # =========================================================================

    @app.callback(
        [
            Output("compare-model-metrics-store", "data"),
            Output("compare-slicer-bounds-store", "data"),
        ],
        [
            Input("compare-wflow-filter", "value"),
            Input("compare-model-group-filter", "value"),
            Input("compare-group-filter", "value"),
            Input("compare-model-filter", "value"),
            Input("compare-model-type-filter", "value"),
            Input("grouped-analysis-store", "data"),  # Grouped analysis mode
        ],
        prevent_initial_call=False,  # Run on initial load to populate metrics
    )
    def calculate_filtered_metrics(
        wflow_filter,
        model_group_filter,
        group_filter,
        model_filter,
        model_type_filter,
        grouped_analysis=False,
    ):
        """Calculate metrics for filtered models (used by dynamic metric selector)."""
        logger.debug("[calculate_filtered_metrics] Starting...")
        logger.debug(f"[calculate_filtered_metrics] grouped_analysis={grouped_analysis}")
        logger.debug(
            f"[calculate_filtered_metrics] outputs shape: {outputs.shape if not outputs.empty else 'empty'}"
        )
        logger.debug(
            f"[calculate_filtered_metrics] outputs columns: {list(outputs.columns) if not outputs.empty else []}"
        )

        # When grouped analysis is enabled, use aggregated data
        if grouped_analysis:
            filtered_outputs = aggregate_outputs_by_workflow(outputs, agg_method="sum")
            filtered_stats = aggregate_stats_by_workflow(stats, agg_method="mean")
            filtered_coefficients = aggregate_coefficients_by_workflow(
                coefficients, agg_method="mean"
            )
            logger.debug(
                f"[calculate_filtered_metrics] After aggregation: filtered_outputs shape: {filtered_outputs.shape if not filtered_outputs.empty else 'empty'}"
            )
        else:
            # Filter data based on top-level filters
            filtered_outputs = outputs.copy()
            filtered_stats = stats.copy()
            filtered_coefficients = coefficients.copy()
        filtered_cv = cv_results.copy() if cv_results is not None else None

        # Apply wflow_id filter (multi-select: filter if list is non-empty)
        if wflow_filter and len(wflow_filter) > 0:
            if "wflow_id" in filtered_outputs.columns:
                filtered_outputs = filtered_outputs[filtered_outputs["wflow_id"].isin(wflow_filter)]
            if "wflow_id" in filtered_stats.columns:
                filtered_stats = filtered_stats[filtered_stats["wflow_id"].isin(wflow_filter)]
            if "wflow_id" in filtered_coefficients.columns:
                filtered_coefficients = filtered_coefficients[
                    filtered_coefficients["wflow_id"].isin(wflow_filter)
                ]
            if filtered_cv is not None and "wflow_id" in filtered_cv.columns:
                filtered_cv = filtered_cv[filtered_cv["wflow_id"].isin(wflow_filter)]

        # Apply model_group filter (multi-select)
        if model_group_filter and len(model_group_filter) > 0:
            if "model_group_name" in filtered_outputs.columns:
                filtered_outputs = filtered_outputs[
                    filtered_outputs["model_group_name"].isin(model_group_filter)
                ]
            if "model_group_name" in filtered_stats.columns:
                filtered_stats = filtered_stats[
                    filtered_stats["model_group_name"].isin(model_group_filter)
                ]
            if "model_group_name" in filtered_coefficients.columns:
                filtered_coefficients = filtered_coefficients[
                    filtered_coefficients["model_group_name"].isin(model_group_filter)
                ]

        # Apply group filter (multi-select) - skip when grouped analysis is enabled
        if group_filter and len(group_filter) > 0 and not grouped_analysis:
            if "group" in filtered_outputs.columns:
                filtered_outputs = filtered_outputs[filtered_outputs["group"].isin(group_filter)]
            if "group" in filtered_stats.columns:
                filtered_stats = filtered_stats[filtered_stats["group"].isin(group_filter)]
            if "group" in filtered_coefficients.columns:
                filtered_coefficients = filtered_coefficients[
                    filtered_coefficients["group"].isin(group_filter)
                ]
            if filtered_cv is not None and "group" in filtered_cv.columns:
                filtered_cv = filtered_cv[filtered_cv["group"].isin(group_filter)]

        # Apply model type filter (multi-select)
        if model_type_filter and len(model_type_filter) > 0:
            if "model" in filtered_outputs.columns:
                filtered_outputs = filtered_outputs[
                    filtered_outputs["model"].isin(model_type_filter)
                ]
            if "model" in filtered_stats.columns:
                filtered_stats = filtered_stats[filtered_stats["model"].isin(model_type_filter)]
            if "model" in filtered_coefficients.columns:
                filtered_coefficients = filtered_coefficients[
                    filtered_coefficients["model"].isin(model_type_filter)
                ]
            if filtered_cv is not None and "model" in filtered_cv.columns:
                filtered_cv = filtered_cv[filtered_cv["model"].isin(model_type_filter)]

        # Calculate model metrics for filtered models
        model_metrics_df = calculate_model_metrics(
            filtered_outputs, filtered_stats, filtered_coefficients, filtered_cv
        )

        if model_metrics_df.empty:
            return {}, {}

        # Store metrics as dict for later filtering
        metrics_data = model_metrics_df.to_dict("records")

        # Determine available metrics: start with default, add CV metrics if available
        metrics_to_show = list(DEFAULT_SLICER_METRICS)

        # Add CV metrics if CV results are available and metrics exist
        if filtered_cv is not None and not filtered_cv.empty:
            metrics_to_show.extend(CV_SLICER_METRICS)

        # Filter to only metrics that actually exist in the data
        available_metrics = [m for m in metrics_to_show if m in model_metrics_df.columns]

        # Calculate bounds for all available metrics (for reset functionality)
        slicer_bounds = {}
        for metric in available_metrics:
            if metric in model_metrics_df.columns:
                values = model_metrics_df[metric].dropna()
                if len(values) > 0:
                    min_val = float(values.min())
                    max_val = float(values.max())
                    # Handle edge case where min == max
                    if min_val == max_val:
                        epsilon = abs(min_val) * 0.01 if min_val != 0 else 0.01
                        min_val = min_val - epsilon
                        max_val = max_val + epsilon
                    slicer_bounds[metric] = {
                        "min": min_val,
                        "max": max_val,
                        "current_min": min_val,
                        "current_max": max_val,
                    }

        return metrics_data, slicer_bounds

    # NOTE: Legacy per-metric callback loop removed (was creating 120+ callbacks)
    # The new dynamic slicers use pattern-matching callbacks in the section above
    # (collect_metric_filter_values, sync_slider_to_inputs, sync_inputs_to_slider)

    # Callback to filter model table based on dynamic metric slicers
    @app.callback(
        [
            Output("compare-model-table", "data", allow_duplicate=True),
            Output("compare-model-table", "tooltip_data", allow_duplicate=True),
        ],
        Input("compare-metric-filter-values-store", "data"),
        [
            State("compare-model-metrics-store", "data"),
            State("compare-base-model-table-store", "data"),
        ],
        prevent_initial_call=True,
    )
    def filter_models_by_metric_sliders(metric_filters, metrics_data, base_table_data):
        """Filter model table based on dynamic metric slicer selections."""
        if not metrics_data or not base_table_data:
            raise PreventUpdate

        if not metric_filters:
            raise PreventUpdate

        # Build slicer filters dict from Store
        slicer_filters = {}
        for metric_id, value_range in metric_filters.items():
            if value_range is not None and len(value_range) == 2:
                slicer_filters[metric_id] = {
                    "min": value_range[0],
                    "max": value_range[1],
                }

        if not slicer_filters:
            raise PreventUpdate

        # Filter model IDs based on metrics
        metrics_df = pd.DataFrame(metrics_data)
        filtered_model_ids = filter_models_by_slicers(metrics_df, slicer_filters)

        # Filter base table data to only include matching models
        filtered_table_data = [
            row for row in base_table_data if row.get("model_id") in filtered_model_ids
        ]

        # Create tooltip data for model_id and formula columns (show full text on hover)
        tooltip_data = [
            {
                "model_id": {"value": str(row.get("model_id", "")), "type": "text"},
                "formula": (
                    {"value": str(row.get("formula", "")), "type": "text"}
                    if row.get("formula")
                    else {"value": "", "type": "text"}
                ),
            }
            for row in filtered_table_data
        ]

        return filtered_table_data, tooltip_data

    # Reset all metric slicers callback - clears filter values and triggers rebuild
    @app.callback(
        [
            Output("compare-metric-filter-values-store", "data", allow_duplicate=True),
            Output("metric-filter-selector", "value", allow_duplicate=True),
        ],
        Input("compare-slicer-reset-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def reset_all_metric_slicers(n_clicks):
        """Reset all metric slicers by clearing filter values and selection."""
        if not n_clicks:
            raise PreventUpdate

        # Return empty dict for filter values and empty list for selection
        # This will clear all slicers and show none selected
        return {}, []


def _register_variable_filter_callbacks(app, outputs, coefficients, stats):
    """Register variable filter callbacks for filtering models by formula variables."""

    # =========================================================================
    # Variable Filter Callbacks - Filter models by formula variables
    # =========================================================================

    @app.callback(
        Output("compare-variable-index-store", "data"),
        [
            Input("compare-all-model-data", "data"),
        ],
        prevent_initial_call=False,
    )
    def build_variable_index_callback(all_model_data: List[Dict]) -> Dict:
        """
        Build variable index from ALL model data (unfiltered).

        Important: We build from ALL models, not filtered models, so that
        variable filter options remain stable and don't disappear when
        you apply a filter.

        Extracts variables from coefficients for all models and creates
        bidirectional mapping for efficient filtering.
        """
        if not all_model_data:
            return {}

        # Convert to DataFrame for easier processing
        model_df = pd.DataFrame(all_model_data)

        # Extract model_ids
        if "model_id" not in model_df.columns:
            return {}

        model_ids = model_df["model_id"].unique().tolist()

        # Build variable index using stats and coefficients DataFrames
        # Create copies and add model_unique column for proper filtering
        filtered_stats = stats.copy()
        filtered_coefficients = coefficients.copy()

        # Create model_unique column in stats if it doesn't exist
        if "model_unique" not in filtered_stats.columns:
            if (
                "wflow_id" in filtered_stats.columns
                and "group" in filtered_stats.columns
                and "model" in filtered_stats.columns
            ):
                # Full format: wflow_id | group | model
                filtered_stats["model_unique"] = (
                    filtered_stats["wflow_id"].astype(str)
                    + " | "
                    + filtered_stats["group"].astype(str)
                    + " | "
                    + filtered_stats["model"].astype(str)
                )
            elif "wflow_id" in filtered_stats.columns and "model" in filtered_stats.columns:
                # Fallback format: wflow_id | model
                filtered_stats["model_unique"] = (
                    filtered_stats["wflow_id"].astype(str)
                    + " | "
                    + filtered_stats["model"].astype(str)
                )
            elif "model" in filtered_stats.columns:
                # Last resort: just use model name
                filtered_stats["model_unique"] = filtered_stats["model"].astype(str)

        # Create model_unique column in coefficients if it doesn't exist
        if "model_unique" not in filtered_coefficients.columns:
            if (
                "wflow_id" in filtered_coefficients.columns
                and "group" in filtered_coefficients.columns
                and "model" in filtered_coefficients.columns
            ):
                # Full format: wflow_id | group | model
                filtered_coefficients["model_unique"] = (
                    filtered_coefficients["wflow_id"].astype(str)
                    + " | "
                    + filtered_coefficients["group"].astype(str)
                    + " | "
                    + filtered_coefficients["model"].astype(str)
                )
            elif (
                "wflow_id" in filtered_coefficients.columns
                and "model" in filtered_coefficients.columns
            ):
                # Fallback format: wflow_id | model
                filtered_coefficients["model_unique"] = (
                    filtered_coefficients["wflow_id"].astype(str)
                    + " | "
                    + filtered_coefficients["model"].astype(str)
                )
            elif "model" in filtered_coefficients.columns:
                # Last resort: just use model name
                filtered_coefficients["model_unique"] = filtered_coefficients["model"].astype(str)

        # Now filter by model_ids
        filtered_stats = filtered_stats[filtered_stats["model_unique"].isin(model_ids)]
        filtered_coefficients = filtered_coefficients[
            filtered_coefficients["model_unique"].isin(model_ids)
        ]

        # Build variable index
        variable_index = build_variable_index(filtered_stats, filtered_coefficients)

        return variable_index

    @app.callback(
        Output("compare-variable-filter-container", "children"),
        [
            Input("compare-variable-index-store", "data"),
        ],
        prevent_initial_call=False,
    )
    def populate_variable_filter_panel_callback(variable_index: Dict) -> html.Div:
        """
        Populate variable filter panel with options based on variable index.

        Shows loading placeholder if index is empty, otherwise creates
        the filter panel with all available variables.
        """
        if not variable_index or not variable_index.get("variable_counts"):
            return create_variable_filter_empty_state(prefix="compare-")

        variables_by_model = variable_index.get("variables_by_model", {})
        variable_counts = variable_index.get("variable_counts", {})

        if not variable_counts:
            return create_variable_filter_empty_state(prefix="compare-")

        return create_variable_filter_panel(
            variables_by_model=variables_by_model,
            variable_counts=variable_counts,
            prefix="compare-",
        )

    @app.callback(
        Output("compare-variable-filter-selections-store", "data"),
        [
            Input("compare-variable-include", "value"),
            Input("compare-variable-exclude", "value"),
            Input("compare-variable-include-logic", "value"),
            Input("compare-variable-include-contains", "value"),
            Input("compare-variable-exclude-contains", "value"),
        ],
        prevent_initial_call=True,
    )
    def update_variable_filter_selections_callback(
        include_vars: List[str],
        exclude_vars: List[str],
        include_logic: str,
        include_contains: str,
        exclude_contains: str,
    ) -> Dict:
        """
        Update variable filter selections store when user changes filters.
        Includes both exact variable selection and contains pattern matching.
        """
        return {
            "include_vars": include_vars or [],
            "exclude_vars": exclude_vars or [],
            "include_logic": include_logic or "ANY",
            "include_contains": include_contains or "",
            "exclude_contains": exclude_contains or "",
        }

    # Callback to handle clear buttons for variable filters
    @app.callback(
        [
            Output("compare-variable-include", "value", allow_duplicate=True),
            Output("compare-variable-exclude", "value", allow_duplicate=True),
        ],
        [
            Input("compare-variable-include-clear", "n_clicks"),
            Input("compare-variable-exclude-clear", "n_clicks"),
        ],
        prevent_initial_call=True,
    )
    def clear_variable_filters_callback(n_include_clear, n_exclude_clear):
        """Clear include or exclude variable filters when clear buttons clicked."""
        if not ctx.triggered:
            return no_update, no_update

        trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]

        if trigger_id == "compare-variable-include-clear":
            return [], no_update
        elif trigger_id == "compare-variable-exclude-clear":
            return no_update, []

        return no_update, no_update

    @app.callback(
        Output("compare-variable-filter-count", "children"),
        [
            Input("compare-base-model-table-store", "data"),
        ],
        prevent_initial_call=False,
    )
    def update_variable_filter_count_callback(
        base_model_data: List[Dict],
    ) -> str:
        """
        Update the count of models matching current filters.

        Note: base_model_data is already filtered by filter_model_table,
        which includes variable filters, so we just count it directly.
        """
        if not base_model_data:
            return "–"

        return str(len(base_model_data))

    @app.callback(
        [
            Output("compare-variable-filter-collapse", "is_open"),
            Output("compare-variable-filter-collapse-btn", "children"),
        ],
        Input("compare-variable-filter-collapse-btn", "n_clicks"),
        State("compare-variable-filter-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_variable_filter_collapse(n_clicks, is_open):
        """Toggle variable filter panel collapse state."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)

    @app.callback(
        [
            Output("compare-model-table-collapse", "is_open"),
            Output("compare-model-table-collapse-btn", "children"),
        ],
        Input("compare-model-table-collapse-btn", "n_clicks"),
        State("compare-model-table-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_model_table_collapse(n_clicks, is_open):
        """Toggle model table panel collapse state."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)


def _register_comparison_panel_callbacks(
    app, outputs, coefficients, stats, processed_data, cv_results
):
    """Register quick compare, focus mode, and saved views/presets callbacks."""

    # =========================================================================
    # Quick Compare Panel Callbacks
    # =========================================================================

    @app.callback(
        Output("compare-quick-compare-content", "children"),
        [
            Input("compare-summary-datatable", "selected_rows"),
            Input("compare-summary-datatable", "data"),
            Input("theme-store", "data"),
        ],
        prevent_initial_call=False,
    )
    def update_quick_compare(selected_rows, table_data, theme="emerald_dark"):
        """Update Quick Compare panel with side-by-side comparison of 2-3 models."""
        if not selected_rows or not table_data:
            return html.Div(
                [
                    html.I(
                        className="fas fa-balance-scale",
                        style={"fontSize": "24px", "color": "#6c757d"},
                    ),
                    html.P(
                        "Select 2-3 models from Summary Statistics to compare side-by-side",
                        style={"color": "#6c757d", "fontSize": "11px", "marginTop": "10px"},
                    ),
                ],
                style={"textAlign": "center", "padding": "20px"},
            )

        if len(selected_rows) < 2:
            return html.Div(
                [
                    html.I(
                        className="fas fa-balance-scale",
                        style={"fontSize": "24px", "color": "#6c757d"},
                    ),
                    html.P(
                        "Select at least 2 models to compare (1 selected)",
                        style={"color": "#6c757d", "fontSize": "11px", "marginTop": "10px"},
                    ),
                ],
                style={"textAlign": "center", "padding": "20px"},
            )

        if len(selected_rows) > 5:
            return html.Div(
                [
                    html.I(
                        className="fas fa-exclamation-triangle",
                        style={"fontSize": "24px", "color": "#ffc107"},
                    ),
                    html.P(
                        f"Too many models selected ({len(selected_rows)}). Select 2-5 models for detailed comparison.",
                        style={"color": "#6c757d", "fontSize": "11px", "marginTop": "10px"},
                    ),
                ],
                style={"textAlign": "center", "padding": "20px"},
            )

        # Get selected model data
        selected_models = [table_data[i] for i in selected_rows if i < len(table_data)]

        # Theme-aware colors
        winner_cell_bg = (
            "#065f46" if theme == "emerald_dark" else "#d4edda"
        )  # emerald-900 for dark, light green for light
        non_winner_cell_bg = (
            "#1e293b" if theme == "emerald_dark" else "#f8f9fa"
        )  # slate-800 for dark, light gray for light
        winner_summary_bg = (
            "#059669" if theme == "emerald_dark" else "#28a745"
        )  # emerald-600 for dark, bootstrap green for light
        winner_text_color = "#ffffff"  # White for both themes
        non_winner_text_color = (
            "#e2e8f0" if theme == "emerald_dark" else "#212529"
        )  # slate-200 for dark, dark gray for light

        # Metrics to compare (higher is better for rsq, mda)
        metrics_config = [
            {"id": "rmse_train", "name": "RMSE (Train)", "lower_better": True},
            {"id": "rmse_test", "name": "RMSE (Test)", "lower_better": True},
            {"id": "mae_train", "name": "MAE (Train)", "lower_better": True},
            {"id": "mae_test", "name": "MAE (Test)", "lower_better": True},
            {"id": "smape_train", "name": "SMAPE (Train)", "lower_better": True},
            {"id": "smape_test", "name": "SMAPE (Test)", "lower_better": True},
            {"id": "r_squared_train", "name": "R² (Train)", "lower_better": False},
            {"id": "r_squared_test", "name": "R² (Test)", "lower_better": False},
            {"id": "mda_train", "name": "MDA (Train)", "lower_better": False},
            {"id": "mda_test", "name": "MDA (Test)", "lower_better": False},
            {"id": "max_p_value", "name": "Max P-Value", "lower_better": True},
            {
                "id": "durbin_watson",
                "name": "Durbin-Watson",
                "lower_better": None,
            },  # Special: closest to 2
        ]

        # Build comparison table - use full model_id for unique identification
        model_names = []
        model_ids = []  # Keep full IDs for reference
        for m in selected_models:
            model_id = m.get("model_id", "")
            model_ids.append(model_id)
            # Truncate full model_id for display but keep it unique
            display_name = str(model_id)[:40] if model_id else "Unknown"
            if len(str(model_id)) > 40:
                display_name += "..."
            model_names.append(display_name)

        # Header row
        header_cells = [html.Th("Metric", style={"fontSize": "10px", "width": "120px"})]
        for i, name in enumerate(model_names):
            header_cells.append(
                html.Th(
                    name,
                    style={
                        "fontSize": "10px",
                        "textAlign": "center",
                        "backgroundColor": MODEL_COLORS[i % len(MODEL_COLORS)],
                        "color": "white",
                    },
                )
            )
        header = html.Thead(html.Tr(header_cells))

        # Data rows
        body_rows = []
        win_counts = [0] * len(selected_models)

        for metric in metrics_config:
            metric_id = metric["id"]
            metric_name = metric["name"]
            lower_better = metric["lower_better"]

            cells = [html.Td(metric_name, style={"fontSize": "10px", "fontWeight": "bold"})]

            # Get values for this metric
            values = []
            for m in selected_models:
                val = m.get(metric_id)
                if val is not None and not (isinstance(val, float) and np.isnan(val)):
                    values.append(float(val))
                else:
                    values.append(None)

            # Find winner
            winner_idx = None
            valid_values = [(i, v) for i, v in enumerate(values) if v is not None]

            if len(valid_values) >= 2:
                if lower_better is True:
                    # Lower is better
                    winner_idx = min(valid_values, key=lambda x: x[1])[0]
                elif lower_better is False:
                    # Higher is better
                    winner_idx = max(valid_values, key=lambda x: x[1])[0]
                elif lower_better is None and metric_id == "durbin_watson":
                    # Closest to 2 is best
                    winner_idx = min(valid_values, key=lambda x: abs(x[1] - 2))[0]

                if winner_idx is not None:
                    win_counts[winner_idx] += 1

            # Build cells
            for i, val in enumerate(values):
                if val is None:
                    cells.append(
                        html.Td(
                            "-", style={"fontSize": "10px", "textAlign": "center", "color": "#999"}
                        )
                    )
                else:
                    is_winner = i == winner_idx
                    cell_style = {
                        "fontSize": "10px",
                        "textAlign": "center",
                        "fontWeight": "bold" if is_winner else "normal",
                    }
                    if is_winner:
                        cell_style["backgroundColor"] = winner_cell_bg

                    cell_content = f"{val:.4f}"
                    if is_winner:
                        cell_content = html.Span(
                            [
                                html.I(
                                    className="fas fa-trophy",
                                    style={
                                        "color": "#28a745",
                                        "marginRight": "4px",
                                        "fontSize": "8px",
                                    },
                                ),
                                cell_content,
                            ]
                        )

                    cells.append(html.Td(cell_content, style=cell_style))

            body_rows.append(html.Tr(cells))

        body = html.Tbody(body_rows)

        # Summary row showing total wins
        summary_cells = [html.Td(html.Strong("Total Wins"), style={"fontSize": "10px"})]
        max_wins = max(win_counts)
        for i, wins in enumerate(win_counts):
            is_overall_winner = wins == max_wins and max_wins > 0
            summary_cells.append(
                html.Td(
                    html.Strong(str(wins)) if is_overall_winner else str(wins),
                    style={
                        "fontSize": "10px",
                        "textAlign": "center",
                        "backgroundColor": (
                            winner_summary_bg if is_overall_winner else non_winner_cell_bg
                        ),
                        "color": winner_text_color if is_overall_winner else non_winner_text_color,
                    },
                )
            )
        summary_row = html.Tr(summary_cells, style={"borderTop": "2px solid #dee2e6"})
        body_with_summary = html.Tbody(body_rows + [summary_row])

        table = dbc.Table(
            [header, body_with_summary],
            bordered=True,
            hover=True,
            responsive=True,
            size="sm",
            style={"marginBottom": "0"},
        )

        # Overall winner announcement
        if max_wins > 0:
            winner_names = [model_names[i] for i, w in enumerate(win_counts) if w == max_wins]
            if len(winner_names) == 1:
                winner_text = f"Overall Winner: {winner_names[0]} ({max_wins} metrics)"
            else:
                winner_text = f"Tied: {', '.join(winner_names)} ({max_wins} metrics each)"

            winner_badge = dbc.Alert(
                [
                    html.I(className="fas fa-crown", style={"marginRight": "8px"}),
                    winner_text,
                ],
                color="success",
                style={"marginBottom": "10px", "padding": "8px 12px", "fontSize": "11px"},
            )
        else:
            winner_badge = None

        return html.Div(
            [
                winner_badge,
                table,
            ]
            if winner_badge
            else [table]
        )

    # Collapse toggle for Quick Compare panel
    @app.callback(
        [
            Output("compare-quick-compare-collapse", "is_open"),
            Output("compare-quick-compare-collapse-btn", "children"),
        ],
        Input("compare-quick-compare-collapse-btn", "n_clicks"),
        State("compare-quick-compare-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_quick_compare_collapse(n_clicks, is_open):
        """Toggle quick compare panel visibility."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)

    @app.callback(
        [
            Output("compare-metric-slicers-collapse", "is_open"),
            Output("compare-metric-slicers-collapse-btn", "children"),
        ],
        Input("compare-metric-slicers-collapse-btn", "n_clicks"),
        State("compare-metric-slicers-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_metric_slicers_collapse(n_clicks, is_open):
        """Toggle metric slicers panel visibility."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)

    # Residuals plot collapse toggle
    @app.callback(
        [
            Output("compare-residuals-collapse", "is_open"),
            Output("compare-residuals-collapse-btn", "children"),
        ],
        Input("compare-residuals-collapse-btn", "n_clicks"),
        State("compare-residuals-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_residuals_collapse(n_clicks, is_open):
        """Toggle residuals plot visibility."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)

    # =========================================================================
    # Focus Mode Modal Callbacks
    # =========================================================================

    @app.callback(
        [
            Output("compare-focus-modal", "is_open"),
            Output("compare-focus-plot", "figure"),
            Output("compare-focus-modal-title", "children"),
        ],
        [
            Input("compare-plot-focus-ts", "n_clicks"),
            Input("compare-plot-focus-resid", "n_clicks"),
            Input("compare-focus-modal-close", "n_clicks"),
        ],
        [
            State("compare-time-series-plot", "figure"),
            State("compare-residuals-plot", "figure"),
            State("compare-focus-modal", "is_open"),
        ],
        prevent_initial_call=True,
    )
    def toggle_focus_modal(ts_clicks, resid_clicks, close_clicks, ts_fig, resid_fig, is_open):
        """Toggle focus modal and display the appropriate plot."""
        triggered_id = ctx.triggered_id

        if triggered_id == "compare-focus-modal-close":
            # Close the modal
            return False, no_update, no_update

        elif triggered_id == "compare-plot-focus-ts":
            # Show time series plot in focus mode
            if ts_fig:
                # Update the figure layout for larger display
                if isinstance(ts_fig, dict) and "layout" in ts_fig:
                    ts_fig["layout"]["height"] = None  # Let it fill the container
                return True, ts_fig, "Model Comparison - Focus View"
            return no_update, no_update, no_update

        elif triggered_id == "compare-plot-focus-resid":
            # Show residuals plot in focus mode
            if resid_fig:
                # Update the figure layout for larger display
                if isinstance(resid_fig, dict) and "layout" in resid_fig:
                    resid_fig["layout"]["height"] = None  # Let it fill the container
                return True, resid_fig, "Residuals - Focus View"
            return no_update, no_update, no_update

        raise PreventUpdate

    # =========================================================================
    # Saved Views and Presets Callbacks
    # =========================================================================

    @app.callback(
        [
            Output("compare-summary-datatable", "selected_rows", allow_duplicate=True),
            Output("compare-preset-status", "children"),
        ],
        Input("compare-apply-preset-btn", "n_clicks"),
        [
            State("compare-preset-selector", "value"),
            State("compare-model-metrics-store", "data"),
            State("compare-summary-datatable", "data"),
        ],
        prevent_initial_call=True,
    )
    def apply_preset(n_clicks, preset_value, metrics_data, table_data):
        """Apply a built-in preset to select models."""
        if not n_clicks or not preset_value or not metrics_data or not table_data:
            raise PreventUpdate

        metrics_df = pd.DataFrame(metrics_data)
        if metrics_df.empty:
            return no_update, "No metrics data available"

        selected_model_ids = []

        if preset_value == "top5_test_smape":
            if "test_smape" in metrics_df.columns:
                metrics_df = metrics_df.sort_values("test_smape", ascending=True)
                selected_model_ids = metrics_df.head(5)["model_id"].tolist()

        elif preset_value in ("top5_test_r_squared", "top5_test_rsq"):
            r2_col = first_present_column(metrics_df.columns, ("test_r_squared", "test_rsq"))
            if r2_col is not None:
                metrics_df = metrics_df.sort_values(r2_col, ascending=False)
                selected_model_ids = metrics_df.head(5)["model_id"].tolist()

        elif preset_value == "top10_test_smape":
            if "test_smape" in metrics_df.columns:
                metrics_df = metrics_df.sort_values("test_smape", ascending=True)
                selected_model_ids = metrics_df.head(10)["model_id"].tolist()

        elif preset_value == "best_dw":
            if "durbin_watson" in metrics_df.columns:
                metrics_df["_dw_dist"] = abs(metrics_df["durbin_watson"] - 2)
                metrics_df = metrics_df.sort_values("_dw_dist", ascending=True)
                selected_model_ids = metrics_df.head(5)["model_id"].tolist()

        elif preset_value == "low_pvalue":
            if "max_p_value" in metrics_df.columns:
                metrics_df = metrics_df[metrics_df["max_p_value"] < 0.05]
                metrics_df = metrics_df.sort_values("max_p_value", ascending=True)
                selected_model_ids = metrics_df.head(10)["model_id"].tolist()

        if not selected_model_ids:
            return no_update, "No models match this preset criteria"

        # Find indices in table_data
        selected_indices = []
        for idx, row in enumerate(table_data):
            if row.get("model_id") in selected_model_ids:
                selected_indices.append(idx)

        status_msg = f"Applied preset: {len(selected_indices)} models selected"
        return selected_indices, status_msg

    # Open save view modal
    @app.callback(
        Output("compare-save-view-modal", "is_open"),
        [
            Input("compare-save-view-btn", "n_clicks"),
            Input("compare-save-view-cancel", "n_clicks"),
            Input("compare-save-view-confirm", "n_clicks"),
        ],
        State("compare-save-view-modal", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_save_view_modal(open_click, cancel_click, confirm_click, is_open):
        """Toggle the save view modal."""
        return not is_open

    # Save current view
    @app.callback(
        [
            Output("compare-saved-views-store", "data", allow_duplicate=True),
            Output("compare-saved-views-selector", "options", allow_duplicate=True),
            Output("compare-preset-status", "children", allow_duplicate=True),
            Output("compare-save-view-name", "value"),
        ],
        Input("compare-save-view-confirm", "n_clicks"),
        [
            State("compare-save-view-name", "value"),
            State("compare-saved-views-store", "data"),
            State("compare-wflow-filter", "value"),
            State("compare-model-group-filter", "value"),
            State("compare-group-filter", "value"),
            State("compare-model-filter", "value"),
            State("compare-model-type-filter", "value"),
            State("compare-split-filter", "value"),
            State("compare-model-table", "selected_rows"),
            State("compare-model-table", "data"),
        ],
        prevent_initial_call=True,
    )
    def save_current_view(
        n_clicks,
        view_name,
        saved_views,
        wflow,
        model_group,
        group,
        model_filter,
        model_type,
        split,
        selected_rows,
        table_data,
    ):
        """Save the current view configuration."""
        if not n_clicks or not view_name:
            raise PreventUpdate

        # Get selected model IDs
        selected_model_ids = []
        if selected_rows and table_data:
            selected_model_ids = [
                table_data[i]["model_id"] for i in selected_rows if i < len(table_data)
            ]

        # Create view config
        view_config = {
            "wflow": wflow,
            "model_group": model_group,
            "group": group,
            "model_filter": model_filter,
            "model_type": model_type,
            "split": split,
            "selected_model_ids": selected_model_ids,
        }

        # Save to store
        if saved_views is None:
            saved_views = {}

        saved_views[view_name] = view_config

        # Update options
        new_options = [{"label": name, "value": name} for name in saved_views.keys()]

        return saved_views, new_options, f"Saved view: {view_name}", ""

    # Load saved views options from store
    @app.callback(
        Output("compare-saved-views-selector", "options"),
        Input("compare-saved-views-store", "data"),
        prevent_initial_call=False,
    )
    def update_saved_views_options(saved_views):
        """Update saved views dropdown options."""
        if not saved_views:
            return []
        return [{"label": name, "value": name} for name in saved_views.keys()]

    # Load a saved view
    @app.callback(
        [
            Output("compare-wflow-filter", "value", allow_duplicate=True),
            Output("compare-model-group-filter", "value", allow_duplicate=True),
            Output("compare-group-filter", "value", allow_duplicate=True),
            Output("compare-model-filter", "value", allow_duplicate=True),
            Output("compare-model-type-filter", "value", allow_duplicate=True),
            Output("compare-split-filter", "value", allow_duplicate=True),
            Output("compare-preset-status", "children", allow_duplicate=True),
        ],
        Input("compare-load-view-btn", "n_clicks"),
        [
            State("compare-saved-views-selector", "value"),
            State("compare-saved-views-store", "data"),
        ],
        prevent_initial_call=True,
    )
    def load_saved_view(n_clicks, view_name, saved_views):
        """Load a saved view configuration."""
        if not n_clicks or not view_name or not saved_views:
            raise PreventUpdate

        if view_name not in saved_views:
            return (no_update,) * 6 + ("View not found",)

        config = saved_views[view_name]

        # Convert old 'All' values to empty arrays for multi-select compatibility
        def convert_filter_value(value):
            if value == "All" or value is None:
                return []
            elif isinstance(value, list):
                return value
            else:
                return [value]  # Single value becomes a list

        return (
            convert_filter_value(config.get("wflow", [])),
            convert_filter_value(config.get("model_group", [])),
            convert_filter_value(config.get("group", [])),
            convert_filter_value(config.get("model_filter", [])),
            convert_filter_value(config.get("model_type", [])),
            convert_filter_value(config.get("split", [])),
            f"Loaded view: {view_name}",
        )

    # Delete a saved view
    @app.callback(
        [
            Output("compare-saved-views-store", "data", allow_duplicate=True),
            Output("compare-saved-views-selector", "options", allow_duplicate=True),
            Output("compare-saved-views-selector", "value", allow_duplicate=True),
            Output("compare-preset-status", "children", allow_duplicate=True),
        ],
        Input("compare-delete-view-btn", "n_clicks"),
        [
            State("compare-saved-views-selector", "value"),
            State("compare-saved-views-store", "data"),
        ],
        prevent_initial_call=True,
    )
    def delete_saved_view(n_clicks, view_name, saved_views):
        """Delete a saved view."""
        if not n_clicks or not view_name or not saved_views:
            raise PreventUpdate

        if view_name not in saved_views:
            return no_update, no_update, no_update, "View not found"

        del saved_views[view_name]

        new_options = [{"label": name, "value": name} for name in saved_views.keys()]

        return saved_views, new_options, "", f"Deleted view: {view_name}"


def _register_ranking_and_auxiliary_callbacks(
    app, outputs, coefficients, stats, processed_data, cv_results
):
    """Register parallel coordinates, model ranking, and variables panel callbacks."""

    # =========================================================================
    # Parallel Coordinates Plot Callbacks
    # =========================================================================

    @app.callback(
        Output("compare-parallel-coords-plot", "figure"),
        [
            Input("compare-selected-models", "data"),
            Input("compare-parallel-coords-metrics", "value"),
            Input("compare-parallel-coords-color", "value"),
            Input("compare-model-metrics-store", "data"),
        ],
        prevent_initial_call=False,
    )
    def update_parallel_coords_plot(selected_models, selected_metrics, color_by, metrics_data):
        """Update parallel coordinates plot for multi-model comparison."""
        import plotly.graph_objects as go

        if not selected_models or not metrics_data or not selected_metrics:
            # Return empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text="Select models from the table above to visualize",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=14, color="#94a3b8"),
            )
            fig.update_layout(
                height=400,
            )
            fig = apply_theme(fig)
            return fig

        # Convert metrics data to DataFrame
        metrics_df = pd.DataFrame(metrics_data)
        if metrics_df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No metrics data available",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
            fig = apply_theme(fig)
            return fig

        # Filter to selected models
        filtered_df = metrics_df[metrics_df["model_id"].isin(selected_models)]

        if filtered_df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No data for selected models",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
            fig = apply_theme(fig)
            return fig

        # Build dimensions for parallel coordinates
        dimensions = []
        metric_labels = {
            "train_smape": "Train SMAPE",
            "test_smape": "Test SMAPE",
            "train_r_squared": "Train R²",
            "test_r_squared": "Test R²",
            "train_rsq": "Train R²",
            "test_rsq": "Test R²",
            "durbin_watson": "D-W",
            "max_p_value": "Max P-Val",
            "train_mda": "Train MDA",
            "test_mda": "Test MDA",
        }

        for metric in selected_metrics:
            if metric in filtered_df.columns:
                values = filtered_df[metric].values
                # Handle NaN values
                valid_mask = ~pd.isna(values)
                if valid_mask.sum() == 0:
                    continue

                dimensions.append(
                    dict(
                        label=metric_labels.get(metric, metric),
                        values=values,
                        range=[np.nanmin(values), np.nanmax(values)],
                    )
                )

        if not dimensions:
            fig = go.Figure()
            fig.add_annotation(
                text="No valid metrics data for selected dimensions",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
            )
            fig = apply_theme(fig)
            return fig

        # Determine color values
        if color_by == "model":
            # Categorical coloring by model type
            if "model" in filtered_df.columns:
                unique_models = filtered_df["model"].unique()
                model_to_num = {m: i for i, m in enumerate(unique_models)}
                color_values = filtered_df["model"].map(model_to_num).values
                colorscale = "Viridis"
            else:
                color_values = list(range(len(filtered_df)))
                colorscale = "Viridis"
        else:
            # Numeric coloring by metric
            if color_by in filtered_df.columns:
                color_values = filtered_df[color_by].values
                # For metrics where lower is better, reverse the colorscale
                if color_by in ["test_smape", "train_smape", "max_p_value"]:
                    colorscale = "RdYlGn_r"  # Red = bad (high), Green = good (low)
                else:
                    colorscale = "RdYlGn"  # Green = good (high), Red = bad (low)
            else:
                color_values = list(range(len(filtered_df)))
                colorscale = "Viridis"

        # Create parallel coordinates plot
        fig = go.Figure(
            data=go.Parcoords(
                line=dict(
                    color=color_values,
                    colorscale=colorscale,
                    showscale=True,
                    colorbar=dict(
                        title=metric_labels.get(color_by, color_by),
                        thickness=15,
                        len=0.8,
                    ),
                ),
                dimensions=dimensions,
                labelangle=-30,
                labelside="top",
            )
        )

        fig.update_layout(
            height=400,
            margin=dict(l=100, r=50, t=30, b=30),
            font=dict(size=10),
        )

        # Apply emerald dark theme
        fig = apply_theme(fig)

        return fig

    # Collapse toggle for Parallel Coordinates panel
    @app.callback(
        Output("compare-parallel-coords-collapse", "is_open"),
        Input("compare-parallel-coords-collapse-btn", "n_clicks"),
        State("compare-parallel-coords-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_parallel_coords_collapse(n_clicks, is_open):
        """Toggle parallel coordinates panel visibility."""
        return not is_open

    # =========================================================================
    # Model Ranking Dashboard Callbacks
    # =========================================================================

    @app.callback(
        [
            Output("compare-rank-weight-smape-val", "children"),
            Output("compare-rank-weight-rsq-val", "children"),
            Output("compare-rank-weight-dw-val", "children"),
            Output("compare-rank-weight-pval-val", "children"),
            Output("compare-rank-weight-total", "children"),
            Output("compare-rank-weight-total", "style"),
        ],
        [
            Input("compare-rank-weight-smape", "value"),
            Input("compare-rank-weight-rsq", "value"),
            Input("compare-rank-weight-dw", "value"),
            Input("compare-rank-weight-pval", "value"),
        ],
    )
    def update_weight_displays(w_smape, w_rsq, w_dw, w_pval):
        """Update weight display values and total."""
        total = (w_smape or 0) + (w_rsq or 0) + (w_dw or 0) + (w_pval or 0)

        # Color based on total
        if total == 100:
            total_style = {"fontSize": "11px", "color": "#28a745"}  # Green
        elif total > 100:
            total_style = {"fontSize": "11px", "color": "#dc3545"}  # Red - over
        else:
            total_style = {"fontSize": "11px", "color": "#ffc107"}  # Yellow - under

        return (
            f"{w_smape or 0}%",
            f"{w_rsq or 0}%",
            f"{w_dw or 0}%",
            f"{w_pval or 0}%",
            f"{total}%",
            total_style,
        )

    @app.callback(
        Output("compare-ranking-results", "children"),
        [
            Input("compare-selected-models", "data"),
            Input("compare-rank-weight-smape", "value"),
            Input("compare-rank-weight-rsq", "value"),
            Input("compare-rank-weight-dw", "value"),
            Input("compare-rank-weight-pval", "value"),
            Input("compare-model-metrics-store", "data"),
        ],
        prevent_initial_call=False,
    )
    def update_model_ranking(selected_models, w_smape, w_rsq, w_dw, w_pval, metrics_data):
        """Calculate and display model rankings based on weighted scores."""
        import plotly.graph_objects as go

        if not selected_models or not metrics_data:
            return html.Div(
                [
                    html.I(
                        className="fas fa-trophy", style={"fontSize": "24px", "color": "#6c757d"}
                    ),
                    html.P(
                        "Select models from the table to see rankings",
                        style={"color": "#6c757d", "fontSize": "11px", "marginTop": "10px"},
                    ),
                ],
                style={"textAlign": "center", "padding": "20px"},
            )

        # Convert to DataFrame
        metrics_df = pd.DataFrame(metrics_data)
        if metrics_df.empty:
            return html.Div("No metrics data available", style={"color": "#6c757d"})

        # Filter to selected models
        filtered_df = metrics_df[metrics_df["model_id"].isin(selected_models)]
        if filtered_df.empty:
            return html.Div("No data for selected models", style={"color": "#6c757d"})

        # Normalize weights
        total_weight = (w_smape or 0) + (w_rsq or 0) + (w_dw or 0) + (w_pval or 0)
        if total_weight == 0:
            total_weight = 100  # Prevent division by zero

        norm_smape = (w_smape or 0) / total_weight
        norm_rsq = (w_rsq or 0) / total_weight
        norm_dw = (w_dw or 0) / total_weight
        norm_pval = (w_pval or 0) / total_weight

        # Calculate normalized scores (0-1 scale, higher is better)
        def normalize_score(values, lower_is_better=True):
            """Normalize values to 0-1 scale."""
            valid = values.dropna()
            if len(valid) == 0:
                return pd.Series([np.nan] * len(values), index=values.index)

            min_val = valid.min()
            max_val = valid.max()

            if min_val == max_val:
                return pd.Series([0.5] * len(values), index=values.index)

            if lower_is_better:
                # Lower value = higher score
                return 1 - (values - min_val) / (max_val - min_val)
            else:
                # Higher value = higher score
                return (values - min_val) / (max_val - min_val)

        # Calculate component scores
        scores = pd.DataFrame({"model_id": filtered_df["model_id"]})

        if "test_smape" in filtered_df.columns:
            scores["smape_score"] = normalize_score(filtered_df["test_smape"], lower_is_better=True)
        else:
            scores["smape_score"] = 0

        r2_col = first_present_column(filtered_df.columns, ("test_r_squared", "test_rsq"))
        if r2_col is not None:
            scores["rsq_score"] = normalize_score(filtered_df[r2_col], lower_is_better=False)
        else:
            scores["rsq_score"] = 0

        if "durbin_watson" in filtered_df.columns:
            # For D-W, closest to 2 is best
            dw_dist = abs(filtered_df["durbin_watson"] - 2)
            scores["dw_score"] = normalize_score(dw_dist, lower_is_better=True)
        else:
            scores["dw_score"] = 0

        if "max_p_value" in filtered_df.columns:
            scores["pval_score"] = normalize_score(filtered_df["max_p_value"], lower_is_better=True)
        else:
            scores["pval_score"] = 0

        # Calculate weighted total score
        scores["total_score"] = (
            scores["smape_score"] * norm_smape
            + scores["rsq_score"] * norm_rsq
            + scores["dw_score"] * norm_dw
            + scores["pval_score"] * norm_pval
        )

        # Get original metric values (only select columns that exist)
        merge_cols = ["model_id"]
        if "test_smape" in filtered_df.columns:
            merge_cols.append("test_smape")
        r2_merge = first_present_column(filtered_df.columns, ("test_r_squared", "test_rsq"))
        if r2_merge is not None:
            merge_cols.append(r2_merge)
        if "durbin_watson" in filtered_df.columns:
            merge_cols.append("durbin_watson")
        if "max_p_value" in filtered_df.columns:
            merge_cols.append("max_p_value")

        scores = scores.merge(filtered_df[merge_cols], on="model_id", how="left")

        # Sort by total score
        scores = scores.sort_values("total_score", ascending=False).reset_index(drop=True)
        scores["rank"] = range(1, len(scores) + 1)

        # Create ranking visualization
        # Bar chart showing scores
        fig = go.Figure()

        # Use full model_id for display (truncated if too long)
        model_names = []
        for mid in scores["model_id"]:
            display_name = str(mid)[:50]  # Truncate to 50 chars for readability
            if len(str(mid)) > 50:
                display_name += "..."
            model_names.append(display_name)

        # Stacked bar for each component
        fig.add_trace(
            go.Bar(
                y=model_names,
                x=scores["smape_score"] * norm_smape * 100,
                name="SMAPE",
                orientation="h",
                marker_color="#28a745",
                hovertemplate="SMAPE Score: %{x:.1f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Bar(
                y=model_names,
                x=scores["rsq_score"] * norm_rsq * 100,
                name="R²",
                orientation="h",
                marker_color="#17a2b8",
                hovertemplate="R² Score: %{x:.1f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Bar(
                y=model_names,
                x=scores["dw_score"] * norm_dw * 100,
                name="D-W",
                orientation="h",
                marker_color="#ffc107",
                hovertemplate="D-W Score: %{x:.1f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Bar(
                y=model_names,
                x=scores["pval_score"] * norm_pval * 100,
                name="P-Val",
                orientation="h",
                marker_color="#6c757d",
                hovertemplate="P-Value Score: %{x:.1f}<extra></extra>",
            )
        )

        fig.update_layout(
            barmode="stack",
            height=max(200, len(scores) * 35),
            margin=dict(l=300, r=50, t=30, b=30),
            xaxis=dict(
                title="Weighted Score (%)",
                range=[0, 100],
            ),
            yaxis=dict(
                autorange="reversed",
                categoryorder="array",
                categoryarray=model_names,
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
            ),
        )

        # Apply emerald dark theme
        fig = apply_theme(fig)

        # Create results display
        top_model = scores.iloc[0]
        top_model_id = str(top_model["model_id"])  # Use full model_id

        winner_card = dbc.Alert(
            [
                html.I(className="fas fa-crown", style={"marginRight": "8px", "color": "#ffc107"}),
                html.Strong(f"Top Ranked: {top_model_id}"),
                html.Span(
                    f" (Score: {top_model['total_score']*100:.1f}%)",
                    style={"fontSize": "10px", "marginLeft": "10px"},
                ),
            ],
            color="success",
            style={"marginBottom": "10px", "padding": "8px", "fontSize": "11px"},
        )

        return html.Div(
            [
                winner_card,
                dcc.Graph(figure=fig, config={"displayModeBar": False}),
            ]
        )

    # Collapse toggle for Model Ranking panel
    @app.callback(
        [
            Output("compare-ranking-collapse", "is_open"),
            Output("compare-ranking-collapse-btn", "children"),
        ],
        Input("compare-ranking-collapse-btn", "n_clicks"),
        State("compare-ranking-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_ranking_collapse(n_clicks, is_open):
        """Toggle ranking panel visibility."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)

    # =========================================================================
    # Variables Panel Callbacks
    # =========================================================================

    @app.callback(
        [
            Output("compare-variables-count", "children"),
            Output("compare-variables-list", "children"),
        ],
        [
            Input("compare-model-table", "data"),
            Input("compare-variable-index-store", "data"),
        ],
        prevent_initial_call=False,
    )
    def populate_variables_panel(model_table_data, variable_index):
        """
        Populate the Variables panel with distinct variables from filtered models.

        Shows all unique variables across the filtered models with counts
        indicating how many models use each variable.
        """
        if not model_table_data or not variable_index:
            return "0 unique variables", html.Div(
                "No variables found. Select models to see their variables.",
                style={"color": "#94a3b8", "fontSize": "11px", "fontStyle": "italic"},
            )

        # Get model IDs from the filtered model table
        filtered_model_ids = [
            row.get("model_id") for row in model_table_data if row.get("model_id")
        ]

        if not filtered_model_ids:
            return "0 unique variables", html.Div(
                "No models selected.",
                style={"color": "#94a3b8", "fontSize": "11px", "fontStyle": "italic"},
            )

        # Get variables by model from the index
        variables_by_model = variable_index.get("variables_by_model", {})

        # Collect all variables from filtered models with counts
        variable_model_counts = {}  # variable -> list of model_ids that have it

        for model_id in filtered_model_ids:
            model_vars = variables_by_model.get(model_id, [])
            for var in model_vars:
                if var not in variable_model_counts:
                    variable_model_counts[var] = []
                variable_model_counts[var].append(model_id)

        if not variable_model_counts:
            return "0 unique variables", html.Div(
                "No coefficient variables found in filtered models.",
                style={"color": "#94a3b8", "fontSize": "11px", "fontStyle": "italic"},
            )

        # Sort variables by count (descending), then alphabetically
        sorted_vars = sorted(
            variable_model_counts.items(), key=lambda x: (-len(x[1]), x[0].lower())
        )

        total_models = len(filtered_model_ids)
        unique_var_count = len(sorted_vars)

        # Build the variables display
        var_badges = []
        for var_name, model_ids in sorted_vars:
            count = len(model_ids)
            # Color based on prevalence
            if count == total_models:
                badge_color = "#10b981"  # emerald-500 - in all models
                tooltip = f"In all {count} filtered models"
            elif count >= total_models * 0.5:
                badge_color = "#3b82f6"  # blue-500 - in most models
                tooltip = f"In {count} of {total_models} models ({count*100//total_models}%)"
            else:
                badge_color = "#64748b"  # slate-500 - in fewer models
                tooltip = f"In {count} of {total_models} models ({count*100//total_models}%)"

            var_badges.append(
                html.Span(
                    [
                        html.Span(var_name, style={"marginRight": "4px"}),
                        html.Span(
                            str(count),
                            style={
                                "backgroundColor": "rgba(255,255,255,0.2)",
                                "padding": "1px 5px",
                                "borderRadius": "8px",
                                "fontSize": "9px",
                            },
                        ),
                    ],
                    title=tooltip,
                    style={
                        "display": "inline-block",
                        "backgroundColor": badge_color,
                        "color": "white",
                        "padding": "4px 8px",
                        "borderRadius": "4px",
                        "fontSize": "11px",
                        "marginRight": "6px",
                        "marginBottom": "6px",
                        "cursor": "default",
                        "fontFamily": "monospace",
                    },
                )
            )

        count_text = f"{unique_var_count} unique variable{'s' if unique_var_count != 1 else ''}"

        return count_text, html.Div(var_badges, style={"lineHeight": "2"})

    # Collapse toggle for Variables panel
    @app.callback(
        [
            Output("compare-variables-panel-collapse", "is_open"),
            Output("compare-variables-panel-collapse-btn", "children"),
        ],
        Input("compare-variables-panel-collapse-btn", "n_clicks"),
        State("compare-variables-panel-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_variables_panel_collapse(n_clicks, is_open):
        """Toggle variables panel visibility."""
        new_open = not is_open
        icon_cls = "fas fa-chevron-up" if new_open else "fas fa-chevron-down"
        title = "Collapse" if new_open else "Expand"
        return new_open, html.I(className=icon_cls, title=title)
