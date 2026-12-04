"""Table components for the dashboard."""

from dash import html, dash_table
import dash_bootstrap_components as dbc
import pandas as pd
from typing import List, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

from py_visualize.dash.utils.contracts import (
    normalize_coefficient_frame,
    normalize_metric_frame,
)
from py_visualize.dash.utils.data_processing import get_train_test_dates, pivot_outputs_to_wide
from py_visualize.dash.themes import get_datatable_styles


def create_empty_state(
    message: str = "No data available",
    icon: str = "fas fa-filter",
    hint: str = "Try adjusting your filters",
    theme: str = "emerald_dark",
) -> html.Div:
    """
    Create an empty state component with icon, message, and hint.

    Parameters
    ----------
    message : str
        Primary message to display
    icon : str
        FontAwesome icon class (e.g., 'fas fa-filter', 'fas fa-search')
    hint : str
        Secondary hint text suggesting action
    theme : str
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    html.Div
        Empty state component
    """
    if theme == "emerald_dark":
        icon_color = "#64748b"  # slate-500
        text_color = "#94a3b8"  # slate-400
        hint_color = "#64748b"  # slate-500
        bg_color = "rgba(30, 41, 59, 0.3)"  # slate-800/30
        border_color = "rgba(51, 65, 85, 0.3)"  # slate-700/30
    else:
        icon_color = "#9ca3af"  # gray-400
        text_color = "#6b7280"  # gray-500
        hint_color = "#9ca3af"  # gray-400
        bg_color = "rgba(249, 250, 251, 0.5)"  # gray-50/50
        border_color = "rgba(229, 231, 235, 0.5)"  # gray-200/50

    return html.Div(
        [
            # Icon
            html.Div(
                [
                    html.I(
                        className=icon,
                        style={
                            "fontSize": "32px",
                            "color": icon_color,
                            "marginBottom": "12px",
                        },
                    ),
                ],
                style={"textAlign": "center"},
            ),
            # Message
            html.Div(
                message,
                style={
                    "fontSize": "13px",
                    "fontWeight": "500",
                    "color": text_color,
                    "textAlign": "center",
                    "marginBottom": "6px",
                },
            ),
            # Hint
            html.Div(
                hint,
                style={
                    "fontSize": "11px",
                    "color": hint_color,
                    "textAlign": "center",
                },
            ),
        ],
        style={
            "padding": "40px 20px",
            "backgroundColor": bg_color,
            "border": f"1px dashed {border_color}",
            "borderRadius": "8px",
            "margin": "10px",
        },
    )


def get_heatmap_color(value: float, min_val: float, max_val: float, reverse: bool = False) -> str:
    """
    Get heatmap color for a value based on min/max range.

    Color scale matches mockup: emerald green → yellow → amber → red
    - #10b981 (emerald-500) - best/low
    - #eab308 (yellow-500) - medium-low
    - #f59e0b (amber-500) - medium-high
    - #ef4444 (red-500) - worst/high

    Parameters
    ----------
    value : float
        The value to color
    min_val : float
        Minimum value in range
    max_val : float
        Maximum value in range
    reverse : bool
        If True, reverse colors (green=high, red=low) for metrics like R² where higher is better

    Returns
    -------
    str
        CSS color string
    """
    if pd.isna(value) or max_val == min_val:
        return "#1e293b"  # slate-800 for missing/single values

    # Normalize to 0-1 and clamp to valid range
    normalized = (value - min_val) / (max_val - min_val)
    normalized = max(0.0, min(1.0, normalized))  # Clamp to [0, 1]
    if reverse:
        normalized = 1 - normalized

    # 4-color gradient matching mockup:
    # 0.0: emerald #10b981 (16, 185, 129)
    # 0.33: yellow #eab308 (234, 179, 8)
    # 0.66: amber #f59e0b (245, 158, 11)
    # 1.0: red #ef4444 (239, 68, 68)

    if normalized <= 0.33:
        # Green to Yellow
        t = normalized / 0.33
        r = int(16 + t * (234 - 16))
        g = int(185 + t * (179 - 185))
        b = int(129 + t * (8 - 129))
    elif normalized <= 0.66:
        # Yellow to Amber
        t = (normalized - 0.33) / 0.33
        r = int(234 + t * (245 - 234))
        g = int(179 + t * (158 - 179))
        b = int(8 + t * (11 - 8))
    else:
        # Amber to Red
        t = (normalized - 0.66) / 0.34
        r = int(245 + t * (239 - 245))
        g = int(158 + t * (68 - 158))
        b = int(11 + t * (68 - 11))

    return f"rgb({r}, {g}, {b})"


def get_heatmap_text_color(
    value: float, min_val: float, max_val: float, reverse: bool = False
) -> str:
    """
    Get text color (black or white) for readability on heatmap background.
    Uses white text for all colored cells for consistency with mockup.
    """
    if pd.isna(value) or max_val == min_val:
        return "#e2e8f0"  # slate-200 for missing/single values

    # Mockup uses white text on all colored cells
    return "#ffffff"


def create_heatmap_style_conditions(
    df: pd.DataFrame,
    numeric_cols: List[str],
    reverse_cols: Optional[List[str]] = None,
    per_column: bool = True,
) -> List[Dict[str, Any]]:
    """
    Create conditional formatting rules for heatmap coloring.

    Uses filter_query (value-based) targeting for reliable color application
    that works correctly with DataTable sorting and filtering. Colors follow
    values, not row positions, so sorting preserves correct coloring.

    Parameters
    ----------
    df : pd.DataFrame
        Data to format
    numeric_cols : list
        Columns to apply heatmap to
    reverse_cols : list, optional
        Columns where higher is better (e.g., R², MDA)
    per_column : bool
        If True, calculate min/max per column. If False, use global min/max.

    Returns
    -------
    list
        List of style_data_conditional rules
    """
    if reverse_cols is None:
        reverse_cols = []

    style_conditions = []

    # Metrics where higher is better (green for high, red for low)
    higher_better_metrics = [
        "rsq",
        "r_squared",
        "r2",
        "adj_rsq",
        "adj_r_squared",
        "mda",
        "accuracy",
    ]

    for col in numeric_cols:
        col_data = df[col].dropna()
        if col_data.empty:
            continue

        min_val = col_data.min()
        max_val = col_data.max()

        if min_val == max_val:
            continue

        # Check if this column should be reversed (higher is better)
        col_lower = col.lower()
        reverse = col in reverse_cols or any(m in col_lower for m in higher_better_metrics)

        # Use filter_query for all columns - matches by value, independent of row order
        unique_values = sorted(col_data.unique(), reverse=True)
        epsilon = 0.0001  # Small tolerance for floating point comparison
        for value in unique_values:
            if pd.isna(value):
                continue

            bg_color = get_heatmap_color(value, min_val, max_val, reverse)
            text_color = get_heatmap_text_color(value, min_val, max_val, reverse)

            # Use tight range instead of exact match (handles floating point issues)
            low = value - epsilon
            high = value + epsilon
            style_conditions.append(
                {
                    "if": {
                        "filter_query": f"{{{col}}} >= {low} && {{{col}}} <= {high}",
                        "column_id": col,
                    },
                    "backgroundColor": bg_color,
                    "color": text_color,
                }
            )

    return style_conditions


def create_train_test_info_table(
    outputs: pd.DataFrame,
    theme: str = "emerald_dark",
) -> html.Div:
    """
    Create train/test date information table.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    theme : str, default 'emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    html.Div
        Div with date info table (no Card wrapper - layout handles Card)
    """
    from py_visualize.dash.themes import get_table_className

    dates = get_train_test_dates(outputs)

    rows = [
        html.Tr([html.Td("Train Start"), html.Td(dates["train_start"] or "-")]),
        html.Tr([html.Td("Train End"), html.Td(dates["train_end"] or "-")]),
        html.Tr([html.Td("Test Start"), html.Td(dates["test_start"] or "-")]),
        html.Tr([html.Td("Test End"), html.Td(dates["test_end"] or "-")]),
        html.Tr([html.Td("Forecast Days"), html.Td(str(dates["forecast_days"]))]),
    ]

    table_class = get_table_className(theme)
    return html.Table(
        [html.Tbody(rows)],
        className=f"info-table {table_class}",
    )


def create_model_info_table(
    stats: pd.DataFrame,
    coefficients: pd.DataFrame,
    model: Optional[str] = None,
    outputs: Optional[pd.DataFrame] = None,
    theme: str = "emerald_dark",
) -> html.Div:
    """
    Create combined model information table with train/test dates and model metadata.

    Parameters
    ----------
    stats : pd.DataFrame
        Model statistics with metrics like model_type, n_obs_train, n_features
    coefficients : pd.DataFrame
        Coefficients (used to count features)
    model : str, optional
        Filter by model
    outputs : pd.DataFrame, optional
        Model outputs (used for train/test dates)
    theme : str, default 'emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    html.Div
        Div with combined model info table (no Card wrapper - layout handles Card)
    """
    from py_visualize.dash.themes import get_table_className

    rows = []

    # --- Train/Test Dates Section ---
    if outputs is not None and not outputs.empty:
        dates = get_train_test_dates(outputs)
        # Compact date display
        if dates["train_start"] and dates["train_end"]:
            rows.append(
                html.Tr(
                    [
                        html.Td("Train Period"),
                        html.Td(f"{dates['train_start']} to {dates['train_end']}"),
                    ]
                )
            )
        if dates["test_start"] and dates["test_end"]:
            rows.append(
                html.Tr(
                    [
                        html.Td("Test Period"),
                        html.Td(f"{dates['test_start']} to {dates['test_end']}"),
                    ]
                )
            )
        if dates["forecast_days"] > 0:
            rows.append(html.Tr([html.Td("Forecast Days"), html.Td(str(dates["forecast_days"]))]))

    # --- Model Info Section ---
    if not stats.empty:
        # Filter by model if specified
        df = stats.copy()
        if model is not None and "model" in df.columns:
            df = df[df["model"] == model]

        # Helper to get metric value
        def get_metric(metric_name: str) -> Optional[Any]:
            if "metric" in df.columns and "value" in df.columns:
                metric_rows = df[df["metric"] == metric_name]
                if not metric_rows.empty:
                    val = metric_rows["value"].iloc[0]
                    if pd.notna(val):
                        return val
            return None

        # Model Type
        model_type = get_metric("model_type")
        if model_type:
            rows.append(html.Tr([html.Td("Model Type"), html.Td(str(model_type))]))

        # Model Class
        model_class = get_metric("model_class")
        if model_class:
            rows.append(html.Tr([html.Td("Model Class"), html.Td(str(model_class))]))

        # Training Observations
        n_obs_train = get_metric("n_obs_train")
        if n_obs_train:
            rows.append(html.Tr([html.Td("Train Obs"), html.Td(f"{int(n_obs_train):,}")]))

        # Number of Features (count from coefficients, excluding intercept)
        if not coefficients.empty and "variable" in coefficients.columns:
            coef_df = coefficients.copy()
            if model is not None and "model" in coef_df.columns:
                coef_df = coef_df[coef_df["model"] == model]
            n_features = len([v for v in coef_df["variable"].unique() if v != "(Intercept)"])
            if n_features > 0:
                rows.append(html.Tr([html.Td("Features"), html.Td(str(n_features))]))

        # n_trees (for tree-based models)
        n_trees = get_metric("n_trees")
        if n_trees:
            rows.append(html.Tr([html.Td("Trees"), html.Td(str(int(n_trees)))]))

        # --- Model Parameters Section (hyperparameters) ---
        # Common hyperparameters from model spec
        param_metrics = [
            ("trees", "Trees"),
            ("min_n", "Min N"),
            ("mtry", "Mtry"),
            ("learn_rate", "Learn Rate"),
            ("tree_depth", "Tree Depth"),
            ("loss_reduction", "Loss Reduction"),
            ("sample_size", "Sample Size"),
            ("penalty", "Penalty"),
            ("mixture", "Mixture"),
            ("neighbors", "Neighbors"),
            ("weight_func", "Weight Func"),
            ("degree", "Degree"),
            ("cost", "Cost"),
            ("margin", "Margin"),
            ("hidden_units", "Hidden Units"),
            ("epochs", "Epochs"),
            ("activation", "Activation"),
            ("engine", "Engine"),
        ]

        params_added = []
        for metric_key, label in param_metrics:
            val = get_metric(metric_key)
            if val is not None:
                # Format numeric values nicely
                if isinstance(val, float):
                    if val == int(val):
                        display_val = str(int(val))
                    elif val < 0.01:
                        display_val = f"{val:.4f}"
                    else:
                        display_val = f"{val:.3f}"
                else:
                    display_val = str(val)
                params_added.append((label, display_val))

        # Add parameters section header if we have params
        if params_added:
            rows.append(
                html.Tr(
                    [
                        html.Td(
                            html.B("Model Params"),
                            colSpan=2,
                            style={"borderTop": "1px solid #dee2e6", "paddingTop": "5px"},
                        )
                    ]
                )
            )
            for label, display_val in params_added:
                rows.append(html.Tr([html.Td(label), html.Td(display_val)]))

        # Note: Durbin-Watson is shown in Residual Statistical Measures section

        # Ljung-Box (autocorrelation test)
        ljung_box = get_metric("ljung_box_pvalue")
        if ljung_box:
            lb_val = float(ljung_box)
            lb_status = "✓ Pass" if lb_val > 0.05 else "✗ Fail"
            lb_color = "#28a745" if lb_val > 0.05 else "#dc3545"
            rows.append(
                html.Tr(
                    [
                        html.Td(
                            "Ljung-Box p",
                            title="Tests for autocorrelation in residuals. Pass (p>0.05) means no significant autocorrelation.",
                        ),
                        html.Td(html.Span(f"{lb_val:.3f} {lb_status}", style={"color": lb_color})),
                    ]
                )
            )

        # Breusch-Pagan (heteroskedasticity test)
        bp = get_metric("breusch_pagan_pvalue")
        if bp:
            bp_val = float(bp)
            bp_status = "✓ Pass" if bp_val > 0.05 else "✗ Fail"
            bp_color = "#28a745" if bp_val > 0.05 else "#dc3545"
            rows.append(
                html.Tr(
                    [
                        html.Td(
                            "B-Pagan p",
                            title="Tests for heteroskedasticity. Pass (p>0.05) means homoskedastic residuals.",
                        ),
                        html.Td(html.Span(f"{bp_val:.3f} {bp_status}", style={"color": bp_color})),
                    ]
                )
            )

        # Shapiro-Wilk (normality test)
        shapiro = get_metric("shapiro_pvalue")
        if shapiro:
            sh_val = float(shapiro)
            sh_status = "✓ Pass" if sh_val > 0.05 else "✗ Fail"
            sh_color = "#28a745" if sh_val > 0.05 else "#dc3545"
            rows.append(
                html.Tr(
                    [
                        html.Td(
                            "Shapiro p",
                            title="Tests for normality of residuals. Pass (p>0.05) suggests normal residuals.",
                        ),
                        html.Td(html.Span(f"{sh_val:.3f} {sh_status}", style={"color": sh_color})),
                    ]
                )
            )

    if not rows:
        return html.Div("No model info available")

    table_class = get_table_className(theme)
    return html.Table(
        [html.Tbody(rows)],
        className=f"info-table {table_class}",
    )


def create_metrics_table(
    stats: pd.DataFrame,
    model: Optional[str] = None,
    cv_results: Optional[pd.DataFrame] = None,
    theme: str = "emerald_dark",
) -> html.Div:
    """
    Create metrics by split table.

    Parameters
    ----------
    stats : pd.DataFrame
        Model statistics
    model : str, optional
        Filter by model
    cv_results : pd.DataFrame, optional
        Cross-validation results for resample metrics
    theme : str, default 'emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    html.Div
        Div with metrics table (no Card wrapper - layout handles Card)
    """
    from py_visualize.dash.themes import get_datatable_styles

    if stats.empty:
        return html.Div("No metrics available")

    # Filter by model if specified
    df = stats.copy()
    if model is not None and "model" in df.columns:
        df = df[df["model"] == model]

    # Pivot metrics by split - only use numeric metrics to avoid aggregation errors
    if "metric" in df.columns and "split" in df.columns and "value" in df.columns:
        # Define numeric metrics to display (exclude metadata like formula, model_type, dates)
        numeric_metrics = [
            "rmse",
            "mae",
            "mape",
            "smape",
            "r_squared",
            "mda",
            "adj_r_squared",
            "durbin_watson",
            "shapiro_wilk_stat",
            "shapiro_wilk_p",
            "ljung_box_stat",
            "ljung_box_p",
            "breusch_pagan_stat",
            "breusch_pagan_p",
        ]

        # Filter to only numeric metrics
        pivot_data = df[df["metric"].isin(numeric_metrics)][["metric", "split", "value"]].copy()

        # Add resample metrics from cv_results if available
        if cv_results is not None and not cv_results.empty:
            # cv_results format: wflow_id, metric, mean, std, n, preprocessor, model (long format)
            # Filter cv_results for this model
            cv_df = cv_results.copy()
            if model is not None and "model" in cv_df.columns:
                cv_df = cv_df[cv_df["model"] == model]

            if not cv_df.empty and "metric" in cv_df.columns and "mean" in cv_df.columns:
                # Create resample rows from cv_results
                resample_rows = []
                for metric_name in numeric_metrics:
                    metric_rows = cv_df[cv_df["metric"] == metric_name]
                    if not metric_rows.empty:
                        resample_rows.append(
                            {
                                "metric": metric_name,
                                "split": "resample",
                                "value": metric_rows["mean"].mean(),
                            }
                        )

                if resample_rows:
                    resample_df = pd.DataFrame(resample_rows)
                    pivot_data = pd.concat([pivot_data, resample_df], ignore_index=True)

        # Convert value column to numeric
        pivot_data["value"] = pd.to_numeric(pivot_data["value"], errors="coerce")

        if pivot_data.empty:
            return html.Div("No numeric metrics available")

        pivot_df = pivot_data.pivot_table(
            index="metric", columns="split", values="value", aggfunc="mean"
        ).reset_index()

        # Ensure column order: metric, train, resample, test (or forecast)
        desired_order = ["metric", "train", "resample", "test", "forecast"]
        ordered_cols = [col for col in desired_order if col in pivot_df.columns]
        # Add any remaining columns not in desired_order
        ordered_cols.extend([col for col in pivot_df.columns if col not in ordered_cols])
        pivot_df = pivot_df[ordered_cols]

        columns = [{"name": col.title(), "id": col} for col in pivot_df.columns]

        # Round the data for display
        display_df = pivot_df.round(4)

        # Create heatmap conditional formatting for numeric columns (excluding 'metric')
        numeric_cols = [c for c in display_df.columns if c != "metric"]
        style_data_conditional = []
        if numeric_cols:
            style_data_conditional = create_heatmap_style_conditions(
                display_df,
                numeric_cols,
                reverse_cols=None,  # Auto-detect based on metric name
                per_column=True,
            )

        # Get theme styles
        theme_styles = get_datatable_styles(theme)

        return dash_table.DataTable(
            data=display_df.to_dict("records"),
            columns=columns,
            style_table=theme_styles["style_table"],
            style_cell={**theme_styles["style_cell"], "textAlign": "left"},
            style_header=theme_styles["style_header"],
            style_data_conditional=style_data_conditional,
        )

    return html.Div("Invalid metrics format")


def create_coefficients_table(
    coefficients: pd.DataFrame,
    model: Optional[str] = None,
    theme: str = "emerald_dark",
) -> html.Div:
    """
    Create coefficients table.

    Parameters
    ----------
    coefficients : pd.DataFrame
        Model coefficients
    model : str, optional
        Filter by model
    theme : str, default 'emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    html.Div
        Div with coefficients table (no Card wrapper - layout handles Card)
    """
    if coefficients.empty:
        return html.Div("No coefficients available")

    df = normalize_coefficient_frame(coefficients)

    # Debug logging
    logger.debug(f"[Coefficient Table Render] Input shape: {df.shape}")
    logger.debug(f"[Coefficient Table Render] Model param: {model}")

    if model is not None and "model" in df.columns:
        df = df[df["model"] == model]
        logger.debug(f"[Coefficient Table Render] After model filter: {df.shape}")

    # Don't filter by group here - data is already filtered by model_unique in callback
    # which includes the group as part of the unique identifier

    # Select relevant columns - include importance for tree models
    display_cols = [
        "variable",
        "coefficient",
        "importance",
        "p_value",
        "std_error",
        "vif",
        "z_stat",
    ]
    available_cols = [c for c in display_cols if c in df.columns]

    if not available_cols:
        return html.Div("No coefficient data available")

    display_df = df[available_cols].copy()

    # Deduplicate by variable - average if there are duplicates
    if "variable" in display_df.columns:
        agg_cols = {col: "mean" for col in display_df.select_dtypes(include=["number"]).columns}
        if agg_cols:
            display_df = display_df.groupby("variable", as_index=False).agg(agg_cols)

    # For tree models: if coefficient is all NaN but importance exists, rename importance to Value
    if "coefficient" in display_df.columns and "importance" in display_df.columns:
        if display_df["coefficient"].isna().all() and not display_df["importance"].isna().all():
            # Use importance as the main value column for tree models
            display_df["coefficient"] = display_df["importance"]
            display_df = display_df.drop(columns=["importance"])
            available_cols = [c for c in available_cols if c != "importance"]
        elif not display_df["coefficient"].isna().all():
            # For non-tree models with coefficients, drop importance if it exists
            if "importance" in display_df.columns:
                display_df = display_df.drop(columns=["importance"])
                available_cols = [c for c in available_cols if c != "importance"]

    # Sort by absolute coefficient value (most important first)
    if "coefficient" in display_df.columns:
        display_df["_abs_coef"] = display_df["coefficient"].abs()
        display_df = display_df.sort_values("_abs_coef", ascending=False).drop("_abs_coef", axis=1)

    # Format numeric columns as strings with proper precision (removes trailing zeros)
    for col in display_df.select_dtypes(include=["number"]).columns:
        if col == "vif":
            # VIF: 1 decimal for values < 100, integer for larger
            display_df[col] = display_df[col].apply(
                lambda x: (
                    f"{x:.1f}" if pd.notna(x) and x < 100 else (f"{x:.0f}" if pd.notna(x) else "")
                )
            )
        else:
            # Format to 4 decimal places but strip trailing zeros
            display_df[col] = display_df[col].apply(
                lambda x: f"{x:.4f}".rstrip("0").rstrip(".") if pd.notna(x) else ""
            )

    # Debug logging
    logger.debug(f"[Coefficient Table Render] Final display_df shape: {display_df.shape}")
    logger.debug(f"[Coefficient Table Render] Columns: {available_cols}")
    if not display_df.empty:
        logger.debug(f"[Coefficient Table Render] Sample data:\n{display_df.head(3)}")

    # Get theme styles
    theme_styles = get_datatable_styles(theme)

    # Create columns with tooltips for variable names
    columns_with_tooltip = [
        {
            "name": col.replace("_", " ").title(),
            "id": col,
        }
        for col in available_cols
    ]

    # Add tooltip data for long variable names
    tooltip_data = []
    if "variable" in display_df.columns:
        for _, row in display_df.iterrows():
            tooltip_data.append(
                {"variable": {"value": str(row.get("variable", "")), "type": "text"}}
            )

    return dash_table.DataTable(
        data=display_df.to_dict("records"),
        columns=columns_with_tooltip,
        tooltip_data=tooltip_data if tooltip_data else None,
        tooltip_delay=0,
        tooltip_duration=None,
        style_table={
            **theme_styles["style_table"],
            "maxHeight": "400px",
            "overflowY": "auto",
            "overflowX": "auto",
        },
        style_cell={
            **theme_styles["style_cell"],
            "textAlign": "left",
            "fontSize": "11px",
            "minWidth": "60px",
            "maxWidth": "200px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
        },
        style_cell_conditional=[
            {
                "if": {"column_id": "variable"},
                "minWidth": "180px",
                "maxWidth": "350px",
                "whiteSpace": "normal",
                "wordBreak": "break-word",
                "textOverflow": "clip",
                "overflow": "visible",
            },
        ],
        style_header=theme_styles["style_header"],
        style_data_conditional=[
            # P-value color coding: green (significant), yellow (marginal), red (not significant)
            # IMPORTANT: Only apply to cells with actual numeric values (not blank/empty)
            # Using scontains "0" ensures the cell has actual content (all p-values contain at least one 0)
            {
                "if": {
                    "filter_query": '{p_value} >= 0 && {p_value} <= 0.05 && {p_value} scontains "0"',
                    "column_id": "p_value",
                },
                "backgroundColor": "#10b981",  # emerald-500
                "color": "white",
                "fontWeight": "bold",
            },
            {
                "if": {
                    "filter_query": '{p_value} > 0.05 && {p_value} <= 0.1 && {p_value} scontains "0"',
                    "column_id": "p_value",
                },
                "backgroundColor": "#f59e0b",  # amber-500
                "color": "black",
            },
            {
                "if": {
                    "filter_query": '{p_value} > 0.1 && {p_value} <= 1 && {p_value} scontains "."',
                    "column_id": "p_value",
                },
                "backgroundColor": "#ef4444",  # red-500
                "color": "white",
            },
            # VIF color coding: green (low), yellow (moderate), red (high multicollinearity)
            # Use numeric range - blank cells won't match numeric comparisons
            {
                "if": {"filter_query": "{vif} >= 1 && {vif} <= 5", "column_id": "vif"},
                "backgroundColor": "#10b981",  # emerald-500
                "color": "white",
            },
            {
                "if": {"filter_query": "{vif} > 5 && {vif} <= 10", "column_id": "vif"},
                "backgroundColor": "#f59e0b",  # amber-500
                "color": "black",
            },
            {
                "if": {"filter_query": "{vif} > 10 && {vif} < 1000000", "column_id": "vif"},
                "backgroundColor": "#ef4444",  # red-500
                "color": "white",
            },
        ],
        sort_action="native",
    )


def create_dynamic_table(
    outputs: pd.DataFrame,
    model: str,
    date_freq: str = "M",
    theme: str = "emerald_dark",
) -> dbc.Card:
    """
    Create dynamic actuals/fitted/forecast/residuals table.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    model : str
        Model name
    date_freq : str
        Date aggregation frequency
    theme : str, default 'emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    dbc.Card
        Card with dynamic table
    """
    from py_visualize.dash.themes import get_datatable_styles, get_card_style

    if outputs.empty:
        return dbc.Card(
            [
                dbc.CardHeader(
                    "Actuals, Fitted and Forecast over Time", className="card-header-green"
                ),
                dbc.CardBody("No data available"),
            ]
        )

    df = outputs.copy()
    if "model" in df.columns:
        df = df[df["model"] == model]

    # Create pivoted tables for each metric
    rows_data = []

    for metric in ["actuals", "fitted", "forecast", "residuals"]:
        if metric not in df.columns:
            continue

        pivoted = pivot_outputs_to_wide(df, date_freq=date_freq, value_column=metric)
        if pivoted.empty:
            continue

        # Add metric name as first column
        row = {"Metric": metric.title()}
        for col in pivoted.columns:
            if col != "model":
                val = pivoted[col].values[0] if len(pivoted) > 0 else None
                row[col] = round(val, 2) if pd.notna(val) else "-"
        rows_data.append(row)

    if not rows_data:
        return dbc.Card(
            [
                dbc.CardHeader(
                    "Actuals, Fitted and Forecast over Time", className="card-header-green"
                ),
                dbc.CardBody("No data to display"),
            ]
        )

    table_df = pd.DataFrame(rows_data)
    columns = [{"name": col, "id": col} for col in table_df.columns]

    # Get theme styles
    theme_styles = get_datatable_styles(theme)
    card_style = get_card_style(theme)

    return dbc.Card(
        [
            dbc.CardHeader(
                f"Actuals, Fitted and Forecast over Time - {model}", className="card-header-green"
            ),
            dbc.CardBody(
                [
                    dash_table.DataTable(
                        data=table_df.to_dict("records"),
                        columns=columns,
                        style_table={
                            **theme_styles["style_table"],
                            "width": "100%",
                            "minWidth": "100%",
                        },
                        style_cell={
                            **theme_styles["style_cell"],
                            "textAlign": "center",
                            "padding": "8px",
                            "fontSize": "11px",
                            "minWidth": "65px",
                            "maxWidth": "120px",
                        },
                        style_header=theme_styles["style_header"],
                        # Fixed columns can cause width issues, only enable for many columns
                        fixed_columns={"headers": True, "data": 1} if len(columns) > 10 else None,
                    )
                ]
            ),
        ],
        className="dynamic-table-card",
        style={**card_style, "width": "100%"},
    )


def create_static_metrics_table(
    stats: pd.DataFrame,
    coefficients: pd.DataFrame,
    selected_metrics: Optional[List[str]] = None,
    theme: str = "emerald_dark",
) -> dash_table.DataTable:
    """
    Create static metrics comparison table.

    Parameters
    ----------
    stats : pd.DataFrame
        Model statistics
    coefficients : pd.DataFrame
        Model coefficients
    selected_metrics : list, optional
        Metrics to display
    theme : str, default 'emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    dash_table.DataTable
        Metrics table
    """
    from py_visualize.dash.themes import get_datatable_styles

    if stats.empty:
        return dash_table.DataTable(data=[], columns=[])

    # Default metrics to show - use model_unique for unique identification
    if selected_metrics is None:
        selected_metrics = [
            "model_unique",
            "formula",
            "train_smape",
            "test_smape",
            "cv_smape",
            "cv_smape_sd",
            "cv_r_squared",
            "train_r_squared",
            "train_mda",
            "test_mda",
            "durbin_watson",
            "max_p_value",
        ]

    # Create model_unique column if wflow_id, group, and model exist
    df_stats = normalize_metric_frame(stats.copy())
    df_coefs = normalize_coefficient_frame(coefficients.copy())

    if (
        "wflow_id" in df_stats.columns
        and "group" in df_stats.columns
        and "model" in df_stats.columns
    ):
        df_stats["model_unique"] = (
            df_stats["wflow_id"].astype(str)
            + " | "
            + df_stats["group"].astype(str)
            + " | "
            + df_stats["model"].astype(str)
        )
    elif "wflow_id" in df_stats.columns and "model" in df_stats.columns:
        df_stats["model_unique"] = (
            df_stats["wflow_id"].astype(str) + " | " + df_stats["model"].astype(str)
        )
    elif "model" in df_stats.columns:
        df_stats["model_unique"] = df_stats["model"].astype(str)

    if (
        "wflow_id" in df_coefs.columns
        and "group" in df_coefs.columns
        and "model" in df_coefs.columns
    ):
        df_coefs["model_unique"] = (
            df_coefs["wflow_id"].astype(str)
            + " | "
            + df_coefs["group"].astype(str)
            + " | "
            + df_coefs["model"].astype(str)
        )
    elif "wflow_id" in df_coefs.columns and "model" in df_coefs.columns:
        df_coefs["model_unique"] = (
            df_coefs["wflow_id"].astype(str) + " | " + df_coefs["model"].astype(str)
        )
    elif "model" in df_coefs.columns:
        df_coefs["model_unique"] = df_coefs["model"].astype(str)

    # Build wide-format stats table - use model_unique for unique identification
    model_uniques = df_stats["model_unique"].unique() if "model_unique" in df_stats.columns else []

    rows = []
    for model_unique in model_uniques:
        model_stats = (
            df_stats[df_stats["model_unique"] == model_unique]
            if "model_unique" in df_stats.columns
            else df_stats
        )
        model_coefs = (
            df_coefs[df_coefs["model_unique"] == model_unique]
            if "model_unique" in df_coefs.columns
            else df_coefs
        )

        row = {"model_unique": model_unique}

        # Get formula if available
        if "formula" in model_stats.columns:
            row["formula"] = model_stats["formula"].iloc[0] if len(model_stats) > 0 else ""

        # Extract metrics by split
        for _, stat_row in model_stats.iterrows():
            if "metric" in stat_row and "value" in stat_row and "split" in stat_row:
                metric_name = f"{stat_row['split']}_{stat_row['metric']}"
                row[metric_name] = stat_row["value"]

        # Add max p-value
        if "p_value" in model_coefs.columns and len(model_coefs) > 0:
            row["max_p_value"] = model_coefs["p_value"].max()

        rows.append(row)

    if not rows:
        return dash_table.DataTable(data=[], columns=[])

    df = pd.DataFrame(rows)

    # Filter to selected columns that exist
    available_cols = [c for c in selected_metrics if c in df.columns]
    if not available_cols:
        available_cols = df.columns.tolist()

    display_df = df[available_cols].copy()

    # Round numeric columns
    for col in display_df.select_dtypes(include=["number"]).columns:
        display_df[col] = display_df[col].round(4)

    columns = [{"name": col.replace("_", " ").title(), "id": col} for col in available_cols]

    # Create heatmap conditional formatting for numeric columns
    numeric_cols = display_df.select_dtypes(include=["number"]).columns.tolist()
    # Exclude model identifier columns from heatmap
    numeric_cols = [c for c in numeric_cols if c not in ["model_unique", "formula"]]

    style_data_conditional = []
    if numeric_cols:
        style_data_conditional = create_heatmap_style_conditions(
            display_df,
            numeric_cols,
            reverse_cols=None,  # Auto-detect based on metric name
            per_column=True,
        )

    # Get theme styles
    theme_styles = get_datatable_styles(theme)

    return dash_table.DataTable(
        data=display_df.to_dict("records"),
        columns=columns,
        style_table={**theme_styles["style_table"], "maxHeight": "400px", "overflowY": "auto"},
        style_cell={
            **theme_styles["style_cell"],
            "textAlign": "left",
            "fontSize": "10px",
            "minWidth": "80px",
            "maxWidth": "200px",
            "overflow": "hidden",
            "textOverflow": "ellipsis",
        },
        style_cell_conditional=[
            {"if": {"column_id": "model_unique"}, "minWidth": "300px", "maxWidth": "450px"},
        ],
        style_header=theme_styles["style_header"],
        style_data_conditional=style_data_conditional,
        sort_action="native",
        filter_action="native",
    )


def create_dynamic_metrics_table(
    outputs: pd.DataFrame,
    metric_name: str = "rmse",
    date_freq: str = "Y",
    format_type: str = "wide",
    theme: str = "emerald_dark",
) -> dash_table.DataTable:
    """
    Create dynamic metrics table with conditional formatting.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    metric_name : str
        Metric to calculate
    date_freq : str
        Date aggregation frequency
    format_type : str
        Format type: 'wide' (periods as columns) or 'long' (stacked rows)
    theme : str, default 'emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    dash_table.DataTable
        Metrics table with heatmap formatting
    """
    from py_visualize.dash.utils.metrics import calculate_dynamic_metrics
    from py_visualize.dash.themes import get_datatable_styles

    if outputs.empty:
        return dash_table.DataTable(data=[], columns=[])

    # Calculate metrics
    metrics_df = calculate_dynamic_metrics(outputs, metric_name, date_freq)

    if metrics_df.empty:
        return dash_table.DataTable(data=[], columns=[])

    # Handle long format - melt wide table into stacked rows
    if format_type == "long":
        # Identify non-metric columns (e.g., 'model', 'model_unique')
        id_vars = [
            c
            for c in metrics_df.columns
            if not metrics_df[c].dtype in ["float64", "float32", "int64", "int32"]
            or c in ["model", "model_unique"]
        ]
        if not id_vars:
            id_vars = [metrics_df.columns[0]]  # Use first column as ID
        value_vars = [c for c in metrics_df.columns if c not in id_vars]

        if value_vars:
            metrics_df = metrics_df.melt(
                id_vars=id_vars, value_vars=value_vars, var_name="period", value_name=metric_name
            )
            # Sort by id_vars and period
            sort_cols = id_vars + ["period"]
            metrics_df = metrics_df.sort_values(sort_cols).reset_index(drop=True)

    # Round values
    for col in metrics_df.select_dtypes(include=["number"]).columns:
        metrics_df[col] = metrics_df[col].round(2)

    columns = [{"name": str(col), "id": str(col)} for col in metrics_df.columns]

    # Create conditional formatting rules using heatmap helper
    numeric_cols = metrics_df.select_dtypes(include=["number"]).columns.tolist()

    if not numeric_cols:
        return dash_table.DataTable(data=metrics_df.to_dict("records"), columns=columns)

    # Use per-column heatmap coloring with auto-detection of reverse metrics
    style_data_conditional = create_heatmap_style_conditions(
        metrics_df,
        numeric_cols,
        reverse_cols=None,  # Auto-detect based on metric name
        per_column=True,
    )

    # Get theme styles
    theme_styles = get_datatable_styles(theme)

    return dash_table.DataTable(
        data=metrics_df.to_dict("records"),
        columns=columns,
        style_table={**theme_styles["style_table"], "maxHeight": "400px", "overflowY": "auto"},
        style_cell={
            **theme_styles["style_cell"],
            "textAlign": "center",
            "fontSize": "10px",
            "minWidth": "60px",
        },
        style_header=theme_styles["style_header"],
        style_data_conditional=style_data_conditional,
        sort_action="native",
    )
