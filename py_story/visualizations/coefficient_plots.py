"""
Coefficient visualization plots.

Provides forest plots, dot plots, and coefficient comparison visualizations
with confidence intervals and statistical significance indicators.
"""

from typing import Optional, List, Dict, Union, TYPE_CHECKING
import pandas as pd
import numpy as np

if TYPE_CHECKING:
    import plotly.graph_objects as go


def plot_coefficient_forest(
    coefficients_df: pd.DataFrame,
    title: str = "Coefficient Forest Plot",
    height: int = 500,
    width: int = 800,
    show_significance: bool = True,
    show_vif: bool = True,
    alpha: float = 0.05,
    reference_line: float = 0.0,
    color_significant: str = "#2980B9",
    color_nonsignificant: str = "#95A5A6",
    sort_by: str = "abs_coefficient",
) -> "go.Figure":
    """
    Create coefficient forest plot with confidence intervals.

    Shows coefficient estimates as dots with horizontal CI bars.
    Includes significance stars and VIF indicators for multicollinearity.

    Parameters
    ----------
    coefficients_df : pd.DataFrame
        Coefficients DataFrame from extract_outputs()[1]
        Required columns: variable, coefficient
        Optional columns: std_error, p_value, conf_low, conf_high, vif
    title : str
        Plot title
    height : int
        Plot height in pixels
    width : int
        Plot width in pixels
    show_significance : bool
        Whether to show significance stars (*, **, ***)
    show_vif : bool
        Whether to show VIF indicators for multicollinearity
    alpha : float
        Significance level (default: 0.05)
    reference_line : float
        Reference line value (default: 0.0)
    color_significant : str
        Color for significant coefficients
    color_nonsignificant : str
        Color for non-significant coefficients
    sort_by : str
        Sort order: 'abs_coefficient', 'coefficient', 'p_value', 'name'

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive forest plot

    Examples
    --------
    >>> outputs, coeffs, stats = fit.extract_outputs()
    >>> fig = plot_coefficient_forest(coeffs)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError(
            "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
        )

    df = coefficients_df.copy()

    # Handle both column naming conventions: 'term'/'estimate' vs 'variable'/'coefficient'
    if "term" in df.columns and "variable" not in df.columns:
        df = df.rename(columns={"term": "variable"})
    if "estimate" in df.columns and "coefficient" not in df.columns:
        df = df.rename(columns={"estimate": "coefficient"})

    # Determine intercept column name
    intercept_name = "Intercept"
    if "variable" in df.columns:
        if "Intercept" in df["variable"].values:
            intercept_name = "Intercept"
        elif "(Intercept)" in df["variable"].values:
            intercept_name = "(Intercept)"

    # Filter out intercept for clarity
    df = df[df["variable"] != intercept_name].copy()

    if len(df) == 0:
        raise ValueError("No coefficients to plot (only Intercept found)")

    # Ensure required columns
    if "coefficient" not in df.columns:
        raise ValueError("coefficients_df must have 'coefficient' or 'estimate' column")

    # Calculate confidence intervals if not present
    if "conf_low" not in df.columns or "conf_high" not in df.columns:
        if "std_error" in df.columns:
            from scipy import stats as scipy_stats

            z_critical = scipy_stats.norm.ppf(1 - alpha / 2)
            df["conf_low"] = df["coefficient"] - z_critical * df["std_error"]
            df["conf_high"] = df["coefficient"] + z_critical * df["std_error"]
        else:
            # No CI available
            df["conf_low"] = df["coefficient"]
            df["conf_high"] = df["coefficient"]

    # Add significance stars
    if show_significance and "p_value" in df.columns:

        def get_stars(p):
            if pd.isna(p):
                return ""
            elif p < 0.001:
                return " ***"
            elif p < 0.01:
                return " **"
            elif p < 0.05:
                return " *"
            else:
                return ""

        df["stars"] = df["p_value"].apply(get_stars)
    else:
        df["stars"] = ""

    # Add VIF indicator
    if show_vif and "vif" in df.columns:

        def get_vif_indicator(vif):
            if pd.isna(vif):
                return ""
            elif vif > 10:
                return " [VIF: {:.1f}]".format(vif)
            elif vif > 5:
                return " [VIF: {:.1f}]".format(vif)
            else:
                return ""

        df["vif_indicator"] = df["vif"].apply(get_vif_indicator)
    else:
        df["vif_indicator"] = ""

    # Sort coefficients
    if sort_by == "abs_coefficient":
        df["abs_coef"] = df["coefficient"].abs()
        df = df.sort_values("abs_coef", ascending=True)
    elif sort_by == "coefficient":
        df = df.sort_values("coefficient", ascending=True)
    elif sort_by == "p_value" and "p_value" in df.columns:
        df = df.sort_values("p_value", ascending=False)
    else:
        df = df.sort_values("variable", ascending=True)

    # Determine colors based on significance
    if "p_value" in df.columns:
        colors = [color_significant if p < alpha else color_nonsignificant for p in df["p_value"]]
    else:
        colors = [color_significant] * len(df)

    # Create labels with stars and VIF
    labels = [
        f"{var}{stars}{vif}"
        for var, stars, vif in zip(df["variable"], df["stars"], df["vif_indicator"])
    ]

    # Create figure
    fig = go.Figure()

    # Add reference line at 0
    fig.add_shape(
        type="line",
        x0=reference_line,
        x1=reference_line,
        y0=-0.5,
        y1=len(df) - 0.5,
        line=dict(color="#BDC3C7", width=2, dash="dash"),
        layer="below",
    )

    # Add error bars (confidence intervals)
    fig.add_trace(
        go.Scatter(
            x=df["coefficient"],
            y=labels,
            mode="markers",
            marker=dict(size=12, color=colors, symbol="circle", line=dict(width=1, color="white")),
            error_x=dict(
                type="data",
                symmetric=False,
                array=df["conf_high"] - df["coefficient"],
                arrayminus=df["coefficient"] - df["conf_low"],
                color="rgba(0,0,0,0.4)",
                thickness=2,
                width=6,
            ),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Coefficient: %{x:.4f}<br>"
                "CI: [%{customdata[0]:.4f}, %{customdata[1]:.4f}]"
                "<extra></extra>"
            ),
            customdata=list(zip(df["conf_low"], df["conf_high"])),
            showlegend=False,
        )
    )

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50"), x=0.5, xanchor="center"),
        xaxis=dict(
            title=dict(text="Coefficient Value", font=dict(size=14, color="#34495E")),
            gridcolor="rgba(0,0,0,0.1)",
            zeroline=True,
            zerolinecolor="#BDC3C7",
            zerolinewidth=2,
        ),
        yaxis=dict(title="", tickfont=dict(size=11)),
        height=max(height, len(df) * 35 + 100),
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="white",
        hovermode="closest",
        margin=dict(l=200, r=50, t=80, b=60),
    )

    # Add legend annotations
    legend_text = []
    if show_significance:
        legend_text.append("Significance: * p<0.05, ** p<0.01, *** p<0.001")
    if show_vif and "vif" in coefficients_df.columns:
        legend_text.append("VIF > 5 indicates multicollinearity concern")

    if legend_text:
        fig.add_annotation(
            text="<br>".join(legend_text),
            xref="paper",
            yref="paper",
            x=0.5,
            y=-0.12,
            showarrow=False,
            font=dict(size=10, color="#7F8C8D"),
            xanchor="center",
        )

    return fig


def plot_coefficient_comparison(
    coefficients_dict: Dict[str, pd.DataFrame],
    title: str = "Coefficient Comparison Across Models",
    height: int = 600,
    width: int = 1000,
    normalize: bool = False,
) -> "go.Figure":
    """
    Compare coefficients across multiple models.

    Creates a grouped dot plot showing how coefficients differ across
    different model specifications or types.

    Parameters
    ----------
    coefficients_dict : dict
        Mapping of model_id → coefficients DataFrame
    title : str
        Plot title
    height : int
        Plot height in pixels
    width : int
        Plot width in pixels
    normalize : bool
        Whether to normalize coefficients to 0-1 scale

    Returns
    -------
    plotly.graph_objects.Figure
        Grouped comparison plot

    Examples
    --------
    >>> coef_dict = {
    ...     'full_model': full_fit.extract_outputs()[1],
    ...     'reduced_model': reduced_fit.extract_outputs()[1]
    ... }
    >>> fig = plot_coefficient_comparison(coef_dict)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("Plotly required")

    # Normalize column names for all DataFrames
    normalized_dict = {}
    for model_id, df in coefficients_dict.items():
        df = df.copy()
        if "term" in df.columns and "variable" not in df.columns:
            df = df.rename(columns={"term": "variable"})
        if "estimate" in df.columns and "coefficient" not in df.columns:
            df = df.rename(columns={"estimate": "coefficient"})
        normalized_dict[model_id] = df
    coefficients_dict = normalized_dict

    # Collect all unique variables
    all_vars = set()
    for df in coefficients_dict.values():
        vars_in_df = df[~df["variable"].isin(["Intercept", "(Intercept)"])]["variable"].tolist()
        all_vars.update(vars_in_df)

    all_vars = sorted(list(all_vars))

    # Color palette
    colors = [
        "#3498DB",
        "#E74C3C",
        "#2ECC71",
        "#F39C12",
        "#9B59B6",
        "#1ABC9C",
        "#E67E22",
        "#34495E",
    ]

    fig = go.Figure()

    # Add reference line
    fig.add_shape(
        type="line",
        x0=0,
        x1=0,
        y0=-0.5,
        y1=len(all_vars) - 0.5,
        line=dict(color="#BDC3C7", width=2, dash="dash"),
        layer="below",
    )

    # Add traces for each model
    for idx, (model_id, df) in enumerate(coefficients_dict.items()):
        df = df[~df["variable"].isin(["Intercept", "(Intercept)"])].copy()

        # Build coefficient lookup
        coef_lookup = dict(zip(df["variable"], df["coefficient"]))

        # Get coefficients for all variables
        coefficients = []
        for var in all_vars:
            coef = coef_lookup.get(var, np.nan)
            if normalize and not pd.isna(coef):
                max_coef = df["coefficient"].abs().max()
                if max_coef > 0:
                    coef = coef / max_coef
            coefficients.append(coef)

        # Offset y-position for grouped display
        y_offset = (idx - len(coefficients_dict) / 2 + 0.5) * 0.15
        y_positions = [i + y_offset for i in range(len(all_vars))]

        fig.add_trace(
            go.Scatter(
                x=coefficients,
                y=y_positions,
                mode="markers",
                name=model_id,
                marker=dict(size=10, color=colors[idx % len(colors)], symbol="circle"),
                hovertemplate=(
                    f"<b>{model_id}</b><br>"
                    "Variable: %{text}<br>"
                    "Coefficient: %{x:.4f}"
                    "<extra></extra>"
                ),
                text=all_vars,
            )
        )

    # Update layout
    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50"), x=0.5, xanchor="center"),
        xaxis=dict(
            title=dict(
                text="Coefficient Value" + (" (Normalized)" if normalize else ""),
                font=dict(size=14, color="#34495E"),
            ),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(
            tickmode="array", tickvals=list(range(len(all_vars))), ticktext=all_vars, title=""
        ),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="closest",
    )

    return fig


def plot_vif_chart(
    coefficients_df: pd.DataFrame,
    title: str = "Variance Inflation Factor (VIF)",
    height: int = 400,
    width: int = 600,
    threshold_warning: float = 5.0,
    threshold_severe: float = 10.0,
) -> "go.Figure":
    """
    Create VIF bar chart for multicollinearity detection.

    Parameters
    ----------
    coefficients_df : pd.DataFrame
        Coefficients DataFrame with 'vif' column
    title : str
        Plot title
    height : int
        Plot height
    width : int
        Plot width
    threshold_warning : float
        VIF threshold for warning (yellow)
    threshold_severe : float
        VIF threshold for severe (red)

    Returns
    -------
    plotly.graph_objects.Figure
        VIF bar chart

    Examples
    --------
    >>> _, coeffs, _ = fit.extract_outputs()
    >>> fig = plot_vif_chart(coeffs)
    >>> fig.show()
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("Plotly required")

    df = coefficients_df.copy()

    # Handle both column naming conventions: 'term'/'estimate' vs 'variable'/'coefficient'
    if "term" in df.columns and "variable" not in df.columns:
        df = df.rename(columns={"term": "variable"})
    if "estimate" in df.columns and "coefficient" not in df.columns:
        df = df.rename(columns={"estimate": "coefficient"})

    df = df[~df["variable"].isin(["Intercept", "(Intercept)"])].copy()

    if "vif" not in df.columns:
        raise ValueError("coefficients_df must have 'vif' column")

    df = df.dropna(subset=["vif"])
    df = df.sort_values("vif", ascending=True)

    # Assign colors based on thresholds
    colors = []
    for vif in df["vif"]:
        if vif >= threshold_severe:
            colors.append("#E74C3C")  # Red
        elif vif >= threshold_warning:
            colors.append("#F39C12")  # Yellow/Orange
        else:
            colors.append("#27AE60")  # Green

    fig = go.Figure()

    # Add threshold lines
    fig.add_shape(
        type="line",
        x0=threshold_warning,
        x1=threshold_warning,
        y0=-0.5,
        y1=len(df) - 0.5,
        line=dict(color="#F39C12", width=2, dash="dot"),
        layer="below",
    )
    fig.add_shape(
        type="line",
        x0=threshold_severe,
        x1=threshold_severe,
        y0=-0.5,
        y1=len(df) - 0.5,
        line=dict(color="#E74C3C", width=2, dash="dot"),
        layer="below",
    )

    # Add bars
    fig.add_trace(
        go.Bar(
            x=df["vif"],
            y=df["variable"],
            orientation="h",
            marker=dict(color=colors),
            hovertemplate=("<b>%{y}</b><br>" "VIF: %{x:.2f}" "<extra></extra>"),
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#2C3E50"), x=0.5, xanchor="center"),
        xaxis=dict(
            title=dict(text="VIF Score", font=dict(size=14, color="#34495E")),
            gridcolor="rgba(0,0,0,0.1)",
        ),
        yaxis=dict(title=""),
        height=height,
        width=width,
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
    )

    # Add annotations
    fig.add_annotation(
        text=f"Warning threshold: VIF > {threshold_warning}  |  Severe: VIF > {threshold_severe}",
        xref="paper",
        yref="paper",
        x=0.5,
        y=-0.15,
        showarrow=False,
        font=dict(size=10, color="#7F8C8D"),
        xanchor="center",
    )

    return fig
