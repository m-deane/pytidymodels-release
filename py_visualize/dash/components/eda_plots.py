"""EDA plot components for the dashboard."""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Optional, List

from py_visualize.dash.components.plots import apply_theme, MODEL_COLORS

# ============================================================================
# BEGINNER PLOTS
# ============================================================================


def create_eda_histogram(
    data: pd.DataFrame,
    x_var: str,
    color_var: Optional[str] = None,
    facet_var: Optional[str] = None,
    nbins: int = 30,
    height: int = 550,
) -> go.Figure:
    """
    Create a histogram for exploring variable distributions.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Variable to plot on X-axis
    color_var : str, optional
        Variable for color grouping
    facet_var : str, optional
        Variable for faceting (small multiples)
    nbins : int
        Number of bins
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variable selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        if facet_var and facet_var in data.columns:
            fig = px.histogram(
                data,
                x=x_var,
                color=color_var if color_var and color_var in data.columns else None,
                facet_col=facet_var,
                facet_col_wrap=3,
                nbins=nbins,
                title=f"Distribution of {x_var}",
                height=height,
                color_discrete_sequence=MODEL_COLORS,
            )
        else:
            fig = px.histogram(
                data,
                x=x_var,
                color=color_var if color_var and color_var in data.columns else None,
                nbins=nbins,
                title=f"Distribution of {x_var}",
                height=height,
                color_discrete_sequence=MODEL_COLORS,
            )

        fig.update_layout(
            bargap=0.05,
            xaxis_title=x_var,
            yaxis_title="Count",
        )

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating histogram: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_bar(
    data: pd.DataFrame,
    x_var: str,
    y_var: Optional[str] = None,
    color_var: Optional[str] = None,
    facet_var: Optional[str] = None,
    agg_func: str = "mean",
    height: int = 550,
) -> go.Figure:
    """
    Create a bar chart for categorical data.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Categorical variable for X-axis
    y_var : str, optional
        Numeric variable for Y-axis (if None, uses count)
    color_var : str, optional
        Variable for color grouping
    facet_var : str, optional
        Variable for faceting
    agg_func : str
        Aggregation function ('mean', 'sum', 'count', 'median')
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variable selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        if y_var and y_var in data.columns:
            # Aggregate data
            group_cols = [x_var]
            if color_var and color_var in data.columns:
                group_cols.append(color_var)
            if facet_var and facet_var in data.columns:
                group_cols.append(facet_var)

            if agg_func == "count":
                agg_data = data.groupby(group_cols).size().reset_index(name=y_var)
            else:
                agg_data = data.groupby(group_cols)[y_var].agg(agg_func).reset_index()

            if facet_var and facet_var in data.columns:
                fig = px.bar(
                    agg_data,
                    x=x_var,
                    y=y_var,
                    color=color_var if color_var and color_var in agg_data.columns else None,
                    facet_col=facet_var,
                    facet_col_wrap=3,
                    title=f"{agg_func.title()} of {y_var} by {x_var}",
                    height=height,
                    color_discrete_sequence=MODEL_COLORS,
                )
            else:
                fig = px.bar(
                    agg_data,
                    x=x_var,
                    y=y_var,
                    color=color_var if color_var and color_var in agg_data.columns else None,
                    title=f"{agg_func.title()} of {y_var} by {x_var}",
                    height=height,
                    color_discrete_sequence=MODEL_COLORS,
                )
        else:
            # Count plot
            count_data = data[x_var].value_counts().reset_index()
            count_data.columns = [x_var, "Count"]

            fig = px.bar(
                count_data,
                x=x_var,
                y="Count",
                title=f"Count by {x_var}",
                height=height,
                color_discrete_sequence=MODEL_COLORS,
            )

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating bar chart: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_line(
    data: pd.DataFrame,
    x_var: str,
    y_var: str,
    color_var: Optional[str] = None,
    facet_var: Optional[str] = None,
    height: int = 550,
) -> go.Figure:
    """
    Create a line chart for time series or sequential data.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Variable for X-axis (typically date or sequence)
    y_var : str
        Variable for Y-axis
    color_var : str, optional
        Variable for color grouping
    facet_var : str, optional
        Variable for faceting
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns or y_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variables selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        # Sort by x variable for proper line plots
        plot_data = data.sort_values(x_var)

        if facet_var and facet_var in data.columns:
            fig = px.line(
                plot_data,
                x=x_var,
                y=y_var,
                color=color_var if color_var and color_var in data.columns else None,
                facet_col=facet_var,
                facet_col_wrap=3,
                title=f"{y_var} over {x_var}",
                height=height,
                color_discrete_sequence=MODEL_COLORS,
            )
        else:
            fig = px.line(
                plot_data,
                x=x_var,
                y=y_var,
                color=color_var if color_var and color_var in data.columns else None,
                title=f"{y_var} over {x_var}",
                height=height,
                color_discrete_sequence=MODEL_COLORS,
            )

        fig.update_traces(line=dict(width=2))

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating line chart: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_scatter(
    data: pd.DataFrame,
    x_var: str,
    y_var: str,
    color_var: Optional[str] = None,
    size_var: Optional[str] = None,
    facet_var: Optional[str] = None,
    trendline: Optional[str] = None,
    height: int = 550,
) -> go.Figure:
    """
    Create a scatter plot for exploring relationships between variables.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Variable for X-axis
    y_var : str
        Variable for Y-axis
    color_var : str, optional
        Variable for color coding
    size_var : str, optional
        Variable for point size
    facet_var : str, optional
        Variable for faceting
    trendline : str, optional
        Trendline type ('ols', 'lowess', None)
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns or y_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variables selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        kwargs = {
            "data_frame": data,
            "x": x_var,
            "y": y_var,
            "title": f"{y_var} vs {x_var}",
            "height": height,
            "color_discrete_sequence": MODEL_COLORS,
        }

        if color_var and color_var in data.columns:
            kwargs["color"] = color_var
        if size_var and size_var in data.columns:
            kwargs["size"] = size_var
        if facet_var and facet_var in data.columns:
            kwargs["facet_col"] = facet_var
            kwargs["facet_col_wrap"] = 3
        if trendline:
            kwargs["trendline"] = trendline

        fig = px.scatter(**kwargs)

        fig.update_traces(marker=dict(opacity=0.7))

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating scatter plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_box(
    data: pd.DataFrame,
    x_var: Optional[str] = None,
    y_var: str = None,
    color_var: Optional[str] = None,
    facet_var: Optional[str] = None,
    show_points: bool = False,
    height: int = 550,
) -> go.Figure:
    """
    Create a box plot for exploring distributions.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str, optional
        Categorical variable for X-axis grouping
    y_var : str
        Numeric variable for Y-axis
    color_var : str, optional
        Variable for color grouping
    facet_var : str, optional
        Variable for faceting
    show_points : bool
        Whether to show individual points
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    # Use y_var if provided, otherwise use x_var
    value_var = y_var if y_var and y_var in data.columns else x_var

    if value_var is None or value_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="Please select a numeric variable", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        points = "all" if show_points else "outliers"

        kwargs = {
            "data_frame": data,
            "y": value_var,
            "title": f"Distribution of {value_var}",
            "height": height,
            "color_discrete_sequence": MODEL_COLORS,
            "points": points,
        }

        if x_var and x_var in data.columns and x_var != value_var:
            kwargs["x"] = x_var
            kwargs["title"] = f"{value_var} by {x_var}"
        if color_var and color_var in data.columns:
            kwargs["color"] = color_var
        if facet_var and facet_var in data.columns:
            kwargs["facet_col"] = facet_var
            kwargs["facet_col_wrap"] = 3

        fig = px.box(**kwargs)

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating box plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


# ============================================================================
# INTERMEDIATE PLOTS
# ============================================================================


def create_eda_violin(
    data: pd.DataFrame,
    x_var: Optional[str] = None,
    y_var: str = None,
    color_var: Optional[str] = None,
    facet_var: Optional[str] = None,
    show_box: bool = True,
    height: int = 550,
) -> go.Figure:
    """
    Create a violin plot for exploring distributions with density.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str, optional
        Categorical variable for X-axis grouping
    y_var : str
        Numeric variable for Y-axis
    color_var : str, optional
        Variable for color grouping
    facet_var : str, optional
        Variable for faceting
    show_box : bool
        Whether to show box plot inside violin
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    value_var = y_var if y_var and y_var in data.columns else x_var

    if value_var is None or value_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="Please select a numeric variable", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        kwargs = {
            "data_frame": data,
            "y": value_var,
            "title": f"Distribution of {value_var}",
            "height": height,
            "color_discrete_sequence": MODEL_COLORS,
            "box": show_box,
        }

        if x_var and x_var in data.columns and x_var != value_var:
            kwargs["x"] = x_var
            kwargs["title"] = f"{value_var} by {x_var}"
        if color_var and color_var in data.columns:
            kwargs["color"] = color_var
        if facet_var and facet_var in data.columns:
            kwargs["facet_col"] = facet_var
            kwargs["facet_col_wrap"] = 3

        fig = px.violin(**kwargs)

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating violin plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_density(
    data: pd.DataFrame,
    x_var: str,
    color_var: Optional[str] = None,
    facet_var: Optional[str] = None,
    height: int = 550,
) -> go.Figure:
    """
    Create a density (KDE) plot for exploring distributions.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Variable to plot
    color_var : str, optional
        Variable for color grouping
    facet_var : str, optional
        Variable for faceting
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variable selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        # Use histogram with marginal='violin' as KDE approximation
        # Or create custom KDE using scipy
        from scipy import stats

        fig = go.Figure()

        if color_var and color_var in data.columns:
            groups = data[color_var].unique()
            for i, group in enumerate(groups):
                group_data = data[data[color_var] == group][x_var].dropna()
                if len(group_data) > 1:
                    kde = stats.gaussian_kde(group_data)
                    x_range = np.linspace(group_data.min(), group_data.max(), 200)
                    fig.add_trace(
                        go.Scatter(
                            x=x_range,
                            y=kde(x_range),
                            mode="lines",
                            name=str(group),
                            line=dict(color=MODEL_COLORS[i % len(MODEL_COLORS)], width=2),
                            fill="tozeroy",
                            opacity=0.3,
                        )
                    )
        else:
            values = data[x_var].dropna()
            if len(values) > 1:
                kde = stats.gaussian_kde(values)
                x_range = np.linspace(values.min(), values.max(), 200)
                fig.add_trace(
                    go.Scatter(
                        x=x_range,
                        y=kde(x_range),
                        mode="lines",
                        name=x_var,
                        line=dict(color=MODEL_COLORS[0], width=2),
                        fill="tozeroy",
                    )
                )

        fig.update_layout(
            title=f"Density Plot of {x_var}",
            xaxis_title=x_var,
            yaxis_title="Density",
            height=height,
        )

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating density plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_heatmap(
    data: pd.DataFrame,
    variables: Optional[List[str]] = None,
    method: str = "pearson",
    height: int = 550,
) -> go.Figure:
    """
    Create a correlation heatmap.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    variables : list, optional
        List of variables to include (default: all numeric)
    method : str
        Correlation method ('pearson', 'spearman', 'kendall')
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        # Get numeric columns
        numeric_data = data.select_dtypes(include=["number"])

        if variables:
            numeric_data = numeric_data[[c for c in variables if c in numeric_data.columns]]

        if numeric_data.empty or len(numeric_data.columns) < 2:
            fig = go.Figure()
            fig.add_annotation(
                text="Need at least 2 numeric variables for correlation", showarrow=False
            )
            fig.update_layout(height=height)
            return apply_theme(fig)

        # Calculate correlation matrix
        corr_matrix = numeric_data.corr(method=method)

        fig = go.Figure(
            data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns,
                y=corr_matrix.columns,
                colorscale="RdBu_r",
                zmid=0,
                text=np.round(corr_matrix.values, 2),
                texttemplate="%{text}",
                textfont={"size": 10},
                hovertemplate="%{x} vs %{y}<br>Correlation: %{z:.3f}<extra></extra>",
            )
        )

        fig.update_layout(
            title=f"Correlation Heatmap ({method.title()})",
            height=height,
            xaxis=dict(side="bottom"),
        )

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating heatmap: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_pairplot(
    data: pd.DataFrame,
    variables: Optional[List[str]] = None,
    color_var: Optional[str] = None,
    max_vars: int = 5,
    height: int = 700,
) -> go.Figure:
    """
    Create a pair plot (scatterplot matrix).

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    variables : list, optional
        List of variables to include
    color_var : str, optional
        Variable for color coding
    max_vars : int
        Maximum number of variables to include
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        # Get numeric columns
        numeric_cols = data.select_dtypes(include=["number"]).columns.tolist()

        if variables:
            plot_vars = [v for v in variables if v in numeric_cols][:max_vars]
        else:
            plot_vars = numeric_cols[:max_vars]

        if len(plot_vars) < 2:
            fig = go.Figure()
            fig.add_annotation(text="Need at least 2 numeric variables", showarrow=False)
            fig.update_layout(height=height)
            return apply_theme(fig)

        # Create dimensions for splom
        dimensions = [dict(label=col, values=data[col]) for col in plot_vars]

        if color_var and color_var in data.columns:
            # Map color values to numeric for colorscale
            color_values = pd.Categorical(data[color_var]).codes
            fig = go.Figure(
                data=go.Splom(
                    dimensions=dimensions,
                    marker=dict(
                        color=color_values,
                        colorscale="Viridis",
                        size=5,
                        opacity=0.6,
                        showscale=True,
                        colorbar=dict(title=color_var),
                    ),
                    diagonal_visible=False,
                    showupperhalf=False,
                )
            )
        else:
            fig = go.Figure(
                data=go.Splom(
                    dimensions=dimensions,
                    marker=dict(
                        color=MODEL_COLORS[0],
                        size=5,
                        opacity=0.6,
                    ),
                    diagonal_visible=False,
                    showupperhalf=False,
                )
            )

        fig.update_layout(
            title="Pair Plot (Scatterplot Matrix)",
            height=height,
            width=height,  # Keep square aspect ratio
        )

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating pair plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_strip(
    data: pd.DataFrame,
    x_var: Optional[str] = None,
    y_var: str = None,
    color_var: Optional[str] = None,
    facet_var: Optional[str] = None,
    height: int = 550,
) -> go.Figure:
    """
    Create a strip plot (jittered scatter for categorical data).

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str, optional
        Categorical variable for X-axis grouping
    y_var : str
        Numeric variable for Y-axis
    color_var : str, optional
        Variable for color grouping
    facet_var : str, optional
        Variable for faceting
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    value_var = y_var if y_var and y_var in data.columns else x_var

    if value_var is None or value_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="Please select a numeric variable", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        kwargs = {
            "data_frame": data,
            "y": value_var,
            "title": f"Strip Plot of {value_var}",
            "height": height,
            "color_discrete_sequence": MODEL_COLORS,
        }

        if x_var and x_var in data.columns and x_var != value_var:
            kwargs["x"] = x_var
            kwargs["title"] = f"{value_var} by {x_var}"
        if color_var and color_var in data.columns:
            kwargs["color"] = color_var
        if facet_var and facet_var in data.columns:
            kwargs["facet_col"] = facet_var
            kwargs["facet_col_wrap"] = 3

        fig = px.strip(**kwargs)

        fig.update_traces(marker=dict(size=6, opacity=0.7))

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating strip plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


# ============================================================================
# ADVANCED PLOTS
# ============================================================================


def create_eda_regression(
    data: pd.DataFrame,
    x_var: str,
    y_var: str,
    color_var: Optional[str] = None,
    facet_var: Optional[str] = None,
    height: int = 550,
) -> go.Figure:
    """
    Create a regression plot with trendline and confidence bands.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Variable for X-axis
    y_var : str
        Variable for Y-axis
    color_var : str, optional
        Variable for color coding
    facet_var : str, optional
        Variable for faceting
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns or y_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variables selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        kwargs = {
            "data_frame": data,
            "x": x_var,
            "y": y_var,
            "title": f"Regression: {y_var} vs {x_var}",
            "height": height,
            "color_discrete_sequence": MODEL_COLORS,
            "trendline": "ols",
        }

        if color_var and color_var in data.columns:
            kwargs["color"] = color_var
        if facet_var and facet_var in data.columns:
            kwargs["facet_col"] = facet_var
            kwargs["facet_col_wrap"] = 3

        fig = px.scatter(**kwargs)

        fig.update_traces(marker=dict(opacity=0.6))

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating regression plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_residual(
    data: pd.DataFrame,
    x_var: str,
    y_var: str,
    height: int = 550,
) -> go.Figure:
    """
    Create a residual plot from simple linear regression.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Predictor variable
    y_var : str
        Response variable
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns or y_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variables selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        # Perform simple linear regression
        clean_data = data[[x_var, y_var]].dropna()

        if len(clean_data) < 3:
            fig = go.Figure()
            fig.add_annotation(text="Need at least 3 data points", showarrow=False)
            fig.update_layout(height=height)
            return apply_theme(fig)

        x = clean_data[x_var].values
        y = clean_data[y_var].values

        # Fit OLS
        coeffs = np.polyfit(x, y, 1)
        fitted = np.polyval(coeffs, x)
        residuals = y - fitted

        fig = go.Figure()

        # Scatter of residuals
        fig.add_trace(
            go.Scatter(
                x=fitted,
                y=residuals,
                mode="markers",
                marker=dict(color=MODEL_COLORS[0], size=8, opacity=0.7),
                name="Residuals",
            )
        )

        # Zero line
        fig.add_hline(y=0, line_dash="dash", line_color="red", line_width=1)

        # Add LOWESS smoother
        if len(residuals) > 10:
            try:
                from scipy.signal import savgol_filter

                sorted_idx = np.argsort(fitted)
                x_sorted = fitted[sorted_idx]
                y_sorted = residuals[sorted_idx]

                window = min(51, len(y_sorted) // 2 * 2 + 1)
                if window >= 5:
                    y_smooth = savgol_filter(y_sorted, window, 3)
                    fig.add_trace(
                        go.Scatter(
                            x=x_sorted,
                            y=y_smooth,
                            mode="lines",
                            line=dict(color="#f59e0b", width=2),
                            name="Smoother",
                        )
                    )
            except Exception:
                pass

        fig.update_layout(
            title=f"Residual Plot: {y_var} ~ {x_var}",
            xaxis_title="Fitted Values",
            yaxis_title="Residuals",
            height=height,
        )

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating residual plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_qq(
    data: pd.DataFrame,
    x_var: str,
    height: int = 550,
) -> go.Figure:
    """
    Create a Q-Q plot for normality assessment.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Variable to assess
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variable selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        from scipy import stats

        values = data[x_var].dropna().values

        if len(values) < 3:
            fig = go.Figure()
            fig.add_annotation(text="Need at least 3 data points", showarrow=False)
            fig.update_layout(height=height)
            return apply_theme(fig)

        # Calculate theoretical quantiles
        sorted_vals = np.sort(values)
        n = len(sorted_vals)
        theoretical_quantiles = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)

        fig = go.Figure()

        # Q-Q points
        fig.add_trace(
            go.Scatter(
                x=theoretical_quantiles,
                y=sorted_vals,
                mode="markers",
                marker=dict(color=MODEL_COLORS[0], size=8, opacity=0.7),
                name="Data",
            )
        )

        # Reference line (45-degree line through Q1 and Q3)
        q1_idx = int(n * 0.25)
        q3_idx = int(n * 0.75)
        slope = (sorted_vals[q3_idx] - sorted_vals[q1_idx]) / (
            theoretical_quantiles[q3_idx] - theoretical_quantiles[q1_idx]
        )
        intercept = sorted_vals[q1_idx] - slope * theoretical_quantiles[q1_idx]

        x_line = np.array([theoretical_quantiles.min(), theoretical_quantiles.max()])
        y_line = slope * x_line + intercept

        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                line=dict(color="red", dash="dash", width=2),
                name="Reference Line",
            )
        )

        fig.update_layout(
            title=f"Q-Q Plot: {x_var}",
            xaxis_title="Theoretical Quantiles",
            yaxis_title="Sample Quantiles",
            height=height,
        )

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating Q-Q plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_joint(
    data: pd.DataFrame,
    x_var: str,
    y_var: str,
    height: int = 600,
) -> go.Figure:
    """
    Create a joint plot with marginal histograms.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Variable for X-axis
    y_var : str
        Variable for Y-axis
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns or y_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variables selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        fig = px.scatter(
            data,
            x=x_var,
            y=y_var,
            marginal_x="histogram",
            marginal_y="histogram",
            title=f"Joint Plot: {y_var} vs {x_var}",
            height=height,
            color_discrete_sequence=MODEL_COLORS,
        )

        fig.update_traces(marker=dict(opacity=0.6, size=6))

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating joint plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_contour(
    data: pd.DataFrame,
    x_var: str,
    y_var: str,
    height: int = 550,
) -> go.Figure:
    """
    Create a 2D contour density plot.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Variable for X-axis
    y_var : str
        Variable for Y-axis
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns or y_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variables selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        fig = px.density_contour(
            data,
            x=x_var,
            y=y_var,
            title=f"2D Density Contour: {y_var} vs {x_var}",
            height=height,
        )

        fig.update_traces(contours_coloring="fill", contours_showlabels=True)

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating contour plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


def create_eda_hexbin(
    data: pd.DataFrame,
    x_var: str,
    y_var: str,
    gridsize: int = 20,
    height: int = 550,
) -> go.Figure:
    """
    Create a hexbin plot for dense data visualization.

    Parameters
    ----------
    data : pd.DataFrame
        Data for plotting
    x_var : str
        Variable for X-axis
    y_var : str
        Variable for Y-axis
    gridsize : int
        Number of hexagons in each direction
    height : int
        Plot height

    Returns
    -------
    go.Figure
        Plotly figure
    """
    if data is None or data.empty or x_var not in data.columns or y_var not in data.columns:
        fig = go.Figure()
        fig.add_annotation(text="No data available or invalid variables selected", showarrow=False)
        fig.update_layout(height=height)
        return apply_theme(fig)

    try:
        fig = px.density_heatmap(
            data,
            x=x_var,
            y=y_var,
            nbinsx=gridsize,
            nbinsy=gridsize,
            title=f"Hexbin Plot: {y_var} vs {x_var}",
            height=height,
            color_continuous_scale="Viridis",
        )

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(text=f"Error creating hexbin plot: {str(e)}", showarrow=False)
        fig.update_layout(height=height)

    return apply_theme(fig)


# ============================================================================
# SUMMARY STATISTICS
# ============================================================================


def create_variable_summary(
    data: pd.DataFrame,
    x_var: Optional[str] = None,
    y_var: Optional[str] = None,
) -> pd.DataFrame:
    """
    Create summary statistics for selected variables.

    Parameters
    ----------
    data : pd.DataFrame
        Data for analysis
    x_var : str, optional
        X variable to summarize
    y_var : str, optional
        Y variable to summarize

    Returns
    -------
    pd.DataFrame
        Summary statistics table
    """
    if data is None or data.empty:
        return pd.DataFrame()

    vars_to_summarize = []
    if x_var and x_var in data.columns:
        vars_to_summarize.append(x_var)
    if y_var and y_var in data.columns and y_var != x_var:
        vars_to_summarize.append(y_var)

    if not vars_to_summarize:
        return pd.DataFrame()

    summary_data = []
    for var in vars_to_summarize:
        series = data[var]

        if pd.api.types.is_numeric_dtype(series):
            summary_data.append(
                {
                    "Variable": var,
                    "Type": "Numeric",
                    "Count": series.count(),
                    "Missing": series.isna().sum(),
                    "Mean": f"{series.mean():.4f}" if series.count() > 0 else "N/A",
                    "Std": f"{series.std():.4f}" if series.count() > 0 else "N/A",
                    "Min": f"{series.min():.4f}" if series.count() > 0 else "N/A",
                    "Max": f"{series.max():.4f}" if series.count() > 0 else "N/A",
                    "Median": f"{series.median():.4f}" if series.count() > 0 else "N/A",
                }
            )
        else:
            summary_data.append(
                {
                    "Variable": var,
                    "Type": "Categorical",
                    "Count": series.count(),
                    "Missing": series.isna().sum(),
                    "Unique": series.nunique(),
                    "Top Value": str(series.mode().iloc[0]) if len(series.mode()) > 0 else "N/A",
                    "Top Freq": (
                        series.value_counts().iloc[0] if len(series.value_counts()) > 0 else "N/A"
                    ),
                }
            )

    return pd.DataFrame(summary_data)
