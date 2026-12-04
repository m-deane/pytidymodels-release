"""
py-tidymodels Model Health Check Dashboard

Main application entry point for the Plotly Dash dashboard.
"""

from dash import Dash, html, dcc, Input, Output
import dash_bootstrap_components as dbc
import pandas as pd
from typing import Optional, Any
import os

from py_visualize.dash.utils.contracts import (
    normalize_coefficient_frame,
    normalize_metric_frame,
)


def create_dashboard(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
    processed_data: Optional[pd.DataFrame] = None,
    cv_results: Optional[pd.DataFrame] = None,
    workflow_results: Optional[Any] = None,
    title: str = "Model Health Check Dashboard",
    debug: bool = False,
    theme_system: Optional[str] = None,
) -> Dash:
    """
    Create the Model Health Check Dashboard application.

    This dashboard provides comprehensive model comparison and performance
    evaluation using outputs from py-tidymodels extract_outputs().

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs from extract_outputs() containing:
        - date: Datetime column
        - actuals: Actual values
        - fitted: Fitted/predicted values
        - forecast: Combined series
        - residuals: Residual values
        - split: Train/test/forecast indicator
        - model: Model name
        - model_group_name: Model group identifier
        - group: Group identifier (for nested models)

    coefficients : pd.DataFrame
        Model coefficients from extract_outputs() containing:
        - variable: Variable name
        - coefficient: Coefficient value
        - std_error: Standard error
        - p_value: P-value
        - vif: Variance Inflation Factor
        - z_stat: Z-statistic
        - model: Model name

    stats : pd.DataFrame
        Model statistics from extract_outputs() containing:
        - metric: Metric name
        - value: Metric value
        - split: Train/test indicator
        - model: Model name

    processed_data : pd.DataFrame, optional
        Data for feature exploration and partial residual plots.

        IMPORTANT: For accurate partial residual plots with normalized models,
        pass BAKED data (after recipe preprocessing) - not raw data.
        If raw data is passed with normalized models, partial residual plots
        will show misleading near-perfect linear relationships due to scale mismatch.

        Example for getting baked data:
        ```python
        # For single workflow
        baked_data = workflow.preprocessor.bake(train_data)

        # For multiple workflows, use raw data for EDA plots only
        # (partial residual plots require model-specific baked data)
        ```

    cv_results : pd.DataFrame, optional
        Cross-validation results from fit_resamples() for CV view

    workflow_results : WorkflowSetResults or similar, optional
        Workflow results object containing fitted models for SHAP/PDP analysis.
        Required to enable SHAP Summary, SHAP Temporal, and PDP visualizations

    title : str
        Dashboard title

    debug : bool
        Enable debug mode

    Returns
    -------
    Dash
        Configured Dash application

    Examples
    --------
    >>> from py_workflowsets import WorkflowSet
    >>> from py_visualize.dash import create_dashboard
    >>>
    >>> # Fit models and extract outputs
    >>> fitted = wf_set.fit(train)
    >>> outputs, coefficients, stats = fitted.extract_outputs()
    >>>
    >>> # Create and run dashboard
    >>> app = create_dashboard(outputs, coefficients, stats)
    >>> app.run_server(debug=True, port=8050)
    """
    from py_visualize.dash.theme_presets import resolve_theme_system

    use_presets = resolve_theme_system(theme_system) == "presets"

    # Convert cv_results to DataFrame if it's a results object
    if cv_results is not None:
        # If cv_results has a collect_metrics method, call it
        if hasattr(cv_results, "collect_metrics"):
            cv_results = cv_results.collect_metrics(summarize=True)
        # Ensure it's a DataFrame
        if not isinstance(cv_results, pd.DataFrame):
            cv_results = None

    coefficients = normalize_coefficient_frame(coefficients)
    stats = normalize_metric_frame(stats)
    if isinstance(cv_results, pd.DataFrame):
        cv_results = normalize_metric_frame(cv_results)

    # Get the assets folder path
    assets_folder = os.path.join(os.path.dirname(__file__), "assets")

    # Initialize Dash app with Bootstrap dark theme (emerald dark)
    app = Dash(
        __name__,
        external_stylesheets=[
            dbc.themes.DARKLY,
            dbc.icons.FONT_AWESOME,
        ],
        assets_folder=assets_folder,
        suppress_callback_exceptions=True,
    )

    app.title = title

    # Import layouts
    from py_visualize.dash.layouts.model_details import create_model_details_layout
    from py_visualize.dash.layouts.model_comparison import create_model_comparison_layout
    from py_visualize.dash.layouts.eda import create_eda_layout
    from py_visualize.dash.layouts.data_explorer import create_data_explorer_layout

    # Import callbacks
    from py_visualize.dash.callbacks.model_details_cb import register_model_details_callbacks
    from py_visualize.dash.callbacks.model_comparison_cb import register_model_comparison_callbacks
    from py_visualize.dash.callbacks.eda_cb import register_eda_callbacks
    from py_visualize.dash.callbacks.eda_stats_cb import register_eda_stats_callbacks
    from py_visualize.dash.callbacks.data_explorer_cb import register_data_explorer_callbacks

    # Create layouts
    model_details_layout = create_model_details_layout(outputs, coefficients, stats)
    model_comparison_layout = create_model_comparison_layout(
        outputs, coefficients, stats, processed_data, cv_results
    )
    eda_layout = create_eda_layout(processed_data)
    data_explorer_layout = create_data_explorer_layout(outputs, coefficients, stats)

    # Main app layout with tabs
    app.layout = dbc.Container(
        [
            # Skip to content link for accessibility
            html.A(
                "Skip to main content",
                href="#main-tabs",
                className="skip-to-content",
            ),
            # Theme storage (persists across sessions)
            dcc.Store(id="theme-store", storage_type="local", data="emerald_dark"),
            *_preset_stores(use_presets),
            # Header - Modern redesigned banner
            html.Div(
                [
                    dbc.Row(
                        [
                            # Logo/Icon + Title
                            dbc.Col(
                                [
                                    html.Div(
                                        [
                                            # Dashboard icon
                                            html.Div(
                                                [
                                                    html.I(
                                                        className="fas fa-chart-line",
                                                        style={
                                                            "fontSize": "24px",
                                                            "color": "#10b981",
                                                        },
                                                    ),
                                                ],
                                                className="header-icon",
                                            ),
                                            # Title and subtitle
                                            html.Div(
                                                [
                                                    html.H2(
                                                        title, className="dashboard-title mb-0"
                                                    ),
                                                    html.Span(
                                                        "Powered by py-tidymodels",
                                                        className="header-subtitle",
                                                    ),
                                                ],
                                                className="header-text",
                                            ),
                                        ],
                                        className="header-left d-flex align-items-center",
                                    ),
                                ],
                                width=7,
                                lg=8,
                            ),
                            # Right side - Brand + Theme toggle
                            dbc.Col(
                                [
                                    html.Div(
                                        [
                                            # Brand badge
                                            html.Div(
                                                [
                                                    html.Span(
                                                        "py-tidymodels", className="brand-text"
                                                    ),
                                                ],
                                                className="brand-badge",
                                            ),
                                            # Theme toggle (legacy) or preset selector (presets)
                                            (
                                                _preset_selector()
                                                if use_presets
                                                else html.Div(
                                                    [
                                                        html.Span(
                                                            "🌙",
                                                            className="theme-icon theme-icon-dark",
                                                            id="dark-icon",
                                                        ),
                                                        dbc.Switch(
                                                            id="theme-toggle",
                                                            value=True,
                                                            className="theme-switch",
                                                            persistence=True,
                                                            persistence_type="local",
                                                        ),
                                                        html.Span(
                                                            "☀️",
                                                            className="theme-icon theme-icon-light",
                                                            id="light-icon",
                                                        ),
                                                    ],
                                                    className="theme-toggle-container",
                                                )
                                            ),
                                        ],
                                        className="header-right d-flex align-items-center justify-content-end gap-3",
                                    ),
                                ],
                                width=5,
                                lg=4,
                            ),
                        ],
                        align="center",
                    ),
                ],
                className="header-banner mb-3",
            ),
            # Navigation tabs
            dbc.Tabs(
                [
                    dbc.Tab(
                        model_details_layout,
                        label="Model Details",
                        tab_id="tab-details",
                        className="nav-tab",
                    ),
                    dbc.Tab(
                        model_comparison_layout,
                        label="Model Comparison",
                        tab_id="tab-comparison",
                        className="nav-tab",
                    ),
                    dbc.Tab(
                        eda_layout,
                        label="EDA",
                        tab_id="tab-eda",
                        className="nav-tab",
                    ),
                    dbc.Tab(
                        data_explorer_layout,
                        label="Data Explorer",
                        tab_id="tab-data-explorer",
                        className="nav-tab",
                    ),
                ],
                id="main-tabs",
                active_tab="tab-details",
                className="nav-tabs-dark",
            ),
            # Footer
            dbc.Row(
                [
                    dbc.Col(
                        [
                            html.Hr(className="footer-hr"),
                            html.P(
                                [
                                    "Powered by ",
                                    html.A(
                                        "py-tidymodels",
                                        href="https://github.com/your-repo/py-tidymodels",
                                        target="_blank",
                                    ),
                                    " | Built with ",
                                    html.A(
                                        "Plotly Dash",
                                        href="https://dash.plotly.com/",
                                        target="_blank",
                                    ),
                                ],
                                className="footer-text",
                            ),
                        ]
                    )
                ],
                className="footer-row mt-4",
            ),
        ],
        fluid=True,
        className="dashboard-container",
    )

    # Register callbacks
    register_model_details_callbacks(app, outputs, coefficients, stats, cv_results)
    register_model_comparison_callbacks(
        app, outputs, coefficients, stats, processed_data, cv_results, workflow_results
    )
    register_eda_callbacks(app, processed_data)
    register_eda_stats_callbacks(app, processed_data)
    register_data_explorer_callbacks(app, outputs, coefficients, stats)

    if use_presets:
        _register_preset_callbacks(app)
        return app

    # Server-side theme toggle callback (updates storage)
    @app.callback(
        Output("theme-store", "data"), Input("theme-toggle", "value"), prevent_initial_call=True
    )
    def update_theme_store(dark_mode: bool) -> str:
        """
        Update theme storage based on toggle switch.

        Parameters
        ----------
        dark_mode : bool
            True for dark mode, False for light mode

        Returns
        -------
        str
            Theme name ('emerald_dark' or 'light')
        """
        return "emerald_dark" if dark_mode else "light"

    # Clientside callback for instant theme switching (no server round-trip)
    app.clientside_callback(
        """
        function(theme_name) {
            if (window.dash_clientside && window.dash_clientside.clientside) {
                return window.dash_clientside.clientside.switch_theme(theme_name);
            }
            return theme_name;
        }
        """,
        Output("theme-store", "data", allow_duplicate=True),
        Input("theme-store", "data"),
        prevent_initial_call=True,
    )

    return app


def _preset_stores(use_presets: bool) -> list:
    """Extra ``dcc.Store`` components for the preset system (none for legacy)."""
    if not use_presets:
        return []
    from py_visualize.dash.theme_presets import DEFAULT_PRESET, get_client_preset_payload

    return [
        dcc.Store(id="preset-store", storage_type="local", data=DEFAULT_PRESET),
        dcc.Store(id="preset-tokens", data=get_client_preset_payload()),
    ]


def _preset_selector() -> html.Div:
    """Preset dropdown plus the 'pending confirmation' badge shown for ``bp``."""
    from py_visualize.dash.theme_presets import DASHBOARD_PRESETS, DEFAULT_PRESET

    return html.Div(
        [
            dbc.Select(
                id="preset-select",
                options=[
                    {"label": p["label"], "value": pid} for pid, p in DASHBOARD_PRESETS.items()
                ],
                value=DEFAULT_PRESET,
                className="preset-select",
                persistence=True,
                persistence_type="local",
            ),
            html.Span(
                "pending confirmation",
                id="preset-pending-badge",
                className="preset-pending-badge badge",
                style={"display": "none"},
            ),
        ],
        className="preset-selector d-flex align-items-center gap-2",
    )


def _register_preset_callbacks(app: Dash) -> None:
    """Wire the preset selector to the DOM, Plotly graphs and ``theme-store``.

    ``theme-store`` keeps the legacy value ('emerald_dark' or 'light') for the
    preset's mode, so the existing server callbacks that read it re-render
    without change. ``preset-store`` records the chosen preset itself.
    """
    app.clientside_callback(
        """
        function(preset_id, payload) {
            return window.dash_clientside.theme_presets.apply_preset(preset_id, payload);
        }
        """,
        Output("preset-store", "data"),
        Output("theme-store", "data"),
        Output("preset-pending-badge", "style"),
        Input("preset-select", "value"),
        Input("preset-tokens", "data"),
    )


def run_dashboard(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
    processed_data: Optional[pd.DataFrame] = None,
    cv_results: Optional[pd.DataFrame] = None,
    workflow_results: Optional[Any] = None,
    title: str = "Model Health Check Dashboard",
    port: int = 8050,
    debug: bool = True,
    host: str = "127.0.0.1",
    theme_system: Optional[str] = None,
):
    """
    Create and run the dashboard in one call.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs from extract_outputs()
    coefficients : pd.DataFrame
        Model coefficients from extract_outputs()
    stats : pd.DataFrame
        Model statistics from extract_outputs()
    processed_data : pd.DataFrame, optional
        Processed train/test data
    cv_results : pd.DataFrame, optional
        Cross-validation results
    workflow_results : WorkflowSetResults or similar, optional
        Workflow results object containing fitted models for SHAP/PDP analysis
    title : str
        Dashboard title
    port : int
        Port to run server on
    debug : bool
        Enable debug mode
    host : str
        Host address
    theme_system : {"legacy", "presets"}, optional
        See :func:`create_dashboard`.

    Examples
    --------
    >>> from py_visualize.dash import run_dashboard
    >>> if __name__ == '__main__':
    ...     run_dashboard(outputs, coefficients, stats, port=8050)
    """
    app = create_dashboard(
        outputs=outputs,
        coefficients=coefficients,
        stats=stats,
        processed_data=processed_data,
        cv_results=cv_results,
        workflow_results=workflow_results,
        title=title,
        debug=debug,
        theme_system=theme_system,
    )

    print(f"\n{'='*60}")
    print(f"  Model Health Check Dashboard")
    print(f"  Starting server at http://{host}:{port}")
    print(f"{'='*60}\n")

    # On Windows, Dash's reloader uses process spawning which can cause issues
    # when run_dashboard() is called outside a __main__ guard. Disable reloader
    # on Windows to prevent this.
    import sys

    use_reloader = sys.platform != "win32"
    app.run(debug=debug, port=port, host=host, use_reloader=use_reloader)


# Allow running directly for testing
if __name__ == "__main__":
    import numpy as np

    # Create sample data for testing with multiple groups and workflows
    rng = np.random.default_rng(42)
    n_per_group = 100
    dates = pd.date_range("2023-01-01", periods=n_per_group, freq="D")

    # Create data for multiple groups and workflows
    groups = ["North", "South", "East"]
    workflows = ["wf_linear", "wf_boost"]
    models = ["linear_reg", "boost_tree"]

    sample_outputs_list = []
    sample_coefs_list = []
    sample_stats_list = []

    for wf, model in zip(workflows, models):
        for group in groups:
            # Outputs for each group
            group_outputs = pd.DataFrame(
                {
                    "date": dates,
                    "actuals": rng.standard_normal(n_per_group) * 10 + 100,
                    "fitted": rng.standard_normal(n_per_group) * 10 + 100,
                    "forecast": rng.standard_normal(n_per_group) * 10 + 100,
                    "residuals": rng.standard_normal(n_per_group) * 2,
                    "split": ["train"] * 70 + ["test"] * 30,
                    "model": [model] * n_per_group,
                    "wflow_id": [wf] * n_per_group,
                    "group": [group] * n_per_group,
                }
            )
            sample_outputs_list.append(group_outputs)

            # Coefficients for each group
            group_coefs = pd.DataFrame(
                {
                    "variable": ["(Intercept)", "x1", "x2", "x3"],
                    "estimate": [10.5, 2.3, -1.1, 0.5],
                    "std_error": [0.5, 0.1, 0.2, 0.15],
                    "p_value": [0.001, 0.01, 0.05, 0.12],
                    "vif": [1.0, 1.2, 2.5, 1.8],
                    "model": [model] * 4,
                    "wflow_id": [wf] * 4,
                    "group": [group] * 4,
                }
            )
            sample_coefs_list.append(group_coefs)

            # Stats for each group
            group_stats = pd.DataFrame(
                {
                    "metric": ["rmse", "mae", "smape", "r_squared"] * 2,
                    "value": [2.1, 1.5, 5.2, 0.85, 2.5, 1.8, 6.1, 0.78],
                    "split": ["train", "train", "train", "train", "test", "test", "test", "test"],
                    "model": [model] * 8,
                    "wflow_id": [wf] * 8,
                    "group": [group] * 8,
                }
            )
            sample_stats_list.append(group_stats)

    sample_outputs = pd.concat(sample_outputs_list, ignore_index=True)
    sample_coefficients = pd.concat(sample_coefs_list, ignore_index=True)
    sample_stats = pd.concat(sample_stats_list, ignore_index=True)

    # Create sample processed_data for EDA tab
    sample_processed = pd.DataFrame(
        {
            "x1": rng.standard_normal(300),
            "x2": rng.standard_normal(300) * 2 + 1,
            "x3": rng.standard_normal(300) * 0.5 - 0.5,
            "x4": rng.exponential(2, 300),
            "y": rng.standard_normal(300) * 10 + 100,
            "category": rng.choice(["A", "B", "C"], 300),
            "region": rng.choice(["North", "South", "East", "West"], 300),
            "date": pd.date_range("2023-01-01", periods=300, freq="D"),
        }
    )
    # Add some correlations
    sample_processed["y"] = (
        sample_processed["x1"] * 5 + sample_processed["x2"] * 3 + rng.standard_normal(300) * 2
    )

    run_dashboard(
        sample_outputs, sample_coefficients, sample_stats, processed_data=sample_processed
    )
