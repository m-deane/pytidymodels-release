"""
Interactive Plotly Dash dashboard for model stories.

Creates a web-based interactive dashboard that allows users to explore
model explanations with dynamic filtering, drill-down, and comparison.

Usage:
    from py_story.dash import create_dash_app, run_dashboard

    # Create app
    app = create_dash_app(story)

    # Run server
    run_dashboard(app, port=8050)

    # Open browser to http://localhost:8050
"""

from typing import TYPE_CHECKING

from py_story.story import ModelStory, StorySet

if TYPE_CHECKING:
    import dash
    from dash import dcc


def create_dash_app(
    story: "ModelStory", title: str = "Model Story Dashboard", theme: str = "emerald_dark"
) -> "dash.Dash":
    """
    Create Dash app for interactive model story exploration.

    Parameters
    ----------
    story : ModelStory
        Fitted ModelStory object
    title : str
        Dashboard title
    theme : str
        Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'

    Returns
    -------
    dash.Dash
        Dash application (call run_server() to start)

    Examples
    --------
    >>> from py_story.dash import create_dash_app
    >>> app = create_dash_app(story, title="Sales Model Explorer")
    >>> app.run_server(debug=True, port=8050)
    """
    try:
        import dash
        import dash_bootstrap_components as dbc
    except ImportError:
        raise ImportError(
            "Dash required for interactive dashboards. Install with:\n"
            "pip install dash dash-bootstrap-components"
        )

    # Initialize app with theme
    if theme == "dark":
        external_stylesheets = [dbc.themes.DARKLY]
    elif theme == "minimal":
        external_stylesheets = [dbc.themes.SIMPLEX]
    else:
        external_stylesheets = [dbc.themes.BOOTSTRAP]

    app = dash.Dash(__name__, external_stylesheets=external_stylesheets, title=title)

    # Store story in app for callbacks
    app.story = story
    app.theme = theme

    # Build layout
    app.layout = _build_layout(story, title, theme)

    # Register callbacks
    _register_callbacks(app)

    return app


def create_comparison_dash_app(
    story_set: "StorySet",
    title: str = "Multi-Model Comparison Dashboard",
    theme: str = "emerald_dark",
) -> "dash.Dash":
    """
    Create Dash app for multi-model story comparison.

    Parameters
    ----------
    story_set : StorySet
        StorySet with multiple model stories
    title : str
        Dashboard title
    theme : str
        Visualization theme

    Returns
    -------
    dash.Dash
        Dash application

    Examples
    --------
    >>> from py_story.dash import create_comparison_dash_app
    >>> app = create_comparison_dash_app(story_set, title="Model Comparison")
    >>> app.run_server(debug=True, port=8050)
    """
    try:
        import dash
        import dash_bootstrap_components as dbc
    except ImportError:
        raise ImportError(
            "Dash required for interactive dashboards. Install with:\n"
            "pip install dash dash-bootstrap-components"
        )

    # Initialize app
    if theme == "dark":
        external_stylesheets = [dbc.themes.DARKLY]
    elif theme == "minimal":
        external_stylesheets = [dbc.themes.SIMPLEX]
    else:
        external_stylesheets = [dbc.themes.BOOTSTRAP]

    app = dash.Dash(__name__, external_stylesheets=external_stylesheets, title=title)

    # Store story_set in app
    app.story_set = story_set
    app.theme = theme

    # Build comparison layout
    app.layout = _build_comparison_layout(story_set, title, theme)

    # Register comparison callbacks
    _register_comparison_callbacks(app)

    return app


def run_dashboard(
    app: "dash.Dash",
    host: str = "127.0.0.1",
    port: int = 8050,
    debug: bool = False,
    open_browser: bool = True,
):
    """
    Run Dash dashboard server.

    Parameters
    ----------
    app : dash.Dash
        Dash application from create_dash_app()
    host : str
        Host address (default: localhost)
    port : int
        Port number (default: 8050)
    debug : bool
        Enable debug mode with hot reload
    open_browser : bool
        Automatically open browser

    Examples
    --------
    >>> from py_story.dash import create_dash_app, run_dashboard
    >>> app = create_dash_app(story)
    >>> run_dashboard(app, port=8050, debug=True)
    """
    if open_browser:
        import webbrowser

        webbrowser.open(f"http://{host}:{port}")

    app.run_server(host=host, port=port, debug=debug)


def _build_layout(story: "ModelStory", title: str, theme: str):
    """Build dashboard layout for single model."""
    try:
        from dash import dcc, html
        import dash_bootstrap_components as dbc
    except ImportError:
        raise ImportError("Dash required")

    # Get analyses
    importance = story.analyze_importance()
    causal = story.distinguish_causal_predictive()

    layout = dbc.Container(
        [
            # Header
            dbc.Row([dbc.Col([html.H1(title, className="text-center mb-4"), html.Hr()])]),
            # Executive Summary
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader("Executive Summary"),
                                    dbc.CardBody([html.Div(id="executive-summary")]),
                                ]
                            )
                        ]
                    )
                ],
                className="mb-4",
            ),
            # Controls
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Label("Top N Features:"),
                            dcc.Slider(
                                id="top-n-slider",
                                min=3,
                                max=min(20, len(importance)),
                                value=min(10, len(importance)),
                                marks={
                                    i: str(i) for i in range(3, min(21, len(importance) + 1), 2)
                                },
                                tooltip={"placement": "bottom", "always_visible": True},
                            ),
                        ],
                        width=6,
                    ),
                    dbc.Col(
                        [
                            dbc.Label("Show Causal Indicators:"),
                            dbc.Switch(id="show-causal-switch", value=True, className="mt-2"),
                        ],
                        width=3,
                    ),
                ],
                className="mb-4",
            ),
            # Importance Plot
            dbc.Row([dbc.Col([dcc.Graph(id="importance-plot")])], className="mb-4"),
            # Tabs for different views
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Tabs(
                                [
                                    dbc.Tab(label="Relationships", tab_id="relationships"),
                                    dbc.Tab(label="Causal Analysis", tab_id="causal"),
                                    dbc.Tab(label="Feature Stories", tab_id="stories"),
                                ],
                                id="tabs",
                                active_tab="relationships",
                            )
                        ]
                    )
                ]
            ),
            # Tab content
            dbc.Row([dbc.Col([html.Div(id="tab-content")])], className="mt-4"),
        ],
        fluid=True,
    )

    return layout


def _build_comparison_layout(story_set: "StorySet", title: str, theme: str):
    """Build dashboard layout for multi-model comparison."""
    try:
        from dash import dcc, html
        import dash_bootstrap_components as dbc
    except ImportError:
        raise ImportError("Dash required")

    model_ids = list(story_set.stories.keys())

    layout = dbc.Container(
        [
            # Header
            dbc.Row([dbc.Col([html.H1(title, className="text-center mb-4"), html.Hr()])]),
            # Model selector
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Label("Select Models to Compare:"),
                            dcc.Dropdown(
                                id="model-selector",
                                options=[{"label": mid, "value": mid} for mid in model_ids],
                                value=model_ids[: min(3, len(model_ids))],
                                multi=True,
                            ),
                        ]
                    )
                ],
                className="mb-4",
            ),
            # Importance comparison
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader("Feature Importance Comparison"),
                                    dbc.CardBody([dcc.Graph(id="importance-comparison-plot")]),
                                ]
                            )
                        ]
                    )
                ],
                className="mb-4",
            ),
            # Stable features
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader("Stable Features (Robust Across Models)"),
                                    dbc.CardBody([html.Div(id="stable-features-table")]),
                                ]
                            )
                        ],
                        width=6,
                    ),
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader("Consensus Story"),
                                    dbc.CardBody([html.Div(id="consensus-story")]),
                                ]
                            )
                        ],
                        width=6,
                    ),
                ],
                className="mb-4",
            ),
            # Relationship comparison
            dbc.Row(
                [
                    dbc.Col(
                        [
                            dbc.Card(
                                [
                                    dbc.CardHeader("Relationship Comparison"),
                                    dbc.CardBody([dcc.Graph(id="relationship-comparison-plot")]),
                                ]
                            )
                        ]
                    )
                ]
            ),
        ],
        fluid=True,
    )

    return layout


def _register_callbacks(app):
    """Register callbacks for single-model dashboard."""
    try:
        from dash import Input, Output, dcc, html
        import dash_bootstrap_components as dbc
    except ImportError:
        return

    # Update executive summary
    @app.callback(Output("executive-summary", "children"), Input("top-n-slider", "value"))
    def update_summary(top_n):
        summary = app.story.generate_executive_summary(max_features=top_n)
        return html.Pre(summary, style={"whiteSpace": "pre-wrap"})

    # Update importance plot
    @app.callback(
        Output("importance-plot", "figure"),
        [Input("top-n-slider", "value"), Input("show-causal-switch", "value")],
    )
    def update_importance(top_n, show_causal):
        fig = app.story.plot_importance(top_n=top_n, show_causal=show_causal)

        # Apply theme
        from py_story.visualizations import apply_theme

        fig = apply_theme(fig, app.theme)

        return fig

    # Update tab content
    @app.callback(
        Output("tab-content", "children"),
        [Input("tabs", "active_tab"), Input("top-n-slider", "value")],
    )
    def update_tab(active_tab, top_n):
        if active_tab == "relationships":
            importance = app.story.analyze_importance()
            features = importance.head(min(3, top_n))["feature"].tolist()

            fig = app.story.plot_relationships(features=features)

            from py_story.visualizations import apply_theme

            fig = apply_theme(fig, app.theme)

            return dcc.Graph(figure=fig)

        elif active_tab == "causal":
            causal = app.story.distinguish_causal_predictive()

            # Create table
            table = dbc.Table.from_dataframe(
                causal[["feature", "causal_evidence", "causal_source", "recommendation"]],
                striped=True,
                bordered=True,
                hover=True,
            )

            return table

        elif active_tab == "stories":
            stories = app.story.generate_feature_stories(max_features=top_n)

            story_cards = []
            for feature, story_text in stories.items():
                card = dbc.Card(
                    [
                        dbc.CardHeader(feature.upper()),
                        dbc.CardBody([html.Pre(story_text, style={"whiteSpace": "pre-wrap"})]),
                    ],
                    className="mb-3",
                )
                story_cards.append(card)

            return html.Div(story_cards)


def _register_comparison_callbacks(app):
    """Register callbacks for comparison dashboard."""
    try:
        from dash import Input, Output, html
        import dash_bootstrap_components as dbc
    except ImportError:
        return

    # Update importance comparison
    @app.callback(Output("importance-comparison-plot", "figure"), Input("model-selector", "value"))
    def update_importance_comparison(selected_models):
        if not selected_models:
            # Empty figure
            import plotly.graph_objects as go

            return go.Figure()

        # Filter to selected models
        importance_dfs = {
            mid: app.story_set.stories[mid].analyze_importance()
            for mid in selected_models
            if mid in app.story_set.stories
        }

        from py_story.visualizations import plot_importance_comparison, apply_theme

        fig = plot_importance_comparison(importance_dfs, top_n=10)
        fig = apply_theme(fig, app.theme)

        return fig

    # Update stable features
    @app.callback(Output("stable-features-table", "children"), Input("model-selector", "value"))
    def update_stable_features(selected_models):
        if len(selected_models) < 2:
            return html.P("Select at least 2 models to identify stable features.")

        stable = app.story_set.identify_stable_features(min_models=2)

        table = dbc.Table.from_dataframe(stable, striped=True, bordered=True, hover=True)

        return table

    # Update consensus story
    @app.callback(Output("consensus-story", "children"), Input("model-selector", "value"))
    def update_consensus(selected_models):
        if len(selected_models) < 2:
            return html.P("Select at least 2 models to generate consensus story.")

        consensus = app.story_set.generate_consensus_story(max_features=5)

        return html.Pre(consensus, style={"whiteSpace": "pre-wrap"})

    # Update relationship comparison
    @app.callback(
        Output("relationship-comparison-plot", "figure"), Input("model-selector", "value")
    )
    def update_relationship_comparison(selected_models):
        if len(selected_models) < 2:
            import plotly.graph_objects as go

            return go.Figure()

        fig = app.story_set.compare_relationships(max_features=2)

        from py_story.visualizations import apply_theme

        fig = apply_theme(fig, app.theme)

        return fig
