"""EDA Statistical Tests callbacks."""

from dash import Input, Output, State, html, no_update
import dash_bootstrap_components as dbc
from dash.exceptions import PreventUpdate
import pandas as pd
from typing import Optional, List, Dict, Any
from datetime import datetime

from py_visualize.dash.utils.statistical_tests import (
    run_statistical_tests,
    format_test_results_for_display,
    calculate_all_vif,
)


def register_eda_stats_callbacks(
    app,
    processed_data: Optional[pd.DataFrame] = None,
):
    """
    Register callbacks for the EDA Statistical Tests sub-tab.

    Parameters
    ----------
    app : Dash
        Dash application instance
    processed_data : pd.DataFrame, optional
        Processed data for statistical analysis
    """

    # Run tests callback
    @app.callback(
        Output("stats-results-store", "data"),
        Output("stats-traffic-lights", "children"),
        Output("stats-results-table", "data"),
        Output("stats-variable-badge", "children"),
        Input("stats-run-tests-btn", "n_clicks"),
        State("stats-feature-variable", "value"),
        State("stats-target-variable", "value"),
        State("stats-test-categories", "value"),
        prevent_initial_call=True,
    )
    def run_tests(
        n_clicks: int,
        feature_col: Optional[str],
        target_col: Optional[str],
        test_categories: List[str],
    ):
        """Run statistical tests on selected variable."""
        if not n_clicks or not feature_col:
            raise PreventUpdate

        if processed_data is None or processed_data.empty:
            return (
                None,
                html.P("No data available", className="text-danger"),
                [],
                "",
            )

        if feature_col not in processed_data.columns:
            return (
                None,
                html.P(f"Column '{feature_col}' not found", className="text-danger"),
                [],
                "",
            )

        # Run tests
        results = run_statistical_tests(
            df=processed_data,
            feature_col=feature_col,
            target_col=target_col,
            test_categories=test_categories,
            max_lags=12,
        )

        # Format for table
        table_data = format_test_results_for_display(results)

        # Create traffic light summary cards
        traffic_lights = create_traffic_light_summary(results, feature_col, target_col)

        # Variable badge
        badge = dbc.Badge(
            feature_col,
            color="success",
            pill=True,
            style={"fontSize": "11px"},
        )

        return results, traffic_lights, table_data, badge

    # Reference toggle
    @app.callback(
        Output("stats-reference-collapse", "is_open"),
        Output("stats-reference-toggle", "children"),
        Input("stats-reference-toggle", "n_clicks"),
        State("stats-reference-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def toggle_reference(n_clicks: int, is_open: bool):
        """Toggle reference collapse."""
        if n_clicks:
            new_state = not is_open
            return new_state, "Hide" if new_state else "Show"
        return is_open, "Show"

    # VIF All Features calculation
    @app.callback(
        Output("stats-vif-collapse", "is_open"),
        Output("stats-vif-all-results", "children"),
        Input("stats-vif-all-btn", "n_clicks"),
        State("stats-vif-collapse", "is_open"),
        prevent_initial_call=True,
    )
    def calculate_vif_all(n_clicks: int, is_open: bool):
        """Calculate VIF for all features."""
        if not n_clicks:
            raise PreventUpdate

        # Toggle open state
        if is_open:
            return False, no_update

        if processed_data is None or processed_data.empty:
            return True, html.P("No data available", className="text-danger")

        # Calculate VIF for all numeric columns
        vif_df = calculate_all_vif(processed_data)

        if vif_df.empty:
            return True, html.P(
                "Need at least 2 numeric features for VIF calculation", className="text-warning"
            )

        # Sort by VIF (highest first)
        vif_df = vif_df.sort_values("vif", ascending=False)

        # Create display
        vif_rows = []
        for _, row in vif_df.iterrows():
            vif_val = row["vif"]
            color = row["color"]

            # Icon
            if color == "green":
                icon = "🟢"
                badge_color = "success"
            elif color == "yellow":
                icon = "🟡"
                badge_color = "warning"
            elif color == "red":
                icon = "🔴"
                badge_color = "danger"
            else:
                icon = "⚪"
                badge_color = "secondary"

            vif_rows.append(
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Span(icon, style={"marginRight": "8px"}),
                                html.Span(row["feature"], style={"fontWeight": "bold"}),
                            ],
                            width=6,
                        ),
                        dbc.Col(
                            [
                                dbc.Badge(
                                    f"VIF: {vif_val:.2f}" if pd.notna(vif_val) else "N/A",
                                    color=badge_color,
                                    style={"fontSize": "11px"},
                                ),
                            ],
                            width=3,
                        ),
                        dbc.Col(
                            [
                                html.Small(row["interpretation"], className="text-muted"),
                            ],
                            width=3,
                        ),
                    ],
                    className="mb-2",
                    align="center",
                )
            )

        return True, html.Div(vif_rows)

    # Export to CSV
    @app.callback(
        Output("stats-download-csv", "data"),
        Input("stats-export-btn", "n_clicks"),
        State("stats-results-table", "data"),
        State("stats-feature-variable", "value"),
        prevent_initial_call=True,
    )
    def export_results(n_clicks: int, table_data: List[Dict], feature_col: str):
        """Export results to CSV."""
        if not n_clicks or not table_data:
            raise PreventUpdate

        df = pd.DataFrame(table_data)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"statistical_tests_{feature_col}_{timestamp}.csv"

        return dict(content=df.to_csv(index=False), filename=filename)

    # Disable relationship tests if no target selected
    @app.callback(
        Output("stats-test-categories", "options"),
        Input("stats-target-variable", "value"),
        State("stats-test-categories", "options"),
    )
    def update_category_options(target_col: Optional[str], current_options: List[Dict]):
        """Enable/disable relationship tests based on target selection."""
        updated_options = []
        for opt in current_options:
            new_opt = opt.copy()
            if opt["value"] == "relationship":
                if target_col is None:
                    new_opt["disabled"] = True
                    new_opt["label"] = html.Span(
                        [
                            html.I(className="fas fa-project-diagram me-2"),
                            "Relationship ",
                            html.Small("(select target)", className="text-muted"),
                        ]
                    )
                else:
                    new_opt["disabled"] = False
                    new_opt["label"] = html.Span(
                        [
                            html.I(className="fas fa-project-diagram me-2"),
                            "Relationship",
                        ]
                    )
            updated_options.append(new_opt)
        return updated_options


def create_traffic_light_summary(
    results: Dict[str, Any],
    feature_col: str,
    target_col: Optional[str],
) -> html.Div:
    """
    Create traffic light summary cards from test results.

    Parameters
    ----------
    results : dict
        Results from run_statistical_tests
    feature_col : str
        Feature variable name
    target_col : str, optional
        Target variable name

    Returns
    -------
    html.Div
        Traffic light summary layout
    """
    if not results or "error" in results:
        return html.P(results.get("error", "No results"), className="text-danger")

    summary_cards = []

    # Category summaries
    category_order = [
        "distribution",
        "stationarity",
        "autocorrelation",
        "relationship",
        "multicollinearity",
    ]
    category_icons = {
        "distribution": "fa-chart-bar",
        "stationarity": "fa-wave-square",
        "autocorrelation": "fa-sync-alt",
        "relationship": "fa-project-diagram",
        "multicollinearity": "fa-object-group",
    }
    category_titles = {
        "distribution": "Distribution",
        "stationarity": "Stationarity",
        "autocorrelation": "Autocorrelation",
        "relationship": "Relationship",
        "multicollinearity": "Multicollinearity",
    }

    for category in category_order:
        if category not in results:
            continue

        tests = results[category]
        if not tests:
            continue

        # Collect test results for this category
        test_items = []
        overall_color = "green"

        for test_name, test_result in tests.items():
            if test_result is None:
                continue

            traffic = test_result.get("traffic_light", {})
            color = traffic.get("color", "gray")
            icon = traffic.get("icon", "⚪")
            interpretation = test_result.get("interpretation", "")
            test_display = test_result.get("test", test_name)

            # Update overall color (worst wins)
            if color == "red":
                overall_color = "red"
            elif color == "yellow" and overall_color != "red":
                overall_color = "yellow"

            # Test line item
            test_items.append(
                html.Div(
                    [
                        html.Span(icon, style={"marginRight": "8px", "fontSize": "14px"}),
                        html.Span(test_display, style={"fontWeight": "bold", "fontSize": "12px"}),
                        html.Br(),
                        html.Small(interpretation, className="text-muted"),
                    ],
                    className="mb-2",
                )
            )

        # Category card color
        if overall_color == "green":
            card_border = "success"
            header_class = "bg-success text-white"
        elif overall_color == "yellow":
            card_border = "warning"
            header_class = "bg-warning text-dark"
        else:
            card_border = "danger"
            header_class = "bg-danger text-white"

        # Category card
        card = dbc.Card(
            [
                dbc.CardHeader(
                    [
                        html.I(className=f"fas {category_icons.get(category, 'fa-check')} me-2"),
                        category_titles.get(category, category.title()),
                    ],
                    className=header_class,
                    style={"fontSize": "13px", "padding": "8px 12px"},
                ),
                dbc.CardBody(test_items, style={"padding": "12px"}),
            ],
            color=card_border,
            outline=True,
            className="h-100",
        )

        summary_cards.append(dbc.Col(card, md=4, lg=3, className="mb-3"))

    if not summary_cards:
        return html.P("No test results to display", className="text-muted")

    # Variable info header
    header = html.Div(
        [
            html.H6(
                [
                    html.I(className="fas fa-vial me-2 text-success"),
                    f"Testing: {feature_col}",
                    html.Small(f" vs {target_col}" if target_col else "", className="text-muted"),
                ],
                className="mb-3",
            ),
        ]
    )

    return html.Div(
        [
            header,
            dbc.Row(summary_cards),
        ]
    )
