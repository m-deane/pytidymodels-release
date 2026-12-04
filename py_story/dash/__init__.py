"""
Interactive Plotly Dash dashboards (Phase 3).

Optional integration with Dash for web-based interactive model exploration.
Requires: pip install dash dash-bootstrap-components
"""

from py_story.dash.interactive_dashboard import (
    create_dash_app,
    create_comparison_dash_app,
    run_dashboard,
)

__all__ = ["create_dash_app", "create_comparison_dash_app", "run_dashboard"]
