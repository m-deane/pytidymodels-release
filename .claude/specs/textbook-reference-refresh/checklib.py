"""Structural acceptance checks for the six textbook reference sections.

Each check encodes a property the reference should have. On the current tree
the properties are false, so the scripts exit 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parent
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from spec_lib import (  # noqa: E402
    API_PAGE,
    NAV,
    TEXTBOOK,
    heading_slice,
    mcp_tool_count,
    read_text,
    section_files,
    site_mismatches,
)


def fail(messages: list[str]) -> int:
    if not messages:
        print("PASS")
        return 0
    for message in messages:
        print(message)
    print(f"FAIL {len(messages)}")
    return 1


def page(rel: str) -> str:
    path = TEXTBOOK / rel
    return read_text(path) if path.is_file() else ""


def site_failures(section: str) -> list[str]:
    bad = site_mismatches(section_files()[section])
    if not bad:
        return []
    preview = ", ".join(bad[:8])
    extra = f" (+{len(bad) - 8} more)" if len(bad) > 8 else ""
    return [f"{section}: {len(bad)} site copies missing or different: {preview}{extra}"]


def quickstart_failures() -> list[str]:
    messages = []
    nav = read_text(NAV)
    live = mcp_tool_count()
    if f"MCP Server ({live} Tools)" not in nav:
        messages.append(
            f"Quickstart nav does not say MCP Server ({live} Tools); live @mcp.tool count is {live}"
        )
    guide = page("quickstart/MCP_SERVER_GUIDE.md")
    for name in (
        "tidy_model",
        "glance_model",
        "augment_model",
        "multi_predict_model",
        "forecast_table_model",
    ):
        if name not in guide:
            messages.append(f"quickstart/MCP_SERVER_GUIDE.md does not document {name}")
    messages.extend(site_failures("Quickstart Guides"))
    return messages


def api_failures() -> list[str]:
    messages = []
    nav = read_text(NAV)
    for package, rel in API_PAGE.items():
        if rel is None:
            messages.append(f"API Reference has no page for {package}")
            continue
        if rel not in nav:
            messages.append(f"API nav does not list {rel}")
        if not (TEXTBOOK / rel).is_file():
            messages.append(f"missing file {rel}")
    signals = page("sphinx/api/tidysignals.md")
    if "py_signals" not in signals:
        messages.append("sphinx/api/tidysignals.md does not name py_signals")
    if "signals_from_workflow" not in signals:
        messages.append("sphinx/api/tidysignals.md does not document signals_from_workflow")
    mcp = page("sphinx/api/mcp.md")
    for name in (
        "tidy_model",
        "glance_model",
        "augment_model",
        "multi_predict_model",
        "forecast_table_model",
    ):
        if name not in mcp:
            messages.append(f"sphinx/api/mcp.md does not document {name}")
    messages.extend(site_failures("API Reference"))
    return messages


def user_guide_failures() -> list[str]:
    messages = []
    backtest = page("sphinx/user_guide/backtesting.md")
    for stale in ("vintage_dates", "forecast_horizon", "min_train_size"):
        if stale in backtest:
            messages.append(f"user_guide/backtesting.md still uses {stale}")
    if "on_all_failed" not in backtest:
        messages.append("user_guide/backtesting.md does not document on_all_failed")
    if "step=" not in backtest:
        messages.append("user_guide/backtesting.md does not document VintageCV step=")
    sens = page("sphinx/user_guide/sensitivity.md")
    if "future_predictors" not in sens:
        messages.append(
            "user_guide/sensitivity.md does not document the point-in-time future_predictors guard"
        )
    recipes = page("sphinx/user_guide/recipes.md")
    for name in ("bind_scores", "fill_safe_values", "rank_best_score", "imp_rf_conditional"):
        if name not in recipes:
            messages.append(f"user_guide/recipes.md does not document {name}")
    messages.extend(site_failures("User Guide"))
    return messages


def model_failures() -> list[str]:
    messages = []
    text = "\n".join(read_text(path) for path in section_files()["Model Reference"])
    for name in ("heteroscedasticity_tests", "goldfeld_quandt", "influence_outliers", "ma_order"):
        if name not in text:
            messages.append(f"Model Reference does not document {name}")
    messages.extend(site_failures("Model Reference"))
    return messages


def example_failures() -> list[str]:
    messages = []
    text = "\n".join(read_text(path) for path in section_files()["Examples"])
    if "py_optimize" not in text and "opt_spec" not in text:
        messages.append("Examples do not show opt_spec or py_optimize")
    if "signals_from_workflow" not in text:
        messages.append("Examples do not show signals_from_workflow")
    messages.extend(site_failures("Examples"))
    return messages


def chapter37_failures() -> list[str]:
    messages = []
    text = page("chapters/37-submodule-deep-dives.md")
    live = mcp_tool_count()
    if (
        f"{live} `@mcp.tool()`" not in text
        and f"**{live} `@mcp.tool()`-decorated functions**" not in text
    ):
        messages.append(f"chapter 37 tool count does not match the live @mcp.tool count {live}")
    optimize = heading_slice(text, "py_optimize")
    for name in ("tree_milp", "slsqp", "optuna", "cma"):
        if name not in optimize:
            messages.append(f"chapter 37 py_optimize section does not name {name}")
    signals = heading_slice(text, "py_signals")
    for name in ("target_period_format", "inference="):
        if name not in signals:
            messages.append(f"chapter 37 py_signals section does not document {name}")
    backtest = heading_slice(text, "py_backtest")
    if "step=" not in backtest:
        messages.append("chapter 37 py_backtest section does not document VintageCV step=")
    messages.extend(site_failures("Submodule Deep Dives"))
    return messages


def site_parity_failures() -> list[str]:
    messages = []
    for section in section_files():
        messages.extend(site_failures(section))
    return messages
