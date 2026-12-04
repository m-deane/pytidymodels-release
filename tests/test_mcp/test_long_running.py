"""
F-31 long-running tools (progress + cancellation) and the F-6 follow-up
(``compare_workflows`` bounded by the computation timeout).

Everything goes through a real in-memory ``fastmcp.Client`` except the
timeout test, which mirrors the existing F-6 tests in ``test_hardening.py``.
The in-memory server runs in this process, so the worker processes it spawns
are visible to ``multiprocessing.active_children()``.
"""

import asyncio
import dataclasses
import json
import multiprocessing
import os
import re
import time

import pandas as pd
import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

import py_mcp.config as mcp_config
from py_mcp.errors import MCPToolError
from py_mcp.server import mcp

from .conftest import child_pids, children_spawned_since, make_mock_ctx

REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
PREEM = "_md/__data/preem.csv"  # real refinery-margin dataset, 56 monthly rows

PREEM_PREDICTORS = [
    "mean_med_diesel_crack_input1_trade_month_lag2",
    "mean_nwe_hsfo_crack_trade_month_lag1",
    "mean_nwe_lsfo_crack_trade_month",
    "mean_nwe_ulsfo_crack_trade_month_lag3",
    "mean_sing_gasoline_vs_vlsfo_trade_month",
    "mean_sing_vlsfo_crack_trade_month_lag3",
    "new_sweet_sr_margin",
]


def _override_settings(monkeypatch, **changes):
    monkeypatch.setattr(mcp_config, "settings", dataclasses.replace(mcp_config.settings, **changes))


def _text(result) -> str:
    return "\n".join(getattr(c, "text", "") for c in result.content)


def _dataset_id(text: str) -> str:
    m = re.search(r"\*\*Dataset loaded\*\*: `([^`]+)`", text)
    assert m, text
    return m.group(1)


async def _load(client, rel_path, **kw):
    res = await client.call_tool("load_dataset", {"file_path": rel_path, **kw})
    return _dataset_id(_text(res))


async def _wait_no_children(deadline_s=20.0, ignore=frozenset()):
    """Wait until no children remain except pids in ``ignore``."""
    end = time.monotonic() + deadline_s

    def extras():
        return children_spawned_since(ignore)

    while time.monotonic() < end:
        if not extras():
            return True
        await asyncio.sleep(0.25)
    return not extras()


@pytest.fixture
def server_settings(monkeypatch, tmp_path):
    _override_settings(
        monkeypatch,
        data_root=REPO_ROOT,
        computation_timeout_seconds=300,
        search_state_dir=str(tmp_path / "searches"),
        rate_limit_max_calls=10_000,
    )
    # load_dataset reads its own module-level settings (conftest points it at
    # tests/test_mcp); these tests load repo datasets by repo-relative path.
    import py_mcp.tools.data as data_tools

    monkeypatch.setattr(
        data_tools, "settings", dataclasses.replace(data_tools.settings, data_root=REPO_ROOT)
    )
    return tmp_path


# ---------------------------------------------------------------------------
# F-6 follow-up: compare_workflows is bounded by the computation timeout
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestCompareWorkflowsTimeout:
    def test_compare_workflows_times_out_and_leaves_no_worker(self, monkeypatch):
        from py_mcp.tools.tuning import compare_workflows

        _override_settings(monkeypatch, computation_timeout_seconds=1)
        before = child_pids()
        ctx = make_mock_ctx()
        df = pd.read_csv(os.path.join(FIXTURES, "regression.csv"))
        dataset_id = ctx.lifespan_context.datasets.register(df, name="reg")
        with pytest.raises(MCPToolError, match="TIMEOUT"):
            compare_workflows(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2 + x3",
                model_specs=[{"model_type": "linear_reg"}, {"model_type": "rand_forest"}],
            )
        assert children_spawned_since(before) == []

    def test_compare_workflows_still_returns_rankings(self, server_settings):
        async def _go():
            async with Client(mcp) as client:
                ds = await _load(client, "tests/test_mcp/fixtures/regression.csv")
                res = await client.call_tool(
                    "compare_workflows",
                    {
                        "dataset_id": ds,
                        "formula": "y ~ x1 + x2 + x3",
                        "model_specs": [{"model_type": "linear_reg"}],
                        "cv_folds": 3,
                    },
                )
                return _text(res)

        text = asyncio.run(_go())
        assert "Workflow Comparison Results" in text
        assert "linear_reg" in text

    def test_model_without_metrics_is_reported_not_silently_dropped(self, server_settings):
        """null_model has no 'sklearn' engine; it used to vanish from the ranking."""

        async def _go():
            async with Client(mcp) as client:
                ds = await _load(client, "tests/test_mcp/fixtures/regression.csv")
                res = await client.call_tool(
                    "compare_workflows",
                    {
                        "dataset_id": ds,
                        "formula": "y ~ x1 + x2 + x3",
                        "model_specs": [{"model_type": "linear_reg"}, {"model_type": "null_model"}],
                        "cv_folds": 3,
                    },
                )
                return _text(res)

        text = asyncio.run(_go())
        assert "missing from the ranking" in text
        assert "`null_model/sklearn`" in text


# ---------------------------------------------------------------------------
# F-31: progress notifications and cancellation for long tunes
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestTuneProgressAndCancel:
    def test_tune_sends_progress_notifications(self, server_settings):
        progress = []

        async def on_progress(p, total, message):
            progress.append((p, total, message))

        async def _go():
            async with Client(mcp) as client:
                ds = await _load(client, "tests/test_mcp/fixtures/regression.csv")
                res = await client.call_tool(
                    "tune_hyperparameters",
                    {
                        "dataset_id": ds,
                        "formula": "y ~ x1 + x2 + x3",
                        "model_type": "linear_reg",
                        "param_grid": {"penalty": [0.01, 0.1]},
                        "cv_folds": 3,
                    },
                    progress_handler=on_progress,
                )
                return _text(res)

        text = asyncio.run(_go())
        assert "Hyperparameter Tuning Results" in text
        assert progress, "no progress notifications received"
        values = [p for p, _, _ in progress]
        assert values == sorted(values), "progress must be monotonic"
        assert all(total for _, total, _ in progress)
        assert any("tune_hyperparameters" in (m or "") for _, _, m in progress)

    def test_cancel_request_stops_a_running_tune(self, server_settings):
        """Roadmap acceptance: a cancel request stops a running tune (worker killed)."""

        async def _go():
            before = child_pids()
            first_progress = asyncio.Event()

            async def on_progress(p, total, message):
                if message and "elapsed" in message:  # heartbeat: worker is running
                    first_progress.set()

            async with Client(mcp) as client:
                ds = await _load(client, "tests/test_mcp/fixtures/regression.csv")
                task = asyncio.create_task(
                    client.call_tool(
                        "tune_hyperparameters",
                        {
                            "dataset_id": ds,
                            "formula": "y ~ x1 + x2 + x3",
                            "model_type": "linear_reg",
                            "method": "genetic",
                            "genetic_population_size": 200,
                            "genetic_n_generations": 100,
                        },
                        progress_handler=on_progress,
                    )
                )
                await asyncio.wait_for(first_progress.wait(), timeout=60)
                assert children_spawned_since(before), "tune worker should be running"
                t0 = time.monotonic()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                stopped = await _wait_no_children(ignore=before)
                return stopped, time.monotonic() - t0

        stopped, elapsed = asyncio.run(_go())
        assert stopped, "the tune worker process kept running after cancellation"
        assert elapsed < 20


# ---------------------------------------------------------------------------
# F-31: the formula-search loop as an MCP tool
# ---------------------------------------------------------------------------


def _search_args(ds, **extra):
    args = {
        "dataset_id": ds,
        "formulas": [f"target ~ {PREEM_PREDICTORS[0]}"],
        "cv_folds": 3,
        "max_rounds": 3,
        "max_new_formulas": 3,
    }
    args.update(extra)
    return args


def _summary(text: str) -> dict:
    m = re.search(r"```json\n(.*?)\n```", text, re.S)
    assert m, text
    return json.loads(m.group(1))


@pytest.mark.mcp
class TestFormulaSearchTool:
    def test_tool_is_listed(self):
        async def _go():
            async with Client(mcp) as client:
                return {t.name for t in await client.list_tools()}

        names = asyncio.run(_go())
        assert {"run_formula_search", "cancel_formula_search"} <= names

    def test_search_runs_reports_progress_and_persists_state(self, server_settings):
        progress = []

        async def on_progress(p, total, message):
            progress.append((p, total, message))

        async def _go():
            async with Client(mcp) as client:
                ds = await _load(client, PREEM, date_columns=["date"])
                res = await client.call_tool(
                    "run_formula_search",
                    _search_args(ds, search_id="s_complete"),
                    progress_handler=on_progress,
                )
                return _text(res)

        text = asyncio.run(_go())
        summary = _summary(text)
        assert summary["status"] == "completed"
        assert summary["search_id"] == "s_complete"
        assert 1 <= summary["rounds_completed"] <= 3
        assert summary["best_formula"].startswith("target ~ ")
        assert summary["best_score"] > 0
        assert any("Round" in (m or "") for _, _, m in progress)
        assert [p for p, _, _ in progress] == sorted(p for p, _, _ in progress)
        state_file = server_settings / "searches" / "s_complete.json"
        assert state_file.exists()
        assert json.loads(state_file.read_text())["current_round"] == summary["rounds_completed"]

    def test_cancelled_search_stops_and_returns_partial_state(self, server_settings):
        before = child_pids()

        async def _go():
            round_done = asyncio.Event()

            async def on_progress(p, total, message):
                if message and "best=" in message:
                    round_done.set()

            async with Client(mcp) as client:
                ds = await _load(client, PREEM, date_columns=["date"])
                task = asyncio.create_task(
                    client.call_tool(
                        "run_formula_search",
                        _search_args(
                            ds,
                            search_id="s_cancel",
                            max_rounds=20,
                            patience=20,
                            convergence_threshold=0.0,
                            max_new_formulas=2,
                        ),
                        progress_handler=on_progress,
                    )
                )
                await asyncio.wait_for(round_done.wait(), timeout=120)
                cancel = await client.call_tool("cancel_formula_search", {"search_id": "s_cancel"})
                res = await asyncio.wait_for(task, timeout=120)
                return _text(cancel), _text(res)

        cancel_text, text = asyncio.run(_go())
        assert "s_cancel" in cancel_text
        summary = _summary(text)
        assert summary["status"] == "cancelled"
        assert summary["convergence_reason"] == "cancelled"
        assert 1 <= summary["rounds_completed"] < 20
        assert summary["best_formula"]
        # Partial state is on disk and resumable.
        state_file = server_settings / "searches" / "s_cancel.json"
        assert json.loads(state_file.read_text())["current_round"] == summary["rounds_completed"]
        assert children_spawned_since(before) == []

    def test_resume_continues_from_saved_state(self, server_settings):
        async def _go():
            async with Client(mcp) as client:
                ds = await _load(client, PREEM, date_columns=["date"])
                first = _summary(
                    _text(
                        await client.call_tool(
                            "run_formula_search",
                            _search_args(ds, search_id="s_resume", max_rounds=1),
                        )
                    )
                )
                second = _summary(
                    _text(
                        await client.call_tool(
                            "run_formula_search",
                            _search_args(ds, search_id="s_resume", max_rounds=1, resume=True),
                        )
                    )
                )
                return first, second

        first, second = asyncio.run(_go())
        assert first["rounds_completed"] == 1
        assert second["total_rounds"] == 2

    def test_cancel_unknown_search_is_a_clear_error(self, server_settings):
        async def _go():
            async with Client(mcp) as client:
                await client.call_tool("cancel_formula_search", {"search_id": "nope"})

        with pytest.raises(ToolError, match="nope"):
            asyncio.run(_go())

    def test_search_id_cannot_escape_state_dir(self, server_settings):
        async def _go():
            async with Client(mcp) as client:
                ds = await _load(client, PREEM, date_columns=["date"])
                await client.call_tool(
                    "run_formula_search", _search_args(ds, search_id="../../evil")
                )

        with pytest.raises(ToolError, match="search_id"):
            asyncio.run(_go())

    def test_oversized_search_rejected_before_any_worker(self, server_settings):
        before = child_pids()

        async def _go():
            async with Client(mcp) as client:
                ds = await _load(client, PREEM, date_columns=["date"])
                await client.call_tool("run_formula_search", _search_args(ds, max_rounds=10_000))

        with pytest.raises(ToolError, match="max_rounds"):
            asyncio.run(_go())
        assert children_spawned_since(before) == []
