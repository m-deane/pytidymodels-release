"""
Hardening regressions from the 2026-09-29 GenAI/MCP review (F-6, F-7, F-8, F-9,
transform_dataset filter spike, Docker Compose spike).

Every test drives the real server code: real fastmcp ``Client`` sessions, real
subprocesses for the CLI, and the real tuning stack for the timeout test.
"""

import asyncio
import dataclasses
import multiprocessing
import os
import re
import subprocess
import sys
import tempfile

import pandas as pd
import pytest

from fastmcp import Client
from fastmcp.exceptions import ToolError

import py_mcp.config as mcp_config
from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.server import mcp

from .conftest import child_pids, children_spawned_since, make_mock_ctx

REPO_ROOT = os.path.realpath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def _run(coro):
    return asyncio.run(coro)


def _override_settings(monkeypatch, **changes):
    monkeypatch.setattr(mcp_config, "settings", dataclasses.replace(mcp_config.settings, **changes))


# ---------------------------------------------------------------------------
# F-6: computation timeout + tuning caps
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestTuningCapsAndTimeout:
    def _ctx_with_regression(self):
        ctx = make_mock_ctx()
        df = pd.read_csv(os.path.join(FIXTURES, "regression.csv"))
        dataset_id = ctx.lifespan_context.datasets.register(df, name="reg")
        return ctx, dataset_id

    @pytest.mark.parametrize(
        "knob,value",
        [
            ("genetic_population_size", 100_000),
            ("genetic_n_generations", 100_000),
            ("bayes_n_iter", 100_000),
            ("sim_anneal_max_iter", 1_000_000),
            ("cv_folds", 10_000),
            ("genetic_population_size", 0),
        ],
    )
    def test_out_of_range_knob_is_rejected_with_its_name(self, knob, value):
        from py_mcp.tools.tuning import tune_hyperparameters

        ctx, dataset_id = self._ctx_with_regression()
        with pytest.raises(MCPToolError) as ei:
            tune_hyperparameters(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                method="genetic",
                **{knob: value},
            )
        assert knob in str(ei.value)

    def test_oversized_grid_is_rejected(self):
        from py_mcp.tools.tuning import tune_hyperparameters

        ctx, dataset_id = self._ctx_with_regression()
        huge = {"penalty": [i / 1000 for i in range(1, 2001)]}
        with pytest.raises(MCPToolError) as ei:
            tune_hyperparameters(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                param_grid=huge,
            )
        assert "param_grid" in str(ei.value)

    def test_large_genetic_tune_times_out(self, monkeypatch):
        """Acceptance: timeout=1s + large genetic tune -> TIMEOUT, not completion."""
        from py_mcp.tools.tuning import tune_hyperparameters

        _override_settings(monkeypatch, computation_timeout_seconds=1)
        ctx, dataset_id = self._ctx_with_regression()
        before = child_pids()
        with pytest.raises(MCPToolError) as ei:
            tune_hyperparameters(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2 + x3",
                model_type="linear_reg",
                method="genetic",
                genetic_population_size=200,
                genetic_n_generations=100,
            )
        assert "TIMEOUT" in str(ei.value)
        # The worker this call spawned was killed. A loky pool left by an
        # earlier test in this process is not this call's worker.
        assert children_spawned_since(before) == []

    def test_timeout_interrupts_a_running_search(self, monkeypatch):
        """With a deadline past worker start-up (~2-4s), the search itself is cut off."""
        import time

        from py_mcp.tools.tuning import tune_hyperparameters

        _override_settings(monkeypatch, computation_timeout_seconds=10)
        ctx, dataset_id = self._ctx_with_regression()
        before = child_pids()
        started = time.monotonic()
        with pytest.raises(MCPToolError, match="TIMEOUT"):
            tune_hyperparameters(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2 + x3",
                model_type="linear_reg",
                method="genetic",
                genetic_population_size=200,
                genetic_n_generations=100,
            )
        assert time.monotonic() - started < 30
        assert children_spawned_since(before) == []


# ---------------------------------------------------------------------------
# F-7: refuse unauthenticated non-local HTTP; rate limiting enforced
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestHttpAuthAndRateLimit:
    def _cli_env(self, **extra):
        env = {k: v for k, v in os.environ.items() if k != "MCP_AUTH_TOKEN"}
        # The CLI subprocess imports matplotlib; a stable, writable config dir keeps a cold
        # font-cache build (slow, and it can fail on a read-only home) from eating the timeout.
        env.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "py_mcp_test_mplcfg"))
        env.update(extra)
        return env

    def test_non_loopback_http_without_auth_exits_nonzero(self):
        env = self._cli_env(MCP_TRANSPORT="http", MCP_HOST="0.0.0.0", MCP_PORT="18765")
        proc = subprocess.run(
            [sys.executable, "-m", "py_mcp"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode != 0
        assert "MCP_AUTH_TOKEN" in proc.stderr

    def test_auth_guard_logic(self):
        from py_mcp.__main__ import check_http_auth

        # Loopback without auth is fine.
        assert check_http_auth("127.0.0.1", token="") is None
        assert check_http_auth("localhost", token="") is None
        assert check_http_auth("::1", token="") is None
        # Non-loopback without auth is refused.
        assert "MCP_AUTH_TOKEN" in check_http_auth("0.0.0.0", token="")
        assert "MCP_AUTH_TOKEN" in check_http_auth("10.0.0.5", token="")
        # Non-loopback with a token is allowed.
        assert check_http_auth("0.0.0.0", token="s3cret-token-value") is None

    def test_121_rapid_calls_hit_the_rate_limit(self, monkeypatch):
        _override_settings(monkeypatch, rate_limit_max_calls=120, rate_limit_window_seconds=60)

        async def _scenario():
            async with Client(mcp) as client:
                errors = []
                for _ in range(121):
                    try:
                        await client.call_tool("list_conformal_methods", {})
                    except ToolError as exc:
                        errors.append(str(exc))
                return errors

        errors = _run(_scenario())
        assert len(errors) == 1, errors
        assert "RATE_LIMITED" in errors[0]

    def test_rate_limit_is_per_tool_and_per_server_run(self, monkeypatch):
        """Budget is per tool, and a fresh server run starts with a fresh budget."""
        _override_settings(monkeypatch, rate_limit_max_calls=3, rate_limit_window_seconds=60)

        async def _session():
            async with Client(mcp) as client:
                for _ in range(3):
                    await client.call_tool("list_conformal_methods", {})
                with pytest.raises(ToolError, match="RATE_LIMITED"):
                    await client.call_tool("list_conformal_methods", {})
                # A different tool has its own budget.
                await client.call_tool("list_forecast_frequencies", {})

        _run(_session())
        _run(_session())

    def test_cors_origins_parsed(self):
        from py_mcp.__main__ import build_http_middleware

        assert build_http_middleware("") == []
        mw = build_http_middleware("https://a.example, https://b.example")
        assert len(mw) == 1
        assert mw[0].kwargs["allow_origins"] == ["https://a.example", "https://b.example"]


# ---------------------------------------------------------------------------
# F-8: short instructions, no dangling tool names
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestServerInstructions:
    def _registered(self):
        async def _scenario():
            async with Client(mcp) as client:
                tools = await client.list_tools()
                prompts = await client.list_prompts()
                return {t.name for t in tools}, {p.name for p in prompts}

        return _run(_scenario())

    def test_instructions_fit_claude_code_limit(self):
        assert len(mcp.instructions) <= 2048, len(mcp.instructions)

    def test_every_mentioned_tool_is_registered(self):
        tools, prompts = self._registered()
        mentioned = set(re.findall(r"`([a-z][a-z0-9_]*)`", mcp.instructions))
        assert mentioned, "instructions should name at least some tools"
        dangling = sorted(m for m in mentioned if m not in tools and m not in prompts)
        assert dangling == []

    def test_every_tool_named_in_usage_guide_is_registered(self):
        from py_mcp.resources.guide import USAGE_GUIDE

        tools, prompts = self._registered()
        from py_mcp.tools._model_constants import MODEL_DESCRIPTIONS

        # The guide also names model types, recipe steps and rsample helpers in
        # backticks; those are catalog entries, not tools.
        not_tools = set(MODEL_DESCRIPTIONS) | {"lags", "time_series_cv", "vfold_cv"}
        mentioned = set(re.findall(r"`([a-z][a-z0-9_]*)(?:\(|`)", USAGE_GUIDE))
        mentioned = {m for m in mentioned if m not in not_tools and not m.startswith("step_")}
        assert "generate_recipe_grid" in mentioned
        dangling = sorted(m for m in mentioned if m not in tools and m not in prompts)
        assert dangling == []

    def test_generate_recipe_grid_registered_under_advertised_name(self):
        tools, _ = self._registered()
        assert "generate_recipe_grid" in tools
        assert "generate_recipe_grid_tool" not in tools

    def test_moved_guidance_still_available_as_resource(self):
        async def _scenario():
            async with Client(mcp) as client:
                res = await client.read_resource("guide://usage")
                return res[0].text

        text = _run(_scenario())
        assert "Common Pitfalls" in text
        assert "Recommended Tool Chains" in text


# ---------------------------------------------------------------------------
# F-9: cause-specific error hints
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestCauseSpecificHints:
    def test_missing_date_column_does_not_point_at_list_models(self):
        from py_mcp.tools.data import load_dataset

        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError) as ei:
            load_dataset(ctx=ctx, csv_data="a,b\n1,2\n3,4\n", date_columns=["no_such_col"])
        msg = str(ei.value)
        assert "list_models" not in msg
        assert "no_such_col" in msg
        assert "a" in msg and "b" in msg  # names the columns that do exist

    def test_missing_date_column_via_file_path(self):
        from py_mcp.tools.data import load_dataset

        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError) as ei:
            load_dataset(
                ctx=ctx,
                file_path=os.path.join(FIXTURES, "regression.csv"),
                date_columns=["date"],
            )
        assert "list_models" not in str(ei.value)

    def test_generic_value_error_fallback_is_neutral(self):
        @handle_tool_error
        def boom():
            raise ValueError("something odd")

        with pytest.raises(MCPToolError) as ei:
            boom()
        msg = str(ei.value)
        assert "Invalid parameter value" in msg
        assert "list_models" not in msg

    def test_exception_can_carry_its_own_suggestion(self):
        @handle_tool_error
        def boom():
            exc = ValueError("bad window")
            exc.mcp_suggestion = "Use a window of at least 3"
            raise exc

        with pytest.raises(MCPToolError) as ei:
            boom()
        assert "Use a window of at least 3" in str(ei.value)

    def test_unknown_engine_message_still_points_at_list_engines(self):
        @handle_tool_error
        def boom():
            raise ValueError("Unknown engine 'foo' for model 'linear_reg'")

        with pytest.raises(MCPToolError) as ei:
            boom()
        assert "list_engines" in str(ei.value)


# ---------------------------------------------------------------------------
# Spike: transform_dataset filter must not run code
# ---------------------------------------------------------------------------


@pytest.mark.mcp
class TestTransformFilterIsSafe:
    def _ctx(self):
        ctx = make_mock_ctx()
        df = pd.DataFrame({"x": [1, 2, 3], "s": ["a", "b", "c"], "my col": [5, 6, 7]})
        return ctx, ctx.lifespan_context.datasets.register(df, name="t")

    def test_method_call_cannot_write_a_file(self, tmp_path):
        from py_mcp.tools.data import transform_dataset

        ctx, ds = self._ctx()
        target = tmp_path / "pwned.csv"
        with pytest.raises(MCPToolError):
            transform_dataset(ctx=ctx, dataset_id=ds, filter_expr=f"x.to_csv('{target}') == 'z'")
        assert not target.exists()

    @pytest.mark.parametrize(
        "expr",
        [
            "x.__class__ == x.__class__",
            "x.abs() > 0",
            "s.str.len() > 0",
            "@ctx == 1",
            "x[0] > 0",
            "(lambda: 1)() == 1",
            "nonexistent > 1",
            "__import__('os') == 1",
        ],
    )
    def test_unsafe_expressions_rejected(self, expr):
        from py_mcp.tools.data import transform_dataset

        ctx, ds = self._ctx()
        with pytest.raises(MCPToolError) as ei:
            transform_dataset(ctx=ctx, dataset_id=ds, filter_expr=expr)
        assert "filter_expr" in str(ei.value)

    @pytest.mark.parametrize(
        "expr,expected_rows",
        [
            ("x >= 2", 2),
            ("x > 1 and s != 'c'", 1),
            ("(x == 1) | (x == 3)", 2),
            ("s in ['a', 'b']", 2),
            ("not x > 2", 2),
            ("x * 2 > 3", 2),
            ("`my col` > 5", 2),
            ("-x < -1", 2),
        ],
    )
    def test_safe_expressions_still_work(self, expr, expected_rows):
        from py_mcp.tools.data import transform_dataset

        ctx, ds = self._ctx()
        out = transform_dataset(ctx=ctx, dataset_id=ds, filter_expr=expr)
        new_id = re.search(r"`(transformed_[A-Za-z0-9_]+)`", out).group(1)
        assert len(ctx.lifespan_context.datasets.get(new_id)) == expected_rows


# ---------------------------------------------------------------------------
# Spike: Docker Compose build context (static check; docker is not installed here)
# ---------------------------------------------------------------------------


class TestDockerComposeStatic:
    def _compose(self):
        yaml = pytest.importorskip("yaml")
        with open(os.path.join(REPO_ROOT, "py_mcp", "docker-compose.yml")) as fh:
            return yaml.safe_load(fh)

    def test_build_context_is_repo_root(self):
        compose = self._compose()
        build = compose["services"]["mcp-server"]["build"]
        ctx = os.path.realpath(os.path.join(REPO_ROOT, "py_mcp", build["context"]))
        assert ctx == REPO_ROOT
        assert os.path.isfile(os.path.join(ctx, "requirements.txt"))
        assert os.path.isfile(os.path.join(ctx, build["dockerfile"]))

    def test_dockerignore_excludes_venv_git_and_claude(self):
        compose = self._compose()
        dockerfile = compose["services"]["mcp-server"]["build"]["dockerfile"]
        ignore = os.path.join(REPO_ROOT, dockerfile + ".dockerignore")
        assert os.path.isfile(ignore), ignore
        with open(ignore) as fh:
            patterns = {line.strip() for line in fh if line.strip() and not line.startswith("#")}
        for required in ("py-tidymodels2", ".git", ".claude*"):
            assert required in patterns, required

    def test_published_port_bound_to_loopback_and_auth_required(self):
        compose = self._compose()
        svc = compose["services"]["mcp-server"]
        assert all(str(p).startswith("127.0.0.1:") for p in svc["ports"])
        env = "\n".join(svc["environment"])
        assert "MCP_AUTH_TOKEN" in env
