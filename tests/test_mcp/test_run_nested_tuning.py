"""Tests for the MCP ``run_nested_tuning`` tool.

The tool builds a nested (outer x inner) resampling design, runs
``py_tune.nested_tune`` with a chosen tuner and reports the outer-fold estimate
of the whole tune-then-select procedure, the per-fold selections and how often
the folds agreed. All fits are real (small data, linear_reg / sklearn).
"""

import re

import numpy as np
import pandas as pd
import pytest

from py_mcp.errors import MCPToolError
from py_mcp.tools.tuning import run_nested_tuning
from test_mcp.conftest import make_mock_ctx


def _regression_df(n=90, with_date=False):
    rng = np.random.default_rng(7)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 3 * x1 + 2 * x2 + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2})
    if with_date:
        df.insert(0, "date", pd.date_range("2020-01-01", periods=n, freq="D"))
    return df


def _register(ctx, df, name):
    return ctx.lifespan_context.datasets.register(df, name=name)


def _estimate(result, metric="rmse"):
    m = re.search(
        rf"\*\*Nested estimate {metric}\*\*: ([0-9.eE+-]+) \(std_err ([0-9.eE+-]+), n=(\d+)\)",
        result,
    )
    assert m, result
    return float(m.group(1)), float(m.group(2)), int(m.group(3))


@pytest.mark.mcp
class TestRunNestedTuning:
    def test_vfold_grid_reports_unbiased_estimate_selections_and_agreement(self):
        from py_rsample import nested_resamples
        from py_rsample.vfold_cv import vfold_cv
        from py_parsnip import linear_reg
        from py_tune import nested_tune
        from py_tune.tune import tune
        from py_workflows.workflow import Workflow
        from py_yardstick.metrics import metric_set, rmse

        ctx = make_mock_ctx()
        df = _regression_df()
        ds = _register(ctx, df, "nested_vfold")

        result = run_nested_tuning(
            ctx=ctx,
            dataset_id=ds,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            param_grid={"penalty": [0.001, 0.1, 1.0]},
            tuner="grid",
            outer_folds=3,
            inner_folds=3,
            metric="rmse",
            seed=11,
        )

        assert "### Nested Cross-Validation Results" in result
        # Clearly labelled as the estimate of the tuning procedure.
        assert "unbiased estimate of the tuning procedure" in result
        assert "not of any single fitted model" in result
        assert "#### Nested Estimate (outer folds)" in result
        assert "#### Per-fold Selections" in result
        assert "#### Selection Agreement" in result
        assert "**Outer folds**: 3 (vfold_cv)" in result
        assert "**Inner folds**: 3 (vfold_cv)" in result
        assert "**Completed folds**: 3 of 3" in result

        mean, se, n = _estimate(result)
        assert n == 3
        assert np.isfinite(mean) and mean > 0
        assert se >= 0

        # The tool must report exactly what the library computes on the same design.
        nr = nested_resamples(
            df,
            outside=vfold_cv,
            outside_args=dict(v=3, seed=11),
            inside=vfold_cv,
            inside_args=dict(v=3, seed=11),
        )
        wf = (
            Workflow()
            .add_formula("y ~ x1 + x2")
            .add_model(linear_reg(penalty=tune(id="penalty"), engine="sklearn"))
        )
        ref = nested_tune(
            wf,
            nr,
            tuner="grid",
            tuner_args=dict(grid=pd.DataFrame({"penalty": [0.001, 0.1, 1.0]})),
            metrics=metric_set(rmse),
            seed=11,
        )
        ref_row = ref.collect_metrics().set_index("metric").loc["rmse"]
        assert mean == pytest.approx(float(ref_row["mean"]), rel=1e-5)
        assert se == pytest.approx(float(ref_row["std_err"]), rel=1e-5)

        # One selection row per outer fold, with the selected penalty.
        for oid in ref.outer_ids:
            assert oid in result
        sel = ref.collect_selections()
        for p in sel["penalty"]:
            assert f"{p}" in result

        # The agreement section reports the modal combination's share of folds.
        agr = ref.agreement()
        assert agr["n"].sum() == 3
        top = agr.iloc[0]
        m = re.search(r"\*\*Most frequent selection\*\*: .* \((\d+) of (\d+) folds\)", result)
        assert m, result
        assert int(m.group(1)) == int(top["n"]) and int(m.group(2)) == 3

    def test_time_series_design_uses_time_series_cv_at_both_levels(self):
        ctx = make_mock_ctx()
        df = _regression_df(n=120, with_date=True)
        ds = _register(ctx, df, "nested_ts")

        result = run_nested_tuning(
            ctx=ctx,
            dataset_id=ds,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            param_grid={"penalty": [0.01, 1.0]},
            tuner="grid",
            outer_folds=2,
            inner_folds=2,
            date_column="date",
            metric="mae",
        )
        assert "**Outer folds**: 2 (time_series_cv)" in result
        assert "**Inner folds**: 2 (time_series_cv)" in result
        mean, _, n = _estimate(result, metric="mae")
        assert n == 2 and np.isfinite(mean)

    def test_random_tuner_with_one_std_err_rule(self):
        ctx = make_mock_ctx()
        ds = _register(ctx, _regression_df(), "nested_random")
        result = run_nested_tuning(
            ctx=ctx,
            dataset_id=ds,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            param_grid={"penalty": [0.001, 0.01, 0.1, 1.0]},
            tuner="random",
            random_size=3,
            outer_folds=2,
            inner_folds=3,
            select_rule="one_std_err",
            seed=3,
        )
        assert "**Tuner**: random" in result
        assert "**Selection rule**: one_std_err" in result
        _, _, n = _estimate(result)
        assert n == 2

    def test_race_anova_tuner(self):
        ctx = make_mock_ctx()
        ds = _register(ctx, _regression_df(n=100), "nested_race")
        result = run_nested_tuning(
            ctx=ctx,
            dataset_id=ds,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            param_grid={"penalty": [0.001, 0.1, 1.0]},
            tuner="race_anova",
            outer_folds=2,
            inner_folds=4,
            race_burn_in=3,
        )
        _, _, n = _estimate(result)
        assert n == 2


@pytest.mark.mcp
class TestRunNestedTuningValidation:
    def _ctx_ds(self):
        ctx = make_mock_ctx()
        return ctx, _register(ctx, _regression_df(), "nested_val")

    def test_unknown_tuner_rejected(self):
        ctx, ds = self._ctx_ds()
        with pytest.raises(MCPToolError, match="Unknown nested tuner"):
            run_nested_tuning(
                ctx=ctx,
                dataset_id=ds,
                formula="y ~ x1",
                model_type="linear_reg",
                tuner="resamples",
            )

    def test_fold_limits_enforced(self):
        ctx, ds = self._ctx_ds()
        with pytest.raises(MCPToolError, match="outer_folds"):
            run_nested_tuning(
                ctx=ctx,
                dataset_id=ds,
                formula="y ~ x1",
                model_type="linear_reg",
                outer_folds=1,
            )
        with pytest.raises(MCPToolError, match="inner_folds"):
            run_nested_tuning(
                ctx=ctx,
                dataset_id=ds,
                formula="y ~ x1",
                model_type="linear_reg",
                inner_folds=50,
            )

    def test_race_needs_more_inner_folds_than_burn_in(self):
        ctx, ds = self._ctx_ds()
        with pytest.raises(MCPToolError, match="inner_folds > race_burn_in"):
            run_nested_tuning(
                ctx=ctx,
                dataset_id=ds,
                formula="y ~ x1",
                model_type="linear_reg",
                tuner="race_win_loss",
                inner_folds=3,
                race_burn_in=3,
            )

    def test_unknown_select_rule_rejected(self):
        ctx, ds = self._ctx_ds()
        with pytest.raises(MCPToolError, match="select_rule"):
            run_nested_tuning(
                ctx=ctx,
                dataset_id=ds,
                formula="y ~ x1",
                model_type="linear_reg",
                select_rule="pct_loss",
            )

    def test_missing_default_grid_rejected(self):
        ctx, ds = self._ctx_ds()
        with pytest.raises(MCPToolError, match="No default parameter grid"):
            run_nested_tuning(
                ctx=ctx,
                dataset_id=ds,
                formula="y ~ x1",
                model_type="mars",
            )


@pytest.mark.mcp
def test_tool_is_registered_and_annotated():
    import asyncio

    from py_mcp.annotations import READ_ONLY_TOOLS
    from py_mcp.server import mcp

    assert "run_nested_tuning" in READ_ONLY_TOOLS
    tools = asyncio.run(mcp.list_tools()) if hasattr(mcp, "list_tools") else None
    if tools is not None:
        names = {t.name for t in tools}
        assert "run_nested_tuning" in names
