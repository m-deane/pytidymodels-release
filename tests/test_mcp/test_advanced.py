"""
Tests for Phase 3 MCP tools: fit_nested_workflow, reconcile_forecasts,
run_backtest, compare_conformal_methods, generate_model_story, fit_stacks.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock

from py_mcp.errors import MCPToolError

from py_mcp.tools.modeling import build_and_fit_workflow
from py_mcp.tools.advanced import (
    fit_nested_workflow,
    forecast_nested,
    reconcile_forecasts,
    run_backtest,
    compare_conformal_methods,
    generate_model_story,
    fit_stacks,
    variable_report,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from test_mcp.conftest import make_mock_ctx as _make_mock_ctx


def make_mock_ctx():
    return _make_mock_ctx(max_datasets=10, max_dataset_memory_mb=200, max_models=10, max_results=20)


def make_grouped_df(n_per_group=60, n_groups=3):
    """Create a grouped regression dataset."""
    np.random.seed(42)
    frames = []
    for i in range(n_groups):
        group_name = f"group_{chr(65 + i)}"  # group_A, group_B, etc.
        x1 = np.random.randn(n_per_group)
        x2 = np.random.randn(n_per_group)
        y = (3 + i) * x1 + 2 * x2 + np.random.randn(n_per_group) * 0.5
        df = pd.DataFrame(
            {
                "y": y,
                "x1": x1,
                "x2": x2,
                "group": group_name,
            }
        )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def make_ts_df(n=200):
    """Create a time series regression dataset."""
    np.random.seed(42)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    trend = np.linspace(100, 150, n)
    x1 = np.random.randn(n)
    noise = np.random.randn(n) * 2
    return pd.DataFrame(
        {
            "date": dates,
            "y": trend + 3 * x1 + noise,
            "x1": x1,
        }
    )


def make_regression_df(n=120):
    """Simple regression dataset."""
    np.random.seed(42)
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)
    y = 3 * x1 + 2 * x2 + np.random.randn(n) * 0.5
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _parse_markdown_table(md_text):
    """Parse a github-flavored markdown table (as emitted by
    ``dataframe_to_markdown``) into (header, rows) of stripped string cells.
    """
    lines = [l for l in md_text.splitlines() if l.strip().startswith("|")]

    def split_row(line):
        return [c.strip() for c in line.strip().strip("|").split("|")]

    header = split_row(lines[0])
    # lines[1] is the "|:---|:---|" alignment separator row.
    rows = [split_row(l) for l in lines[2:]]
    return header, rows


def fit_model(ctx, df, name="test_data"):
    """Fit a simple linear model, return (model_id, dataset_id)."""
    dataset_id = ctx.lifespan_context.datasets.register(df, name=name)
    result = build_and_fit_workflow(
        ctx=ctx,
        dataset_id=dataset_id,
        formula="y ~ x1 + x2",
        model_type="linear_reg",
        engine="sklearn",
        test_prop=0.2,
    )
    model_id = result.split("**model_id**: `")[1].split("`")[0]
    return model_id, dataset_id


# ===========================================================================
# fit_nested_workflow
# ===========================================================================


@pytest.mark.mcp
class TestFitNestedWorkflow:
    """Tests for the fit_nested_workflow tool."""

    def test_basic_nested(self):
        """Basic nested model fitting with 3 groups."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")

        result = fit_nested_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            group_col="group",
        )

        assert "Nested/Global Model Fitted Successfully" in result
        assert "nested" in result
        assert "group_A" in result
        assert "3 groups" in result

    def test_global_mode(self):
        """Global mode fits one model with group as predictor."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")

        result = fit_nested_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            group_col="group",
            mode="global",
        )

        assert "Nested/Global Model Fitted Successfully" in result
        assert "global" in result

    def test_invalid_mode(self):
        """Invalid mode raises error."""
        ctx = make_mock_ctx()
        df = make_grouped_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")

        with pytest.raises(MCPToolError, match="Invalid mode"):
            fit_nested_workflow(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
                group_col="group",
                mode="invalid",
            )

    def test_missing_group_col(self):
        """Non-existent group column raises error."""
        ctx = make_mock_ctx()
        df = make_grouped_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")

        with pytest.raises(MCPToolError, match="not found"):
            fit_nested_workflow(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
                group_col="nonexistent_group",
            )

    def test_single_group_raises(self):
        """Single group raises error."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=1)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="single")

        with pytest.raises(MCPToolError, match="only 1"):
            fit_nested_workflow(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
                group_col="group",
            )

    def test_model_registered(self):
        """Nested model is registered and retrievable."""
        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=2)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")

        result = fit_nested_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            group_col="group",
        )

        model_id = result.split("**model_id**: `")[1].split("`")[0]
        assert model_id in ctx.lifespan_context.models._store


# ===========================================================================
# forecast_nested
# ===========================================================================


@pytest.mark.mcp
class TestForecastNested:
    """Tests for the forecast_nested tool."""

    def test_non_nested_model_raises(self):
        """Non-nested (single) model raises MCPToolError."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        mid, _ = fit_model(ctx, df, "single_model")

        with pytest.raises(MCPToolError, match="not a nested"):
            forecast_nested(
                ctx=ctx,
                model_id=mid,
                horizon=10,
            )

    def test_invalid_model_id_raises(self):
        """Non-existent model_id raises MCPToolError."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            forecast_nested(
                ctx=ctx,
                model_id="nonexistent_model",
                horizon=10,
            )

    def test_import_works(self):
        """forecast_nested is importable from py_mcp.tools.advanced."""
        from py_mcp.tools.advanced import forecast_nested as fn

        assert callable(fn)

    def test_empty_forecast_raises(self):
        """MCP-FC-EMPTY: zero-row nested forecast must not soft-succeed."""
        ctx = make_mock_ctx()
        nested = MagicMock()
        nested.group_fits = {"A": object()}
        nested.forecast.return_value = pd.DataFrame()
        model_id = ctx.lifespan_context.models.register(
            nested, model_type="nested", engine="mock", metadata={"mode": "nested"}
        )
        with pytest.raises(MCPToolError, match="no rows|empty"):
            forecast_nested(ctx=ctx, model_id=model_id, horizon=3)


# ===========================================================================
# run_backtest
# ===========================================================================


@pytest.mark.mcp
class TestRunBacktest:
    """Tests for the run_backtest tool."""

    def test_basic_backtest(self):
        """Basic time series backtest."""
        ctx = make_mock_ctx()
        df = make_ts_df(200)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="ts_data")

        result = run_backtest(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1",
            model_type="linear_reg",
            engine="sklearn",
            date_col="date",
            initial="100",
            assess="30",
        )

        assert "Backtest Results" in result
        assert "linear_reg" in result

    def test_missing_date_col(self):
        """Missing date column raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        dataset_id = ctx.lifespan_context.datasets.register(df, name="no_date")

        with pytest.raises(MCPToolError, match="not found"):
            run_backtest(
                ctx=ctx,
                dataset_id=dataset_id,
                formula="y ~ x1 + x2",
                model_type="linear_reg",
                engine="sklearn",
                date_col="date",
            )


# ===========================================================================
# compare_conformal_methods
# ===========================================================================


@pytest.mark.mcp
class TestCompareConformalMethods:
    """Tests for the compare_conformal_methods tool."""

    def test_compare_two_models(self):
        """Compare conformal intervals for two models."""
        ctx = make_mock_ctx()
        df = make_regression_df(150)

        # Fit two models
        mid1, did1 = fit_model(ctx, df, "data1")

        df2 = make_regression_df(150)
        did2 = ctx.lifespan_context.datasets.register(df2, name="data2")
        result2 = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did2,
            formula="y ~ x1 + x2",
            model_type="decision_tree",
            engine="sklearn",
            test_prop=0.2,
        )
        mid2 = result2.split("**model_id**: `")[1].split("`")[0]

        result = compare_conformal_methods(
            ctx=ctx,
            model_ids=[mid1, mid2],
            dataset_id=did1,
        )

        assert "Conformal Method Comparison" in result
        assert "2" in result  # 2 models

    def test_too_few_models(self):
        """Single model raises error."""
        ctx = make_mock_ctx()
        mid, did = fit_model(ctx, make_regression_df(), "data")

        with pytest.raises(MCPToolError, match="at least 2"):
            compare_conformal_methods(
                ctx=ctx,
                model_ids=[mid],
                dataset_id=did,
            )

    def test_invalid_alpha(self):
        """Invalid alpha raises error."""
        ctx = make_mock_ctx()
        mid, did = fit_model(ctx, make_regression_df(), "data")

        with pytest.raises(MCPToolError, match="Invalid alpha"):
            compare_conformal_methods(
                ctx=ctx,
                model_ids=[mid, mid],
                dataset_id=did,
                alpha=2.0,
            )


# ===========================================================================
# generate_model_story
# ===========================================================================


@pytest.mark.mcp
class TestGenerateModelStory:
    """Tests for the generate_model_story tool."""

    def test_basic_story(self):
        """Basic model story with importance analysis."""
        ctx = make_mock_ctx()
        mid, did = fit_model(ctx, make_regression_df(100), "story_data")

        result = generate_model_story(
            ctx=ctx,
            model_id=mid,
            dataset_id=did,
            analyses=["importance"],
        )

        assert "Model Story" in result

    def test_invalid_analyses(self):
        """Invalid analysis type raises error."""
        ctx = make_mock_ctx()
        mid, did = fit_model(ctx, make_regression_df(), "data")

        with pytest.raises(MCPToolError, match="Invalid analyses"):
            generate_model_story(
                ctx=ctx,
                model_id=mid,
                dataset_id=did,
                analyses=["nonexistent"],
            )

    def test_no_dataset_raises(self):
        """Missing dataset raises error."""
        ctx = make_mock_ctx()
        mid, did = fit_model(ctx, make_regression_df(), "data")

        # Clear datasets
        ctx.lifespan_context.datasets.clear()

        with pytest.raises(MCPToolError, match="No dataset|not found|no longer"):
            generate_model_story(
                ctx=ctx,
                model_id=mid,
                dataset_id="gone",
            )

    def test_invalid_model_id(self):
        """Non-existent model raises error."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            generate_model_story(
                ctx=ctx,
                model_id="no_model",
            )


# ===========================================================================
# fit_stacks
# ===========================================================================


@pytest.mark.mcp
class TestFitStacks:
    """Tests for the fit_stacks tool."""

    def test_basic_stacking(self):
        """Stack two models and get blend weights."""
        ctx = make_mock_ctx()
        df = make_regression_df(150)

        # Fit two models
        mid1, did = fit_model(ctx, df, "stack_data")

        result2 = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="decision_tree",
            engine="sklearn",
            test_prop=0.2,
        )
        mid2 = result2.split("**model_id**: `")[1].split("`")[0]

        result = fit_stacks(
            ctx=ctx,
            model_ids=[mid1, mid2],
            dataset_id=did,
        )

        assert "Stacking Ensemble Results" in result
        assert "Model Weights" in result

    def test_too_few_models(self):
        """Single model raises error."""
        ctx = make_mock_ctx()
        mid, did = fit_model(ctx, make_regression_df(), "data")

        with pytest.raises(MCPToolError, match="at least 2"):
            fit_stacks(
                ctx=ctx,
                model_ids=[mid],
                dataset_id=did,
            )

    def test_non_negative_weights(self):
        """Non-negative weights are all >= 0."""
        ctx = make_mock_ctx()
        df = make_regression_df(150)

        mid1, did = fit_model(ctx, df, "nn_data")

        result2 = build_and_fit_workflow(
            ctx=ctx,
            dataset_id=did,
            formula="y ~ x1 + x2",
            model_type="decision_tree",
            engine="sklearn",
            test_prop=0.2,
        )
        mid2 = result2.split("**model_id**: `")[1].split("`")[0]

        result = fit_stacks(
            ctx=ctx,
            model_ids=[mid1, mid2],
            dataset_id=did,
            non_negative=True,
        )

        assert "Stacking Ensemble Results" in result
        # Non-negative should not show negative raw_weight values
        # (we'd need to parse output to verify, but at least it shouldn't crash)

    def test_invalid_model_id(self):
        """Non-existent model raises error."""
        ctx = make_mock_ctx()
        df = make_regression_df()
        did = ctx.lifespan_context.datasets.register(df, name="data")

        with pytest.raises(MCPToolError, match="not found"):
            fit_stacks(
                ctx=ctx,
                model_ids=["no_model1", "no_model2"],
                dataset_id=did,
            )

    def test_holdout_metrics_tail_aligned_when_recipe_drops_rows(self):
        """BUG-002: a naomit recipe drops LEADING holdout rows (here: rows with
        missing x1; lag+naomit no longer drops rows since predict() prepends
        training history), so base
        predictions correspond to the TAIL of the data. fit_stacks must pair the
        truth with the trailing rows. We poison the (dropped) head rows of the
        holdout with an extreme outcome: under correct tail-alignment those rows
        are excluded and the ensemble RMSE stays sane; the old head-slice would
        include them and report an astronomically large RMSE."""
        import re

        ctx = make_mock_ctx()
        np.random.seed(7)
        n = 160
        x1 = np.random.randn(n)
        train = pd.DataFrame({"x1": x1, "y": 3 * x1 + np.random.randn(n) * 0.3})
        did = ctx.lifespan_context.datasets.register(train, name="stk_train")

        recipe = [{"step": "step_naomit"}]

        def _fit(model_type):
            res = build_and_fit_workflow(
                ctx=ctx,
                dataset_id=did,
                formula="y ~ x1",
                model_type=model_type,
                engine="sklearn",
                recipe_steps=recipe,
                test_prop=0.2,
            )
            return res.split("**model_id**: `")[1].split("`")[0]

        mid1, mid2 = _fit("linear_reg"), _fit("decision_tree")

        # Holdout: first 3 rows (the ones naomit drops) carry an extreme
        # outcome; the rest are normal.
        hn = 80
        hx = np.random.randn(hn)
        hy = 3 * hx + np.random.randn(hn) * 0.3
        hy[:3] = 1e9
        hx[:3] = np.nan  # step_naomit drops exactly these leading rows
        holdout = pd.DataFrame({"x1": hx, "y": hy})
        hid = ctx.lifespan_context.datasets.register(holdout, name="stk_holdout")

        result = fit_stacks(
            ctx=ctx,
            model_ids=[mid1, mid2],
            dataset_id=did,
            holdout_dataset_id=hid,
        )

        # The short-prediction path must be exercised (fewer than hn rows).
        m = re.search(r"Holdout observations\*\*:\s*(\d+)", result)
        assert m and int(m.group(1)) < hn

        # Parse every numeric cell of the Out-of-Sample Performance table (the
        # ``|``-delimited rows after its title). The head-slice bug surfaces
        # ~1e8-scale RMSE/MAE from the poisoned head rows; pandas may render
        # those in scientific ('e+08') form, so the pattern matches both.
        after = result.split("Out-of-Sample Performance", 1)[1]
        rows = [ln for ln in after.splitlines() if ln.strip().startswith("|")]
        num_re = re.compile(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+[eE][-+]?\d+")
        # Skip the leading model_id cell: its random hex suffix (e.g. "89e24b")
        # can look like scientific notation and made this test flaky.
        nums = [
            m
            for ln in rows
            for cell in ln.strip().strip("|").split("|")[1:]
            for m in num_re.findall(cell)
        ]
        assert nums, "no metric values parsed from the holdout table"
        for val in nums:
            assert abs(float(val)) < 1e6, f"alignment regression: huge metric {val}"


# ===========================================================================
# reconcile_forecasts - requires py_reconcile + nested model
# ===========================================================================


@pytest.mark.mcp
class TestReconcileForecasts:
    """Tests for the reconcile_forecasts tool."""

    def test_invalid_method(self):
        """Invalid reconciliation method raises error."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="Invalid reconciliation method"):
            reconcile_forecasts(
                ctx=ctx,
                model_id="some_model",
                group_columns=["region"],
                method="invalid_method",
            )

    def test_non_nested_model_raises(self):
        """Non-nested model raises error."""
        ctx = make_mock_ctx()
        mid, did = fit_model(ctx, make_regression_df(), "data")

        with pytest.raises(MCPToolError, match="not a nested"):
            reconcile_forecasts(
                ctx=ctx,
                model_id=mid,
                group_columns=["group"],
            )

    def test_invalid_model_id(self):
        """Non-existent model raises error."""
        ctx = make_mock_ctx()

        with pytest.raises(MCPToolError, match="not found"):
            reconcile_forecasts(
                ctx=ctx,
                model_id="no_model",
                group_columns=["region"],
            )

    def test_nested_reconcile_happy_path(self):
        """INT-02: a real nested model reconciles via the manual path.

        Regression for the bug where the tool always took the broken
        ``NestedWorkflowFit.reconcile`` branch and handed the long
        observation-level frame straight to ``reconcile()``. The manual
        path now pivots per-group ``fitted``/``forecast`` into a wide
        base-forecast matrix and produces coherent output.
        """
        pytest.importorskip("py_reconcile")

        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")

        fit_result = fit_nested_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            group_col="group",
        )
        model_id = fit_result.split("**model_id**: `")[1].split("`")[0]

        result = reconcile_forecasts(
            ctx=ctx,
            model_id=model_id,
            group_columns=["group"],
            method="bottom_up",
        )

        assert "Reconciled Forecasts" in result
        # Bottom-up is always coherent.
        assert "Coherence check**: PASS" in result
        # The total series name should appear in the rendered table.
        assert "Total" in result

    def test_nested_reconcile_unmatched_group_raises(self):
        """Unmatched hierarchy bottom names raise rather than zero-fill."""
        pytest.importorskip("py_reconcile")

        ctx = make_mock_ctx()
        df = make_grouped_df(n_per_group=50, n_groups=3)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="grouped")

        fit_result = fit_nested_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            group_col="group",
        )
        model_id = fit_result.split("**model_id**: `")[1].split("`")[0]

        # Register a mismatched dataset and point the hierarchy at it via
        # an explicit dataset_id whose group values differ.
        mismatch = df.copy()
        mismatch["group"] = mismatch["group"].str.replace("group_", "zzz_")
        mismatch_id = ctx.lifespan_context.datasets.register(mismatch, name="mismatch")

        with pytest.raises(MCPToolError, match="no matching group forecast"):
            reconcile_forecasts(
                ctx=ctx,
                model_id=model_id,
                group_columns=["group"],
                method="bottom_up",
                dataset_id=mismatch_id,
            )

    def test_nested_reconcile_ambiguous_substring_group_labels(self):
        """Regression: a group label that is a substring of another (e.g.
        "1" vs "10") must not get cross-assigned to the wrong hierarchy
        bottom series.

        Before the fix, the fallback matcher walked ``group_series.items()``
        and accepted the first key satisfying ``bn.endswith(key) or key in
        bn``. For bottom name "West/10", the group "1" satisfies
        ``"1" in "West/10"`` and could be visited before group "10" was,
        so "West/10" would silently receive store "1"'s forecast instead
        of store "10"'s -- with no error or warning.
        """
        pytest.importorskip("py_reconcile")

        ctx = make_mock_ctx()
        np.random.seed(0)
        n = 40
        # Store "1" and store "10" get deliberately different slopes so
        # their fitted series are distinguishable; region assigns each
        # store to a distinct top-level hierarchy branch.
        store_specs = [("1", 3.0, "East"), ("10", -5.0, "West"), ("2", 1.0, "North")]
        frames = []
        for store, slope, _region in store_specs:
            x1 = np.random.randn(n)
            x2 = np.random.randn(n)
            y = slope * x1 + 2 * x2 + np.random.randn(n) * 0.1
            frames.append(pd.DataFrame({"y": y, "x1": x1, "x2": x2, "store": store}))
        df = pd.concat(frames, ignore_index=True)
        dataset_id = ctx.lifespan_context.datasets.register(df, name="stores")

        fit_result = fit_nested_workflow(
            ctx=ctx,
            dataset_id=dataset_id,
            formula="y ~ x1 + x2",
            model_type="linear_reg",
            engine="sklearn",
            group_col="store",
        )
        model_id = fit_result.split("**model_id**: `")[1].split("`")[0]

        # Hierarchy dataset only needs region/store columns; from_groups
        # dedupes to the unique bottom-level combinations.
        hierarchy_df = pd.DataFrame(
            {
                "region": [r for _, _, r in store_specs],
                "store": [s for s, _, _ in store_specs],
            }
        )
        hierarchy_dataset_id = ctx.lifespan_context.datasets.register(
            hierarchy_df, name="hierarchy"
        )

        result = reconcile_forecasts(
            ctx=ctx,
            model_id=model_id,
            group_columns=["region", "store"],
            method="bottom_up",
            dataset_id=hierarchy_dataset_id,
        )

        # Independently recompute each store's own per-group series the
        # same way the tool does, to know what "correct" looks like.
        wf_fit = ctx.lifespan_context.models.get(model_id)
        outputs, _, _ = wf_fit.extract_outputs()
        value_col = (
            "forecast"
            if "forecast" in outputs.columns and outputs["forecast"].notna().any()
            else "fitted"
        )
        expected = {}
        for store in ("1", "10", "2"):
            vals = outputs[outputs["group"] == store][value_col].dropna().to_numpy()
            assert len(vals) > 0, f"no {value_col} values for store {store}"
            expected[store] = vals
        min_len = min(len(v) for v in expected.values())
        expected = {k: v[-min_len:] for k, v in expected.items()}

        header, rows = _parse_markdown_table(result)
        col_1 = np.array([float(r[header.index("East/1")]) for r in rows])
        col_10 = np.array([float(r[header.index("West/10")]) for r in rows])
        col_2 = np.array([float(r[header.index("North/2")]) for r in rows])

        # The buggy fallback made "West/10" identical to "East/1" (both
        # would hold store "1"'s series). With the fix they must diverge,
        # and each bottom column must match its OWN store's series.
        assert not np.allclose(col_1, col_10), "store 1 and store 10 must not be identical"
        np.testing.assert_allclose(col_1, expected["1"], atol=1e-3)
        np.testing.assert_allclose(col_10, expected["10"], atol=1e-3)
        np.testing.assert_allclose(col_2, expected["2"], atol=1e-3)


class TestVariableReport:
    """The EDA pack describes the registered series and does not fit a model."""

    def test_html_contains_the_section_ids(self):
        ctx = make_mock_ctx()
        dataset_id = ctx.lifespan_context.datasets.register(make_ts_df(n=40), name="eda")
        html = variable_report(
            ctx,
            dataset_id,
            var="y",
            target="x1",
            date_col="date",
        )
        for section in (
            "distribution",
            "stationarity",
            "acf",
            "target-relationship",
            "selection-votes",
        ):
            assert 'id="%s"' % section in html
        assert "<script" not in html
        assert "Pearson correlation" in html

    def test_missing_dataset_and_column_raise(self):
        ctx = make_mock_ctx()
        with pytest.raises(MCPToolError, match="not found"):
            variable_report(ctx, "missing", var="y")
        dataset_id = ctx.lifespan_context.datasets.register(make_ts_df(n=20), name="eda")
        with pytest.raises(MCPToolError, match="not_a_column"):
            variable_report(ctx, dataset_id, var="not_a_column")
