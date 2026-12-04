"""
Regression tests for M-3 and M-4 (ultra review 2026-06-10, report 02).

M-3: ``predict_new_data`` used a head-slice
``preds[".pred"].values[:len(result)]`` which (a) raised a raw pandas
length-mismatch ValueError when a lag/naomit recipe made preds SHORTER
than the input, and (b) truncated the wrong end when preds was longer.
Recipe steps drop LEADING rows, so predictions correspond to the LAST
rows of the input -- the fix tail-aligns and pads leading rows with NaN.

M-4: ``compute_conformal_intervals`` computed "Empirical coverage" with
HEAD-aligned truth (``data[outcome].values[:len(result)]``) against
tail-surviving predictions, reporting coverage on mismatched
(truth, interval) pairs.
"""

import re

import numpy as np
import pandas as pd
import pytest


from test_mcp.conftest import make_mock_ctx


def make_lag_df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    x1 = rng.normal(10, 2, n)
    y = 2 * x1 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"y": y, "x1": x1})


def fit_lag_workflow(train: pd.DataFrame, lags=(3,)):
    """Fit a workflow whose recipe has lag + naomit steps (history-aware)."""
    from py_parsnip import linear_reg
    from py_recipes.recipe import Recipe
    from py_workflows.workflow import Workflow

    rec = Recipe("y ~ x1", train).step_lag(["x1"], lags=list(lags)).step_naomit()
    wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
    return wf.fit(train)


def fit_naomit_workflow(train: pd.DataFrame):
    """Fit a workflow whose recipe drops rows at bake time with NO history
    (step_naomit only), so predict() genuinely returns fewer rows than input."""
    from py_parsnip import linear_reg
    from py_recipes.recipe import Recipe
    from py_workflows.workflow import Workflow

    rec = Recipe("y ~ x1", train).step_naomit()
    wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
    return wf.fit(train)


@pytest.mark.mcp
class TestPredictNewDataRowAlignment:
    """M-3: predict_new_data with a row-dropping (lag+naomit) recipe."""

    def test_lag_recipe_pads_leading_rows_and_tail_aligns(self, monkeypatch):
        from py_mcp.tools import modeling as modeling_mod

        df = make_lag_df(60)
        train, new = df.iloc[:40], df.iloc[40:].reset_index(drop=True)
        # Leading rows with missing x1 are dropped by step_naomit (the recipe
        # has no lag history, so predict() cannot fill them).
        new.loc[:2, "x1"] = np.nan
        wf_fit = fit_naomit_workflow(train)

        # Sanity: the recipe really drops the 3 leading NaN rows.
        direct_preds = wf_fit.predict(new)
        assert len(direct_preds) == len(new) - 3

        ctx = make_mock_ctx()
        did = ctx.lifespan_context.datasets.register(new, name="predict_data")
        model_id = ctx.lifespan_context.models.register(
            fitted_object=wf_fit,
            model_type="linear_reg",
            engine="sklearn",
            metadata={"formula": "y ~ x1"},
        )

        captured = {}
        real_md = modeling_mod.dataframe_to_markdown

        def capture_md(frame, **kwargs):
            captured["df"] = frame
            return real_md(frame, **kwargs)

        monkeypatch.setattr(modeling_mod, "dataframe_to_markdown", capture_md)

        # Pre-fix this raised: "Length of values (17) does not match
        # length of index (20)".
        result = modeling_mod.predict_new_data(ctx=ctx, model_id=model_id, dataset_id=did)
        assert "Predictions" in result

        out = captured["df"]
        assert len(out) == len(new)
        # Leading warm-up rows padded with NaN ...
        assert out[".pred"].iloc[:3].isna().all()
        # ... and surviving predictions tail-aligned, in order.
        np.testing.assert_allclose(
            out[".pred"].iloc[3:].to_numpy(),
            direct_preds[".pred"].to_numpy(),
        )

    def test_lag_recipe_predict_uses_training_history(self):
        """lag + naomit: predict() prepends training history (WF-LAG-PRED), so
        the warm-up rows are NOT dropped and every new row gets a prediction."""
        df = make_lag_df(60)
        train, new = df.iloc[:40], df.iloc[40:].reset_index(drop=True)
        wf_fit = fit_lag_workflow(train, lags=(3,))
        preds = wf_fit.predict(new)
        assert len(preds) == len(new)
        assert not preds[".pred"].isna().any()

    def test_preds_not_shorter_keeps_full_column(self, monkeypatch):
        """No row-dropping recipe: every row gets its prediction (no NaN)."""
        from py_mcp.tools import modeling as modeling_mod
        from py_parsnip import linear_reg
        from py_workflows.workflow import Workflow

        df = make_lag_df(50)
        train, new = df.iloc[:35], df.iloc[35:].reset_index(drop=True)
        wf = Workflow().add_formula("y ~ x1").add_model(linear_reg().set_engine("sklearn"))
        wf_fit = wf.fit(train)

        ctx = make_mock_ctx()
        did = ctx.lifespan_context.datasets.register(new, name="predict_data")
        model_id = ctx.lifespan_context.models.register(
            fitted_object=wf_fit,
            model_type="linear_reg",
            engine="sklearn",
            metadata={"formula": "y ~ x1"},
        )

        captured = {}
        real_md = modeling_mod.dataframe_to_markdown

        def capture_md(frame, **kwargs):
            captured["df"] = frame
            return real_md(frame, **kwargs)

        monkeypatch.setattr(modeling_mod, "dataframe_to_markdown", capture_md)
        modeling_mod.predict_new_data(ctx=ctx, model_id=model_id, dataset_id=did)

        out = captured["df"]
        assert len(out) == len(new)
        assert not out[".pred"].isna().any()
        np.testing.assert_allclose(out[".pred"].to_numpy(), wf_fit.predict(new)[".pred"].to_numpy())


class _StubConformalModel:
    """Stub exposing the same interface compute_conformal_intervals uses.

    Simulates a row-dropping recipe: conformal predictions are returned
    only for the LAST k rows of the input data.
    """

    def __init__(self, preds_df: pd.DataFrame):
        self._preds = preds_df

    def conformal_predict(self, data, alpha=0.05, method="auto"):
        return self._preds


@pytest.mark.mcp
class TestConformalCoverageAlignment:
    """M-4: empirical coverage must use TAIL-aligned truth."""

    def test_coverage_uses_tail_aligned_truth_pairs(self):
        from py_mcp.tools.evaluation import compute_conformal_intervals

        # 10 data rows; the "recipe" drops the first 5, so intervals exist
        # for the LAST 5 rows only. Last-5 truth = [0..4], all inside
        # [-1, 10] -> 100% coverage. First-5 truth = 1000, all OUTSIDE
        # -> the pre-fix head-aligned coverage was 0%.
        data = pd.DataFrame(
            {
                "y": [1000.0] * 5 + [0.0, 1.0, 2.0, 3.0, 4.0],
                "x1": np.arange(10, dtype=float),
            }
        )
        preds = pd.DataFrame(
            {
                ".pred": [2.0] * 5,
                ".pred_lower": [-1.0] * 5,
                ".pred_upper": [10.0] * 5,
            }
        )

        ctx = make_mock_ctx()
        did = ctx.lifespan_context.datasets.register(data, name="conformal_data")
        model_id = ctx.lifespan_context.models.register(
            fitted_object=_StubConformalModel(preds),
            model_type="linear_reg",
            engine="sklearn",
            metadata={"formula": "y ~ x1"},
        )

        result = compute_conformal_intervals(
            ctx=ctx, model_id=model_id, dataset_id=did, alpha=0.05, method="split"
        )

        match = re.search(r"Empirical coverage\*\*: ([\d.]+)%", result)
        assert match, f"No coverage line in result:\n{result}"
        coverage = float(match.group(1))
        assert coverage == pytest.approx(100.0), (
            f"Coverage {coverage}% -- truth was not tail-aligned to the "
            "surviving predictions (head-aligned bug gives 0%)"
        )

    def test_end_to_end_with_row_dropping_recipe(self):
        """Real lag+naomit workflow: coverage computed on matched pairs."""
        from py_mcp.tools.evaluation import compute_conformal_intervals

        df = make_lag_df(80)
        train, new = df.iloc[:60], df.iloc[60:].reset_index(drop=True)
        wf_fit = fit_lag_workflow(train, lags=(3,))

        ctx = make_mock_ctx()
        did = ctx.lifespan_context.datasets.register(new, name="conformal_data")
        model_id = ctx.lifespan_context.models.register(
            fitted_object=wf_fit,
            model_type="linear_reg",
            engine="sklearn",
            metadata={"formula": "y ~ x1"},
        )

        result = compute_conformal_intervals(
            ctx=ctx, model_id=model_id, dataset_id=did, alpha=0.1, method="split"
        )

        match = re.search(r"Empirical coverage\*\*: ([\d.]+)%", result)
        assert match, f"No coverage line in result:\n{result}"
        # Low-noise linear data: tail-aligned truth should be covered at a
        # high rate. The head-aligned bug shifts the pairs by 3 positions.
        assert float(match.group(1)) >= 80.0


@pytest.mark.mcp
class TestCompareConformalMethodsCoverageAlignment:
    """M-4 sibling bug (advanced.py): compare_conformal_methods must also use
    TAIL-aligned truth, mirroring the fix already applied to
    compute_conformal_intervals (evaluation.py)."""

    def test_coverage_uses_tail_aligned_truth_pairs(self, monkeypatch):
        from py_mcp.tools import advanced as advanced_mod
        from py_mcp.tools.advanced import compare_conformal_methods

        # 10 data rows; the "recipe" drops the first 5, so intervals exist
        # for the LAST 5 rows only. Last-5 truth = [0..4], all inside
        # [-1, 10] -> 100% coverage. First-5 truth = 1000, all OUTSIDE
        # -> the pre-fix head-aligned coverage was 0%.
        data = pd.DataFrame(
            {
                "y": [1000.0] * 5 + [0.0, 1.0, 2.0, 3.0, 4.0],
                "x1": np.arange(10, dtype=float),
            }
        )
        preds = pd.DataFrame(
            {
                ".pred": [2.0] * 5,
                ".pred_lower": [-1.0] * 5,
                ".pred_upper": [10.0] * 5,
            }
        )

        ctx = make_mock_ctx()
        did = ctx.lifespan_context.datasets.register(data, name="conformal_data")
        mid1 = ctx.lifespan_context.models.register(
            fitted_object=_StubConformalModel(preds),
            model_type="linear_reg",
            engine="sklearn",
            metadata={"formula": "y ~ x1"},
        )
        mid2 = ctx.lifespan_context.models.register(
            fitted_object=_StubConformalModel(preds),
            model_type="decision_tree",
            engine="sklearn",
            metadata={"formula": "y ~ x1"},
        )

        captured = {}
        real_md = advanced_mod.dataframe_to_markdown

        def capture_md(frame, **kwargs):
            if "coverage" in frame.columns:
                captured["df"] = frame
            return real_md(frame, **kwargs)

        monkeypatch.setattr(advanced_mod, "dataframe_to_markdown", capture_md)

        compare_conformal_methods(
            ctx=ctx, model_ids=[mid1, mid2], dataset_id=did, alpha=0.05, method="split"
        )

        assert "df" in captured, "comparison table was never rendered"
        coverages = captured["df"]["coverage"]
        assert coverages.tolist() == pytest.approx([100.0, 100.0]), (
            f"coverage values {coverages.tolist()} -- truth was not "
            "tail-aligned to the surviving predictions (head-aligned bug "
            "gives 0%)"
        )

    def test_end_to_end_with_row_dropping_recipe(self, monkeypatch):
        """Real lag+naomit workflow: coverage computed on matched pairs."""
        from py_mcp.tools import advanced as advanced_mod
        from py_mcp.tools.advanced import compare_conformal_methods

        df = make_lag_df(80)
        train, new = df.iloc[:60], df.iloc[60:].reset_index(drop=True)
        wf_fit1 = fit_lag_workflow(train, lags=(3,))
        wf_fit2 = fit_lag_workflow(train, lags=(3,))

        ctx = make_mock_ctx()
        did = ctx.lifespan_context.datasets.register(new, name="conformal_data")
        mid1 = ctx.lifespan_context.models.register(
            fitted_object=wf_fit1,
            model_type="linear_reg",
            engine="sklearn",
            metadata={"formula": "y ~ x1"},
        )
        mid2 = ctx.lifespan_context.models.register(
            fitted_object=wf_fit2,
            model_type="linear_reg",
            engine="sklearn",
            metadata={"formula": "y ~ x1"},
        )

        captured = {}
        real_md = advanced_mod.dataframe_to_markdown

        def capture_md(frame, **kwargs):
            if "coverage" in frame.columns:
                captured["df"] = frame
            return real_md(frame, **kwargs)

        monkeypatch.setattr(advanced_mod, "dataframe_to_markdown", capture_md)

        compare_conformal_methods(
            ctx=ctx, model_ids=[mid1, mid2], dataset_id=did, alpha=0.1, method="split"
        )

        assert "df" in captured, "comparison table was never rendered"
        coverages = captured["df"]["coverage"]
        # Low-noise linear data: tail-aligned truth should be covered at a
        # high rate. The head-aligned bug shifts the pairs by 3 positions
        # and craters this well below 80%.
        assert (coverages >= 80.0).all(), (
            f"coverage values {coverages.tolist()} too low -- truth was "
            "not tail-aligned to the surviving predictions"
        )
