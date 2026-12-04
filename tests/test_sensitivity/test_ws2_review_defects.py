"""Defects found in the December 2026 py_sensitivity review.

Each test encodes a closed form or a call that raised on origin/main.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg
from py_sensitivity.exceptions import SensitivityError
from py_workflows import workflow


def _interaction_frame(n=400, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(loc=2.0, scale=0.4, size=n)
    x2 = rng.normal(loc=4.0, scale=0.4, size=n)
    y = 3.0 * x1 * x2
    if noise:
        y = y + rng.normal(scale=noise, size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def _interaction_fit(frame=None):
    frame = _interaction_frame() if frame is None else frame
    return (
        workflow().add_formula("y ~ x1 + x2 + x1:x2").add_model(linear_reg()).fit(frame),
        frame,
    )


def _additive_frame():
    rng = np.random.default_rng(1)
    n = 180
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 1.5 + 2.0 * x1 - 0.5 * x2
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


class TestBareModelFitIntercept:
    """A bare ModelFit is trained on an Intercept column the raw frame does not have."""

    def test_statsmodels_pdp_slope_equals_coefficient(self):
        frame = _additive_frame()
        fit = linear_reg().set_engine("statsmodels").fit(frame, formula="y ~ x1 + x2")
        result = fit.sensitivity(
            frame, method="pdp", variables=["x1"], grid_resolution=8, caveats=False
        )
        curve = result.curves.sort_values("feature_value")
        slope = np.polyfit(curve["feature_value"], curve["effect"], 1)[0]
        assert slope == pytest.approx(2.0, abs=1e-8)

    def test_statsmodels_pfi_ranks_the_larger_coefficient(self):
        frame = _additive_frame()
        fit = linear_reg().set_engine("statsmodels").fit(frame, formula="y ~ x1 + x2")
        scores = fit.sensitivity(frame, method="pfi", n_repeats=4, caveats=False).scores
        by_name = scores.set_index("feature")["importance"]
        assert by_name["x1"] > by_name["x2"] > 0

    def test_xgboost_pdp_runs(self):
        pytest.importorskip("xgboost")
        frame = _additive_frame()
        fit = boost_tree(trees=20).set_engine("xgboost").fit(frame, formula="y ~ x1 + x2")
        scores = fit.sensitivity(
            frame, method="pdp", variables=["x1"], grid_resolution=6, caveats=False
        ).scores
        assert np.isfinite(scores["importance"]).all()
        assert scores["importance"].iloc[0] > 0

    def test_missing_real_column_still_raises(self):
        from py_sensitivity.engines._common import build_feature_matrix
        from py_sensitivity.preprocess import PreprocessBridge

        frame = _additive_frame()
        fit = linear_reg().set_engine("statsmodels").fit(frame, formula="y ~ x1 + x2")
        thin = frame.drop(columns=["x2"])
        with pytest.raises(SensitivityError, match="x2"):
            build_feature_matrix(fit, PreprocessBridge(fit), thin, "y")


class TestFormulaInteraction:
    """A formula product is a column of the design, not a column of the data.

    The marginal effect of x1 is 3 * E[x2]. Editing the baked x1 column and
    leaving x1:x2 at its observed values reports a slope of 0.
    """

    def test_pdp_slope_is_the_marginal_effect(self):
        fit, frame = _interaction_fit()
        result = fit.sensitivity(
            frame, method="pdp", variables=["x1"], grid_resolution=12, caveats=False
        )
        curve = result.curves.sort_values("feature_value")
        slope = np.polyfit(curve["feature_value"], curve["effect"], 1)[0]
        assert slope == pytest.approx(3.0 * frame["x2"].mean(), rel=1e-6)

    def test_h_statistic_is_one_for_a_pure_product_and_zero_when_additive(self):
        # Centered inputs: the marginal PDPs of a product are ~0, so H² is 1.
        # Uncentered inputs fold most of the product into those marginals.
        rng = np.random.default_rng(0)
        n = 300
        frame = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
        frame["y"] = 3.0 * frame["x1"] * frame["x2"]
        fit = workflow().add_formula("y ~ x1 + x2 + x1:x2").add_model(linear_reg()).fit(frame)
        product = fit.sensitivity(
            frame, method="h_statistic", variables=["x1", "x2"], grid_resolution=8, caveats=False
        )
        assert product.scores["h_squared"].iloc[0] == pytest.approx(1.0, abs=1e-2)

        additive = _additive_frame()
        additive_fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(additive)
        flat = additive_fit.sensitivity(
            additive, method="h_statistic", variables=["x1", "x2"], grid_resolution=8, caveats=False
        )
        assert flat.scores["h_squared"].iloc[0] == pytest.approx(0.0, abs=1e-8)

    def test_pdp_2d_surface_is_the_product_not_a_flat_zero(self):
        fit, frame = _interaction_fit()
        surface = fit.sensitivity(
            frame,
            method="pdp_2d",
            variables=["x1", "x2"],
            pairs=[("x1", "x2")],
            grid_resolution=6,
            caveats=False,
        )
        assert surface.curves["effect"].abs().max() > 1.0

    def test_ale_2d_surface_is_not_flat(self):
        fit, frame = _interaction_fit()
        surface = fit.sensitivity(
            frame,
            method="ale_2d",
            variables=["x1", "x2"],
            pairs=[("x1", "x2")],
            n_bins=5,
            caveats=False,
        )
        assert surface.curves["effect"].abs().max() > 0.5

    def test_default_pfi_credits_the_raw_inputs(self):
        fit, frame = _interaction_fit(_interaction_frame(noise=0.05))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            scores = fit.sensitivity(frame, method="pfi", n_repeats=6, caveats=False).scores
        by_name = scores.set_index("feature")["importance"]
        assert "x1:x2" not in by_name.index
        assert by_name["x1"] > 0.2
        assert by_name["x2"] > 0.2

    def test_tornado_gap_matches_the_closed_form(self):
        fit, frame = _interaction_fit()
        shock = 0.1
        result = fit.sensitivity(
            frame,
            method="tornado",
            variables=["x1"],
            shock_pct=shock,
            shock_type="additive",
            caveats=False,
        )
        gap = abs(2.0 * 3.0 * shock * frame["x2"].mean())
        assert result.scores["importance"].iloc[0] == pytest.approx(gap, rel=1e-6)


class TestCaveatsAndJobs:
    def test_tornado_and_elasticity_flag_correlated_inputs(self):
        rng = np.random.default_rng(2)
        n = 120
        x = rng.normal(size=n)
        frame = pd.DataFrame(
            {
                "y": 2.0 * x + rng.normal(scale=0.05, size=n),
                "a": x,
                "b": x + rng.normal(scale=0.02, size=n),
            }
        )
        fit = workflow().add_formula("y ~ a + b").add_model(linear_reg()).fit(frame)
        for method in ("tornado", "elasticity"):
            result = fit.sensitivity(frame, method=method, variables=["a", "b"], caveats=True)
            codes = [item["code"] for item in result.metadata["caveats"]]
            assert "correlated_features" in codes, method

    def test_pdp_n_jobs_above_one_warns_and_one_does_not(self):
        frame = _additive_frame()
        fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(frame)
        with pytest.warns(UserWarning, match="n_jobs"):
            fit.sensitivity(frame, method="pdp", grid_resolution=4, n_jobs=2, caveats=False)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit.sensitivity(frame, method="pdp", grid_resolution=4, caveats=False)
        assert not any("n_jobs" in str(item.message) for item in caught)

    def test_morris_constant_input_is_a_caveat_and_all_constant_raises(self):
        pytest.importorskip("SALib")
        frame = _additive_frame().assign(flat=4.0)
        fit = workflow().add_formula("y ~ x1 + flat").add_model(linear_reg()).fit(frame)
        mixed = fit.sensitivity(
            frame,
            method="morris",
            variables=["x1", "flat"],
            n_trajectories=4,
            caveats=False,
        )
        codes = [item["code"] for item in mixed.metadata["caveats"]]
        assert "constant_input" in codes
        assert mixed.scores.set_index("feature").loc["x1", "importance"] > 0

        with pytest.raises(SensitivityError, match="constant"):
            fit.sensitivity(
                frame,
                method="morris",
                variables=["flat"],
                n_trajectories=4,
                caveats=False,
            )
