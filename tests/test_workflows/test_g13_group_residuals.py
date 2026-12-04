"""
Tests for G13: per-group residual capabilities on NestedWorkflowFit.

Covers:
  - get_group_residuals() returns the correct shape/sign per group
  - fit_residuals() produces a new NestedWorkflowFit with .residual_fits
  - Original NestedWorkflowFit is not mutated by fit_residuals()
  - fit_residuals() warns (not raises) for partially-failed groups
  - fit_residuals() raises ValueError when residual_model_spec has no engine
  - n_iterations=2 populates residual_stage_fits with two stages
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_workflows import workflow


@pytest.fixture
def grouped_data():
    """Small grouped dataset with two groups, numeric predictors, numeric outcome."""
    np.random.seed(0)
    n = 40
    return pd.DataFrame(
        {
            "date": pd.date_range("2021-01-01", periods=n),
            "group": ["A"] * (n // 2) + ["B"] * (n // 2),
            "x1": np.random.randn(n),
            "x2": np.random.randn(n),
            "y": np.random.randn(n),
        }
    )


@pytest.fixture
def nested_fit(grouped_data):
    wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
    return wf.fit_nested(grouped_data, group_col="group")


# ---------------------------------------------------------------------------
# get_group_residuals
# ---------------------------------------------------------------------------


class TestGetGroupResiduals:
    def test_returns_dict_with_all_groups(self, nested_fit):
        resids = nested_fit.get_group_residuals()
        assert isinstance(resids, dict)
        assert set(resids.keys()) == {"A", "B"}

    def test_residuals_are_series(self, nested_fit):
        resids = nested_fit.get_group_residuals()
        for group, r in resids.items():
            assert isinstance(r, pd.Series), f"Group {group}: expected Series"

    def test_residuals_non_empty(self, nested_fit):
        resids = nested_fit.get_group_residuals()
        for group, r in resids.items():
            assert len(r) > 0, f"Group {group}: residuals are empty"

    def test_residuals_finite(self, nested_fit):
        resids = nested_fit.get_group_residuals()
        for group, r in resids.items():
            assert r.notna().all(), f"Group {group}: NaN in residuals"

    def test_residuals_mean_near_zero_for_linear_model(self, nested_fit):
        """OLS residuals should have mean ~0 for the training split."""
        resids = nested_fit.get_group_residuals()
        for group, r in resids.items():
            assert (
                abs(r.mean()) < 1.0
            ), f"Group {group}: residual mean {r.mean():.4f} suspiciously large"

    def test_per_group_sizes_match_training_rows(self, grouped_data, nested_fit):
        """Each group has n//2 = 20 training rows."""
        resids = nested_fit.get_group_residuals()
        expected = len(grouped_data) // 2  # 20 per group
        for group, r in resids.items():
            assert len(r) == expected, f"Group {group}: expected {expected} residuals, got {len(r)}"


# ---------------------------------------------------------------------------
# fit_residuals
# ---------------------------------------------------------------------------


class TestFitResiduals:
    def test_returns_new_instance(self, nested_fit):
        spec = linear_reg().set_engine("sklearn")
        new_fit = nested_fit.fit_residuals(spec)
        assert new_fit is not nested_fit

    def test_original_not_mutated(self, nested_fit):
        spec = linear_reg().set_engine("sklearn")
        nested_fit.fit_residuals(spec)
        assert not hasattr(
            nested_fit, "residual_fits"
        ), "fit_residuals() must not mutate the original NestedWorkflowFit"

    def test_residual_fits_populated(self, nested_fit):
        spec = linear_reg().set_engine("sklearn")
        new_fit = nested_fit.fit_residuals(spec)
        assert hasattr(new_fit, "residual_fits")
        assert set(new_fit.residual_fits.keys()) == {"A", "B"}

    def test_residual_fits_are_workflowfit(self, nested_fit):
        from py_workflows import WorkflowFit

        spec = linear_reg().set_engine("sklearn")
        new_fit = nested_fit.fit_residuals(spec)
        for group, rf in new_fit.residual_fits.items():
            assert isinstance(
                rf, WorkflowFit
            ), f"Group {group}: expected WorkflowFit, got {type(rf)}"

    def test_residual_fit_can_predict(self, nested_fit, grouped_data):
        spec = linear_reg().set_engine("sklearn")
        new_fit = nested_fit.fit_residuals(spec)
        # Pick group A data (without the group col)
        group_a = grouped_data[grouped_data["group"] == "A"].drop(columns=["group", "y"])
        preds = new_fit.residual_fits["A"].predict(group_a)
        assert ".pred" in preds.columns
        assert len(preds) == len(group_a)

    def test_no_engine_raises_valueerror(self, nested_fit):
        """fit_residuals() raises ValueError when spec.engine is explicitly None."""
        from py_parsnip.model_spec import ModelSpec
        from dataclasses import replace as dc_replace

        base_spec = linear_reg()
        # Force engine=None to simulate a spec that has not had set_engine() called
        no_engine_spec = dc_replace(base_spec, engine=None)
        with pytest.raises(ValueError, match="engine"):
            nested_fit.fit_residuals(no_engine_spec)

    def test_n_iterations_2_populates_stage_fits(self, nested_fit):
        spec = linear_reg().set_engine("sklearn")
        new_fit = nested_fit.fit_residuals(spec, n_iterations=2)
        assert hasattr(new_fit, "residual_stage_fits")
        for group, stages in new_fit.residual_stage_fits.items():
            assert len(stages) == 2, f"Group {group}: expected 2 stage fits, got {len(stages)}"

    def test_verbose_does_not_raise(self, nested_fit, capsys):
        spec = linear_reg().set_engine("sklearn")
        new_fit = nested_fit.fit_residuals(spec, verbose=True)
        captured = capsys.readouterr()
        assert "fit_residuals" in captured.out.lower() or "done" in captured.out.lower()

    def test_group_fits_on_new_instance_unchanged(self, nested_fit):
        """The original group_fits must still work after fit_residuals()."""
        spec = linear_reg().set_engine("sklearn")
        new_fit = nested_fit.fit_residuals(spec)
        assert set(new_fit.group_fits.keys()) == {"A", "B"}


# ---------------------------------------------------------------------------
# fit_residuals() row alignment when a NaN sits in the MIDDLE of the series
# ---------------------------------------------------------------------------


class TestFitResidualsMidSeriesNaNAlignment:
    """Regression test for a row-misalignment bug in fit_residuals().

    When the base model drops a row for a reason other than a leading
    step_lag/step_naomit trim (e.g. a genuinely missing predictor value in
    the middle of the series, dropped by mold()'s own NaN handling),
    fit_residuals() used to blindly assume the dropped row(s) were the
    FIRST rows of ``group_train_data`` (``train_no_group.iloc[-n:]``). That
    silently paired each residual target with the wrong predictor row
    whenever the true dropped row was not the first one. This fixes it by
    re-deriving exactly which rows survived via mold() (the same
    deterministic function the base fit used) instead of guessing.
    """

    @pytest.fixture
    def grouped_data_mid_series_nan(self):
        """Single-group dataset with a NaN predictor at row 20 of 40 (mid-series)."""
        np.random.seed(3)
        n = 40
        df = pd.DataFrame(
            {
                "group": ["A"] * n,
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
            }
        )
        df["y"] = 2 * df["x1"] - df["x2"] + np.random.randn(n) * 0.05
        df.loc[20, "x2"] = np.nan  # missing predictor mid-series, not at the start
        return df

    @pytest.fixture
    def nested_fit_mid_series_nan(self, grouped_data_mid_series_nan):
        # step_normalize (not step_naomit) so the mid-series NaN survives recipe
        # baking and is only dropped later, by mold()'s own NaN handling inside
        # the base fit.
        rec = recipe("y ~ x1 + x2").step_normalize(["x1"])
        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return wf.fit_nested(
                grouped_data_mid_series_nan,
                group_col="group",
                per_group_prep=True,
                min_group_size=5,
            )

    def test_residual_targets_paired_with_correct_predictor_rows(self, nested_fit_mid_series_nan):
        nested = nested_fit_mid_series_nan

        # Ground truth: the training row the FIRST surviving residual belongs to
        # is the first row of group_train_data after dropping row 20 (the NaN row).
        group_train_data = nested.group_train_data["A"].reset_index(drop=True)
        expected_first_row = (
            group_train_data.drop(index=20).reset_index(drop=True).iloc[0][["x1", "x2"]]
        )

        outputs, _, _ = nested.group_fits["A"].extract_outputs()
        train_rows = outputs[outputs["split"] == "train"].reset_index(drop=True)
        resid_true_first = (train_rows["actuals"] - train_rows["fitted"]).values[0]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resid_fit = nested.fit_residuals(linear_reg().set_engine("sklearn"))

        used_train = (
            resid_fit.residual_fits["A"]
            .fit.fit_data["original_training_data"]
            .reset_index(drop=True)
        )

        # The predictor row paired with the first residual must be the TRUE
        # first surviving row, not whatever a blind tail-trim happened to keep.
        pd.testing.assert_series_equal(
            used_train.iloc[0][["x1", "x2"]].astype(float),
            expected_first_row.astype(float),
            check_names=False,
        )
        assert np.isclose(used_train.iloc[0]["__residual__"], resid_true_first)

    def test_no_nan_predictor_leaks_into_residual_frame(self, nested_fit_mid_series_nan):
        """The dropped (NaN) row must not appear among the residual-model's rows."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            resid_fit = nested_fit_mid_series_nan.fit_residuals(linear_reg().set_engine("sklearn"))
        used_train = resid_fit.residual_fits["A"].fit.fit_data["original_training_data"]
        assert used_train["x2"].notna().all()
