"""
Tests for WorkflowSet.sensitivity() and py_sensitivity.compare_sensitivity.
"""

import numpy as np
import pandas as pd
import pytest

from py_sensitivity import SensitivityResult, compare_sensitivity


@pytest.fixture
def workflow_set():
    """WorkflowSet with one linear and one random forest workflow."""
    from py_parsnip import linear_reg, rand_forest
    from py_workflowsets import WorkflowSet

    return WorkflowSet.from_cross(
        preproc={"f1": "y ~ x1 + x2 + x3"},
        models={
            "lr": linear_reg().set_engine("sklearn").set_mode("regression"),
            "rf": rand_forest().set_engine("sklearn").set_mode("regression"),
        },
    )


class TestWorkflowSetSensitivity:
    """WorkflowSet.sensitivity() fits each workflow and runs per-model PFI."""

    def test_returns_sensitivity_result(self, workflow_set, linear_regression_data):
        result = workflow_set.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        assert isinstance(result, SensitivityResult)

    def test_has_model_id_column(self, workflow_set, linear_regression_data):
        result = workflow_set.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        assert "model_id" in result.scores.columns

    def test_all_workflows_present(self, workflow_set, linear_regression_data):
        result = workflow_set.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        model_ids = set(result.scores["model_id"].dropna().unique())
        # Both workflows + aggregate
        assert len(model_ids) >= 2

    def test_both_models_identify_x1_top(self, workflow_set, linear_regression_data):
        result = workflow_set.sensitivity(
            linear_regression_data,
            method="pfi",
            n_repeats=10,
            random_state=42,
        )
        # Both the linear and RF fits should rank x1 as most important
        # (the true coefficients are 5 / 2 / 0)
        real_models = result.scores[result.scores["model_id"] != "__aggregate__"]
        for model_id in real_models["model_id"].unique():
            sub = real_models[real_models["model_id"] == model_id]
            sub = sub.sort_values("importance", ascending=False)
            assert (
                sub.iloc[0]["feature"] == "x1"
            ), f"{model_id}: top feature {sub.iloc[0]['feature']}"


class TestCompareSensitivity:
    """Direct compare_sensitivity() on a pre-built fit dict."""

    def test_dict_of_fits(self, linear_regression_data):
        from py_parsnip import linear_reg
        from py_workflows import workflow

        spec = linear_reg().set_engine("sklearn")
        wf1 = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
        wf2 = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)

        fits = {
            "model_A": wf1.fit(linear_regression_data),
            "model_B": wf2.fit(linear_regression_data),
        }

        result = compare_sensitivity(fits, linear_regression_data, method="pfi", n_repeats=3)
        assert isinstance(result, SensitivityResult)
        assert "model_id" in result.scores.columns
        model_ids = set(result.scores["model_id"].dropna().unique())
        assert {"model_A", "model_B"}.issubset(model_ids)

    def test_invalid_label_raises(self):
        with pytest.raises(ValueError, match="label must be"):
            compare_sensitivity({}, pd.DataFrame(), label="invalid")

    def test_empty_fits_raises(self):
        with pytest.raises(ValueError, match="at least one fit"):
            compare_sensitivity({}, pd.DataFrame(), method="pfi")

    def test_aggregate_row_ranked_by_aggregate_importance(self):
        """The '__aggregate__' rows must be ranked by their own aggregate
        importance, not left unranked / ordered by first-fit insertion order.

        Two models disagree on which feature matters most: model m1's data
        makes x1 dominant, model m2's data makes x3 dominant by a wide
        margin. Averaged across both, x3 has the highest mean importance —
        top_n(1) on the '__aggregate__' group must return x3, not x1 (the
        feature that merely happened to be encountered first).
        """
        from py_parsnip import linear_reg
        from py_workflows import workflow

        rng = np.random.default_rng(3)
        n = 300

        x1a, x2a, x3a = (rng.standard_normal(n) for _ in range(3))
        ya = 10 * x1a + 5 * x2a + 0.01 * x3a + rng.standard_normal(n) * 0.1
        df1 = pd.DataFrame({"y": ya, "x1": x1a, "x2": x2a, "x3": x3a})

        x1b, x2b, x3b = (rng.standard_normal(n) for _ in range(3))
        yb = 0.01 * x1b + 0.01 * x2b + 100 * x3b + rng.standard_normal(n) * 0.1
        df2 = pd.DataFrame({"y": yb, "x1": x1b, "x2": x2b, "x3": x3b})

        spec = lambda: linear_reg().set_engine("sklearn")
        fit1 = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec()).fit(df1)
        fit2 = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec()).fit(df2)

        data_selector = lambda label, fit, data: df1 if label == "m1" else df2
        result = compare_sensitivity(
            {"m1": fit1, "m2": fit2},
            df1,
            method="pfi",
            data_selector=data_selector,
            random_state=42,
        )

        agg = result.scores[result.scores["model_id"] == "__aggregate__"]
        assert agg["rank"].notna().all()
        assert agg["importance_category"].notna().all()

        top1 = result.top_n(1)
        top1_agg = top1[top1["model_id"] == "__aggregate__"]
        assert len(top1_agg) == 1
        assert top1_agg.iloc[0]["feature"] == "x3"
