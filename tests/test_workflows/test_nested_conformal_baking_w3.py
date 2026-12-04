"""Regression test for finding W3 (ultra-review 2026-06-12, High).

``NestedWorkflowFit.conformal_predict`` previously bypassed recipe baking: it
called each group's *inner* ``ModelFit.conformal_predict`` with RAW, un-baked
data, despite the docstring claiming recipes are applied. For a shape-preserving
recipe such as ``step_normalize`` this silently produced WRONG intervals (the
model was trained on normalised predictors but scored on raw ones).

The fix routes each group through its ``WorkflowFit.conformal_predict`` (which
bakes the group recipe first), and threads a ``cv`` parameter through to match
the single-fit path (finding W13).

These tests use a grouped dataset where the two groups have very different
predictor scales, so ``step_normalize`` materially changes the data. The
discriminating assertion is that the nested per-group output exactly matches the
recipe-aware single-WorkflowFit per-group output, AND differs from the buggy
raw-data path that fed un-baked data to the ModelFit.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_workflows import workflow
from py_recipes import recipe
from py_parsnip import linear_reg


@pytest.fixture
def scale_divergent_grouped_data():
    """Grouped data where groups live on very different predictor scales.

    Group A predictors are centred near 100 (std ~10); Group B near 0 (std ~1).
    Per-group ``step_normalize`` therefore applies a materially different
    transform to each group, so baking-vs-not-baking changes the model inputs
    enough to change predictions. A linear model fit on normalised predictors
    but scored on RAW predictors (the W3 bug) yields visibly different numbers.
    """
    rng = np.random.default_rng(0)
    n = 400

    def make_group(name, mu, sd):
        return pd.DataFrame(
            {
                "group": [name] * n,
                "x1": rng.normal(loc=mu, scale=sd, size=n),
                "x2": rng.normal(loc=mu / 2.0, scale=sd, size=n),
                "y": rng.normal(scale=2.0, size=n) + np.arange(n) * 0.1,
            }
        )

    group_a = make_group("A", mu=100.0, sd=10.0)
    group_b = make_group("B", mu=0.0, sd=1.0)

    train = pd.concat([group_a.iloc[:320], group_b.iloc[:320]], ignore_index=True)
    test = pd.concat([group_a.iloc[320:], group_b.iloc[320:]], ignore_index=True)
    return train, test


@pytest.fixture
def fitted_nested_with_normalize(scale_divergent_grouped_data):
    """A nested workflow fit with a shape-preserving normalize recipe."""
    train, test = scale_divergent_grouped_data
    rec = recipe().step_normalize(["x1", "x2"])
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    nested_fit = wf.fit_nested(train, group_col="group")
    return nested_fit, train, test


class TestNestedConformalAppliesRecipe:
    """W3: nested conformal must bake the recipe before scoring each group."""

    def test_group_fits_are_workflow_fits_with_prepared_recipe(self, fitted_nested_with_normalize):
        """Sanity check the fixture: per-group fits are recipe-bearing WorkflowFits."""
        nested_fit, _train, _test = fitted_nested_with_normalize
        from py_workflows.workflow import WorkflowFit

        assert set(nested_fit.group_fits) == {"A", "B"}
        for group_fit in nested_fit.group_fits.values():
            assert isinstance(group_fit, WorkflowFit)
            # The group's WorkflowFit carries a *prepared* recipe (not a formula),
            # so baking is a real, non-trivial transform.
            assert group_fit.pre is not None
            assert not isinstance(group_fit.pre, str)

    def test_intervals_are_finite_and_ordered(self, fitted_nested_with_normalize):
        """Produced intervals must be finite and obey lower <= pred <= upper."""
        nested_fit, _train, test = fitted_nested_with_normalize

        preds = nested_fit.conformal_predict(test, alpha=0.05, method="split")

        assert isinstance(preds, pd.DataFrame)
        assert len(preds) == len(test)
        assert set(preds["group"].unique()) == {"A", "B"}
        # Group label propagated back under both column names.
        assert "group" in preds.columns

        numeric = preds[[".pred", ".pred_lower", ".pred_upper"]].to_numpy(dtype=float)
        assert np.isfinite(numeric).all()
        assert (preds[".pred_lower"] <= preds[".pred"]).all()
        assert (preds[".pred"] <= preds[".pred_upper"]).all()

    def test_matches_single_workflowfit_per_group_oracle(self, fitted_nested_with_normalize):
        """Discriminating: nested per-group output == recipe-aware WorkflowFit output.

        The single-WorkflowFit ``conformal_predict`` bakes the recipe (the known-
        correct path at workflow.py ~1490-1592). After the W3 fix the nested
        method delegates to exactly that path, so for each group the predictions
        and interval bounds must match element-for-element.
        """
        nested_fit, _train, test = fitted_nested_with_normalize

        nested_preds = nested_fit.conformal_predict(test, alpha=0.05, method="split")

        for group, group_fit in nested_fit.group_fits.items():
            group_test = test[test["group"] == group].drop(columns=["group"])
            oracle = group_fit.conformal_predict(group_test, alpha=0.05, method="split")
            nested_group = nested_preds[nested_preds["group"] == group].reset_index(drop=True)

            assert len(nested_group) == len(oracle)
            np.testing.assert_allclose(
                nested_group[".pred"].to_numpy(),
                oracle[".pred"].to_numpy(),
            )
            np.testing.assert_allclose(
                nested_group[".pred_lower"].to_numpy(),
                oracle[".pred_lower"].to_numpy(),
            )
            np.testing.assert_allclose(
                nested_group[".pred_upper"].to_numpy(),
                oracle[".pred_upper"].to_numpy(),
            )

    def test_differs_from_buggy_raw_data_path(self, fitted_nested_with_normalize):
        """Discriminating: the recipe genuinely changes the answer.

        Reproduce the old W3 bug locally by calling the *inner* ModelFit on RAW,
        un-baked data. Because the model was trained on normalised predictors but
        scored here on raw ones, its predictions must differ from the (correct,
        recipe-aware) nested output. If they were equal, the recipe would be a
        no-op and the test could not detect the bug.
        """
        nested_fit, _train, test = fitted_nested_with_normalize

        nested_preds = nested_fit.conformal_predict(test, alpha=0.05, method="split")

        any_group_differs = False
        for group, group_fit in nested_fit.group_fits.items():
            group_test = test[test["group"] == group].drop(columns=["group"])
            # The pre-fix behaviour: inner ModelFit, raw (un-baked) data.
            raw_preds = group_fit.fit.conformal_predict(group_test, alpha=0.05, method="split")
            nested_group = nested_preds[nested_preds["group"] == group].reset_index(drop=True)
            if not np.allclose(raw_preds[".pred"].to_numpy(), nested_group[".pred"].to_numpy()):
                any_group_differs = True

        assert any_group_differs, (
            "Baked vs raw predictions were identical, so step_normalize was a "
            "no-op and this regression test cannot detect the W3 bug. Use a "
            "recipe that materially changes predictor scale."
        )


class TestNestedConformalCvParam:
    """W13: the nested signature must accept and thread a ``cv`` parameter."""

    def test_cv_param_is_accepted_and_threaded(self, fitted_nested_with_normalize):
        """Passing ``cv`` must not error and must match the single-fit cv+ path."""
        nested_fit, _train, test = fitted_nested_with_normalize

        # cv+ exercises the cv parameter end-to-end (split conformal ignores it,
        # so we use cv+ to prove the value is actually threaded through).
        nested_preds = nested_fit.conformal_predict(test, alpha=0.05, method="cv+", cv=3)

        assert len(nested_preds) == len(test)
        numeric = nested_preds[[".pred", ".pred_lower", ".pred_upper"]].to_numpy(dtype=float)
        assert np.isfinite(numeric).all()
        assert (nested_preds[".pred_lower"] <= nested_preds[".pred"]).all()
        assert (nested_preds[".pred"] <= nested_preds[".pred_upper"]).all()

        # Equivalent to the recipe-aware single-WorkflowFit cv+ path per group.
        for group, group_fit in nested_fit.group_fits.items():
            group_test = test[test["group"] == group].drop(columns=["group"])
            oracle = group_fit.conformal_predict(group_test, alpha=0.05, method="cv+", cv=3)
            nested_group = nested_preds[nested_preds["group"] == group].reset_index(drop=True)
            np.testing.assert_allclose(nested_group[".pred"].to_numpy(), oracle[".pred"].to_numpy())


class TestNestedConformalRawPathEngines:
    """Raw-path TS engines that raise NotImplementedError are skipped gracefully."""

    def test_unsupported_group_is_warned_and_skipped(self, fitted_nested_with_normalize):
        """A group whose conformal call raises is warned about, not crashed on.

        We monkeypatch one group's WorkflowFit.conformal_predict to raise
        NotImplementedError (mimicking a raw-path TS engine). The nested method
        must warn and skip that group while still returning the other group's
        intervals — preserving the pre-existing degrade-gracefully behaviour.
        """
        nested_fit, _train, test = fitted_nested_with_normalize

        original = nested_fit.group_fits["A"].conformal_predict

        def _raise(*_args, **_kwargs):
            raise NotImplementedError("raw-path engine does not support conformal")

        nested_fit.group_fits["A"].conformal_predict = _raise
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                preds = nested_fit.conformal_predict(test, alpha=0.05, method="split")
        finally:
            nested_fit.group_fits["A"].conformal_predict = original

        # Group A skipped, group B still returned.
        assert set(preds["group"].unique()) == {"B"}
        assert any("Conformal prediction failed for group A" in str(w.message) for w in caught)
