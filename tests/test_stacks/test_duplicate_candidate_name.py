"""
Regression test: Stacks.add_candidates() must reject a duplicate `name`.

Bug: add_candidates() never checked whether `name` (explicit or
auto-generated) had already been registered. A second call reusing the same
name silently clobbered the fitted_models entry registered by the earlier
call (plain dict.update()), and produced duplicate meta-feature column
labels in _prepare_meta_features(). That surfaced later as an opaque,
unrelated-looking error deep inside sklearn/narwhals
(narwhals.exceptions.DuplicateError: "Expected unique column names") instead
of a clear py_stacks-level message naming the actual cause -- or, on older
sklearn versions that silently coerce the DataFrame to a bare ndarray before
fitting, no error at all: BlendedStack.predict()'s meta_X[self.meta_columns]
reindex would silently select the same (already-collided) fitted model's
output for both duplicate-named meta-feature columns, producing a wrong
blended prediction with no error signal.

Fix: add_candidates() now raises a clear ValueError as soon as `name` is
found in self.candidate_names, before any state (self.candidates,
self.candidate_names, self.fitted_models) is mutated.
"""

import pytest
import pandas as pd
import numpy as np

from py_stacks import stacks


class _MockModel:
    """Minimal mock that implements .predict(new_data) -> DataFrame with .pred."""

    def __init__(self, coef: float = 1.0, intercept: float = 0.0):
        self.coef = coef
        self.intercept = intercept

    def predict(self, new_data: pd.DataFrame) -> pd.DataFrame:
        numeric_cols = new_data.select_dtypes(include="number").columns
        if len(numeric_cols) == 0:
            return pd.DataFrame({".pred": np.zeros(len(new_data))})
        x = new_data[numeric_cols[0]].values
        return pd.DataFrame({".pred": self.coef * x + self.intercept})


@pytest.fixture
def sample_data():
    rng = np.random.default_rng(42)
    n = 80
    x = rng.uniform(0, 10, n)
    y = 2.0 * x + 1.0 + rng.normal(0, 0.5, n)
    return pd.DataFrame({"x": x, "y": y})


class TestDuplicateCandidateNameRejected:
    """A duplicate `name` must raise immediately, not corrupt state later."""

    def test_duplicate_explicit_name_raises_before_mutating_state(self, sample_data):
        actual = sample_data["y"].values

        model_1 = _MockModel(coef=2.0, intercept=0.0)
        model_2 = _MockModel(coef=-5.0, intercept=1.0)

        pred_1 = pd.DataFrame(
            {".pred": model_1.predict(sample_data)[".pred"].values, "actual": actual}
        )
        pred_2 = pd.DataFrame(
            {".pred": model_2.predict(sample_data)[".pred"].values, "actual": actual}
        )

        st = stacks().add_candidates(pred_1, name="dup", fitted_models={"dup": model_1})

        # fitted_models correctly bound to model_1 before the second call.
        assert st.fitted_models["dup"] is model_1

        with pytest.raises(ValueError, match="already registered"):
            st.add_candidates(pred_2, name="dup", fitted_models={"dup": model_2})

        # The first registration must be intact -- no silent clobber, and no
        # partial mutation (candidates/candidate_names) from the rejected call.
        assert st.fitted_models["dup"] is model_1
        assert st.candidate_names == ["dup"]
        assert len(st.candidates) == 1

    def test_duplicate_name_message_lists_existing_names(self, sample_data):
        actual = sample_data["y"].values
        model_1 = _MockModel(coef=1.0)

        pred_1 = pd.DataFrame(
            {".pred": model_1.predict(sample_data)[".pred"].values, "actual": actual}
        )

        st = stacks().add_candidates(pred_1, name="linear")

        with pytest.raises(ValueError, match=r"linear"):
            st.add_candidates(pred_1, name="linear")

    def test_distinct_names_still_work_and_blend_succeeds(self, sample_data):
        """Sanity check: the guard doesn't block legitimate distinct-name use."""
        actual = sample_data["y"].values

        model_1 = _MockModel(coef=2.0, intercept=0.0)
        model_2 = _MockModel(coef=-5.0, intercept=1.0)

        pred_1 = pd.DataFrame(
            {".pred": model_1.predict(sample_data)[".pred"].values, "actual": actual}
        )
        pred_2 = pd.DataFrame(
            {".pred": model_2.predict(sample_data)[".pred"].values, "actual": actual}
        )

        blended = (
            stacks()
            .add_candidates(pred_1, name="dup_a", fitted_models={"dup_a": model_1})
            .add_candidates(pred_2, name="dup_b", fitted_models={"dup_b": model_2})
            .blend_predictions(penalty=0.001)
        )

        assert blended.member_models["dup_a"] is model_1
        assert blended.member_models["dup_b"] is model_2
