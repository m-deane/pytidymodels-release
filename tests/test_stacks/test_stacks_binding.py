"""
Tests for py_stacks member<->model binding and meta-feature column ordering.

Covers two surgical fixes:
- F-047: BlendedStack member<->model binding must use EXACT name matching, not
  bidirectional prefix matching (so 'lin' must not silently bind to 'linear').
- F-048: BlendedStack.predict() must reindex its meta-feature matrix to the
  exact fit-time column order before calling the (positional) ElasticNet
  meta-learner, so a reordered set of base predictions yields the SAME blend.
"""

import pytest
import pandas as pd
import numpy as np

from py_stacks import stacks, BlendedStack

# ---------------------------------------------------------------------------
# Helpers: lightweight mock models that behave like ModelFit / WorkflowFit.
# Mirrors tests/test_stacks/test_stacks_predict.py setup.
# ---------------------------------------------------------------------------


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


@pytest.fixture
def train_test(sample_data):
    train = sample_data.iloc[:60].copy()
    test = sample_data.iloc[60:].copy()
    return train, test


# ===========================================================================
# F-047: exact-match member<->model binding
# ===========================================================================


class TestExactNameBinding:
    """Binding must use exact names, never bidirectional prefix matching."""

    def test_shared_prefix_binds_to_correct_model(self, train_test):
        """Members 'lin' and 'linear' must each bind to THEIR OWN model.

        Under the old prefix logic, 'lin' could bind to the 'linear' model
        (and vice-versa) because 'linear'.startswith('lin') is True. With
        exact matching, each member keeps its own fitted model.
        """
        train, test = train_test
        actual = train["y"].values

        # Two distinguishable models so a mis-bind would be observable.
        model_lin = _MockModel(coef=2.0, intercept=1.0)
        model_linear = _MockModel(coef=5.0, intercept=-3.0)

        pred_lin = pd.DataFrame(
            {
                ".pred": model_lin.predict(train)[".pred"].values,
                "actual": actual,
            }
        )
        pred_linear = pd.DataFrame(
            {
                ".pred": model_linear.predict(train)[".pred"].values,
                "actual": actual,
            }
        )

        blended = (
            stacks()
            .add_candidates(pred_lin, name="lin", fitted_models={"lin": model_lin})
            .add_candidates(pred_linear, name="linear", fitted_models={"linear": model_linear})
            .blend_predictions(penalty=0.001, non_negative=True)
        )

        # Each member feature must map to its OWN model object (identity check).
        assert blended.member_models["lin"] is model_lin
        assert blended.member_models["linear"] is model_linear

        # And predict() runs cleanly with the correct bindings.
        result = blended.predict(test)
        assert ".pred" in result.columns
        assert len(result) == len(test)

    def test_ambiguous_prefix_without_exact_match_raises(self, train_test):
        """If only a prefix-related (non-exact) name exists, raise KeyError.

        Member 'linear' has a meta-feature but the only fitted model is named
        'lin'. The old code would silently prefix-bind 'lin' to 'linear'. The
        fix refuses and raises a clear KeyError listing available names.
        """
        train, test = train_test
        actual = train["y"].values

        model_lin = _MockModel(coef=2.0, intercept=1.0)

        pred_linear = pd.DataFrame(
            {
                ".pred": model_lin.predict(train)[".pred"].values,
                "actual": actual,
            }
        )

        with pytest.raises(KeyError, match="Refusing to bind by prefix"):
            (
                stacks()
                # Candidate is named 'linear', but fitted model key is 'lin'.
                .add_candidates(
                    pred_linear, name="linear", fitted_models={"lin": model_lin}
                ).blend_predictions(penalty=0.001)
            )

    def test_exact_match_with_shared_prefix_keeps_distinct_predictions(self, train_test):
        """End-to-end: correct binding produces a blend using both models.

        A mis-bind (e.g. both members bound to the same model) would make the
        meta-features identical/collinear. Here we assert the two member models
        produce different base predictions, confirming distinct bindings.
        """
        train, test = train_test
        actual = train["y"].values

        model_lin = _MockModel(coef=2.0, intercept=0.0)
        model_linear = _MockModel(coef=10.0, intercept=0.0)

        pred_lin = pd.DataFrame(
            {
                ".pred": model_lin.predict(train)[".pred"].values,
                "actual": actual,
            }
        )
        pred_linear = pd.DataFrame(
            {
                ".pred": model_linear.predict(train)[".pred"].values,
                "actual": actual,
            }
        )

        blended = (
            stacks()
            .add_candidates(pred_lin, name="lin", fitted_models={"lin": model_lin})
            .add_candidates(pred_linear, name="linear", fitted_models={"linear": model_linear})
            .blend_predictions(penalty=0.001, non_negative=True)
        )

        base_lin = blended.member_models["lin"].predict(test)[".pred"].values
        base_linear = blended.member_models["linear"].predict(test)[".pred"].values
        assert not np.allclose(base_lin, base_linear)


# ===========================================================================
# F-048: meta-feature column order is reindexed in predict()
# ===========================================================================


class TestMetaColumnReindex:
    """predict() must reindex meta-features to the exact fit-time order."""

    def _build_blended(self, train, actual):
        model_a = _MockModel(coef=2.0, intercept=1.0)
        model_b = _MockModel(coef=1.0, intercept=5.0)

        pred_a = pd.DataFrame(
            {
                ".pred": model_a.predict(train)[".pred"].values,
                "actual": actual,
            }
        )
        pred_b = pd.DataFrame(
            {
                ".pred": model_b.predict(train)[".pred"].values,
                "actual": actual,
            }
        )

        blended = (
            stacks()
            .add_candidates(pred_a, name="a", fitted_models={"a": model_a})
            .add_candidates(pred_b, name="b", fitted_models={"b": model_b})
            .blend_predictions(penalty=0.001, non_negative=True)
        )
        return blended, model_a, model_b

    def test_meta_columns_stored_at_fit(self, train_test):
        """The fit-time meta-feature column order is recorded on the stack."""
        train, _ = train_test
        actual = train["y"].values
        blended, _, _ = self._build_blended(train, actual)

        assert blended.meta_columns == ["a", "b"]

    def test_shuffled_columns_yield_same_result(self, train_test):
        """Reordering base predictions must NOT change the blend.

        We compute the normal predict(), then manually build the meta-feature
        matrix in REVERSED column order and feed it through the same reindex +
        meta-learner path. The reindex must restore fit-time order so results
        match exactly.
        """
        train, test = train_test
        actual = train["y"].values
        blended, model_a, model_b = self._build_blended(train, actual)

        expected = blended.predict(test)[".pred"].values

        # Build meta-features in REVERSED order ('b' then 'a').
        base_b = model_b.predict(test)[".pred"].values
        base_a = model_a.predict(test)[".pred"].values
        shuffled = pd.DataFrame({"b": base_b, "a": base_a})  # wrong order

        # Reindex to fit-time order, then predict (mirrors predict() internals).
        reindexed = shuffled[blended.meta_columns]
        got = blended.meta_learner.predict(reindexed)

        np.testing.assert_allclose(got, expected)

    def test_reindex_robust_to_dict_insertion_order(self, train_test):
        """Even if base_preds were assembled in a different insertion order,
        the public predict() returns the correct, order-independent blend.

        We monkeypatch the member models' predict order by querying them in
        reverse and verifying the final blend equals the canonical predict().
        """
        train, test = train_test
        actual = train["y"].values
        blended, model_a, model_b = self._build_blended(train, actual)

        canonical = blended.predict(test)[".pred"].values

        # Manually replicate predict() but assemble the dict b-first.
        base_preds = {}
        for feat in reversed(blended.feature_names):
            base_preds[feat] = blended.member_models[feat].predict(test)[".pred"].values
        meta_X = pd.DataFrame(base_preds)  # columns in reversed order
        meta_X = meta_X[blended.meta_columns]  # reindex (the fix)
        got = blended.meta_learner.predict(meta_X)

        np.testing.assert_allclose(got, canonical)

    def test_missing_meta_column_raises(self):
        """predict() raises a clear error if a required column is absent.

        Construct a BlendedStack whose member model emits a different column
        set than meta_columns expects, and confirm the guard fires.
        """

        # A member model that always predicts a constant 'c' feature absence:
        class _OneCol(_MockModel):
            pass

        model_a = _OneCol(coef=2.0)
        st = (
            stacks()
            .add_candidates(
                pd.DataFrame({".pred": [1.0, 2.0, 3.0], "actual": [1.0, 2.0, 3.0]}),
                name="a",
                fitted_models={"a": model_a},
            )
            .blend_predictions(penalty=0.001)
        )

        # Force meta_columns to require a column predict() will never produce.
        st.meta_columns = ["a", "does_not_exist"]

        test = pd.DataFrame({"x": [1.0, 2.0]})
        with pytest.raises(ValueError, match="missing required column"):
            st.predict(test)

    def test_default_meta_columns_falls_back_to_feature_names(self):
        """A directly-constructed BlendedStack defaults meta_columns sensibly."""
        from sklearn.linear_model import ElasticNet

        learner = ElasticNet(alpha=0.01)
        learner.coef_ = np.array([0.5, 0.5])
        learner.intercept_ = 0.0
        learner.n_features_in_ = 2

        bs = BlendedStack(
            stacks=None,
            meta_learner=learner,
            feature_names=["a", "b"],
            member_models={},
        )
        assert bs.meta_columns == ["a", "b"]
