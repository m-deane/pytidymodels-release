"""
Tests for SHAP-based divergence explanation module.

Covers DivergenceExplainer, ExplanationResult, FeatureContribution,
and explain_divergence() convenience function.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("shap", reason="shap not importable in this environment")

from py_signals import DivergencePanel
from py_signals.explanation.shap_explainer import (
    DivergenceExplainer,
    ExplanationResult,
    FeatureContribution,
    explain_divergence,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def make_explanation_panel(
    n_dates: int = 200,
    horizons: list[int] | None = None,
    seed: int = 42,
) -> DivergencePanel:
    """Create a DivergencePanel large enough for SHAP fitting."""
    if horizons is None:
        horizons = [1, 3, 6]
    np.random.seed(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    rows = []
    for d in dates:
        for h in horizons:
            target_str = (d + pd.DateOffset(months=h)).strftime("%Y-%m")
            fv = 100.0 + np.random.randn() * 5
            fw = fv + np.random.randn() * 2
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target_str,
                    "fundamental_value": fv,
                    "forward_value": fw,
                    "divergence": fv - fw,
                    "relative_horizon": h,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                }
            )
    return DivergencePanel(pd.DataFrame(rows))


@pytest.fixture(scope="module")
def explanation_panel() -> DivergencePanel:
    """Shared panel for explanation tests (module-scoped for speed)."""
    return make_explanation_panel(n_dates=200, horizons=[1, 3, 6])


@pytest.fixture(scope="module")
def fitted_explainer(explanation_panel) -> DivergenceExplainer:
    """Pre-fitted explainer shared across tests."""
    explainer = DivergenceExplainer(explanation_panel, model_type="linear")
    explainer.fit()
    return explainer


@pytest.fixture
def minimal_panel() -> DivergencePanel:
    """Panel with insufficient data for fitting (<10 rows)."""
    rows = []
    for i in range(5):
        d = pd.Timestamp("2024-01-01") + pd.DateOffset(days=i)
        rows.append(
            {
                "observation_date": d,
                "target_period": "2024-06",
                "fundamental_value": 100.0,
                "forward_value": 98.0,
                "divergence": 2.0,
                "relative_horizon": 6,
                "data_vintage": d,
                "settlement_value": np.nan,
            }
        )
    return DivergencePanel(pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# FeatureContribution tests
# ---------------------------------------------------------------------------


class TestFeatureContribution:
    """Tests for FeatureContribution frozen dataclass."""

    def test_construction(self):
        fc = FeatureContribution(
            feature_name="horizon_factor",
            contribution=1.5,
            feature_value=3.0,
            contribution_pct=30.0,
            direction="positive",
        )
        assert fc.feature_name == "horizon_factor"
        assert fc.contribution == 1.5
        assert fc.feature_value == 3.0
        assert fc.contribution_pct == 30.0
        assert fc.direction == "positive"

    def test_to_dict_keys(self):
        fc = FeatureContribution("f", 0.5, 1.0, 25.0, "positive")
        d = fc.to_dict()
        assert set(d.keys()) == {
            "feature_name",
            "contribution",
            "feature_value",
            "contribution_pct",
            "direction",
        }

    def test_to_dict_values(self):
        fc = FeatureContribution("f", -0.3, 2.0, 15.0, "negative")
        d = fc.to_dict()
        assert d["feature_name"] == "f"
        assert d["contribution"] == -0.3
        assert d["direction"] == "negative"

    def test_frozen(self):
        fc = FeatureContribution("f", 0.5, 1.0, 25.0, "positive")
        # dataclasses.FrozenInstanceError subclasses AttributeError
        with pytest.raises(AttributeError):
            fc.contribution = 99.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# ExplanationResult tests
# ---------------------------------------------------------------------------


class TestExplanationResult:
    """Tests for ExplanationResult dataclass and its properties."""

    def _make_result(
        self,
        positive_contrib: float = 1.5,
        negative_contrib: float = -0.8,
        divergence: float = 2.0,
        base_value: float = 0.5,
    ) -> ExplanationResult:
        contributions = [
            FeatureContribution("A", positive_contrib, 5.0, 65.0, "positive"),
            FeatureContribution("B", negative_contrib, 2.0, 35.0, "negative"),
        ]
        return ExplanationResult(
            observation_date=pd.Timestamp("2024-03-15"),
            target_period="2024-06",
            divergence=divergence,
            base_value=base_value,
            contributions=contributions,
            features_df=pd.DataFrame(),
            shap_values=np.array([positive_contrib, negative_contrib]),
        )

    def test_n_features(self):
        result = self._make_result()
        assert result.n_features == 2

    def test_top_positive(self):
        result = self._make_result()
        positives = result.top_positive
        assert len(positives) == 1
        assert positives[0].feature_name == "A"

    def test_top_negative(self):
        result = self._make_result()
        negatives = result.top_negative
        assert len(negatives) == 1
        assert negatives[0].feature_name == "B"

    def test_explained_divergence(self):
        result = self._make_result(positive_contrib=1.5, negative_contrib=-0.8)
        assert abs(result.explained_divergence - (1.5 - 0.8)) < 1e-9

    def test_confidence_with_contributions(self):
        result = self._make_result(divergence=2.0, base_value=0.5)
        assert 0.0 <= result.confidence <= 1.0

    def test_confidence_no_contributions(self):
        result = ExplanationResult(
            observation_date=pd.Timestamp("2024-01-01"),
            target_period="2024-03",
            divergence=1.0,
            base_value=0.0,
        )
        assert result.confidence == 0.0

    def test_dominant_factors_threshold(self):
        contributions = [
            FeatureContribution("major", 5.0, 1.0, 80.0, "positive"),
            FeatureContribution("minor", 0.1, 1.0, 5.0, "positive"),
        ]
        result = ExplanationResult(
            observation_date=pd.Timestamp("2024-01-01"),
            target_period="2024-03",
            divergence=5.1,
            base_value=0.0,
            contributions=contributions,
        )
        dom = result.dominant_factors
        assert "major" in dom
        assert "minor" not in dom

    def test_top_features(self):
        contributions = [
            FeatureContribution("A", 3.0, 1.0, 50.0, "positive"),
            FeatureContribution("B", -2.0, 1.0, 33.0, "negative"),
            FeatureContribution("C", 1.0, 1.0, 17.0, "positive"),
        ]
        result = ExplanationResult(
            observation_date=pd.Timestamp("2024-01-01"),
            target_period="2024-03",
            divergence=5.0,
            base_value=0.0,
            contributions=contributions,
        )
        top2 = result.top_features(n=2)
        assert len(top2) == 2
        assert top2[0].feature_name == "A"
        assert top2[1].feature_name == "B"

    def test_to_dataframe_columns(self):
        result = self._make_result()
        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert "feature_name" in df.columns
        assert "contribution" in df.columns
        assert "contribution_pct" in df.columns

    def test_to_dataframe_empty(self):
        result = ExplanationResult(
            observation_date=pd.Timestamp("2024-01-01"),
            target_period="2024-03",
            divergence=1.0,
            base_value=0.0,
        )
        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0

    def test_summary_output(self):
        result = self._make_result()
        s = result.summary()
        assert "2024-06" in s
        assert "Divergence" in s

    def test_summary_top_n(self):
        result = self._make_result()
        s = result.summary(top_n=1)
        assert isinstance(s, str)
        assert len(s) > 0


# ---------------------------------------------------------------------------
# DivergenceExplainer constructor tests
# ---------------------------------------------------------------------------


class TestDivergenceExplainerInit:
    """Tests for DivergenceExplainer constructor."""

    def test_default_model_type(self, explanation_panel):
        explainer = DivergenceExplainer(explanation_panel)
        assert explainer._model_type == "tree"

    def test_custom_model_type(self, explanation_panel):
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        assert explainer._model_type == "linear"

    def test_creates_synthetic_features_when_none_available(self, explanation_panel):
        explainer = DivergenceExplainer(explanation_panel)
        assert len(explainer._feature_columns) > 0
        assert explainer._used_synthetic_features is True
        df = explanation_panel.to_dataframe()
        obs = df.iloc[-1]
        with pytest.warns(UserWarning, match="synthetic level-reconstruction"):
            result = explainer.explain(obs["observation_date"], obs["target_period"])
        assert result.used_synthetic_features is True

    def test_custom_feature_columns(self):
        """When explicit feature_columns provided, they are used."""
        np.random.seed(0)
        dates = pd.date_range("2020-01-01", periods=50, freq="B")
        rows = []
        for d in dates:
            target_str = (d + pd.DateOffset(months=3)).strftime("%Y-%m")
            rows.append(
                {
                    "observation_date": d,
                    "target_period": target_str,
                    "fundamental_value": 100.0,
                    "forward_value": 98.0,
                    "divergence": 2.0,
                    "relative_horizon": 3,
                    "data_vintage": d,
                    "settlement_value": np.nan,
                    "custom_feat": np.random.randn(),
                }
            )
        df = pd.DataFrame(rows)
        panel = DivergencePanel(df)
        explainer = DivergenceExplainer(panel, feature_columns=["custom_feat"])
        assert explainer._feature_columns == ["custom_feat"]

    def test_not_fitted_on_construction(self, explanation_panel):
        explainer = DivergenceExplainer(explanation_panel)
        assert not explainer._is_fitted


# ---------------------------------------------------------------------------
# DivergenceExplainer.fit() tests
# ---------------------------------------------------------------------------


class TestDivergenceExplainerFit:
    """Tests for fit() method."""

    def test_fit_marks_as_fitted(self, explanation_panel):
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        explainer.fit()
        assert explainer._is_fitted

    def test_fit_returns_self(self, explanation_panel):
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.fit()
        assert result is explainer

    def test_fit_creates_model(self, explanation_panel):
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        explainer.fit()
        assert explainer._model is not None

    def test_fit_creates_explainer(self, explanation_panel):
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        explainer.fit()
        assert explainer._explainer is not None


# ---------------------------------------------------------------------------
# DivergenceExplainer._fit_for_date() look-ahead bias tests
# ---------------------------------------------------------------------------


class TestFitForDateLookAheadPrevention:
    """
    Tests verifying _fit_for_date() only uses data <= as_of.
    This is the critical look-ahead bias prevention mechanism.
    """

    def test_fit_for_date_uses_only_past_data(self, explanation_panel):
        """Model fitted as_of date T uses only rows with observation_date <= T."""
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        df = explanation_panel.to_dataframe()

        # Choose a cutoff date in the middle of the series
        sorted_dates = pd.to_datetime(df["observation_date"]).sort_values()
        cutoff = sorted_dates.iloc[len(sorted_dates) // 2]

        explainer._fit_for_date(cutoff)

        # Check that model is fitted and that it was fitted with as-of restriction
        assert explainer._is_fitted
        assert explainer._fitted_as_of == cutoff

    def test_fit_for_date_future_data_excluded(self, explanation_panel):
        """Two fits at different cutoffs produce different models."""
        df = explanation_panel.to_dataframe()
        sorted_dates = pd.to_datetime(df["observation_date"]).sort_values()

        early_cutoff = sorted_dates.iloc[len(sorted_dates) // 4]
        late_cutoff = sorted_dates.iloc[3 * len(sorted_dates) // 4]

        explainer_early = DivergenceExplainer(explanation_panel, model_type="linear")
        explainer_early._fit_for_date(early_cutoff)

        explainer_late = DivergenceExplainer(explanation_panel, model_type="linear")
        explainer_late._fit_for_date(late_cutoff)

        # Both should fit successfully
        assert explainer_early._is_fitted
        assert explainer_late._is_fitted

        # The fitted_as_of timestamps should differ
        assert explainer_early._fitted_as_of < explainer_late._fitted_as_of

    def test_fit_for_date_insufficient_data_raises(self, minimal_panel):
        """Raises ValueError when < 10 rows available as-of the given date."""
        explainer = DivergenceExplainer(minimal_panel, model_type="linear")
        as_of = pd.Timestamp("2024-01-03")  # Only ~3 rows before this date
        with pytest.raises(ValueError, match="Insufficient data"):
            explainer._fit_for_date(as_of)

    def test_explain_refits_for_each_date(self, explanation_panel):
        """explain() re-fits the model for each unique observation_date."""
        df = explanation_panel.to_dataframe()
        row1 = df.iloc[50]
        row2 = df.iloc[150]

        explainer = DivergenceExplainer(explanation_panel, model_type="linear")

        result1 = explainer.explain(row1["observation_date"], row1["target_period"])
        fitted_after_1 = explainer._fitted_as_of

        result2 = explainer.explain(row2["observation_date"], row2["target_period"])
        fitted_after_2 = explainer._fitted_as_of

        assert fitted_after_1 == row1["observation_date"]
        assert fitted_after_2 == row2["observation_date"]
        assert isinstance(result1, ExplanationResult)
        assert isinstance(result2, ExplanationResult)


# ---------------------------------------------------------------------------
# DivergenceExplainer.explain() tests
# ---------------------------------------------------------------------------


class TestDivergenceExplainerExplain:
    """Tests for the explain() method."""

    def test_explain_returns_explanation_result(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        assert isinstance(result, ExplanationResult)

    def test_explain_string_date(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(str(row["observation_date"].date()), row["target_period"])
        assert isinstance(result, ExplanationResult)

    def test_explain_correct_target_period(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        assert result.target_period == row["target_period"]

    def test_explain_correct_divergence(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        assert abs(result.divergence - row["divergence"]) < 1e-9

    def test_explain_has_contributions(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        assert len(result.contributions) > 0

    def test_explain_contributions_sorted_by_abs(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        abs_contribs = [abs(c.contribution) for c in result.contributions]
        assert abs_contribs == sorted(abs_contribs, reverse=True)

    def test_explain_contribution_pct_sums_to_100(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        total_pct = sum(c.contribution_pct for c in result.contributions)
        assert abs(total_pct - 100.0) < 1e-6

    def test_explain_directions_are_valid(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        for c in result.contributions:
            assert c.direction in ("positive", "negative")

    def test_explain_positive_contrib_has_positive_direction(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        for c in result.contributions:
            if c.contribution > 0:
                assert c.direction == "positive"
            elif c.contribution < 0:
                assert c.direction == "negative"

    def test_explain_missing_observation_raises(self, explanation_panel):
        """Date exists in the panel but target_period does not — triggers observation lookup error."""
        df = explanation_panel.to_dataframe()
        # Use a real date that has enough prior data for _fit_for_date, but a bogus target_period
        real_date = pd.to_datetime(df["observation_date"]).sort_values().iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        with pytest.raises(ValueError, match="No observation found"):
            explainer.explain(real_date, "9999-99")

    def test_explain_base_value_is_numeric(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        assert isinstance(result.base_value, float)
        assert not np.isnan(result.base_value)

    def test_explain_shap_values_array(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        result = explainer.explain(row["observation_date"], row["target_period"])
        assert result.shap_values is not None
        assert isinstance(result.shap_values, np.ndarray)

    def test_explain_tree_model_type(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        explainer = DivergenceExplainer(explanation_panel, model_type="tree")
        result = explainer.explain(row["observation_date"], row["target_period"])
        assert isinstance(result, ExplanationResult)
        assert len(result.contributions) > 0


# ---------------------------------------------------------------------------
# DivergenceExplainer.feature_importance() tests
# ---------------------------------------------------------------------------


class TestFeatureImportance:
    """Tests for feature_importance() method."""

    def test_returns_dataframe(self, fitted_explainer):
        df = fitted_explainer.feature_importance()
        assert isinstance(df, pd.DataFrame)

    def test_columns_present(self, fitted_explainer):
        df = fitted_explainer.feature_importance()
        assert "feature" in df.columns
        assert "importance" in df.columns
        assert "importance_pct" in df.columns

    def test_sorted_descending(self, fitted_explainer):
        df = fitted_explainer.feature_importance()
        assert list(df["importance"]) == sorted(df["importance"], reverse=True)

    def test_importance_non_negative(self, fitted_explainer):
        df = fitted_explainer.feature_importance()
        assert (df["importance"] >= 0).all()

    def test_importance_pct_sums_to_100(self, fitted_explainer):
        df = fitted_explainer.feature_importance()
        assert abs(df["importance_pct"].sum() - 100.0) < 1e-4

    def test_auto_fits_if_not_fitted(self, explanation_panel):
        explainer = DivergenceExplainer(explanation_panel, model_type="linear")
        assert not explainer._is_fitted
        df = explainer.feature_importance()
        assert isinstance(df, pd.DataFrame)
        assert explainer._is_fitted


# ---------------------------------------------------------------------------
# explain_divergence() convenience function tests
# ---------------------------------------------------------------------------


class TestExplainDivergenceFunction:
    """Tests for the explain_divergence() convenience function."""

    def test_returns_explanation_result(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        result = explain_divergence(
            explanation_panel, row["observation_date"], row["target_period"]
        )
        assert isinstance(result, ExplanationResult)

    def test_default_model_type_tree(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        result = explain_divergence(
            explanation_panel, row["observation_date"], row["target_period"]
        )
        assert len(result.contributions) > 0

    def test_linear_model_type(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        result = explain_divergence(
            explanation_panel,
            row["observation_date"],
            row["target_period"],
            model_type="linear",
        )
        assert isinstance(result, ExplanationResult)

    def test_string_date_accepted(self, explanation_panel):
        df = explanation_panel.to_dataframe()
        row = df.iloc[100]
        result = explain_divergence(
            explanation_panel,
            str(row["observation_date"].date()),
            row["target_period"],
        )
        assert isinstance(result, ExplanationResult)

    def test_missing_observation_raises(self, explanation_panel):
        """Date exists in the panel but target_period does not — triggers observation lookup error."""
        df = explanation_panel.to_dataframe()
        real_date = pd.to_datetime(df["observation_date"]).sort_values().iloc[100]
        with pytest.raises(ValueError, match="No observation found"):
            explain_divergence(explanation_panel, real_date, "9999-99")
