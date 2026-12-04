"""
Tests for py_sensitivity.core dispatcher and SensitivityResult schema.

Covers:
- Method validation (unknown method raises)
- SensitivityResult column normalization
- Top-N filtering
- Pickle round-trip
- perturb='raw' silent fallback to 'baked' on non-TS workflows
"""

import os
import pandas as pd
import pytest

from py_sensitivity import (
    sensitivity,
    SensitivityResult,
    SensitivityError,
    SUPPORTED_METHODS,
)


class TestSupportedMethods:
    """Phase 1 only supports PFI."""

    def test_pfi_in_supported_methods(self):
        assert "pfi" in SUPPORTED_METHODS

    def test_unknown_method_raises(self, fitted_linear_workflow, linear_regression_data):
        with pytest.raises(SensitivityError, match="not supported"):
            sensitivity(
                fitted_linear_workflow,
                linear_regression_data,
                method="quantum_entanglement",
            )


class TestResultSchema:
    """SensitivityResult should normalize columns to the canonical schema."""

    def test_basic_pfi_result_has_canonical_columns(
        self, fitted_linear_workflow, linear_regression_data
    ):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )

        expected = {
            "feature",
            "baked_feature",
            "method",
            "importance",
            "importance_std",
            "rank",
            "importance_category",
            "model",
            "model_id",
            "group",
            "direction",
            "sign_elasticity",
            "n_samples_used",
        }
        assert expected.issubset(set(result.scores.columns))

    def test_method_field_set_correctly(self, fitted_linear_workflow, linear_regression_data):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        assert result.method == "pfi"
        assert (result.scores["method"] == "pfi").all()

    def test_curves_none_for_pfi(self, fitted_linear_workflow, linear_regression_data):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        # PFI is a global-importance method, no per-grid curves
        assert result.curves is None

    def test_metadata_populated(self, fitted_linear_workflow, linear_regression_data):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=4,
            random_state=123,
        )
        assert result.metadata["n_repeats"] == 4
        assert result.metadata["random_state"] == 123
        assert "duration_ms" in result.metadata
        assert result.metadata["target"] == "y"


class TestRankAndCategory:
    """Importance ranking and categorization should be deterministic."""

    def test_rank_starts_at_one(self, fitted_linear_workflow, linear_regression_data):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        assert result.scores["rank"].min() == 1

    def test_rank_unique(self, fitted_linear_workflow, linear_regression_data):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=5,
        )
        assert result.scores["rank"].nunique() == len(result.scores)

    def test_categories_only_canonical_values(self, fitted_linear_workflow, linear_regression_data):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        cats = set(result.scores["importance_category"].unique())
        assert cats.issubset({"critical", "moderate", "minor"})


class TestTopN:
    """top_n() should return the top features by rank."""

    def test_top_n_returns_correct_count(self, fitted_linear_workflow, linear_regression_data):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        top2 = result.top_n(2)
        assert len(top2) == 2
        assert set(top2["rank"]) == {1, 2}


class TestFilterVariables:
    """filter_variables should produce a smaller SensitivityResult."""

    def test_filter_to_subset(self, fitted_linear_workflow, linear_regression_data):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        filtered = result.filter_variables(["x1"])
        assert isinstance(filtered, SensitivityResult)
        assert list(filtered.scores["feature"]) == ["x1"]

    def test_filter_unknown_returns_empty(self, fitted_linear_workflow, linear_regression_data):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        filtered = result.filter_variables(["xnope"])
        assert len(filtered.scores) == 0


class TestPickleRoundTrip:
    """SensitivityResult should pickle and unpickle losslessly."""

    def test_to_from_pickle(self, fitted_linear_workflow, linear_regression_data, tmp_path):
        result = sensitivity(
            fitted_linear_workflow,
            linear_regression_data,
            method="pfi",
            n_repeats=3,
        )
        path = tmp_path / "sens.pkl"
        result.to_pickle(str(path))
        loaded = SensitivityResult.from_pickle(str(path))

        assert loaded.method == result.method
        assert loaded.perturb == result.perturb
        pd.testing.assert_frame_equal(loaded.scores, result.scores)
        assert loaded.metadata == result.metadata

    def test_from_pickle_wrong_type_raises(self, tmp_path):
        import pickle

        path = tmp_path / "wrong.pkl"
        with open(path, "wb") as fh:
            pickle.dump({"not": "a result"}, fh)

        with pytest.raises(TypeError):
            SensitivityResult.from_pickle(str(path))


class TestRawFallback:
    """
    When perturb='raw' is requested on a non-time-series workflow with no
    history-dependent recipe steps, the dispatcher should silently fall back
    to 'baked' with a UserWarning.
    """

    def test_raw_falls_back_to_baked(self, fitted_linear_workflow, linear_regression_data):
        with pytest.warns(UserWarning, match="falling back to perturb='baked'"):
            result = sensitivity(
                fitted_linear_workflow,
                linear_regression_data,
                method="pfi",
                perturb="raw",
                n_repeats=3,
            )
        assert result.perturb == "baked"


class TestInvalidPerturb:
    """Unknown perturb strings should raise."""

    def test_invalid_perturb_raises(self, fitted_linear_workflow, linear_regression_data):
        with pytest.raises(SensitivityError, match="Invalid perturb"):
            sensitivity(
                fitted_linear_workflow,
                linear_regression_data,
                method="pfi",
                perturb="upside_down",
            )
