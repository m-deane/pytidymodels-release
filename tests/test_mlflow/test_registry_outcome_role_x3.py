"""
Tests for X3 (ultra-review 2026-06-12, High): registry outcome-role resolution.

`py_mlflow/registry.py` previously probed `blueprint.outcome_name` /
`model.blueprint.outcome_name` -- attributes that do NOT exist on the standard
hardhat Blueprint (the outcome role lives in `blueprint.roles["outcome"]`, a
list). So it always fell through to "first column = outcome", which for
time-series data is the DATE column -> `compare_model_versions` silently
computed RMSE of predictions vs. dates (garbage).

These tests assert the registry now resolves the correct outcome column from
`blueprint.roles["outcome"]` (not the date), and that a blueprint with no
resolvable outcome FAILS LOUDLY instead of silently using column 0.
"""

import pandas as pd
import pytest

from py_hardhat.blueprint import Blueprint
from py_mlflow.registry import (
    OutcomeResolutionError,
    _outcome_from_blueprint,
    _resolve_outcome_name,
)


def _ts_blueprint_with_outcome(outcome="sales"):
    """Standard hardhat Blueprint where the outcome role is set.

    The TS failure shape: column order puts `date` FIRST, `sales` (the real
    outcome) later -- so any "first column = outcome" fallback would wrongly pick
    `date`.
    """
    return Blueprint(
        formula=f"{outcome} ~ price",
        roles={
            "outcome": (outcome,),
            "predictor": ("price",),
            "time_index": ("date",),
        },
        factor_levels={},
        column_order=("date", outcome, "price"),
        ptypes={"date": "datetime64[ns]", outcome: "float64", "price": "float64"},
    )


def _blueprint_without_outcome():
    """Standard hardhat Blueprint with an EMPTY outcome role (unresolvable)."""
    return Blueprint(
        formula="~ price",
        roles={
            "outcome": (),
            "predictor": ("price",),
            "time_index": ("date",),
        },
        factor_levels={},
        column_order=("date", "price"),
        ptypes={"date": "datetime64[ns]", "price": "float64"},
    )


class _FakeModel:
    """Minimal stand-in for a loaded model carrying a blueprint attribute."""

    def __init__(self, blueprint=None, fit=None):
        if blueprint is not None:
            self.blueprint = blueprint
        if fit is not None:
            self.fit = fit


class _FakeFit:
    def __init__(self, blueprint):
        self.blueprint = blueprint


class TestOutcomeFromBlueprint:
    """`_outcome_from_blueprint` reads the outcome role, not column 0."""

    def test_reads_outcome_role_not_date(self):
        bp = _ts_blueprint_with_outcome("sales")
        # The real outcome is `sales` even though `date` is the first column.
        assert bp.column_order[0] == "date"
        assert _outcome_from_blueprint(bp) == "sales"

    def test_empty_outcome_role_returns_none(self):
        bp = _blueprint_without_outcome()
        assert _outcome_from_blueprint(bp) is None

    def test_dict_blueprint_outcome_name(self):
        """Raw-path (Prophet/ARIMA) dict blueprints use the outcome_name key."""
        assert _outcome_from_blueprint({"outcome_name": "demand"}) == "demand"

    def test_none_blueprint_returns_none(self):
        assert _outcome_from_blueprint(None) is None


class TestResolveOutcomeName:
    """`_resolve_outcome_name` probes model.blueprint then model.fit.blueprint."""

    def test_resolves_from_model_blueprint(self):
        model = _FakeModel(blueprint=_ts_blueprint_with_outcome("sales"))
        assert _resolve_outcome_name(model) == "sales"

    def test_resolves_from_fit_blueprint(self):
        fit = _FakeFit(_ts_blueprint_with_outcome("revenue"))
        model = _FakeModel(fit=fit)
        assert _resolve_outcome_name(model) == "revenue"

    def test_unresolvable_returns_none_not_first_column(self):
        model = _FakeModel(blueprint=_blueprint_without_outcome())
        # Must return None (caller fails loudly) -- NOT silently pick a column.
        assert _resolve_outcome_name(model) is None


class TestCompareModelVersionsLoudFailure:
    """`compare_model_versions` fails loudly on unresolvable outcomes.

    These exercise the guard via a monkeypatched MLflow surface so we never
    silently compute date-vs-prediction metrics. We patch `load_model` and the
    MlflowClient so a single fake version is evaluated against test_data.
    """

    @pytest.fixture
    def ts_test_data(self):
        """Time-series test data: column 0 is the DATE (the failure shape)."""
        return pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=5, freq="D"),
                "sales": [10.0, 11.0, 12.0, 13.0, 14.0],
                "price": [1.0, 2.0, 3.0, 4.0, 5.0],
            }
        )

    def _patch_registry(self, monkeypatch, model):
        """Patch MlflowClient.search_model_versions + load_model to yield `model`."""
        import py_mlflow.registry as reg

        class _FakeVersion:
            version = "1"
            current_stage = "Production"
            creation_timestamp = 0
            run_id = "run123"
            tags = {}

        class _FakeClient:
            def search_model_versions(self, *_args, **_kwargs):
                return [_FakeVersion()]

        monkeypatch.setattr(reg, "MlflowClient", lambda *a, **k: _FakeClient())

        # `load_model` is imported lazily inside the function via
        # `from py_mlflow import load_model`, so patch it on the package.
        import py_mlflow

        def _fake_load_model(_uri):
            return model

        monkeypatch.setattr(py_mlflow, "load_model", _fake_load_model, raising=False)

    def test_resolves_correct_outcome_for_ts_model(self, monkeypatch, ts_test_data):
        """With a proper outcome role, metrics are computed vs `sales`, not date.

        The fake model predicts the actual `sales` values, so RMSE must be 0 --
        proving truth was taken from `sales` (not the `date` column, which would
        raise/produce garbage).
        """

        class _PerfectModel:
            blueprint = _ts_blueprint_with_outcome("sales")

            def predict(self, df):
                return pd.DataFrame({".pred": df["sales"].to_numpy()})

        from py_mlflow.registry import compare_model_versions

        self._patch_registry(monkeypatch, _PerfectModel())

        result = compare_model_versions("TSModel", test_data=ts_test_data)

        assert not result.empty
        assert "rmse" in result.columns
        # Predictions == sales -> RMSE 0. If truth had been `date`, this would
        # have raised or produced a non-zero garbage value.
        assert result["rmse"].iloc[0] == pytest.approx(0.0, abs=1e-9)

    def test_missing_outcome_role_raises_loudly(self, monkeypatch, ts_test_data):
        """A model whose outcome role is empty must raise, not guess column 0."""

        class _NoOutcomeModel:
            blueprint = _blueprint_without_outcome()

            def predict(self, df):
                return pd.DataFrame({".pred": [0.0] * len(df)})

        from py_mlflow.registry import compare_model_versions

        self._patch_registry(monkeypatch, _NoOutcomeModel())

        with pytest.raises(OutcomeResolutionError) as exc_info:
            compare_model_versions("BadModel", test_data=ts_test_data)

        # The error must explain it refused to guess -- not silently use column 0.
        assert "outcome" in str(exc_info.value).lower()
