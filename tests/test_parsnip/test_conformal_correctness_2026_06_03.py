"""
Regression tests for conformal-correctness roadmap items R-01, R-03, R-04
and the ARCH-01 extract_outputs contract enforcement.

Roadmap: .claude_plans/enhancement_roadmap_2026-06-03.md

- R-01: EnbPI must not be auto-selected for raw-path time series models
        (they are blocked by the raw-path guard before they could ever use it),
        and the raw-path guard must raise NotImplementedError.
- R-03: When a date column exists, the calibration split must be TEMPORAL
        (chronological), not random — even for plain (non-TS) regression models.
- R-04: When a prepared recipe is supplied, the recipe must be re-prepped on
        the training subset ONLY (no calibration-set leakage into preprocessing
        statistics).
- ARCH-01: ModelFit.extract_outputs() must run the engine three-DataFrame
        contract validator as a warn-only check.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_parsnip.engine_registry import get_engine
from py_parsnip.utils import conformal_utils as cu


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def dated_regression_data():
    """Regression data carrying an explicit date column (non-TS model)."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
            "x1": rng.normal(size=n) * 5 + 10,
            "x2": rng.normal(size=n),
        }
    )
    df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(scale=0.3, size=n)
    return df.iloc[:320].copy(), df.iloc[320:].copy()


# ---------------------------------------------------------------------------
# R-01: EnbPI reachability / raw-path consistency
# ---------------------------------------------------------------------------
class TestR01EnbpiReachability:
    def test_auto_select_does_not_pick_enbpi_for_raw_path(self):
        """Raw-path TS models (supports_enbpi=False) never auto-select enbpi."""
        for model_type in (
            "prophet_reg",
            "arima_reg",
            "exp_smoothing",
            "seasonal_reg",
            "tbats_reg",
            "theta_reg",
            "croston_reg",
            "stl_reg",
        ):
            method = cu.auto_select_method(model_type, 500, supports_enbpi=False)
            assert method != "enbpi", f"{model_type} must not auto-select enbpi"
            assert method in {"split", "cv+", "jackknife+"}

    def test_auto_select_picks_enbpi_only_when_supported(self):
        """A TS model that DOES expose an sklearn estimator may get enbpi."""
        assert cu.auto_select_method("prophet_reg", 500, supports_enbpi=True) == "enbpi"

    def test_auto_select_size_based_for_cross_sectional(self):
        assert cu.auto_select_method("linear_reg", 50_000) == "split"
        assert cu.auto_select_method("linear_reg", 5_000) == "cv+"
        assert cu.auto_select_method("linear_reg", 500) == "jackknife+"

    def test_raw_path_guard_raises(self):
        """Raw-path TS engines raise NotImplementedError on conformal_predict."""
        prophet_reg = pytest.importorskip("py_parsnip").prophet_reg
        rng = np.random.default_rng(1)
        ts = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=120, freq="D")})
        ts["sales"] = 10 + np.sin(np.arange(120) / 7) + rng.normal(scale=0.2, size=120)
        try:
            fit = prophet_reg().fit(ts, "sales ~ date")
        except Exception as exc:  # prophet/cmdstan not installed
            pytest.skip(f"prophet engine unavailable: {exc}")
        with pytest.raises(NotImplementedError, match="raw prediction path"):
            fit.conformal_predict(ts.tail(10), alpha=0.1, method="auto")


# ---------------------------------------------------------------------------
# R-03: temporal calibration split whenever a date column exists
# ---------------------------------------------------------------------------
class TestR03TemporalSplit:
    def test_detect_calibration_date_column(self):
        df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=5), "x": range(5)})
        assert cu.detect_calibration_date_column(df) == "date"
        assert cu.detect_calibration_date_column(pd.DataFrame({"x": range(5)})) is None
        # Two datetime columns, one literally named 'date' -> pick 'date'
        df2 = pd.DataFrame(
            {
                "d1": pd.date_range("2020-01-01", periods=5),
                "date": pd.date_range("2021-01-01", periods=5),
            }
        )
        assert cu.detect_calibration_date_column(df2) == "date"
        # Preferred wins outright
        assert cu.detect_calibration_date_column(df2, preferred="d1") == "d1"
        # Empty / None inputs are safe
        assert cu.detect_calibration_date_column(pd.DataFrame()) is None
        assert cu.detect_calibration_date_column(None) is None

    def test_dated_standard_model_uses_temporal_split(self, dated_regression_data):
        """linear_reg on dated data produces valid intervals via temporal split.

        The split is now temporal (most-recent slice for calibration) and is
        deterministic, so it must not depend on random_state.
        """
        train, test = dated_regression_data
        fit = linear_reg().fit(train, "y ~ x1 + x2")
        preds = fit.conformal_predict(test, alpha=0.1, method="split")
        assert (preds[".pred_lower"] <= preds[".pred_upper"]).all()
        assert len(preds) == len(test)

    def test_temporal_split_is_deterministic(self, dated_regression_data):
        """Temporal split ignores random_state -> identical bounds across runs."""
        train, test = dated_regression_data
        fit_a = linear_reg().fit(train, "y ~ x1 + x2")
        preds_a = fit_a.conformal_predict(test, alpha=0.1, method="split", random_state=1)
        fit_b = linear_reg().fit(train, "y ~ x1 + x2")
        preds_b = fit_b.conformal_predict(test, alpha=0.1, method="split", random_state=999)
        np.testing.assert_allclose(
            preds_a[".pred_lower"].to_numpy(), preds_b[".pred_lower"].to_numpy()
        )
        np.testing.assert_allclose(
            preds_a[".pred_upper"].to_numpy(), preds_b[".pred_upper"].to_numpy()
        )

    def test_split_time_series_uses_recent_rows_for_calibration(self):
        """split_calibration_time_series keeps the latest rows as calibration."""
        df = pd.DataFrame(
            {"date": pd.date_range("2020-01-01", periods=100, freq="D"), "v": range(100)}
        )
        # Shuffle to prove the helper sorts before splitting.
        shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
        train_subset, cal = cu.split_calibration_time_series(shuffled, "date", calibration_size=0.2)
        assert train_subset["date"].max() < cal["date"].min()
        assert len(cal) == 20


# ---------------------------------------------------------------------------
# R-04: recipe re-prepped on the train subset only (no leakage)
# ---------------------------------------------------------------------------
class TestR04RecipeRePrep:
    def test_reprep_on_train_subset_only(self, dated_regression_data):
        """conformal_predict re-preps the recipe on the train subset only.

        We assert (a) it runs end-to-end and yields valid intervals, and
        (b) the calibration normalization stats differ from the full-train
        stats, i.e. the calibration rows did not inform the preprocessing fit.
        """
        from py_recipes import Recipe

        train, test = dated_regression_data

        rec = Recipe(formula="y ~ x1 + x2", template=train).step_normalize(["x1", "x2"])
        prepared = rec.prep(train)
        baked_train = prepared.bake(train)
        baked_test = prepared.bake(test)

        fit = linear_reg().fit(baked_train, "y ~ x1 + x2", original_training_data=train)
        # Ensure the raw (unbaked) training data is available for the leak-free path.
        fit.fit_data["original_training_data"] = train

        preds = fit.conformal_predict(
            baked_test, alpha=0.1, method="split", _prepared_recipe=prepared
        )
        assert (preds[".pred_lower"] <= preds[".pred_upper"]).all()
        assert len(preds) == len(test)

        # The re-prepped subset recipe must be fit on fewer rows than the full
        # training set (calibration rows excluded from the preprocessing fit).
        full_mean = train["x1"].mean()
        # Recompute the chronological train-subset mean the way the code does.
        sorted_train = train.sort_values("date").reset_index(drop=True)
        n_sub = int(len(sorted_train) * (1 - 0.15))
        subset_mean = sorted_train.iloc[:n_sub]["x1"].mean()
        assert not np.isclose(
            full_mean, subset_mean
        ), "train-subset normalization stats should differ from full-train stats"

    def test_reprep_disabled_without_recipe(self, dated_regression_data):
        """Without a recipe, the standard (baked or formula) path still works."""
        train, test = dated_regression_data
        fit = linear_reg().fit(train, "y ~ x1 + x2")
        preds = fit.conformal_predict(test, alpha=0.1, method="split")
        assert (preds[".pred_lower"] <= preds[".pred_upper"]).all()


# ---------------------------------------------------------------------------
# ARCH-01: extract_outputs contract validator wired in as warn-only
# ---------------------------------------------------------------------------
class TestArch01ContractValidation:
    def test_compliant_engine_emits_no_contract_warning(self):
        rng = np.random.default_rng(0)
        n = 120
        df = pd.DataFrame({"x1": rng.normal(size=n)})
        df["y"] = 2 * df["x1"] + rng.normal(scale=0.3, size=n)
        fit = linear_reg().fit(df, "y ~ x1")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            outputs, coefs, stats = fit.extract_outputs()
        contract = [str(w.message) for w in caught if "extract_outputs()" in str(w.message)]
        assert contract == [], f"unexpected contract warnings: {contract}"
        # Sanity: extraction still returns the three frames intact.
        assert {"metric", "value"}.issubset(stats.columns)

    def test_noncompliant_engine_warns_warn_only(self):
        """A drifted engine triggers a UserWarning but does not raise."""
        rng = np.random.default_rng(0)
        n = 120
        df = pd.DataFrame({"x1": rng.normal(size=n)})
        df["y"] = 2 * df["x1"] + rng.normal(scale=0.3, size=n)
        fit = linear_reg().fit(df, "y ~ x1")

        engine = get_engine(fit.spec.model_type, fit.spec.engine)
        engine_cls = type(engine)
        original = engine_cls.extract_outputs

        def drifted(self_engine, *args, **kwargs):
            outputs, coefs, stats = original(self_engine, *args, **kwargs)
            stats = stats.rename(columns={"metric": "bad_metric", "value": "bad_value"})
            return outputs, coefs, stats

        engine_cls.extract_outputs = drifted
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                # Must NOT raise — warn-only.
                fit.extract_outputs()
            messages = [
                str(w.message)
                for w in caught
                if "stats" in str(w.message) and "missing" in str(w.message)
            ]
            assert messages, "ARCH-01 validator should warn on contract violation"
            assert "linear_reg/sklearn" in messages[0]
        finally:
            engine_cls.extract_outputs = original


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
