"""Tests for survival_reg (censored regression) backed by the lifelines engine.

Uses real published censored datasets bundled with lifelines (Rossi recidivism,
Waltons) -- no synthetic or mock data.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lifelines")

from lifelines.datasets import load_rossi, load_waltons  # noqa: E402

from py_parsnip import proportional_hazards, survival_reg  # noqa: E402
from py_parsnip.engine_registry import get_engine  # noqa: E402

FORMULA = "Surv(week, arrest) ~ fin + age + prio"


@pytest.fixture
def rossi():
    return load_rossi()


@pytest.fixture
def waltons():
    df = load_waltons().copy()
    df["treated"] = (df["group"] == "miR-137").astype(int)
    df["E"] = df["E"].astype(int)
    return df[["T", "E", "treated"]]


class TestSpec:
    def test_defaults(self):
        spec = survival_reg()
        assert spec.model_type == "survival_reg"
        assert spec.engine == "lifelines"
        assert spec.mode == "censored"
        assert dict(spec.args) == {}

    def test_args_stored(self):
        spec = survival_reg(dist="lognormal", penalty=0.1)
        assert spec.args["dist"] == "lognormal"
        assert spec.args["penalty"] == 0.1

    def test_spec_is_frozen(self):
        spec = survival_reg()
        with pytest.raises(Exception):
            spec.model_type = "linear_reg"


class TestEngineRegistration:
    def test_engine_registered(self):
        engine = get_engine("survival_reg", "lifelines")
        assert engine is not None
        assert hasattr(engine, "fit_raw")
        assert hasattr(engine, "predict_raw")

    def test_raw_path_convention(self):
        engine = get_engine("survival_reg", "lifelines")
        with pytest.raises(NotImplementedError):
            engine.fit(survival_reg(), None)
        with pytest.raises(NotImplementedError):
            engine.predict(None, None, "numeric")


class TestFit:
    def test_fit_weibull_default(self, rossi):
        fit = survival_reg().fit(rossi, formula=FORMULA)
        assert fit.fit_data["fitter_name"] == "WeibullAFTFitter"
        assert fit.fit_data["dist"] == "weibull"
        assert fit.fit_data["predictors"] == ["fin", "age", "prio"]
        assert fit.fit_data["time_col"] == "week"
        assert fit.fit_data["event_col"] == "arrest"
        assert fit.fit_data["n_obs"] == len(rossi)

    @pytest.mark.parametrize(
        "dist,fitter",
        [
            ("weibull", "WeibullAFTFitter"),
            ("lognormal", "LogNormalAFTFitter"),
            ("loglogistic", "LogLogisticAFTFitter"),
            ("cox", "CoxPHFitter"),
            ("coxph", "CoxPHFitter"),
        ],
    )
    def test_dist_mapping(self, rossi, dist, fitter):
        fit = survival_reg(dist=dist).fit(rossi, formula=FORMULA)
        assert fit.fit_data["fitter_name"] == fitter

    def test_exponential_rejected(self, rossi):
        with pytest.raises(ValueError, match="exponential"):
            survival_reg(dist="exponential").fit(rossi, formula=FORMULA)

    def test_unknown_dist_rejected(self, rossi):
        with pytest.raises(ValueError, match="Unknown dist"):
            survival_reg(dist="gompertz").fit(rossi, formula=FORMULA)

    def test_penalty_applied(self, rossi):
        fit = survival_reg(dist="cox", penalty=0.5).fit(rossi, formula=FORMULA)
        assert fit.fit_data["model"].penalizer == 0.5

    def test_plus_form_formula(self, rossi):
        fit = survival_reg().fit(rossi, formula="week + arrest ~ fin + age")
        assert fit.fit_data["time_col"] == "week"
        assert fit.fit_data["event_col"] == "arrest"
        assert fit.fit_data["predictors"] == ["fin", "age"]

    def test_event_col_via_set_args(self, rossi):
        spec = survival_reg().set_args(event_col="arrest")
        fit = spec.fit(rossi, formula="week ~ fin + age")
        assert fit.fit_data["event_col"] == "arrest"

    def test_missing_event_col_raises(self, rossi):
        with pytest.raises(ValueError, match="event indicator"):
            survival_reg().fit(rossi, formula="week ~ fin + age")

    def test_dot_notation(self, waltons):
        fit = survival_reg().fit(waltons, formula="Surv(T, E) ~ .")
        assert fit.fit_data["predictors"] == ["treated"]

    def test_unknown_column_raises(self, rossi):
        with pytest.raises(ValueError, match="not found in data"):
            survival_reg().fit(rossi, formula="Surv(week, arrest) ~ nonexistent")

    def test_non_binary_event_raises(self, rossi):
        bad = rossi.copy()
        bad["arrest"] = bad["arrest"] + 1
        with pytest.raises(ValueError, match="must be 0/1"):
            survival_reg().fit(bad, formula=FORMULA)


class TestPredict:
    def test_predict_numeric(self, rossi):
        fit = survival_reg().fit(rossi, formula=FORMULA)
        preds = fit.predict(rossi)
        assert list(preds.columns) == [".pred"]
        assert len(preds) == len(rossi)
        assert np.all(preds[".pred"].to_numpy() > 0)

    def test_predict_cox_numeric(self, rossi):
        fit = survival_reg(dist="cox").fit(rossi, formula=FORMULA)
        preds = fit.predict(rossi.head(20))
        assert len(preds) == 20
        assert preds[".pred"].notna().all()

    def test_predict_risk_cox(self, rossi):
        engine = get_engine("survival_reg", "lifelines")
        fit = survival_reg(dist="cox").fit(rossi, formula=FORMULA)
        risk = engine.predict_raw(fit, rossi.head(10), type="risk")
        assert list(risk.columns) == [".pred_risk"]
        assert np.all(risk[".pred_risk"].to_numpy() > 0)

    def test_predict_risk_aft(self, rossi):
        engine = get_engine("survival_reg", "lifelines")
        fit = survival_reg(dist="weibull").fit(rossi, formula=FORMULA)
        risk = engine.predict_raw(fit, rossi.head(10), type="risk")
        assert np.all(risk[".pred_risk"].to_numpy() > 0)

    def test_predict_quantile(self, rossi):
        engine = get_engine("survival_reg", "lifelines")
        fit = survival_reg().fit(rossi, formula=FORMULA)
        q = engine.predict_raw(fit, rossi.head(10), type="quantile", alpha=0.5)
        assert list(q.columns) == [".pred_q50"]

    def test_predict_interval(self, rossi):
        fit = survival_reg().fit(rossi, formula=FORMULA)
        interval = fit.predict(rossi.head(12), type="pred_int", alpha=0.1)
        assert list(interval.columns) == [".pred", ".pred_lower", ".pred_upper"]
        assert len(interval) == 12
        lower = interval[".pred_lower"].to_numpy()
        upper = interval[".pred_upper"].to_numpy()
        assert np.all(lower <= upper)
        assert np.all(np.isfinite(lower))
        assert np.all(np.isfinite(upper))

    def test_proportional_hazards_is_cox(self, rossi):
        spec = proportional_hazards(penalty=0.1)
        assert spec.model_type == "survival_reg"
        assert spec.mode == "censored"
        assert spec.args["dist"] == "cox"
        assert spec.args["penalty"] == 0.1
        fit = spec.fit(rossi, formula=FORMULA)
        assert fit.fit_data["fitter_name"] == "CoxPHFitter"
        interval = fit.predict(rossi.head(8), type="interval")
        assert ".pred_lower" in interval.columns
        assert ".pred_upper" in interval.columns

    def test_predict_bad_type(self, rossi):
        engine = get_engine("survival_reg", "lifelines")
        fit = survival_reg().fit(rossi, formula=FORMULA)
        with pytest.raises(ValueError, match="supports type"):
            engine.predict_raw(fit, rossi.head(5), type="class")

    def test_predict_missing_predictor_raises(self, rossi):
        fit = survival_reg().fit(rossi, formula=FORMULA)
        with pytest.raises(ValueError, match="missing predictor"):
            fit.predict(rossi.drop(columns=["prio"]))


class TestExtractOutputs:
    def test_three_frame_shape(self, rossi):
        fit = survival_reg().fit(rossi, formula=FORMULA)
        result = fit.extract_outputs()
        assert isinstance(result, tuple) and len(result) == 3
        outputs, coefficients, stats = result
        for frame in result:
            assert isinstance(frame, pd.DataFrame)
        assert len(outputs) == len(rossi)

    def test_outputs_columns_and_coherence(self, rossi):
        outputs, _, _ = survival_reg().fit(rossi, formula=FORMULA).extract_outputs()
        for col in ["actuals", "fitted", "residuals", "split", "model", "group"]:
            assert col in outputs.columns
        assert (outputs["split"] == "train").all()
        np.testing.assert_allclose(
            outputs["residuals"].to_numpy(),
            outputs["actuals"].to_numpy() - outputs["fitted"].to_numpy(),
            rtol=1e-9,
        )
        np.testing.assert_allclose(
            outputs["actuals"].to_numpy(), rossi["week"].to_numpy(dtype=float)
        )

    def test_coefficients_columns(self, rossi):
        _, coefficients, _ = survival_reg().fit(rossi, formula=FORMULA).extract_outputs()
        for col in [
            "term",
            "estimate",
            "std_error",
            "lower_ci",
            "upper_ci",
            "p_value",
            "model",
        ]:
            assert col in coefficients.columns
        assert len(coefficients) > 0
        assert coefficients["estimate"].notna().all()
        assert (coefficients["lower_ci"] <= coefficients["estimate"]).all()
        assert (coefficients["estimate"] <= coefficients["upper_ci"]).all()
        assert coefficients["p_value"].between(0, 1).all()
        assert (coefficients["model"] == "survival_reg").all()

    def test_cox_coefficients_one_row_per_predictor(self, rossi):
        _, coefficients, _ = survival_reg(dist="cox").fit(rossi, formula=FORMULA).extract_outputs()
        assert sorted(coefficients["term"].tolist()) == ["age", "fin", "prio"]

    def test_aft_coefficients_are_namespaced(self, rossi):
        _, coefficients, _ = survival_reg().fit(rossi, formula=FORMULA).extract_outputs()
        assert all(":" in term for term in coefficients["term"])
        assert any(term.endswith(":age") for term in coefficients["term"])

    def test_stats_contents(self, rossi):
        _, _, stats = survival_reg(dist="cox").fit(rossi, formula=FORMULA).extract_outputs()
        assert {"metric", "value", "split"} <= set(stats.columns)
        metrics = dict(zip(stats["metric"], stats["value"]))
        assert "concordance_index" in metrics
        assert "partial_log_likelihood" in metrics
        assert "aic" in metrics
        assert metrics["n_events"] + metrics["n_censored"] == len(rossi)
        assert metrics["n_events"] == float(rossi["arrest"].sum())

    def test_aft_stats_log_likelihood(self, rossi):
        _, _, stats = survival_reg().fit(rossi, formula=FORMULA).extract_outputs()
        metrics = dict(zip(stats["metric"], stats["value"]))
        assert "log_likelihood" in metrics
        assert "partial_log_likelihood" not in metrics

    @pytest.mark.parametrize("dist", ["weibull", "lognormal", "loglogistic", "cox"])
    def test_concordance_index_in_sane_range(self, rossi, dist):
        _, _, stats = survival_reg(dist=dist).fit(rossi, formula=FORMULA).extract_outputs()
        metrics = dict(zip(stats["metric"], stats["value"]))
        c_index = metrics["concordance_index"]
        assert 0.5 < c_index <= 1.0

    def test_waltons_end_to_end(self, waltons):
        fit = survival_reg(dist="cox").fit(waltons, formula="Surv(T, E) ~ treated")
        outputs, coefficients, stats = fit.extract_outputs()
        assert len(outputs) == len(waltons)
        assert coefficients["term"].tolist() == ["treated"]
        metrics = dict(zip(stats["metric"], stats["value"]))
        assert 0.5 < metrics["concordance_index"] <= 1.0
        # miR-137 is the group with markedly worse survival in this dataset,
        # so the treated log-hazard-ratio must be positive and significant.
        assert coefficients["estimate"].iloc[0] > 0
        assert coefficients["p_value"].iloc[0] < 0.01
