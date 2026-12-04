"""Held-out calibration and equivocal zones (R16)."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, logistic_reg
from py_recipes import recipe
from py_workflows import workflow
from py_workflows.calibration import estimate_calibrator, split_calibration_tail
from py_workflows.postprocessor import Postprocessor, apply_postprocessor
from py_yardstick import accuracy, brier_score, expected_calibration_error


def _classifier_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    probability = 1.0 / (1.0 + np.exp(-1.4 * x))
    probability = np.clip(probability**3, 1e-4, 1 - 1e-4)
    outcome = rng.binomial(1, probability)
    dates = pd.date_range("2018-01-01", periods=n, freq="D")
    order = rng.permutation(n)
    return pd.DataFrame(
        {
            "date": dates[order],
            "x": x[order],
            "default": outcome[order],
        }
    )


def _tail(frame, prop):
    _head, tail = split_calibration_tail(frame, prop)
    return tail


class TestCalibrationSplit:
    def test_prop_is_chronological_and_out_of_sample(self):
        train = _classifier_frame()
        fit = (
            workflow()
            .add_formula("default ~ x")
            .add_model(logistic_reg())
            .add_postprocessor(calibrate="isotonic", calibration_prop=0.2)
            .fit(train)
        )
        raw = fit._raw_training_data
        cal_index = fit.calibrator.calibration_index
        assert set(raw.index).isdisjoint(set(cal_index))
        assert raw["date"].max() < train.loc[cal_index, "date"].min()

        tail = _tail(train, 0.2)
        uncalibrated = workflow().add_formula("default ~ x").add_model(logistic_reg()).fit(raw)
        raw_prob = uncalibrated.predict(tail, type="prob")
        column = fit.calibrator.source_column
        assert np.allclose(fit.calibrator.training_inputs, raw_prob[column].to_numpy())

        info = fit.extract_postprocessor()
        assert info["calibrate"] == "isotonic"
        assert info["calibration_rows"] == len(tail)
        assert info["calibration_rows"] == len(fit.calibrator.training_inputs)

        held = pd.DataFrame({"x": np.linspace(-2, 2, 30)})
        calibrated = fit.predict(held, type="prob")
        prob_cols = [col for col in calibrated.columns if col.startswith(".pred_")]
        assert prob_cols
        assert ((calibrated[prob_cols] >= 0) & (calibrated[prob_cols] <= 1)).all().all()

    def test_explicit_calibration_frame_is_not_the_training_rows(self):
        train = _classifier_frame(n=200, seed=1)
        head, tail = split_calibration_tail(train, 0.25)
        fit = (
            workflow()
            .add_formula("default ~ x")
            .add_model(logistic_reg())
            .add_postprocessor(calibrate="logistic")
            .fit(head, data_calibration=tail)
        )
        assert list(fit._raw_training_data.index) == list(head.index)
        assert fit.extract_postprocessor()["calibration_rows"] == len(tail)

    def test_missing_calibration_split_raises(self):
        train = _classifier_frame(n=80, seed=2)
        wf = (
            workflow()
            .add_formula("default ~ x")
            .add_model(logistic_reg())
            .add_postprocessor(calibrate="isotonic")
        )
        with pytest.raises(ValueError, match="calibration"):
            wf.fit(train)

    def test_both_calibration_sources_raise(self):
        train = _classifier_frame(n=80, seed=3)
        head, tail = split_calibration_tail(train, 0.25)
        wf = (
            workflow()
            .add_formula("default ~ x")
            .add_model(logistic_reg())
            .add_postprocessor(calibrate="beta", calibration_prop=0.2)
        )
        with pytest.raises(ValueError, match="not both"):
            wf.fit(head, data_calibration=tail)

    def test_identical_overlap_raises(self):
        train = _classifier_frame(n=80, seed=4)
        wf = (
            workflow()
            .add_formula("default ~ x")
            .add_model(logistic_reg())
            .add_postprocessor(calibrate="logistic")
        )
        with pytest.raises(ValueError, match="overlaps"):
            wf.fit(train, data_calibration=train)

    def test_probability_methods_return_unit_interval_probabilities(self):
        train = _classifier_frame(n=240, seed=5)
        test = pd.DataFrame({"x": np.linspace(-2, 2, 20)})
        for method in ("isotonic", "logistic", "beta"):
            fit = (
                workflow()
                .add_formula("default ~ x")
                .add_model(logistic_reg())
                .add_postprocessor(calibrate=method, calibration_prop=0.2)
                .fit(train)
            )
            probs = fit.predict(test, type="prob")
            assert ((probs >= 0) & (probs <= 1)).all().all()
            assert fit.extract_postprocessor()["calibrate"] == method

    def test_linear_calibrator_maps_pred(self):
        rng = np.random.default_rng(6)
        n = 120
        x = np.linspace(0, 5, n)
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                "x": x,
                "y": 2.0 * x + 1.0,
            }
        )
        fit = (
            workflow()
            .add_formula("y ~ x")
            .add_model(linear_reg())
            .add_postprocessor(calibrate="linear", calibration_prop=0.2)
            .fit(frame)
        )
        assert fit.extract_postprocessor()["calibrate"] == "linear"
        assert len(fit._raw_training_data) < len(frame)
        preds = fit.predict(pd.DataFrame({"x": [1.0, 2.0]}))
        assert np.isfinite(preds[".pred"]).all()

    def test_fit_nested_recipe_refuses_in_sample_calibration(self):
        frame = pd.DataFrame(
            {
                "g": ["a"] * 40 + ["b"] * 40,
                "x": np.linspace(-1, 1, 80),
                "y": [0, 1] * 40,
            }
        )
        wf = (
            workflow()
            .add_recipe(recipe().step_normalize(["x"]))
            .add_model(logistic_reg())
            .add_postprocessor(calibrate="isotonic", calibration_prop=0.25)
        )
        with pytest.raises(ValueError, match="fit_nested"):
            wf.fit_nested(frame, group_col="g", n_jobs=1, min_group_size=10)


class TestEquivocalZone:
    def test_buffer_marks_the_band_around_threshold(self):
        frame = pd.DataFrame({".pred": [0.2, 0.45, 0.5, 0.55, 0.9]})
        post = Postprocessor.build(threshold=0.5, buffer=0.1)
        adjusted = apply_postprocessor(frame, post)
        assert list(adjusted[".pred_class"]) == [0, "equivocal", "equivocal", "equivocal", 1]

    def test_workflow_class_predictions_match_the_band(self):
        train = _classifier_frame(n=160, seed=7)
        test = pd.DataFrame({"x": np.linspace(-2, 2, 25)})
        plain = workflow().add_formula("default ~ x").add_model(logistic_reg()).fit(train)
        zoned = (
            workflow()
            .add_formula("default ~ x")
            .add_model(logistic_reg())
            .add_postprocessor(threshold=0.5, buffer=0.1)
            .fit(train)
        )
        probability = plain.predict(test, type="prob")[".pred_1"].to_numpy()
        classes = zoned.predict(test, type="class")[".pred_class"].astype(str).to_numpy()
        expected = np.where(
            np.abs(probability - 0.5) <= 0.1,
            "equivocal",
            np.where(probability >= 0.5, "1", "0"),
        )
        assert list(classes) == list(expected)

    def test_class_metrics_drop_equivocal_and_record_the_count(self):
        truth = pd.Series([0, 1, 0, 1])
        estimate = pd.Series([0, 1, "equivocal", 1])
        scored = accuracy(truth, estimate)
        assert scored["value"].iloc[0] == 1.0
        assert scored.attrs["n_equivocal"] == 1
        untouched = accuracy(pd.Series([0, 1, 0]), pd.Series([0, 1, 1]))
        assert "n_equivocal" not in untouched.attrs

    def test_bare_postprocessor_still_names_clip(self):
        with pytest.raises(ValueError, match="clip"):
            workflow().add_postprocessor()


class TestCalibrationFunctions:
    def test_linear_map_recovers_a_scaled_score(self):
        scores = np.linspace(0, 5, 30)
        outcomes = 2.0 * scores + 1.0
        frame = pd.DataFrame({".pred": scores})
        calibrator = estimate_calibrator("linear", frame, outcomes)
        adjusted = calibrator.apply_values(np.array([1.0, 4.0]))
        assert adjusted == pytest.approx([3.0, 9.0])

    def test_expected_calibration_error_matches_the_bin_gap(self):
        truth = pd.Series([0, 0, 1, 1])
        perfect = pd.Series([0.0, 0.0, 1.0, 1.0])
        assert expected_calibration_error(truth, perfect)["value"].iloc[0] == pytest.approx(0.0)
        overconfident = expected_calibration_error(truth, pd.Series([0.2, 0.2, 0.2, 0.2]))
        assert overconfident["value"].iloc[0] == pytest.approx(0.3)

    def test_isotonic_lowers_brier_on_a_distorted_score(self):
        rng = np.random.default_rng(8)
        probability = rng.uniform(0.05, 0.95, 500)
        outcome = rng.binomial(1, probability)
        distorted = np.clip(probability**3, 1e-4, 1 - 1e-4)
        train = pd.DataFrame({".pred_1": distorted[:400]})
        calibrator = estimate_calibrator("isotonic", train, outcome[:400], positive_class=1)
        raw = brier_score(outcome[400:], distorted[400:])["value"].iloc[0]
        adjusted = calibrator.apply_values(distorted[400:])
        calibrated = brier_score(outcome[400:], adjusted)["value"].iloc[0]
        assert calibrated < raw
