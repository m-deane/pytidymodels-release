"""Postprocessor applied after workflow prediction (R16)."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow


def _rising_line(n=40):
    x = np.linspace(-2.0, 2.0, n)
    return pd.DataFrame({"x": x, "y": 1.5 * x})


def _fitted(clip=(0, None), round=None, threshold=None):
    wf = (
        workflow()
        .add_formula("y ~ x")
        .add_model(linear_reg().set_engine("sklearn"))
        .add_postprocessor(clip=clip, round=round, threshold=threshold)
    )
    return wf.fit(_rising_line())


class TestAddPostprocessor:
    def test_clip_floors_negative_predictions_at_zero(self):
        fit = _fitted(clip=(0, None))
        preds = fit.predict(pd.DataFrame({"x": [-2.0, -1.0, 1.0, 2.0]}))

        assert list(preds[".pred"][:2]) == [0.0, 0.0]
        assert preds[".pred"].iloc[2] > 0
        assert preds[".pred"].iloc[3] > 0

    def test_workflow_without_postprocessor_keeps_negative_predictions(self):
        fit = (
            workflow()
            .add_formula("y ~ x")
            .add_model(linear_reg().set_engine("sklearn"))
            .fit(_rising_line())
        )
        preds = fit.predict(pd.DataFrame({"x": [-2.0]}))
        assert preds[".pred"].iloc[0] < 0
        assert ".pred_class" not in preds.columns

    def test_add_postprocessor_returns_a_new_workflow(self):
        bare = workflow().add_formula("y ~ x")
        clipped = bare.add_postprocessor(clip=(0, None))
        assert bare.post is None
        assert clipped.post.clip == (0.0, None)

    def test_second_postprocessor_is_rejected(self):
        wf = workflow().add_postprocessor(clip=(0, None))
        with pytest.raises(ValueError, match="already has a postprocessor"):
            wf.add_postprocessor(round=1)

    def test_round_and_threshold_follow_clip(self):
        fit = _fitted(clip=(0, None), round=0, threshold=0.5)
        preds = fit.predict(pd.DataFrame({"x": [-1.0, 0.2, 2.0]}))
        # -1.5 clips to 0; 0.3 rounds to 0; 3.0 stays 3. Threshold 0.5.
        assert list(preds[".pred"]) == [0.0, 0.0, 3.0]
        assert list(preds[".pred_class"]) == [0, 0, 1]

    def test_forecast_is_clipped(self):
        fit = _fitted(clip=(0, None))
        future = pd.DataFrame({"x": [-3.0, 3.0]})
        forecast = fit.forecast(horizon=2, new_data=future)
        assert forecast[".pred"].iloc[0] == 0.0
        assert forecast[".pred"].iloc[1] > 0

    def test_forecast_clip_leaves_actual_rows_unchanged(self):
        fit = _fitted(clip=(0, None))
        future = pd.DataFrame({"x": [-3.0, 3.0]})
        actual = pd.DataFrame({"x": [-3.0], "y": [-4.0]})
        forecast = fit.forecast(horizon=2, new_data=future, actual_data=actual)
        assert list(forecast[".key"]) == ["actual", "prediction", "prediction"]
        assert forecast[".pred"].iloc[0] == -4.0
        assert forecast[".pred"].iloc[1] == 0.0
        assert forecast[".pred"].iloc[2] > 0

    def test_nested_predictions_are_clipped(self):
        frames = []
        for group in ("a", "b"):
            frame = _rising_line()
            frame["g"] = group
            frames.append(frame)
        data = pd.concat(frames, ignore_index=True)
        wf = (
            workflow()
            .add_formula("y ~ x")
            .add_model(linear_reg().set_engine("sklearn"))
            .add_postprocessor(clip=(0, None))
        )
        nested = wf.fit_nested(data, group_col="g")
        preds = nested.predict(pd.DataFrame({"g": ["a", "b"], "x": [-2.0, -2.0]}))
        assert (preds[".pred"] == 0).all()

    def test_invalid_clip_raises_before_fit(self):
        with pytest.raises(ValueError, match="lower bound"):
            workflow().add_postprocessor(clip=(2, 1))
        with pytest.raises(ValueError, match="clip"):
            workflow().add_postprocessor()


class TestApplyPostprocessor:
    def setup_method(self):
        from py_workflows.postprocessor import Postprocessor, apply_postprocessor

        self.Postprocessor = Postprocessor
        self.apply_postprocessor = apply_postprocessor

    def test_clip_and_round_leave_class_labels_alone(self):
        frame = pd.DataFrame(
            {".pred": [-1.26, 0.24], ".pred_lower": [-2.2, -0.2], ".pred_class": ["no", "yes"]}
        )
        out = self.apply_postprocessor(frame, self.Postprocessor(clip=(0, None), round_digits=1))
        assert list(out[".pred"]) == [0.0, 0.2]
        assert list(out[".pred_lower"]) == [0.0, 0.0]
        assert list(out[".pred_class"]) == ["no", "yes"]
        assert frame[".pred"].iloc[0] == -1.26

    def test_threshold_uses_the_positive_probability_column(self):
        frame = pd.DataFrame({".pred_0": [0.8, 0.2], ".pred_1": [0.2, 0.8]})
        out = self.apply_postprocessor(
            frame, self.Postprocessor(threshold=0.5, positive_class=1, negative_class=0)
        )
        assert list(out[".pred_class"]) == ["0", "1"]

    def test_threshold_on_a_class_only_frame_raises(self):
        frame = pd.DataFrame({".pred_class": ["a", "b"]})
        with pytest.raises(ValueError, match="threshold"):
            self.apply_postprocessor(frame, self.Postprocessor(threshold=0.5))

    def test_none_postprocessor_returns_the_same_frame(self):
        frame = pd.DataFrame({".pred": [1.0]})
        assert self.apply_postprocessor(frame, None) is frame
