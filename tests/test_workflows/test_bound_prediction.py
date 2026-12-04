"""Golden fixture for probably::bound_prediction / tailor::adjust_numeric_range.

R reference (probably 1.x ``bound_prediction``):

    bound_prediction <- function(x, lower_limit = -Inf, upper_limit = Inf) {
      if (!is.na(lower_limit))
        x$.pred <- ifelse(x$.pred < lower_limit, lower_limit, x$.pred)
      if (!is.na(upper_limit))
        x$.pred <- ifelse(x$.pred > upper_limit, upper_limit, x$.pred)
      x
    }

``GOLDEN_BOUND_PREDICTION_0_INF`` is that function on a fixed ``.pred``
column with ``lower_limit = 0`` and ``upper_limit = Inf`` (open upper side).
NA stays NA. The same vector is what a no-intercept line ``y = x`` predicts,
so the workflow test compares a real regression to the fixture.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import RSplit, Split
from py_tune import fit_resamples
from py_workflows import bound_prediction, workflow
from py_yardstick import rmse

# Named golden fixture. Bounds [0, Inf). Transcribed from the R ifelse body above.
GOLDEN_BOUND_PREDICTION_0_INF = {
    "name": "probably::bound_prediction lower_limit=0 upper_limit=Inf",
    "lower_limit": 0.0,
    "upper_limit": np.inf,
    ".pred": [-1.5, -0.25, 0.0, 0.5, 2.5, np.nan],
    "expected": [0.0, 0.0, 0.0, 0.5, 2.5, np.nan],
}


def _golden_frame():
    spec = GOLDEN_BOUND_PREDICTION_0_INF
    return pd.DataFrame(
        {
            "solubility": spec[".pred"],
            ".pred": spec[".pred"],
            ".pred_lower": [v - 1 if pd.notna(v) else np.nan for v in spec[".pred"]],
        }
    )


def _line(x):
    values = np.asarray(x, dtype=float)
    return pd.DataFrame({"x": values, "y": values})


def _fit_line(post_kwargs):
    data = _line([-2.0, -1.0, 0.0, 1.0, 2.0])
    wf = (
        workflow()
        .add_formula("y ~ x")
        .add_model(linear_reg().set_engine("sklearn"))
        .add_postprocessor(**post_kwargs)
    )
    return wf.fit(data)


class TestBoundPredictionFunction:
    def test_golden_fixture_floors_at_zero_and_keeps_na(self):
        spec = GOLDEN_BOUND_PREDICTION_0_INF
        frame = _golden_frame()
        out = bound_prediction(
            frame, lower_limit=spec["lower_limit"], upper_limit=spec["upper_limit"]
        )

        got = out[".pred"].to_numpy(dtype=float)
        expected = np.asarray(spec["expected"], dtype=float)
        assert np.allclose(got, expected, equal_nan=True)
        # Open upper side does not move 2.5. Interval column is not the estimate.
        assert out[".pred"].iloc[4] == 2.5
        assert out[".pred_lower"].iloc[0] == -2.5
        assert frame[".pred"].iloc[0] == -1.5

    def test_upper_bound_matches_ifelse(self):
        frame = pd.DataFrame({".pred": [-1.0, 0.2, 3.0]})
        out = bound_prediction(frame, lower_limit=None, upper_limit=1)
        assert list(out[".pred"]) == [-1.0, 0.2, 1.0]

    def test_both_bounds_match_ifelse(self):
        frame = pd.DataFrame({".pred": [-2.0, 0.4, 5.0]})
        out = bound_prediction(frame, lower_limit=0, upper_limit=1)
        assert list(out[".pred"]) == [0.0, 0.4, 1.0]

    def test_na_limit_is_an_open_side(self):
        frame = pd.DataFrame({".pred": [-2.0, 4.0]})
        out = bound_prediction(frame, lower_limit=np.nan, upper_limit=1)
        assert list(out[".pred"]) == [-2.0, 1.0]

    def test_missing_pred_column_raises(self):
        with pytest.raises(ValueError, match="\\.pred"):
            bound_prediction(pd.DataFrame({"y": [1.0]}))

    def test_non_numeric_pred_raises(self):
        with pytest.raises(ValueError, match="numeric"):
            bound_prediction(pd.DataFrame({".pred": ["a", "b"]}))

    def test_non_frame_raises(self):
        with pytest.raises(ValueError, match="data frame"):
            bound_prediction([1.0, 2.0])


class TestWorkflowBoundPrediction:
    def test_regression_that_predicts_negatives_matches_golden_floor(self):
        """y = x, so raw predictions are the golden inputs. [0, Inf) floors them."""
        spec = GOLDEN_BOUND_PREDICTION_0_INF
        fit = _fit_line({"bound_prediction": (0, None)})
        new_data = pd.DataFrame({"x": spec[".pred"][:5]})
        raw = (
            workflow()
            .add_formula("y ~ x")
            .add_model(linear_reg().set_engine("sklearn"))
            .fit(_line([-2.0, -1.0, 0.0, 1.0, 2.0]))
            .predict(new_data)
        )
        np.testing.assert_allclose(raw[".pred"], spec[".pred"][:5], atol=1e-8)

        preds = fit.predict(new_data)
        np.testing.assert_allclose(preds[".pred"], spec["expected"][:5], atol=1e-8)
        assert fit.extract_postprocessor()["bound_prediction"] == (0.0, None)

    def test_bound_does_not_move_interval_columns_clip_still_does(self):
        frame = pd.DataFrame({".pred": [-1.5, 0.4], ".pred_lower": [-3.0, -0.2]})
        from py_workflows.postprocessor import Postprocessor, apply_postprocessor

        bounded = apply_postprocessor(frame, Postprocessor(bound_prediction=(0, None)))
        assert list(bounded[".pred"]) == [0.0, 0.4]
        assert list(bounded[".pred_lower"]) == [-3.0, -0.2]

        clipped = apply_postprocessor(frame, Postprocessor(clip=(0, None)))
        assert list(clipped[".pred"]) == [0.0, 0.4]
        assert list(clipped[".pred_lower"]) == [0.0, 0.0]

    def test_bound_prediction_is_preferred_over_clip_for_pred(self):
        frame = pd.DataFrame({".pred": [-1.0, 0.4], ".pred_lower": [-3.0, -0.2]})
        from py_workflows.postprocessor import Postprocessor, apply_postprocessor

        out = apply_postprocessor(frame, Postprocessor(bound_prediction=(0, None), clip=(-2, None)))
        assert list(out[".pred"]) == [0.0, 0.4]
        assert list(out[".pred_lower"]) == [-2.0, -0.2]

    def test_evaluate_metrics_use_bounded_predictions(self):
        train = _line([0.0, 1.0, 2.0, 3.0])
        test = _line([-2.0, -1.0])
        bare = (
            workflow().add_formula("y ~ x").add_model(linear_reg().set_engine("sklearn")).fit(train)
        )
        bounded = (
            workflow()
            .add_formula("y ~ x")
            .add_model(linear_reg().set_engine("sklearn"))
            .add_postprocessor(bound_prediction=(0, None))
            .fit(train)
        )
        bare_stats = bare.evaluate(test).extract_outputs()[2]
        bounded_fit = bounded.evaluate(test)
        outputs, _, stats = bounded_fit.extract_outputs()
        test_fitted = outputs.loc[outputs["split"] == "test", "fitted"].to_numpy(dtype=float)
        assert np.all(test_fitted >= -1e-8)
        assert np.any(test["y"].to_numpy() < 0)

        stored = bounded_fit.fit.evaluation_data["test_predictions"][".pred"].to_numpy(dtype=float)
        np.testing.assert_allclose(stored, test_fitted, atol=1e-8)

        def _rmse(frame):
            rows = frame[(frame["metric"] == "rmse") & (frame["split"] == "test")]
            return float(rows["value"].iloc[0])

        assert _rmse(stats) == pytest.approx(
            float(np.sqrt(np.mean((test["y"].to_numpy() - test_fitted) ** 2)))
        )
        assert _rmse(stats) > _rmse(bare_stats)

    def test_resamples_metrics_see_the_floor(self):
        data = _line([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
        split = RSplit(
            Split(
                data=data,
                in_id=np.array([2, 3, 4, 5]),
                out_id=np.array([0, 1]),
                id="Fold01",
            )
        )
        bare = workflow().add_formula("y ~ x").add_model(linear_reg().set_engine("sklearn"))
        bounded = bare.add_postprocessor(bound_prediction=(0, None))
        control = {"save_pred": True}
        plain = fit_resamples(bare, [split], metrics=rmse, n_jobs=1, control=control)
        held = fit_resamples(bounded, [split], metrics=rmse, n_jobs=1, control=control)

        assert (held.predictions[".pred"] >= -1e-8).all()
        assert (plain.predictions[".pred"] < 0).any()

        def _mean_rmse(results):
            rows = results.metrics[results.metrics["metric"] == "rmse"]
            return float(rows["value"].mean())

        assert _mean_rmse(held) > _mean_rmse(plain)

    def test_invalid_bound_pair_raises_before_fit(self):
        with pytest.raises(ValueError, match="lower bound"):
            workflow().add_postprocessor(bound_prediction=(2, 1))
        with pytest.raises(ValueError, match="bound_prediction"):
            workflow().add_postprocessor(bound_prediction=(None, None))
