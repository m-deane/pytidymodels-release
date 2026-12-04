"""importance_over_resamples refuses a split whose analysed predictors are ALL flattened."""

import numpy as np
import pandas as pd
import pytest

from py_backtest import VintageCV, create_vintage_data
from py_parsnip import linear_reg
from py_sensitivity import SensitivityError, importance_over_resamples
from py_workflows import workflow


def _vintage_cv(future_predictors, known_in_advance=None):
    rng = np.random.default_rng(1)
    n = 60
    x1 = rng.normal(size=n) * 5 + 50
    x2 = rng.normal(size=n) * 5 + 50
    base = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
            "x1": x1,
            "x2": x2,
            "y": 2 * x1 + 0.1 * x2 + rng.normal(size=n),
        }
    )
    vd = create_vintage_data(base, "date", n_revisions=3, seed=0)
    return VintageCV(
        vd,
        "as_of_date",
        "date",
        initial="24 months",
        assess="3 months",
        skip="6 months",
        future_predictors=future_predictors,
        known_in_advance=known_in_advance,
        outcome_col="y",
    )


def _wf(formula="y ~ x1 + x2"):
    return workflow().add_formula(formula).add_model(linear_reg().set_engine("sklearn"))


@pytest.mark.parametrize("policy", ["persistence", "unavailable"])
@pytest.mark.parametrize("method", ["pfi", "lofo", "shap"])
def test_all_flattened_refuses_and_names_policy(policy, method):
    with pytest.raises(SensitivityError) as info:
        importance_over_resamples(_wf(), _vintage_cv(policy), method=method)
    message = str(info.value)
    assert "split" in message
    assert "future_predictors=%s" % policy in message
    assert "first_release" in message and "known_in_advance" in message


def test_first_release_still_scores():
    result = importance_over_resamples(_wf(), _vintage_cv("first_release"), method="pfi")
    assert result.detail["importance"].abs().sum() > 0


def test_partial_flattening_via_known_in_advance_does_not_fire():
    cv = _vintage_cv("persistence", known_in_advance=["x2"])
    result = importance_over_resamples(_wf(), cv, method="pfi")
    detail = result.detail
    assert len(detail) == 2 * len(cv)
    by_var = detail.groupby("variable")["importance"].apply(lambda s: s.abs().max())
    assert by_var["x1"] == 0.0  # the flattened predictor reads zero, no error
    assert by_var["x2"] > 0.0


class _Split:
    def __init__(self, analysis, assessment, ident):
        self._a, self._b, self.id = analysis, assessment, ident

    def analysis(self):
        return self._a

    def assessment(self):
        return self._b


def _plain_frames():
    rng = np.random.default_rng(0)
    full = pd.DataFrame({"x1": rng.normal(size=80), "x2": rng.normal(size=80)})
    full["y"] = 2 * full["x1"] + full["x2"] + rng.normal(scale=0.1, size=80)
    return full.iloc[:60], full.iloc[60:].copy()


def test_partial_flattening_on_plain_split_does_not_fire():
    analysis, assess = _plain_frames()
    assess["x2"] = 1.0
    result = importance_over_resamples(_wf(), [_Split(analysis, assess, "S1")], method="pfi")
    assert len(result.detail) == 2


def test_all_constant_plain_split_names_split_id_and_n_a():
    analysis, assess = _plain_frames()
    assess["x1"], assess["x2"] = 0.5, 1.0
    with pytest.raises(SensitivityError, match="S7") as info:
        importance_over_resamples(_wf(), [_Split(analysis, assess, "S7")], method="pfi")
    assert "future_predictors=n/a" in str(info.value)


def test_all_nan_predictors_refused():
    analysis, assess = _plain_frames()
    assess["x1"], assess["x2"] = np.nan, np.nan
    with pytest.raises(SensitivityError, match="S2"):
        importance_over_resamples(_wf(), [_Split(analysis, assess, "S2")], method="shap")


def test_unrelated_constant_column_cannot_hide_flattened_predictors():
    analysis, assess = _plain_frames()
    assess["x1"], assess["x2"] = 0.5, 1.0
    analysis = analysis.assign(extra=np.arange(len(analysis), dtype=float))
    assess = assess.assign(extra=np.arange(len(assess), dtype=float))
    with pytest.raises(SensitivityError, match="S3"):
        importance_over_resamples(_wf("y ~ x1 + x2"), [_Split(analysis, assess, "S3")])


def test_guard_helper_is_silent_when_one_predictor_varies():
    from py_sensitivity.stability import _check_assessment_predictors

    frame = pd.DataFrame({"a": [1.0, 1.0, 1.0], "b": [1.0, 2.0, 3.0]})
    _check_assessment_predictors(frame, ["a", "b"], "S1", "n/a")
    _check_assessment_predictors(frame, [], "S1", "n/a")
