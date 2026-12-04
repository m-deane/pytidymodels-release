"""Tests for the accepted design decisions on py_stacks / py_tune (G1, G4, G22, G23).

Every fixture is a real, seeded fit on synthetic data (no mocks).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg
from py_rsample import vfold_cv
from py_stacks import SimpleEnsemble, stacks
from py_tune import fit_resamples, tune, tune_grid
from py_workflows import workflow

FORMULA = "y ~ a + b"


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(1307)
    n = 150
    a = rng.normal(0, 1, n)
    b = rng.normal(0, 1, n)
    y = 5 + 2 * a - 1.5 * b + 0.8 * np.clip(a, 0, None) ** 2 + rng.normal(0, 0.5, n)
    df = pd.DataFrame({"a": a, "b": b, "y": y})
    return df.iloc[:100].reset_index(drop=True), df.iloc[100:].reset_index(drop=True)


@pytest.fixture(scope="module")
def folds(data):
    return vfold_cv(data[0], v=3, seed=1307)


def _oof(spec, folds):
    wf = workflow().add_formula(FORMULA).add_model(spec)
    return fit_resamples(wf, resamples=folds, control={"save_pred": True}).collect_predictions()


# --- G1 / G19: outcome column and parent-row .row in fit_resamples predictions ---------------


def test_g1_fit_resamples_predictions_carry_the_outcome(data, folds):
    preds = _oof(linear_reg(), folds)
    assert "y" in preds.columns
    train = data[0]
    # G19: .row is the row of the parent data, so the outcome matches it row for row.
    np.testing.assert_allclose(preds["y"].to_numpy(), train.loc[preds[".row"], "y"].to_numpy())
    assert sorted(preds[".row"]) == list(range(len(train)))


def test_g1_stack_needs_no_hand_attached_actual(data, folds):
    """Gap 1: add_candidates used to fail with 'Could not find actual values column'."""
    p1 = _oof(linear_reg(), folds)
    p2 = _oof(boost_tree(trees=20, tree_depth=2).set_mode("regression"), folds)
    blended = (
        stacks().add_candidates(p1, name="lin").add_candidates(p2, name="gbm").blend_predictions()
    )
    assert set(blended.get_model_weights()["model"]) == {
        "lin_config_001",
        "gbm_config_001",
        "(Intercept)",
    }


def test_g1_tune_grid_predictions_also_carry_the_outcome(data, folds):
    spec = boost_tree(trees=20, tree_depth=tune(), learn_rate=0.1).set_mode("regression")
    res = tune_grid(
        workflow().add_formula(FORMULA).add_model(spec),
        resamples=folds,
        grid=pd.DataFrame({"tree_depth": [2, 3]}),
        control={"save_pred": True},
    )
    preds = res.collect_predictions()
    np.testing.assert_allclose(preds["y"].to_numpy(), data[0].loc[preds[".row"], "y"].to_numpy())


# --- G4: BlendedStack.predict(type="pred_int") -----------------------------------------------


@pytest.fixture(scope="module")
def blended(data, folds):
    train, _ = data
    lin = workflow().add_formula(FORMULA).add_model(linear_reg()).fit(train)
    gbm = (
        workflow()
        .add_formula(FORMULA)
        .add_model(boost_tree(trees=30, tree_depth=2).set_mode("regression"))
        .fit(train)
    )
    p_lin = _oof(linear_reg(), folds)
    p_gbm = _oof(boost_tree(trees=30, tree_depth=2).set_mode("regression"), folds)
    # attach the truth by hand so the fixture does not depend on G1 (this block is about G4)
    truth = pd.concat([s.testing()["y"] for s in folds], ignore_index=True).to_numpy()
    p_lin["actual"], p_gbm["actual"] = truth, truth
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            stacks()
            .add_candidates(p_lin, name="lin", fitted_models={"lin_config_001": lin})
            .add_candidates(p_gbm, name="gbm", fitted_models={"gbm_config_001": gbm})
            .blend_predictions()
        )


def test_g4_blended_stack_predict_pred_int(blended, data):
    from py_stacks.stacks import _conformal_abs_quantile

    test = data[1]
    out = blended.predict(test, type="pred_int", alpha=0.1)
    assert list(out.columns) == [".pred", ".pred_lower", ".pred_upper"]
    q = _conformal_abs_quantile(blended._meta_residuals(), 0.1)
    np.testing.assert_allclose(out[".pred_upper"] - out[".pred"], q)
    np.testing.assert_allclose(out[".pred"] - out[".pred_lower"], q)
    # numeric stays the point forecast only, and the point column is unchanged
    point = blended.predict(test)
    assert list(point.columns) == [".pred"]
    np.testing.assert_allclose(point[".pred"], out[".pred"])


def test_g4_pred_int_uses_calibration_residuals_like_forecast(blended, data):
    """After calibrate(), predict(type="pred_int") kept the out-of-fold band while
    forecast(alpha=) switched to the calibration residuals."""
    import copy

    from py_stacks.stacks import _conformal_abs_quantile

    train, test = data
    cal = copy.deepcopy(blended).calibrate(test, outcome="y")
    q_cal = _conformal_abs_quantile(cal.get_calibration_residuals(), 0.1)
    q_oof = _conformal_abs_quantile(cal._meta_residuals(), 0.1)
    assert not np.isclose(q_cal, q_oof)
    out = cal.predict(train, type="pred_int", alpha=0.1)
    np.testing.assert_allclose(out[".pred_upper"] - out[".pred"], q_cal)


def test_g4_blended_stack_pred_int_rejects_bad_arguments(blended, data):
    with pytest.raises(ValueError, match="type"):
        blended.predict(data[1], type="conf_int")
    with pytest.raises(ValueError, match="alpha"):
        blended.predict(data[1], type="pred_int", alpha=1.5)


# --- G22 / G23: SimpleEnsemble.calibrate() returns a copy; refit() calibration ----------------


@pytest.fixture(scope="module")
def members(data):
    train, _ = data
    return {
        "lin": workflow().add_formula(FORMULA).add_model(linear_reg()).fit(train),
        "gbm": workflow()
        .add_formula(FORMULA)
        .add_model(boost_tree(trees=30, tree_depth=2).set_mode("regression"))
        .fit(train),
    }


def test_g22_calibrate_returns_a_new_ensemble(members, data):
    ens = SimpleEnsemble(models=members)
    cal = ens.calibrate(data[1])
    assert cal is not ens
    assert ens._calibration_residuals is None
    assert cal._calibration_residuals is not None
    assert len(cal.get_calibration_residuals()) == len(data[1])
    # same members and weights
    assert cal.models == ens.models and cal.weights == ens.weights and cal.type == ens.type


def test_g23_refit_without_recalibrate_warns_the_band_describes_old_members(members, data):
    cal = SimpleEnsemble(models=members).calibrate(data[1])
    with pytest.warns(UserWarning, match="old members"):
        refit = cal.refit(data[0])
    np.testing.assert_allclose(refit.get_calibration_residuals(), cal.get_calibration_residuals())


def test_g23_refit_recalibrate_replaces_the_residuals(members, data):
    train, test = data
    cal = SimpleEnsemble(models=members).calibrate(test)
    holdout = test.iloc[:25]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        refit = cal.refit(train, recalibrate=holdout)
    assert len(refit.get_calibration_residuals()) == len(holdout)
    assert len(cal.get_calibration_residuals()) == len(test)


def test_g23_uncalibrated_refit_does_not_warn(members, data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SimpleEnsemble(models=members).refit(data[0])
