"""Regression tests for the py_stacks gaps logged while writing textbook chapters 20, 70 and 71.

Every fixture is a real, seeded fit on synthetic data (no mocks). Each test names the gap it
pins down in its docstring.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg
from py_rsample import vfold_cv
from py_stacks import SimpleEnsemble, stacks
from py_stacks.stacks import _conformal_abs_quantile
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


@pytest.fixture(scope="module")
def truth(folds):
    return pd.concat([s.testing()["y"] for s in folds], ignore_index=True)


def _oof(spec, folds):
    wf = workflow().add_formula(FORMULA).add_model(spec)
    return fit_resamples(wf, resamples=folds, control={"save_pred": True}).collect_predictions()


# --- gap 2: wflow_id ignored, three workflows silently become one member ---------------------


def test_wflow_id_frame_with_shared_config_warns(folds, truth):
    """Gap 2: a WorkflowSet-style frame (several wflow_id, one .config) is merged into one member."""
    p1 = _oof(linear_reg(), folds)
    p2 = _oof(boost_tree(trees=20, tree_depth=2).set_mode("regression"), folds)
    frame = pd.concat([p1.assign(wflow_id="lin"), p2.assign(wflow_id="gbm")], ignore_index=True)
    frame["actual"] = np.tile(truth.to_numpy(), 2)
    with pytest.warns(UserWarning, match="wflow_id"):
        stacks().add_candidates(frame, name="ws").blend_predictions()


def test_single_wflow_id_does_not_warn(folds, truth):
    p1 = _oof(linear_reg(), folds).assign(wflow_id="lin")
    p1["actual"] = truth.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stacks().add_candidates(p1, name="ws").blend_predictions()


# --- gap 3: meta target is the whole first column, not one config's slice --------------------


def test_tune_grid_result_stacks_one_member_per_config(data, folds, truth):
    """Gap 3: 3 configs x 100 rows gave 100 meta rows against 300 targets (sklearn error)."""
    depth_spec = boost_tree(trees=20, tree_depth=tune(), learn_rate=0.1).set_mode("regression")
    res = tune_grid(
        workflow().add_formula(FORMULA).add_model(depth_spec),
        resamples=folds,
        grid=pd.DataFrame({"tree_depth": [2, 3, 4]}),
        control={"save_pred": True},
    )
    preds = res.collect_predictions()
    preds["actual"] = np.tile(truth.to_numpy(), 3)
    blended = stacks().add_candidates(preds, name="depth").blend_predictions()
    weights = blended.get_model_weights()
    assert set(weights["model"]) == {
        "depth_config_001",
        "depth_config_002",
        "depth_config_003",
        "(Intercept)",
    }


def test_multi_config_target_comes_from_the_first_config_rows(truth):
    """Gap 3: the fallback target column (no 'actual') is sliced per config too."""
    rng = np.random.default_rng(0)
    y = truth.to_numpy()
    frames = []
    for cfg in ("config_001", "config_002"):
        frames.append(
            pd.DataFrame({".pred": y + rng.normal(0, 1, len(y)), ".config": cfg, "outcome": y})
        )
    st = stacks().add_candidates(pd.concat(frames, ignore_index=True), name="m")
    meta_x, meta_y, names = st._prepare_meta_features()
    assert len(meta_x) == len(meta_y) == len(y)
    np.testing.assert_allclose(meta_y.to_numpy(), y)


# --- gap 5: pred_int without calibrate() uses in-sample residuals ----------------------------


def test_uncalibrated_pred_int_warns_about_in_sample_residuals(data):
    """Gap 5: nominal 90% bands built from training residuals under-cover; say so."""
    train, test = data
    members = {
        "lin": workflow().add_formula(FORMULA).add_model(linear_reg()).fit(train),
        "gbm": workflow()
        .add_formula(FORMULA)
        .add_model(boost_tree(trees=60, tree_depth=3).set_mode("regression"))
        .fit(train),
    }
    ens = SimpleEnsemble(models=members)
    with pytest.warns(UserWarning, match="in-sample"):
        ens.predict(test, type="pred_int", alpha=0.1)
    ens = ens.calibrate(test)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ens.predict(test, type="pred_int", alpha=0.1)


# --- gap 18: median ensemble reports 1/n weights ----------------------------------------------


def test_median_weight_table_is_documented_as_placeholder():
    """Gap 18: the 1/n weights of type='median' are never read by the combination rule."""
    doc = SimpleEnsemble.get_model_weights.__doc__
    assert "median" in doc and "not used" in doc


# --- gap 20: blend_predictions(metric=) was never read ----------------------------------------


def test_blend_predictions_metric_argument_warns(folds, truth):
    """Gap 20: the ElasticNet fit is the same whatever metric is passed."""
    p = _oof(linear_reg(), folds)
    p["actual"] = truth.to_numpy()
    with pytest.warns(UserWarning, match="metric"):
        stacks().add_candidates(p, name="lin").blend_predictions(metric="mae")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stacks().add_candidates(p, name="lin").blend_predictions()


# --- gap 21: split-conformal quantile is one order statistic too high -------------------------


def test_conformal_quantile_is_the_kth_smallest_residual():
    """Gap 21: n=52, alpha=0.1 -> k=ceil(53*0.9)=48, the 48th smallest, not the 49th."""
    residuals = np.arange(1, 53, dtype=float)
    assert _conformal_abs_quantile(residuals, 0.1) == 48.0
    assert _conformal_abs_quantile(residuals, 0.05) == 51.0
    # order of the input does not matter, and the sign is ignored
    shuffled = np.random.default_rng(0).permutation(residuals) * np.where(np.arange(52) % 2, -1, 1)
    assert _conformal_abs_quantile(shuffled, 0.1) == 48.0


def test_conformal_quantile_warns_when_the_guarantee_cannot_hold():
    """Gap 21: for alpha < 1/(n+1) the exact split-conformal interval is infinite."""
    residuals = np.arange(1, 53, dtype=float)
    with pytest.warns(UserWarning, match="calibration"):
        q = _conformal_abs_quantile(residuals, 0.01)
    assert q == 52.0
