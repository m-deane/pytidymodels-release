"""Review 428 regressions for py_stacks.

M1: BlendedStack intervals used the meta-learner's in-sample residuals on the
same OOF rows it was fitted on, so flexible meta-learners under-covered
(rand_forest: 0.76 at nominal 0.90). The default residuals are now cross-fitted
over contiguous blocks of the OOF rows; calibrate() still takes precedence.

Lows: (a) grid search defaulted to shuffled v-fold; (b) the grid assumed the
metric is lower-is-better; (c) the parsnip meta-learner adapter mapped columns
by position when names differed.

All fits are real, on seeded synthetic data.
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import decision_tree, linear_reg, rand_forest
from py_stacks import stacks
from py_stacks.stacks import (
    _META_CROSSFIT_FOLDS,
    _ParsnipMetaLearner,
    _conformal_abs_quantile,
    _contiguous_folds,
    _meta_resample_splits,
)
from py_workflows import workflow

warnings.filterwarnings("ignore", message="No frequency information")


def _build_stack(train, n_folds=5):
    specs = {
        "lin": linear_reg(),
        "tree": decision_tree(tree_depth=3).set_mode("regression"),
    }
    folds = np.array_split(np.arange(len(train)), n_folds)
    st = stacks()
    for name, spec in specs.items():
        rows = []
        for k, idx in enumerate(folds):
            tr = train.drop(index=idx)
            f = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(tr)
            p = f.predict(train.iloc[idx])[".pred"].values
            rows.append(pd.DataFrame({".pred": p, "actual": train["y"].values[idx], ".fold": k}))
        full = workflow().add_formula("y ~ x1 + x2").add_model(spec).fit(train)
        st.add_candidates(pd.concat(rows, ignore_index=True), name=name, fitted_models={name: full})
    return st


@pytest.fixture(scope="module")
def coverage_data():
    rng = np.random.default_rng(1)
    n = 1400
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2 * x1 + np.sin(3 * x2) + rng.normal(scale=0.6, size=n)
    d = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    train = d.iloc[:400].reset_index(drop=True)
    test = d.iloc[400:].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = _build_stack(train)
    return st, train, test


@pytest.fixture(scope="module")
def small_data():
    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2 * x1 + np.sin(3 * x2) + rng.normal(scale=0.3, size=n)
    d = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    train = d.iloc[:100].reset_index(drop=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = _build_stack(train)
    return st, train


# ---------------------------------------------------------------------------
# M1: held-out coverage of the default (uncalibrated) interval
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "meta",
    [linear_reg(), rand_forest(trees=200).set_mode("regression")],
    ids=["linear_reg", "rand_forest"],
)
def test_m1_heldout_coverage_near_nominal(coverage_data, meta):
    st, _, test = coverage_data
    bl = st.blend_predictions(meta_learner=meta)
    out = bl.predict(test, type="pred_int", alpha=0.1)
    y = test["y"].to_numpy()
    cov = np.mean((y >= out[".pred_lower"]) & (y <= out[".pred_upper"]))
    # 1000 test rows: binomial SE at 0.9 is ~0.0095. Before the fix the
    # rand_forest meta-learner covered 0.760.
    assert 0.86 <= cov <= 0.95, cov


def test_m1_forecast_and_predict_share_crossfit_band(coverage_data):
    st, _, test = coverage_data
    bl = st.blend_predictions(meta_learner=rand_forest(trees=100).set_mode("regression"))
    q = _conformal_abs_quantile(bl.get_calibration_residuals(), 0.1)
    out = bl.predict(test, type="pred_int", alpha=0.1)
    np.testing.assert_allclose(out[".pred_upper"] - out[".pred"], q)
    # The in-sample meta residuals are much tighter than the cross-fitted ones.
    q_in = _conformal_abs_quantile(bl._meta_residuals(cross_fit=False), 0.1)
    assert q > q_in * 1.1


def test_m1_crossfit_residuals_match_manual_contiguous_crossfit(small_data):
    st, _ = small_data
    bl = st.blend_predictions(meta_learner=linear_reg())
    meta_X, meta_y, _ = st._prepare_meta_features()
    meta_X = meta_X[bl.meta_columns]
    y = np.asarray(meta_y, dtype=float)
    expected = np.empty(len(y))
    n = len(y)
    for k, te in enumerate(np.array_split(np.arange(n), _META_CROSSFIT_FOLDS)):
        tr = np.setdiff1d(np.arange(n), te)
        learner = _ParsnipMetaLearner(linear_reg()).fit(meta_X.iloc[tr], y[tr])
        expected[te] = y[te] - learner.predict(meta_X.iloc[te])
    np.testing.assert_allclose(bl.get_calibration_residuals(), expected)
    in_sample = y - bl.meta_learner.predict(meta_X)
    assert not np.allclose(expected, in_sample)


def test_m1_default_elasticnet_is_crossfitted(small_data):
    from sklearn.base import clone

    st, _ = small_data
    bl = st.blend_predictions()
    meta_X, meta_y, _ = st._prepare_meta_features()
    meta_X = meta_X[bl.meta_columns]
    y = np.asarray(meta_y, dtype=float)
    expected = np.empty(len(y))
    for tr, te in _contiguous_folds(len(y), _META_CROSSFIT_FOLDS):
        m = clone(bl.meta_learner).fit(meta_X.iloc[tr], y[tr])
        expected[te] = y[te] - m.predict(meta_X.iloc[te])
    np.testing.assert_allclose(bl._meta_residuals(), expected)


def test_m1_calibrate_takes_precedence(coverage_data):
    st, _, test = coverage_data
    cal_rows = test.iloc[:300].reset_index(drop=True)
    bl = st.blend_predictions(meta_learner=linear_reg()).calibrate(cal_rows, outcome="y")
    expected = cal_rows["y"].to_numpy() - bl.predict(cal_rows)[".pred"].to_numpy()
    np.testing.assert_allclose(bl.get_calibration_residuals(), expected)
    q = _conformal_abs_quantile(expected, 0.1)
    out = bl.predict(test.iloc[300:], type="pred_int", alpha=0.1)
    np.testing.assert_allclose(out[".pred_upper"] - out[".pred"], q)
    # refit() carries the calibration residuals over.
    np.testing.assert_allclose(bl.refit(cal_rows).get_calibration_residuals(), expected)


# ---------------------------------------------------------------------------
# Low (a): grid search default resampling is contiguous blocks, not shuffled
# ---------------------------------------------------------------------------
def test_low_a_default_resamples_is_blocked():
    sig = inspect.signature(type(stacks()).blend_predictions)
    assert sig.parameters["resamples"].default == "blocked"
    splits = _meta_resample_splits(20, "blocked", 4, seed=0)
    for tr, te in splits:
        assert np.array_equal(te, np.arange(te[0], te[-1] + 1))  # contiguous
        assert set(tr) | set(te) == set(range(20)) and not set(tr) & set(te)


def test_low_a_default_grid_uses_contiguous_blocks(small_data):
    st, _ = small_data
    grid = {"penalty": [0.0001, 0.5]}
    default = st.blend_predictions(meta_learner=linear_reg(), grid=grid, v=4)
    blocks = [(tr, te) for tr, te in _contiguous_folds(100, 4)]
    explicit = st.blend_predictions(meta_learner=linear_reg(), grid=grid, resamples=blocks)
    np.testing.assert_allclose(
        default.tuning_results["mean"].to_numpy(), explicit.tuning_results["mean"].to_numpy()
    )
    shuffled = st.blend_predictions(meta_learner=linear_reg(), grid=grid, resamples="vfold", v=4)
    assert not np.allclose(
        default.tuning_results["mean"].to_numpy(), shuffled.tuning_results["mean"].to_numpy()
    )


# ---------------------------------------------------------------------------
# Low (b): metric direction is resolved, not assumed lower-is-better
# ---------------------------------------------------------------------------
def test_low_b_r_squared_is_maximised(small_data):
    from py_yardstick import r_squared

    st, _ = small_data
    grid = {"penalty": [0.0001, 5.0], "mixture": [1.0]}
    bl = st.blend_predictions(meta_learner=linear_reg(), grid=grid, metric=r_squared)
    tr = bl.tuning_results
    assert tr.attrs["direction"] == "maximize"
    # The heavy lasso shrinks every weight to ~0 and has the lower R^2.
    assert (
        tr.loc[tr["penalty"] == 0.0001, "mean"].item() > tr.loc[tr["penalty"] == 5.0, "mean"].item()
    )
    assert bl.best_params["penalty"] == pytest.approx(0.0001)


def test_low_b_direction_attribute_is_honoured(small_data):
    st, _ = small_data

    def neg_mse(truth, estimate):
        return -float(np.mean((np.asarray(truth) - np.asarray(estimate)) ** 2))

    neg_mse.direction = "maximize"
    grid = {"penalty": [0.0001, 5.0], "mixture": [1.0]}
    bl = st.blend_predictions(meta_learner=linear_reg(), grid=grid, metric=neg_mse)
    assert bl.best_params["penalty"] == pytest.approx(0.0001)

    neg_mse.direction = "sideways"
    with pytest.raises(ValueError, match="direction"):
        st.blend_predictions(meta_learner=linear_reg(), grid=grid, metric=neg_mse)


def test_low_b_target_valued_metric_raises(small_data):
    from py_yardstick import bias

    st, _ = small_data
    with pytest.raises(ValueError, match="cannot rank"):
        st.blend_predictions(meta_learner=linear_reg(), grid={"penalty": [0.01, 1.0]}, metric=bias)


# ---------------------------------------------------------------------------
# Low (c): adapter refuses positional column mapping
# ---------------------------------------------------------------------------
def test_low_c_adapter_requires_name_match(small_data):
    st, _ = small_data
    bl = st.blend_predictions(meta_learner=linear_reg())
    meta_X, _, _ = st._prepare_meta_features()
    learner = bl.meta_learner
    # Reordered columns with the right names are realigned by name.
    np.testing.assert_allclose(
        learner.predict(meta_X[meta_X.columns[::-1]]), learner.predict(meta_X)
    )
    renamed = meta_X.copy()
    renamed.columns = ["a", "b"]
    with pytest.raises(ValueError, match="matched by name"):
        learner.predict(renamed)
    with pytest.raises(ValueError, match="matched by name"):
        learner.predict(meta_X.to_numpy())


def test_m1_crossfit_cache_invalidated_when_meta_learner_replaced(small_data):
    """Replacing ``meta_learner`` must not reuse residuals cross-fitted for the
    previous learner (the cache was keyed on the meta data only)."""
    st, _ = small_data
    bl = st.blend_predictions(meta_learner=rand_forest(trees=50).set_mode("regression"))
    first = bl.get_calibration_residuals().copy()
    other = st.blend_predictions(meta_learner=linear_reg())
    bl.meta_learner = other.meta_learner
    np.testing.assert_allclose(bl.get_calibration_residuals(), other.get_calibration_residuals())
    assert not np.allclose(bl.get_calibration_residuals(), first)
    # A second call reuses the cache for the (now current) learner.
    np.testing.assert_allclose(bl._meta_residuals(), other._meta_residuals())
