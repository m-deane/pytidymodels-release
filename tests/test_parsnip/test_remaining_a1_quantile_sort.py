"""Quantile de-crossing for boost_tree must sort rows, not take a cumulative max."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree

QUANTILES = [0.1, 0.5, 0.9, 0.95]


class _FixedPredictor:
    """Stands in for one fitted per-quantile booster with known raw output."""

    def __init__(self, values):
        self._values = np.asarray(values, dtype=float)

    def predict(self, X):
        return self._values[: len(X)]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 2.0 * df["x1"] - df["x2"] + rng.normal(scale=0.5, size=n)
    return df


def _fit(engine, data):
    pytest.importorskip(engine)
    spec = boost_tree(trees=10, quantiles=QUANTILES, engine=engine)
    return spec.fit(data.iloc[:90], "y ~ x1 + x2")


# Raw per-quantile outputs for 4 rows; columns follow QUANTILES order.
RAW = np.array(
    [
        [1.0, 2.0, 9.0, 3.0],  # cummax -> 1,2,9,9 ; sort -> 1,2,3,9
        [5.0, 4.0, 3.0, 2.0],  # fully reversed
        [1.0, 2.0, 3.0, 4.0],  # already monotone
        [2.0, 9.0, 1.0, 5.0],
    ]
)


@pytest.mark.parametrize("engine", ["xgboost", "lightgbm"])
def test_crossing_predictions_are_sorted_not_cummaxed(engine, data):
    fit = _fit(engine, data)
    fit.fit_data["quantile_models"] = {
        q: _FixedPredictor(RAW[:, i]) for i, q in enumerate(QUANTILES)
    }
    preds = fit.predict(data.iloc[90:94])

    cols = [".pred_q10", ".pred_q50", ".pred_q90", ".pred_q95"]
    out = preds[cols].to_numpy()

    # monotone non-decreasing along the quantile axis
    assert np.all(np.diff(out, axis=1) >= 0)
    # each row keeps exactly its original values (a permutation, no values lost)
    np.testing.assert_allclose(np.sort(RAW, axis=1), np.sort(out, axis=1))
    np.testing.assert_allclose(out, np.sort(RAW, axis=1))

    # cummax would give q90 == 9 on row 0; sorting gives 3 (not biased upward)
    cummax = np.maximum.accumulate(RAW, axis=1)
    assert cummax[0, 2] == 9.0
    assert out[0, 2] == 3.0
    assert out[:, 2].sum() < cummax[:, 2].sum()

    assert preds[".pred_lower"].tolist() == out[:, 0].tolist()
    assert preds[".pred_upper"].tolist() == out[:, -1].tolist()


@pytest.mark.parametrize("engine", ["xgboost", "lightgbm"])
def test_real_fit_quantiles_monotone(engine, data):
    fit = _fit(engine, data)
    preds = fit.predict(data.iloc[90:])
    out = preds[[".pred_q10", ".pred_q50", ".pred_q90", ".pred_q95"]].to_numpy()
    assert np.all(np.diff(out, axis=1) >= 0)
