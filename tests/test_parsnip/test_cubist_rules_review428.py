"""Review-428: cubist_rules(neighbors>0) in-sample fit stats are optimistic.

Each training row is its own nearest neighbour, so train ``fitted`` values
beat held-out accuracy. The numbers match R Cubist and are not changed; fit
must warn and flag ``fit_data["in_sample_optimistic"]``.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cubist")

import py_parsnip.engines.cubist_rules_engine  # noqa: F401,E402
from py_parsnip.models.cubist_rules import cubist_rules  # noqa: E402


def _data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-2, 2, n)
    x2 = rng.normal(size=n)
    y = np.where(x1 > 0, 3.0 * x1, -x1) + 0.5 * x2 + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def test_neighbors_warns_and_flags_optimistic_in_sample():
    d = _data()
    train, test = d.iloc[:200], d.iloc[200:]
    with pytest.warns(UserWarning, match="optimistic"):
        fit = cubist_rules(neighbors=5).fit(train, "y ~ x1 + x2")
    assert fit.fit_data["in_sample_optimistic"] is True
    train_rmse = _rmse(fit.fit_data["y_train"], fit.fit_data["fitted"])
    test_rmse = _rmse(test["y"], fit.predict(test)[".pred"])
    # The caveat is real: in-sample error is well below held-out error.
    assert train_rmse < test_rmse


def test_no_neighbors_no_warning():
    d = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fit = cubist_rules(neighbors=0).fit(d, "y ~ x1 + x2")
    assert fit.fit_data["in_sample_optimistic"] is False
