"""Wave 3 ultrareview regressions: CV params, CatBoost no-ops, fit type guards."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg


def test_modelspec_fit_rejects_swapped_positional_args():
    """FIT-OPAQUE: formula-first positional call must raise TypeError."""
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0], "x": [0.1, 0.2, 0.3]})
    with pytest.raises(TypeError, match="expected data as a pandas DataFrame"):
        linear_reg().fit("y ~ x", df)


def test_catboost_does_not_store_unsupported_args():
    """CAT-NOOP: CatBoost factory must not keep reg_alpha / loss_reduction."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        spec = boost_tree(
            engine="catboost",
            trees=10,
            reg_alpha=5.0,
            loss_reduction=1.0,
        )
    msgs = " ".join(str(w.message) for w in caught)
    assert "reg_alpha" in msgs
    assert "loss_reduction" in msgs
    assert "reg_alpha" not in spec.args
    assert "loss_reduction" not in spec.args


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("catboost") is None,
    reason="catboost not installed",
)
def test_catboost_predictions_ignore_unsupported_knobs():
    """CAT-NOOP: unsupported knobs must not change CatBoost predictions."""
    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {
            "y": np.arange(40.0),
            "x1": np.arange(40.0),
            "x2": rng.normal(size=40),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f1 = boost_tree(engine="catboost", trees=20, reg_alpha=0, loss_reduction=0).fit(
            data, "y ~ x1 + x2"
        )
        f2 = boost_tree(engine="catboost", trees=20, reg_alpha=100, loss_reduction=50).fit(
            data, "y ~ x1 + x2"
        )
    p1 = f1.predict(data)[".pred"].to_numpy()
    p2 = f2.predict(data)[".pred"].to_numpy()
    assert np.allclose(p1, p2)
