"""Review-428 regression: PFI ``feature_level='original'`` raw re-bake must
align the permuted bake with the baseline rows, not only compare row counts.

``step_arrange("x2")`` re-sorts rows by ``x2`` at bake time, so permuting
``x2`` reorders the baked rows while the count stays equal. Before the fix the
re-baked matrix was scored against the baseline-ordered outcome, which made a
weak predictor look as important as the strong one.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import recipe
from py_sensitivity.engines.pfi import _align_rebaked
from py_sensitivity.exceptions import SensitivityError
from py_workflows import workflow


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    d["y"] = 3.0 * d.x1 + 0.5 * d.x2 + rng.normal(size=n) * 0.1
    return d


def test_pfi_rebake_realigns_rows_reordered_by_permuted_column():
    d = _data()
    rec = recipe(d, "y ~ x1 + x2").step_arrange("x2")
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit.sensitivity(method="pfi", data=d, target="y", random_state=0)
    imp = res.scores.set_index("feature")["importance"]
    # Exact R^2 drop of permuting a predictor with coef b is about
    # 2 * b^2 * var(x) / var(y): ~1.95 for x1 and ~0.05 for x2.
    assert imp["x1"] > 1.5
    assert imp["x2"] < 0.2
    assert imp["x1"] > 10 * imp["x2"]


def _mask(labels):
    return pd.Series(True, index=pd.Index(labels))


def test_align_rebaked_reorders_by_label():
    X = pd.DataFrame({"a": [10.0, 20.0, 30.0]})
    y_base = np.array([1.0, 2.0, 3.0])
    # Permuted bake came back in label order [2, 0, 1].
    X_perm = pd.DataFrame({"a": [30.0, 10.0, 20.0]})
    y_perm = np.array([3.0, 1.0, 2.0])
    out = _align_rebaked(X_perm, y_perm, _mask([2, 0, 1]), y_base, _mask([0, 1, 2]), "a")
    assert out["a"].tolist() == X["a"].tolist()


def test_align_rebaked_raises_on_different_row_set():
    X_perm = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    with pytest.raises(SensitivityError, match="different set of rows"):
        _align_rebaked(
            X_perm, None, _mask([0, 1, 5]), np.array([1.0, 2.0, 3.0]), _mask([0, 1, 2]), "a"
        )


def test_align_rebaked_raises_on_reset_index_reorder():
    # Labels match (both reset to 0..n-1) but the outcome shows the rows moved.
    X_perm = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    with pytest.raises(SensitivityError, match="reordered or replaced rows"):
        _align_rebaked(
            X_perm,
            np.array([3.0, 1.0, 2.0]),
            _mask([0, 1, 2]),
            np.array([1.0, 2.0, 3.0]),
            _mask([0, 1, 2]),
            "a",
        )


def test_align_rebaked_raises_on_row_count_change():
    X_perm = pd.DataFrame({"a": [1.0, 2.0]})
    with pytest.raises(SensitivityError, match="row count"):
        _align_rebaked(
            X_perm, None, _mask([0, 1]), np.array([1.0, 2.0, 3.0]), _mask([0, 1, 2]), "a"
        )


def test_pfi_rebake_accepts_duplicated_index():
    # A caller frame with a duplicated index (e.g. two stacked panels) must not
    # be refused by the label-based realignment of the default
    # feature_level='original' path.
    d = _data()
    d.index = list(range(len(d) // 2)) * 2
    rec = recipe(d, "y ~ x1 + x2").step_normalize(["x1", "x2"])
    fit = workflow().add_recipe(rec).add_model(linear_reg()).fit(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fit.sensitivity(method="pfi", data=d, target="y", random_state=0)
    imp = res.scores.set_index("feature")["importance"]
    assert imp["x1"] > 1.5
    assert imp["x2"] < 0.2
