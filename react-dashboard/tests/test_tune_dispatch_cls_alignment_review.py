"""Truth/prediction alignment in the tuning dispatch (review L5, PR #466).

The test-metric and test-output code in ``services.executor.tune_dispatch``
used to align truth to predictions with ``iloc[-len(preds):]``, which assumes
any dropped rows sit at the start. A recipe ``step_naomit`` on a predictor with
interior NaNs drops rows in the middle, so the tail slice paired each
prediction with the wrong label. ``align_truth_to_preds`` aligns by index label
when that is unambiguous and keeps the tail slice only as a fallback.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from services.executor.classification import accuracy_rows, predict_test  # noqa: E402
from services.executor.tune_dispatch import align_truth_to_preds  # noqa: E402


def _classification_fit_with_interior_drop():
    from py_parsnip import logistic_reg
    from py_recipes import recipe
    from py_workflows import workflow

    rng = np.random.default_rng(0)
    n = 300
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = np.where(x1 + 0.3 * rng.normal(size=n) > 0, "a", "b")
    df = pd.DataFrame({"x1": x1, "x2": x2, "y": pd.Categorical(y)})
    train, test = df.iloc[:200].copy(), df.iloc[200:].copy()
    test.loc[test.index[10:20], "x1"] = np.nan  # interior rows, not leading
    rec = recipe(train, "y ~ x1 + x2").step_naomit()
    wf = workflow().add_recipe(rec).add_model(logistic_reg().set_mode("classification"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = wf.fit(train)
        preds = predict_test(fit, test)
    return test, preds


def test_interior_naomit_accuracy_uses_index_alignment():
    test, preds = _classification_fit_with_interior_drop()
    assert len(preds) == len(test) - 10
    # The rows step_naomit removed are the interior ones, and predictions keep
    # the surviving rows' original labels.
    assert not preds.index.isin(test.index[10:20]).any()

    truth = align_truth_to_preds(test["y"], preds)
    assert list(truth.index) == list(preds.index)

    expected = float(
        (test["y"].loc[preds.index].astype(str).values == preds[".pred"].astype(str).values).mean()
    )
    rows = accuracy_rows(truth, preds[".pred"], "wf")
    assert rows and rows[0]["value"] == pytest.approx(expected)

    # The old tail slice gives a different (wrong) number on this data.
    tail = float(
        (
            test["y"].iloc[-len(preds) :].astype(str).values == preds[".pred"].astype(str).values
        ).mean()
    )
    assert tail != pytest.approx(expected)


def test_equal_length_is_unchanged():
    truth = pd.Series([1, 2, 3], index=[10, 11, 12])
    preds = pd.DataFrame({".pred": [1, 2, 3]})  # different index, same length
    out = align_truth_to_preds(truth, preds)
    assert out is truth


def test_tail_fallback_for_datetime_index():
    truth = pd.Series(np.arange(10.0))
    preds = pd.DataFrame(
        {".pred": np.arange(7.0)}, index=pd.date_range("2024-01-01", periods=7, freq="D")
    )
    out = align_truth_to_preds(truth, preds)
    assert list(out.values) == list(np.arange(3.0, 10.0))


def test_trailing_naomit_range_index_uses_labels():
    # Real run: step_naomit drops the LAST test rows. predict() keeps the
    # surviving labels, which pandas stores as RangeIndex(len(preds)); those are
    # real labels, so tail alignment (the earlier fallback) would shift every
    # row by the number dropped.
    from py_parsnip import linear_reg
    from py_recipes import recipe
    from py_workflows import workflow

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=100), "z": rng.normal(size=100)})
    df["y"] = 3 * df["x"]
    train = df.iloc[:80].reset_index(drop=True)
    test = df.iloc[80:].reset_index(drop=True)
    test.loc[[18, 19], "x"] = np.nan
    fit = (
        workflow()
        .add_recipe(recipe(train, "y ~ x + z").step_naomit())
        .add_model(linear_reg())
        .fit(train)
    )
    preds = fit.predict(test)
    assert isinstance(preds.index, pd.RangeIndex) and len(preds) == 18
    truth = align_truth_to_preds(test["y"], preds)
    np.testing.assert_allclose(truth.values, preds[".pred"].values, atol=1e-8)
    tail = test["y"].iloc[-len(preds) :].values
    assert np.abs(tail - preds[".pred"].values).max() > 1.0


def test_tail_fallback_when_labels_not_in_truth():
    truth = pd.Series(np.arange(10.0), index=range(100, 110))
    preds = pd.DataFrame({".pred": np.arange(7.0)})  # labels 0..6 not in truth
    out = align_truth_to_preds(truth, preds)
    assert list(out.values) == list(np.arange(3.0, 10.0))


def test_leading_drop_with_preserved_labels_matches_tail():
    truth = pd.Series(np.arange(10.0), index=range(100, 110))
    preds = pd.DataFrame({".pred": np.zeros(7)}, index=range(103, 110))
    out = align_truth_to_preds(truth, preds)
    assert list(out.values) == list(truth.iloc[-7:].values)
