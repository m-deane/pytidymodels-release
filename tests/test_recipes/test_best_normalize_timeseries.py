"""StepBestNormalize scores transforms on time-series folds by default."""

import warnings

import numpy as np
import pandas as pd
import pytest

import py_recipes.steps.best_normalize as bn
from py_recipes import recipe
from py_recipes.steps.best_normalize import StepBestNormalize


def _increasing(n=60, seed=0):
    """Values that rise with time, so a value tells you where it sits in the series."""
    rng = np.random.default_rng(seed)
    x = np.sort(np.exp(rng.normal(1.0, 0.6, n))) + np.arange(n) * 0.01
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="W"), "x": x})


def _record_folds(monkeypatch):
    """Wrap the real fit/apply helpers and pair each fold's train fit with its test apply."""
    pairs = []
    real_fit, real_apply = bn._fit_transform, bn._apply_transform
    last_train = {}

    def fit_spy(x, *args, **kwargs):
        last_train["x"] = np.asarray(x)
        return real_fit(x, *args, **kwargs)

    def apply_spy(x, params):
        if "x" in last_train:
            pairs.append((last_train.pop("x"), np.asarray(x)))
        return real_apply(x, params)

    monkeypatch.setattr(bn, "_fit_transform", fit_spy)
    monkeypatch.setattr(bn, "_apply_transform", apply_spy)
    return pairs


def test_default_cv_type_is_timeseries():
    assert StepBestNormalize().cv_type == "timeseries"


def test_default_prep_does_not_warn_about_shuffled_folds():
    data = _increasing()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        StepBestNormalize(columns=["x"], transforms=["log1p", "identity"]).prep(data)


@pytest.mark.parametrize("cv_type", ["timeseries", "blocked"])
def test_timeseries_folds_never_train_on_later_rows(monkeypatch, cv_type):
    """Each fold's transform is fitted only on rows before its test rows."""
    data = _increasing()
    pairs = _record_folds(monkeypatch)
    StepBestNormalize(columns=["x"], transforms=["log1p", "identity"], cv_type=cv_type).prep(data)
    fold_pairs = [(tr, te) for tr, te in pairs if len(tr) < len(data) and len(te) < len(data)]
    assert fold_pairs, "no CV folds were scored"
    for train, test in fold_pairs:
        assert train.max() < test.min()


def test_kfold_still_available_and_warns():
    data = _increasing()
    with pytest.warns(UserWarning, match="shuffled K-fold"):
        StepBestNormalize(columns=["x"], transforms=["log1p", "identity"], cv_type="kfold").prep(
            data
        )


def test_date_col_sorts_rows_before_splitting(monkeypatch):
    data = _increasing()
    shuffled = data.sample(frac=1.0, random_state=3).reset_index(drop=True)
    pairs = _record_folds(monkeypatch)
    StepBestNormalize(columns=["x"], transforms=["log1p", "identity"], date_col="date").prep(
        shuffled
    )
    fold_pairs = [(tr, te) for tr, te in pairs if len(tr) < len(data) and len(te) < len(data)]
    assert fold_pairs
    for train, test in fold_pairs:
        assert train.max() < test.min()


def test_date_col_gives_the_same_choice_as_presorted_rows():
    data = _increasing()
    shuffled = data.sample(frac=1.0, random_state=3).reset_index(drop=True)
    a = StepBestNormalize(columns=["x"], transforms=["log1p", "sqrt", "identity"]).prep(data)
    b = StepBestNormalize(
        columns=["x"], transforms=["log1p", "sqrt", "identity"], date_col="date"
    ).prep(shuffled)
    assert a._best_fits["x"]["transform"] == b._best_fits["x"]["transform"]


def test_date_col_is_not_transformed():
    data = _increasing()
    step = StepBestNormalize(date_col="date").prep(data)
    assert "date" not in step._resolved_columns


def test_missing_date_col_raises():
    with pytest.raises(ValueError, match="date_col"):
        StepBestNormalize(columns=["x"], date_col="when").prep(_increasing())


def test_recipe_method_accepts_date_col():
    data = _increasing()
    prepped = (
        recipe(data.assign(y=np.arange(len(data))), "y ~ x")
        .step_best_normalize(columns=["x"], date_col="date")
        .prep(data.assign(y=np.arange(len(data))))
    )
    assert prepped.prepared_steps[-1].date_col == "date"


def test_date_col_keeps_the_outcome_out_of_the_default_columns():
    # sort_values returns a new frame without the _recipe_outcome attribute; the
    # step must still exclude the outcome when columns are left to the default.
    data = _increasing().assign(y=np.linspace(1.0, 5.0, 60))
    data._recipe_outcome = "y"
    step = StepBestNormalize(date_col="date").prep(data)
    assert "y" not in step._resolved_columns
    assert step._resolved_columns == ["x"]
