"""fit_nested skips the pooled recipe when no group will use it, and splits once."""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_recipes import Recipe
from py_workflows import Workflow, workflow


def _panel(rows_per_group, n_groups=4, seed=0, with_nan_group=False):
    rng = np.random.default_rng(seed)
    frames = []
    labels = [f"g{i}" for i in range(n_groups)]
    if with_nan_group:
        labels[-1] = np.nan
    for label in labels:
        n = rows_per_group
        x = rng.normal(size=n)
        frames.append(
            pd.DataFrame(
                {
                    "group": label,
                    "x": x,
                    "y": x * 2.0 + rng.normal(scale=0.1, size=n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _prep_lengths(monkeypatch):
    lengths = []
    real = Recipe.prep

    def wrapped(self, data, training=True, fold_context=None):
        lengths.append(len(data))
        return real(self, data, training=training, fold_context=fold_context)

    monkeypatch.setattr(Recipe, "prep", wrapped)
    return lengths


def test_fit_nested_defaults_unchanged():
    params = inspect.signature(Workflow.fit_nested).parameters
    assert params["per_group_prep"].default is True
    assert params["allow_pooled_fallback"].default is False
    assert params["min_group_size"].default == 30


def test_default_path_does_not_prep_the_full_panel(monkeypatch):
    df = _panel(40, n_groups=4)
    lengths = _prep_lengths(monkeypatch)
    wf = workflow().add_recipe(Recipe().step_normalize()).add_model(linear_reg())
    fitted = wf.fit_nested(df, group_col="group", per_group_prep=True, n_jobs=1)
    assert len(fitted.group_fits) == 4
    assert lengths
    assert max(lengths) == 40
    assert sum(1 for n in lengths if n == len(df)) == 0


def test_shared_prep_still_preps_once_on_the_full_panel(monkeypatch):
    df = _panel(40, n_groups=4)
    lengths = _prep_lengths(monkeypatch)
    wf = workflow().add_recipe(Recipe().step_normalize()).add_model(linear_reg())
    fitted = wf.fit_nested(df, group_col="group", per_group_prep=False, n_jobs=1)
    assert len(fitted.group_fits) == 4
    assert lengths == [len(df)]


def test_pooled_fallback_still_preps_the_full_panel(monkeypatch):
    df = _panel(40, n_groups=3)
    tiny = df.iloc[:10].copy()
    tiny["group"] = "tiny"
    df = pd.concat([df, tiny], ignore_index=True)
    lengths = _prep_lengths(monkeypatch)
    wf = workflow().add_recipe(Recipe().step_normalize()).add_model(linear_reg())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = wf.fit_nested(
            df,
            group_col="group",
            per_group_prep=True,
            min_group_size=30,
            allow_pooled_fallback=True,
            n_jobs=1,
        )
    assert "tiny" in fitted.group_fits
    assert len(df) in lengths
    assert any("pooled" in str(w.message).lower() for w in caught)


def test_all_short_groups_prep_themselves(monkeypatch):
    df = _panel(12, n_groups=3)
    lengths = _prep_lengths(monkeypatch)
    wf = workflow().add_recipe(Recipe().step_normalize()).add_model(linear_reg())
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        fitted = wf.fit_nested(
            df, group_col="group", per_group_prep=True, min_group_size=30, n_jobs=1
        )
    assert len(fitted.group_fits) == 3
    assert lengths
    assert max(lengths) == 12


def test_failed_group_prep_still_falls_back_to_pooled_recipe():
    df = _panel(40, n_groups=3)
    wf = workflow().add_recipe(Recipe().step_normalize()).add_model(linear_reg())
    real = wf.preprocessor.prep

    def boom(data, training=True, fold_context=None):
        if len(data) < 50:
            raise RuntimeError("group prep failed")
        return real(data, training=training, fold_context=fold_context)

    wf.preprocessor.prep = boom
    with pytest.warns(UserWarning, match="Falling back to global recipe"):
        fitted = wf.fit_nested(df, group_col="group", per_group_prep=True, n_jobs=1)
    assert len(fitted.group_fits) == 3


def test_group_frames_match_boolean_masks_including_missing_label():
    df = _panel(15, n_groups=3, with_nan_group=True)
    groups = df["group"].unique()
    split = Workflow._group_frames(df, "group", groups)
    assert len(split) == 3
    for key, frame in split:
        if pd.isna(key):
            expected = df[df["group"].isna()]
        else:
            expected = df[df["group"] == key]
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), expected.reset_index(drop=True))


def test_per_group_predictions_match_a_group_only_recipe():
    df = _panel(50, n_groups=3, seed=4)
    wf = workflow().add_recipe(Recipe().step_normalize()).add_model(linear_reg())
    nested = wf.fit_nested(df, group_col="group", per_group_prep=True, n_jobs=1)
    for group, group_fit in nested.group_fits.items():
        alone = df[df["group"] == group].drop(columns=["group"])
        reference = (
            workflow().add_recipe(Recipe().step_normalize()).add_model(linear_reg()).fit(alone)
        )
        got = group_fit.predict(alone)[".pred"].to_numpy()
        expected = reference.predict(alone)[".pred"].to_numpy()
        np.testing.assert_allclose(got, expected, rtol=0, atol=1e-8)


@pytest.mark.parametrize(
    "labels",
    [
        np.array(["b", "a", "c"]),
        np.array([3, 1, 2]),
        np.array([1.0, np.nan, 2.0]),
        np.array(["a", None, "b"], dtype=object),
        pd.Categorical(["x", "y", "x"], categories=["y", "x", "unused"]),
        pd.date_range("2020-01-01", periods=3).values,
    ],
    ids=["str", "int", "float_nan", "object_none", "categorical", "datetime"],
)
def test_group_frames_keep_index_dtypes_and_attrs(labels):
    rng = np.random.default_rng(5)
    n = 90
    df = pd.DataFrame(
        {"x": rng.normal(size=n), "group": pd.Series(labels).take(np.arange(n) % 3).values},
        index=rng.permutation(n) + 100,
    )
    df.attrs["tag"] = "kept"
    groups = df["group"].unique()
    split = Workflow._group_frames(df, "group", groups)
    assert len(split) == len(groups)
    for (key, frame), expected_key in zip(split, groups):
        assert (pd.isna(key) and pd.isna(expected_key)) or key == expected_key
        mask = df["group"].isna() if pd.isna(key) else df["group"] == key
        pd.testing.assert_frame_equal(frame, df[mask])
        assert frame.attrs == df.attrs
    first = split[0][1]
    first.iloc[0, 0] = 1e9
    assert df["x"].max() < 1e9
