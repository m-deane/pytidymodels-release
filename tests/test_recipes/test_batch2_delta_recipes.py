"""Batch-2 delta: goal='constrain', Fisher fallback warning, numeric-coded class outcomes."""

import numpy as np
import pandas as pd
import pytest

from py_recipes.filter_scores import score_chisq_pval, score_fisher_pval, score_roc_auc
from py_recipes.steps.filter_supervised import StepFilterChisq
from py_recipes.steps.select_auto import _desirability_table, _normalise_spec


def _scores():
    return pd.DataFrame({"roc_auc": [0.1, 0.5, 0.9, np.nan]}, index=list("abcd"))


def test_constrain_two_sided_is_inclusive_window():
    specs = {"roc_auc": _normalise_spec("roc_auc", {"goal": "constrain", "low": 0.5, "high": 0.9})}
    out = _desirability_table(_scores(), specs)
    assert out["d_roc_auc"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert out["desirability"].tolist() == [0.0, 1.0, 1.0, 0.0]


@pytest.mark.parametrize(
    "bound, expected",
    [({"low": 0.5}, [0.0, 1.0, 1.0, 0.0]), ({"high": 0.5}, [1.0, 1.0, 0.0, 0.0])],
)
def test_constrain_one_sided(bound, expected):
    specs = {"roc_auc": _normalise_spec("roc_auc", {"goal": "constrain", **bound})}
    assert _desirability_table(_scores(), specs)["d_roc_auc"].tolist() == expected


def test_constrain_validation():
    with pytest.raises(ValueError, match="requires low or high"):
        _normalise_spec("roc_auc", {"goal": "constrain"})
    with pytest.raises(ValueError, match="low <= high"):
        _normalise_spec("roc_auc", {"goal": "constrain", "low": 2, "high": 1})
    assert (
        _normalise_spec("roc_auc", {"goal": "constrain", "low": 1, "high": 1})["goal"]
        == "constrain"
    )
    with pytest.raises(ValueError, match="requires low < high"):
        _normalise_spec("roc_auc", {"goal": "maximize", "low": 1, "high": 1})


def test_constrain_zero_gates_composite_and_blends_with_ramp():
    table = pd.DataFrame({"roc_auc": [0.0, 0.5, 1.0], "imp_rf": [1.0, 2.0, 3.0]})
    specs = {
        "roc_auc": _normalise_spec("roc_auc", {"goal": "constrain", "low": 0.5}),
        "imp_rf": _normalise_spec("imp_rf", {"goal": "maximize"}),
    }
    out = _desirability_table(table, specs)
    assert out["desirability"].iloc[0] == 0.0
    assert out["desirability"].iloc[1] == pytest.approx(0.5**0.5)  # d_a=1, d_b=0.5
    assert out["desirability"].iloc[2] == pytest.approx(1.0)


def _cls_data(n=300, seed=0, coded=True):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    lab = np.where(y == 1, "u", "v")
    noisy = np.where(rng.random(n) < 0.15, rng.choice(["u", "v"], n), lab)
    return pd.DataFrame(
        {
            "num": y + rng.normal(scale=0.5, size=n),
            "cat": pd.Categorical(noisy),
            "noise": pd.Categorical(rng.choice(["p", "q"], n)),
            "y": y if coded else np.where(y == 1, "one", "zero"),
        }
    )


def test_roc_auc_numeric_coded_outcome_matches_string_labels():
    coded = score_roc_auc(_cls_data(coded=True), "y").set_index("variable")["score"]
    labelled = score_roc_auc(_cls_data(coded=False), "y").set_index("variable")["score"]
    assert coded["num"] > 0.8
    assert coded["num"] == pytest.approx(labelled["num"])


@pytest.mark.parametrize("fn", [score_chisq_pval, score_fisher_pval])
def test_pval_scores_numeric_coded_outcome_matches_string_labels(fn):
    coded = fn(_cls_data(coded=True), "y").set_index("variable")["score"]
    labelled = fn(_cls_data(coded=False), "y").set_index("variable")["score"]
    assert coded["cat"] < 1e-6
    assert coded["cat"] == pytest.approx(labelled["cat"])
    assert coded["noise"] == pytest.approx(labelled["noise"])


def test_continuous_outcome_is_not_coerced():
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({"cat": pd.Categorical(rng.choice(list("ab"), n)), "x": rng.normal(size=n)})
    df["y"] = rng.normal(size=n)  # continuous: > 10 distinct, non-integer
    before = df.copy()
    out = score_chisq_pval(df, "y").set_index("variable")["score"]
    assert out["cat"] == 1.0  # categorical predictor vs numeric outcome: no evidence, as before
    pd.testing.assert_frame_equal(df, before)  # input is never mutated


def test_many_level_integer_outcome_is_not_coerced_for_roc_auc():
    rng = np.random.default_rng(2)
    n = 200
    y = rng.integers(0, 50, n)  # integer counts, 50 levels: stays numeric
    df = pd.DataFrame({"x": y + rng.normal(size=n), "y": y})
    # Same result as calling the underlying step on the untouched numeric outcome.
    from py_recipes.steps.filter_supervised import StepFilterRocAuc

    direct = StepFilterRocAuc(outcome="y", top_p=1.0, columns=["x"]).prep(df, training=True)
    got = score_roc_auc(df, "y")["score"].iloc[0]
    assert got == pytest.approx(float(direct.scores_["score"].iloc[0]))


def test_fisher_non_2x2_no_longer_falls_back_to_chisq():
    """r x c Fisher is a seeded permutation p-value, not the chi-squared fallback."""
    rng = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame(
        {
            "c3": pd.Categorical(rng.choice(list("abc"), n)),
            "y": pd.Categorical(rng.choice(["u", "v"], n)),
        }
    )
    import warnings

    fisher = StepFilterChisq(outcome="y", top_p=1.0, columns=["c3"], method="fisher")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fs = fisher.prep(df, training=True).scores_
    chisq = StepFilterChisq(outcome="y", top_p=1.0, columns=["c3"], method="chisq")
    cs = chisq.prep(df, training=True).scores_
    assert fs["score"].iloc[0] != pytest.approx(cs["score"].iloc[0], rel=1e-9)
