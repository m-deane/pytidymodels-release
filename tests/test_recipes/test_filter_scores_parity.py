"""filtro parity helpers: bind_scores, fill_safe_values, rank_best_score and r x c Fisher."""

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import py_recipes
from py_recipes.filter_scores import (
    bind_scores,
    fill_safe_values,
    rank_best_score,
    score_filter,
)
from py_recipes.steps.filter_supervised import StepFilterChisq


def _exact_rxc_fisher_p(table: np.ndarray) -> float:
    """Brute-force Fisher-Freeman-Halton p-value for a small r x c table."""
    table = np.asarray(table, dtype=int)
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    n = int(rows.sum())
    from math import lgamma

    def logfact(k):
        return lgamma(k + 1)

    def logp(t):
        return (
            sum(logfact(r) for r in rows)
            + sum(logfact(c) for c in cols)
            - logfact(n)
            - sum(logfact(v) for v in t.ravel())
        )

    obs = logp(table)
    total = 0.0
    r, c = table.shape

    def rec(i, remaining_cols, acc):
        nonlocal total
        if i == r - 1:
            t = np.vstack(acc + [remaining_cols])
            lp = logp(t)
            if lp <= obs + 1e-9:
                total += np.exp(lp)
            return
        ranges = [range(0, min(rows[i], remaining_cols[j]) + 1) for j in range(c)]
        for row in itertools.product(*ranges):
            if sum(row) == rows[i]:
                rec(i + 1, remaining_cols - np.array(row), acc + [np.array(row)])

    rec(0, cols.copy(), [])
    return float(total)


def _rxc_frame():
    counts = np.array([[7, 2, 1], [2, 6, 3]])
    rows = []
    for i, lab in enumerate(["u", "v"]):
        for j, lvl in enumerate(["a", "b", "c"]):
            rows += [(lvl, lab)] * counts[i, j]
    df = pd.DataFrame(rows, columns=["c3", "y"])
    df["c3"] = pd.Categorical(df["c3"])
    df["y"] = pd.Categorical(df["y"])
    return df, counts


def test_fisher_rxc_no_fallback_and_close_to_exact():
    df, counts = _rxc_frame()
    exact = _exact_rxc_fisher_p(counts)
    step = StepFilterChisq(outcome="y", top_p=1.0, columns=["c3"], method="fisher")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scores = step.prep(df, training=True).scores_
    p = 10.0 ** (-scores["score"].iloc[0])
    assert p == pytest.approx(exact, abs=0.02)
    chisq_p = stats.chi2_contingency(counts)[1]
    assert abs(p - chisq_p) > 1e-6  # not the chi-squared fallback


def test_fisher_rxc_is_seeded_and_reproducible():
    df, _ = _rxc_frame()
    a = StepFilterChisq(outcome="y", top_p=1.0, columns=["c3"], method="fisher").prep(df)
    b = StepFilterChisq(outcome="y", top_p=1.0, columns=["c3"], method="fisher").prep(df)
    assert a.scores_["score"].iloc[0] == b.scores_["score"].iloc[0]


def test_fisher_2x2_identical_to_scipy():
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {
            "c": pd.Categorical(rng.choice(["a", "b"], 80)),
            "y": pd.Categorical(rng.choice(["u", "v"], 80)),
        }
    )
    table = pd.crosstab(df["c"], df["y"]).to_numpy()
    p_ref = stats.fisher_exact(table)[1]
    got = score_filter("fisher_pval", df, "y", columns=["c"])["score"].iloc[0]
    assert got == pytest.approx(p_ref, rel=1e-12)


def test_bind_scores_wide_union_and_directions():
    a = pd.DataFrame({"variable": ["x", "y"], "score": [1.0, 2.0], "direction": ["maximize"] * 2})
    b = pd.DataFrame({"variable": ["y", "z"], "score": [0.1, 0.2], "direction": ["minimize"] * 2})
    wide = bind_scores({"s_a": a, "s_b": b})
    assert list(wide.columns) == ["s_a", "s_b"]
    assert list(wide.index) == ["x", "y", "z"]
    assert wide.index.name == "variable"
    assert np.isnan(wide.loc["x", "s_b"]) and np.isnan(wide.loc["z", "s_a"])
    assert wide.attrs["directions"] == {"s_a": "maximize", "s_b": "minimize"}


def test_bind_scores_sequence_uses_registry_names_and_rejects_duplicates():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x1": rng.normal(size=50), "x2": rng.normal(size=50)})
    df["y"] = df["x1"] + rng.normal(size=50)
    s1 = score_filter("cor_pearson", df, "y")
    s2 = score_filter("aov_pval", df, "y")
    wide = bind_scores([s1, s2], names=["cor_pearson", "aov_pval"])
    assert list(wide.columns) == ["cor_pearson", "aov_pval"]
    with pytest.raises(ValueError, match="duplicate"):
        bind_scores([s1, s1], names=["a", "a"])
    with pytest.raises(ValueError, match="names"):
        bind_scores([s1, s2])


def test_fill_safe_values_worst_per_direction():
    table = pd.DataFrame(
        {
            "cor_pearson": [0.9, np.nan, 0.2, np.inf],  # maximize
            "aov_pval": [0.01, 0.5, np.nan, -np.inf],  # minimize
        },
        index=pd.Index(list("abcd"), name="variable"),
    )
    out = fill_safe_values(table)
    # maximize: NaN -> worst finite (min=0.2); +inf (best side) -> best finite (0.9)
    assert out["cor_pearson"].tolist() == [0.9, 0.2, 0.2, 0.9]
    # minimize: NaN -> worst finite (max=0.5); -inf (best side) -> best finite (0.01)
    assert out["aov_pval"].tolist() == [0.01, 0.5, 0.5, 0.01]
    assert table["cor_pearson"].isna().sum() == 1  # input untouched


def test_fill_safe_values_worst_side_infinity_and_all_missing():
    table = pd.DataFrame({"cor_pearson": [0.5, -np.inf, 0.1], "variance": [np.nan] * 3})
    out = fill_safe_values(table)
    assert out["cor_pearson"].tolist() == [0.5, 0.1, 0.1]
    assert out["variance"].isna().all()
    with pytest.raises(ValueError, match="direction"):
        fill_safe_values(pd.DataFrame({"mystery": [1.0, np.nan]}))
    explicit = fill_safe_values(
        pd.DataFrame({"mystery": [1.0, np.nan, 3.0]}), directions={"mystery": "minimize"}
    )
    assert explicit["mystery"].tolist() == [1.0, 3.0, 3.0]


def test_rank_best_score_min_vs_dense_and_directions():
    table = pd.DataFrame(
        {"cor_pearson": [0.9, 0.9, 0.5, 0.1], "aov_pval": [0.5, 0.01, 0.01, 0.9]},
        index=pd.Index(list("abcd"), name="variable"),
    )
    r_min = rank_best_score(table, ties="min").set_index("variable")
    assert r_min.loc[list("abcd"), "rank_cor_pearson"].tolist() == [1, 1, 3, 4]
    assert r_min.loc[list("abcd"), "rank_aov_pval"].tolist() == [3, 1, 1, 4]
    r_dense = rank_best_score(table, ties="dense").set_index("variable")
    assert r_dense.loc[list("abcd"), "rank_cor_pearson"].tolist() == [1, 1, 2, 3]
    # overall: mean of per-score ranks, sorted best first, min-rank ties
    ordered = rank_best_score(table, ties="min")
    assert list(ordered["variable"]) == ["b", "a", "c", "d"]
    assert ordered["mean_rank"].tolist() == [1.0, 2.0, 2.0, 4.0]
    assert ordered["rank"].tolist() == [1, 2, 2, 4]


def test_rank_best_score_missing_policy():
    table = pd.DataFrame({"cor_pearson": [0.9, np.nan, 0.5]}, index=list("abc"))
    filled = rank_best_score(table)
    f = filled.set_index("variable")
    # the filled NaN takes the worst finite value (0.5), so it ties with "c" for last place
    assert f.loc["b", "rank_cor_pearson"] == f.loc["c", "rank_cor_pearson"] == 2
    assert f.loc["a", "rank_cor_pearson"] == 1
    kept = rank_best_score(table, fill_safe=False)
    assert np.isnan(kept.set_index("variable").loc["b", "rank_cor_pearson"])
    assert list(kept["variable"])[-1] == "b"
    with pytest.raises(ValueError, match="ties"):
        rank_best_score(table, ties="nope")


def test_new_helpers_exported_from_package():
    for name in ("bind_scores", "fill_safe_values", "rank_best_score"):
        assert name in py_recipes.__all__
        assert hasattr(py_recipes, name)


def test_fisher_rxc_falls_back_to_chisq_on_old_scipy(monkeypatch):
    # The scipy pin allows releases whose fisher_exact is 2x2 only; those must warn
    # and score with chi-squared instead of crashing prep.
    import py_recipes.steps.filter_supervised as fs

    real = fs.stats.fisher_exact

    def two_by_two_only(table, *args, **kwargs):
        if np.asarray(table).shape != (2, 2) or "method" in kwargs:
            raise ValueError("The input `table` must be of shape (2, 2).")
        return real(table, *args, **kwargs)

    monkeypatch.setattr(fs.stats, "fisher_exact", two_by_two_only)
    df, counts = _rxc_frame()
    step = StepFilterChisq(outcome="y", top_p=1.0, columns=["c3"], method="fisher")
    with pytest.warns(UserWarning, match="chi-squared"):
        scores = step.prep(df, training=True).scores_
    p = 10.0 ** (-scores["score"].iloc[0])
    assert p == pytest.approx(stats.chi2_contingency(counts)[1])


def test_fisher_seed_reaches_the_recipe_method_and_score_function():
    from py_recipes import recipe
    from py_recipes.filter_scores import score_filter

    df, _ = _rxc_frame()
    rec = recipe(df, "y ~ c3").step_filter_chisq(
        outcome="y", top_p=1.0, method="fisher", random_state=7
    )
    assert rec.steps[-1].random_state == 7

    a = score_filter("fisher_pval", df, "y", columns=["c3"], random_state=1)["score"].iloc[0]
    b = score_filter("fisher_pval", df, "y", columns=["c3"], random_state=2)["score"].iloc[0]
    c = score_filter("fisher_pval", df, "y", columns=["c3"], random_state=1)["score"].iloc[0]
    assert a == c and a != b  # the seed is forwarded, not dropped
