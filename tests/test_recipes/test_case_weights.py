"""Case weights in the supervised filter steps and the filter-score registry (filtro G6)."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.feature_selection import f_regression
from sklearn.metrics import roc_auc_score

from py_recipes import filter_scores as fs
from py_recipes.recipe import recipe
from py_recipes.steps.filter_supervised import (
    StepFilterAnova,
    StepFilterChisq,
    StepFilterMutualInfo,
    StepFilterRfImportance,
    StepFilterRocAuc,
    _weighted_f_regression,
    _weighted_oneway,
)

N_CLEAN = 300
N_BAD = 400
N_BAD_CLS = 900


def _regression_data(seed=0):
    """Clean rows: y driven by x0 (strong) and x1 (weak). Contaminating block: y = 6 * x2."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(N_CLEAN + N_BAD, 3))
    y = np.empty(N_CLEAN + N_BAD)
    y[:N_CLEAN] = 2.0 * x[:N_CLEAN, 0] + 0.7 * x[:N_CLEAN, 1] + rng.normal(size=N_CLEAN)
    y[N_CLEAN:] = 6.0 * x[N_CLEAN:, 2] + rng.normal(size=N_BAD)
    df = pd.DataFrame(x, columns=["x0", "x1", "x2"])
    df["y"] = y
    df["w"] = np.r_[np.ones(N_CLEAN), np.zeros(N_BAD)]
    return df


def _classification_data(seed=1):
    """Clean rows: class driven by x0 / c0. Contaminating block: class driven by x2 / c2."""
    rng = np.random.default_rng(seed)
    n_bad = N_BAD_CLS
    n = N_CLEAN + n_bad
    x = rng.normal(size=(n, 3))
    logits = np.empty(n)
    logits[:N_CLEAN] = 3.0 * x[:N_CLEAN, 0]
    logits[N_CLEAN:] = 6.0 * x[N_CLEAN:, 2]
    cls = np.where(rng.uniform(size=n) < 1 / (1 + np.exp(-logits)), "a", "b")
    df = pd.DataFrame(x, columns=["x0", "x1", "x2"])
    noise_c0 = rng.uniform(size=n) < 0.15
    noise_c2 = rng.uniform(size=n) < 0.05
    c0 = np.where(noise_c0, rng.choice(["p", "q"], size=n), np.where(cls == "a", "p", "q"))
    c2 = np.where(noise_c2, rng.choice(["p", "q"], size=n), np.where(cls == "a", "p", "q"))
    c0[N_CLEAN:] = rng.choice(["p", "q"], size=n_bad)  # c0 uninformative in the bad block
    c2[:N_CLEAN] = rng.choice(["p", "q"], size=N_CLEAN)  # c2 uninformative in clean rows
    df["c0"] = c0
    df["c2"] = c2
    df["cls"] = cls
    df["w"] = np.r_[np.ones(N_CLEAN), np.zeros(n_bad)]
    return df


def _ranking(prepared):
    return list(prepared.scores_["variable"])


def _scores(prepared):
    return dict(zip(prepared.scores_["variable"], prepared.scores_["score"]))


REG_STEPS = [
    lambda **kw: StepFilterAnova(outcome="y", top_n=3, **kw),
    lambda **kw: StepFilterAnova(outcome="y", top_n=3, use_pvalue=False, **kw),
    lambda **kw: StepFilterRfImportance(outcome="y", top_n=3, random_state=0, trees=60, **kw),
    lambda **kw: StepFilterMutualInfo(outcome="y", top_n=3, random_state=0, **kw),
]
CLS_STEPS = [
    lambda **kw: StepFilterAnova(outcome="cls", top_n=3, columns=["x0", "x1", "x2"], **kw),
    lambda **kw: StepFilterRocAuc(outcome="cls", top_n=3, columns=["x0", "x1", "x2"], **kw),
    lambda **kw: StepFilterChisq(outcome="cls", top_n=1, columns=["c0", "c2"], **kw),
    lambda **kw: StepFilterChisq(
        outcome="cls", top_n=1, columns=["c0", "c2"], method="fisher", **kw
    ),
]


class TestZeroWeightingRestoresCleanRanking:
    @pytest.mark.parametrize("make", REG_STEPS)
    def test_regression_steps(self, make):
        df = _regression_data()
        clean = make().prep(df.iloc[:N_CLEAN].drop(columns="w"))
        contaminated = make().prep(df.drop(columns="w"))
        weighted = make(case_weights="w").prep(df)
        assert _ranking(clean)[0] == "x0"
        assert _ranking(contaminated)[0] == "x2"  # the contamination flips the ranking
        assert _ranking(weighted) == _ranking(clean)
        assert _scores(weighted) == _scores(clean)

    @pytest.mark.parametrize("make", CLS_STEPS)
    def test_classification_steps(self, make):
        df = _classification_data()
        clean = make().prep(df.iloc[:N_CLEAN].drop(columns="w"))
        contaminated = make().prep(df.drop(columns="w"))
        weighted = make(case_weights="w").prep(df)
        assert _ranking(clean)[0] in ("x0", "c0")
        assert _ranking(contaminated)[0] in ("x2", "c2")
        assert _ranking(weighted) == _ranking(clean)
        assert _scores(weighted) == _scores(clean)

    @pytest.mark.parametrize(
        "make", REG_STEPS[:2] + [REG_STEPS[2]]
    )  # weighted (non-0/1) path: down-weight, not drop
    def test_small_weights_also_restore_ranking(self, make):
        df = _regression_data()
        df["w"] = np.r_[np.ones(N_CLEAN), np.full(N_BAD, 1e-4)]
        clean = make().prep(df.iloc[:N_CLEAN].drop(columns="w"))
        weighted = make(case_weights="w").prep(df)
        assert _ranking(weighted) == _ranking(clean)

    @pytest.mark.parametrize("make", CLS_STEPS[:3])
    def test_small_weights_classification(self, make):
        df = _classification_data()
        df["w"] = np.r_[np.ones(N_CLEAN), np.full(N_BAD_CLS, 1e-4)]
        clean = make().prep(df.iloc[:N_CLEAN].drop(columns="w"))
        weighted = make(case_weights="w").prep(df)
        assert _ranking(weighted)[0] == _ranking(clean)[0]

    @pytest.mark.parametrize(
        "score", ["cor_pearson", "cor_spearman", "aov_fstat", "info_gain", "imp_rf"]
    )
    def test_filter_scores_registry(self, score):
        df = _regression_data()
        clean = fs.score_filter(score, df.iloc[:N_CLEAN].drop(columns="w"), "y")
        dirty = fs.score_filter(score, df.drop(columns="w"), "y")
        weighted = fs.score_filter(score, df, "y", case_weights="w")
        top = lambda t: t.sort_values("score", ascending=False)["variable"].iloc[0]  # noqa: E731
        assert top(clean) == "x0" and top(dirty) == "x2"
        assert list(weighted["variable"]) == ["x0", "x1", "x2"]
        np.testing.assert_array_equal(weighted["score"].to_numpy(), clean["score"].to_numpy())

    @pytest.mark.parametrize("score", ["cor_pearson", "cor_spearman", "symmetrical_uncertainty"])
    def test_filter_scores_small_weights(self, score):
        df = _regression_data()
        df["w"] = np.r_[np.ones(N_CLEAN), np.full(N_BAD, 1e-4)]
        weighted = fs.score_filter(score, df, "y", case_weights="w")
        assert weighted.sort_values("score", ascending=False)["variable"].iloc[0] == "x0"

    def test_imp_rf_permutation_weighted(self):
        df = _regression_data()
        df = df.sample(frac=1.0, random_state=0).reset_index(drop=True)  # mix blocks in time
        out = fs.score_filter("imp_rf_permutation", df, "y", case_weights="w", trees=60)
        assert out.sort_values("score", ascending=False)["variable"].iloc[0] == "x0"


class TestUniformWeightsReproduceUnweighted:
    @pytest.mark.parametrize("make", REG_STEPS)
    def test_regression_steps(self, make):
        df = _regression_data()
        df["w"] = 3.5
        base = make().prep(df.drop(columns="w"))
        weighted = make(case_weights="w").prep(df)
        assert _scores(weighted) == _scores(base)

    @pytest.mark.parametrize("make", CLS_STEPS)
    def test_classification_steps(self, make):
        df = _classification_data()
        df["w"] = 1.0
        base = make().prep(df.drop(columns="w"))
        weighted = make(case_weights="w").prep(df)
        assert _scores(weighted) == _scores(base)

    @pytest.mark.parametrize("score", sorted(fs.FILTER_SCORES))
    def test_every_registered_score(self, score):
        df = _classification_data() if score in ("roc_auc", "chisq_pval", "fisher_pval") else None
        if df is None:
            df = _regression_data()
            outcome = "y"
        else:
            outcome = "cls"
        df["w"] = 2.0
        opts = {"trees": 30} if score.startswith("imp_rf") else {}
        base = fs.score_filter(score, df.drop(columns="w"), outcome, **opts)
        weighted = fs.score_filter(score, df, outcome, case_weights="w", **opts)
        assert "w" not in set(weighted["variable"])
        pd.testing.assert_frame_equal(weighted, base)

    def test_compute_filter_scores_table(self):
        df = _regression_data()
        df["w"] = 1.0
        base = fs.compute_filter_scores(df.drop(columns="w"), "y", ["cor_pearson", "aov_pval"])
        weighted = fs.compute_filter_scores(df, "y", ["cor_pearson", "aov_pval"], case_weights="w")
        pd.testing.assert_frame_equal(weighted, base)


class TestWeightedFormulas:
    def test_weighted_f_regression_with_unit_weights_matches_sklearn(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=80)
        y = 0.4 * x + rng.normal(size=80)
        f_ref, p_ref = f_regression(x.reshape(-1, 1), y)
        f_w, p_w = _weighted_f_regression(x, y, np.ones(80))
        assert f_w == pytest.approx(f_ref[0], rel=1e-10)
        assert p_w == pytest.approx(p_ref[0], rel=1e-8)

    def test_weighted_oneway_with_unit_weights_matches_scipy(self):
        rng = np.random.default_rng(4)
        g = pd.Series(rng.choice(["a", "b", "c"], size=90))
        v = pd.Series(rng.normal(size=90) + (g == "a") * 0.8)
        f_ref, p_ref = stats.f_oneway(*[v[g == lev] for lev in ["a", "b", "c"]])
        f_w, p_w = _weighted_oneway(v, g, pd.Series(np.ones(90)))
        assert f_w == pytest.approx(f_ref, rel=1e-10)
        assert p_w == pytest.approx(p_ref, rel=1e-8)

    def test_integer_weights_equal_row_duplication_for_correlation_and_auc(self):
        rng = np.random.default_rng(5)
        df = pd.DataFrame({"x": rng.normal(size=60)})
        df["y"] = df["x"] + rng.normal(size=60)
        df["cls"] = np.where(df["y"] > 0, "a", "b")
        df["w"] = rng.integers(1, 4, size=60).astype(float)
        dup = df.loc[df.index.repeat(df["w"].astype(int))].drop(columns="w")
        r_w = fs.score_filter("cor_pearson", df, "y", columns=["x"], case_weights="w")
        r_dup = fs.score_filter("cor_pearson", dup, "y", columns=["x"])
        assert r_w["score"].iloc[0] == pytest.approx(r_dup["score"].iloc[0], rel=1e-12)
        auc = StepFilterRocAuc(outcome="cls", top_n=1, columns=["x"], case_weights="w").prep(df)
        ref = roc_auc_score(dup["cls"], dup["x"])
        assert _scores(auc)["x"] == pytest.approx(max(ref, 1 - ref), rel=1e-12)


class TestWeightColumnHandling:
    @pytest.mark.parametrize("make", REG_STEPS)
    def test_weight_column_never_scored_or_dropped(self, make):
        df = _regression_data()
        df["w"] = np.linspace(0.5, 2.0, len(df))
        step = make(case_weights="w")
        # Even with top_n=1 and the weight column explicitly listed as a candidate.
        step = replace(step, top_n=1, columns=["x0", "x1", "x2", "w"])
        prepared = step.prep(df)
        assert "w" not in set(prepared.scores_["variable"])
        baked = prepared.bake(df)
        assert "w" in baked.columns
        pd.testing.assert_series_equal(baked["w"], df["w"])
        assert len([c for c in ("x0", "x1", "x2") if c in baked.columns]) == 1

    def test_front_door_recipe(self):
        df = _regression_data()
        rec = getattr(
            recipe(df, "y ~ ."), "step_filter_anova"
        )(  # catalogue owner stays test_filter_supervised
            outcome="y", top_n=1, case_weights="w"
        )
        prepped = rec.prep(df)
        baked = prepped.bake(df)
        assert "x0" in baked.columns and "x2" not in baked.columns
        pd.testing.assert_series_equal(baked["w"], df["w"])

    @pytest.mark.parametrize(
        "method",
        [
            "step_filter_anova",
            "step_filter_rf_importance",
            "step_filter_mutual_info",
            "step_filter_roc_auc",
            "step_filter_chisq",
        ],
    )
    def test_front_door_methods_accept_case_weights(self, method):
        df = _classification_data()
        rec = getattr(recipe(df, "cls ~ ."), method)(outcome="cls", top_n=2, case_weights="w")
        assert rec.steps[-1].case_weights == "w"

    @pytest.mark.parametrize(
        "weights, match",
        [
            (-1.0, "negative"),
            (np.nan, "missing"),
            (0.0, "no positive"),
        ],
    )
    def test_invalid_weights(self, weights, match):
        df = _regression_data()
        df["w"] = weights
        with pytest.raises(ValueError, match=match):
            StepFilterAnova(outcome="y", top_n=1, case_weights="w").prep(df)

    def test_missing_and_non_numeric_weight_column(self):
        df = _regression_data()
        with pytest.raises(ValueError, match="not found"):
            StepFilterAnova(outcome="y", top_n=1, case_weights="nope").prep(df)
        df["w"] = "a"
        with pytest.raises(ValueError, match="numeric"):
            StepFilterAnova(outcome="y", top_n=1, case_weights="w").prep(df)

    def test_outcome_as_weights_rejected(self):
        with pytest.raises(ValueError, match="outcome"):
            StepFilterAnova(outcome="y", top_n=1, case_weights="y")

    def test_roc_ovo_with_weights_rejected(self):
        with pytest.raises(ValueError, match="ovo"):
            StepFilterRocAuc(outcome="c", top_n=1, multiclass_strategy="ovo", case_weights="w")

    def test_default_is_unweighted(self):
        assert StepFilterAnova(outcome="y", top_n=1).case_weights is None
