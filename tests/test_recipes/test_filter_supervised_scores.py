"""Score tables, count+cutoff selection and tune() support for supervised filters."""

import numpy as np
import pandas as pd
import pytest

from py_recipes import recipe
from py_recipes.steps.filter_supervised import (
    StepFilterAnova,
    StepFilterChisq,
    StepFilterMutualInfo,
    StepFilterRfImportance,
    StepFilterRocAuc,
)


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(42)
    n = 300
    X = rng.normal(size=(n, 6))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    # Strong -> weak signal ordering x0 > x1 > x2, rest noise.
    df["y"] = 4.0 * df.x0 + 2.0 * df.x1 + 0.6 * df.x2 + rng.normal(scale=1.0, size=n)
    df["date"] = pd.date_range("2020-01-01", periods=n, freq="D")
    return df


SCORE_COLUMNS = ["variable", "score", "rank", "selected"]


class TestScoreTable:
    def test_scores_present_and_ordered_after_prep(self, reg_data):
        step = StepFilterAnova(outcome="y", top_n=2).prep(reg_data)
        table = step.scores_
        assert list(table.columns) == SCORE_COLUMNS
        assert table["score"].is_monotonic_decreasing
        assert table["rank"].tolist() == list(range(1, len(table) + 1))
        assert table["variable"].tolist()[:3] == ["x0", "x1", "x2"]
        assert table.loc[table["selected"], "variable"].tolist() == ["x0", "x1"]
        # Matches the step's own selection.
        assert set(table.loc[table["selected"], "variable"]) == set(step._selected_features)
        # Scores reuse the computed values.
        for var, score in zip(table["variable"], table["score"]):
            assert score == pytest.approx(step._scores[var])

    def test_scores_table_on_every_filter(self, reg_data):
        steps = [
            StepFilterRfImportance(outcome="y", top_n=2, trees=50, random_state=0),
            StepFilterMutualInfo(outcome="y", top_n=2, random_state=0),
        ]
        for step in steps:
            table = step.prep(reg_data).scores_
            assert list(table.columns) == SCORE_COLUMNS
            assert table["score"].is_monotonic_decreasing
            assert table["selected"].sum() == 2
            # x0 dominates; the k-NN MI estimator need not rank x1 second.
            assert table["variable"].iloc[0] == "x0"
            assert (
                table.loc[table["selected"], "variable"].tolist()
                == table["variable"].iloc[:2].tolist()
            )

    def test_scores_before_prep_raises(self):
        with pytest.raises(ValueError, match="prep"):
            StepFilterAnova(outcome="y", top_n=2).scores_

    def test_scores_returns_copy(self, reg_data):
        step = StepFilterAnova(outcome="y", top_n=2).prep(reg_data)
        step.scores_.loc[0, "score"] = -1.0
        assert step.scores_.loc[0, "score"] != -1.0


class TestCountPlusCutoff:
    def _scores(self, reg_data):
        return StepFilterAnova(outcome="y", top_n=1).prep(reg_data)._scores

    def test_and_is_intersection(self, reg_data):
        scores = self._scores(reg_data)
        ordered = sorted(scores, key=scores.get, reverse=True)
        # Cutoff that only x0 passes; top_n=3 alone would keep x0, x1, x2.
        cutoff = (scores[ordered[0]] + scores[ordered[1]]) / 2
        step = StepFilterAnova(outcome="y", top_n=3, threshold=cutoff).prep(reg_data)
        assert step._selected_features == [ordered[0]]
        assert step.scores_["selected"].sum() == 1

    def test_and_count_binds(self, reg_data):
        scores = self._scores(reg_data)
        low_cutoff = min(scores.values()) - 1.0  # every variable passes
        step = StepFilterAnova(outcome="y", top_n=2, threshold=low_cutoff).prep(reg_data)
        assert set(step._selected_features) == {"x0", "x1"}

    def test_or_is_union(self, reg_data):
        scores = self._scores(reg_data)
        ordered = sorted(scores, key=scores.get, reverse=True)
        cutoff = (scores[ordered[2]] + scores[ordered[3]]) / 2  # top 3 pass
        step = StepFilterAnova(outcome="y", top_n=1, threshold=cutoff, combine="or").prep(reg_data)
        assert set(step._selected_features) == set(ordered[:3])

    def test_top_p_with_threshold(self, reg_data):
        scores = self._scores(reg_data)
        ordered = sorted(scores, key=scores.get, reverse=True)
        cutoff = (scores[ordered[0]] + scores[ordered[1]]) / 2
        step = StepFilterAnova(outcome="y", top_p=0.5, threshold=cutoff).prep(reg_data)
        assert step._selected_features == [ordered[0]]

    def test_top_n_and_top_p_together_rejected(self):
        with pytest.raises(ValueError, match="top_n.*top_p"):
            StepFilterAnova(outcome="y", top_n=2, top_p=0.5)

    def test_bad_combine_rejected(self):
        with pytest.raises(ValueError, match="combine"):
            StepFilterAnova(outcome="y", top_n=2, threshold=1.0, combine="xor")

    def test_none_specified_rejected(self):
        with pytest.raises(ValueError, match="Must specify"):
            StepFilterAnova(outcome="y")

    def test_recipe_front_door_combines(self, reg_data):
        scores = self._scores(reg_data)
        ordered = sorted(scores, key=scores.get, reverse=True)
        cutoff = (scores[ordered[0]] + scores[ordered[1]]) / 2
        rec = recipe(reg_data).step_filter_anova(outcome="y", top_n=3, threshold=cutoff)
        baked = rec.prep(reg_data).bake(reg_data)
        assert [c for c in baked.columns if c.startswith("x")] == [ordered[0]]

    def test_recipe_front_door_passes_combine_or(self, reg_data):
        scores = self._scores(reg_data)
        ordered = sorted(scores, key=scores.get, reverse=True)
        cutoff = (scores[ordered[2]] + scores[ordered[3]]) / 2  # top 3 pass
        rec = recipe(reg_data).step_filter_anova(
            outcome="y", top_n=1, threshold=cutoff, combine="or"
        )
        assert rec.steps[-1].combine == "or"
        baked = rec.prep(reg_data).bake(reg_data)
        assert {c for c in baked.columns if c.startswith("x")} == set(ordered[:3])


class TestDefaultSelector:
    def test_outcome_and_dates_never_scored(self, reg_data):
        step = StepFilterAnova(outcome="y", top_n=2).prep(reg_data)
        variables = set(step.scores_["variable"])
        assert "y" not in variables
        assert "date" not in variables
        assert variables == {f"x{i}" for i in range(6)}
        baked = step.bake(reg_data)
        assert "y" in baked.columns and "date" in baked.columns

    def test_rf_default_excludes_outcome(self, reg_data):
        step = StepFilterRfImportance(outcome="y", top_n=2, trees=30, random_state=0)
        variables = set(step.prep(reg_data).scores_["variable"])
        assert "y" not in variables and "date" not in variables


class TestChisqNonApplicable:
    def test_numeric_predictor_does_not_outrank_categorical(self):
        rng = np.random.default_rng(1)
        n = 300
        cls = rng.choice(["a", "b"], size=n)
        informative = np.where(rng.random(n) < 0.85, cls, np.where(cls == "a", "b", "a"))
        df = pd.DataFrame(
            {"cat": informative, "num": rng.normal(size=n), "cls": cls},
        )
        step = StepFilterChisq(outcome="cls", top_n=1).prep(df)
        assert step._selected_features == ["cat"]
        assert step._scores["num"] == 0.0


class TestTuneSupport:
    def test_tune_accepted_on_top_n_and_top_p(self):
        from py_tune import tune

        StepFilterAnova(outcome="y", top_n=tune())
        StepFilterAnova(outcome="y", top_p=tune())
        StepFilterRocAuc(outcome="y", top_p=tune(), threshold=0.6)

    def test_prep_with_unresolved_tune_raises(self, reg_data):
        from py_tune import tune

        with pytest.raises(ValueError, match="tune"):
            StepFilterAnova(outcome="y", top_n=tune()).prep(reg_data)

    def test_tune_grid_over_top_n(self, reg_data):
        from py_parsnip import linear_reg
        from py_rsample import vfold_cv
        from py_tune import tune, tune_grid
        from py_workflows import workflow

        data = reg_data.drop(columns=["date"])
        rec = recipe(data).step_filter_anova(outcome="y", top_n=tune())
        wf = workflow().add_recipe(rec).add_model(linear_reg())
        folds = vfold_cv(data, v=3, seed=1)
        grid = pd.DataFrame({"recipe_0_top_n": [1, 2, 4]})
        res = tune_grid(wf, folds, grid=grid)
        metrics = res.collect_metrics().merge(res.grid, on=".config")
        rmse = metrics[metrics["metric"] == "rmse"]
        assert rmse["value"].notna().all()
        assert "recipe_0_top_n" in rmse.columns
        by_n = rmse.groupby("recipe_0_top_n")["value"].mean()
        assert sorted(by_n.index.tolist()) == [1, 2, 4]
        # More informative features -> lower CV error on this design.
        assert by_n.loc[1] > by_n.loc[2]

    def test_tune_random_discovers_top_p(self, reg_data):
        from py_parsnip import linear_reg
        from py_rsample import vfold_cv
        from py_tune import tune, tune_random
        from py_workflows import workflow

        data = reg_data.drop(columns=["date"])
        rec = recipe(data).step_filter_anova(outcome="y", top_p=tune())
        wf = workflow().add_recipe(rec).add_model(linear_reg())
        folds = vfold_cv(data, v=3, seed=2)
        res = tune_random(wf, folds, size=3, seed=0)
        assert "recipe_0_top_p" in res.grid.columns
        metrics = res.collect_metrics().merge(res.grid, on=".config")
        assert metrics.loc[metrics["metric"] == "rmse", "value"].notna().all()
        vals = metrics["recipe_0_top_p"].dropna().unique()
        assert len(vals) >= 2
        assert all(0 < v <= 1 for v in vals)
