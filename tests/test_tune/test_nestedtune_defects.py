"""Regression tests for defects found while comparing py_tune with R's nestedtune.

1. ``TuneResults.select_by_one_std_err`` had no way to say which column measures
   model complexity or in which direction; it always sorted ascending by the
   first grid column.
2. Racing tuners given no more resamples than ``burn_in`` raised an error that
   did not name the number of resamples actually required.
3. The resampling quickstart guide called single-level ``tune_grid`` over outer
   folds "unbiased" nested cross-validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import control_race, tune, tune_grid, tune_race_anova, tune_race_win_loss
from py_workflows import workflow

REPO_ROOT = Path(__file__).resolve().parents[2]


def _regression_df(n=80, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    df = pd.DataFrame(X, columns=["x1", "x2", "x3"])
    df["y"] = X @ np.array([1.5, -2.0, 0.0]) + rng.normal(scale=0.5, size=n)
    return df


def _penalty_mixture_wf():
    spec = linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")
    return workflow().add_formula("y ~ .").add_model(spec)


@pytest.fixture(scope="module")
def tuned():
    df = _regression_df()
    # mixture is the FIRST grid column, so the legacy rule sorts by mixture.
    grid = pd.DataFrame(
        {
            "mixture": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            "penalty": [1e-4, 1e-3, 1e-2, 1e-4, 1e-3, 1e-2],
        }
    )
    return tune_grid(_penalty_mixture_wf(), vfold_cv(df, v=5, seed=1), grid=grid)


def _candidates(results, metric="rmse"):
    m = results.metrics
    data = m[m["metric"] == metric] if "metric" in m.columns else m
    col = "value" if "metric" in m.columns else metric
    s = data.groupby(".config")[col].agg(mean="mean", std="std", n="count").reset_index()
    s["sem"] = s["std"] / np.sqrt(s["n"])
    best = s.loc[s["mean"].idxmin()]
    cands = s[s["mean"] <= best["mean"] + best["sem"]]
    return cands.merge(results.grid, on=".config")


class TestOneStdErrOrdering:
    def test_default_call_unchanged(self, tuned):
        """Default still sorts ascending by the first grid column."""
        cands = _candidates(tuned)
        param_cols = [c for c in cands.columns if c not in (".config", "mean", "std", "n", "sem")]
        expected = cands.sort_values(param_cols[0])[param_cols].iloc[0].to_dict()
        assert tuned.select_by_one_std_err("rmse") == expected

    def test_order_by_descending(self, tuned):
        """Caller names the complexity column and direction (tune's desc())."""
        cands = _candidates(tuned)
        assert len(cands) > 1  # the rule has a real choice to make
        got = tuned.select_by_one_std_err("rmse", order_by="penalty", desc=True)
        assert got["penalty"] == cands["penalty"].max()

    def test_order_by_multiple_columns(self, tuned):
        cands = _candidates(tuned)
        got = tuned.select_by_one_std_err(
            "rmse", order_by=["penalty", "mixture"], desc=[True, False]
        )
        expected = (
            cands.sort_values(["penalty", "mixture"], ascending=[False, True])[
                ["mixture", "penalty"]
            ]
            .iloc[0]
            .to_dict()
        )
        assert got == expected

    def test_order_by_unknown_column_raises(self, tuned):
        with pytest.raises(ValueError, match="trees"):
            tuned.select_by_one_std_err("rmse", order_by="trees")

    def test_desc_length_mismatch_raises(self, tuned):
        with pytest.raises(ValueError, match="desc"):
            tuned.select_by_one_std_err("rmse", order_by=["penalty"], desc=[True, False])


class TestRaceMinimumResamples:
    @pytest.mark.parametrize("tuner", [tune_race_anova, tune_race_win_loss])
    def test_three_folds_default_burn_in_names_minimum(self, tuner):
        df = _regression_df(n=60)
        grid = pd.DataFrame({"penalty": [1e-3, 1e-2, 1e-1], "mixture": [0.0, 0.5, 1.0]})
        with pytest.raises(ValueError, match=r"at least 4 resamples"):
            tuner(_penalty_mixture_wf(), vfold_cv(df, v=3, seed=1), grid=grid)

    def test_burn_in_below_folds_still_races(self):
        df = _regression_df(n=60)
        grid = pd.DataFrame({"penalty": [1e-3, 1e-2, 1e-1], "mixture": [0.0, 0.5, 1.0]})
        res = tune_race_anova(
            _penalty_mixture_wf(),
            vfold_cv(df, v=3, seed=1),
            grid=grid,
            control=control_race(burn_in=2),
        )
        assert not res.show_best("rmse", n=1).empty


class TestResamplingGuideNestedCV:
    GUIDE = REPO_ROOT / "textbook" / "textbook" / "quickstart" / "RESAMPLING_GUIDE.md"

    def _technique_1(self):
        text = self.GUIDE.read_text(encoding="utf-8")
        start = text.index("### Technique 1: Nested Cross-Validation")
        end = text.index("### Technique 2", start)
        return text[start:end]

    def test_no_unbiased_claim_for_single_level_tuning(self):
        section = self._technique_1()
        assert "unbiased" not in section.lower()
        assert "This happens automatically in tune_grid()" not in section

    def test_example_tunes_inside_each_outer_fold(self):
        section = self._technique_1()
        # An inner resample must be built from each outer analysis set.
        assert "vfold_cv(outer_split.analysis()" in section
        assert "finalize_workflow" in section
