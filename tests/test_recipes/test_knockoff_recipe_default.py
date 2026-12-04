"""Recipe.step_select_knockoff must default to a statistic knockpy accepts.

The Recipe method defaulted to ``statistic="lasso_coef"`` while
``StepSelectKnockoff`` defaults to ``"lasso"``. knockpy does not recognise
``"lasso_coef"``; the step's broad ``except`` swallowed the error, kept every
column and warned "FDR control is NOT applied". Found by the gdist e2e
notebooks (e2e-01, e2e-03), which had to pass ``statistic="lasso"`` explicitly.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("knockpy")

from py_recipes import recipe  # noqa: E402
from py_recipes.steps.knockoff_selection import StepSelectKnockoff  # noqa: E402

N_SIGNAL = 12


def _signal_frame(n: int = 500, p: int = 40, seed: int = 0) -> pd.DataFrame:
    # Knockoff+ (offset=1) can only reject once (1 + #negatives) / #selected
    # <= fdr_level, so at fdr 0.1 it needs >= 10 selections. Use 12 strong
    # signals among 40 features so the default statistic can actually select.
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = np.where(np.arange(N_SIGNAL) % 2 == 0, 2.0, -2.0)
    y = X[:, :N_SIGNAL] @ beta + rng.normal(scale=0.5, size=n)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(p)])
    df["y"] = y
    return df


def test_recipe_method_default_matches_step_default():
    rec = recipe().step_select_knockoff(outcome="y")
    assert rec.steps[-1].statistic == StepSelectKnockoff(outcome="y").statistic


def test_default_statistic_applies_fdr_control():
    df = _signal_frame()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prepped = recipe().step_select_knockoff(outcome="y").prep(df)
    assert not any("NOT applied" in str(w.message) for w in caught)
    baked = prepped.bake(df)
    kept = [c for c in baked.columns if c != "y"]
    assert {f"x{i}" for i in range(N_SIGNAL)} <= set(kept)
    assert len(kept) < 40


def test_unknown_statistic_raises_instead_of_silently_keeping_all():
    with pytest.raises(ValueError, match="lasso_coef"):
        StepSelectKnockoff(outcome="y", statistic="lasso_coef")


@pytest.mark.parametrize(
    "statistic", ["lasso", "lcd", "ridge", "ols", "margcorr", "lsm", "dlasso", "randomforest"]
)
def test_documented_statistics_are_accepted(statistic):
    assert StepSelectKnockoff(outcome="y", statistic=statistic).statistic == statistic
