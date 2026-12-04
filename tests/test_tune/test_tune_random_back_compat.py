"""NB-F3 regression tests: `tune_random` back-compat.

Two back-compat aspects restored:
  (1) `n=` is accepted as a deprecated alias for `size=`;
  (2) `param_info` can be omitted — auto-discovered from the workflow's
      ModelSpec tunables (any arg that is a ``TuneParameter`` instance).

If no tunables are marked on the workflow AND no explicit `param_info`
is supplied, a helpful ValueError is raised.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import boost_tree, linear_reg
from py_rsample import vfold_cv
from py_tune import tune, tune_random
from py_workflows import workflow
from py_yardstick import metric_set, mae, rmse


def _small_df(n: int = 80, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 2 * x1 - 0.5 * x2 + rng.normal(0, 0.3, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def _workflow_with_tunables_lr():
    spec = linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")
    return workflow().add_formula("y ~ x1 + x2").add_model(spec)


def _workflow_no_tunables():
    # linear_reg without any tune() markers — workflow has no tunables
    spec = linear_reg().set_engine("sklearn")
    return workflow().add_formula("y ~ x1 + x2").add_model(spec)


class TestTuneRandomBackCompat:
    def test_n_alias_emits_deprecation_warning(self):
        df = _small_df()
        wf = _workflow_with_tunables_lr()
        cv = vfold_cv(df, v=3)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tune_random(
                wf,
                cv,
                param_info={
                    "penalty": {"range": (1e-4, 1.0), "trans": "log"},
                    "mixture": {"range": (0.0, 1.0)},
                },
                n=3,
                metrics=metric_set(rmse, mae),
            )
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep, "Expected a DeprecationWarning for `n=`"
        assert any("size" in str(w.message) for w in dep)

    def test_size_no_warning(self):
        df = _small_df()
        wf = _workflow_with_tunables_lr()
        cv = vfold_cv(df, v=3)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tune_random(
                wf,
                cv,
                param_info={
                    "penalty": {"range": (1e-4, 1.0), "trans": "log"},
                    "mixture": {"range": (0.0, 1.0)},
                },
                size=3,
                metrics=metric_set(rmse, mae),
            )
        dep = [
            w
            for w in caught
            if issubclass(w.category, DeprecationWarning) and "size" in str(w.message)
        ]
        assert (
            not dep
        ), f"Unexpected size-related DeprecationWarning(s): {[str(w.message) for w in dep]}"

    def test_auto_discover_param_info_from_workflow_tunables(self):
        """With tune() markers on the workflow and no explicit param_info,
        tune_random should discover them and run end-to-end."""
        df = _small_df()
        wf = _workflow_with_tunables_lr()
        cv = vfold_cv(df, v=3)
        results = tune_random(wf, cv, size=3, metrics=metric_set(rmse, mae), seed=0)
        # Should return something with a non-empty grid that names the
        # tuned parameters.
        grid = getattr(results, "grid", None)
        assert grid is not None, "TuneResults.grid missing"
        assert len(grid) == 3
        for col in ("penalty", "mixture"):
            assert (
                col in grid.columns
            ), f"expected {col} in tune_random grid, got {list(grid.columns)}"

    def test_explicit_param_info_still_wins(self):
        df = _small_df()
        wf = _workflow_with_tunables_lr()
        cv = vfold_cv(df, v=3)
        explicit = {
            "penalty": {"range": (1e-3, 1e-1), "trans": "log"},
            "mixture": {"range": (0.0, 0.5)},
        }
        results = tune_random(
            wf, cv, param_info=explicit, size=3, metrics=metric_set(rmse, mae), seed=0
        )
        grid = results.grid
        # Values should respect the *explicit* bounds — mixture cap at 0.5,
        # penalty cap at 0.1. Generous tolerance for random sampling.
        assert (grid["mixture"] <= 0.5 + 1e-9).all()
        assert (grid["penalty"] <= 0.1 + 1e-9).all()

    def test_no_tunables_no_param_info_raises_helpful_error(self):
        df = _small_df()
        wf = _workflow_no_tunables()
        cv = vfold_cv(df, v=3)
        with pytest.raises(ValueError, match="param_info|tune"):
            tune_random(wf, cv, size=3, metrics=metric_set(rmse, mae))

    def test_n_with_boost_tree_autodiscover(self):
        """NB-F3 direct repro: boost_tree with 4 tune() markers, no
        param_info, and n= instead of size="""
        df = _small_df(n=60)
        spec = (
            boost_tree(trees=tune(), tree_depth=tune(), learn_rate=tune(), min_n=tune())
            .set_mode("regression")
            .set_engine("xgboost")
        )
        wf = workflow().add_formula("y ~ x1 + x2").add_model(spec)
        cv = vfold_cv(df, v=2)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            results = tune_random(wf, cv, n=3, metrics=metric_set(rmse, mae), seed=0)
        # Deprecation warning for n= is expected
        dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert any("size" in str(w.message) for w in dep)
        # All four tunable params should be in the grid
        grid = results.grid
        for col in ("trees", "tree_depth", "learn_rate", "min_n"):
            assert col in grid.columns
