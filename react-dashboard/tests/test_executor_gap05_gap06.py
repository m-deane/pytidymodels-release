"""Regression tests for GAP-05 (genetic_rl recipe step) and GAP-06 (multi-alpha
conformal sweep) in the dashboard workflow executor.

GAP-05: the notebook-09 RL-guided feature selection step (`step_select_genetic_rl`)
must be dispatched by the executor — building a real ``StepSelectGeneticRL`` and
adding it to the recipe — so RL-guided selection runs from the dashboard.

GAP-06: the executor must accept a multi-alpha conformal sweep
(`conformal_alphas=[0.05, 0.1, 0.2]`, as demonstrated in notebook 06) and resolve
it into a clean, validated, sorted list — while remaining backward compatible with
the legacy single `conformal_alpha`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import WorkflowExecutor  # noqa: E402

# The dataclass the dispatcher must construct for GAP-05.
from py_recipes.steps import StepSelectGeneticRL  # noqa: E402


def _write_csv(tmp_path, n=120):
    np.random.seed(0)
    df = pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.random.rand(n) * 5,
            "x3": np.random.randn(n) * 2,
            "y": np.random.randn(n) + 3,
            "date": pd.date_range("2020-01-01", periods=n, freq="D"),
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _make_executor(tmp_path, config):
    path = _write_csv(tmp_path)
    return WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)


def _recipe_config(step_type, params=None, columns=None):
    return {
        "name": "r1",
        "steps": [
            {"type": step_type, "params": params or {}, "columns": columns or {}},
        ],
    }


# ---------------------------------------------------------------------------
# GAP-05: step_select_genetic_rl dispatch
# ---------------------------------------------------------------------------


class TestGeneticRLDispatch:
    def test_genetic_rl_step_is_dispatched(self, tmp_path):
        """The RL-guided selection step must be constructed and added to the
        recipe (not silently dropped) with sane GA defaults.

        Construction does not require PyTorch; torch is only needed at prep()
        when RL training is enabled. We keep training off so the dispatch is
        fast and dependency-free.
        """
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_select_genetic_rl",
                {
                    "top_n": 2,
                    "generations": 3,
                    "population_size": 8,
                    "cv_folds": 2,
                    "rl_offline_train": False,
                    "rl_online_train": False,
                },
            )
        )
        assert len(recipe.steps) == 1
        assert not getattr(ex, "_skipped_steps", [])
        step = recipe.steps[0]
        assert isinstance(step, StepSelectGeneticRL)
        # The underlying GA must be wired from ga_config with the workflow outcome.
        assert step.ga_config.get("outcome") == "y"
        assert step.ga_config.get("top_n") == 2
        # RL training must remain off (we disabled it above) so the dispatch is
        # torch-independent.
        assert step.rl_offline_train is False
        assert step.rl_online_train is False
        # RL training requires sequential GA evaluation.
        assert step.ga_config.get("n_jobs") == 1

    def test_genetic_rl_alias_dispatched(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_select_genetic_reinforcement",
                {"rl_offline_train": False, "rl_online_train": False},
            )
        )
        assert len(recipe.steps) == 1
        assert isinstance(recipe.steps[0], StepSelectGeneticRL)

    def test_genetic_rl_rl_hyperparams_threaded(self, tmp_path):
        """RL-specific knobs from the UI must reach the step."""
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_select_genetic_rl",
                {
                    "rl_offline_train": False,
                    "rl_online_train": False,
                    "rl_offline_algorithm": "iql",
                    "rl_offline_epochs": 7,
                    "rl_replay_buffer_size": 1234,
                    "rl_importance_method": "none",
                    "rl_seed": 99,
                },
            )
        )
        step = recipe.steps[0]
        assert step.rl_offline_algorithm == "iql"
        assert step.rl_offline_epochs == 7
        assert step.rl_replay_buffer_size == 1234
        assert step.rl_importance_method == "none"
        assert step.rl_seed == 99


# ---------------------------------------------------------------------------
# GAP-06: multi-alpha conformal sweep resolution
# ---------------------------------------------------------------------------


class TestConformalAlphaResolution:
    def test_single_alpha_legacy(self):
        out = WorkflowExecutor._resolve_conformal_alphas({"conformal_alpha": 0.1})
        assert out == [0.1]

    def test_default_when_absent(self):
        out = WorkflowExecutor._resolve_conformal_alphas({})
        assert out == [0.05]

    def test_multi_alpha_sweep(self):
        out = WorkflowExecutor._resolve_conformal_alphas(
            {"conformal_alphas": [0.05, 0.1, 0.2]}
        )
        assert out == [0.05, 0.1, 0.2]

    def test_list_takes_precedence_over_single(self):
        out = WorkflowExecutor._resolve_conformal_alphas(
            {"conformal_alpha": 0.5, "conformal_alphas": [0.2, 0.1]}
        )
        # de-duplicated, sorted ascending; single value ignored.
        assert out == [0.1, 0.2]

    def test_sorted_and_deduped(self):
        out = WorkflowExecutor._resolve_conformal_alphas(
            {"conformal_alphas": [0.2, 0.05, 0.1, 0.1, 0.05]}
        )
        assert out == [0.05, 0.1, 0.2]

    def test_out_of_range_dropped(self):
        out = WorkflowExecutor._resolve_conformal_alphas(
            {"conformal_alphas": [0.0, 1.0, 1.5, -0.1, 0.1]}
        )
        assert out == [0.1]

    def test_non_numeric_dropped(self):
        out = WorkflowExecutor._resolve_conformal_alphas(
            {"conformal_alphas": ["abc", None, 0.15]}
        )
        assert out == [0.15]

    def test_all_invalid_falls_back_to_default(self):
        out = WorkflowExecutor._resolve_conformal_alphas(
            {"conformal_alphas": [2.0, "nope", None]}
        )
        assert out == [0.05]

    def test_scalar_alphas_coerced_to_list(self):
        out = WorkflowExecutor._resolve_conformal_alphas({"conformal_alphas": 0.2})
        assert out == [0.2]
