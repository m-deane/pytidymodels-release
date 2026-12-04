"""
Regression tests for W1 (ultra-review 2026-06-12, High): racing fold-label collapse.

Mechanism of the bug
---------------------
During racing, every post-burn-in resample was evaluated by handing ``tune_grid``
a SINGLE-element resample list (``restore_rset(resamples, [resample_idx])``).
``tune_grid`` re-enumerates folds from 0, so it labelled that fold ``Fold01`` in
the ``.resample`` column REGARDLESS of the resample's true position. Consequences:

* ``tune_race_anova`` uses ``.resample`` as the repeated-measures **blocking
  factor** in its MixedLM. If every post-burn-in observation carries the same
  ``Fold01`` label, the model cannot separate within- from between-resample
  variance and the elimination decision is corrupted.
* ``tune_race_win_loss`` keys per-resample performance into a dict by
  ``.resample`` (``config_perf[config] = value``); colliding labels silently
  OVERWRITE earlier resamples' values, so most of the head-to-head record is
  thrown away.

The fix threads a ``fold_offset`` into ``tune_grid`` so the N-th racing
evaluation labels its fold ``Fold{N+1:02d}`` — its TRUE position — and the
blocking factor / win-loss key stays unique per real resample.

These tests pin the observable: across a completed race the collected
``.resample`` labels are DISTINCT and reach beyond ``Fold0{burn_in}`` instead of
collapsing onto ``Fold01``.
"""

import re

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.slow

from py_tune import (
    tune_race_anova,
    tune_race_win_loss,
    control_race,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------
def _make_dataset(n=240, seed=42):
    """A signal-bearing regression dataset so fits are real (not degenerate)."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x3 = rng.normal(size=n)
    y = 2.0 * x1 - 1.5 * x2 + 0.5 * x3 + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def _make_workflow():
    from py_workflows import workflow
    from py_parsnip import linear_reg

    return workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg())


def _make_resamples(data, n_folds):
    from py_rsample import vfold_cv

    return vfold_cv(data, v=n_folds)


def _fold_numbers(resample_labels):
    """Extract the integer NN from each 'FoldNN' label."""
    nums = set()
    for label in resample_labels:
        m = re.fullmatch(r"Fold(\d+)", str(label))
        if m:
            nums.add(int(m.group(1)))
    return nums


# A conservative race control: randomize=False makes the resample order
# deterministic (so the true fold positions are 1..n in order), and a tiny alpha
# keeps elimination conservative so the race actually walks PAST the burn-in
# resamples — which is exactly the regime where the old bug collapsed every fold
# label to Fold01.
def _conservative_control(burn_in=3, alpha=1e-6):
    return control_race(
        burn_in=burn_in,
        alpha=alpha,
        randomize=False,
        num_ties=10,
        verbose_elim=False,
    )


# ---------------------------------------------------------------------------
# 1. Direct labeling assertion (the core regression) — ANOVA blocking factor
# ---------------------------------------------------------------------------
def test_anova_post_burn_in_folds_have_distinct_labels():
    """tune_race_anova must label post-burn-in folds by their TRUE position.

    Before the fix, every resample evaluated after burn-in was labelled Fold01,
    so the set of distinct fold labels never grew past burn_in and the ANOVA
    blocking factor could not distinguish resamples.
    """
    n_folds = 8
    burn_in = 3
    data = _make_dataset()
    wf = _make_workflow()
    resamples = _make_resamples(data, n_folds=n_folds)

    ctrl = _conservative_control(burn_in=burn_in)
    grid = pd.DataFrame(
        {
            "penalty": [0.0, 0.01, 0.1],
            ".config": ["config_001", "config_002", "config_003"],
        }
    )

    results = tune_race_anova(wf, resamples, grid=grid, control=ctrl)

    labels = results.metrics[".resample"].unique()
    fold_nums = _fold_numbers(labels)

    # The blocking factor must distinguish more resamples than just the burn-in
    # set. With the bug, fold_nums == {1, 2, 3} forever (post-burn-in -> Fold01).
    assert max(fold_nums) > burn_in, (
        f"Post-burn-in folds collapsed onto early labels: saw {sorted(fold_nums)} "
        f"with burn_in={burn_in}. The .resample blocking factor is not unique per "
        f"resample (W1 regression)."
    )

    # Labels must be contiguous from Fold01 up to the deepest resample evaluated,
    # i.e. true positions, with no gaps and no duplicates-by-collapse.
    deepest = max(fold_nums)
    assert fold_nums == set(range(1, deepest + 1)), (
        f"Fold labels are not the contiguous true positions 1..{deepest}: " f"{sorted(fold_nums)}"
    )

    # And there must be at least burn_in + 1 distinct resamples represented
    # somewhere in the collected metrics (proves we got past burn-in).
    assert len(fold_nums) >= burn_in + 1


def test_anova_blocking_factor_groups_by_true_resample():
    """Each (config, fold) pair appears at most once — no collapse-induced
    duplication of a config within a single Fold label."""
    data = _make_dataset()
    wf = _make_workflow()
    resamples = _make_resamples(data, n_folds=8)

    ctrl = _conservative_control(burn_in=3)
    grid = pd.DataFrame(
        {
            "penalty": [0.0, 0.01, 0.1],
            ".config": ["config_001", "config_002", "config_003"],
        }
    )
    results = tune_race_anova(wf, resamples, grid=grid, control=ctrl)

    # For the optimisation metric, every (config, resample) cell should be unique.
    rmse = results.metrics[results.metrics["metric"] == "rmse"]
    dup = rmse.duplicated(subset=[".config", ".resample"]).sum()
    assert dup == 0, (
        f"{dup} duplicate (config, resample) rows found — distinct resamples were "
        f"collapsed onto a single Fold label, mis-specifying the blocking factor."
    )


# ---------------------------------------------------------------------------
# 2. win/loss no-overwrite
# ---------------------------------------------------------------------------
def test_win_loss_retains_one_entry_per_real_resample():
    """tune_race_win_loss must keep one win/loss record per real resample.

    The win/loss tally is built by grouping metrics on ``.resample`` and reading
    one value per config per group. With collapsed labels, multiple real
    resamples map to a single group and all but the last are silently dropped.
    Here we assert the surviving configs span DISTINCT resample labels beyond the
    burn-in window, i.e. the per-resample records were not overwritten.
    """
    n_folds = 8
    burn_in = 3
    data = _make_dataset()
    wf = _make_workflow()
    resamples = _make_resamples(data, n_folds=n_folds)

    ctrl = _conservative_control(burn_in=burn_in)
    grid = pd.DataFrame(
        {
            "penalty": [0.0, 0.01, 0.1],
            ".config": ["config_001", "config_002", "config_003"],
        }
    )

    results = tune_race_win_loss(wf, resamples, grid=grid, control=ctrl)

    rmse = results.metrics[results.metrics["metric"] == "rmse"]

    # No (config, resample) cell is duplicated -> distinct resamples were not
    # collapsed into a single key that overwrites prior records.
    dup = rmse.duplicated(subset=[".config", ".resample"]).sum()
    assert dup == 0, (
        f"{dup} duplicate (config, resample) rows — win/loss keys collapsed and "
        f"would overwrite earlier resamples' records (W1 regression)."
    )

    fold_nums = _fold_numbers(results.metrics[".resample"].unique())
    assert max(fold_nums) > burn_in, (
        f"win/loss race never recorded a resample past burn_in={burn_in}; labels "
        f"collapsed to {sorted(fold_nums)}."
    )

    # The deepest-surviving config should carry one row per real resample it was
    # evaluated on for the optimisation metric. Pick the config with the most
    # evaluations and assert its resample labels are all distinct (count == nunique).
    per_config = rmse.groupby(".config")[".resample"]
    counts = per_config.count()
    nuniques = per_config.nunique()
    # For every config, #rows == #distinct resample labels (no overwrite/dup).
    assert (counts == nuniques).all(), (
        "Some config has more rmse rows than distinct resample labels — distinct "
        "resamples collapsed onto one label."
    )
    # And the best-evaluated config spans more than the burn-in resamples.
    assert nuniques.max() > burn_in


# ---------------------------------------------------------------------------
# 3. End-to-end sanity — race still runs, eliminates, and selectors work
# ---------------------------------------------------------------------------
def test_anova_end_to_end_select_and_collect():
    """A larger grid should still eliminate some configs and remain usable."""
    data = _make_dataset(n=300)
    wf = _make_workflow()
    resamples = _make_resamples(data, n_folds=8)

    # Aggressive alpha so the race actually eliminates configs.
    ctrl = control_race(burn_in=2, alpha=0.3, randomize=False, verbose_elim=False)
    param_info = {"penalty": {"range": (0.0001, 1.0), "trans": "log"}}

    results = tune_race_anova(wf, resamples, param_info=param_info, grid=8, control=ctrl)

    assert results.method == "race_anova"
    assert not results.metrics.empty

    # collect_metrics + select_best must work on the combined results.
    collected = results.collect_metrics()
    assert not collected.empty

    best = results.select_best("rmse", maximize=False)
    assert "penalty" in best

    # Racing should have evaluated at least one config on fewer than all folds
    # (i.e. it eliminated something early) OR completed cleanly across folds.
    evals = results.metrics[results.metrics["metric"] == "rmse"]
    per_config_folds = evals.groupby(".config")[".resample"].nunique()
    assert per_config_folds.min() >= ctrl.burn_in
    # The fully-evaluated winner must reach beyond the burn-in resamples.
    assert per_config_folds.max() > ctrl.burn_in


def test_win_loss_end_to_end_select_and_collect():
    """Win/loss race end-to-end: completes, selectable, collectable."""
    data = _make_dataset(n=300)
    wf = _make_workflow()
    resamples = _make_resamples(data, n_folds=8)

    ctrl = control_race(burn_in=2, alpha=0.3, randomize=False, verbose_elim=False)
    param_info = {"penalty": {"range": (0.0001, 1.0), "trans": "log"}}

    results = tune_race_win_loss(wf, resamples, param_info=param_info, grid=6, control=ctrl)

    assert results.method == "race_win_loss"
    assert not results.metrics.empty

    collected = results.collect_metrics()
    assert not collected.empty

    best = results.select_best("rmse", maximize=False)
    assert "penalty" in best

    evals = results.metrics[results.metrics["metric"] == "rmse"]
    per_config_folds = evals.groupby(".config")[".resample"].nunique()
    assert per_config_folds.max() > ctrl.burn_in


# ---------------------------------------------------------------------------
# Unit-level proof that tune_grid honours fold_offset (the threaded fix)
# ---------------------------------------------------------------------------
def test_tune_grid_fold_offset_shifts_resample_labels():
    """tune_grid(fold_offset=k) labels its first fold Fold{k+1:02d}.

    This is the primitive the racing fix relies on: evaluating a single resample
    that truly sits at position k must yield label Fold{k+1}, not Fold01.
    """
    from py_tune import tune_grid

    data = _make_dataset(n=120)
    wf = _make_workflow()
    resamples = _make_resamples(data, n_folds=5)

    # Default (offset 0): first fold is Fold01.
    grid = pd.DataFrame({"penalty": [0.01], ".config": ["config_001"]})
    res0 = tune_grid(wf, resamples, grid=grid)
    assert _fold_numbers(res0.metrics[".resample"].unique()) == {1, 2, 3, 4, 5}

    # Offset by 4: the single passed fold should be labelled Fold05.
    from py_tune.racing import restore_rset

    single = restore_rset(resamples, [4])
    res_off = tune_grid(wf, single, grid=grid, fold_offset=4)
    assert _fold_numbers(res_off.metrics[".resample"].unique()) == {5}

    # Without the offset the same single fold collapses to Fold01 (the bug).
    res_bug = tune_grid(wf, single, grid=grid)
    assert _fold_numbers(res_bug.metrics[".resample"].unique()) == {1}
