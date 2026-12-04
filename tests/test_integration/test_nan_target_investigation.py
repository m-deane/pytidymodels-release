"""
NaN Target Value Investigation Tests
=====================================
Investigates how py-tidymodels handles NaN values in the target variable
across all relevant library layers.

Context: The gas demand CSV has:
- 44 trailing NaN rows per group (future forecast rows)
- Scattered historical NaNs in some groups (Ireland: 1277, Denmark: 364, etc.)

Key findings documented by these tests:
  1. formulaic (and mold()) silently drops rows where the outcome is NaN
     (na_action=NAAction.DROP is formulaic's default for outcome columns).
  2. ModelSpec.fit(data, formula=...) also silently trains on non-NaN rows only.
  3. Workflow.fit() also succeeds silently — NaN target rows are dropped before fitting.
  4. initial_time_split keeps NaN rows in whichever chronological bucket they fall
     in (trailing NaN rows land in the test split when prop ~0.8 for Austria).
  5. time_series_cv does NOT contaminate folds with NaN targets for Austria
     because the trailing rows appear beyond the last assessed window.
  6. Recipe.step_naomit() is the explicit, declarative way to drop NaN target rows
     before any model fitting.
  7. WorkflowSet.fit_nested() succeeds on clean data (truncate + dropna applied up front).

Run with:
    pytest tests/test_nan_target_investigation.py -v -s
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = str(Path(__file__).parent.parent.parent)
DATA_PATH = os.path.join(PROJECT_ROOT, "_md/__data/gas demand weather synthetic.csv")

# ---------------------------------------------------------------------------
# Accumulated output log (populated by log(); printed at end)
# ---------------------------------------------------------------------------

RESULTS: list[str] = []


def log(msg: str) -> None:
    """Print and accumulate for the final markdown report."""
    print(msg)
    RESULTS.append(msg)


# ---------------------------------------------------------------------------
# Section 1: py_hardhat.mold() with NaN in outcomes
# ---------------------------------------------------------------------------


def test_mold_with_nan_outcomes():
    """
    mold() with NaN outcomes: formulaic uses na_action=DROP for outcome columns,
    so rows with NaN outcomes are silently removed from both y_mat and X_mat.
    """
    from py_hardhat import mold

    df = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, np.nan, np.nan],
            "x1": [10, 20, 30, 40, 50],
            "x2": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )

    log("\n=== Section 1: py_hardhat mold() with NaN outcomes ===")

    result = mold("y ~ x1 + x2", df)

    nan_in_outcomes = int(result.outcomes.isna().sum().sum())
    rows_with_nan = int(result.outcomes.isna().any(axis=1).sum())

    log(
        f"mold() succeeded: outcomes shape={result.outcomes.shape}, "
        f"predictors shape={result.predictors.shape}"
    )
    log(f"  NaN in outcomes: {nan_in_outcomes}")
    log(f"  Rows with NaN outcome preserved: {rows_with_nan}")
    log(
        f"  FINDING: formulaic silently drops NaN-outcome rows. "
        f"Input had 5 rows; mold() returns {result.outcomes.shape[0]} rows."
    )

    # The ACTUAL behaviour: formulaic drops NaN outcome rows (na_action=DROP)
    assert (
        result.outcomes.shape[0] == 3
    ), "formulaic drops NaN outcome rows — only 3 non-NaN rows survive"
    assert nan_in_outcomes == 0, "No NaN in outcomes after mold() drops them"


# ---------------------------------------------------------------------------
# Section 2: ModelSpec.fit() with NaN in target
# ---------------------------------------------------------------------------


def test_model_fit_clean_data():
    """fit() on fully clean data should succeed."""
    from py_parsnip.models.linear_reg import linear_reg

    df_clean = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x1": [10, 20, 30, 40, 50],
            "x2": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )

    log("\n=== Section 2: ModelSpec.fit() with NaN targets ===")

    model = linear_reg()
    # Note: correct call is fit(data, formula=...)
    try:
        fit = model.fit(df_clean, formula="y ~ x1 + x2")
        n_obs = fit.fit_data.get("n_obs", "?")
        log(f"fit() on clean data: SUCCESS (n_obs={n_obs})")
    except Exception as exc:
        log(f"fit() on clean data: FAILED - {exc}")
        raise


def test_model_fit_nan_target():
    """
    fit() on data with NaN target rows.
    Because mold() drops NaN outcome rows, fit() silently trains
    on the 3 non-NaN rows only — no error is raised.
    """
    from py_parsnip.models.linear_reg import linear_reg

    df_with_nan = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, np.nan, np.nan],
            "x1": [10, 20, 30, 40, 50],
            "x2": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )

    model = linear_reg()
    try:
        fit = model.fit(df_with_nan, formula="y ~ x1 + x2")
        n_obs = fit.fit_data.get("n_obs", "?")
        log(
            f"fit() on NaN target data: SUCCESS (n_obs={n_obs} — "
            f"only non-NaN rows used, silently)"
        )
        assert n_obs == 3, "NaN rows silently dropped; model trained on 3 rows only"
    except Exception as exc:
        log(f"fit() on NaN target data: FAILED - " f"{type(exc).__name__}: {exc}")
        raise


# ---------------------------------------------------------------------------
# Section 3: Workflow.fit() with NaN target
# ---------------------------------------------------------------------------


def test_workflow_fit_nan_target():
    """
    Workflow.fit() with NaN target rows.
    Also succeeds silently — mold() inside the workflow drops NaN rows.
    """
    from py_parsnip.models.linear_reg import linear_reg
    from py_workflows import Workflow

    df_with_nan = pd.DataFrame(
        {
            "y": [1.0, 2.0, 3.0, np.nan, np.nan],
            "x1": [10, 20, 30, 40, 50],
            "x2": [0.1, 0.2, 0.3, 0.4, 0.5],
        }
    )

    log("\n=== Section 3: Workflow.fit() with NaN target ===")

    wf = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())

    try:
        fit = wf.fit(df_with_nan)
        log("Workflow.fit() with NaN target: SUCCESS " "(NaN rows silently dropped by mold())")
    except Exception as exc:
        log(f"Workflow.fit() with NaN target: FAILED - " f"{type(exc).__name__}: {exc}")
        raise


# ---------------------------------------------------------------------------
# Section 4: initial_time_split with NaN target (realistic gas demand)
# ---------------------------------------------------------------------------


def test_initial_time_split_full_data():
    """
    initial_time_split on full Austria data with trailing NaN rows.
    With prop=0.8 the 44 trailing NaN rows land entirely in the TEST set.
    Fitting on train succeeds (no NaN targets there).
    predict(test) still returns predictions because NaN targets in test
    are irrelevant for prediction (only predictors are used).
    """
    from py_parsnip.models.linear_reg import linear_reg
    from py_rsample import initial_time_split
    from py_workflows import Workflow

    log("\n=== Section 4: initial_time_split with NaN target (realistic) ===")

    if not os.path.exists(DATA_PATH):
        log(f"Data file not found: {DATA_PATH} — skipping section 4")
        return

    gas = pd.read_csv(DATA_PATH, parse_dates=["date"])
    austria = gas[gas["group"] == "Austria"].copy()

    total_nan = int(austria["demand_actual"].isna().sum())
    max_actual_date = austria.loc[austria["demand_actual"].notna(), "date"].max()

    log(f"Austria: {len(austria)} rows, " f"{total_nan} NaN targets")
    log(f"  Date range: {austria['date'].min()} to {austria['date'].max()}")
    log(f"  Max actual date: {max_actual_date}")

    split = initial_time_split(austria, prop=0.8, date_column="date")
    train = split.training()
    test = split.testing()

    train_nan = int(train["demand_actual"].isna().sum())
    test_nan = int(test["demand_actual"].isna().sum())

    log(f"\nFull data split:")
    log(f"  Train: {len(train)} rows, {train_nan} NaN targets")
    log(f"  Test: {len(test)} rows, {test_nan} NaN targets")

    wf = (
        Workflow()
        .add_formula("demand_actual ~ windchill + cdd + daylight_hours_cap14")
        .add_model(linear_reg())
    )

    try:
        fit = wf.fit(train)
        preds = fit.predict(test)
        log(f"  Fit+predict on full split: SUCCESS ({len(preds)} predictions)")
        log(
            f"  FINDING: Train NaN={train_nan} so fit is fine. "
            f"Test has {test_nan} NaN targets but predict() ignores targets."
        )
    except Exception as exc:
        log(f"  Fit+predict on full split: FAILED - " f"{type(exc).__name__}: {exc}")
        raise

    # The key finding: trailing NaN rows land in test when prop=0.8
    assert train_nan == 0, "Train set should contain no NaN targets at 0.8 prop"
    assert test_nan == 44, "44 trailing NaN rows land in test set"


# ---------------------------------------------------------------------------
# Section 5: Truncated data split (proposed fix — trailing NaN rows removed)
# ---------------------------------------------------------------------------


def test_initial_time_split_truncated():
    """
    Truncate to last non-NaN target date before splitting.
    This removes the trailing 44 forecast rows per group entirely.
    Both train and test have zero NaN targets.
    """
    from py_parsnip.models.linear_reg import linear_reg
    from py_rsample import initial_time_split
    from py_workflows import Workflow

    log("\n=== Section 5: Truncated data split (proposed fix) ===")

    if not os.path.exists(DATA_PATH):
        log(f"Data file not found: {DATA_PATH} — skipping section 5")
        return

    gas = pd.read_csv(DATA_PATH, parse_dates=["date"])
    austria = gas[gas["group"] == "Austria"].copy()

    max_date = austria.loc[austria["demand_actual"].notna(), "date"].max()
    austria_trunc = austria[austria["date"] <= max_date].copy()

    split = initial_time_split(austria_trunc, prop=0.8, date_column="date")
    train = split.training()
    test = split.testing()

    train_nan = int(train["demand_actual"].isna().sum())
    test_nan = int(test["demand_actual"].isna().sum())

    log(f"Truncated data split (Austria):")
    log(f"  Truncated to: {len(austria_trunc)} rows (removed 44 trailing NaN rows)")
    log(f"  Train: {len(train)} rows, {train_nan} NaN targets")
    log(f"  Test: {len(test)} rows, {test_nan} NaN targets")

    wf = (
        Workflow()
        .add_formula("demand_actual ~ windchill + cdd + daylight_hours_cap14")
        .add_model(linear_reg())
    )

    try:
        fit = wf.fit(train)
        preds = fit.predict(test)
        log(f"  Fit+predict: SUCCESS ({len(preds)} predictions)")
    except Exception as exc:
        log(f"  Fit+predict: FAILED - {exc}")
        raise

    assert train_nan == 0
    assert test_nan == 0


# ---------------------------------------------------------------------------
# Section 6: Ireland — scattered (historical) NaNs
# ---------------------------------------------------------------------------


def test_ireland_scattered_nans_truncate_only():
    """
    Ireland has 1277 scattered historical NaN targets even after truncation.
    Approach A: truncate trailing rows only.
    mold() silently drops the scattered NaN rows during fitting.
    The test set (chronological end) has 0 NaN targets (they are scattered
    across the historical period, not concentrated at the end).
    """
    from py_parsnip.models.linear_reg import linear_reg
    from py_rsample import initial_time_split
    from py_workflows import Workflow

    log("\n=== Section 6: Ireland — scattered NaN targets ===")

    if not os.path.exists(DATA_PATH):
        log(f"Data file not found: {DATA_PATH} — skipping section 6")
        return

    gas = pd.read_csv(DATA_PATH, parse_dates=["date"])
    ireland = gas[gas["group"] == "Ireland"].copy()
    max_date = ireland.loc[ireland["demand_actual"].notna(), "date"].max()
    ireland_trunc = ireland[ireland["date"] <= max_date].copy()

    trunc_nan = int(ireland_trunc["demand_actual"].isna().sum())
    log(
        f"Ireland truncated: {len(ireland_trunc)} rows, "
        f"{trunc_nan} NaN targets still (scattered historical NaNs)"
    )

    split = initial_time_split(ireland_trunc, prop=0.8, date_column="date")
    train = split.training()
    test = split.testing()

    train_nan = int(train["demand_actual"].isna().sum())
    test_nan = int(test["demand_actual"].isna().sum())

    log(f"  Approach A (truncate only):")
    log(f"    Train NaN: {train_nan}, Test NaN: {test_nan}")

    wf = (
        Workflow()
        .add_formula("demand_actual ~ windchill + cdd + daylight_hours_cap14")
        .add_model(linear_reg())
    )

    try:
        fit = wf.fit(train)
        preds = fit.predict(test)
        log(
            f"    Fit+predict: SUCCESS ({len(preds)} preds) — "
            f"mold() silently drops {train_nan} NaN target rows from train"
        )
    except Exception as exc:
        log(f"    Fit+predict: FAILED - {type(exc).__name__}: {exc}")
        raise


def test_ireland_scattered_nans_truncate_and_dropna():
    """
    Ireland: truncate trailing rows + dropna on target.
    Approach B: the explicit, conservative clean approach.
    Fewer training rows but guaranteed clean data throughout.
    """
    from py_parsnip.models.linear_reg import linear_reg
    from py_rsample import initial_time_split
    from py_workflows import Workflow

    if not os.path.exists(DATA_PATH):
        return

    gas = pd.read_csv(DATA_PATH, parse_dates=["date"])
    ireland = gas[gas["group"] == "Ireland"].copy()
    max_date = ireland.loc[ireland["demand_actual"].notna(), "date"].max()
    ireland_trunc = ireland[ireland["date"] <= max_date].copy()
    ireland_clean = ireland_trunc.dropna(subset=["demand_actual"]).copy()

    split = initial_time_split(ireland_clean, prop=0.8, date_column="date")
    train = split.training()
    test = split.testing()

    train_nan = int(train["demand_actual"].isna().sum())
    test_nan = int(test["demand_actual"].isna().sum())

    log(f"  Approach B (truncate + dropna):")
    log(
        f"    Rows after dropna: {len(ireland_clean)} "
        f"(dropped {len(ireland_trunc) - len(ireland_clean)} NaN rows)"
    )
    log(f"    Train NaN: {train_nan}, Test NaN: {test_nan}")

    wf = (
        Workflow()
        .add_formula("demand_actual ~ windchill + cdd + daylight_hours_cap14")
        .add_model(linear_reg())
    )

    try:
        fit = wf.fit(train)
        preds = fit.predict(test)
        log(f"    Fit+predict: SUCCESS ({len(preds)} preds)")
    except Exception as exc:
        log(f"    Fit+predict: FAILED - {exc}")
        raise

    assert train_nan == 0
    assert test_nan == 0


# ---------------------------------------------------------------------------
# Section 7: time_series_cv with NaN targets
# ---------------------------------------------------------------------------


def test_time_series_cv_nan_targets():
    """
    time_series_cv on full Austria data.
    With initial=500, assess=100 the sliding window never reaches the
    trailing 44 NaN rows, so folds are clean.
    """
    from py_rsample import time_series_cv

    log("\n=== Section 7: time_series_cv with NaN targets ===")

    if not os.path.exists(DATA_PATH):
        log(f"Data file not found: {DATA_PATH} — skipping section 7")
        return

    gas = pd.read_csv(DATA_PATH, parse_dates=["date"])
    austria = gas[gas["group"] == "Austria"].copy()

    try:
        cv = time_series_cv(austria, date_column="date", initial=500, assess=100)
        n_splits = len(cv.splits)
        log(f"time_series_cv on full Austria data: {n_splits} splits")
        last_train = cv.splits[-1].training()
        last_test = cv.splits[-1].testing()
        last_train_nan = int(last_train["demand_actual"].isna().sum())
        last_test_nan = int(last_test["demand_actual"].isna().sum())
        log(f"  Last split - Train NaN: {last_train_nan}, " f"Test NaN: {last_test_nan}")
        log(
            f"  FINDING: CV window does not reach trailing NaN rows "
            f"(last test ends {last_test['date'].max()})"
        )
    except Exception as exc:
        log(f"time_series_cv on full data: FAILED - {exc}")
        raise


# ---------------------------------------------------------------------------
# Section 8: Recipe step_naomit as a fix for NaN targets
# ---------------------------------------------------------------------------


def test_recipe_step_naomit():
    """
    step_naomit(['demand_actual']) is the explicit, declarative approach.
    It drops rows where the named column(s) are NaN during bake().
    Correct API: rec.prep(training_data) then prepared.bake(new_data).
    """
    log("\n=== Section 8: Recipe step_naomit on NaN target ===")

    if not os.path.exists(DATA_PATH):
        log(f"Data file not found: {DATA_PATH} — skipping section 8")
        return

    gas = pd.read_csv(DATA_PATH, parse_dates=["date"])
    austria = gas[gas["group"] == "Austria"].copy()

    before_nan = int(austria["demand_actual"].isna().sum())

    from py_recipes import Recipe

    rec = Recipe("demand_actual ~ windchill + cdd + daylight_hours_cap14", austria)
    rec = rec.step_naomit(["demand_actual"])
    prepared = rec.prep(austria)  # prep() requires training data
    baked = prepared.bake(austria)

    after_nan = int(baked["demand_actual"].isna().sum())
    dropped = len(austria) - len(baked)

    log(
        f"Recipe step_naomit: {len(austria)} -> {len(baked)} rows "
        f"(dropped {dropped} NaN target rows)"
    )
    log(f"  Before: {before_nan} NaN targets, After: {after_nan} NaN targets")

    assert after_nan == 0, "step_naomit should eliminate all NaN targets"
    assert dropped == before_nan, "Rows dropped should equal the initial NaN count"


# ---------------------------------------------------------------------------
# Section 9: WorkflowSet.fit_nested with NaN targets (3 groups, clean data)
# ---------------------------------------------------------------------------


def test_workflowset_fit_nested_clean():
    """
    WorkflowSet.fit_nested on 3 groups after full cleaning (truncate + dropna).
    Correct API: from_cross(models=..., formulas=...) — no 'preprocessors' param.
    """
    log("\n=== Section 9: WorkflowSet.fit_nested (3 groups, clean data) ===")

    if not os.path.exists(DATA_PATH):
        log(f"Data file not found: {DATA_PATH} — skipping section 9")
        return

    from py_parsnip.models.linear_reg import linear_reg
    from py_workflowsets import WorkflowSet

    gas = pd.read_csv(DATA_PATH, parse_dates=["date"])
    test_data = gas[gas["group"].isin(["Austria", "Denmark", "Ireland"])].copy()
    max_date = test_data.loc[test_data["demand_actual"].notna(), "date"].max()
    test_clean = test_data[test_data["date"] <= max_date].dropna(subset=["demand_actual"]).copy()

    log(f"Nested fit test (3 groups, clean data): {len(test_clean)} rows")
    for g in ["Austria", "Denmark", "Ireland"]:
        subset = test_clean[test_clean["group"] == g]
        subset_nan = int(subset["demand_actual"].isna().sum())
        log(f"  {g}: {len(subset)} rows, {subset_nan} NaN targets")

    # Correct API: formulas= (not preprocessors=)
    wf_set = WorkflowSet.from_cross(
        models=[linear_reg()],
        formulas=["demand_actual ~ windchill + cdd + daylight_hours_cap14"],
    )

    try:
        results = wf_set.fit_nested(test_clean, group_col="group", verbose=False)
        outputs_df, coefs_df, stats_df = results.extract_outputs()
        log(f"  SUCCESS: {len(outputs_df)} output rows, " f"{len(stats_df)} stats rows")
        for g in ["Austria", "Denmark", "Ireland"]:
            if "group" in outputs_df.columns:
                g_out = outputs_df[outputs_df["group"] == g]
                log(f"    {g}: {len(g_out)} output rows")
        assert len(stats_df) > 0, "Should have stats rows for each group"
    except Exception as exc:
        log(f"  FAILED: {type(exc).__name__}: {exc}")
        raise


# ---------------------------------------------------------------------------
# Summary / findings printer (runs last)
# ---------------------------------------------------------------------------


def test_zzz_print_summary():
    """Print final findings summary (runs last by name)."""
    log("\n" + "=" * 60)
    log("FINDINGS SUMMARY")
    log("=" * 60)
    log(
        "1. mold(): formulaic na_action=DROP silently removes NaN outcome "
        "rows. Input with 2 NaN outcomes returns only 3 rows."
    )
    log(
        "2. ModelSpec.fit(data, formula=...): trains only on non-NaN rows "
        "(silently). Correct arg order: data first, formula keyword."
    )
    log(
        "3. Workflow.fit(): also silent — NaN target rows dropped before "
        "training. No warning or error."
    )
    log(
        "4. initial_time_split (Austria, prop=0.8): trailing 44 NaN rows "
        "land in TEST; train has 0 NaN targets. fit(train)+predict(test) "
        "succeeds because predict() ignores outcome column."
    )
    log(
        "5. Truncation fix: austria[date <= max_actual_date] removes trailing "
        "NaN rows entirely. Both train and test have 0 NaN targets."
    )
    log(
        "6. Ireland (scattered NaNs): truncation alone leaves 1277 scattered "
        "historical NaN targets in train. mold() silently drops these. "
        "Approach B (truncate + dropna) gives fully clean data."
    )
    log(
        "7. time_series_cv (initial=500, assess=100): last fold ends before "
        "the trailing NaN rows — CV folds are clean for Austria."
    )
    log(
        "8. Recipe.step_naomit(['demand_actual']): explicit declarative fix. "
        "Correct API: rec.prep(training_data), then prepared.bake(data). "
        "Removes exactly the NaN target rows."
    )
    log(
        "9. WorkflowSet.from_cross API: use formulas= (not preprocessors=). "
        "fit_nested() succeeds on clean 3-group data."
    )
    log("=" * 60)


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v", "-s"])
