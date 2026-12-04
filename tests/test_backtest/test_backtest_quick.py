#!/usr/bin/env python3
"""
Quick manual test of backtesting functionality.

This script tests the core backtesting functionality without pytest.
Run directly: python tests/test_backtest/test_backtest_quick.py

Issues to look for:
1. Constant predictions (all same value) - indicates model fitting issue
2. All RMSE values identical across folds - indicates data not varying
3. Empty training/test sets - indicates VintageCV split issue
4. Latest vintage having only 1 observation - common notebook mistake
"""

import sys
from pathlib import Path
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np


def print_header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def print_result(success, message):
    status = "✓" if success else "✗"
    print(f"   {status} {message}")


def check_imports():
    """Test that all required modules can be imported."""
    print_header("TEST 1: Module Imports")

    modules = []
    try:
        from py_backtest import (
            VintageCV,
            create_vintage_data,
            validate_vintage_data,
            BacktestResults,
        )

        modules.append(("py_backtest core", True))
    except ImportError as e:
        modules.append(("py_backtest core", False, str(e)))

    try:
        from py_backtest.vintage_utils import select_vintage

        modules.append(("select_vintage", True))
    except ImportError as e:
        modules.append(("select_vintage", False, str(e)))

    try:
        from py_workflowsets import WorkflowSet

        modules.append(("WorkflowSet", True))
    except ImportError as e:
        modules.append(("WorkflowSet", False, str(e)))

    try:
        from py_workflows import workflow

        modules.append(("workflow", True))
    except ImportError as e:
        modules.append(("workflow", False, str(e)))

    try:
        from py_parsnip import linear_reg

        modules.append(("linear_reg", True))
    except ImportError as e:
        modules.append(("linear_reg", False, str(e)))

    try:
        from py_yardstick import metric_set, rmse, mae

        modules.append(("metrics", True))
    except ImportError as e:
        modules.append(("metrics", False, str(e)))

    all_passed = True
    for item in modules:
        if len(item) == 2:
            print_result(item[1], f"{item[0]} imported")
        else:
            print_result(False, f"{item[0]} failed: {item[2]}")
            all_passed = False

    return all_passed


def check_create_vintage_data():
    """Test create_vintage_data() function."""
    print_header("TEST 2: create_vintage_data()")

    from py_backtest import create_vintage_data

    np.random.seed(42)
    base_data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=36, freq="MS"),
            "y": np.random.randn(36) * 10 + 100,
            "x": np.random.randn(36) * 5 + 50,
        }
    )

    vintage_df = create_vintage_data(base_data, "date", n_revisions=3)

    # Check row count
    expected_rows = len(base_data) * 3
    row_check = len(vintage_df) == expected_rows
    print_result(row_check, f"Row count: {len(vintage_df)} (expected {expected_rows})")

    # Check columns
    has_asof = "as_of_date" in vintage_df.columns
    print_result(has_asof, f"Has as_of_date column: {has_asof}")

    # Check chronology
    invalid = vintage_df[vintage_df["as_of_date"] < vintage_df["date"]]
    chrono_ok = len(invalid) == 0
    print_result(chrono_ok, f"Chronology valid (as_of_date >= date): {chrono_ok}")

    # Check final revision matches original
    final_vintages = vintage_df.groupby("date").last().reset_index()
    final_match = np.allclose(final_vintages["y"].values, base_data["y"].values)
    print_result(final_match, f"Final revision matches original: {final_match}")

    print(f"\n   Sample vintage data:")
    print(vintage_df.head(9).to_string(index=False))

    return row_check and has_asof and chrono_ok and final_match, vintage_df


def check_select_vintage():
    """Test select_vintage() function."""
    print_header("TEST 3: select_vintage()")

    from py_backtest.vintage_utils import select_vintage

    # Create data with known vintage values
    rows = []
    for i, date in enumerate(pd.date_range("2020-01-01", periods=6, freq="MS")):
        for v, offset in enumerate([30, 60, 90]):
            rows.append(
                {
                    "date": date,
                    "as_of_date": date + pd.Timedelta(days=offset),
                    "value": i * 10 + v,  # Distinct values per vintage
                }
            )

    vintage_data = pd.DataFrame(rows)

    # Test 1: Select as of mid-year
    vintage_date = pd.Timestamp("2020-06-15")
    selected = select_vintage(
        vintage_data, "as_of_date", "date", vintage_date=vintage_date, vintage_selection="latest"
    )

    # All as_of_dates should be <= vintage_date
    no_future = (selected["as_of_date"] <= vintage_date).all()
    print_result(no_future, f"No future data leakage: {no_future}")

    # Should have one row per date
    unique_dates = selected["date"].is_unique
    print_result(unique_dates, f"One row per observation: {unique_dates}")

    # Test 2: Select very recent vintage
    recent_date = pd.Timestamp("2020-04-15")
    recent_selected = select_vintage(
        vintage_data, "as_of_date", "date", vintage_date=recent_date, vintage_selection="latest"
    )

    # For Jan 2020, should have vintage 3 (as_of Apr 1)
    jan_row = recent_selected[recent_selected["date"] == pd.Timestamp("2020-01-01")]
    correct_vintage = len(jan_row) == 1 and jan_row["value"].iloc[0] == 2  # i=0, v=2
    print_result(correct_vintage, f"Selects most recent available vintage: {correct_vintage}")

    return no_future and unique_dates and correct_vintage


def check_vintage_cv():
    """Test VintageCV class."""
    print_header("TEST 4: VintageCV")

    from py_backtest import VintageCV, create_vintage_data

    np.random.seed(42)
    base_data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=48, freq="MS"),
            "y": np.random.randn(48) * 10 + 100,
            "x": np.random.randn(48) * 5 + 50,
        }
    )

    vintage_df = create_vintage_data(base_data, "date", n_revisions=3)

    cv = VintageCV(
        vintage_df,
        "as_of_date",
        "date",
        initial="12 months",
        assess="3 months",
        skip="3 months",
        future_predictors="first_release",
    )

    print(f"   Created {len(cv)} CV splits")

    all_ok = True
    for i, split in enumerate(cv.splits):
        info = split.get_vintage_info()
        train = split.training()
        test = split.testing()

        # Check for data
        has_train = len(train) > 0
        has_test = len(test) > 0

        # Check no overlap
        no_overlap = info["test_start"] > info["training_end"]

        # Check no data leakage in training
        no_leakage = train["date"].max() <= info["training_end"]

        split_ok = has_train and has_test and no_overlap and no_leakage
        all_ok = all_ok and split_ok

        status = "✓" if split_ok else "✗"
        print(
            f"   {status} Split {i+1}: train={len(train)}, test={len(test)}, "
            f"dates={info['training_start'].date()} to {info['test_end'].date()}"
        )

        if not split_ok:
            if not has_train:
                print(f"      ERROR: Empty training set!")
            if not has_test:
                print(f"      ERROR: Empty test set!")
            if not no_overlap:
                print(f"      ERROR: Train/test overlap!")
            if not no_leakage:
                print(f"      ERROR: Data leakage in training!")

    return all_ok, cv, vintage_df


def check_workflowset_backtests(cv, vintage_df):
    """Test WorkflowSet.fit_backtests()."""
    print_header("TEST 5: WorkflowSet.fit_backtests()")

    from py_workflowsets import WorkflowSet
    from py_workflows import workflow
    from py_parsnip import linear_reg
    from py_yardstick import metric_set, rmse, mae

    wf = workflow().add_formula("y ~ x").add_model(linear_reg())
    wf_set = WorkflowSet.from_workflows([wf], ids=["linear"])

    print(f"   Running backtest with {len(cv)} folds...")

    try:
        results = wf_set.fit_backtests(cv, metrics=metric_set(rmse, mae))
        print_result(True, "fit_backtests() completed")
    except Exception as e:
        print_result(False, f"fit_backtests() failed: {e}")
        import traceback

        traceback.print_exc()
        return False

    # Check metrics
    metrics = results.collect_metrics()
    has_metrics = len(metrics) > 0
    print_result(has_metrics, f"Collected {len(metrics)} metric rows")

    if has_metrics:
        print(f"\n   Metrics summary:")
        print(metrics.to_string(index=False))

    # Check for constant RMSE (potential issue)
    rmse_values = metrics[metrics["metric"] == "rmse"]["value"].values
    if len(rmse_values) > 1:
        rmse_varies = len(set(rmse_values.round(6))) > 1
        print_result(rmse_varies, f"RMSE varies across folds: {rmse_varies}")
        if not rmse_varies:
            print("      WARNING: Identical RMSE across folds may indicate an issue!")

    # Check predictions
    preds = results.collect_predictions()
    if len(preds) > 0 and ".pred" in preds.columns:
        pred_std = preds[".pred"].std()
        preds_vary = pred_std > 0.001
        print_result(preds_vary, f"Predictions vary (std={pred_std:.4f})")
        if not preds_vary:
            print("      WARNING: Constant predictions indicate model fitting issue!")
    else:
        print("   (No predictions collected)")

    return has_metrics


def check_refinery_margins():
    """Test with refinery margins data if available."""
    print_header("TEST 6: Refinery Margins Data")

    data_path = str(Path(__file__).parent.parent.parent / "_md/__data/refinery_margins.csv")

    if not os.path.exists(data_path):
        print("   SKIPPED: refinery_margins.csv not found")
        return True

    from py_backtest import create_vintage_data, VintageCV
    from py_workflowsets import WorkflowSet
    from py_workflows import workflow
    from py_parsnip import linear_reg
    from py_yardstick import metric_set, rmse

    # Load data
    df = pd.read_csv(data_path, parse_dates=["date"])
    print(f"   Loaded {len(df)} rows, {df['country'].nunique()} countries")
    print(f"   Date range: {df['date'].min().date()} to {df['date'].max().date()}")

    # Check if it already has vintage structure
    has_asof = "as_of_date" in df.columns
    if has_asof:
        print("   Data already has as_of_date column (vintage data)")
    else:
        print("   Creating synthetic vintages...")

    # Filter to single country
    df_germany = df[df["country"] == "Germany"].copy()
    print(f"   Filtered to Germany: {len(df_germany)} rows")

    if not has_asof:
        vintage_df = create_vintage_data(df_germany, "date", n_revisions=3)
        print(f"   Created vintage data: {len(vintage_df)} rows")
    else:
        vintage_df = df_germany

    # Create CV and test
    try:
        cv = VintageCV(
            vintage_df,
            "as_of_date",
            "date",
            initial="3 years",
            assess="6 months",
            skip="6 months",
            slice_limit=3,
            future_predictors="first_release",
        )
        print_result(True, f"VintageCV created with {len(cv)} splits")

        # Run backtest
        wf = (
            workflow().add_formula("brent_cracking_nw_europe ~ brent + wti").add_model(linear_reg())
        )
        wf_set = WorkflowSet.from_workflows([wf], ids=["margins"])

        results = wf_set.fit_backtests(cv, metrics=metric_set(rmse))
        metrics = results.collect_metrics()

        print_result(True, f"Backtest completed, {len(metrics)} metrics")
        print(f"\n   RMSE values: {metrics[metrics['metric'] == 'rmse']['value'].tolist()}")

        return True

    except Exception as e:
        print_result(False, f"Failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def check_common_notebook_mistake():
    """Test for the common notebook mistake of selecting latest vintage incorrectly."""
    print_header("TEST 7: Common Notebook Mistake Detection")

    from py_backtest import create_vintage_data
    from py_backtest.vintage_utils import select_vintage

    np.random.seed(42)
    base_data = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=24, freq="MS"),
            "y": np.random.randn(24) * 10 + 100,
            "x": np.random.randn(24) * 5 + 50,
        }
    )

    vintage_df = create_vintage_data(base_data, "date", n_revisions=3)

    # WRONG way (common notebook mistake)
    latest_asof = vintage_df["as_of_date"].max()
    wrong_latest = vintage_df[vintage_df["as_of_date"] == latest_asof]

    # CORRECT way
    correct_latest = select_vintage(
        vintage_df,
        "as_of_date",
        "date",
        vintage_date=pd.Timestamp.now(),
        vintage_selection="latest",
    )

    print(f"   WRONG method (as_of_date == max):")
    print(f"      Rows returned: {len(wrong_latest)}")
    print(f"      Dates covered: {wrong_latest['date'].min()} to {wrong_latest['date'].max()}")

    print(f"\n   CORRECT method (select_vintage):")
    print(f"      Rows returned: {len(correct_latest)}")
    print(f"      Dates covered: {correct_latest['date'].min()} to {correct_latest['date'].max()}")

    wrong_is_bad = len(wrong_latest) < len(base_data) / 2
    correct_is_good = len(correct_latest) == len(base_data)

    if wrong_is_bad:
        print_result(True, "WRONG method detected as problematic (few rows)")
    else:
        print_result(False, "WRONG method not detected - may be OK for this data")

    print_result(correct_is_good, f"CORRECT method returns all observations: {correct_is_good}")

    return correct_is_good


def main():
    print("\n" + "=" * 70)
    print("PY-BACKTEST COMPREHENSIVE FUNCTIONALITY TEST")
    print("=" * 70)

    results = {}

    # Test 1: Imports
    results["imports"] = check_imports()
    if not results["imports"]:
        print("\n\nFATAL: Import tests failed. Cannot continue.")
        return False

    # Test 2: create_vintage_data
    success, vintage_df = check_create_vintage_data()
    results["create_vintage_data"] = success

    # Test 3: select_vintage
    results["select_vintage"] = check_select_vintage()

    # Test 4: VintageCV
    success, cv, vintage_df = check_vintage_cv()
    results["vintage_cv"] = success

    # Test 5: WorkflowSet.fit_backtests
    results["fit_backtests"] = check_workflowset_backtests(cv, vintage_df)

    # Test 6: Refinery margins
    results["refinery_margins"] = check_refinery_margins()

    # Test 7: Common notebook mistake
    results["notebook_mistake"] = check_common_notebook_mistake()

    # Summary
    print_header("SUMMARY")

    all_passed = True
    for name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"   {status}: {name}")
        all_passed = all_passed and passed

    print("\n" + "=" * 70)
    if all_passed:
        print("ALL TESTS PASSED")
    else:
        print("SOME TESTS FAILED - See above for details")
    print("=" * 70 + "\n")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
