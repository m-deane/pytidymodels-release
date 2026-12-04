#!/usr/bin/env python
"""
Simple Dashboard Test - Just verify it can start
"""

import sys
import pandas as pd
from pathlib import Path


def test_data_load():
    """Test loading data files"""
    print("=" * 60)
    print("Testing Data Loading")
    print("=" * 60 + "\n")

    base_path = Path("_md")

    try:
        # Load CSV files
        outputs = pd.read_csv(base_path / "outputs.csv")
        coefficients = pd.read_csv(base_path / "coefficients.csv")
        stats = pd.read_csv(base_path / "stats.csv")

        # Convert dates
        outputs["date"] = pd.to_datetime(outputs["date"])

        print(f"✓ Loaded outputs: {len(outputs):,} rows")
        print(f"✓ Loaded coefficients: {len(coefficients):,} rows")
        print(f"✓ Loaded stats: {len(stats):,} rows")

        # Check models
        unique_models = outputs["wflow_id"].nunique()
        print(f"✓ Found {unique_models} unique models")

        # List first 5 models
        models = sorted(outputs["wflow_id"].unique())[:5]
        print(f"\nFirst 5 models:")
        for i, model in enumerate(models, 1):
            print(f"  {i}. {model}")

        return outputs, coefficients, stats, True

    except Exception as e:
        print(f"❌ ERROR loading data: {e}")
        return None, None, None, False


def test_dashboard_creation():
    """Test creating dashboard app (without running)"""
    print("\n" + "=" * 60)
    print("Testing Dashboard Creation")
    print("=" * 60 + "\n")

    try:
        from py_visualize.dash import create_dashboard

        outputs, coefficients, stats, success = test_data_load()
        if not success:
            return False

        print("\nCreating dashboard app...")
        app = create_dashboard(
            outputs=outputs,
            coefficients=coefficients,
            stats=stats,
            title="Model Health Check WorkflowSets",
            debug=False,
        )

        print("✓ Dashboard app created successfully")
        print(f"✓ App type: {type(app)}")

        # Check for expected components
        if hasattr(app, "layout"):
            print("✓ App has layout")

        if hasattr(app, "callback_map"):
            num_callbacks = len(app.callback_map)
            print(f"✓ App has {num_callbacks} callbacks registered")

        return True

    except Exception as e:
        print(f"❌ ERROR creating dashboard: {e}")
        import traceback

        traceback.print_exc()
        return False


def main():
    """Run tests"""
    print("\n" + "=" * 60)
    print("Dashboard Test Suite - Simple Version")
    print("=" * 60 + "\n")

    # Test 1: Data loading
    outputs, coefficients, stats, data_ok = test_data_load()

    if not data_ok:
        print("\n❌ Data loading failed")
        return 1

    print("\n✓ Task #1 PARTIAL: Data loading successful")

    # Test 2: Dashboard creation
    dash_ok = test_dashboard_creation()

    if not dash_ok:
        print("\n❌ Dashboard creation failed")
        return 1

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print("✓ Data loading: PASSED")
    print("✓ Dashboard creation: PASSED")
    print("\nNote: Full browser testing requires manual launch")
    print("To launch dashboard manually:")
    print(
        '  python -c "from test_dashboard_playwright import launch_dashboard; launch_dashboard()"'
    )
    print("=" * 60 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
