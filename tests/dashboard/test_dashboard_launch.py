#!/usr/bin/env python
"""
Dashboard Launch and Test Script
Tests the Model Health Check Dashboard startup and basic functionality
"""

import sys
import pandas as pd
import subprocess
import time
from pathlib import Path


def load_test_data():
    """Load test data files from _md directory"""
    base_path = Path(__file__).parent / "_md"

    print("Loading test data...")

    # Load CSV files
    outputs = pd.read_csv(base_path / "outputs.csv")
    coefficients = pd.read_csv(base_path / "coefficients.csv")
    stats = pd.read_csv(base_path / "stats.csv")

    # Convert date columns
    outputs["date"] = pd.to_datetime(outputs["date"])

    print(f"✓ Loaded outputs: {len(outputs)} rows")
    print(f"✓ Loaded coefficients: {len(coefficients)} rows")
    print(f"✓ Loaded stats: {len(stats)} rows")

    # Check for unique models
    unique_models = outputs["wflow_id"].nunique()
    print(f"✓ Found {unique_models} unique models")

    return outputs, coefficients, stats


def launch_dashboard_background(port=8082):
    """Launch dashboard in background process"""
    script = f"""
import pandas as pd
from py_visualize.dash import run_dashboard
from pathlib import Path

base_path = Path('_md')
outputs = pd.read_csv(base_path / 'outputs.csv')
coefficients = pd.read_csv(base_path / 'coefficients.csv')
stats = pd.read_csv(base_path / 'stats.csv')

outputs['date'] = pd.to_datetime(outputs['date'])

run_dashboard(
    outputs=outputs,
    coefficients=coefficients,
    stats=stats,
    processed_data=None,
    cv_results=None,
    title="Model Health Check WorkflowSets",
    port={port},
    debug=True
)
"""

    # Write temporary launch script
    script_path = Path("_temp_dashboard_launch.py")
    script_path.write_text(script)

    print(f"\n{'='*60}")
    print(f"  Launching Dashboard on port {port}")
    print(f"{'='*60}\n")

    # Launch in background
    process = subprocess.Popen(
        [sys.executable, str(script_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Wait for startup
    print("Waiting for dashboard to start...")
    time.sleep(5)

    # Check if process is still running
    if process.poll() is not None:
        stdout, stderr = process.communicate()
        print("ERROR: Dashboard failed to start!")
        print(f"STDOUT: {stdout}")
        print(f"STDERR: {stderr}")
        return None

    print(f"✓ Dashboard started (PID: {process.pid})")
    print(f"✓ URL: http://127.0.0.1:{port}")

    return process


def main():
    """Main test execution"""
    try:
        # Load and validate data
        outputs, coefficients, stats = load_test_data()

        # Launch dashboard
        process = launch_dashboard_background(port=8082)

        if process is None:
            print("\n❌ FAILED: Dashboard did not start")
            return 1

        print("\n✓ Task #1 COMPLETE: Dashboard launched successfully")
        print(f"\nDashboard is running at http://127.0.0.1:8082")
        print(f"Process PID: {process.pid}")
        print("\nTo stop the dashboard, run:")
        print(f"  kill {process.pid}")

        # Keep script running
        print("\nPress Ctrl+C to stop the dashboard and exit...")
        try:
            process.wait()
        except KeyboardInterrupt:
            print("\nStopping dashboard...")
            process.terminate()
            process.wait()
            print("✓ Dashboard stopped")

        return 0

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
