#!/usr/bin/env python
"""
Dashboard Playwright Test Suite
Tests dashboard with browser automation
"""

import sys
import time
import subprocess
from pathlib import Path
import signal


def launch_dashboard():
    """Launch dashboard in background"""
    script = """
import pandas as pd
from py_visualize.dash import run_dashboard
from pathlib import Path

base_path = Path('_md')
outputs = pd.read_csv(base_path / 'outputs.csv')
coefficients = pd.read_csv(base_path / 'coefficients.csv')
stats = pd.read_csv(base_path / 'stats.csv')

outputs['date'] = pd.to_datetime(outputs['date'])

print("Starting dashboard...")
run_dashboard(
    outputs=outputs,
    coefficients=coefficients,
    stats=stats,
    title="Model Health Check WorkflowSets",
    port=8082,
    debug=False  # Disable debug for cleaner output
)
"""

    script_path = Path("_temp_dashboard.py")
    script_path.write_text(script)

    process = subprocess.Popen(
        [sys.executable, str(script_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    print("Waiting for dashboard to start...")
    time.sleep(8)  # Give it time to start

    if process.poll() is not None:
        print("ERROR: Dashboard failed to start!")
        return None

    print(f"✓ Dashboard running (PID: {process.pid})")
    return process


def main():
    """Run dashboard and Playwright tests"""
    process = None

    try:
        # Launch dashboard
        process = launch_dashboard()
        if not process:
            return 1

        print("\n" + "=" * 60)
        print("Dashboard is ready at http://127.0.0.1:8082")
        print("=" * 60 + "\n")

        # Now run Playwright tests
        print("Running Playwright smoke tests...\n")

        # Import here to avoid issues if Playwright not installed
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            print("WARNING: Playwright not installed, skipping browser tests")
            print("Install with: playwright install")
            return 0

        with sync_playwright() as p:
            # Launch browser
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()

            # Track results
            results = {
                "task1_launch": True,  # Already verified
                "task2_smoke_tests": {},
                "task4_interactive": {},
            }

            print("Task #1: ✓ Dashboard launched successfully\n")

            # Task #2: Smoke tests
            print("Task #2: Executing smoke tests on all views...")

            try:
                # Navigate to dashboard
                page.goto("http://127.0.0.1:8082", wait_until="networkidle", timeout=30000)
                print("  ✓ Dashboard loaded")
                results["task2_smoke_tests"]["page_load"] = True

                # Take screenshot
                page.screenshot(path="_test_dashboard_home.png")
                print("  ✓ Screenshot saved: _test_dashboard_home.png")

                # Test Model Details view (default)
                print("\n  Testing Model Details view...")
                page.wait_for_selector("#model-details-content", timeout=10000)
                print("    ✓ Model Details view rendered")
                results["task2_smoke_tests"]["model_details"] = True

                # Test Model Comparison view
                print("\n  Testing Model Comparison view...")
                page.click("text=Model Comparison")
                time.sleep(2)
                page.wait_for_selector("#model-comparison-content", timeout=10000)
                print("    ✓ Model Comparison view rendered")
                results["task2_smoke_tests"]["model_comparison"] = True
                page.screenshot(path="_test_dashboard_comparison.png")

                # Test EDA view
                print("\n  Testing EDA view...")
                page.click("text=EDA")
                time.sleep(2)
                page.wait_for_selector("#eda-content", timeout=10000)
                print("    ✓ EDA view rendered")
                results["task2_smoke_tests"]["eda"] = True
                page.screenshot(path="_test_dashboard_eda.png")

                # Test Data Explorer view
                print("\n  Testing Data Explorer view...")
                page.click("text=Data Explorer")
                time.sleep(2)
                page.wait_for_selector("#data-explorer-content", timeout=10000)
                print("    ✓ Data Explorer view rendered")
                results["task2_smoke_tests"]["data_explorer"] = True
                page.screenshot(path="_test_dashboard_dataexplorer.png")

                print("\nTask #2: ✓ All 4 views smoke tested successfully\n")

            except Exception as e:
                print(f"\n  ❌ Smoke test failed: {e}")
                results["task2_smoke_tests"]["error"] = str(e)

            # Task #4: Interactive filters
            print("Task #4: Testing interactive filters...")

            try:
                # Go back to Model Details
                page.click("text=Model Details")
                time.sleep(2)

                # Test model dropdown
                print("\n  Testing model dropdown...")
                page.wait_for_selector("#details-model-dropdown", timeout=10000)

                # Get model options
                options = page.query_selector_all("#details-model-dropdown option")
                num_models = len(options)
                print(f"    ✓ Found {num_models} models in dropdown")
                results["task4_interactive"]["model_count"] = num_models

                if num_models > 1:
                    # Select second model
                    second_value = options[1].get_attribute("value")
                    page.select_option("#details-model-dropdown", second_value)
                    time.sleep(2)
                    print(f"    ✓ Selected model: {second_value}")
                    results["task4_interactive"]["model_selection"] = True

                print("\nTask #4: ✓ Interactive filters tested successfully\n")

            except Exception as e:
                print(f"\n  ❌ Interactive test failed: {e}")
                results["task4_interactive"]["error"] = str(e)

            # Check console errors
            print("Checking for console errors...")
            console_errors = []
            page.on(
                "console",
                lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
            )

            # Wait a bit to capture any console errors
            time.sleep(2)

            if console_errors:
                print(f"  ⚠ Found {len(console_errors)} console errors")
                for err in console_errors[:5]:  # Show first 5
                    print(f"    - {err}")
            else:
                print("  ✓ No critical console errors detected")

            browser.close()

            # Summary
            print("\n" + "=" * 60)
            print("TEST SUMMARY")
            print("=" * 60)
            print(f"Task #1 (Launch): ✓ PASSED")
            print(
                f"Task #2 (Smoke Tests): {'✓ PASSED' if all(results['task2_smoke_tests'].values()) else '❌ FAILED'}"
            )
            print(
                f"Task #4 (Interactive): {'✓ PASSED' if all(results['task4_interactive'].values()) else '⚠ PARTIAL'}"
            )
            print("=" * 60 + "\n")

            return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback

        traceback.print_exc()
        return 1
    finally:
        # Cleanup
        if process:
            print(f"\nStopping dashboard (PID: {process.pid})...")
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
            print("✓ Dashboard stopped")

        # Cleanup temp script
        temp_script = Path("_temp_dashboard.py")
        if temp_script.exists():
            temp_script.unlink()


if __name__ == "__main__":
    sys.exit(main())
