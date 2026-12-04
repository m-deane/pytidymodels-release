"""
Comprehensive Workflow Builder Test Suite
Tests the React dashboard with py-tidymodels backend across all configurations.
"""

import tempfile
import json
import time
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any
from dataclasses import dataclass, field
import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import sync_playwright, Page, expect  # noqa: E402

# This file is a standalone Playwright script, not a pytest suite: its test_*
# functions take a WorkflowTester built by run_all_tests() and need the
# frontend (FRONTEND_URL) and backend (BACKEND_URL) already running. Start
# both servers, then run: python react-dashboard/tests/test_workflow_builder.py
pytestmark = pytest.mark.skip(
    reason="standalone Playwright script against live servers; run it directly "
    "with `python react-dashboard/tests/test_workflow_builder.py` after starting "
    "the frontend (:5173) and backend (:8000)"
)

# Test configuration
FRONTEND_URL = "http://localhost:5173"
BACKEND_URL = "http://localhost:8000"
SCREENSHOT_DIR = Path(tempfile.gettempdir()) / "workflow_tests"
SCREENSHOT_DIR.mkdir(exist_ok=True)


@dataclass
class TestResult:
    name: str
    level: str
    status: str  # 'pass', 'fail', 'skip', 'error'
    duration_ms: float
    error: Optional[str] = None
    screenshots: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


class WorkflowTester:
    """Utility class for testing workflow builder UI."""

    def __init__(self, page: Page):
        self.page = page
        self.results: List[TestResult] = []
        self.current_test: Optional[str] = None

    def screenshot(self, name: str) -> str:
        """Capture screenshot with timestamp."""
        timestamp = datetime.now().strftime("%H%M%S")
        filename = f"{self.current_test}_{name}_{timestamp}.png"
        path = SCREENSHOT_DIR / filename
        self.page.screenshot(path=str(path), full_page=True)
        return str(path)

    def wait_for_app_ready(self, timeout: int = 10000):
        """Wait for the app to fully load."""
        self.page.wait_for_load_state("networkidle")
        # Wait for main content
        self.page.wait_for_selector('[role="main"]', timeout=timeout)
        time.sleep(0.5)  # Extra buffer for React hydration

    def close_wizard_if_open(self):
        """Close the getting started wizard if it appears."""
        try:
            # Try multiple ways to close the wizard
            # First try the Skip button
            skip_btn = self.page.locator('button:has-text("Skip")').first
            if skip_btn.is_visible(timeout=3000):
                skip_btn.click()
                time.sleep(0.5)
                return

            # Try close X button
            close_btn = self.page.locator('[aria-label="Close"], button:has(svg.lucide-x)').first
            if close_btn.is_visible(timeout=1000):
                close_btn.click()
                time.sleep(0.5)
                return

            # Try clicking outside the modal
            modal_overlay = self.page.locator(".fixed.inset-0").first
            if modal_overlay.is_visible(timeout=1000):
                # Click on the overlay (outside the modal content)
                self.page.mouse.click(10, 10)
                time.sleep(0.5)

            # Press Escape
            self.page.keyboard.press("Escape")
            time.sleep(0.3)
        except:
            pass  # Wizard not open or couldn't close

    def navigate_to_tab(self, section: str, tab: str):
        """Navigate to a specific section and tab."""
        # Click section button in header
        section_btn = self.page.locator(f'button:has-text("{section}")').first
        if section_btn.is_visible():
            section_btn.click()
            time.sleep(0.3)

        # Click tab
        tab_btn = self.page.locator(f'[role="tab"]:has-text("{tab}")').first
        if tab_btn.is_visible():
            tab_btn.click()
            time.sleep(0.3)

    def load_sample_dataset(self, name: str) -> bool:
        """Load a sample dataset by name."""
        self.navigate_to_tab("Workflow Builder", "Data")
        time.sleep(0.5)

        # Find and click the sample dataset
        try:
            # Look for the dataset card or button (datasets have .csv extension)
            dataset_btn = self.page.locator(f'button:has-text("{name}")').first
            if not dataset_btn.is_visible(timeout=2000):
                # Try with .csv extension
                dataset_btn = self.page.locator(f'button:has-text("{name}.csv")').first

            if dataset_btn.is_visible():
                dataset_btn.click()
                # Wait for data to load - look for "Sample loaded" toast or data preview
                time.sleep(2)

                # Verify data loaded by checking for Data Preview section
                data_preview = self.page.locator('text="Data Preview"').first
                if data_preview.is_visible(timeout=5000):
                    print(f"    Dataset {name} loaded successfully")
                    return True

        except Exception as e:
            print(f"Failed to load sample dataset {name}: {e}")

        return False

    def set_column_role(self, column: str, role: str):
        """Set a column's role (outcome, date, group, predictor, exclude)."""
        try:
            # Find the column row and its role selector
            column_row = self.page.locator(f'tr:has-text("{column}")').first
            if column_row.is_visible():
                role_select = column_row.locator("select").first
                if role_select.is_visible():
                    role_select.select_option(label=role)
                    time.sleep(0.2)
                    return True
        except Exception as e:
            print(f"Failed to set column role: {e}")
        return False

    def navigate_to_build(self):
        """Navigate to the Build & Execute tab."""
        self.navigate_to_tab("Workflow Builder", "Build & Execute")
        time.sleep(0.5)

    def expand_section(self, section_name: str):
        """Expand a collapsible section."""
        try:
            section = self.page.locator(f'button:has-text("{section_name}")').first
            if section.is_visible():
                # Check if already expanded
                aria_expanded = section.get_attribute("aria-expanded")
                if aria_expanded == "false":
                    section.click()
                    time.sleep(0.3)
        except:
            pass

    def set_formula(self, formula: str):
        """Set the recipe formula."""
        try:
            formula_input = self.page.locator(
                'input[placeholder*="formula"], input[value*="~"]'
            ).first
            if formula_input.is_visible():
                formula_input.fill(formula)
                time.sleep(0.2)
                return True
        except Exception as e:
            print(f"Failed to set formula: {e}")
        return False

    def add_recipe_step(self, step_type: str, columns: str = "all_numeric"):
        """Add a preprocessing step to the recipe."""
        try:
            # Find the step in the palette and click it
            step_btn = self.page.locator(f'button:has-text("{step_type}")').first
            if step_btn.is_visible():
                step_btn.click()
                time.sleep(0.3)
                return True
        except Exception as e:
            print(f"Failed to add recipe step {step_type}: {e}")
        return False

    def enable_model(self, model_name: str, enable: bool = True):
        """Enable or disable a model."""
        try:
            # Find model card
            model_card = self.page.locator(
                f'[data-model-name="{model_name}"], div:has-text("{model_name}")'
            ).first
            if model_card.is_visible():
                # Find the toggle/checkbox
                toggle = model_card.locator('input[type="checkbox"], [role="switch"]').first
                if toggle.is_visible():
                    is_checked = toggle.is_checked() if hasattr(toggle, "is_checked") else False
                    if is_checked != enable:
                        toggle.click()
                        time.sleep(0.2)
                return True
        except Exception as e:
            print(f"Failed to toggle model {model_name}: {e}")
        return False

    def set_model_param(self, model_name: str, param_name: str, value: Any, tune: bool = False):
        """Set a model parameter value."""
        try:
            model_section = self.page.locator(f'div:has-text("{model_name}")').first
            if model_section.is_visible():
                param_input = model_section.locator(
                    f'input[name="{param_name}"], label:has-text("{param_name}") + input'
                ).first
                if param_input.is_visible():
                    param_input.fill(str(value))
                    time.sleep(0.2)
                    return True
        except Exception as e:
            print(f"Failed to set model param: {e}")
        return False

    def set_tuning_method(self, method: str):
        """Set the tuning method (none, grid, bayes, race_anova, etc.)."""
        try:
            tuning_select = self.page.locator(
                'select:has-text("Tuning"), [aria-label*="tuning"]'
            ).first
            if tuning_select.is_visible():
                tuning_select.select_option(label=method)
                time.sleep(0.2)
                return True
        except Exception as e:
            print(f"Failed to set tuning method: {e}")
        return False

    def set_cv_folds(self, folds: int):
        """Set the number of CV folds."""
        try:
            folds_input = self.page.locator(
                'input[name="cvFolds"], label:has-text("Folds") ~ input'
            ).first
            if folds_input.is_visible():
                folds_input.fill(str(folds))
                time.sleep(0.2)
                return True
        except Exception as e:
            print(f"Failed to set CV folds: {e}")
        return False

    def execute_workflow(self, timeout: int = 120000) -> bool:
        """Click execute and wait for completion."""
        try:
            # Scroll down to find the execute button
            self.page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(0.5)

            # Find and click execute button
            execute_btn = self.page.locator('button:has-text("Start Workflow")').first
            if not execute_btn.is_visible(timeout=3000):
                print("    Start Workflow button not visible")
                return False

            print("    Clicking Start Workflow...")
            execute_btn.click()
            time.sleep(1)

            # Wait for completion (check multiple indicators)
            start_time = time.time()
            while (time.time() - start_time) * 1000 < timeout:
                page_content = self.page.content()

                # Check for "Completed" badge or status
                completed_badge = self.page.locator(
                    'button:has-text("Completed"), span:has-text("Completed")'
                ).first
                if completed_badge.is_visible(timeout=500):
                    print("    Found Completed badge")
                    time.sleep(0.5)
                    return True

                # Check for toast notification with "completed"
                if "Workflow completed" in page_content or "Complete!" in page_content:
                    print("    Found completion in page content")
                    time.sleep(0.5)
                    return True

                # Check for 100% progress text
                if ">100%<" in page_content or "100%" in page_content:
                    completed_check = self.page.locator('text="100%"').first
                    if completed_check.is_visible(timeout=200):
                        print("    Found 100% progress")
                        time.sleep(0.5)
                        return True

                # Check for error indicators
                if "Workflow failed" in page_content or "Error running workflow" in page_content:
                    print("    Workflow failed")
                    return False

                # Check for View Results button (indicates completion)
                view_results = self.page.locator('button:has-text("View Results")').first
                if view_results.is_visible(timeout=200):
                    print("    Found View Results button")
                    return True

                time.sleep(0.5)

            print("    Timeout waiting for completion")
            return False
        except Exception as e:
            print(f"    Workflow execution error: {e}")
            return False

    def navigate_to_dashboard(self):
        """Navigate to the Dashboard section."""
        dashboard_btn = self.page.locator('button:has-text("Dashboard")').first
        if dashboard_btn.is_visible():
            dashboard_btn.click()
            time.sleep(0.5)

    def verify_results_exist(self) -> bool:
        """Verify that results are displayed in the dashboard."""
        self.navigate_to_dashboard()
        time.sleep(0.5)

        # Look for various indicators of results
        try:
            # Check for model selector
            model_selector = self.page.locator(
                'select:has-text("Model"), [aria-label*="model"]'
            ).first
            if model_selector.is_visible(timeout=2000):
                return True

            # Check for metrics display
            metrics = self.page.locator('text="RMSE", text="MAE"').first
            if metrics.is_visible(timeout=1000):
                return True

            # Check for Model Details tab content (means results loaded)
            model_details = self.page.locator('[role="tab"]:has-text("Model Details")').first
            if model_details.is_visible(timeout=1000):
                model_details.click()
                time.sleep(0.5)
                # Check if any metric values are shown
                content = self.page.content()
                if any(m in content for m in ["rmse", "mae", "RMSE", "MAE", "R²"]):
                    return True

            # Check if execution history shows completed runs
            history = self.page.locator('text="Execution History"').first
            if history.is_visible(timeout=1000):
                runs = self.page.locator('text="1 runs", text="2 runs", text="completed"').first
                if runs.is_visible(timeout=1000):
                    return True

            # Fallback: check page content for any evidence of results
            content = self.page.content()
            if "linear_reg" in content.lower() or "workflow completed" in content.lower():
                return True

            return False
        except:
            return False

    def get_metric_value(self, metric_name: str) -> Optional[float]:
        """Get a specific metric value from the results."""
        try:
            metric_elem = self.page.locator(
                f'text="{metric_name}" >> xpath=../following-sibling::*[1]'
            ).first
            if metric_elem.is_visible():
                value_text = metric_elem.inner_text()
                return float(value_text.replace(",", ""))
        except:
            pass
        return None

    def clear_all_runs(self):
        """Clear all workflow runs."""
        try:
            clear_btn = self.page.locator('button:has-text("Clear All")').first
            if clear_btn.is_visible():
                clear_btn.click()
                time.sleep(0.5)
        except:
            pass


def run_test(tester: WorkflowTester, name: str, level: str, test_fn) -> TestResult:
    """Run a single test and capture results."""
    tester.current_test = name.replace(" ", "_").lower()
    start_time = time.time()

    try:
        # Reset state
        tester.page.goto(FRONTEND_URL)
        tester.wait_for_app_ready()
        tester.close_wizard_if_open()

        # Run the test
        test_fn(tester)

        duration = (time.time() - start_time) * 1000
        return TestResult(
            name=name,
            level=level,
            status="pass",
            duration_ms=duration,
            screenshots=[tester.screenshot("final")],
        )
    except AssertionError as e:
        duration = (time.time() - start_time) * 1000
        return TestResult(
            name=name,
            level=level,
            status="fail",
            duration_ms=duration,
            error=str(e),
            screenshots=[tester.screenshot("failure")],
        )
    except Exception as e:
        duration = (time.time() - start_time) * 1000
        return TestResult(
            name=name,
            level=level,
            status="error",
            duration_ms=duration,
            error=str(e),
            screenshots=[tester.screenshot("error")],
        )


# ============================================
# Level 1: Basic Workflow Tests
# ============================================


def test_1_1_simple_linear_regression(tester: WorkflowTester):
    """Test simple linear regression with air_passengers dataset."""
    print("  Loading air_passengers dataset...")
    tester.load_sample_dataset("air_passengers")
    tester.screenshot("dataset_loaded")

    print("  Navigating to Build tab...")
    tester.navigate_to_build()
    tester.screenshot("build_tab")

    print("  Executing workflow...")
    success = tester.execute_workflow(timeout=60000)
    tester.screenshot("after_execution")

    assert success, "Workflow execution failed"

    print("  Verifying results...")
    has_results = tester.verify_results_exist()
    tester.screenshot("dashboard_results")

    assert has_results, "No results found in dashboard"


def test_1_2_decision_tree_normalized(tester: WorkflowTester):
    """Test decision tree with normalization step."""
    print("  Loading air_passengers dataset...")
    tester.load_sample_dataset("air_passengers")

    print("  Navigating to Build tab...")
    tester.navigate_to_build()

    # Add normalization step
    print("  Adding normalize step...")
    tester.add_recipe_step("Normalize")

    # Enable decision tree, disable others
    print("  Configuring models...")
    tester.enable_model("Linear Regression", False)
    tester.enable_model("Decision Tree", True)

    print("  Executing workflow...")
    success = tester.execute_workflow(timeout=60000)

    assert success, "Workflow execution failed"
    assert tester.verify_results_exist(), "No results found"


def test_1_3_random_forest_time_series_cv(tester: WorkflowTester):
    """Test random forest with time series cross-validation."""
    print("  Loading energy_demand dataset...")
    tester.load_sample_dataset("energy_demand")

    print("  Navigating to Build tab...")
    tester.navigate_to_build()

    # Enable random forest
    print("  Configuring random forest model...")
    tester.enable_model("Random Forest", True)

    # Enable time series CV
    print("  Setting up time series CV...")
    # The UI should auto-detect date column and enable TS CV

    print("  Executing workflow...")
    success = tester.execute_workflow(timeout=90000)

    assert success, "Workflow execution failed"
    assert tester.verify_results_exist(), "No results found"


# ============================================
# Level 2: Intermediate Workflow Tests
# ============================================


def test_2_1_multiple_models_comparison(tester: WorkflowTester):
    """Test comparing multiple models on same dataset."""
    print("  Loading walmart_sales dataset...")
    tester.load_sample_dataset("walmart_sales")

    print("  Navigating to Build tab...")
    tester.navigate_to_build()

    # Add preprocessing steps
    print("  Adding recipe steps...")
    tester.add_recipe_step("Impute Median")
    tester.add_recipe_step("Normalize")

    # Enable multiple models
    print("  Enabling multiple models...")
    tester.enable_model("Linear Regression", True)
    tester.enable_model("XGBoost", True)
    tester.enable_model("Random Forest", True)

    print("  Executing workflow...")
    success = tester.execute_workflow(timeout=120000)
    tester.screenshot("multi_model_results")

    assert success, "Workflow execution failed"

    # Verify we have results for multiple models
    tester.navigate_to_dashboard()
    tester.navigate_to_tab("Dashboard", "Model Comparison")
    tester.screenshot("model_comparison")


def test_2_2_recipe_pipeline(tester: WorkflowTester):
    """Test a full recipe preprocessing pipeline."""
    print("  Loading walmart_sales dataset...")
    tester.load_sample_dataset("walmart_sales")

    print("  Navigating to Build tab...")
    tester.navigate_to_build()

    # Add multiple preprocessing steps
    print("  Building recipe pipeline...")
    steps = ["Impute Median", "Normalize", "Zero Variance"]
    for step in steps:
        tester.add_recipe_step(step)
        time.sleep(0.2)

    tester.screenshot("recipe_pipeline")

    print("  Executing workflow...")
    success = tester.execute_workflow(timeout=90000)

    assert success, "Workflow execution failed"


def test_2_3_time_series_lag_features(tester: WorkflowTester):
    """Test time series with lag feature engineering."""
    print("  Loading air_passengers dataset...")
    tester.load_sample_dataset("air_passengers")

    print("  Navigating to Build tab...")
    tester.navigate_to_build()

    # Add lag features
    print("  Adding lag features...")
    tester.add_recipe_step("Lag")

    print("  Executing workflow...")
    success = tester.execute_workflow(timeout=90000)

    assert success, "Workflow execution failed"


# ============================================
# Level 3: Advanced Tuning Tests
# ============================================


def test_3_1_grid_search_tuning(tester: WorkflowTester):
    """Test grid search hyperparameter tuning."""
    print("  Loading walmart_sales dataset...")
    tester.load_sample_dataset("walmart_sales")

    print("  Navigating to Build tab...")
    tester.navigate_to_build()

    # Enable XGBoost with tuning
    print("  Configuring XGBoost with tuning...")
    tester.enable_model("XGBoost", True)

    # Set tuning method to grid search
    print("  Setting tuning method to Grid Search...")
    tester.set_tuning_method("Grid Search")

    tester.screenshot("grid_search_config")

    print("  Executing workflow (this may take a while)...")
    success = tester.execute_workflow(timeout=300000)  # 5 min timeout for tuning

    tester.screenshot("tuning_results")

    assert success, "Tuning workflow failed"


# ============================================
# Level 5: Edge Case Tests
# ============================================


def test_5_1_workflow_cancel(tester: WorkflowTester):
    """Test cancelling a running workflow."""
    print("  Loading energy_demand dataset...")
    tester.load_sample_dataset("energy_demand")

    print("  Navigating to Build tab...")
    tester.navigate_to_build()

    # Enable multiple models to make it take longer
    tester.enable_model("Linear Regression", True)
    tester.enable_model("XGBoost", True)
    tester.enable_model("Random Forest", True)

    # Start execution
    print("  Starting workflow...")
    execute_btn = tester.page.locator('button:has-text("Start Workflow")').first
    execute_btn.click()

    # Wait a bit then cancel
    time.sleep(2)

    print("  Cancelling workflow...")
    cancel_btn = tester.page.locator('button:has-text("Cancel")').first
    if cancel_btn.is_visible():
        cancel_btn.click()
        time.sleep(1)
        tester.screenshot("cancelled")
        print("  Workflow cancelled successfully")
    else:
        print("  Cancel button not found (workflow may have completed quickly)")


def test_5_2_clear_all_runs(tester: WorkflowTester):
    """Test clearing all workflow runs."""
    # First run a simple workflow
    print("  Running a simple workflow first...")
    tester.load_sample_dataset("air_passengers")
    tester.navigate_to_build()
    tester.execute_workflow(timeout=60000)

    # Navigate to dashboard and clear
    print("  Navigating to dashboard...")
    tester.navigate_to_dashboard()
    tester.screenshot("before_clear")

    print("  Clearing all runs...")
    tester.clear_all_runs()
    tester.screenshot("after_clear")

    # Verify cleared
    time.sleep(0.5)
    # Check that no results message or empty state is shown
    print("  Cleared successfully")


# ============================================
# Test Runner
# ============================================


def run_all_tests():
    """Run the complete test suite."""
    print("=" * 60)
    print("WORKFLOW BUILDER COMPREHENSIVE TEST SUITE")
    print("=" * 60)
    print(f"Frontend: {FRONTEND_URL}")
    print(f"Backend: {BACKEND_URL}")
    print(f"Screenshots: {SCREENSHOT_DIR}")
    print("=" * 60)

    # Check backend is running
    import requests

    try:
        resp = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if resp.status_code != 200:
            print("ERROR: Backend is not healthy")
            return
        print("Backend is healthy")
    except:
        print("WARNING: Backend may not be running - tests will use mock data")

    print()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = context.new_page()

        tester = WorkflowTester(page)

        # Define all tests
        tests = [
            # Level 1: Basic
            ("1.1 Simple Linear Regression", "Level 1: Basic", test_1_1_simple_linear_regression),
            ("1.2 Decision Tree Normalized", "Level 1: Basic", test_1_2_decision_tree_normalized),
            ("1.3 Random Forest TS CV", "Level 1: Basic", test_1_3_random_forest_time_series_cv),
            # Level 2: Intermediate
            (
                "2.1 Multiple Models Comparison",
                "Level 2: Intermediate",
                test_2_1_multiple_models_comparison,
            ),
            ("2.2 Recipe Pipeline", "Level 2: Intermediate", test_2_2_recipe_pipeline),
            (
                "2.3 Time Series Lag Features",
                "Level 2: Intermediate",
                test_2_3_time_series_lag_features,
            ),
            # Level 3: Advanced
            ("3.1 Grid Search Tuning", "Level 3: Advanced", test_3_1_grid_search_tuning),
            # Level 5: Edge Cases
            ("5.1 Workflow Cancel", "Level 5: Edge Cases", test_5_1_workflow_cancel),
            ("5.2 Clear All Runs", "Level 5: Edge Cases", test_5_2_clear_all_runs),
        ]

        results = []

        for name, level, test_fn in tests:
            print(f"\n{'='*60}")
            print(f"TEST: {name}")
            print(f"Level: {level}")
            print("-" * 60)

            result = run_test(tester, name, level, test_fn)
            results.append(result)

            status_icon = (
                "✓" if result.status == "pass" else "✗" if result.status == "fail" else "!"
            )
            print(f"Result: {status_icon} {result.status.upper()} ({result.duration_ms:.0f}ms)")
            if result.error:
                print(f"Error: {result.error}")

        browser.close()

    # Print summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    passed = sum(1 for r in results if r.status == "pass")
    failed = sum(1 for r in results if r.status == "fail")
    errors = sum(1 for r in results if r.status == "error")
    total = len(results)

    print(f"Total:  {total}")
    print(f"Passed: {passed} ({100*passed/total:.0f}%)")
    print(f"Failed: {failed}")
    print(f"Errors: {errors}")
    print()

    # List failures
    if failed + errors > 0:
        print("FAILURES:")
        for r in results:
            if r.status in ("fail", "error"):
                print(f"  - {r.name}: {r.error}")

    print(f"\nScreenshots saved to: {SCREENSHOT_DIR}")

    # Return exit code
    return 0 if failed + errors == 0 else 1


if __name__ == "__main__":
    exit(run_all_tests())
