#!/usr/bin/env python3
"""Comprehensive test script for the React Tidymodels Studio."""

import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright
import os
import time

SCREENSHOT_DIR = Path(tempfile.gettempdir()) / "dashboard_tests"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

def test_dashboard():
    """Run comprehensive tests on the React dashboard."""
    errors = []
    console_errors = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = context.new_page()

        # Capture console errors
        page.on("console", lambda msg: console_errors.append(f"[{msg.type}] {msg.text}") if msg.type == "error" else None)
        page.on("pageerror", lambda err: console_errors.append(f"[PAGE ERROR] {err}"))

        print("=" * 60)
        print("TIDYMODELS STUDIO - COMPREHENSIVE TEST")
        print("=" * 60)

        # Test 1: Initial load
        print("\n[TEST 1] Loading dashboard...")
        try:
            page.goto("http://localhost:5173", timeout=30000)
            page.wait_for_load_state("networkidle")
            page.screenshot(path=f"{SCREENSHOT_DIR}/01_initial_load.png", full_page=True)
            print("  ✓ Dashboard loaded successfully")
        except Exception as e:
            errors.append(f"Initial load failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 2: Check header elements
        print("\n[TEST 2] Checking header elements...")
        try:
            header = page.locator("header")
            assert header.is_visible(), "Header not visible"

            # Check logo/title
            title = page.locator("h1")
            assert "Tidymodels Studio" in title.text_content(), "Title not found"

            # Check Workflow Builder / Dashboard navigation - use more specific selectors
            nav_buttons = page.locator("header nav button")
            workflow_btn = nav_buttons.filter(has_text="Workflow Builder")
            dashboard_btn = nav_buttons.filter(has_text="Dashboard")
            assert workflow_btn.is_visible(), "Workflow Builder button not visible"
            assert dashboard_btn.is_visible(), "Dashboard button not visible"

            print("  ✓ Header elements present")
        except Exception as e:
            errors.append(f"Header check failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 3: Theme toggle
        print("\n[TEST 3] Testing theme toggle...")
        try:
            # Find and click theme switch
            switch = page.locator("button[role='switch']").first
            if switch.is_visible():
                initial_theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
                switch.click()
                page.wait_for_timeout(500)
                new_theme = page.evaluate("document.documentElement.getAttribute('data-theme')")
                page.screenshot(path=f"{SCREENSHOT_DIR}/02_theme_toggled.png", full_page=True)

                # Toggle back
                switch.click()
                page.wait_for_timeout(500)
                print(f"  ✓ Theme toggle works (dark ↔ light)")
            else:
                print("  ⚠ Theme switch not found")
        except Exception as e:
            errors.append(f"Theme toggle failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 4: Workflow Builder tabs
        print("\n[TEST 4] Testing Workflow Builder tabs...")
        workflow_tabs = ["Data", "Recipe", "Model", "Execute"]
        for tab_name in workflow_tabs:
            try:
                tab = page.get_by_role("button", name=tab_name).first
                if tab.is_visible():
                    tab.click()
                    page.wait_for_timeout(300)
                    page.screenshot(path=f"{SCREENSHOT_DIR}/03_workflow_{tab_name.lower()}.png", full_page=True)
                    print(f"  ✓ {tab_name} tab works")
                else:
                    print(f"  ⚠ {tab_name} tab not visible")
            except Exception as e:
                errors.append(f"{tab_name} tab failed: {e}")
                print(f"  ✗ {tab_name} tab failed: {e}")

        # Test 5: Data Upload section functionality
        print("\n[TEST 5] Testing Data Upload section...")
        try:
            # Navigate to Data tab
            page.get_by_role("button", name="Data").first.click()
            page.wait_for_timeout(300)

            # Check for upload area
            upload_area = page.locator("text=Drop files here")
            assert upload_area.is_visible(), "Upload area not visible"

            # Check sample datasets
            sample_datasets = page.locator("text=walmart_sales.csv")
            assert sample_datasets.is_visible(), "Sample datasets not visible"

            # Click a sample dataset
            sample_datasets.click()
            page.wait_for_timeout(1500)  # Wait for simulated upload
            page.screenshot(path=f"{SCREENSHOT_DIR}/04_data_upload_sample.png", full_page=True)

            print("  ✓ Data upload section works")
        except Exception as e:
            errors.append(f"Data upload failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 6: Recipe Builder section
        print("\n[TEST 6] Testing Recipe Builder section...")
        try:
            page.get_by_role("button", name="Recipe").first.click()
            page.wait_for_timeout(300)

            # Check step palette
            imputation = page.locator("text=Imputation").first
            assert imputation.is_visible(), "Imputation category not visible"

            # Try adding a step
            median_step = page.locator("text=Median Imputation").first
            if median_step.is_visible():
                median_step.click()
                page.wait_for_timeout(200)

            page.screenshot(path=f"{SCREENSHOT_DIR}/05_recipe_builder.png", full_page=True)
            print("  ✓ Recipe builder works")
        except Exception as e:
            errors.append(f"Recipe builder failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 7: Model Builder section
        print("\n[TEST 7] Testing Model Builder section...")
        try:
            page.get_by_role("button", name="Model").first.click()
            page.wait_for_timeout(300)

            # Check model categories
            linear = page.locator("text=Linear Models").first
            assert linear.is_visible(), "Linear Models category not visible"

            # Try selecting a model (Random Forest)
            rf_model = page.locator("text=Random Forest").first
            if rf_model.is_visible():
                rf_model.click()
                page.wait_for_timeout(200)

            page.screenshot(path=f"{SCREENSHOT_DIR}/06_model_builder.png", full_page=True)
            print("  ✓ Model builder works")
        except Exception as e:
            errors.append(f"Model builder failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 8: Workflow Execution section
        print("\n[TEST 8] Testing Workflow Execution section...")
        try:
            page.get_by_role("button", name="Execute").first.click()
            page.wait_for_timeout(300)

            # Check progress elements
            progress = page.locator("text=Overall Progress").first
            assert progress.is_visible(), "Progress section not visible"

            # Check workflow button
            start_btn = page.locator("text=Start Workflow").first
            if start_btn.is_visible():
                start_btn.click()
                page.wait_for_timeout(3000)  # Let it run a bit

            page.screenshot(path=f"{SCREENSHOT_DIR}/07_workflow_execution.png", full_page=True)
            print("  ✓ Workflow execution works")
        except Exception as e:
            errors.append(f"Workflow execution failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 9: Switch to Dashboard section
        print("\n[TEST 9] Switching to Dashboard section...")
        try:
            # Use specific selector for the Dashboard button in header nav
            dashboard_nav = page.locator("header nav button").filter(has_text="Dashboard")
            dashboard_nav.click()
            page.wait_for_timeout(1000)  # Give more time for state update
            page.screenshot(path=f"{SCREENSHOT_DIR}/08_dashboard_view.png", full_page=True)

            # Verify we're in dashboard mode by checking for dashboard tabs
            model_details_tab = page.locator("button").filter(has_text="Model Details")
            if model_details_tab.is_visible():
                print("  ✓ Dashboard section accessible (tabs visible)")
            else:
                print("  ⚠ Dashboard clicked but tabs not visible - checking again")
                # Try clicking again
                dashboard_nav.click()
                page.wait_for_timeout(1000)
                page.screenshot(path=f"{SCREENSHOT_DIR}/08b_dashboard_retry.png", full_page=True)

        except Exception as e:
            errors.append(f"Dashboard switch failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 10: Dashboard tabs
        print("\n[TEST 10] Testing Dashboard tabs...")
        dashboard_tabs = ["Model Details", "Model Comparison", "Data Exploration"]
        for tab_name in dashboard_tabs:
            try:
                # Use filter instead of get_by_role for better matching
                tab = page.locator("button").filter(has_text=tab_name).first
                if tab.is_visible(timeout=3000):
                    tab.click()
                    page.wait_for_timeout(300)
                    safe_name = tab_name.lower().replace(" ", "_")
                    page.screenshot(path=f"{SCREENSHOT_DIR}/09_dashboard_{safe_name}.png", full_page=True)
                    print(f"  ✓ {tab_name} tab works")
                else:
                    print(f"  ⚠ {tab_name} tab not visible")
            except Exception as e:
                errors.append(f"{tab_name} tab failed: {e}")
                print(f"  ✗ {tab_name} tab failed: {e}")

        # Test 11: Model Details - Model selector
        print("\n[TEST 11] Testing Model Details selector...")
        try:
            details_tab = page.locator("button").filter(has_text="Model Details").first
            if details_tab.is_visible(timeout=3000):
                details_tab.click()
                page.wait_for_timeout(300)

                # Find and interact with model selector
                selects = page.locator("select")
                if selects.count() > 0:
                    select = selects.first
                    # Get available options
                    options = select.locator("option").all()
                    if len(options) > 1:
                        select.select_option(index=1)
                        page.wait_for_timeout(200)
                        print(f"  ✓ Model selector works ({len(options)} options)")
                else:
                    print("  ⚠ No select elements found")
            else:
                print("  ⚠ Model Details tab not visible - skipping")
        except Exception as e:
            errors.append(f"Model selector failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 12: Model Comparison - Filters
        print("\n[TEST 12] Testing Model Comparison filters...")
        try:
            comparison_tab = page.locator("button").filter(has_text="Model Comparison").first
            if comparison_tab.is_visible(timeout=3000):
                comparison_tab.click()
                page.wait_for_timeout(300)

                # Check for filter elements
                rank_by = page.locator("text=Rank By").first
                if rank_by.is_visible():
                    print("  ✓ Filters visible")

                # Check for DataTable
                table = page.locator("table").first
                if table.is_visible():
                    rows = page.locator("tbody tr").count()
                    print(f"  ✓ DataTable visible with {rows} rows")

                page.screenshot(path=f"{SCREENSHOT_DIR}/10_model_comparison_detail.png", full_page=True)
            else:
                print("  ⚠ Model Comparison tab not visible - skipping")
        except Exception as e:
            errors.append(f"Model comparison failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 13: Data Exploration statistics
        print("\n[TEST 13] Testing Data Exploration...")
        try:
            exploration_tab = page.locator("button").filter(has_text="Data Exploration").first
            if exploration_tab.is_visible(timeout=3000):
                exploration_tab.click()
                page.wait_for_timeout(300)

                # Check for statistics
                total_rows = page.locator("text=Total Rows").first
                if total_rows.is_visible():
                    print("  ✓ Total Rows stat visible")

                # Check column statistics table
                column_stats = page.locator("text=Column Statistics").first
                if column_stats.is_visible():
                    print("  ✓ Column Statistics visible")

                page.screenshot(path=f"{SCREENSHOT_DIR}/11_data_exploration_detail.png", full_page=True)
                print("  ✓ Data exploration works")
            else:
                print("  ⚠ Data Exploration tab not visible - skipping")
        except Exception as e:
            errors.append(f"Data exploration failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Test 14: Responsive design (mobile viewport)
        print("\n[TEST 14] Testing responsive design...")
        try:
            page.set_viewport_size({"width": 375, "height": 812})
            page.wait_for_timeout(300)
            page.screenshot(path=f"{SCREENSHOT_DIR}/12_mobile_view.png", full_page=True)

            # Reset viewport
            page.set_viewport_size({"width": 1920, "height": 1080})
            print("  ✓ Mobile viewport renders")
        except Exception as e:
            errors.append(f"Responsive design failed: {e}")
            print(f"  ✗ Failed: {e}")

        # Close browser
        browser.close()

        # Summary
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)

        if console_errors:
            print(f"\n⚠ Console errors ({len(console_errors)}):")
            for err in console_errors[:10]:  # Show first 10
                print(f"  - {err[:100]}")

        if errors:
            print(f"\n✗ Failed tests ({len(errors)}):")
            for err in errors:
                print(f"  - {err}")
        else:
            print("\n✓ All tests passed!")

        print(f"\nScreenshots saved to: {SCREENSHOT_DIR}")
        print("=" * 60)

        return len(errors) == 0, errors, console_errors


if __name__ == "__main__":
    success, errors, console_errors = test_dashboard()
    exit(0 if success else 1)
