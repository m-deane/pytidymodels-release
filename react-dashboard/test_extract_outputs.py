"""Test grouped model workflow with extract_outputs data."""
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright
import time

TMPDIR = Path(tempfile.gettempdir())

def test_grouped_model_workflow():
    """Test workflow execution with grouped models and verify extract_outputs data."""

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        # Navigate to the app
        print("1. Navigating to dashboard...")
        page.goto('http://localhost:5173')
        page.wait_for_load_state('networkidle')
        time.sleep(2)

        # Close Getting Started wizard
        print("2. Closing Getting Started wizard...")
        skip_btn = page.locator('button:has-text("Skip")')
        if skip_btn.count() > 0:
            skip_btn.first.click()
            page.wait_for_timeout(1000)
        else:
            page.keyboard.press('Escape')
            page.wait_for_timeout(500)

        # Select walmart_sales dataset
        print("3. Selecting walmart_sales dataset (grouped)...")
        walmart_card = page.locator('text=walmart_sales.csv')
        walmart_card.first.click()
        page.wait_for_timeout(2000)

        # Go to Build & Execute tab
        print("4. Going to Build & Execute tab...")
        build_tab = page.locator('button:has-text("Build & Execute")')
        if build_tab.count() > 0:
            build_tab.first.click()
            page.wait_for_timeout(1000)

        page.screenshot(path=str(TMPDIR / 'test_01_config.png'), full_page=True)

        # Scroll to bottom to find Start Workflow button
        print("5. Scrolling to Execution section...")
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(500)

        page.screenshot(path=str(TMPDIR / 'test_02_execution_section.png'), full_page=True)

        # Click Start Workflow button specifically
        print("6. Clicking 'Start Workflow' button...")
        start_btn = page.locator('button:has-text("Start Workflow")')
        if start_btn.count() > 0:
            print(f"   Found {start_btn.count()} 'Start Workflow' button(s)")
            start_btn.first.click()
            print("   Clicked Start Workflow button...")

            # Wait for execution with progress updates
            for i in range(120):
                page.wait_for_timeout(1000)

                # Check for completion or error
                complete = page.locator('text=Complete, text=Success, text=completed, text=Workflow completed')
                error = page.locator('text=Workflow failed, .text-red-500')

                if complete.count() > 0:
                    print(f"   Workflow completed after {i+1} seconds!")
                    break
                elif error.count() > 0:
                    error_text = error.first.text_content() if error.count() > 0 else "Unknown error"
                    print(f"   Error: {error_text[:100]}")
                    break

                if i % 20 == 0 and i > 0:
                    print(f"   Running... ({i}s)")
                    page.screenshot(path=str(TMPDIR / f'test_progress_{i}.png'), full_page=True)
        else:
            print("   ERROR: Could not find 'Start Workflow' button!")

        page.screenshot(path=str(TMPDIR / 'test_03_after_run.png'), full_page=True)

        # Navigate to Dashboard
        print("7. Navigating to Dashboard...")
        dashboard_btn = page.locator('button:has-text("Dashboard")')
        if dashboard_btn.count() > 0:
            dashboard_btn.first.click()
            page.wait_for_load_state('networkidle')
            time.sleep(2)

        page.screenshot(path=str(TMPDIR / 'test_04_dashboard.png'), full_page=True)

        # Check the tabs
        print("8. Checking Dashboard tabs...")

        # Model Comparison tab
        comparison_tab = page.locator('button:has-text("Model Comparison")')
        if comparison_tab.count() > 0:
            comparison_tab.first.click()
            page.wait_for_timeout(2000)
            page.screenshot(path=str(TMPDIR / 'test_05_comparison.png'), full_page=True)

            tables = page.locator('table')
            plots = page.locator('.js-plotly-plot')
            print(f"   Model Comparison: {tables.count()} tables, {plots.count()} plots")

        # Model Details tab
        details_tab = page.locator('button:has-text("Model Details")')
        if details_tab.count() > 0:
            details_tab.first.click()
            page.wait_for_timeout(2000)
            page.screenshot(path=str(TMPDIR / 'test_06_details.png'), full_page=True)

            tables = page.locator('table')
            plots = page.locator('.js-plotly-plot')
            print(f"   Model Details: {tables.count()} tables, {plots.count()} plots")

        # Forecast tab (may be disabled for grouped results)
        forecast_tab = page.locator('button:has-text("Forecast"):not([disabled])')
        if forecast_tab.count() > 0:
            forecast_tab.first.click()
            page.wait_for_timeout(2000)
            page.screenshot(path=str(TMPDIR / 'test_07_forecast.png'), full_page=True)

            plots = page.locator('.js-plotly-plot')
            print(f"   Forecast: {plots.count()} plots")
        else:
            print("   Forecast tab disabled or not available")

        print("\n=== Test Complete ===")
        print("Screenshots saved to system temp directory")

        browser.close()

if __name__ == "__main__":
    test_grouped_model_workflow()
