"""
Test data upload functionality with real datasets from _md/__data/ folder
"""
import tempfile
from pathlib import Path
import os
from playwright.sync_api import sync_playwright

# Test datasets
DATASETS = {
    'preem': '/home/user/py-tidymodels2/_md/__data/preem.csv',
    'refinery_margins': '/home/user/py-tidymodels2/_md/__data/refinery_margins.csv',
    'jodi_crude': '/home/user/py-tidymodels2/_md/__data/jodi_crude_production_data.csv',
    'jodi_refinery': '/home/user/py-tidymodels2/_md/__data/jodi_refinery_production_data.csv',
}

SCREENSHOT_DIR = Path(tempfile.gettempdir()) / "data_upload_tests"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)


def test_data_upload():
    """Test uploading real CSV files"""
    print("\n" + "=" * 60)
    print("TESTING DATA UPLOAD WITH REAL DATASETS")
    print("=" * 60)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = context.new_page()

        # Load dashboard
        print("\n1. Loading dashboard...")
        page.goto("http://localhost:5173")
        page.wait_for_load_state("networkidle")
        print("   Dashboard loaded")

        # Navigate to Workflow Builder
        page.get_by_role("button", name="Workflow Builder").click()
        page.wait_for_timeout(500)

        # Go to Data tab
        data_tab = page.get_by_role("button", name="Data", exact=True)
        data_tab.click()
        page.wait_for_timeout(300)

        # Test each dataset
        for name, path in DATASETS.items():
            if not os.path.exists(path):
                print(f"\n   WARNING: Dataset not found: {path}")
                continue

            print(f"\n2. Testing upload of {name}...")

            # Get file info
            file_size = os.path.getsize(path)
            print(f"   File: {path}")
            print(f"   Size: {file_size:,} bytes")

            # Upload file using file chooser
            file_input = page.locator('input[type="file"]')
            file_input.set_input_files(path)
            page.wait_for_timeout(1000)

            # Take screenshot
            page.screenshot(path=f'{SCREENSHOT_DIR}/upload_{name}.png', full_page=True)
            print(f"   Screenshot: {SCREENSHOT_DIR}/upload_{name}.png")

            # Check for data preview/summary
            # Look for common indicators that data was loaded
            indicators = [
                "rows",
                "columns",
                "Total Rows",
                "Total Columns",
                "Preview",
                "Data Summary",
            ]

            found_indicators = []
            for indicator in indicators:
                if page.locator(f"text={indicator}").first.is_visible():
                    found_indicators.append(indicator)

            if found_indicators:
                print(f"   Found indicators: {', '.join(found_indicators)}")
            else:
                print("   WARNING: No data indicators found")

            # Check for any error messages
            error_indicators = ["error", "Error", "failed", "Failed"]
            errors_found = []
            for error in error_indicators:
                error_elem = page.locator(f"text={error}").first
                if error_elem.is_visible():
                    errors_found.append(error)

            if errors_found:
                print(f"   ERRORS detected: {', '.join(errors_found)}")

        # Now test the Build & Execute tab with uploaded data
        print("\n3. Testing Build & Execute with uploaded data...")
        build_tab = page.get_by_role("button", name="Build & Execute")
        build_tab.click()
        page.wait_for_timeout(500)

        page.screenshot(path=f'{SCREENSHOT_DIR}/build_with_data.png', full_page=True)
        print(f"   Screenshot: {SCREENSHOT_DIR}/build_with_data.png")

        # Check if data summary shows in the build tab
        data_summary = page.locator("text=Data Summary").first
        if data_summary.is_visible():
            print("   Data Summary section visible in Build tab")
        else:
            print("   WARNING: Data Summary not visible in Build tab")

        # Check for available columns in recipe configuration
        columns_section = page.locator("text=Available Columns").first
        if columns_section.is_visible():
            print("   Available Columns section visible")

        # Test adding a recipe step and see if columns are populated
        add_recipe_btn = page.locator("text=Add Recipe").first
        if add_recipe_btn.is_visible():
            add_recipe_btn.click()
            page.wait_for_timeout(300)

            add_step_btn = page.locator("text=Add Step").first
            if add_step_btn.is_visible():
                add_step_btn.click()
                page.wait_for_timeout(300)

                # Look for step_impute_median
                step_btn = page.locator("text=step_impute_median").first
                if step_btn.is_visible():
                    step_btn.click()
                    page.wait_for_timeout(500)

                    page.screenshot(path=f'{SCREENSHOT_DIR}/step_with_columns.png', full_page=True)
                    print(f"   Screenshot: {SCREENSHOT_DIR}/step_with_columns.png")

                    # Check if column selection shows actual column names
                    # This will help verify the data is properly connected

        browser.close()

    print("\n" + "=" * 60)
    print("DATA UPLOAD TESTS COMPLETED")
    print(f"Screenshots saved to: {SCREENSHOT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    test_data_upload()
