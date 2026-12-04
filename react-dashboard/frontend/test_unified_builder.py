"""
Test script for the Unified Workflow Builder
"""
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright

TMPDIR = Path(tempfile.gettempdir())

def test_unified_workflow_builder():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        print("1. Loading dashboard...")
        page.goto('http://localhost:5173')
        page.wait_for_load_state('networkidle')

        # Take initial screenshot
        page.screenshot(path=str(TMPDIR / 'test_01_initial.png'), full_page=True)
        print(f"   Screenshot saved: {TMPDIR / 'test_01_initial.png' }")

        # Check that the header is present
        header = page.locator("text=Tidymodels Studio")
        assert header.is_visible(), "Dashboard header not found"
        print("   Dashboard header visible")

        # Check Data tab is present (use role to be more specific)
        data_tab = page.get_by_role("button", name="Data", exact=True)
        assert data_tab.is_visible(), "Data tab not found"
        print("   Data tab visible")

        # Check Build & Execute tab is present
        build_tab = page.get_by_role("button", name="Build & Execute")
        assert build_tab.is_visible(), "Build & Execute tab not found"
        print("   Build & Execute tab visible")

        print("\n2. Testing Data Upload...")
        # Should already be on Data tab
        # Check for sample datasets
        sample_datasets = page.locator("text=Sample Datasets")
        assert sample_datasets.is_visible(), "Sample Datasets section not found"
        print("   Sample Datasets section visible")

        # Click on Walmart Sales sample
        walmart = page.locator("text=Walmart Weekly Sales")
        if walmart.is_visible():
            walmart.click()
            page.wait_for_timeout(500)
            print("   Clicked Walmart dataset")

        page.screenshot(path=str(TMPDIR / 'test_02_data_tab.png'), full_page=True)
        print(f"   Screenshot saved: {TMPDIR / 'test_02_data_tab.png' }")

        print("\n3. Testing Build & Execute tab...")
        build_tab.click()
        page.wait_for_timeout(500)
        page.wait_for_load_state('networkidle')

        page.screenshot(path=str(TMPDIR / 'test_03_build_tab.png'), full_page=True)
        print(f"   Screenshot saved: {TMPDIR / 'test_03_build_tab.png' }")

        # Check for Recipe Configuration section
        recipe_section = page.locator("text=Recipe Configuration").first
        if recipe_section.is_visible():
            print("   Recipe Configuration section visible")

        # Check for Model Configuration section
        model_section = page.locator("text=Model Configuration").first
        if model_section.is_visible():
            print("   Model Configuration section visible")

        # Check for WorkflowSet section
        workflowset_section = page.locator("text=WorkflowSet").first
        if workflowset_section.is_visible():
            print("   WorkflowSet section visible")

        print("\n4. Testing Recipe Steps...")
        # Look for Add Recipe button
        add_recipe = page.locator("text=Add Recipe").first
        if add_recipe.is_visible():
            add_recipe.click()
            page.wait_for_timeout(300)
            print("   Added a recipe")

        # Look for Add Steps button
        add_steps = page.locator("text=Add Steps").first
        if add_steps.is_visible():
            add_steps.click()
            page.wait_for_timeout(300)
            print("   Opened step palette")

        page.screenshot(path=str(TMPDIR / 'test_04_recipe_steps.png'), full_page=True)
        print(f"   Screenshot saved: {TMPDIR / 'test_04_recipe_steps.png' }")

        # Check for step categories
        imputation = page.locator("text=Imputation")
        if imputation.first.is_visible():
            print("   Imputation category visible")

        normalization = page.locator("text=Normalization")
        if normalization.first.is_visible():
            print("   Normalization category visible")

        print("\n5. Testing Model Selection...")
        # Look for Add Model button
        add_model = page.locator("text=Add Model").first
        if add_model.is_visible():
            add_model.click()
            page.wait_for_timeout(300)
            print("   Opened model palette")

        page.screenshot(path=str(TMPDIR / 'test_05_model_gallery.png'), full_page=True)
        print(f"   Screenshot saved: {TMPDIR / 'test_05_model_gallery.png' }")

        # Check for model categories
        linear = page.locator("text=Linear Models")
        if linear.first.is_visible():
            print("   Linear Models category visible")

        boosting = page.locator("text=Boosting")
        if boosting.first.is_visible():
            print("   Boosting category visible")

        print("\n6. Testing Dashboard tabs...")
        # Switch to Dashboard section (click on header Dashboard button)
        dashboard_btn = page.get_by_role("button", name="Dashboard")
        if dashboard_btn.is_visible():
            dashboard_btn.click()
            page.wait_for_timeout(500)
            print("   Switched to Dashboard section")

        page.screenshot(path=str(TMPDIR / 'test_06_dashboard.png'), full_page=True)
        print(f"   Screenshot saved: {TMPDIR / 'test_06_dashboard.png' }")

        # Check for Model Details tab
        model_details = page.locator("text=Model Details")
        if model_details.is_visible():
            print("   Model Details tab visible")

        # Check for Model Comparison tab
        model_comparison = page.locator("text=Model Comparison")
        if model_comparison.is_visible():
            print("   Model Comparison tab visible")

        # Check for Data Exploration tab
        data_exploration = page.locator("text=Data Exploration")
        if data_exploration.is_visible():
            print("   Data Exploration tab visible")

        browser.close()
        print("\n===== All tests passed! =====")

if __name__ == "__main__":
    test_unified_workflow_builder()
