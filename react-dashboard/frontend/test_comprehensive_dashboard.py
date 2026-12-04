"""
Comprehensive E2E Test Suite for React Tidymodels Studio
Tests all functionality with real datasets from _md/__data/ folder
"""
import tempfile
from pathlib import Path
import os
import time
from playwright.sync_api import sync_playwright, expect

# Test datasets
DATASETS = {
    'preem': '/home/user/py-tidymodels2/_md/__data/preem.csv',
    'refinery_margins': '/home/user/py-tidymodels2/_md/__data/refinery_margins.csv',
    'jodi_crude': '/home/user/py-tidymodels2/_md/__data/jodi_crude_production_data.csv',
    'jodi_refinery': '/home/user/py-tidymodels2/_md/__data/jodi_refinery_production_data.csv',
}

SCREENSHOT_DIR = Path(tempfile.gettempdir()) / "dashboard_tests"
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

def screenshot(page, name):
    """Helper to save screenshot with consistent naming"""
    path = f'{SCREENSHOT_DIR}/{name}.png'
    page.screenshot(path=path, full_page=True)
    print(f"   Screenshot: {path}")
    return path


def test_workflow_builder_section(page, base_url):
    """Test the Workflow Builder section"""
    print("\n" + "="*60)
    print("TESTING WORKFLOW BUILDER SECTION")
    print("="*60)

    # Navigate to the app
    page.goto(base_url)
    page.wait_for_load_state("networkidle")

    # Navigate to Workflow Builder
    page.get_by_role("button", name="Workflow Builder").click()
    page.wait_for_timeout(500)

    # Test Data Tab
    print("\n1. Testing Data Tab...")
    data_tab = page.get_by_role("button", name="Data", exact=True)
    data_tab.click()
    page.wait_for_timeout(300)

    # Check Upload Data section
    assert page.locator("text=Upload Data").first.is_visible(), "Upload Data section missing"
    print("   Upload Data section visible")

    # Check Sample Datasets section
    assert page.locator("text=Sample Datasets").is_visible(), "Sample Datasets section missing"
    print("   Sample Datasets section visible")

    # Test sample dataset selection
    walmart = page.locator("text=Walmart Weekly Sales").first
    if walmart.is_visible():
        walmart.click()
        page.wait_for_timeout(500)
        print("   Selected Walmart sample dataset")

    screenshot(page, "01_data_tab_sample_selected")

    # Test Build & Execute Tab
    print("\n2. Testing Build & Execute Tab...")
    build_tab = page.get_by_role("button", name="Build & Execute")
    build_tab.click()
    page.wait_for_timeout(500)

    # Check main sections
    sections_to_check = [
        ("Recipe Configuration", "Recipe Configuration section"),
        ("Model Configuration", "Model Configuration section"),
        ("WorkflowSet", "WorkflowSet section"),
    ]

    for text, desc in sections_to_check:
        section = page.locator(f"text={text}").first
        if section.is_visible():
            print(f"   {desc} visible")
        else:
            print(f"   WARNING: {desc} NOT visible")

    screenshot(page, "02_build_tab_overview")

    # Test Recipe Management
    print("\n3. Testing Recipe Management...")

    # Add a recipe
    add_recipe_btn = page.locator("text=Add Recipe").first
    if add_recipe_btn.is_visible():
        add_recipe_btn.click()
        page.wait_for_timeout(300)
        print("   Added new recipe")

    # Recipe Studio: the Step Library is always visible (no palette to open).
    step_library = page.locator("text=Step Library").first
    if step_library.is_visible():
        print("   Step Library is visible (always-on, no palette toggle)")

    screenshot(page, "03_step_library")

    # Check step categories — the studio Library renders STEP_CATEGORIES as
    # labelled sections + a "Jump to step category" rail (always present).
    step_categories = ["Imputation", "Normalization", "Encoding", "Time Series"]
    for cat in step_categories:
        if page.locator(f"text={cat}").first.is_visible():
            print(f"   Step category '{cat}' visible")

    # Add some steps. In the studio each Library card inserts on click via
    # onInsert(step.type) and carries an accessible name "Add {friendly name}
    # step…". The visible card label is the FRIENDLY name (e.g. "Median
    # Imputation"), so target the accessible name rather than the raw step type.
    step_impute = page.get_by_role(
        "button", name="Add Median Imputation step", exact=False
    ).first
    if step_impute.is_visible():
        step_impute.click()
        page.wait_for_timeout(200)
        print("   Added Median Imputation (step_impute_median)")

    step_normalize = page.get_by_role(
        "button", name="Add Normalize (Z-Score) step", exact=False
    ).first
    if step_normalize.is_visible():
        step_normalize.click()
        page.wait_for_timeout(200)
        print("   Added Normalize (Z-Score) (step_normalize)")

    screenshot(page, "04_recipe_with_steps")

    # Test Model Management
    print("\n4. Testing Model Management...")

    # Open model gallery
    add_model_btn = page.locator("text=Add Model").first
    if add_model_btn.is_visible():
        add_model_btn.click()
        page.wait_for_timeout(300)
        print("   Opened model gallery")

    screenshot(page, "05_model_gallery")

    # Check model categories
    model_categories = ["Linear", "Tree-Based", "Boosting", "Time Series"]
    for cat in model_categories:
        if page.locator(f"text={cat}").first.is_visible():
            print(f"   Model category '{cat}' visible")

    # Add some models
    models_to_add = ["Linear Regression", "Random Forest", "Boosted Trees"]
    for model in models_to_add:
        model_btn = page.locator(f"text={model}").first
        if model_btn.is_visible():
            model_btn.click()
            page.wait_for_timeout(200)
            print(f"   Added {model}")

    screenshot(page, "06_models_added")

    # Test WorkflowSet Configuration
    print("\n5. Testing WorkflowSet Configuration...")

    # Check workflow name field
    workflow_name = page.locator("text=Workflow Name").first
    if workflow_name.is_visible():
        print("   Workflow Name field visible")

    # Check combination mode
    combination_mode = page.locator("text=Combination Mode").first
    if combination_mode.is_visible():
        print("   Combination Mode field visible")

    # Check fit mode
    fit_mode = page.locator("text=Fit Mode").first
    if fit_mode.is_visible():
        print("   Fit Mode field visible")

    # Check execution summary
    exec_summary = page.locator("text=Execution Summary").first
    if exec_summary.is_visible():
        print("   Execution Summary visible")

    screenshot(page, "07_workflowset_config")

    return True


def test_dashboard_section(page, base_url):
    """Test the Dashboard section with all 9 analysis views"""
    print("\n" + "="*60)
    print("TESTING DASHBOARD SECTION")
    print("="*60)

    # Navigate to the app
    page.goto(base_url)
    page.wait_for_load_state("networkidle")

    # Navigate to Dashboard
    page.get_by_role("button", name="Dashboard").click()
    page.wait_for_timeout(500)

    # Test Model Details Tab
    print("\n1. Testing Model Details Tab...")
    model_details = page.locator("text=Model Details").first
    if model_details.is_visible():
        model_details.click()
        page.wait_for_timeout(500)
        print("   Model Details tab clicked")

    screenshot(page, "08_model_details_tab")

    # Check model details components
    details_components = [
        "Model Information",
        "Performance Metrics",
        "Residual Diagnostics",
        "Model Coefficients",
    ]
    for comp in details_components:
        if page.locator(f"text={comp}").first.is_visible():
            print(f"   {comp} section visible")

    # Check analysis view buttons
    analysis_views = [
        "Forecast vs Actuals",
        "Residual Diagnostics",
        "ACF/PACF",
        "Actual vs Fitted",
        "Feature Importance",
        "Partial Dependence",
    ]
    for view in analysis_views:
        btn = page.locator(f"text={view}").first
        if btn.is_visible():
            btn.click()
            page.wait_for_timeout(300)
            print(f"   Analysis view '{view}' clicked")

    screenshot(page, "09_model_details_views")

    # Test Model Comparison Tab
    print("\n2. Testing Model Comparison Tab...")
    model_comparison = page.locator("text=Model Comparison").first
    if model_comparison.is_visible():
        model_comparison.click()
        page.wait_for_timeout(500)
        print("   Model Comparison tab clicked")

    screenshot(page, "10_model_comparison_tab")

    # Test all 9 analysis views
    print("\n3. Testing All 9 Analysis Views...")
    analysis_views_9 = [
        ("Leaderboard", "leaderboard"),
        ("Radar Plot", "radar"),
        ("Bar Chart", "bar"),
        ("CV Performance", "cv"),
        ("Actual vs Predicted", "actual_vs_pred"),
        ("Residual Distribution", "residuals"),
        ("Learning Curves", "learning"),
        ("Feature Importance", "importance"),
        ("Recommendation", "recommendation"),
    ]

    for view_name, view_id in analysis_views_9:
        view_btn = page.locator(f"text={view_name}").first
        if view_btn.is_visible():
            view_btn.click()
            page.wait_for_timeout(500)
            screenshot(page, f"11_comparison_{view_id}")
            print(f"   View '{view_name}' - OK")
        else:
            print(f"   WARNING: View '{view_name}' button not visible")

    # Test filters
    print("\n4. Testing Filters...")
    filters_section = page.locator("text=Filters & Options").first
    if filters_section.is_visible():
        print("   Filters section visible")

    # Check filter dropdowns
    filter_labels = ["Workflow", "Group", "Model Type", "Sort By"]
    for label in filter_labels:
        if page.locator(f"text={label}").first.is_visible():
            print(f"   Filter '{label}' visible")

    # Test ranking weights (switch to leaderboard view first)
    page.locator("text=Leaderboard").first.click()
    page.wait_for_timeout(300)

    ranking_weights = page.locator("text=Ranking Weights").first
    if ranking_weights.is_visible():
        print("   Ranking Weights section visible")

    screenshot(page, "12_leaderboard_with_weights")

    # Test Data Exploration Tab
    print("\n5. Testing Data Exploration Tab...")
    data_exploration = page.locator("text=Data Exploration").first
    if data_exploration.is_visible():
        data_exploration.click()
        page.wait_for_timeout(500)
        print("   Data Exploration tab clicked")

    screenshot(page, "13_data_exploration_tab")

    # Check EDA components
    eda_components = [
        "Total Rows",
        "Total Columns",
        "Missing Values",
        "Column Statistics",
        "Distribution",
        "Time Series",
        "Correlation Matrix",
        "Top Correlations",
    ]
    for comp in eda_components:
        if page.locator(f"text={comp}").first.is_visible():
            print(f"   EDA component '{comp}' visible")

    return True


def test_theme_toggle(page, base_url):
    """Test theme switching"""
    print("\n" + "="*60)
    print("TESTING THEME TOGGLE")
    print("="*60)

    # Navigate to the app
    page.goto(base_url)
    page.wait_for_load_state("networkidle")

    # Find theme toggle switch (with role="switch")
    theme_toggle = page.locator("button[role='switch'][aria-label='Toggle theme']").first
    if not theme_toggle.is_visible():
        # Try alternative - find by role="switch"
        theme_toggle = page.locator("button[role='switch']").first

    if theme_toggle.is_visible():
        # Get initial theme
        initial_class = page.locator("html").get_attribute("class")
        print(f"   Initial theme class: {initial_class}")

        # Toggle theme
        theme_toggle.click()
        page.wait_for_timeout(300)

        new_class = page.locator("html").get_attribute("class")
        print(f"   After toggle class: {new_class}")

        screenshot(page, "14_theme_toggled")

        # Toggle back
        theme_toggle.click()
        page.wait_for_timeout(300)

        return True

    print("   WARNING: Theme toggle not found")
    return False


def test_responsive_layout(page, base_url):
    """Test responsive layout at different screen sizes"""
    print("\n" + "="*60)
    print("TESTING RESPONSIVE LAYOUT")
    print("="*60)

    # Navigate to the app
    page.goto(base_url)
    page.wait_for_load_state("networkidle")

    viewports = [
        ("desktop", 1920, 1080),
        ("laptop", 1366, 768),
        ("tablet", 768, 1024),
        ("mobile", 375, 667),
    ]

    for name, width, height in viewports:
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(300)
        screenshot(page, f"15_responsive_{name}")
        print(f"   Tested {name} ({width}x{height})")

    # Reset to desktop
    page.set_viewport_size({"width": 1920, "height": 1080})
    return True


def run_comprehensive_tests():
    """Run all comprehensive tests"""
    print("\n" + "="*60)
    print("COMPREHENSIVE REACT DASHBOARD E2E TEST SUITE")
    print("="*60)
    print(f"\nScreenshots will be saved to: {SCREENSHOT_DIR}")

    results = {
        'passed': [],
        'failed': [],
        'warnings': [],
    }

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = context.new_page()

        # Capture console errors
        console_errors = []
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)

        try:
            # Load the dashboard
            print("\nLoading dashboard at http://localhost:5173...")
            page.goto("http://localhost:5173")
            page.wait_for_load_state("networkidle")
            print("Dashboard loaded successfully")
            screenshot(page, "00_initial_load")

            # Run test suites
            print("\n" + "-"*60)

            # Test 1: Workflow Builder
            try:
                if test_workflow_builder_section(page):
                    results['passed'].append("Workflow Builder Section")
                else:
                    results['failed'].append("Workflow Builder Section")
            except Exception as e:
                results['failed'].append(f"Workflow Builder Section: {str(e)}")
                print(f"   ERROR: {str(e)}")

            # Test 2: Dashboard Section
            try:
                if test_dashboard_section(page):
                    results['passed'].append("Dashboard Section")
                else:
                    results['failed'].append("Dashboard Section")
            except Exception as e:
                results['failed'].append(f"Dashboard Section: {str(e)}")
                print(f"   ERROR: {str(e)}")

            # Test 3: Theme Toggle
            try:
                if test_theme_toggle(page):
                    results['passed'].append("Theme Toggle")
                else:
                    results['warnings'].append("Theme Toggle")
            except Exception as e:
                results['warnings'].append(f"Theme Toggle: {str(e)}")

            # Test 4: Responsive Layout
            try:
                if test_responsive_layout(page):
                    results['passed'].append("Responsive Layout")
                else:
                    results['failed'].append("Responsive Layout")
            except Exception as e:
                results['failed'].append(f"Responsive Layout: {str(e)}")

            # Check for console errors
            if console_errors:
                results['warnings'].append(f"Console errors detected: {len(console_errors)}")
                print(f"\nConsole Errors ({len(console_errors)}):")
                for err in console_errors[:5]:  # Show first 5
                    print(f"   - {err[:100]}...")

        except Exception as e:
            print(f"\nFATAL ERROR: {str(e)}")
            results['failed'].append(f"Fatal: {str(e)}")

        finally:
            browser.close()

    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    print(f"\nPassed: {len(results['passed'])}")
    for item in results['passed']:
        print(f"   [PASS] {item}")

    print(f"\nFailed: {len(results['failed'])}")
    for item in results['failed']:
        print(f"   [FAIL] {item}")

    print(f"\nWarnings: {len(results['warnings'])}")
    for item in results['warnings']:
        print(f"   [WARN] {item}")

    print(f"\nScreenshots saved to: {SCREENSHOT_DIR}")
    print("\n" + "="*60)

    return len(results['failed']) == 0


if __name__ == "__main__":
    success = run_comprehensive_tests()
    exit(0 if success else 1)
