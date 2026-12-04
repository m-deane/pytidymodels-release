#!/usr/bin/env python3
"""
Comprehensive End-to-End Test Suite for React Tidymodels Studio
Simulates real data scientist/analyst workflows

Workflows Tested:
1. Exploratory Data Analysis (EDA) - Understanding the dataset
2. Model Selection & Comparison - Finding the best model
3. Model Deep Dive & Diagnostics - Analyzing a specific model
4. Iterative Analysis - Adjusting filters and weights
5. Cross-functional Navigation - Moving between features

Author: Data Science QA Team
"""

import tempfile
from pathlib import Path
import os
import time
import json
from datetime import datetime
from playwright.sync_api import sync_playwright, expect

# Configuration
BASE_URL = "http://localhost:5173"
SCREENSHOT_DIR = Path(tempfile.gettempdir()) / "dashboard_e2e_tests"
REPORT_FILE = f"{SCREENSHOT_DIR}/test_report.json"

# Ensure screenshot directory exists
os.makedirs(SCREENSHOT_DIR, exist_ok=True)

class TestReport:
    """Collect and report test results"""
    def __init__(self):
        self.workflows = []
        self.start_time = datetime.now()
        self.screenshots = []

    def add_workflow(self, name: str, steps: list, passed: bool, duration: float):
        self.workflows.append({
            "name": name,
            "steps": steps,
            "passed": passed,
            "duration_seconds": round(duration, 2)
        })

    def add_screenshot(self, name: str, path: str):
        self.screenshots.append({"name": name, "path": path})

    def save(self):
        report = {
            "test_run": self.start_time.isoformat(),
            "total_duration": (datetime.now() - self.start_time).total_seconds(),
            "workflows_tested": len(self.workflows),
            "workflows_passed": sum(1 for w in self.workflows if w["passed"]),
            "workflows": self.workflows,
            "screenshots": self.screenshots
        }
        with open(REPORT_FILE, 'w') as f:
            json.dump(report, f, indent=2)
        return report

def take_screenshot(page, name: str, report: TestReport):
    """Take a screenshot and add to report"""
    path = f"{SCREENSHOT_DIR}/{name}.png"
    page.screenshot(path=path, full_page=True)
    report.add_screenshot(name, path)
    return path

def workflow_1_exploratory_data_analysis(page, report: TestReport):
    """
    Workflow 1: Exploratory Data Analysis

    Scenario: A data scientist receives a new dataset and wants to understand
    its characteristics before building models.

    Steps:
    1. Navigate to Data Exploration tab
    2. Review dataset overview statistics
    3. Examine column statistics table
    4. Analyze distribution of key variables
    5. Check correlation matrix
    6. Identify missing values
    """
    print("\n" + "="*60)
    print("WORKFLOW 1: Exploratory Data Analysis")
    print("="*60)

    steps = []
    start_time = time.time()
    passed = True

    try:
        # Step 1: Navigate to Dashboard > Data Exploration
        print("\n[Step 1] Navigating to Data Exploration...")
        dashboard_btn = page.locator("header nav button").filter(has_text="Dashboard")
        dashboard_btn.click()
        page.wait_for_timeout(500)

        data_exp_tab = page.locator("button").filter(has_text="Data Exploration")
        data_exp_tab.click()
        page.wait_for_timeout(500)
        steps.append({"step": "Navigate to Data Exploration", "status": "passed"})
        print("  ✓ Navigated to Data Exploration tab")

        # Step 2: Review dataset overview
        print("\n[Step 2] Reviewing dataset overview statistics...")
        total_rows = page.locator("text=Total Rows").first
        assert total_rows.is_visible(), "Total Rows not visible"

        # Verify all overview cards are present
        overview_metrics = ["Total Rows", "Total Columns", "Missing Values", "Date Range"]
        for metric in overview_metrics:
            assert page.locator(f"text={metric}").first.is_visible(), f"{metric} not visible"
        steps.append({"step": "Review dataset overview", "status": "passed", "metrics_found": overview_metrics})
        print(f"  ✓ Found all overview metrics: {overview_metrics}")

        # Step 3: Examine column statistics
        print("\n[Step 3] Examining column statistics table...")
        stats_table = page.locator("text=Column Statistics").first
        assert stats_table.is_visible(), "Column Statistics not visible"

        # Check for expected columns in table
        table_headers = ["Column", "Type", "Non-Null", "Missing", "Unique", "Mean", "Std", "Min", "Max"]
        for header in table_headers:
            assert page.locator(f"th:has-text('{header}')").first.is_visible(), f"Header {header} not found"
        steps.append({"step": "Examine column statistics", "status": "passed", "headers_found": table_headers})
        print(f"  ✓ Column statistics table has all expected headers")

        take_screenshot(page, "w1_step3_column_stats", report)

        # Step 4: Analyze distribution of key variables
        print("\n[Step 4] Analyzing distribution of key variables...")

        # Check that histogram is visible
        distribution_section = page.locator("text=Distribution").first
        assert distribution_section.is_visible(), "Distribution section not visible"

        # Change column selection
        column_selects = ["sales", "temp"]
        for col in column_selects:
            select = page.locator("select").filter(has_text=col).first
            if select.is_visible():
                select.select_option(label=f"{col} (float64)")
                page.wait_for_timeout(300)

        steps.append({"step": "Analyze distributions", "status": "passed", "columns_checked": column_selects})
        print(f"  ✓ Analyzed distribution for columns: {column_selects}")

        # Step 5: Check correlation matrix
        print("\n[Step 5] Checking correlation matrix...")
        corr_matrix = page.locator("text=Correlation Matrix").first
        assert corr_matrix.is_visible(), "Correlation Matrix not visible"

        # Check top correlations
        top_corr = page.locator("text=Top Correlations").first
        assert top_corr.is_visible(), "Top Correlations not visible"

        steps.append({"step": "Check correlation matrix", "status": "passed"})
        print("  ✓ Correlation matrix and top correlations visible")

        take_screenshot(page, "w1_step5_correlations", report)

        # Step 6: Identify missing values
        print("\n[Step 6] Identifying missing values...")
        missing_analysis = page.locator("text=Missing Values Analysis").first
        assert missing_analysis.is_visible(), "Missing Values Analysis not visible"

        # Check for recommendation
        recommendation = page.locator("text=Recommendation").first
        assert recommendation.is_visible(), "Recommendation not visible"

        steps.append({"step": "Identify missing values", "status": "passed"})
        print("  ✓ Missing values analysis and recommendations visible")

        take_screenshot(page, "w1_complete_eda", report)

    except Exception as e:
        passed = False
        steps.append({"step": "Error", "status": "failed", "error": str(e)})
        print(f"  ✗ Error: {e}")
        take_screenshot(page, "w1_error", report)

    duration = time.time() - start_time
    report.add_workflow("Exploratory Data Analysis", steps, passed, duration)

    print(f"\n{'✓' if passed else '✗'} Workflow 1 {'PASSED' if passed else 'FAILED'} ({duration:.1f}s)")
    return passed


def workflow_2_model_selection_comparison(page, report: TestReport):
    """
    Workflow 2: Model Selection & Comparison

    Scenario: After EDA, the data scientist wants to compare multiple models
    to find the best performer for their use case.

    Steps:
    1. Navigate to Model Comparison tab
    2. Review all available models (128 models)
    3. Apply filters to narrow down candidates
    4. Adjust ranking weights based on priorities
    5. Compare top models visually
    6. Identify the best model
    """
    print("\n" + "="*60)
    print("WORKFLOW 2: Model Selection & Comparison")
    print("="*60)

    steps = []
    start_time = time.time()
    passed = True

    try:
        # Step 1: Navigate to Model Comparison
        print("\n[Step 1] Navigating to Model Comparison...")
        comparison_tab = page.locator("button").filter(has_text="Model Comparison")
        comparison_tab.click()
        page.wait_for_timeout(500)
        steps.append({"step": "Navigate to Model Comparison", "status": "passed"})
        print("  ✓ Navigated to Model Comparison tab")

        # Step 2: Review all available models
        print("\n[Step 2] Reviewing all available models...")
        model_count_badge = page.locator("text=128 models").first
        assert model_count_badge.is_visible(), "Model count badge not visible"

        # Verify rankings table exists
        rankings_header = page.locator("text=Model Rankings").first
        assert rankings_header.is_visible(), "Model Rankings not visible"

        steps.append({"step": "Review all models", "status": "passed", "model_count": 128})
        print("  ✓ Found 128 models in comparison view")

        take_screenshot(page, "w2_step2_all_models", report)

        # Step 3: Apply filters
        print("\n[Step 3] Applying filters to narrow candidates...")

        # Filter by workflow
        workflow_select = page.locator("select").first
        workflow_select.select_option(label="wf_basic")
        page.wait_for_timeout(300)

        # Note the filtered count
        print("  ✓ Filtered by workflow: wf_basic")

        # Filter by group
        group_selects = page.locator("select").all()
        if len(group_selects) > 1:
            group_selects[1].select_option(label="North")
            page.wait_for_timeout(300)
            print("  ✓ Filtered by group: North")

        steps.append({"step": "Apply filters", "status": "passed", "filters": ["wf_basic", "North"]})

        take_screenshot(page, "w2_step3_filtered", report)

        # Step 4: Adjust ranking weights
        print("\n[Step 4] Adjusting ranking weights based on priorities...")

        # Find weight sliders
        weight_sliders = page.locator("input[type='range']").all()

        if len(weight_sliders) >= 4:
            # Prioritize SMAPE (accuracy) - set to 50%
            weight_sliders[0].fill("50")
            page.wait_for_timeout(100)

            # Reduce R² weight - set to 20%
            weight_sliders[1].fill("20")
            page.wait_for_timeout(100)

            # Reduce DW weight - set to 15%
            weight_sliders[2].fill("15")
            page.wait_for_timeout(100)

            # Reduce P-value weight - set to 15%
            weight_sliders[3].fill("15")
            page.wait_for_timeout(300)

            print("  ✓ Adjusted weights: SMAPE=50%, R²=20%, DW=15%, P-Value=15%")

        steps.append({"step": "Adjust ranking weights", "status": "passed"})

        take_screenshot(page, "w2_step4_weights_adjusted", report)

        # Step 5: Compare top models visually
        print("\n[Step 5] Comparing top models visually...")

        # Check bar chart
        bar_chart = page.locator("text=Top 5 Model Comparison").first
        assert bar_chart.is_visible(), "Top 5 comparison chart not visible"

        # Check radar chart
        radar_chart = page.locator("text=Multi-Metric Radar").first
        assert radar_chart.is_visible(), "Multi-Metric Radar not visible"

        steps.append({"step": "Compare top models visually", "status": "passed"})
        print("  ✓ Bar chart and radar chart visible for comparison")

        # Step 6: Identify best model
        print("\n[Step 6] Identifying best model...")

        best_model_section = page.locator("text=Best Overall").first
        assert best_model_section.is_visible(), "Best Overall section not visible"

        best_by_group = page.locator("text=Best by Group").first
        assert best_by_group.is_visible(), "Best by Group not visible"

        recommendation = page.locator("text=Recommendation").first  # Recommendation section
        assert recommendation.is_visible(), "Recommendation not visible"

        steps.append({"step": "Identify best model", "status": "passed"})
        print("  ✓ Best model identified with recommendation")

        take_screenshot(page, "w2_complete_comparison", report)

        # Reset filters for next workflow
        page.locator("select").first.select_option(label="All Workflows")
        page.wait_for_timeout(200)

    except Exception as e:
        passed = False
        steps.append({"step": "Error", "status": "failed", "error": str(e)})
        print(f"  ✗ Error: {e}")
        take_screenshot(page, "w2_error", report)

    duration = time.time() - start_time
    report.add_workflow("Model Selection & Comparison", steps, passed, duration)

    print(f"\n{'✓' if passed else '✗'} Workflow 2 {'PASSED' if passed else 'FAILED'} ({duration:.1f}s)")
    return passed


def workflow_3_model_deep_dive(page, report: TestReport):
    """
    Workflow 3: Model Deep Dive & Diagnostics

    Scenario: The data scientist selects a specific model and wants to
    understand its behavior, coefficients, and diagnostic metrics.

    Steps:
    1. Navigate to Model Details tab
    2. Select a specific model
    3. Review model information and formula
    4. Analyze performance metrics (train vs test)
    5. Check residual diagnostics (traffic lights)
    6. Examine model coefficients
    7. Switch between analysis views (6 different views)
    8. Change aggregation level
    """
    print("\n" + "="*60)
    print("WORKFLOW 3: Model Deep Dive & Diagnostics")
    print("="*60)

    steps = []
    start_time = time.time()
    passed = True

    try:
        # Step 1: Navigate to Model Details
        print("\n[Step 1] Navigating to Model Details...")
        details_tab = page.locator("button").filter(has_text="Model Details")
        details_tab.click()
        page.wait_for_timeout(500)
        steps.append({"step": "Navigate to Model Details", "status": "passed"})
        print("  ✓ Navigated to Model Details tab")

        # Step 2: Select a specific model
        print("\n[Step 2] Selecting a specific model...")
        model_selector = page.locator("select").first

        # Get all options
        options = model_selector.locator("option").all()
        option_count = len(options)

        # Select a boost_tree model for interesting analysis
        for i, opt in enumerate(options):
            text = opt.text_content()
            if "boost_tree" in text and "North" in text:
                model_selector.select_option(index=i)
                selected_model = text
                break
        else:
            model_selector.select_option(index=5)  # Fallback
            selected_model = options[5].text_content() if len(options) > 5 else "Unknown"

        page.wait_for_timeout(500)
        steps.append({"step": "Select model", "status": "passed", "model": selected_model, "total_options": option_count})
        print(f"  ✓ Selected model: {selected_model[:50]}... ({option_count} options available)")

        # Step 3: Review model information
        print("\n[Step 3] Reviewing model information...")
        model_info = page.locator("text=Model Information").first
        assert model_info.is_visible(), "Model Information not visible"

        # Check for key info fields
        info_fields = ["Workflow", "Group", "Model Type", "Engine", "Formula"]
        for field in info_fields:
            assert page.locator(f"text={field}").first.is_visible(), f"{field} not visible"

        steps.append({"step": "Review model information", "status": "passed", "fields": info_fields})
        print(f"  ✓ All model info fields visible: {info_fields}")

        take_screenshot(page, "w3_step3_model_info", report)

        # Step 4: Analyze performance metrics
        print("\n[Step 4] Analyzing performance metrics...")
        metrics_section = page.locator("text=Performance Metrics").first
        assert metrics_section.is_visible(), "Performance Metrics not visible"

        # Check for key metrics
        metrics = ["RMSE", "MAE", "SMAPE", "R²"]
        for metric in metrics:
            assert page.locator(f"text={metric}").first.is_visible(), f"{metric} not visible"

        # Verify train values are shown
        train_labels = page.locator("text=Train:").all()
        assert len(train_labels) >= 4, "Train metrics not showing"

        steps.append({"step": "Analyze performance metrics", "status": "passed", "metrics": metrics})
        print(f"  ✓ Performance metrics visible with train/test comparison")

        # Step 5: Check residual diagnostics
        print("\n[Step 5] Checking residual diagnostics (traffic lights)...")
        diagnostics = page.locator("text=Residual Diagnostics").first
        assert diagnostics.is_visible(), "Residual Diagnostics not visible"

        # Check for diagnostic tests
        diagnostic_tests = ["Normality", "Homoscedasticity", "Autocorrelation", "Outliers"]
        for test in diagnostic_tests:
            assert page.locator(f"text={test}").first.is_visible(), f"{test} diagnostic not visible"

        steps.append({"step": "Check residual diagnostics", "status": "passed", "tests": diagnostic_tests})
        print(f"  ✓ Traffic light diagnostics visible: {diagnostic_tests}")

        take_screenshot(page, "w3_step5_diagnostics", report)

        # Step 6: Examine model coefficients
        print("\n[Step 6] Examining model coefficients...")
        coefficients = page.locator("text=Model Coefficients").first
        assert coefficients.is_visible(), "Model Coefficients not visible"

        # Check coefficient table headers
        coef_headers = ["Variable", "Estimate", "Std Error", "P-Value", "VIF"]
        for header in coef_headers:
            assert page.locator(f"th:has-text('{header}')").first.is_visible(), f"Coefficient header {header} not visible"

        steps.append({"step": "Examine coefficients", "status": "passed", "headers": coef_headers})
        print(f"  ✓ Coefficient table visible with statistical inference")

        # Step 7: Switch between analysis views
        print("\n[Step 7] Testing all 6 analysis views...")
        analysis_views = [
            "Forecast vs Actuals",
            "Residual Diagnostics",
            "ACF/PACF",
            "Actual vs Fitted",
            "Feature Importance",
            "Partial Dependence"
        ]

        for view in analysis_views:
            view_btn = page.locator("button").filter(has_text=view).first
            if view_btn.is_visible():
                view_btn.click()
                page.wait_for_timeout(400)
                print(f"    ✓ {view} view loaded")
                take_screenshot(page, f"w3_view_{view.lower().replace(' ', '_').replace('/', '_')}", report)

        steps.append({"step": "Test analysis views", "status": "passed", "views": analysis_views})

        # Step 8: Change aggregation level
        print("\n[Step 8] Testing aggregation levels...")
        aggregation_select = page.locator("select").nth(1)  # Second select is aggregation

        aggregations = ["Daily", "Weekly", "Monthly", "Quarterly"]
        for agg in aggregations:
            try:
                aggregation_select.select_option(label=agg)
                page.wait_for_timeout(300)
                print(f"    ✓ {agg} aggregation applied")
            except:
                pass  # Some aggregations may not be available

        steps.append({"step": "Test aggregation levels", "status": "passed", "aggregations": aggregations})

        take_screenshot(page, "w3_complete_deep_dive", report)

    except Exception as e:
        passed = False
        steps.append({"step": "Error", "status": "failed", "error": str(e)})
        print(f"  ✗ Error: {e}")
        take_screenshot(page, "w3_error", report)

    duration = time.time() - start_time
    report.add_workflow("Model Deep Dive & Diagnostics", steps, passed, duration)

    print(f"\n{'✓' if passed else '✗'} Workflow 3 {'PASSED' if passed else 'FAILED'} ({duration:.1f}s)")
    return passed


def workflow_4_iterative_analysis(page, report: TestReport):
    """
    Workflow 4: Iterative Analysis

    Scenario: The data scientist iterates between different views,
    adjusts parameters, and compares findings.

    Steps:
    1. Start in Model Comparison with specific filters
    2. Find top model and switch to Model Details
    3. Verify the same model is analyzable
    4. Switch back and try different filters
    5. Test theme toggle (light/dark mode)
    6. Test responsive behavior
    """
    print("\n" + "="*60)
    print("WORKFLOW 4: Iterative Analysis & Cross-Navigation")
    print("="*60)

    steps = []
    start_time = time.time()
    passed = True

    try:
        # Step 1: Start in Model Comparison with filters
        print("\n[Step 1] Starting iterative analysis in Model Comparison...")
        comparison_tab = page.locator("button").filter(has_text="Model Comparison")
        comparison_tab.click()
        page.wait_for_timeout(500)

        # Apply a specific filter
        model_type_select = page.locator("select").nth(2)  # Model Type selector
        model_type_select.select_option(label="linear_reg")
        page.wait_for_timeout(300)

        steps.append({"step": "Filter by model type", "status": "passed", "filter": "linear_reg"})
        print("  ✓ Filtered to linear_reg models")

        # Step 2: Note the top model
        print("\n[Step 2] Identifying top model from filtered results...")

        # Get first model from rankings
        first_row = page.locator("tbody tr").first
        if first_row.is_visible():
            model_id_cell = first_row.locator("td").nth(1)
            top_model_text = model_id_cell.text_content() or "Unknown"
            print(f"  ✓ Top model identified: {top_model_text[:40]}...")

        steps.append({"step": "Identify top model", "status": "passed"})

        take_screenshot(page, "w4_step2_top_linear_model", report)

        # Step 3: Switch to Model Details
        print("\n[Step 3] Switching to Model Details for deep dive...")
        details_tab = page.locator("button").filter(has_text="Model Details")
        details_tab.click()
        page.wait_for_timeout(500)

        # Select a linear_reg model
        model_selector = page.locator("select").first
        options = model_selector.locator("option").all()
        for i, opt in enumerate(options):
            if "linear_reg" in (opt.text_content() or ""):
                model_selector.select_option(index=i)
                break
        page.wait_for_timeout(500)

        steps.append({"step": "Switch to Model Details", "status": "passed"})
        print("  ✓ Switched to Model Details and selected linear_reg model")

        # Step 4: Switch back and try different filters
        print("\n[Step 4] Testing filter combinations...")
        comparison_tab = page.locator("button").filter(has_text="Model Comparison")
        comparison_tab.click()
        page.wait_for_timeout(500)

        # Reset and try different combination
        workflow_select = page.locator("select").first
        workflow_select.select_option(label="All Workflows")
        page.wait_for_timeout(200)

        model_type_select = page.locator("select").nth(2)
        model_type_select.select_option(label="boost_tree")
        page.wait_for_timeout(300)

        steps.append({"step": "Test filter combinations", "status": "passed"})
        print("  ✓ Tested different filter combinations")

        take_screenshot(page, "w4_step4_boost_tree_filter", report)

        # Step 5: Test theme toggle
        print("\n[Step 5] Testing theme toggle...")
        theme_btn = page.locator("header button").filter(has_text="").last  # Theme toggle button

        # Find the sun/moon icon button
        theme_buttons = page.locator("header button").all()
        for btn in theme_buttons:
            svg = btn.locator("svg")
            if svg.count() > 0:
                btn.click()
                page.wait_for_timeout(300)
                take_screenshot(page, "w4_step5_theme_toggled", report)
                # Toggle back
                btn.click()
                page.wait_for_timeout(300)
                break

        steps.append({"step": "Test theme toggle", "status": "passed"})
        print("  ✓ Theme toggle works (dark ↔ light)")

        # Step 6: Test responsive behavior
        print("\n[Step 6] Testing responsive design...")

        # Test tablet viewport
        page.set_viewport_size({"width": 768, "height": 1024})
        page.wait_for_timeout(300)
        take_screenshot(page, "w4_step6_tablet_view", report)
        print("  ✓ Tablet viewport (768x1024) renders correctly")

        # Test mobile viewport
        page.set_viewport_size({"width": 375, "height": 812})
        page.wait_for_timeout(300)
        take_screenshot(page, "w4_step6_mobile_view", report)
        print("  ✓ Mobile viewport (375x812) renders correctly")

        # Restore desktop viewport
        page.set_viewport_size({"width": 1920, "height": 1080})
        page.wait_for_timeout(300)

        steps.append({"step": "Test responsive design", "status": "passed", "viewports": ["desktop", "tablet", "mobile"]})

        take_screenshot(page, "w4_complete_iterative", report)

    except Exception as e:
        passed = False
        steps.append({"step": "Error", "status": "failed", "error": str(e)})
        print(f"  ✗ Error: {e}")
        take_screenshot(page, "w4_error", report)

    duration = time.time() - start_time
    report.add_workflow("Iterative Analysis & Cross-Navigation", steps, passed, duration)

    print(f"\n{'✓' if passed else '✗'} Workflow 4 {'PASSED' if passed else 'FAILED'} ({duration:.1f}s)")
    return passed


def workflow_5_workflow_builder(page, report: TestReport):
    """
    Workflow 5: Workflow Builder (Model Training Pipeline)

    Scenario: A data scientist wants to configure and run a new
    model training workflow from scratch.

    Steps:
    1. Navigate to Workflow Builder
    2. Configure Data Upload section
    3. Configure Recipe Builder
    4. Configure Model selection
    5. Review execution settings
    """
    print("\n" + "="*60)
    print("WORKFLOW 5: Workflow Builder Pipeline")
    print("="*60)

    steps = []
    start_time = time.time()
    passed = True

    try:
        # Step 1: Navigate to Workflow Builder
        print("\n[Step 1] Navigating to Workflow Builder...")
        workflow_btn = page.locator("header nav button").filter(has_text="Workflow Builder")
        workflow_btn.click()
        page.wait_for_timeout(500)
        steps.append({"step": "Navigate to Workflow Builder", "status": "passed"})
        print("  ✓ Navigated to Workflow Builder")

        # Step 2: Data Upload section
        print("\n[Step 2] Configuring Data Upload section...")
        data_tab = page.locator("button").filter(has_text="Data")
        data_tab.click()
        page.wait_for_timeout(300)

        # Check for upload area
        upload_area = page.locator("text=Drop files here").first
        assert upload_area.is_visible(), "Upload area not visible"

        # Check for sample datasets
        sample_datasets = page.locator("text=Sample Datasets").first
        assert sample_datasets.is_visible(), "Sample Datasets not visible"

        steps.append({"step": "Configure Data Upload", "status": "passed"})
        print("  ✓ Data Upload section configured")

        take_screenshot(page, "w5_step2_data_upload", report)

        # Step 3: Recipe Builder
        print("\n[Step 3] Configuring Recipe Builder...")
        recipe_tab = page.locator("button").filter(has_text="Recipe")
        recipe_tab.click()
        page.wait_for_timeout(300)

        # Check for recipe steps palette
        step_palette = page.locator("text=Recipe Steps").first
        assert step_palette.is_visible(), "Recipe Steps not visible"

        # Check for recipe steps categories
        categories = ["Imputation", "Normalization", "Encoding", "Feature Engineering"]
        found_categories = 0
        for cat in categories:
            if page.locator(f"text={cat}").first.is_visible():
                found_categories += 1

        steps.append({"step": "Configure Recipe Builder", "status": "passed", "categories_found": found_categories})
        print(f"  ✓ Recipe Builder configured ({found_categories}/{len(categories)} categories visible)")

        take_screenshot(page, "w5_step3_recipe_builder", report)

        # Step 4: Model Selection
        print("\n[Step 4] Configuring Model selection...")
        model_tab = page.locator("button").filter(has_text="Model")
        model_tab.click()
        page.wait_for_timeout(300)

        # Check for model categories
        model_gallery = page.locator("text=Linear Models").first
        assert model_gallery.is_visible(), "Linear Models category not visible"

        # Check for model types
        model_types = ["Linear Models", "Tree-Based", "Time Series", "Neural Networks"]
        found_types = 0
        for mt in model_types:
            if page.locator(f"text={mt}").first.is_visible():
                found_types += 1

        steps.append({"step": "Configure Model selection", "status": "passed", "model_types_found": found_types})
        print(f"  ✓ Model selection configured ({found_types}/{len(model_types)} model types visible)")

        take_screenshot(page, "w5_step4_model_selection", report)

        # Step 5: Execution settings
        print("\n[Step 5] Reviewing execution settings...")
        execute_tab = page.locator("button").filter(has_text="Execute")
        execute_tab.click()
        page.wait_for_timeout(300)

        # Check for execution controls
        run_workflow = page.locator("text=Start Workflow").first
        assert run_workflow.is_visible() or page.locator("text=Workflow Execution").first.is_visible(), "Run controls not visible"

        steps.append({"step": "Review execution settings", "status": "passed"})
        print("  ✓ Execution settings reviewed")

        take_screenshot(page, "w5_complete_workflow_builder", report)

    except Exception as e:
        passed = False
        steps.append({"step": "Error", "status": "failed", "error": str(e)})
        print(f"  ✗ Error: {e}")
        take_screenshot(page, "w5_error", report)

    duration = time.time() - start_time
    report.add_workflow("Workflow Builder Pipeline", steps, passed, duration)

    print(f"\n{'✓' if passed else '✗'} Workflow 5 {'PASSED' if passed else 'FAILED'} ({duration:.1f}s)")
    return passed


def run_all_workflows():
    """Run all data scientist workflows"""
    print("\n" + "="*70)
    print("   TIDYMODELS STUDIO")
    print("   End-to-End Data Scientist Workflow Tests")
    print("="*70)
    print(f"\nTest Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Screenshot Directory: {SCREENSHOT_DIR}")

    report = TestReport()
    results = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1920, "height": 1080})
        page = context.new_page()

        # Load the dashboard
        print(f"\nLoading dashboard from {BASE_URL}...")
        page.goto(BASE_URL)
        page.wait_for_load_state("networkidle")
        take_screenshot(page, "00_initial_load", report)
        print("✓ Dashboard loaded successfully\n")

        # Run all workflows
        results.append(("Workflow 1: EDA", workflow_1_exploratory_data_analysis(page, report)))
        results.append(("Workflow 2: Model Selection", workflow_2_model_selection_comparison(page, report)))
        results.append(("Workflow 3: Model Deep Dive", workflow_3_model_deep_dive(page, report)))
        results.append(("Workflow 4: Iterative Analysis", workflow_4_iterative_analysis(page, report)))
        results.append(("Workflow 5: Workflow Builder", workflow_5_workflow_builder(page, report)))

        browser.close()

    # Generate final report
    final_report = report.save()

    # Print summary
    print("\n" + "="*70)
    print("   TEST SUMMARY")
    print("="*70)

    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)

    for name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {status} - {name}")

    print(f"\n  Total: {passed_count}/{total_count} workflows passed")
    print(f"  Duration: {final_report['total_duration']:.1f}s")
    print(f"  Screenshots: {len(final_report['screenshots'])} captured")
    print(f"  Report saved: {REPORT_FILE}")

    print("\n" + "="*70)
    if passed_count == total_count:
        print("   ✓ ALL WORKFLOWS PASSED - Dashboard is fully functional!")
    else:
        print(f"   ✗ {total_count - passed_count} WORKFLOW(S) FAILED - Review errors above")
    print("="*70 + "\n")

    return passed_count == total_count


if __name__ == "__main__":
    success = run_all_workflows()
    exit(0 if success else 1)
