"""
Test script for the enhanced Model Comparison Dashboard views
"""
import tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright

TMPDIR = Path(tempfile.gettempdir())

def test_dashboard_views():
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()

        print("1. Loading dashboard...")
        page.goto('http://localhost:5173')
        page.wait_for_load_state('networkidle')

        # Switch to Dashboard
        dashboard_btn = page.get_by_role("button", name="Dashboard")
        dashboard_btn.click()
        page.wait_for_timeout(500)

        # Navigate to Model Comparison tab
        comparison_tab = page.locator("text=Model Comparison").first
        if comparison_tab.is_visible():
            comparison_tab.click()
            page.wait_for_timeout(500)
            print("   Switched to Model Comparison tab")

        page.screenshot(path=str(TMPDIR / 'test_dashboard_01_comparison.png'), full_page=True)
        print(f"   Screenshot saved: {TMPDIR / 'test_dashboard_01_comparison.png' }")

        print("\n2. Testing Analysis Views...")

        # Check that view selector buttons exist
        views_to_test = [
            'Leaderboard', 'Radar Plot', 'Bar Chart', 'CV Performance',
            'Actual vs Predicted', 'Residual Distribution', 'Learning Curves',
            'Feature Importance', 'Recommendation'
        ]

        for view in views_to_test:
            view_btn = page.locator(f"text={view}").first
            if view_btn.is_visible():
                view_btn.click()
                page.wait_for_timeout(300)
                print(f"   {view} view - clicked")
            else:
                print(f"   {view} view - NOT FOUND")

        # Screenshot after clicking through views
        page.screenshot(path=str(TMPDIR / 'test_dashboard_02_views.png'), full_page=True)
        print(f"   Screenshot saved: {TMPDIR / 'test_dashboard_02_views.png' }")

        print("\n3. Testing specific views...")

        # Test CV Performance view
        cv_btn = page.locator("text=CV Performance").first
        if cv_btn.is_visible():
            cv_btn.click()
            page.wait_for_timeout(500)
            page.screenshot(path=str(TMPDIR / 'test_dashboard_03_cv.png'), full_page=True)
            print("   CV Performance screenshot saved")

        # Test Residual Distribution view
        residuals_btn = page.locator("text=Residual Distribution").first
        if residuals_btn.is_visible():
            residuals_btn.click()
            page.wait_for_timeout(500)
            page.screenshot(path=str(TMPDIR / 'test_dashboard_04_residuals.png'), full_page=True)
            print("   Residual Distribution screenshot saved")

        # Test Learning Curves view
        learning_btn = page.locator("text=Learning Curves").first
        if learning_btn.is_visible():
            learning_btn.click()
            page.wait_for_timeout(500)
            page.screenshot(path=str(TMPDIR / 'test_dashboard_05_learning.png'), full_page=True)
            print("   Learning Curves screenshot saved")

        # Test Recommendation view
        rec_btn = page.locator("text=Recommendation").first
        if rec_btn.is_visible():
            rec_btn.click()
            page.wait_for_timeout(500)
            page.screenshot(path=str(TMPDIR / 'test_dashboard_06_recommendation.png'), full_page=True)
            print("   Recommendation screenshot saved")

        browser.close()
        print("\n===== Dashboard view tests completed! =====")

if __name__ == "__main__":
    test_dashboard_views()
