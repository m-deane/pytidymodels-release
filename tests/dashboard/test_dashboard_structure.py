#!/usr/bin/env python
"""
Dashboard Structure Validation Test
Tests dashboard component structure without requiring live browser
"""

import sys
import pandas as pd
from pathlib import Path


def test_dashboard_structure():
    """Validate dashboard structure and components"""
    print("=" * 60)
    print("Dashboard Structure Validation Test")
    print("=" * 60 + "\n")

    try:
        from py_visualize.dash import create_dashboard
        import dash

        # Load test data
        base_path = Path("_md")
        outputs = pd.read_csv(base_path / "outputs.csv")
        coefficients = pd.read_csv(base_path / "coefficients.csv")
        stats = pd.read_csv(base_path / "stats.csv")
        outputs["date"] = pd.to_datetime(outputs["date"])

        # Create dashboard
        app = create_dashboard(
            outputs=outputs, coefficients=coefficients, stats=stats, title="Test Dashboard"
        )

        results = {
            "app_created": False,
            "has_layout": False,
            "has_callbacks": False,
            "callback_count": 0,
            "expected_components": {},
            "issues": [],
        }

        # Check app type
        if isinstance(app, dash.Dash):
            results["app_created"] = True
            print("✅ Dashboard app created (type: dash.Dash)")
        else:
            results["issues"].append(f"Unexpected app type: {type(app)}")
            print(f"❌ Unexpected app type: {type(app)}")

        # Check layout
        if hasattr(app, "layout") and app.layout is not None:
            results["has_layout"] = True
            print("✅ Dashboard has layout")
        else:
            results["issues"].append("Dashboard missing layout")
            print("❌ Dashboard missing layout")

        # Check callbacks
        if hasattr(app, "callback_map"):
            results["has_callbacks"] = True
            results["callback_count"] = len(app.callback_map)
            print(f"✅ Dashboard has {results['callback_count']} callbacks")

            # Expected minimum callbacks
            expected_min = 20  # Reasonable minimum
            if results["callback_count"] >= expected_min:
                print(f"✅ Callback count meets minimum ({expected_min})")
            else:
                issue = f"Low callback count: {results['callback_count']} < {expected_min}"
                results["issues"].append(issue)
                print(f"⚠️  {issue}")
        else:
            results["issues"].append("Dashboard missing callback_map")
            print("❌ Dashboard missing callbacks")

        # Check for expected component IDs in layout
        print("\n" + "-" * 60)
        print("Checking Layout Components")
        print("-" * 60)

        layout_str = str(app.layout)

        expected_components = {
            "tabs": "dcc.Tabs",
            "model_details": "model-details",
            "model_comparison": "model-comparison",
            "eda": "eda",
            "data_explorer": "data-explorer",
            "model_dropdown": "details-model-dropdown",
            "split_dropdown": "details-split-dropdown",
        }

        for component_name, component_id in expected_components.items():
            found = component_id in layout_str
            results["expected_components"][component_name] = found
            status = "✅" if found else "❌"
            print(f"{status} {component_name}: {'found' if found else 'MISSING'} ({component_id})")

        # Check for known issues
        print("\n" + "-" * 60)
        print("Checking for Known Issues")
        print("-" * 60)

        # Issue: Duplicate ID
        duplicate_id = "details-model-group-filter"
        count = layout_str.count(duplicate_id)
        if count > 1:
            issue = f"Duplicate ID found: {duplicate_id} (appears {count} times)"
            results["issues"].append(issue)
            print(f"⚠️  {issue}")
        else:
            print(f"✅ No duplicate IDs for {duplicate_id}")

        # Summary
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)

        passed = (
            results["app_created"]
            and results["has_layout"]
            and results["has_callbacks"]
            and results["callback_count"] >= 20
            and all(results["expected_components"].values())
        )

        if passed and not results["issues"]:
            print("✅ ALL CHECKS PASSED")
            print(f"   - App created: ✅")
            print(f"   - Layout present: ✅")
            print(f"   - Callbacks registered: {results['callback_count']}")
            print(
                f"   - Components found: {sum(results['expected_components'].values())}/{len(expected_components)}"
            )
            return_code = 0
        else:
            print("⚠️  SOME CHECKS FAILED OR HAVE WARNINGS")
            print(f"   - App created: {'✅' if results['app_created'] else '❌'}")
            print(f"   - Layout present: {'✅' if results['has_layout'] else '❌'}")
            print(f"   - Callbacks: {results['callback_count']}")
            print(
                f"   - Components: {sum(results['expected_components'].values())}/{len(expected_components)}"
            )

            if results["issues"]:
                print(f"\n   Issues found: {len(results['issues'])}")
                for issue in results["issues"]:
                    print(f"      - {issue}")

            return_code = 1 if not passed else 0

        print("=" * 60 + "\n")

        return return_code

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback

        traceback.print_exc()
        return 1


def main():
    """Run structure validation"""
    return test_dashboard_structure()


if __name__ == "__main__":
    sys.exit(main())
