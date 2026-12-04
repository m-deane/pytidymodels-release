#!/usr/bin/env python
"""
Dashboard Component Inspector
Extracts and lists all component IDs from dashboard layout
"""

import sys
import pandas as pd
import re
from pathlib import Path


def extract_component_ids(layout_str):
    """Extract component IDs from layout string"""
    # Match id='...' or id="..."
    pattern = r"id=['\"]([^'\"]+)['\"]"
    ids = re.findall(pattern, layout_str)
    return sorted(set(ids))


def main():
    """Inspect dashboard components"""
    print("=" * 60)
    print("Dashboard Component Inspector")
    print("=" * 60 + "\n")

    try:
        from py_visualize.dash import create_dashboard

        # Load minimal data
        base_path = Path("_md")
        outputs = pd.read_csv(base_path / "outputs.csv")
        coefficients = pd.read_csv(base_path / "coefficients.csv")
        stats = pd.read_csv(base_path / "stats.csv")
        outputs["date"] = pd.to_datetime(outputs["date"])

        # Create dashboard
        app = create_dashboard(
            outputs=outputs, coefficients=coefficients, stats=stats, title="Test"
        )

        layout_str = str(app.layout)

        # Extract all component IDs
        component_ids = extract_component_ids(layout_str)

        print(f"Found {len(component_ids)} unique component IDs:\n")

        # Group by prefix
        groups = {}
        for cid in component_ids:
            prefix = cid.split("-")[0] if "-" in cid else "other"
            if prefix not in groups:
                groups[prefix] = []
            groups[prefix].append(cid)

        # Display by group
        for prefix in sorted(groups.keys()):
            print(f"\n{prefix.upper()} Components:")
            for cid in sorted(groups[prefix]):
                print(f"  - {cid}")

        # Check for specific patterns
        print("\n" + "=" * 60)
        print("Component Analysis")
        print("=" * 60)

        model_dropdowns = [cid for cid in component_ids if "model" in cid and "dropdown" in cid]
        print(f"\nModel Dropdowns ({len(model_dropdowns)}):")
        for md in model_dropdowns:
            print(f"  - {md}")

        split_dropdowns = [cid for cid in component_ids if "split" in cid and "dropdown" in cid]
        print(f"\nSplit Dropdowns ({len(split_dropdowns)}):")
        for sd in split_dropdowns:
            print(f"  - {sd}")

        tabs = [cid for cid in component_ids if "tab" in cid.lower()]
        print(f"\nTabs ({len(tabs)}):")
        for tab in tabs:
            print(f"  - {tab}")

        return 0

    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
