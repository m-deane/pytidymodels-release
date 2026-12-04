"""AC-B3. Fails on 91d2a323: no side-by-side of boost_tree plus an explicit
recipe fill against XGBRegressor.

Falsify: delete the test, or remove XGBRegressor from the quickstart.
"""

from __future__ import annotations

import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import ROOT, read  # noqa: E402

TEST = ROOT / "tests" / "test_parsnip" / "test_boost_tree_recipe_fill.py"
GUIDE = ROOT / "textbook" / "textbook" / "quickstart" / "BOOST_TREE_FILL_SIDE_BY_SIDE.md"
SITE = ROOT / "textbook-site" / "docs" / "quickstart" / "BOOST_TREE_FILL_SIDE_BY_SIDE.md"
NAVS = (
    ROOT / "textbook" / "mkdocs.yml",
    ROOT / "textbook-site" / "mkdocs.yml",
)
MARKERS = ("boost_tree", "XGBRegressor", "step_impute_median")


def main() -> int:
    failed = False
    test = read(TEST)
    if not test:
        print(f"missing {TEST.relative_to(ROOT)}")
        failed = True
    else:
        for name in (*MARKERS, "allclose"):
            if name not in test:
                print(f"fill parity test does not mention {name}")
                failed = True
    guide = read(GUIDE)
    if not guide:
        print(f"missing {GUIDE.relative_to(ROOT)}")
        failed = True
    else:
        if not guide.startswith("# boost_tree fill side by side"):
            print("quickstart does not start with '# boost_tree fill side by side'")
            failed = True
        for name in MARKERS:
            if name not in guide:
                print(f"quickstart does not mention {name}")
                failed = True
        if "fillna(0)" not in guide:
            print("quickstart does not name the Strategy Lab fillna(0) it replaces")
            failed = True
    if guide and (not SITE.is_file() or GUIDE.read_bytes() != SITE.read_bytes()):
        print("textbook-site quickstart is not a byte copy of the canonical quickstart")
        failed = True
    for nav in NAVS:
        text = read(nav)
        if "quickstart/BOOST_TREE_FILL_SIDE_BY_SIDE.md" not in text:
            print(f"{nav.relative_to(ROOT)} does not list the side-by-side quickstart")
            failed = True
    if failed:
        return 1
    print("AC-B3 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
