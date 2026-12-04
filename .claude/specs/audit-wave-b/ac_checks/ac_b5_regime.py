"""AC-B5. Fails on 91d2a323: there is no causal regime step, no no-lookahead
test, and no per-regime fit_nested section.

Approved decision: add step_detect_regime_causal. step_detect_regime stays
the full-sample detector. The no-lookahead test requires prefix labels to
stay put when future rows are appended.

Falsify: point the front door at StepDetectRegime, or write 'not point-in-time'
in the per-regime section.
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

SPEC = Path(__file__).resolve().parents[1]
if str(SPEC) not in sys.path:
    sys.path.insert(0, str(SPEC))

from checklib import ROOT, chapter, read, section, site_mismatch  # noqa: E402

CHAPTER = "35-recipe-steps-in-depth.md"
HEADING = "## Per-regime fit_nested"
METHOD = "step_detect_regime_causal"
CLASS = "StepDetectRegimeCausal"
MODULE = ROOT / "py_recipes" / "steps" / "step_regime_causal.py"
FRONT = ROOT / "py_recipes" / "front_door" / "timeseries_transform.py"
INIT = ROOT / "py_recipes" / "steps" / "__init__.py"
TEST = ROOT / "tests" / "test_recipes" / "test_step_regime_causal.py"
TEST_FN = "def test_appended_future_does_not_change_prefix_labels"


def _method_calls_causal() -> bool:
    if not FRONT.is_file():
        return False
    tree = ast.parse(FRONT.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name != METHOD:
            continue
        for child in ast.walk(node):
            if not isinstance(child, ast.Call):
                continue
            func = child.func
            called = func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")
            if called == CLASS:
                return True
    return False


def main() -> int:
    failed = False
    module = read(MODULE)
    if f"class {CLASS}" not in module:
        print(f"missing class {CLASS} in {MODULE.relative_to(ROOT)}")
        failed = True
    if not _method_calls_causal():
        print(f"Recipe.{METHOD} does not construct {CLASS}")
        failed = True
    init = read(INIT)
    if "step_regime_causal" not in init or CLASS not in init:
        print(f"{INIT.relative_to(ROOT)} does not export {CLASS}")
        failed = True
    test = read(TEST)
    if not test:
        print(f"missing {TEST.relative_to(ROOT)}")
        failed = True
    else:
        if TEST_FN not in test:
            print(f"causal regime test has no {TEST_FN}")
            failed = True
        for name in (METHOD, "n_bkps", "assert"):
            if name not in test:
                print(f"causal regime test does not mention {name}")
                failed = True
    mismatch = site_mismatch(CHAPTER)
    if mismatch:
        print(mismatch)
        failed = True
    body = section(chapter(CHAPTER), HEADING)
    if not body:
        print(f"chapter 35 has no {HEADING!r} section")
        failed = True
    else:
        for name in (
            "fit_nested",
            "per_group_prep",
            METHOD,
            "min_group_size",
            "point-in-time",
            "full-sample",
        ):
            if name not in body:
                print(f"per-regime section does not mention {name}")
                failed = True
        if re.search(r"step_detect_regime(?!_causal)", body) is None:
            print("per-regime section does not name the full-sample step_detect_regime")
            failed = True
        if "not point-in-time" in body:
            print("per-regime section still says the causal step is not point-in-time")
            failed = True
    if failed:
        return 1
    print("AC-B5 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
