"""Bidirectional parity test: catalog recipeSteps.ts ↔ py_recipes.Recipe.

Audit findings applied in this session (2026-06-23):
  - step_outlier ENABLED (Recipe.step_outlier() exists; was incorrectly disabled)
  - Added step_select_sage, step_select_autocorr_filter,
    step_select_domain_constraints, step_select_purged_background_shap
    to catalog (all exist in recipe.py + executor)
  - Added 8 new causal steps to CAUSAL_SELECTION_STEPS
  - Row-operation disabled steps have honest, specific reasons

Test structure:
  1. Forward: every ENABLED catalog entry has a matching Recipe method (or
     explicit executor dispatch alias).
  2. Round-trip: minimal prep/bake cycle for ~10 common steps.
  3. Reverse: print (not fail) every Recipe.step_* with NO catalog entry.
  4. Disabled audit: every disabled step has disabled=true AND starts with
     '[Not available]' (honest labelling).
  5. The 8 new causal steps: xfail-marked until the parallel agent's
     causal_selection_advanced/extended modules land in the installed package.
"""

import inspect
import os
import re
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------

TESTS_DIR = Path(__file__).parent
DASHBOARD_DIR = TESTS_DIR.parent
BACKEND_DIR = DASHBOARD_DIR / "backend"
FRONTEND_DATA_DIR = DASHBOARD_DIR / "frontend" / "src" / "data"

sys.path.insert(0, str(BACKEND_DIR))

from py_recipes import Recipe  # noqa: E402

RECIPE_METHODS: set[str] = {m for m in dir(Recipe) if m.startswith("step_")}

CATALOG_SRC = (FRONTEND_DATA_DIR / "recipeSteps.ts").read_text()

# ---------------------------------------------------------------------------
# Catalog parsing helpers
# ---------------------------------------------------------------------------

_STEP_BLOCK_RE = re.compile(
    r"type:\s*'(step_[^']+)'.*?(?=type:\s*'step_|$)",
    re.DOTALL,
)
_DISABLED_RE = re.compile(r"disabled:\s*true")
_DESCRIPTION_RE = re.compile(r"description:\s*'([^']*)'")


def _parse_catalog() -> list[dict]:
    """Return a list of {type, disabled} dicts extracted from recipeSteps.ts."""
    steps = []
    # Match every  type: 'step_xxx'  occurrence.
    # Grab the following ~10 lines to detect disabled:.
    lines = CATALOG_SRC.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.search(r"type:\s*'(step_[^']+)'", line)
        if m:
            stype = m.group(1)
            # Scan forward up to 40 lines for disabled and description fields
            # (both are in the same object block).
            disabled = False
            desc = ""
            for j in range(i, min(i + 40, len(lines))):
                if _DISABLED_RE.search(lines[j]):
                    disabled = True
                dm = _DESCRIPTION_RE.search(lines[j])
                if dm and not desc:
                    desc = dm.group(1)
                # Stop at the next type: entry (new object).
                if j > i and re.search(r"type:\s*'step_", lines[j]):
                    break
            steps.append({"type": stype, "disabled": disabled, "description": desc})
        i += 1
    return steps


CATALOG_STEPS = _parse_catalog()
ENABLED_TYPES = {s["type"] for s in CATALOG_STEPS if not s["disabled"]}
DISABLED_TYPES = {s["type"] for s in CATALOG_STEPS if s["disabled"]}
ALL_CATALOG_TYPES = {s["type"] for s in CATALOG_STEPS}

# ---------------------------------------------------------------------------
# Executor aliases — steps in catalog without a Recipe method that are handled
# by explicit executor dispatch (mapped to a different Recipe method or an
# inline implementation). These are NOT parity failures.
# ---------------------------------------------------------------------------

EXECUTOR_ALIASES: set[str] = {
    # Encoding aliases
    "step_one_hot",          # → recipe.step_dummy(one_hot=True)
    "step_ordinal",          # → recipe.step_integer()
    "step_target",           # → recipe.step_target_encode()
    # Feature Engineering aliases
    "step_spline",           # → recipe.step_ns() per column
    "step_spline_b",         # → recipe.step_bs() per column (04-H3)
    # Feature Selection aliases
    "step_corr",             # → recipe.step_select_corr()
    # Binning alias
    "step_bin",              # → recipe.step_discretize()
    # Financial individual-indicator aliases (no step_macd etc. in py_recipes;
    # the executor dispatches them onto step_oscillators/step_trend/step_volatility)
    "step_macd",
    "step_rsi",
    "step_bollinger",
    "step_atr",
    "step_adx",
    "step_sma",
    "step_ema",
    # GA+RL hybrid (executor builds StepSelectGeneticRL directly)
    "step_select_genetic_rl",
    "step_select_genetic_reinforcement",
}

# ---------------------------------------------------------------------------
# 8 new causal steps — their modules land via the parallel agent.
# Until that agent's changes are installed they are NOT in RECIPE_METHODS
# and forward-parity tests for them must be xfail / skip.
# After `pip install -e . --force-reinstall --no-deps` (post-merge) these will
# all pass and the xfail marks can be removed.
# ---------------------------------------------------------------------------

NEW_CAUSAL_STEPS: set[str] = {
    "step_select_transfer_entropy",
    "step_select_causal_impact",
    "step_select_ccm",
    "step_select_ci_tests",
    "step_select_ges",
    "step_select_dynotears",
    "step_select_dowhy",
    "step_select_iv",
}


def _new_causal_installed() -> bool:
    """True when all 8 new causal methods are present in the installed Recipe."""
    return all(m in RECIPE_METHODS for m in NEW_CAUSAL_STEPS)


# ---------------------------------------------------------------------------
# 1. Forward parity — every enabled catalog entry maps to a Recipe method
# ---------------------------------------------------------------------------


def _parity_id(step_type: str) -> str:
    return step_type


@pytest.mark.parametrize("step_type", sorted(ENABLED_TYPES), ids=_parity_id)
def test_forward_parity_enabled_step_has_recipe_method(step_type: str):
    """Every enabled catalog entry must have a Recipe method or executor alias."""
    if step_type in NEW_CAUSAL_STEPS:
        if not _new_causal_installed():
            pytest.xfail(
                f"{step_type}: new causal module not yet installed — "
                "re-run after `pip install -e . --force-reinstall --no-deps` "
                "once the parallel agent's changes are merged."
            )
    assert step_type in RECIPE_METHODS or step_type in EXECUTOR_ALIASES, (
        f"Enabled catalog step '{step_type}' has no Recipe method and is not "
        f"a known executor alias. Either:\n"
        f"  (a) add an executor dispatch branch in workflow_executor.py, or\n"
        f"  (b) implement Recipe.{step_type}() in py_recipes, or\n"
        f"  (c) set disabled=true in recipeSteps.ts with an honest reason."
    )


# ---------------------------------------------------------------------------
# 2. Round-trip — 10 common enabled steps actually run through py_recipes
# ---------------------------------------------------------------------------

_rng = np.random.default_rng(42)
_TRAIN_DATA = pd.DataFrame(
    {
        "x1": _rng.normal(0, 1, 100),
        "x2": _rng.normal(0, 1, 100),
        "y": _rng.normal(0, 1, 100),
    }
)
# Attach outcome attribute so all_numeric_predictors() excludes y.
_TRAIN_DATA.attrs["_outcome"] = "y"


def _run_recipe(builder_fn):
    """Apply builder_fn to a fresh Recipe, prep, and bake. Return baked df."""
    rec = builder_fn(Recipe("y ~ x1 + x2"))
    prepped = rec.prep(_TRAIN_DATA)
    return prepped.bake(_TRAIN_DATA)


ROUNDTRIP_CASES = [
    ("step_normalize", lambda r: r.step_normalize()),
    ("step_lag", lambda r: r.step_lag(lags=[1, 2])),
    ("step_pca", lambda r: r.step_pca(num_comp=2)),
    ("step_naomit", lambda r: r.step_naomit()),
    ("step_nzv", lambda r: r.step_nzv()),
    ("step_rolling", lambda r: r.step_rolling(window=3, stats=["mean"], closed="left")),
    ("step_log", lambda r: r.step_log(offset=0.01)),
    ("step_boxcox", lambda r: r.step_boxcox()),
    ("step_diff", lambda r: r.step_diff(lag=1)),
    ("step_ewm", lambda r: r.step_ewm(span=10, statistics=["mean"])),
]


@pytest.mark.parametrize(
    "step_type,builder",
    ROUNDTRIP_CASES,
    ids=[t for t, _ in ROUNDTRIP_CASES],
)
def test_round_trip_step(step_type: str, builder):
    """Verify ~10 common steps execute through py_recipes without error."""
    baked = _run_recipe(builder)
    assert baked is not None
    assert len(baked) > 0


# ---------------------------------------------------------------------------
# 3. Reverse parity — Recipe methods missing from catalog (PRINT, not fail)
# ---------------------------------------------------------------------------


def test_reverse_parity_print_missing_catalog_entries(capsys):
    """Print every Recipe.step_* method that has no catalog entry.

    This test NEVER fails — it prints the gap list so it lands in the test
    output for human review. Add catalog entries for any step that should be
    user-accessible from the dashboard.
    """
    missing_from_catalog = sorted(
        m for m in RECIPE_METHODS
        if m not in ALL_CATALOG_TYPES
        and m not in EXECUTOR_ALIASES
    )
    if missing_from_catalog:
        print("\n=== Recipe.step_* methods NOT in catalog (informational) ===")
        for m in missing_from_catalog:
            sig = inspect.signature(getattr(Recipe, m))
            params = [
                p for p in sig.parameters
                if p not in ("self", "skip", "id", "columns")
            ]
            print(f"  {m}({', '.join(params)})")
        print("=== End reverse-parity gap list ===\n")
    # Always passes — the print is the output.
    assert True


# ---------------------------------------------------------------------------
# 4. Disabled step audit — labelling must be honest
# ---------------------------------------------------------------------------

KNOWN_ROW_MUTATION_STEPS = {
    "step_sample",
    "step_filter",
    "step_slice",
    "step_arrange",
    "step_shuffle",
}


def test_disabled_steps_have_honest_descriptions():
    """Every disabled step's description must start with '[Not available]'."""
    bad = []
    for step in CATALOG_STEPS:
        if step["disabled"] and not step["description"].startswith("[Not available]"):
            bad.append(f"{step['type']!r}: {step['description'][:80]!r}")
    assert bad == [], (
        "The following disabled steps do not start their description with "
        "'[Not available]'. Fix recipeSteps.ts:\n" + "\n".join(bad)
    )


def test_row_mutation_steps_are_disabled():
    """Row mutation steps must remain disabled (they break alignment invariants)."""
    for stype in KNOWN_ROW_MUTATION_STEPS:
        assert stype in DISABLED_TYPES, (
            f"'{stype}' must be disabled — row mutation inside a recipe step "
            "corrupts truth/prediction alignment in forecasting and CV. "
            "See recipeSteps.ts comment block above the step definition."
        )


def test_step_outlier_is_enabled():
    """step_outlier must be enabled — Recipe.step_outlier() exists (parity fix 2026-06-23)."""
    assert "step_outlier" not in DISABLED_TYPES, (
        "step_outlier is incorrectly disabled. Recipe.step_outlier() exists "
        "in py_recipes/recipe.py — enable it in recipeSteps.ts."
    )
    assert "step_outlier" in ENABLED_TYPES


# ---------------------------------------------------------------------------
# 5. New causal steps — catalog presence and enabled status
# ---------------------------------------------------------------------------


def test_new_causal_steps_present_in_catalog():
    """All 8 new causal steps must appear in the catalog (enabled)."""
    missing = NEW_CAUSAL_STEPS - ALL_CATALOG_TYPES
    assert missing == set(), (
        f"New causal steps missing from recipeSteps.ts: {sorted(missing)}\n"
        "Add them to CAUSAL_SELECTION_STEPS."
    )


def test_new_causal_steps_are_enabled():
    """New causal steps should NOT be disabled in the catalog."""
    disabled_new = NEW_CAUSAL_STEPS & DISABLED_TYPES
    assert disabled_new == set(), (
        f"New causal steps are incorrectly marked disabled: {sorted(disabled_new)}\n"
        "Their backend lands via the parallel agent; mark them enabled "
        "and xfail the forward-parity test until the package is reinstalled."
    )


@pytest.mark.parametrize("step_type", sorted(NEW_CAUSAL_STEPS))
def test_new_causal_step_method_installed(step_type: str):
    """After reinstall, new causal methods must be present in Recipe."""
    if not _new_causal_installed():
        pytest.xfail(
            f"{step_type}: causal_selection_advanced/extended not yet installed. "
            "Run `pip install -e . --force-reinstall --no-deps` after merging "
            "the parallel agent's py_recipes changes, then this will pass."
        )
    assert step_type in RECIPE_METHODS, (
        f"Recipe.{step_type}() not found in the installed package. "
        "Ensure py_recipes/steps/causal_selection_advanced.py and "
        "py_recipes/steps/causal_selection_extended.py are installed."
    )


# ---------------------------------------------------------------------------
# 6. No duplicate types in catalog
# ---------------------------------------------------------------------------


def test_no_duplicate_catalog_types():
    """Every step type must appear exactly once in the catalog."""
    all_types = [s["type"] for s in CATALOG_STEPS]
    seen: dict[str, int] = {}
    for t in all_types:
        seen[t] = seen.get(t, 0) + 1
    dupes = {t: n for t, n in seen.items() if n > 1}
    assert dupes == {}, f"Duplicate step types in catalog: {dupes}"
