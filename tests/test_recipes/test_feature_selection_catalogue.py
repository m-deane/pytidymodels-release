"""Lock docs/reviews/feature-selection-catalogue.md to the library.

The catalogue is a review, not a second implementation. Every selection step
on Recipe must appear as a row whose class, file, outcome requirement,
supervised allowlist membership, test, Recipe Studio entry, MCP category,
and textbook mention match the tree. SAFE v2 is the in-tree unfitted
surrogate step. BA is recorded as unverified and is not implemented.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
CATALOGUE = ROOT / "docs" / "reviews" / "feature-selection-catalogue.md"
RECIPE_PY = ROOT / "py_recipes" / "recipe.py"
FRONT_DOOR = ROOT / "py_recipes" / "front_door"
SUPERVISED_PY = ROOT / "py_workflows" / "supervised_steps.py"
RECIPE_STEPS_TS = ROOT / "react-dashboard" / "frontend" / "src" / "data" / "recipeSteps.ts"
ROW_START = "<!-- catalogue-rows:start -->"
ROW_END = "<!-- catalogue-rows:end -->"

# Steps whose job is to keep or drop predictors, plus the named selectors
# that do not use the step_select_ prefix. step_select (keep named columns)
# and step_rm are column edits, not selectors, and stay out of this set.
_EXACT = {
    "step_best_lag",
    "step_boruta",
    "step_eix",
    "step_filter_missing",
    "step_h_stat",
    "step_lincomb",
    "step_mrmr",
    "step_nzv",
    "step_pvalue",
    "step_rfe",
    "step_safe",
    "step_safe_v2",
    "step_sir",
    "step_splitwise",
    "step_vif",
    "step_vip",
    "step_zv",
}

# R names that delegate to step_select_auto. Singular spellings stay MCP-only.
_PREDICTOR_WRAPPERS = {
    "step_predictors_best",
    "step_predictors_desirability",
}

FAMILIES = [
    (
        "Unsupervised filters",
        [
            "step_zv",
            "step_nzv",
            "step_lincomb",
            "step_filter_missing",
            "step_vif",
            "step_select_psi",
            "step_select_variance_threshold",
            "step_select_stationary",
            "step_select_seasonal",
            "step_select_domain_constraints",
        ],
    ),
    (
        "Supervised filters",
        [
            "step_select_corr",
            "step_select_corr_cluster",
            "step_select_smart_corr",
            "step_filter_anova",
            "step_filter_rf_importance",
            "step_filter_mutual_info",
            "step_filter_roc_auc",
            "step_filter_chisq",
            "step_pvalue",
            "step_select_univariate",
            "step_select_auto",
            "step_predictors_best",
            "step_predictors_desirability",
            "step_select_probe",
            "step_mrmr",
            "step_select_hsic_lasso",
        ],
    ),
    (
        "Importance and wrappers",
        [
            "step_select_shap",
            "step_select_permutation",
            "step_select_lofo",
            "step_boruta",
            "step_rfe",
            "step_vip",
            "step_select_powershap",
            "step_select_shaprfecv",
            "step_select_sage",
            "step_select_purged_background_shap",
            "step_select_block_permutation",
            "step_select_fold_aware_importance",
            "step_select_knockoff",
            "step_select_stability",
            "step_select_ts_stability",
            "step_select_ts_cv",
            "step_select_consensus_boruta",
        ],
    ),
    (
        "Embedded and search",
        [
            "step_select_lasso",
            "step_select_ridge",
            "step_select_elastic_net",
            "step_select_sgl",
            "step_select_stepwise",
            "step_select_genetic_algorithm",
            "step_select_genetic_rl",
        ],
    ),
    (
        "Time series and causal",
        [
            "step_select_granger",
            "step_select_pcmci",
            "step_select_varlingam",
            "step_select_transfer_entropy",
            "step_select_causal_impact",
            "step_select_ccm",
            "step_select_ci_tests",
            "step_select_ges",
            "step_select_dynotears",
            "step_select_dowhy",
            "step_select_iv",
            "step_select_cointegration",
            "step_best_lag",
            "step_select_autocorr_filter",
        ],
    ),
    (
        "Extraction and interactions",
        [
            "step_safe",
            "step_safe_v2",
            "step_eix",
            "step_splitwise",
            "step_sir",
            "step_h_stat",
        ],
    ),
    (
        "Meta selectors",
        [
            "step_select_two_stage",
            "step_select_aggregator",
            "step_select_ensemble",
            "step_select_screening",
            "step_select_for_model",
            "step_select_grouped",
            "step_select_monotonic",
            "step_select_regime_aware",
        ],
    ),
]

NOTES = {
    "step_safe": ("exposed; deprecated wrapper that constructs StepSafeV2"),
    "step_eix": ("exposed; studio fits an internal booster on the training rows in prep"),
    "step_select_domain_constraints": (
        "exposed; outcome is optional and the step is intentionally not allowlisted"
    ),
    "step_select_two_stage": ("exposed; allowlisted because the inner selectors need an outcome"),
    "step_select_genetic_rl": ("exposed; allowlisted because the wrapped GA step needs an outcome"),
}


def _front_door_text() -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in sorted(FRONT_DOOR.glob("*.py")))


def _recipe_methods() -> Dict[str, ast.FunctionDef]:
    """``Recipe.step_*`` methods, in front-door source order.

    The methods are inherited by ``Recipe`` from ``py_recipes.front_door``.
    """
    found = {}
    for path in sorted(FRONT_DOOR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name.startswith("step_"):
                    found[item.name] = item
    return found


def selection_methods() -> List[str]:
    """Recipe.step_* methods in catalogue scope, in source order."""
    names = []
    for name in _recipe_methods():
        if (
            name.startswith("step_select_")
            or name.startswith("step_filter_")
            or name in _EXACT
            or name in _PREDICTOR_WRAPPERS
        ):
            names.append(name)
    return names


def _delegated_step(func: ast.FunctionDef) -> Optional[str]:
    """Return a ``self.step_*`` callee when this method does not build a Step."""
    for sub in ast.walk(func):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "self"
            and sub.func.attr.startswith("step_")
        ):
            return sub.func.attr
    return None


def _class_and_module(
    func: ast.FunctionDef, seen: Optional[set] = None
) -> Tuple[str, Optional[str]]:
    imported = {}
    for sub in ast.walk(func):
        if isinstance(sub, ast.ImportFrom):
            for alias in sub.names:
                imported[alias.name] = sub.module
    constructed = None
    for sub in ast.walk(func):
        if (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Name)
            and sub.func.id.startswith("Step")
        ):
            constructed = sub.func.id
            break
    if constructed is None:
        target = _delegated_step(func)
        visited = set(seen or ())
        if target and func.name not in visited and target not in visited:
            methods = _recipe_methods()
            if target in methods:
                return _class_and_module(methods[target], visited | {func.name})
        raise AssertionError("no Step class constructed in %s" % func.name)
    return constructed, imported.get(constructed)


def _needs_outcome(func: ast.FunctionDef) -> bool:
    args = [a.arg for a in func.args.args if a.arg != "self"]
    n_default = len(func.args.defaults)
    required = args[: len(args) - n_default] if n_default else args
    return "outcome" in required


def _role(func: ast.FunctionDef) -> str:
    doc = ast.get_docstring(func) or ""
    paragraph = doc.strip().split("\n\n")[0] if doc.strip() else ""
    first = " ".join(paragraph.split())
    if " Args:" in first:
        first = first.split(" Args:")[0].strip()
    if not first:
        first = func.name
    first = first.replace("|", "/")
    if len(first) > 110:
        first = first[:107].rstrip() + "..."
    return first


def _allowlist() -> set:
    return set(re.findall(r'"(Step[^"]+)"', SUPERVISED_PY.read_text(encoding="utf-8")))


def _implementation_path(module: Optional[str], class_name: str) -> str:
    if module:
        rel = module.replace(".", "/") + ".py"
        path = ROOT / rel
        if path.is_file() and re.search(
            r"class %s\b" % class_name, path.read_text(encoding="utf-8")
        ):
            return rel
    for path in (ROOT / "py_recipes").rglob("*.py"):
        if re.search(r"class %s\b" % class_name, path.read_text(encoding="utf-8")):
            return path.relative_to(ROOT).as_posix()
    raise AssertionError("class %s not found" % class_name)


def _studio(step: str, src: str) -> str:
    lines = src.splitlines()
    for i, line in enumerate(lines):
        if re.search(r"type:\s*'%s'" % step, line):
            window = []
            for nxt in lines[i + 1 : i + 80]:
                if re.search(r"type:\s*'step_", nxt):
                    break
                window.append(nxt)
            if re.search(r"disabled:\s*true", "\n".join(window)):
                return "disabled"
            return "yes"
    return "no"


def _mcp_category(step: str) -> str:
    """Category key from the generated catalog (the source STEP_CATEGORIES derives from)."""
    document = json.loads((ROOT / "py_core" / "catalog.json").read_text(encoding="utf-8"))
    hits = [row["category"] for row in document["steps"] if row["name"] == step]
    return ", ".join(hits) if hits else "no"


def _text_cache() -> Dict[str, str]:
    cache = {}
    for path in (ROOT / "textbook" / "textbook").rglob("*.md"):
        cache[path.relative_to(ROOT).as_posix()] = path.read_text(encoding="utf-8", errors="ignore")
    return cache


def _textbook(step: str, cache: Dict[str, str]) -> str:
    preferred = [
        "textbook/textbook/chapters/47-feature-selection-playbook.md",
        "textbook/textbook/chapters/25-advanced-feature-selection.md",
        "textbook/textbook/chapters/33-genetic-algorithm-feature-selection.md",
    ]
    chapters = [path for path in sorted(cache) if "/chapters/" in path and step in cache[path]]
    for path in preferred:
        if path in chapters:
            return path
    if chapters:
        return chapters[0]
    ref = "textbook/textbook/quickstart/COMPLETE_RECIPE_REFERENCE.md"
    if step in cache.get(ref, ""):
        return ref
    return "missing"


def _test_hits(step: str) -> List[Path]:
    pat = re.compile(r"\.%s\s*\(" % re.escape(step))
    hits = []
    for path in (ROOT / "tests").rglob("*.py"):
        if path.name == Path(__file__).name:
            continue
        if pat.search(path.read_text(encoding="utf-8", errors="ignore")):
            hits.append(path)
    return hits


def _choose_test(step: str, hits: List[Path]) -> str:
    token = step[len("step_") :] if step.startswith("step_") else step
    exact = {"test_%s.py" % step, "test_%s.py" % token}

    def rank(path: Path) -> Tuple[int, int, str]:
        rel = path.relative_to(ROOT).as_posix()
        if path.name in exact:
            tier = 0
        elif "test_recipes" in path.parts:
            tier = 1
        else:
            tier = 2
        return (tier, len(rel), rel)

    if not hits:
        return "missing"
    return min(hits, key=rank).relative_to(ROOT).as_posix()


def inventory() -> Dict[str, Dict[str, str]]:
    """One dict per selection step, keyed by method name."""
    methods = _recipe_methods()
    allow = _allowlist()
    studio_src = RECIPE_STEPS_TS.read_text(encoding="utf-8")
    texts = _text_cache()
    rows = {}
    for name in selection_methods():
        func = methods[name]
        class_name, module = _class_and_module(func)
        needs = _needs_outcome(func)
        listed = class_name in allow
        rows[name] = {
            "step": name,
            "role": _role(func),
            "class": class_name,
            "implementation": _implementation_path(module, class_name),
            "needs_outcome": "yes" if needs else "no",
            "allowlist": "yes" if listed else "no",
            "test": _choose_test(name, _test_hits(name)),
            "studio": _studio(name, studio_src),
            "mcp": _mcp_category(name),
            "textbook": _textbook(name, texts),
            "status": NOTES.get(name, "exposed"),
        }
    return rows


def _cell(value: str) -> str:
    return value.replace("|", "/").replace("\n", " ")


def render_rows(rows: Dict[str, Dict[str, str]]) -> str:
    header = (
        "| Step | Role | Class | Implementation | Needs outcome | Allowlist | "
        "Test | Studio | MCP | Textbook | Status |"
    )
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    blocks = []
    assigned = set()
    for title, names in FAMILIES:
        blocks.append("### %s" % title)
        blocks.append("")
        blocks.append(header)
        blocks.append(sep)
        for name in names:
            row = rows[name]
            assigned.add(name)
            blocks.append(
                "| `%s` | %s | `%s` | `%s` | %s | %s | `%s` | %s | `%s` | `%s` | %s |"
                % (
                    row["step"],
                    _cell(row["role"]),
                    row["class"],
                    row["implementation"],
                    row["needs_outcome"],
                    row["allowlist"],
                    row["test"],
                    row["studio"],
                    row["mcp"],
                    row["textbook"],
                    _cell(row["status"]),
                )
            )
        blocks.append("")
    missing = [name for name in rows if name not in assigned]
    if missing:
        blocks.append("### Unclassified")
        blocks.append("")
        blocks.append("These steps are selectors but have no family: %s" % ", ".join(missing))
        blocks.append("")
    return "\n".join(blocks).rstrip() + "\n"


def render_document(rows: Dict[str, Dict[str, str]]) -> str:
    body = """# Feature-selection catalogue

Date of code read: 2026-10-17. Base commit at the time of writing: `13fc85a`.
`tests/test_recipes/test_feature_selection_catalogue.py` re-reads the tree and
fails if a row below drifts.

## How to read this

A step is in scope when it is a `Recipe` method that chooses or drops
predictors: every `step_select_*`, every `step_filter_*`, and the named
selectors `step_boruta`, `step_rfe`, `step_vip`, `step_pvalue`, `step_vif`,
`step_mrmr`, `step_sir`, `step_safe`, `step_safe_v2`, `step_eix`,
`step_splitwise`, `step_best_lag`, `step_h_stat`, `step_zv`, `step_nzv`,
and `step_lincomb`. `step_predictors_best` and `step_predictors_desirability`
are the R names for that blend: they delegate to `step_select_auto` and
construct `StepSelectAuto`. The singular spellings are MCP aliases and are
not separate rows. `step_select` (keep named columns) and `step_rm` are
column edits and are not listed.

Columns:

- **Needs outcome** — `outcome` is a required argument of the `Recipe` method.
- **Allowlist** — the constructed step class is in
  `_SUPERVISED_STEP_TYPE_NAMES` (`py_workflows/supervised_steps.py`). A step
  that declares `is_supervised` on the class is still recorded here against
  the allowlist, which is the fallback the workflow uses when the attribute
  is absent.
- **Studio** — `yes` when `react-dashboard/frontend/src/data/recipeSteps.ts`
  offers the step and it is not `disabled`. `disabled` when the palette lists
  it and a JSON workflow must not add it.
- **MCP** — category key in `STEP_CATEGORIES`
  (`py_mcp/tools/_model_constants.py`).
- **Test** — a file under `tests/` that calls the method.
- **Textbook** — a chapter that names the method, or the complete recipe
  reference when no chapter does.
- **Status** `exposed` means the step has a library method, an implementation
  file, a test call, a Recipe Studio entry, an MCP row, and a textbook
  mention. No exposure gap was open on this read.

Every step that requires `outcome` is on the supervised allowlist. Two
wrappers are allowlisted even though `outcome` is not their own argument
(`step_select_two_stage`, `step_select_genetic_rl`): the inner selector
needs the outcome. `step_select_domain_constraints` takes no outcome and is
intentionally absent from the allowlist (the constraint lists are optional).

## SAFE v2

`step_safe_v2` is this library's unfitted-surrogate variant of Surrogate
Assisted Feature Extraction. The module docstring in
`py_recipes/steps/feature_extraction.py` cites the SAFE library at
<https://github.com/ModelOriented/SAFE>. `StepSafeV2` fits the surrogate
during `prep()` and adds `max_thresholds`. `Recipe.step_safe` is deprecated
and constructs `StepSafeV2` (`py_recipes/recipe.py`, the warning text
`step_safe() is deprecated and now uses step_safe_v2() internally`).

A search of that GitHub project and of the feature-selection literature did
not find a published algorithm whose name is "SAFE v2". The catalogue row is
the in-tree step. No second method was added.

## BA

BA is **unverified — needs the user's confirmation**. Nothing in the
repository matches `bat algorithm`, `bees algorithm`, or a step named BA
(`rg` over the tree). Three readings were checked and none was implemented:

1. **Bat Algorithm** feature selection (Yang's BA, including binary-bat
   variants). Papers use that abbreviation — for example Yasaswini and
   Baskaran, 2021, *An optimization of feature selection for classification
   using modified bat algorithm*
   (<https://link.springer.com/chapter/10.1007/978-981-16-2164-2_31>) — but
   this repository has no reference implementation to test against, and the
   abbreviation is not unique.
2. **Bees Algorithm** feature selection (Pham's Bees Algorithm). Also
   published, also absent from this tree.
3. **Backward elimination.** Already covered by
   `step_select_stepwise(direction="backward")` and by `step_rfe`. A new
   step under the name BA would duplicate those.

| Item | Status |
| --- | --- |
| BA | unverified — needs the user's confirmation |

## Rows

"""
    return body + ROW_START + "\n" + render_rows(rows) + ROW_END + "\n"


def _rows_region(text: str) -> str:
    start = text.index(ROW_START) + len(ROW_START)
    end = text.index(ROW_END, start)
    return text[start:end].strip() + "\n"


def _parse_step_rows(region: str) -> Dict[str, Dict[str, str]]:
    parsed = {}
    for line in region.splitlines():
        if not line.startswith("| `step_"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 11:
            raise AssertionError("expected 11 cells, got %s in %s" % (len(cells), line))
        step = cells[0].strip("`")
        parsed[step] = {
            "step": step,
            "role": cells[1],
            "class": cells[2].strip("`"),
            "implementation": cells[3].strip("`"),
            "needs_outcome": cells[4],
            "allowlist": cells[5],
            "test": cells[6].strip("`"),
            "studio": cells[7],
            "mcp": cells[8].strip("`"),
            "textbook": cells[9].strip("`"),
            "status": cells[10],
        }
    return parsed


def test_catalogue_file_lists_every_selection_step():
    text = CATALOGUE.read_text(encoding="utf-8")
    parsed = _parse_step_rows(_rows_region(text))
    expected = inventory()
    assert set(parsed) == set(expected)
    for name, row in expected.items():
        assert parsed[name] == row, name


def test_every_outcome_step_is_allowlisted():
    rows = inventory()
    gaps = sorted(
        name
        for name, row in rows.items()
        if row["needs_outcome"] == "yes" and row["allowlist"] != "yes"
    )
    assert gaps == []


def test_exposure_claims_resolve_to_files():
    rows = inventory()
    for name, row in rows.items():
        impl = ROOT / row["implementation"]
        assert impl.is_file(), name
        assert re.search(r"class %s\b" % row["class"], impl.read_text(encoding="utf-8")), name
        test_path = ROOT / row["test"]
        assert test_path.is_file(), name
        assert re.search(r"\.%s\s*\(" % name, test_path.read_text(encoding="utf-8")), name
        assert row["studio"] in {"yes", "disabled"}, name
        assert row["mcp"] != "no", name
        textbook = ROOT / row["textbook"]
        assert textbook.is_file(), name
        assert name in textbook.read_text(encoding="utf-8"), name
        assert row["status"].startswith("exposed"), name


def test_step_eix_is_selectable_in_recipe_studio():
    # The dashboard fits an internal booster inside prep (training rows only),
    # so step_eix no longer needs a pre-fitted model object from a JSON config.
    src = RECIPE_STEPS_TS.read_text(encoding="utf-8")
    assert _studio("step_eix", src) == "yes"
    assert "studio disabled" not in inventory()["step_eix"]["status"]
    assert "[Not available] Needs a pre-fitted XGBoost" not in src


def test_step_safe_is_the_deprecated_v2_wrapper():
    source = _front_door_text()
    assert "step_safe() is deprecated and now uses step_safe_v2() internally" in source
    assert inventory()["step_safe"]["class"] == "StepSafeV2"
    assert inventory()["step_safe_v2"]["class"] == "StepSafeV2"


def test_ba_is_unverified_and_not_implemented():
    text = CATALOGUE.read_text(encoding="utf-8")
    assert "unverified — needs the user's confirmation" in text
    assert "Bat Algorithm" in text
    assert "Bees Algorithm" in text
    assert "Backward elimination" in text
    assert "https://github.com/ModelOriented/SAFE" in text
    recipe = RECIPE_PY.read_text(encoding="utf-8") + "\n" + _front_door_text()
    assert "def step_select_ba" not in recipe
    assert "def step_ba(" not in recipe
    assert "bat algorithm" not in recipe.lower()


def test_family_lists_cover_every_selection_step():
    assigned = [name for _title, names in FAMILIES for name in names]
    assert len(assigned) == len(set(assigned))
    assert set(assigned) == set(selection_methods())


def test_write_catalogue_if_requested():
    """Placeholder so --write stays a script entry, not a pytest concern."""
    assert ROW_START in render_document(inventory())


def _write() -> None:
    CATALOGUE.parent.mkdir(parents=True, exist_ok=True)
    CATALOGUE.write_text(render_document(inventory()))
    print("wrote %s" % CATALOGUE)


if __name__ == "__main__":
    if "--write" in sys.argv:
        _write()
    else:
        print("\n".join(selection_methods()))
