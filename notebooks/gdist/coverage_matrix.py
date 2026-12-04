"""Dataset x notebook x module matrix for the gdist synthetic panel.

Scans notebook source cells (outputs are ignored) under ``notebooks/gdist``
and ``_md``. Write the checked-in document with::

    python3 notebooks/gdist/coverage_matrix.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DOC = REPO / "docs" / "notebooks-coverage.md"

# Markers are strings that appear in notebook source when that dataset is used.
# Producers are the functions read from the generator and gdistlib.
DATASETS = (
    {
        "id": "daily_panel",
        "name": "Daily gasoil panel",
        "what": (
            "`generate_synthetic_data` in `_md/__data/generate_gdist_fvm_synthetic.py`. "
            "`main()` writes `_md/__data/gdist_fvm_synthetic.csv` with 1,461 days "
            "(2020-01-01 through 2023-12-31) and groups `GOE_NW` and `GOE_MED`. "
            "The CSV is gitignored. `gdistlib.ensure_csv` runs the generator when it is missing "
            "and renames `target_gasoil_spread_m2m3` to `target`."
        ),
        "markers": ("load_gdist(", "one_series(", "gdist_fvm_synthetic"),
    },
    {
        "id": "vintage_panel",
        "name": "Seeded vintage of the daily panel",
        "what": (
            "`gdistlib.ensure_vintage` calls `py_backtest.create_vintage_data` "
            "with `n_revisions=3`, `revision_std=0.05`, `revision_lag='1 month'`, "
            "and `seed=42`, then caches `notebooks/gdist/_state/gdist_vintage.parquet`."
        ),
        "markers": (
            "ensure_vintage(",
            "create_vintage_data(",
            "load_or_fit_backtest(",
        ),
    },
    {
        "id": "forward_planted",
        "name": "Planted forward curve",
        "what": (
            "`generate_forward_settlement(..., variant='planted')` built in memory "
            'from the daily panel. `e2e-05` calls `generator_curves("planted")`. '
            "There is no separate CSV."
        ),
        "markers": (
            'generator_curves("planted")',
            "variant='planted'",
            'variant="planted"',
        ),
    },
    {
        "id": "forward_null",
        "name": "Null forward curve",
        "what": (
            "`generate_forward_settlement(..., variant='null')` uses the same draws "
            "as the planted curve and sets mispricing to zero. "
            '`e2e-05` calls `generator_curves("null")`. There is no separate CSV.'
        ),
        "markers": (
            'generator_curves("null")',
            "variant='null'",
            'variant="null"',
        ),
    },
)

MODULE_RE = re.compile(r"\bpy_[a-z0-9_]+\b")
E2E_NOTEBOOK = "notebooks/gdist/e2e/e2e-07-fit-forecast-evaluate-postprocess.ipynb"


def packages() -> list[str]:
    names = []
    for path in REPO.iterdir():
        if path.is_dir() and path.name.startswith("py_") and (path / "__init__.py").exists():
            names.append(path.name)
    return sorted(names)


def iter_notebooks():
    roots = (REPO / "notebooks" / "gdist", REPO / "_md")
    for root in roots:
        for path in sorted(root.rglob("*.ipynb")):
            if "_state" in path.parts or "output" in path.parts:
                continue
            if ".ipynb_checkpoints" in path.parts:
                continue
            yield path


def source_text(path: Path) -> str:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for cell in notebook.get("cells", []):
        source = cell.get("source", "")
        chunks.append("".join(source) if isinstance(source, list) else source)
    return "\n".join(chunks)


def modules_in(text: str, known: set[str]) -> list[str]:
    return sorted(set(MODULE_RE.findall(text)) & known)


def dataset_ids(text: str) -> list[str]:
    found = []
    for spec in DATASETS:
        if any(marker in text for marker in spec["markers"]):
            found.append(spec["id"])
    return found


def scan() -> dict:
    known = set(packages())
    rows = []
    module_hits = {name: [] for name in sorted(known)}
    for path in iter_notebooks():
        text = source_text(path)
        rel = path.relative_to(REPO).as_posix()
        mods = modules_in(text, known)
        for name in mods:
            module_hits[name].append(rel)
        datasets = dataset_ids(text)
        if not datasets:
            continue
        rows.append({"notebook": rel, "datasets": datasets, "modules": mods})
    rows.sort(key=lambda row: row["notebook"])
    unread = []
    for path in iter_notebooks():
        rel = path.relative_to(REPO).as_posix()
        if not rel.startswith("notebooks/gdist/"):
            continue
        text = source_text(path)
        if not dataset_ids(text):
            unread.append(rel)
    return {
        "packages": sorted(known),
        "rows": rows,
        "module_hits": module_hits,
        "unread_gdist_notebooks": unread,
    }


def unreferenced_packages(scanned: dict | None = None) -> list[str]:
    scanned = scan() if scanned is None else scanned
    return [name for name, hits in scanned["module_hits"].items() if not hits]


def render(scanned: dict | None = None) -> str:
    scanned = scan() if scanned is None else scanned
    rows = scanned["rows"]
    known = scanned["packages"]
    lines = [
        "# Notebook coverage of the gdist synthetic datasets",
        "",
        "Generated by `python3 notebooks/gdist/coverage_matrix.py`.",
        "`tests/test_gdist_notebooks/test_coverage_and_e2e.py` checks this file",
        "against a fresh scan of notebook source cells. Outputs stored inside",
        "notebooks are ignored. The panel is synthetic.",
        "",
        "## Datasets",
        "",
    ]
    for spec in DATASETS:
        lines.append(f"### {spec['name']}")
        lines.append("")
        lines.append(spec["what"])
        lines.append("")
    lines.extend(
        [
            "## Summary",
            "",
            "| dataset | notebooks | modules referenced | modules not referenced |",
            "|---|---:|---|---|",
        ]
    )
    by_dataset = {}
    for spec in DATASETS:
        matched = [row for row in rows if spec["id"] in row["datasets"]]
        used = sorted({name for row in matched for name in row["modules"]})
        missing = [name for name in known if name not in used]
        by_dataset[spec["id"]] = (matched, used, missing)
        lines.append(
            "| {name} | {count} | {used} | {missing} |".format(
                name=spec["name"],
                count=len(matched),
                used=", ".join(used) if used else "—",
                missing=", ".join(missing) if missing else "—",
            )
        )
    lines.extend(
        [
            "",
            "## End-to-end fit, forecast, evaluate, post-process",
            "",
            f"`{E2E_NOTEBOOK}` loads the daily panel (`one_series` / `load_gdist`),",
            "fits `linear_reg` with `step_normalize`, forecasts the 20-day holdout,",
            "scores RMSE, MAE, and R-squared, rounds predictions to 2 decimals,",
            "and checks sqlite `to_sql` against those rounded predictions.",
            "`tests/test_gdist_notebooks/test_coverage_and_e2e.py` executes that",
            "notebook's code cell. `notebooks/gdist/execute_notebooks.py` also",
            "picks it up (`GDIST_NB_ONLY=e2e-07`).",
            "",
            "`notebooks/e2e_fit_forecast_postprocess_sql.py` is the same shape of",
            "pipeline on an inline frame built in that file. It does not read the",
            "gdist CSV.",
            "",
            "## Notebooks by dataset",
            "",
        ]
    )
    for spec in DATASETS:
        matched, _, _ = by_dataset[spec["id"]]
        lines.append(f"### {spec['name']}")
        lines.append("")
        lines.append("| notebook | modules in that notebook |")
        lines.append("|---|---|")
        for row in matched:
            mods = ", ".join(row["modules"]) if row["modules"] else "—"
            lines.append(f"| `{row['notebook']}` | {mods} |")
        lines.append("")
    missing_pkgs = unreferenced_packages(scanned)
    lines.extend(
        [
            "## Explicit gaps",
            "",
            "A package gap means no notebook under `notebooks/gdist` or `_md`",
            "names that package in a source cell.",
            "",
        ]
    )
    gap_notes = {
        "py_skills_ai": (
            "It lists in-repo skills, workflows, hooks, and evals. "
            "It does not fit the gasoil panel, so this pass left it unused."
        ),
    }
    if missing_pkgs:
        for name in missing_pkgs:
            note = gap_notes.get(name, "No scanned notebook names this package.")
            lines.append(f"- `{name}` has no notebook reference. {note}")
    else:
        lines.append("- Every `py_*` package is named by at least one scanned notebook.")
    lines.extend(
        [
            "",
            "- These gdist notebooks import `load_gdist` in the shared prelude",
            "  and never call it, `one_series`, `ensure_vintage`, or",
            "  `load_or_fit_backtest`:",
        ]
    )
    unread = scanned.get("unread_gdist_notebooks") or []
    if unread:
        for rel in unread:
            lines.append(f"  - `{rel}`")
    else:
        lines.append("  - none")
    lines.extend(
        [
            "- The forward curves are not files. Only notebooks that call",
            "  `generate_forward_settlement` (today: `e2e-05`) cover them.",
            "- `_md/07-trelliscope_visualization_gallery.ipynb` builds its own",
            "  series inside the notebook. It does not load the gdist panel.",
            "  py-trelliscope2 is not a project extra. The import raises",
            "  `ImportError` when the package is missing, and `app.run` runs",
            "  only when `TRELLISCOPE_SERVE=1`. CI smoke",
            "  (`tests/test_notebooks/test_smoke_execute.py`, invoked by",
            "  `.github/workflows/notebooks.yml`) does not include this notebook,",
            "  because an unguarded Dash `app.run` blocks nbconvert.",
            "- The React dashboard is not a Trelliscope host. Where the viewer",
            "  lives is still the open E3 note in",
            "  `.claude_plans/evo-notes-2026-11-w2/ledger.md`.",
            "",
            "## Assumptions",
            "",
            "- Synthetic data only. This pass did not look for a proprietary panel.",
            "- Trelliscope stays a notebook and an HTML/Dash export. It is not",
            "  wired into `react-dashboard`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    text = render()
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text(text, encoding="utf-8")
    print(DOC)


if __name__ == "__main__":
    main()
