"""Structural contract for the gdist textbook notebooks. Does not execute them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GDIST = REPO / "notebooks" / "gdist"
sys.path.insert(0, str(GDIST))

from chapter_sources import SPECS  # noqa: E402
from gdistlib import NON_PARENTS, PARENTS  # noqa: E402

PACKAGES = [
    "py_core",
    "py_hardhat",
    "py_parsnip",
    "py_recipes",
    "py_rsample",
    "py_workflows",
    "py_yardstick",
    "py_tune",
    "py_workflowsets",
    "py_bayes",
    "py_interpret",
    "py_backtest",
    "py_mlflow",
    "py_visualize",
    "py_stacks",
    "py_story",
    "py_reconcile",
    "py_causal",
    "py_sensitivity",
    "py_mcp",
]


def _text(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for cell in nb["cells"]:
        source = cell.get("source", "")
        chunks.append("".join(source) if isinstance(source, list) else source)
    return "\n".join(chunks)


def test_parent_lists_match_the_generator():
    source = (REPO / "_md" / "__data" / "generate_gdist_fvm_synthetic.py").read_text(
        encoding="utf-8"
    )
    for name in PARENTS + NON_PARENTS:
        assert name in source
    assert "diesel_crack" in PARENTS
    assert "refinery_utilization" in PARENTS
    assert "speculation_ratio" in NON_PARENTS
    assert "target" not in PARENTS


def test_spec_counts_and_cells_compile():
    final = [spec for spec in SPECS if spec["track"] == "final"]
    asof = [spec for spec in SPECS if spec["track"] == "asof"]
    assert len(final) == 48
    assert len(asof) == 23
    for spec in SPECS:
        compile(
            "\n".join(text for kind, text in spec["bodies"] if kind == "code"),
            spec["filename"],
            "exec",
        )


def test_written_notebooks_match_specs_and_carry_prior():
    for spec in SPECS:
        path = GDIST / spec["track"] / spec["filename"]
        assert path.exists(), path
        text = _text(path)
        assert "## What we expect" in text
        assert "## What the run recorded" in text
        assert "## Prior" not in text and "## Posterior" not in text
        assert "record_belief" in text


def test_chapter_37_names_every_package():
    text = _text(GDIST / "final" / "37-submodule-deep-dives.ipynb")
    for name in PACKAGES:
        assert name in text


def test_asof_notebooks_do_not_read_final_belief():
    for path in (GDIST / "asof").glob("*.ipynb"):
        assert "belief_final.json" not in path.read_text(encoding="utf-8")


def test_classification_and_causal_contracts():
    classification = _text(GDIST / "final" / "46-classification-workflows.ipynb")
    assert "winter_indicator ~ temperature + brent" in classification
    causal = _text(GDIST / "final" / "26-causal-inference.ipynb")
    assert "speculation_ratio" in causal
    assert 'df["treatment"]' in causal


def test_chapter_26_tlearner_success_is_supported():
    """A constructed tlearner_reg is a supported claim. Only the skip lands in falsified."""
    spec = next(item for item in SPECS if item["filename"] == "26-causal-inference.ipynb")
    source = "\n".join(body for kind, body in spec["bodies"] if kind == "code")
    notebook = _text(GDIST / "final" / "26-causal-inference.ipynb")
    success = 'supported.append(f"tlearner_reg constructed with engine {spec.engine}")'
    skip = 'falsified.append(f"tlearner_reg skipped: {type(exc).__name__}: {exc}")'
    for text in (source, notebook):
        assert success in text
        assert skip in text
        assert 'falsified.append(f"tlearner_reg constructed' not in text


def test_load_gdist_drops_the_raw_outcome_alias(tmp_path, monkeypatch):
    """``target ~ .`` must not see a second column that is identical to the outcome."""
    import pandas as pd

    import gdistlib

    frame = pd.DataFrame(
        {
            "date": pd.date_range("2020-01-01", periods=3, freq="D"),
            "group": ["GOE_NW", "GOE_NW", "GOE_MED"],
            "diesel_crack": [1.0, 2.0, 3.0],
            "target_gasoil_spread_m2m3": [10.0, 11.0, 12.0],
        }
    )
    csv = tmp_path / "gdist_fvm_synthetic.csv"
    frame.to_csv(csv, index=False)
    monkeypatch.setattr(gdistlib, "DATA_CSV", csv)
    loaded = gdistlib.load_gdist()
    assert "target" in loaded.columns
    assert "target_gasoil_spread_m2m3" not in loaded.columns
    assert loaded["target"].tolist() == [10.0, 11.0, 12.0]
    assert list(loaded["group"]) == ["GOE_NW", "GOE_NW", "GOE_MED"]


def test_select_vintage_uses_vintage_date():
    structure = _text(GDIST / "asof" / "28-2-vintage-data-structure.ipynb")
    assert "vintage_date" in structure
    assert "date_column" in structure
    # select_vintage takes group_col (group_by is its deprecated alias)
    assert 'group_col="group"' in structure
