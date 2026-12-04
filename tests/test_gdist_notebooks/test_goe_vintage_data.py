"""Regression: notebook 06-vintage-backtest-goe must load a usable GOE series.

A wip snapshot once reverted the 2020-2023 two-group generator and the
GOE* group filter in cell 5, leaving an empty frame (KeyError downstream)
and too few dates for ``VintageCV(initial='2 years')``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
MD = REPO / "_md"
NB = MD / "06-vintage-backtest-goe-example.ipynb"
GEN = MD / "__data" / "generate_gdist_fvm_synthetic.py"


def _load_cell_source() -> str:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and "gdist_fvm_synthetic.csv" in src:
            return src
    raise AssertionError("no data-loading cell in notebook 06")


def test_goe_notebook_data_cell_yields_two_year_series(tmp_path, monkeypatch):
    data_dir = tmp_path / "__data"
    data_dir.mkdir()
    shutil.copy(GEN, data_dir / GEN.name)
    monkeypatch.chdir(tmp_path)

    src = _load_cell_source()
    ns = {"pd": pd}
    # The cell regenerates the gitignored CSV itself when it is missing.
    if "subprocess" not in src:
        import runpy

        runpy.run_path(str(data_dir / GEN.name), run_name="__main__")
    exec(compile(src, "nb06_cell5", "exec"), ns)
    df = ns["df"]

    assert len(df) > 0
    assert df["date"].is_monotonic_increasing
    # VintageCV(initial='2 years') needs >= 850 unique observation dates.
    assert df["date"].nunique() >= 850
    # Cell 12 selects this as-of date.
    assert (df["date"] == pd.Timestamp("2020-06-01")).any()
    assert set(pd.read_csv(data_dir / "gdist_fvm_synthetic.csv")["group"]) >= {"GOE_NW", "GOE_MED"}
