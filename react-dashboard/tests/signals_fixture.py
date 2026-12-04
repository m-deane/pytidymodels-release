"""Build the three signals input tables from the pinned distillates generator.

Usage: python tests/signals_fixture.py <out_dir>
Writes fundamentals.csv, forwards.csv and settlements.csv (cached if present).
"""

import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
GENERATOR = REPO / "_md" / "__data" / "generate_distillate_quantamentals.py"
TARGET = "gasoil_spread_m2_m3"
DRIVERS = [
    "ara_gasoil_stocks_kt",
    "oecd_eur_gasoil_diesel_stocks_mb",
    "float_storage_eur_diesel_gasoil_mb",
]


def build(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: out_dir / f"{k}.csv" for k in ("fundamentals", "forwards", "settlements")}
    if all(p.exists() for p in paths.values()):
        return paths
    raw = out_dir / "generated"
    subprocess.run(
        [sys.executable, str(GENERATOR), "--fast", "--seed", "42", "--end-date", "2026-10-23",
         "--out-dir", str(raw)],
        check=True, capture_output=True, cwd=out_dir,
    )
    df = pd.read_csv(raw / "distillate_quantamentals_vintages_SYNTHETIC.csv")
    keep = df[df.variable.isin([TARGET] + DRIVERS) & (df.value_type != "forward_curve")]
    keep[["as_of_date", "date", "variable", "value", "value_type", "publication_date"]].to_csv(
        paths["fundamentals"], index=False)
    fw = df[(df.value_type == "forward_curve") & (df.variable == TARGET)]
    pd.DataFrame({
        "observation_date": fw.as_of_date,
        "target_period": pd.to_datetime(fw.date).dt.strftime("%Y-%m"),
        "forward_value": fw.value,
    }).to_csv(paths["forwards"], index=False)
    last = df[(df.as_of_date == df.as_of_date.max()) & (df.value_type == "vintage_actual")
              & (df.variable == TARGET)]
    pd.DataFrame({
        "settlement_period": pd.to_datetime(last.date).dt.strftime("%Y-%m"),
        "settlement_value": last.value,
    }).to_csv(paths["settlements"], index=False)
    return paths


if __name__ == "__main__":
    print({k: str(v) for k, v in build(Path(sys.argv[1])).items()})
