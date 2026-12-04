"""Regenerate the signal example panels to current semantics from their seeded notebook cells.

Usage: python scripts/regenerate_signal_panels.py --examples-dir <notebooks> --out-dir <dir>

Nothing is written outside --out-dir. No Jupyter kernel is used: code cells are read with json,
IPython magics are dropped and display-only cells are skipped.
Cells used per notebook: 0 (imports), 1 (seeded generator), 4 (VintagedForecast), 5 (ForwardCurve/Settlements),
11 (align). Step 1 re-executes them as-is; step 2 re-executes with the observation loop extended to M+0
(`range(6, 0, -1)` -> `range(6, -1, -1)`) so each delivery month gets an observation in its own month and
align() keeps the settlement only on that M+0 row (CHANGELOG.md:26-30 semantics); then T3.3 criteria.
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--examples-dir", required=True, type=Path, help="folder holding the end-to-end notebooks")
parser.add_argument("--out-dir", required=True, type=Path, help="where regenerated panels are written")
ARGS = parser.parse_args()
OUT = ARGS.out_dir
OUT.mkdir(parents=True, exist_ok=True)
NBS = {"refinery_margins": "13_refinery_margins_end_to_end.ipynb", "natural_gas": "14_natural_gas_end_to_end.ipynb",
       "corn_futures": "15_corn_futures_end_to_end.ipynb", "copper_futures": "16_copper_futures_end_to_end.ipynb",
       "psv_ttf_spread": "17_psv_ttf_location_spread_end_to_end.ipynb"}


def cells(nb):
    code = ["".join(c["source"]) for c in json.load(open(ARGS.examples_dir / nb))["cells"] if c["cell_type"] == "code"]
    keep = [code[i] for i in (0, 1, 4, 5, 11)]
    keep = [s.replace("py_tidysignals", "py_signals") for s in keep]
    return ["\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%", "!"))) for s in keep]


def run(nb, extend_m0):
    src = cells(nb)
    if extend_m0:
        src[1] = src[1].replace("range(6, 0, -1)", "range(6, -1, -1)")
    ns = {}
    for s in src:
        exec(compile(s, nb, "exec"), ns)
    return ns["panel"], src[1].count("range(6, -1, -1)")


def t33(panel):
    from py_signals import Confidence, assess_signal
    from py_signals.analysis.bayesian import collect_convergence_trials
    df = panel.to_dataframe()
    complete = panel.as_cohorts().filter_complete()
    unc = sum(t.success is not None for h in range(1, 7) for t in collect_convergence_trials(complete, h, 0.5))
    lat = df[df.observation_date == df.observation_date.max()].sort_values("relative_horizon")
    tgt = lat[lat.relative_horizon >= 1].target_period.iloc[0]
    try:
        conf = assess_signal(panel, tgt).confidence.value
    except Exception as exc:
        conf = f"error {type(exc).__name__}"
    c = {"finite_frac": float(np.isfinite(df.divergence).mean()), "complete_cohorts": len(list(complete)),
         "uncensored_trials": int(unc), "confidence": conf}
    c["pass"] = (c["finite_frac"] >= 0.9 and c["complete_cohorts"] >= 10 and c["uncensored_trials"] >= 1
                 and conf != Confidence.INSUFFICIENT_DATA.value and not conf.startswith("error"))
    return c


res = {}
for name, nb in NBS.items():
    r = {}
    try:
        p, _ = run(nb, False)
        d = p.to_dataframe()
        r["as_is"] = {"rows": len(d), "m0_rows": int((d.relative_horizon <= 0).sum()),
                      "settlement_rows": int(d.settlement_value.notna().sum())}
    except Exception as exc:
        r["as_is"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    try:
        p, n_sub = run(nb, True)
        d = p.to_dataframe()
        r["regenerated"] = {"loop_substitutions": n_sub, "rows": len(d), "m0_rows": int((d.relative_horizon == 0).sum()),
                            "settlement_rows": int(d.settlement_value.notna().sum()),
                            "settlement_only_on_m0": bool((d.settlement_value.notna() <= (d.relative_horizon == 0)).all()),
                            **t33(p)}
        if n_sub:
            p.to_csv(OUT / f"{name}_panel_regenerated.csv", index=False)
    except Exception as exc:
        r["regenerated"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
    res[name] = r
ok = [n for n, r in res.items() if r.get("regenerated", {}).get("pass") and r["regenerated"].get("settlement_only_on_m0")
      and r["regenerated"].get("m0_rows", 0) > 0]
loc = sum(1 for l in Path(__file__).read_text().splitlines() if l.strip() and not l.strip().startswith("#"))
res["summary"] = {"passing_panels": ok, "script_loc": loc, "outcome": "T" if ok and loc <= 200 else "F"}
print(json.dumps(res, indent=1, default=str))
