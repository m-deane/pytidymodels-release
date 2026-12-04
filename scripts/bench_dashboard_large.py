"""Wall-clock timings for large dashboard-shaped fits.

Scenarios match what the React dashboard runs through Workflow / fit_nested:
  A  standard recipe (normalize + PCA) + rand_forest
  B  nested fit, per_group_prep=True (library default), rand_forest, n_jobs=1
  C  nested fit, per_group_prep=True, linear_reg, many groups
  D  nested fit, per_group_prep=True, 200 groups x 1,000 rows,
     normalize + lag(1, 7) + naomit, boost_tree(lightgbm, trees=50), n_jobs=1

Each scenario runs ``--repeats`` times (default 3). The JSON reports the
median and the minimum wall time per scenario plus a ``host`` block.
Progress goes to stderr; stdout carries one JSON object. Does not change
defaults.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from py_parsnip.models.boost_tree import boost_tree
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest
from py_recipes import recipe
from py_recipes.recipe import Recipe
from py_workflows import workflow


def _sysctl(key):
    """Return ``sysctl -n key`` or None (the macOS sandbox blocks sysctl)."""
    try:
        res = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None


def host_info():
    """Host facts for the JSON. sysctl first, then os/platform fallbacks."""
    import sklearn

    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }
    for mod in ("lightgbm", "orjson"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # optional dependency
            versions[mod] = None
    ncpu = _sysctl("hw.ncpu")
    memsize = _sysctl("hw.memsize")
    brand = _sysctl("machdep.cpu.brand_string")
    perf0 = _sysctl("hw.perflevel0.physicalcpu")
    perf1 = _sysctl("hw.perflevel1.physicalcpu")
    return {
        "sysctl_available": ncpu is not None,
        "hw_ncpu": int(ncpu) if ncpu else None,
        "hw_memsize": int(memsize) if memsize else None,
        "cpu_brand": brand,
        "perflevel0_physicalcpu": int(perf0) if perf0 else None,
        "perflevel1_physicalcpu": int(perf1) if perf1 else None,
        "os_cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "versions": versions,
    }


def src_paths():
    """Where the measured library code was imported from (PYTHONPATH can point
    at an exported tree, e.g. ``git archive <sha>``, to time a clean commit)."""
    import py_parsnip
    import py_recipes
    import py_workflows

    return {
        mod.__name__: os.path.dirname(os.path.abspath(mod.__file__))
        for mod in (py_parsnip, py_recipes, py_workflows)
    }


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _frame(n, p, groups=None, seed=0):
    rng = np.random.default_rng(seed)
    data = {f"x{i}": rng.normal(size=n) for i in range(p)}
    x = np.column_stack([data[f"x{i}"] for i in range(min(p, 6))])
    data["y"] = x @ rng.normal(size=x.shape[1]) + rng.normal(scale=0.5, size=n)
    if groups is not None:
        data["group"] = np.resize(np.arange(groups).astype(str), n)
    return pd.DataFrame(data)


def _time(fn):
    prep_rows = []
    orig = Recipe.prep

    def wrapped(self, data, *args, **kwargs):
        t0 = time.perf_counter()
        out = orig(self, data, *args, **kwargs)
        prep_rows.append({"rows": int(len(data)), "sec": time.perf_counter() - t0})
        return out

    Recipe.prep = wrapped
    try:
        t0 = time.perf_counter()
        fn()
        wall = time.perf_counter() - t0
    finally:
        Recipe.prep = orig
    full = [r for r in prep_rows if r["rows"] == max(x["rows"] for x in prep_rows)]
    return {
        "wall_sec": round(wall, 3),
        "prep_calls": len(prep_rows),
        "largest_prep_rows": int(max(r["rows"] for r in prep_rows)) if prep_rows else 0,
        "largest_prep_sec": round(sum(r["sec"] for r in full), 3) if prep_rows else 0.0,
    }


def scenario_a():
    df = _frame(60_000, 16, seed=1)
    rec = recipe("y ~ .", df).step_normalize().step_pca(num_comp=5)
    wf = workflow().add_recipe(rec).add_model(rand_forest(trees=60, engine="sklearn"))
    return _time(lambda: wf.fit(df))


def scenario_b():
    df = _frame(48_000, 10, groups=6, seed=2)
    rec = recipe("y ~ .", df.drop(columns=["group"])).step_normalize()
    wf = workflow().add_recipe(rec).add_model(rand_forest(trees=40, engine="sklearn"))
    return _time(lambda: wf.fit_nested(df, group_col="group", per_group_prep=True, n_jobs=1))


def scenario_c():
    df = _frame(80_000, 8, groups=80, seed=3)
    rec = recipe("y ~ .", df.drop(columns=["group"])).step_normalize().step_pca(num_comp=3)
    wf = workflow().add_recipe(rec).add_model(linear_reg())
    return _time(lambda: wf.fit_nested(df, group_col="group", per_group_prep=True, n_jobs=1))


def scenario_d():
    df = _frame(200_000, 8, groups=200, seed=4)
    rec = (
        recipe("y ~ .", df.drop(columns=["group"]))
        .step_normalize()
        .step_lag(lags=[1, 7])
        .step_naomit()
    )
    wf = workflow().add_recipe(rec).add_model(boost_tree(trees=50, engine="lightgbm"))
    return _time(lambda: wf.fit_nested(df, group_col="group", per_group_prep=True, n_jobs=1))


SCENARIOS = (
    ("A_rf_standard", scenario_a),
    ("B_rf_nested", scenario_b),
    ("C_linear_nested", scenario_c),
    ("D_lgbm_nested_lag", scenario_d),
)


def _summarise(runs):
    walls = [r["wall_sec"] for r in runs]
    preps = [r["largest_prep_sec"] for r in runs]
    last = runs[-1]
    return {
        "wall_sec": round(statistics.median(walls), 3),
        "wall_sec_median": round(statistics.median(walls), 3),
        "wall_sec_min": round(min(walls), 3),
        "wall_sec_runs": walls,
        "prep_calls": last["prep_calls"],
        "largest_prep_rows": last["largest_prep_rows"],
        "largest_prep_sec": round(statistics.median(preps), 3),
        "largest_prep_sec_min": round(min(preps), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha", default="")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--only",
        default="",
        help="Comma-separated scenario prefixes to run (e.g. 'A,D'). Default: all.",
    )
    parser.add_argument("--out", default="", help="Also write the JSON to this path.")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    wanted = {s.strip().upper() for s in args.only.split(",") if s.strip()}
    out = {
        "sha": args.sha or git_sha(),
        "repeats": args.repeats,
        "host": host_info(),
        "src": src_paths(),
        "scenarios": {},
    }
    for name, fn in SCENARIOS:
        if wanted and name.split("_", 1)[0] not in wanted:
            continue
        runs = []
        for i in range(args.repeats):
            print(f"running {name} ({i + 1}/{args.repeats})...", file=sys.stderr, flush=True)
            runs.append(fn())
            print(json.dumps({name: runs[-1]}), file=sys.stderr, flush=True)
        out["scenarios"][name] = _summarise(runs)
    text = json.dumps(out, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
