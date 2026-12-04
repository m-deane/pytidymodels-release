"""In-process timings of the dashboard backend executor on large uploads.

Runs ``WorkflowExecutor.execute()`` followed by ``save_results()``, the same
two calls ``execute_workflow_sync`` makes for ``POST /api/workflow/run``,
with the same config dict schema the frontend posts. No server is started.
The executor is constructed the way ``react-dashboard/tests/e2e_harness.py``
does it (backend directory on ``sys.path``, ``results_dir`` pointed at a
scratch directory).

Workloads (CSV files are written once to ``$TMPDIR/bench_dashboard_executor``):
  a  nested: 150 groups x 2,000 rows, 8 predictors, step_normalize,
     rand_forest(trees=40), fit_mode="nested", per_group_prep=True
  b  standard: one series of 120,000 rows, 12 predictors,
     step_normalize + step_pca(num_comp=4), linear_reg

Phase timings come from wrappers around ``Workflow.fit``,
``Workflow.fit_nested``, ``pandas.DataFrame.to_dict`` and
``WorkflowExecutor.save_results``. Each phase counts only its outermost call,
so a ``Workflow.fit`` made from inside ``fit_nested`` is reported separately
(``fit_in_nested_sec``) and not added to ``fit_sec``.

Progress and executor output go to stderr. The last stdout line is one JSON
object. ``--src-root`` points the imports at another tree (for example a
``git archive <sha>`` export) so a clean commit can be timed while the working
tree has edits.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

PANEL_GROUPS = 150
PANEL_ROWS_PER_GROUP = 2_000
PANEL_PREDICTORS = 8
SINGLE_ROWS = 120_000
SINGLE_PREDICTORS = 12
SEED = 0


def _log(msg):
    print(msg, file=sys.stderr, flush=True)


def _sysctl(key):
    try:
        res = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    return res.stdout.strip() or None


def host_info():
    import numpy as np
    import pandas as pd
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
    perf0 = _sysctl("hw.perflevel0.physicalcpu")
    perf1 = _sysctl("hw.perflevel1.physicalcpu")
    return {
        "sysctl_available": ncpu is not None,
        "hw_ncpu": int(ncpu) if ncpu else None,
        "hw_memsize": int(memsize) if memsize else None,
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "perflevel0_physicalcpu": int(perf0) if perf0 else None,
        "perflevel1_physicalcpu": int(perf1) if perf1 else None,
        "os_cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "versions": versions,
    }


def git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, cwd=_REPO
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _setup_paths(src_root):
    """Put ``src_root`` (library) and its backend directory first on sys.path."""
    backend = src_root / "react-dashboard" / "backend"
    if not backend.is_dir():
        raise SystemExit(f"no react-dashboard/backend under {src_root}")
    for path in (str(backend), str(src_root)):
        if path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


# --------------------------------------------------------------------------- data


def _panel_csv(path):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(SEED)
    dates = pd.date_range("2015-01-01", periods=PANEL_ROWS_PER_GROUP, freq="D")
    groups = np.array([f"g{i:03d}" for i in range(PANEL_GROUPS)])
    n = PANEL_GROUPS * PANEL_ROWS_PER_GROUP
    # Date-major order: the executor's time split needs a monotonic date column.
    data = {
        "date": np.repeat(dates.values, PANEL_GROUPS),
        "group": np.tile(groups, PANEL_ROWS_PER_GROUP),
    }
    for i in range(PANEL_PREDICTORS):
        data[f"x{i}"] = rng.normal(size=n)
    x = np.column_stack([data[f"x{i}"] for i in range(6)])
    level = rng.normal(scale=2.0, size=PANEL_GROUPS)
    group_idx = np.tile(np.arange(PANEL_GROUPS), PANEL_ROWS_PER_GROUP)
    data["y"] = level[group_idx] + x @ rng.normal(size=6) + rng.normal(scale=0.5, size=n)
    pd.DataFrame(data).to_csv(path, index=False)


def _single_csv(path):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(SEED)
    n = SINGLE_ROWS
    data = {"date": pd.date_range("2010-01-01", periods=n, freq="h")}
    for i in range(SINGLE_PREDICTORS):
        data[f"x{i}"] = rng.normal(size=n)
    x = np.column_stack([data[f"x{i}"] for i in range(6)])
    data["y"] = x @ rng.normal(size=6) + rng.normal(scale=0.5, size=n)
    pd.DataFrame(data).to_csv(path, index=False)


def _base_config(predictors, recipe_steps, model, workflow_set, group=None):
    roles = {"target": "y", "date": "date", "predictors": predictors}
    if group:
        roles["group"] = group
    return {
        "column_roles": roles,
        "split_config": {"prop": 0.8},
        "recipes": [{"name": "rec", "formula": "y ~ .", "steps": recipe_steps}],
        "models": [model],
        "workflow_set": workflow_set,
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3, "enabled": False},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "conformal_intervals": False},
    }


def _step(kind, **params):
    return {"type": kind, "params": params, "columns": {"selector": "all_numeric_predictors"}}


def workloads(data_dir):
    panel = data_dir / f"panel_{PANEL_GROUPS}x{PANEL_ROWS_PER_GROUP}_seed{SEED}.csv"
    single = data_dir / f"single_{SINGLE_ROWS}_seed{SEED}.csv"
    return {
        "a_rf_nested_panel": {
            "csv": panel,
            "writer": _panel_csv,
            "config": _base_config(
                [f"x{i}" for i in range(PANEL_PREDICTORS)],
                [_step("step_normalize")],
                {
                    "name": "rf",
                    "model_type": "rand_forest",
                    "engine": "sklearn",
                    "params": {"trees": 40},
                },
                {
                    "mode": "cross",
                    "fit_mode": "nested",
                    "per_group_prep": True,
                    "min_group_size": 30,
                },
                group="group",
            ),
        },
        "b_linear_pca_single": {
            "csv": single,
            "writer": _single_csv,
            "config": _base_config(
                [f"x{i}" for i in range(SINGLE_PREDICTORS)],
                [_step("step_normalize"), _step("step_pca", num_comp=4)],
                {"name": "lm", "model_type": "linear_reg", "engine": "sklearn", "params": {}},
                {"mode": "cross", "fit_mode": "standard"},
            ),
        },
    }


# ------------------------------------------------------------------------- timing


class PhaseTimer:
    """Wrap methods so each records the time of its outermost call."""

    def __init__(self):
        self.active = {}
        self.totals = {}
        self.calls = {}
        self._restore = []

    def reset(self):
        self.active = {}
        self.totals = {}
        self.calls = {}

    def _add(self, key, sec):
        self.totals[key] = self.totals.get(key, 0.0) + sec
        self.calls[key] = self.calls.get(key, 0) + 1

    def wrap(self, owner, attr, phase, context_key=None):
        orig = getattr(owner, attr)
        timer = self

        def wrapped(*args, **kwargs):
            if timer.active.get(phase):
                return orig(*args, **kwargs)
            key = phase
            if context_key is not None:
                key = context_key(timer.active) or phase
            timer.active[phase] = True
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                timer._add(key, time.perf_counter() - t0)
                timer.active[phase] = False

        wrapped.__wrapped__ = orig
        setattr(owner, attr, wrapped)
        self._restore.append((owner, attr, orig))

    def unwrap(self):
        for owner, attr, orig in reversed(self._restore):
            setattr(owner, attr, orig)
        self._restore = []


def _install(timer):
    import pandas as pd
    from py_workflows import Workflow
    from services.workflow_executor import WorkflowExecutor

    timer.wrap(Workflow, "fit_nested", "fit_nested")
    timer.wrap(
        Workflow,
        "fit",
        "fit",
        context_key=lambda active: "fit_in_nested" if active.get("fit_nested") else None,
    )

    def _to_dict_key(active):
        if active.get("save_results"):
            return "to_dict_in_save"
        if active.get("fit_nested") or active.get("fit"):
            return "to_dict_in_fit"
        return None

    timer.wrap(pd.DataFrame, "to_dict", "to_dict", context_key=_to_dict_key)
    timer.wrap(WorkflowExecutor, "save_results", "save_results")


def run_once(name, spec, scratch, timer):
    from services.workflow_executor import WorkflowExecutor

    results_dir = Path(tempfile.mkdtemp(prefix=f"{name}_", dir=scratch))
    config = json.loads(json.dumps(spec["config"]))
    timer.reset()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            t0 = time.perf_counter()
            executor = WorkflowExecutor(
                data_path=str(spec["csv"]), config=config, results_dir=results_dir
            )
            results = executor.execute()
            t1 = time.perf_counter()
            path = executor.save_results(results, f"bench_{name}")
            t2 = time.perf_counter()
        outputs = results.get("outputs")
        errors = results.get("workflow_errors") or []
        phases = {k: round(v, 3) for k, v in sorted(timer.totals.items())}
        execute_sec = t1 - t0
        accounted = sum(timer.totals.get(k, 0.0) for k in ("fit_nested", "fit", "to_dict"))
        return {
            "wall_sec": round(t2 - t0, 3),
            "execute_sec": round(execute_sec, 3),
            "save_results_sec": round(t2 - t1, 3),
            "execute_other_sec": round(execute_sec - accounted, 3),
            "phases_sec": phases,
            "phase_calls": dict(sorted(timer.calls.items())),
            "status": results.get("status"),
            "workflow_errors": len(errors),
            "output_rows": int(len(outputs)) if outputs is not None else 0,
            "results_file_bytes": int(Path(path).stat().st_size),
        }
    finally:
        shutil.rmtree(results_dir, ignore_errors=True)


def _profile(name, spec, scratch, timer, prof_dir):
    """One extra, untimed run under cProfile. Returns the pstats path."""
    import cProfile
    import io
    import pstats

    prof_dir.mkdir(parents=True, exist_ok=True)
    prof = cProfile.Profile()
    prof.enable()
    try:
        run_once(name, spec, scratch, timer)
    finally:
        prof.disable()
    path = prof_dir / f"{name}.pstats"
    prof.dump_stats(str(path))
    buf = io.StringIO()
    pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(40)
    _log(buf.getvalue())
    return str(path)


def _summarise(runs):
    walls = [r["wall_sec"] for r in runs]
    out = {
        "wall_sec": round(statistics.median(walls), 3),
        "wall_sec_median": round(statistics.median(walls), 3),
        "wall_sec_min": round(min(walls), 3),
        "wall_sec_runs": walls,
    }
    for key in ("execute_sec", "save_results_sec", "execute_other_sec"):
        vals = [r[key] for r in runs]
        out[f"{key}_median"] = round(statistics.median(vals), 3)
        out[f"{key}_min"] = round(min(vals), 3)
    phase_names = sorted({p for r in runs for p in r["phases_sec"]})
    out["phases_sec_median"] = {
        p: round(statistics.median([r["phases_sec"].get(p, 0.0) for r in runs]), 3)
        for p in phase_names
    }
    out["phases_sec_min"] = {
        p: round(min(r["phases_sec"].get(p, 0.0) for r in runs), 3) for p in phase_names
    }
    last = runs[-1]
    for key in ("phase_calls", "status", "workflow_errors", "output_rows", "results_file_bytes"):
        out[key] = last[key]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--sha", default="")
    parser.add_argument(
        "--src-root",
        default=str(_REPO),
        help="Tree to import py_* and react-dashboard/backend from (default: this repo).",
    )
    parser.add_argument(
        "--only", default="", help="Comma-separated workload prefixes, e.g. 'a' or 'a,b'."
    )
    parser.add_argument("--data-dir", default="", help="Where the CSVs live (default $TMPDIR).")
    parser.add_argument("--regen", action="store_true", help="Rewrite the CSV files.")
    parser.add_argument("--out", default="", help="Also write the JSON to this path.")
    parser.add_argument(
        "--profile",
        default="",
        help="Directory: run each workload once more under cProfile (not timed) and "
        "write <workload>.pstats there; the top cumulative entries go to stderr.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    src_root = Path(args.src_root).resolve()
    _setup_paths(src_root)
    tmp_root = Path(os.environ.get("TMPDIR") or tempfile.gettempdir())
    data_dir = Path(args.data_dir) if args.data_dir else tmp_root / "bench_dashboard_executor"
    data_dir.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="bench_exec_results_", dir=tmp_root))

    with contextlib.redirect_stdout(sys.stderr):
        import py_workflows
        import services.workflow_executor as wx

    out = {
        "sha": args.sha or git_sha(),
        "repeats": args.repeats,
        "host": host_info(),
        "src": {
            "py_workflows": os.path.dirname(os.path.abspath(py_workflows.__file__)),
            "workflow_executor": os.path.abspath(wx.__file__),
        },
        "data": {},
        "workloads": {},
    }
    wanted = {s.strip().lower() for s in args.only.split(",") if s.strip()}
    timer = PhaseTimer()
    _install(timer)
    try:
        for name, spec in workloads(data_dir).items():
            if wanted and name.split("_", 1)[0] not in wanted:
                continue
            csv = spec["csv"]
            if args.regen or not csv.exists():
                _log(f"writing {csv}...")
                spec["writer"](csv)
            out["data"][name] = {"csv": str(csv), "csv_bytes": csv.stat().st_size}
            runs = []
            for i in range(args.repeats):
                _log(f"running {name} ({i + 1}/{args.repeats})...")
                runs.append(run_once(name, spec, scratch, timer))
                _log(json.dumps({name: runs[-1]}))
            out["workloads"][name] = _summarise(runs)
            if args.profile:
                out["workloads"][name]["profile"] = _profile(
                    name, spec, scratch, timer, Path(args.profile)
                )
    finally:
        timer.unwrap()
        shutil.rmtree(scratch, ignore_errors=True)

    text = json.dumps(out)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(json.dumps(out, indent=2) + "\n")
    print(text)


if __name__ == "__main__":
    main()
