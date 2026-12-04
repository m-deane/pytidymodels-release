"""The py_recipes worker pools apply per-worker thread caps in real worker processes.

``py_core.worker_threads.capped_worker_task`` is tested directly in
``tests/test_workflows/test_loky_start_method.py``. These tests drive the three
production call sites through their public API instead:

* ``step_select_stability`` bootstraps (``py_recipes/steps/advanced_selection.py``),
* ``GeneticAlgorithm.evaluate_population`` with and without the fitness cache,
* ``IslandGeneticAlgorithm.evolve`` (one island per worker).

A user-supplied estimator or fitness function writes one JSON record per call
(pid, thread variables, ``in_outer_parallel()``) into a directory named by an
environment variable. Each run happens in a fresh interpreter, so the loky
start method and the thread variables start clean.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
N_JOBS = 2

# argv: start method, site, JSON of extra parent env, record directory.
_PROBE = """
import os, sys, json, uuid
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_START_METHOD"):
    os.environ.pop(var, None)
os.environ.update(json.loads(sys.argv[3]))
os.environ["PROBE_RECORD_DIR"] = sys.argv[4]
if sys.argv[1] == "spawn":
    os.environ["LOKY_START_METHOD"] = "spawn"
    # Register spawn here, as the dashboard backend does, so the pool runs on
    # spawn even if a call site never calls apply_loky_start_method(). Then a
    # call site without its capped_worker_task wrap shows up as uncapped
    # workers, not only as a silent fall back to the default start method.
    from joblib.externals.loky.backend.context import set_start_method
    set_start_method("spawn")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from joblib import cpu_count
from joblib.externals.loky.backend.context import get_start_method

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def record(kind):
    from py_core.worker_threads import in_outer_parallel
    row = {
        "kind": kind,
        "pid": os.getpid(),
        "env": {var: os.environ.get(var) for var in THREAD_VARS},
        "scoped": in_outer_parallel(),
    }
    path = os.path.join(os.environ["PROBE_RECORD_DIR"], uuid.uuid4().hex + ".json")
    with open(path, "w") as fh:
        json.dump(row, fh)


class RecordingRegressor(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        record("estimator")
        self.coef_ = np.abs(np.linalg.lstsq(X, y, rcond=None)[0])
        return self

    def predict(self, X):
        return X @ self.coef_


def fitness(chromosome):
    record("fitness")
    return float(np.sum(chromosome))


def run_stability(n_jobs):
    from py_recipes import recipe
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(40, 3)), columns=["x1", "x2", "x3"])
    data["target"] = 2 * data["x1"] + rng.normal(scale=0.1, size=40)
    rec = recipe().step_select_stability(
        outcome="target", threshold=0.5, n_bootstrap=4, random_state=0,
        estimator=RecordingRegressor(), n_jobs=n_jobs,
    )
    rec.prep(data)


def run_ga(n_jobs):
    from py_recipes.utils.genetic_algorithm import GAConfig, GeneticAlgorithm
    population = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]])
    for cache in (True, False):
        config = GAConfig(population_size=4, n_jobs=n_jobs, cache_fitness=cache, random_state=0)
        ga = GeneticAlgorithm(n_features=4, fitness_function=fitness, config=config)
        ga.evaluate_population(population)


def _island_ga(n_jobs):
    from py_recipes.utils.genetic_algorithm import (
        GAConfig, IslandConfig, IslandGeneticAlgorithm,
    )
    ga_config = GAConfig(population_size=4, generations=1, n_jobs=1, random_state=0)
    island_config = IslandConfig(n_islands=2, migration_interval=1, n_jobs=n_jobs)
    return IslandGeneticAlgorithm(
        n_features=4, fitness_function=fitness, ga_config=ga_config,
        island_config=island_config,
    )


def _count_calls(name, run):
    # Run ``run`` with its records in a sibling directory and count them.
    record_dir = os.environ["PROBE_RECORD_DIR"]
    other = os.path.join(os.path.dirname(record_dir), name)
    os.makedirs(other)
    os.environ["PROBE_RECORD_DIR"] = other
    try:
        run()
    finally:
        os.environ["PROBE_RECORD_DIR"] = record_dir
    return len(os.listdir(other))


def run_island(n_jobs):
    # The same seeded run on one worker gives the number of fitness calls in
    # all; initialisation alone gives the calls made before the pool starts.
    reference_calls = _count_calls("reference", lambda: _island_ga(1).evolve())
    init_calls = _count_calls("init", lambda: _island_ga(n_jobs).initialize_islands())
    _island_ga(n_jobs).evolve()
    return {"reference_calls": reference_calls, "init_calls": init_calls}


if __name__ == "__main__":
    from py_core.worker_threads import in_outer_parallel
    extra = {"stability": run_stability, "ga": run_ga, "island": run_island}[sys.argv[2]](
        %(n_jobs)d
    )
    print(json.dumps({
        "extra": extra,
        "pid": os.getpid(),
        "cpus": cpu_count(),
        "method": get_start_method(),
        "env_after": {var: os.environ.get(var) for var in THREAD_VARS},
        "scoped_after": in_outer_parallel(),
    }))
""" % {"n_jobs": N_JOBS}


def _run_site(site: str, method: str, tmp_path: Path, parent_env: dict | None = None):
    records_dir = tmp_path / "records"
    records_dir.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _PROBE,
            method,
            site,
            json.dumps(parent_env or {}),
            str(records_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    records = [json.loads(p.read_text()) for p in sorted(records_dir.glob("*.json"))]
    assert records, f"{site}/{method}: the estimator or fitness function never ran"
    return out, records


def _check_worker_caps(site: str, method: str, out: dict, records: list, expected: str):
    workers = [r for r in records if r["pid"] != out["pid"]]
    # (a) The pool really ran the calls in separate worker processes.
    assert workers, f"{site}/{method}: every call ran in the parent pid {out['pid']}"
    for row in workers:
        # (b) Inside the worker the caps and the outer-parallel scope apply.
        # Under the default loky start method joblib sets the same thread
        # variables itself and capped_worker_task adds only the scope, so
        # there ``scoped`` is what shows the wrap ran. Under spawn joblib's
        # variables are dropped, so the thread variables come from the wrap.
        assert row["scoped"] is True, (site, method, row)
        assert row["env"] == {var: expected for var in THREAD_VARS}, (site, method, row)
    assert out["method"] == (None if method == "loky" else "spawn")
    # (c) Nothing is capped or left changed in the parent process.
    assert out["env_after"] == {var: None for var in THREAD_VARS}, (site, method, out)
    assert out["scoped_after"] is False, (site, method, out)
    return workers


def _default_cap(out: dict) -> str:
    return str(max(out["cpus"] // N_JOBS, 1))


@pytest.mark.parametrize("method", ["loky", "spawn"])
def test_stability_selection_bootstraps_cap_worker_threads(method, tmp_path):
    out, records = _run_site("stability", method, tmp_path)
    workers = _check_worker_caps("stability", method, out, records, _default_cap(out))
    # Every bootstrap fit ran in a worker.
    assert len(workers) == len(records) == 4
    assert all(r["kind"] == "estimator" for r in records)


@pytest.mark.parametrize("method", ["loky", "spawn"])
def test_genetic_algorithm_fitness_pool_caps_worker_threads(method, tmp_path):
    out, records = _run_site("ga", method, tmp_path)
    workers = _check_worker_caps("ga", method, out, records, _default_cap(out))
    # Both branches (cached and uncached) evaluate all 4 chromosomes in workers.
    assert len(workers) == len(records) == 8


@pytest.mark.parametrize("method", ["loky", "spawn"])
def test_island_genetic_algorithm_pool_caps_worker_threads(method, tmp_path):
    out, records = _run_site("island", method, tmp_path)
    workers = _check_worker_caps("island", method, out, records, _default_cap(out))
    counts = out["extra"]
    parent = [r for r in records if r["pid"] == out["pid"]]
    # Same seeded run as the one-worker reference, so the same calls in all.
    assert len(records) == counts["reference_calls"], (counts, len(records))
    # Island initialisation evaluates in the parent, uncapped; every call the
    # islands' evolution makes ran in a worker.
    assert len(parent) == counts["init_calls"] > 0, (counts, len(parent))
    assert len(workers) == counts["reference_calls"] - counts["init_calls"] > 0
    for row in parent:
        assert row["env"] == {var: None for var in THREAD_VARS}, row
        assert row["scoped"] is False, row


@pytest.mark.parametrize("method", ["loky", "spawn"])
@pytest.mark.parametrize("site", ["stability", "ga", "island"])
def test_workers_keep_an_explicit_parent_thread_setting(site, method, tmp_path):
    out, records = _run_site(site, method, tmp_path, {"OMP_NUM_THREADS": "1"})
    workers = [r for r in records if r["pid"] != out["pid"]]
    assert workers, records
    default = _default_cap(out)
    for row in workers:
        assert row["env"]["OMP_NUM_THREADS"] == "1", row
        assert row["env"]["OPENBLAS_NUM_THREADS"] == default, row
        assert row["env"]["MKL_NUM_THREADS"] == default, row
        assert row["scoped"] is True, row
    # The parent keeps its own setting and gains no others.
    assert out["env_after"] == {
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": None,
        "MKL_NUM_THREADS": None,
    }
    assert out["scoped_after"] is False
    assert out["method"] == (None if method == "loky" else "spawn")
