"""LOKY_START_METHOD is registered with joblib's vendored loky."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "react-dashboard" / "backend"


def _run(code: str, cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )


def test_apply_registers_spawn_and_ignores_fork():
    code = """
import os
os.environ["LOKY_START_METHOD"] = "fork"
from py_workflows.parallel_utils import apply_loky_start_method
from joblib.externals.loky.backend.context import get_start_method
apply_loky_start_method()
assert get_start_method() is None, get_start_method()
os.environ["LOKY_START_METHOD"] = "spawn"
apply_loky_start_method()
assert get_start_method() == "spawn", get_start_method()
print("ok")
"""
    result = _run(code)
    assert result.returncode == 0, result.stderr


def test_parallel_map_applies_env_before_the_pool():
    code = """
import os
from py_workflows.parallel_utils import parallel_map
os.environ["LOKY_START_METHOD"] = "spawn"
parallel_map(lambda x: x + 1, [1, 2], n_jobs=2)
from joblib.externals.loky.backend.context import get_start_method
assert get_start_method() == "spawn", get_start_method()
print("ok")
"""
    result = _run(code)
    assert result.returncode == 0, result.stderr


_THREADS_PROBE = """
import os, sys, json
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.pop(var, None)
os.environ.update(json.loads(sys.argv[2]))
if sys.argv[1] == "spawn":
    os.environ["LOKY_START_METHOD"] = "spawn"
from joblib import cpu_count
from py_workflows.parallel_utils import parallel_map

def probe(_):
    from threadpoolctl import threadpool_info
    import xgboost  # loaded inside the task, after the worker started
    return sorted({(i["user_api"], i["num_threads"]) for i in threadpool_info()})

if __name__ == "__main__":
    print(json.dumps({"cpus": cpu_count(), "seen": parallel_map(probe, [0, 1], n_jobs=2)}))
"""


def _worker_threads(method: str, env: dict) -> dict:
    import json

    pytest.importorskip("threadpoolctl")
    pytest.importorskip("xgboost")
    result = subprocess.run(
        [sys.executable, "-c", _THREADS_PROBE, method, json.dumps(env)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("method", ["loky", "spawn"])
def test_workers_cap_their_thread_pools_whatever_the_start_method(method):
    # joblib caps each worker's BLAS/OpenMP pools at cpu_count // n_jobs by
    # passing env vars to loky's own process class. A stdlib "spawn" context
    # drops them, so each of n workers ran cpu_count threads (the dashboard's
    # as-of job went from about 20 s to over 20 minutes on a loaded host).
    out = _worker_threads(method, {})
    cap = max(out["cpus"] // 2, 1)
    for seen in out["seen"]:
        for api, n in seen:
            assert n <= cap, f"{method}: {api} pool has {n} threads, cap {cap} ({seen})"


def test_spawn_workers_keep_an_explicit_parent_thread_setting():
    out = _worker_threads("spawn", {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    for seen in out["seen"]:
        assert all(n == 1 for _, n in seen), seen


def test_dashboard_main_sets_spawn_before_routes():
    # main.py imports the dashboard backend stack at module level; those are
    # react-dashboard/backend/requirements.txt deps, not library deps.
    for mod in ("fastapi", "slowapi", "pydantic_settings", "aiofiles"):
        pytest.importorskip(mod, reason=f"dashboard backend dep {mod} not installed")
    code = """
import os
import sys
sys.path.insert(0, r"%s")
import main
from joblib.externals.loky.backend.context import get_start_method
assert os.environ.get("LOKY_START_METHOD") == "spawn"
assert os.environ.get("JOBLIB_START_METHOD") == "spawn"
assert get_start_method() == "spawn", get_start_method()
print("ok")
""" % str(BACKEND)
    result = _run(code)
    assert result.returncode == 0, result.stderr


# py_recipes starts its own joblib pools (stability selection, the genetic
# algorithm). They may not import py_workflows, so they apply the same caps
# through py_core.worker_threads.capped_worker_task.
_RECIPES_PROBE = """
import os, sys, json
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.pop(var, None)
import numpy as np
from joblib import Parallel, cpu_count, delayed
from joblib.externals.loky.backend.context import get_start_method, set_start_method
from py_core.worker_threads import capped_worker_task
from py_recipes.utils.genetic_algorithm import GAConfig, GeneticAlgorithm
if sys.argv[1] == "spawn":
    # As the dashboard backend's main.py does before any pool starts.
    set_start_method("spawn")

def max_threads(_chromosome):
    from threadpoolctl import threadpool_info
    import xgboost  # loaded inside the task, after the worker started
    return float(max(i["num_threads"] for i in threadpool_info()))

def scope(_):
    from py_core.worker_threads import in_outer_parallel
    return in_outer_parallel()

if __name__ == "__main__":
    population = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0], [0, 0, 1, 1]])
    seen = {}
    for cache in (True, False):
        config = GAConfig(population_size=4, n_jobs=2, cache_fitness=cache, random_state=0)
        ga = GeneticAlgorithm(n_features=4, fitness_function=max_threads, config=config)
        seen[str(cache)] = ga.evaluate_population(population).tolist()
    scoped = Parallel(n_jobs=2)(delayed(capped_worker_task(scope, 2))(i) for i in range(2))
    print(json.dumps({"cpus": cpu_count(), "method": get_start_method(), "seen": seen, "scoped": scoped}))
"""


@pytest.mark.parametrize("method", ["loky", "spawn"])
def test_recipes_genetic_algorithm_workers_cap_their_thread_pools(method):
    import json

    pytest.importorskip("threadpoolctl")
    pytest.importorskip("xgboost")
    result = subprocess.run(
        [sys.executable, "-c", _RECIPES_PROBE, method],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["method"] == (None if method == "loky" else "spawn")
    cap = max(out["cpus"] // 2, 1)
    for cache, scores in out["seen"].items():
        assert scores and all(n <= cap for n in scores), f"{method} cache={cache}: {scores}"
    # Ensemble engines fitted inside the task stay on one thread.
    assert out["scoped"] == [True, True]


def test_capped_worker_task_leaves_a_one_worker_run_alone():
    # joblib runs n_jobs=1 in the calling process; caps there would be written
    # into the caller's own environment.
    from py_core.worker_threads import capped_worker_task

    def task():
        return 1

    assert capped_worker_task(task, 1) is task
    assert capped_worker_task(task, None) is task


# A task joblib runs in the process that built it (a sequential fallback, such
# as the dashboard's loky guard gives a second request thread, or a thread
# backend) must not write the caps into that process: there they would throttle
# every other thread of the server, and os.environ would keep them.
_IN_PROCESS_PROBE = """
import os, json
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.pop(var, None)
from joblib import Parallel, delayed
from joblib.externals.loky.backend.context import set_start_method
set_start_method("spawn")
from py_core.worker_threads import capped_worker_task
from py_workflows import parallel_utils

def seen(_):
    from threadpoolctl import threadpool_info
    return [os.environ.get("OMP_NUM_THREADS"),
            sorted({i["num_threads"] for i in threadpool_info()})]

if __name__ == "__main__":
    import numpy  # load a BLAS pool before the tasks
    from threadpoolctl import threadpool_info
    before = sorted({i["num_threads"] for i in threadpool_info()})
    task = capped_worker_task(seen, 4)
    assert task.thread_env is not None  # spawn: caps would be applied in a worker
    threaded = Parallel(n_jobs=4, backend="threading")(delayed(task)(i) for i in range(4))
    sequential = Parallel(n_jobs=4, backend="sequential")(delayed(task)(i) for i in range(2))
    print(json.dumps({"before": before, "threaded": threaded, "sequential": sequential,
                      "after": os.environ.get("OMP_NUM_THREADS")}))
"""


def test_caps_are_not_applied_in_the_process_that_built_the_pool():
    import json

    pytest.importorskip("threadpoolctl")
    result = subprocess.run(
        [sys.executable, "-c", _IN_PROCESS_PROBE],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    for env, pools in out["threaded"] + out["sequential"]:
        assert env is None, out
        assert pools == out["before"], out
    assert out["after"] is None, out


def test_worker_thread_limits_restore_the_environment(monkeypatch):
    from py_core.worker_threads import _THREAD_LIMIT_VARS, _worker_thread_limits

    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("OPENBLAS_NUM_THREADS", raising=False)
    env = {var: "2" for var in _THREAD_LIMIT_VARS}
    # parent_pid of another process: this one plays the worker.
    with _worker_thread_limits(env, parent_pid=-1):
        assert os.environ["OMP_NUM_THREADS"] == "2"
        assert os.environ["OPENBLAS_NUM_THREADS"] == "2"
    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert "OPENBLAS_NUM_THREADS" not in os.environ
