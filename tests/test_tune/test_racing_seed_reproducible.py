"""
Racing tuners shuffle resamples from a seed they control (issue #552).

With the default ``control_race(randomize=True)`` both racing tuners called
``randomize_resamples(resamples)`` with no seed, i.e. ``np.random.default_rng(None)``
(OS entropy). The order the resamples were raced in, and so the number of model
fits and the selected configuration, differed from call to call and could not be
pinned: not by ``np.random.seed``, and not by ``nested_tune(..., seed=)``.

The tuners now take ``seed=`` and pass it to ``randomize_resamples``; the nested
driver passes each fold's ``tuning_seed``. The cross-process tests run every
tuner in a fresh interpreter, because a seed that only works inside one process
is not reproducibility.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import control_race, tune, tune_race_anova, tune_race_win_loss
from py_workflows import workflow
from py_yardstick import metric_set, rmse

REPO_ROOT = Path(__file__).resolve().parents[2]

# Shared by this module and by the child interpreters, so both race the same thing.
_SETUP = """
import numpy as np
import pandas as pd
from py_parsnip import linear_reg
from py_rsample import vfold_cv
from py_tune import tune
from py_workflows import workflow
from py_yardstick import metric_set, rmse

rng = np.random.default_rng(0)
n = 160
X = rng.normal(size=(n, 4))
y = X @ np.array([2.0, -1.0, 0.5, 0.0]) + rng.normal(scale=1.0, size=n)
df = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"])
df["y"] = y
wf = (
    workflow()
    .add_formula("y ~ x1 + x2 + x3 + x4")
    .add_model(linear_reg(penalty=tune(), mixture=1.0))
)
grid = pd.DataFrame({"penalty": [0.001, 0.01, 0.05, 0.1, 0.2, 0.4, 0.8]})
ms = metric_set(rmse)


def fingerprint(metrics):
    # Every (configuration, resample) fit in racing order: the row count is the
    # number of fits and the values identify which resample each position held.
    m = metrics[metrics["metric"] == "rmse"]
    return {"n_fits": int(len(m)), "values": [round(float(v), 10) for v in m["value"]]}
"""

_SINGLE = _SETUP + """
import json, sys
from py_tune import control_race, tune_race_anova, tune_race_win_loss

out = {}
for name, fn in [("race_anova", tune_race_anova), ("race_win_loss", tune_race_win_loss)]:
    out[name] = {}
    for seed in (int(s) for s in sys.argv[1:]):
        res = fn(
            wf,
            vfold_cv(df, v=8, seed=1),
            grid=grid,
            metrics=ms,
            control=control_race(burn_in=2, alpha=0.2),
            seed=seed,
        )
        out[name][str(seed)] = fingerprint(res.metrics)
print("RESULT" + json.dumps(out))
"""

_NESTED = _SETUP + """
import json
from py_rsample import nested_resamples
from py_tune import (
    control_race,
    nested_final_fit,
    nested_tune_race_anova,
    nested_tune_race_win_loss,
)

design = nested_resamples(
    df,
    vfold_cv,
    inside=vfold_cv,
    outside_args=dict(v=3, seed=2),
    inside_args=dict(v=6, seed=3),
)
out = {}
for name, fn in [
    ("race_anova", nested_tune_race_anova),
    ("race_win_loss", nested_tune_race_win_loss),
]:
    res = fn(
        wf, design, grid=grid, control=control_race(burn_in=2, alpha=0.2), metrics=ms, seed=7
    )
    final = nested_final_fit(res, wf)
    out[name] = {
        "inner": fingerprint(res.collect_inner_metrics()),
        "selected": [float(v) for v in res.collect_selections()["penalty"]],
        "outer_mean": [round(float(v), 10) for v in res.collect_metrics()["mean"]],
        "final_selected": {k: float(v) for k, v in final.selected.items()},
        "final_tuning": fingerprint(final.tuning.metrics),
    }
print("RESULT" + json.dumps(out))
"""


def _fresh_process(code, *args):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["OMP_NUM_THREADS"] = "1"
    # A fresh hash seed per process: reproducibility must not lean on it.
    env.pop("PYTHONHASHSEED", None)
    proc = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code, *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=900,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT")][-1]
    return json.loads(line[len("RESULT") :])


@pytest.fixture(scope="module")
def two_single_processes():
    return _fresh_process(_SINGLE, "0", "1", "2", "3"), _fresh_process(_SINGLE, "0", "1", "2", "3")


@pytest.mark.parametrize("tuner", ["race_anova", "race_win_loss"])
def test_same_seed_same_race_across_fresh_processes(two_single_processes, tuner):
    first, second = two_single_processes
    for seed in ("0", "1", "2", "3"):
        assert first[tuner][seed]["n_fits"] == second[tuner][seed]["n_fits"]
        assert first[tuner][seed] == second[tuner][seed]


@pytest.mark.parametrize("tuner", ["race_anova", "race_win_loss"])
def test_seed_changes_the_racing_order(two_single_processes, tuner):
    """The seed is used: it is not a constant order under another name."""
    first, _ = two_single_processes
    burn_in_values = {tuple(first[tuner][s]["values"][:14]) for s in ("0", "1", "2", "3")}
    assert len(burn_in_values) > 1


@pytest.fixture(scope="module")
def two_nested_processes():
    return _fresh_process(_NESTED), _fresh_process(_NESTED)


@pytest.mark.parametrize("tuner", ["race_anova", "race_win_loss"])
def test_nested_racing_seed_reproducible_across_fresh_processes(two_nested_processes, tuner):
    first, second = two_nested_processes
    assert first[tuner]["inner"]["n_fits"] == second[tuner]["inner"]["n_fits"]
    assert first[tuner]["inner"] == second[tuner]["inner"]
    assert first[tuner]["selected"] == second[tuner]["selected"]
    assert first[tuner]["outer_mean"] == second[tuner]["outer_mean"]


@pytest.mark.parametrize("tuner", ["race_anova", "race_win_loss"])
def test_nested_final_fit_replays_racing_seed_across_fresh_processes(two_nested_processes, tuner):
    first, second = two_nested_processes
    assert first[tuner]["final_selected"] == second[tuner]["final_selected"]
    assert first[tuner]["final_tuning"] == second[tuner]["final_tuning"]


# ---------------------------------------------------------------------------
# In-process contract
# ---------------------------------------------------------------------------
_ns = {}
exec(_SETUP, _ns)


def _race(fn, **kwargs):
    kwargs.setdefault("control", control_race(burn_in=2, alpha=0.2))
    res = fn(
        _ns["wf"], vfold_cv(_ns["df"], v=8, seed=1), grid=_ns["grid"], metrics=_ns["ms"], **kwargs
    )
    return _ns["fingerprint"](res.metrics)


@pytest.mark.parametrize("fn", [tune_race_anova, tune_race_win_loss])
def test_seeded_race_does_not_depend_on_the_global_rng(fn):
    np.random.seed(123)
    first = _race(fn, seed=4)
    np.random.seed(999)
    assert _race(fn, seed=4) == first


@pytest.mark.parametrize("fn", [tune_race_anova, tune_race_win_loss])
def test_seed_is_ignored_when_randomize_is_off(fn):
    ctrl = control_race(burn_in=2, alpha=0.2, randomize=False)
    assert _race(fn, control=ctrl, seed=1) == _race(fn, control=ctrl, seed=2)
    assert _race(fn, control=ctrl, seed=1) == _race(fn, control=ctrl)


@pytest.mark.parametrize("fn", [tune_race_anova, tune_race_win_loss])
@pytest.mark.parametrize("bad", [1.5, "7", True, -1])
def test_bad_seed_is_refused(fn, bad):
    with pytest.raises(ValueError, match="seed must be a non-negative int or None"):
        _race(fn, seed=bad)
