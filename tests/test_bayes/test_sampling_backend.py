"""PyTensor backend selection shared by the PyMC engines (py_bayes/utils/backend.py).

Without a C++ compiler (``pytensor.config.cxx == ""``) PyTensor evaluates graphs
in pure Python, making NUTS ~50x slower. The engines then compile with the numba
backend if it is importable; with a compiler (or a user-chosen mode) nothing
changes.
"""

import importlib.util
import logging

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

import pytensor  # noqa: E402

from py_bayes.utils import backend as backend_mod  # noqa: E402
from py_bayes.utils.backend import (  # noqa: E402
    describe_backend,
    sampling_compile_kwargs,
    select_pytensor_mode,
)

NUMBA_AVAILABLE = importlib.util.find_spec("numba") is not None
NO_COMPILER = not pytensor.config.cxx
FALLBACK_ACTIVE = (
    NO_COMPILER and NUMBA_AVAILABLE and str(pytensor.config.mode) in {"Mode", "FAST_RUN"}
)


# ------------------------------------------------------------- pure policy


@pytest.mark.parametrize("current_mode", ["Mode", "FAST_RUN"])
def test_no_compiler_with_numba_selects_numba(current_mode):
    assert select_pytensor_mode("", True, current_mode) == "NUMBA"


@pytest.mark.parametrize("numba_available", [True, False])
@pytest.mark.parametrize("current_mode", ["Mode", "FAST_RUN", "NUMBA", "JAX"])
def test_compiler_present_never_changes_behaviour(numba_available, current_mode):
    assert select_pytensor_mode("clang++", numba_available, current_mode) is None


def test_no_compiler_without_numba_leaves_pytensor_alone():
    assert select_pytensor_mode("", False, "Mode") is None


@pytest.mark.parametrize("current_mode", ["NUMBA", "JAX", "FAST_COMPILE", "DebugMode"])
def test_user_chosen_mode_is_respected(current_mode):
    assert select_pytensor_mode("", True, current_mode) is None


def test_describe_backend_names_each_case():
    assert describe_backend("NUMBA", "", "Mode").startswith("NUMBA")
    assert describe_backend(None, "clang++", "Mode").startswith("C ")
    assert describe_backend(None, "", "JAX").startswith("JAX")
    assert describe_backend(None, "", "Mode").startswith("pure Python")


# ------------------------------------------------ live environment wiring


def test_compile_kwargs_match_policy_for_this_environment():
    expected = {"mode": "NUMBA"} if FALLBACK_ACTIVE else {}
    assert sampling_compile_kwargs() == expected


def test_backend_is_logged_once(caplog):
    backend_mod._LOGGED_BACKEND = None
    with caplog.at_level(logging.INFO, logger="py_bayes.utils.backend"):
        sampling_compile_kwargs()
        sampling_compile_kwargs()
    records = [r for r in caplog.records if "PyMC sampling backend" in r.getMessage()]
    assert len(records) == 1


def _data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    return pd.DataFrame({"x": x, "y": 1.0 + 2.0 * x + rng.normal(0, 0.3, n)})


def test_dynamic_reg_fit_records_backend():
    from py_parsnip import dynamic_reg

    df = _data(n=40)
    df["date"] = pd.date_range("2021-01-01", periods=len(df), freq="D")
    spec = dynamic_reg().set_engine(
        "pymc", chains=1, draws=100, tune=100, progressbar=False, random_seed=3
    )
    fit = spec.fit(df, "y ~ x")
    expected = "NUMBA" if FALLBACK_ACTIVE else "default"
    assert fit.fit_data["sampling_backend"] == expected
