"""Review-428 regression: a configured-but-missing C++ compiler must still
fall back to numba (the old ``shutil.which(cxx)`` check was lost)."""

import importlib.util
import shutil

import pytest

from py_bayes.utils import backend as backend_mod
from py_bayes.utils.backend import resolve_cxx, sampling_compile_kwargs


def test_resolve_cxx_rejects_missing_compiler():
    assert resolve_cxx("/nonexistent/dir/g++-404") == ""
    assert resolve_cxx("definitely-not-a-compiler-xyz") == ""
    assert resolve_cxx("") == ""
    assert resolve_cxx(None) == ""


def test_resolve_cxx_keeps_existing_compiler(tmp_path):
    # ``sh`` exists on every POSIX box this suite runs on; it stands in for a
    # resolvable executable (resolve_cxx only checks that it exists).
    sh = shutil.which("sh")
    assert sh is not None
    assert resolve_cxx(sh) == sh
    assert resolve_cxx(f"{sh} --flag") == f"{sh} --flag"
    # Windows Git lives under "C:\Program Files\...". POSIX shlex.split
    # eats backslashes and splits on the space, so also accept a path with
    # spaces when shutil.which can resolve the full prefix.
    exe = tmp_path / "Program Files" / "cxx.bat"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"#!/bin/sh\n")
    exe.chmod(0o755)
    path = str(exe)
    assert resolve_cxx(path) == path
    assert resolve_cxx(f"{path} --flag") == f"{path} --flag"


@pytest.mark.skipif(importlib.util.find_spec("numba") is None, reason="needs numba")
def test_missing_configured_compiler_falls_back_to_numba(monkeypatch):
    pytensor = pytest.importorskip("pytensor")
    if str(pytensor.config.mode) not in backend_mod.DEFAULT_PYTENSOR_MODES:
        pytest.skip("user-chosen pytensor mode; fallback intentionally inactive")
    monkeypatch.setattr(pytensor.config, "cxx", "/nonexistent/dir/g++-404")
    monkeypatch.setattr(backend_mod, "_LOGGED_BACKEND", None)
    assert sampling_compile_kwargs() == {"mode": "NUMBA"}
