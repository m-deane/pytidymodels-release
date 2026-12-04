"""Regression tests for the 2026-11 work-readiness security fixes.

C-01: step_mutate expressions reach ``DataFrame.eval`` from an HTTP request;
      only a side-effect-free subset may run.
C-02: the deploy SPA catch-all must not serve files outside STATIC_DIR.
C-03: a non-loopback bind with no API_KEY must refuse to start unless the
      deployment opts into a public demo with ALLOW_UNAUTHENTICATED=1.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

BACKEND = Path(__file__).parent.parent / "backend"
DEPLOY = Path(__file__).parent.parent / "deploy"
sys.path.insert(0, str(BACKEND))

from services.workflow_executor import _ExpressionTransform  # noqa: E402
from middleware import api_key_auth  # noqa: E402


# ---------------------------------------------------------------- C-01
DF = pd.DataFrame({"a": [1.0, 2.0, 4.0], "b": [3.0, 5.0, 7.0], "my col": [1.0, 1.0, 1.0]})


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("a * b", [3.0, 10.0, 28.0]),
        ("a + 2 ** 2", [5.0, 6.0, 8.0]),
        ("log(a)", list(pd.Series([1.0, 2.0, 4.0]).apply(__import__("math").log))),
        ("sqrt(a) + abs(b)", [4.0, 5.0 + 2.0 ** 0.5, 9.0]),
        ("`my col` + a", [2.0, 3.0, 5.0]),
        ("a > 1", [False, True, True]),
    ],
)
def test_allowed_expressions_still_evaluate(expr, expected):
    out = _ExpressionTransform(expr)(DF)
    assert list(out) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expr",
    [
        "a.to_csv('/tmp/pwned.csv')",       # method call -> file write
        "a.__class__",                       # attribute access
        "a[0]",                              # subscript
        "__import__('os').system('id')",     # non-allowlisted call
        "log(a, base=2)",                    # keyword argument
        "'x' + 'y'",                         # string literal
        "@a",                                # pandas local-variable syntax
    ],
)
def test_unsafe_expressions_rejected_at_construction(expr):
    with pytest.raises(ValueError):
        _ExpressionTransform(expr)


def test_unknown_column_rejected_before_eval(tmp_path):
    t = _ExpressionTransform("a * missing_col")
    with pytest.raises(ValueError, match="unknown column"):
        t(DF)


def test_method_call_does_not_write_file(tmp_path):
    target = tmp_path / "pwned.csv"
    with pytest.raises(ValueError):
        _ExpressionTransform(f"a.to_csv('{target}')")(DF)
    assert not target.exists()


# ---------------------------------------------------------------- C-02
def test_spa_catch_all_refuses_absolute_paths(tmp_path):
    from fastapi.testclient import TestClient

    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<html>INDEX</html>")
    (static / "favicon.ico").write_text("ICON")
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET")

    # Run serve.py's own routing code against a fresh app and a temp
    # STATIC_DIR, so the shared backend app is not mutated for other tests.
    src = (DEPLOY / "serve.py").read_text()
    assert "from main import app" in src and 'STATIC_DIR = Path("/app/static")' in src
    patched = (
        src.replace("from main import app", "from fastapi import FastAPI\napp = FastAPI()", 1)
        .replace('STATIC_DIR = Path("/app/static")', f"STATIC_DIR = Path({str(static)!r})", 1)
    )
    ns = {"__name__": "serve_under_test"}
    exec(compile(patched, str(DEPLOY / "serve.py"), "exec"), ns)
    client = TestClient(ns["app"])

    assert client.get("/favicon.ico").text == "ICON"
    for probe in (f"/{secret}", "//" + str(secret).lstrip("/"), "/../secret.txt"):
        resp = client.get(probe)
        assert "TOP-SECRET" not in resp.text, probe


# ---------------------------------------------------------------- C-03
def test_loopback_without_key_starts(monkeypatch):
    monkeypatch.setattr(api_key_auth.settings, "API_HOST", "127.0.0.1")
    monkeypatch.setattr(api_key_auth.settings, "API_KEY", None)
    api_key_auth.check_bind_is_protected()


def test_public_bind_without_key_refuses(monkeypatch):
    monkeypatch.setattr(api_key_auth.settings, "API_HOST", "0.0.0.0")
    monkeypatch.setattr(api_key_auth.settings, "API_KEY", None)
    monkeypatch.delenv("ALLOW_UNAUTHENTICATED", raising=False)
    with pytest.raises(RuntimeError, match="Refusing to start"):
        api_key_auth.check_bind_is_protected()


def test_public_bind_with_key_starts(monkeypatch):
    monkeypatch.setattr(api_key_auth.settings, "API_HOST", "0.0.0.0")
    monkeypatch.setattr(api_key_auth.settings, "API_KEY", "k" * 32)
    monkeypatch.delenv("ALLOW_UNAUTHENTICATED", raising=False)
    api_key_auth.check_bind_is_protected()


def test_public_demo_opt_in_starts(monkeypatch):
    monkeypatch.setattr(api_key_auth.settings, "API_HOST", "0.0.0.0")
    monkeypatch.setattr(api_key_auth.settings, "API_KEY", None)
    monkeypatch.setenv("ALLOW_UNAUTHENTICATED", "1")
    api_key_auth.check_bind_is_protected()
