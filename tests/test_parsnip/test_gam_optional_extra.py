"""GAM engines stay importable without pygam and name the [gam] extra on fit."""

import builtins

import pandas as pd
import pytest

from py_parsnip import gam_boost, gen_additive_mod, lm_gam
from py_parsnip.engine_registry import ENGINE_REGISTRY


def test_gam_specs_and_engines_import_without_fitting():
    """Public factories and engine registration do not import pygam."""
    assert gen_additive_mod().model_type == "gen_additive_mod"
    assert gen_additive_mod().engine == "pygam"
    assert lm_gam().model_type == "lm_gam"
    assert lm_gam().engine == "hybrid_lm_gam"
    assert gam_boost().model_type == "gam_boost"
    assert gam_boost().engine == "hybrid_gam_xgboost"
    assert ("gen_additive_mod", "pygam") in ENGINE_REGISTRY
    assert ("lm_gam", "hybrid_lm_gam") in ENGINE_REGISTRY
    assert ("gam_boost", "hybrid_gam_xgboost") in ENGINE_REGISTRY


def _block_pygam(monkeypatch):
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "pygam" or name.startswith("pygam."):
            raise ImportError("simulated missing pygam")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)


@pytest.mark.parametrize(
    "factory,model_name",
    [
        (gen_additive_mod, "gen_additive_mod"),
        (lm_gam, "lm_gam"),
        (gam_boost, "gam_boost"),
    ],
)
def test_fit_without_pygam_names_the_gam_extra(monkeypatch, factory, model_name):
    _block_pygam(monkeypatch)
    df = pd.DataFrame({"y": [1.0, 2.0, 3.0, 4.0, 5.0], "x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    with pytest.raises(ImportError, match=rf"pygam is required for {model_name}") as exc_info:
        factory().fit(df, "y ~ x")
    message = str(exc_info.value)
    assert 'pip install "py-tidymodels[gam]"' in message
