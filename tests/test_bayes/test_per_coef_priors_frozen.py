"""
Regression test for TH-01: per-coefficient priors broken by ModelSpec deep-freeze.

ModelSpec.__post_init__ now runs ``_deep_freeze_dict(self.args, lists_to_tuples=False)``
which recursively converts a nested dict ``prior_coefs`` into ``types.MappingProxyType``.
A ``MappingProxyType`` is NOT a ``dict`` instance, so the original
``isinstance(prior_coefs_spec, dict)`` checks in the three PyMC engines evaluated to
``False`` -- the per-coef flag never tripped and ``_parse_priors`` raised
``ValueError: prior_coefs must be string or dict, got <class 'mappingproxy'>``.

The fix replaces ``isinstance(..., dict)`` with
``isinstance(..., collections.abc.Mapping)`` in all three engines.

These tests do NOT run MCMC -- they only call ``_parse_priors`` (a pure prior-DSL
parse), so they require neither pymc nor sampling and run fast.

Fail-before / pass-after: on the buggy code these assertions raise ValueError;
after the fix they pass.
"""

import collections.abc
import types

import pytest

from py_parsnip.model_spec import ModelSpec
from py_bayes.engines.pymc_linear_reg import PymcLinearRegEngine
from py_bayes.engines.pymc_logistic import PymcLogisticEngine
from py_bayes.engines.pymc_poisson import PymcPoissonEngine

FEATURE_NAMES = ["x1", "x2"]
DICT_PRIOR_COEFS = {"x1": "normal(0, 1)", "x2": "normal(0, 2)"}


# Each case: (engine instance, model_type, mode)
_ENGINE_CASES = [
    pytest.param(PymcLinearRegEngine(), "linear_reg", "regression", id="linear_reg"),
    pytest.param(PymcLogisticEngine(), "logistic_bayes", "classification", id="logistic_bayes"),
    pytest.param(PymcPoissonEngine(), "poisson_bayes", "regression", id="poisson_bayes"),
]


def _make_frozen_spec(model_type, mode):
    """Build a ModelSpec via the real path so args are deep-frozen."""
    return ModelSpec(
        model_type=model_type,
        engine="pymc",
        mode=mode,
        args={"prior_coefs": dict(DICT_PRIOR_COEFS)},
    )


def test_modelspec_freezes_nested_prior_coefs_to_mappingproxy():
    """Document the root cause: the frozen nested dict is a mappingproxy, not a dict."""
    spec = _make_frozen_spec("linear_reg", "regression")
    frozen = spec.args["prior_coefs"]
    assert isinstance(frozen, types.MappingProxyType)
    assert not isinstance(frozen, dict)  # this is why the old check failed
    assert isinstance(frozen, collections.abc.Mapping)


@pytest.mark.parametrize("engine, model_type, mode", _ENGINE_CASES)
def test_parse_priors_accepts_frozen_dict_prior_coefs(engine, model_type, mode):
    """_parse_priors must succeed (not raise) when prior_coefs was frozen to mappingproxy."""
    spec = _make_frozen_spec(model_type, mode)

    # On the buggy code this raises ValueError; after the fix it returns cleanly.
    priors = engine._parse_priors(spec.args, FEATURE_NAMES)

    assert priors["per_coef_priors"] is True
    # Per-coefficient priors are keyed by feature name.
    assert set(priors["coefs"].keys()) == set(FEATURE_NAMES)


@pytest.mark.parametrize("engine, model_type, mode", _ENGINE_CASES)
def test_parse_priors_still_accepts_string_prior_coefs(engine, model_type, mode):
    """String (shared) prior_coefs must remain a single shared prior, not per-coef."""
    spec = ModelSpec(
        model_type=model_type,
        engine="pymc",
        mode=mode,
        args={"prior_coefs": "normal(0, 5)"},
    )
    priors = engine._parse_priors(spec.args, FEATURE_NAMES)
    assert priors["per_coef_priors"] is False


@pytest.mark.parametrize("engine, model_type, mode", _ENGINE_CASES)
def test_parse_priors_rejects_genuinely_bad_prior_coefs(engine, model_type, mode):
    """A non-string, non-Mapping prior_coefs must still raise ValueError."""
    spec = ModelSpec(
        model_type=model_type,
        engine="pymc",
        mode=mode,
        # A list is neither str nor Mapping -> deep-freeze makes it a tuple; both invalid.
        args={"prior_coefs": [1, 2, 3]},
    )
    with pytest.raises(ValueError, match="prior_coefs must be string or dict"):
        engine._parse_priors(spec.args, FEATURE_NAMES)
