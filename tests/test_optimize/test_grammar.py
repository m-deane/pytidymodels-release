"""Immutable opt_spec grammar. AC-3 through AC-6."""

import runpy
from pathlib import Path

import pytest

from py_optimize import OptSpec, opt_spec

CHECKS = Path("planning/20261110-py-optimize-ml/ac_checks")


def test_verbs_return_a_new_spec():
    spec = opt_spec(object(), baseline={"x": 0.0}, decision_vars={"x": (-1.0, 1.0)})
    chained = spec.set_objective("maximize")
    assert isinstance(chained, OptSpec)
    assert chained is not spec
    with pytest.raises(ValueError):
        spec.set_objective("target")
    with pytest.raises(ValueError, match="differential_evolution"):
        spec.set_engine("nope")
    with pytest.raises(ValueError):
        opt_spec(object(), baseline={}, decision_vars={}).fit()


@pytest.mark.parametrize(
    "script",
    [
        "ac04_parity_inputs.py",
        "ac05_parity_routes.py",
        "ac06_refusals.py",
    ],
)
def test_grammar_matches_the_direct_call(script):
    runpy.run_path(str(CHECKS / script), run_name="__main__")
