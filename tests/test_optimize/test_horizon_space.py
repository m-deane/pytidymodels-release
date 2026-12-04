"""Expand decision variables across a forecast horizon.

Wave 1-A owns path expansion only. Helpers stay on ``py_optimize.space``
and are not part of ``py_optimize.__all__``.
"""

import pandas as pd
import pytest

import py_optimize
from py_optimize.space import (
    DecisionVar,
    decode_path,
    encode_path,
    expand_path_vars,
    parse_decision_vars,
)


def test_expand_continuous_lever_over_horizon():
    """One continuous lever over H=4 is four variables with the scalar bounds."""
    spec = {"price": (5.0, 10.0)}
    scalar = parse_decision_vars(spec)[0]
    expanded = expand_path_vars(spec, 4)

    assert len(expanded) == 4
    for step, var in enumerate(expanded):
        assert isinstance(var, DecisionVar)
        assert var.name == scalar.name == "price"
        assert var.kind == scalar.kind == "continuous"
        assert var.low == scalar.low == 5.0
        assert var.high == scalar.high == 10.0
        assert var.step == step
        assert var.path_label == f"price[t={step}]"

    bounded = expand_path_vars({"price": {"bounds": (5.0, 10.0)}}, horizon=4)
    assert [(var.name, var.kind, var.low, var.high, var.step) for var in bounded] == [
        (var.name, var.kind, var.low, var.high, var.step) for var in expanded
    ]


def test_path_encode_decode_roundtrip():
    """A mixed path encodes to a search vector and decodes to the same frame."""
    spec = {
        "price": (5.0, 10.0),
        "units": (0, 6, "integer"),
        "promo": ["none", "mid", "high"],
    }
    horizon = 3
    variables = expand_path_vars(spec, horizon)
    assert [(var.name, var.step) for var in variables] == [
        ("price", 0),
        ("price", 1),
        ("price", 2),
        ("units", 0),
        ("units", 1),
        ("units", 2),
        ("promo", 0),
        ("promo", 1),
        ("promo", 2),
    ]

    new_data = pd.DataFrame(
        {
            "price": [6.0, 7.5, 9.0],
            "units": [1, 2, 4],
            "promo": ["none", "mid", "high"],
            "region": ["east", "west", "east"],
        }
    )
    vector = encode_path(new_data, variables)
    assert len(vector) == len(variables) == 9
    frame = decode_path(vector, variables, new_data=new_data)
    assert len(frame) == horizon
    assert list(frame["price"]) == pytest.approx([6.0, 7.5, 9.0])
    assert [int(value) for value in frame["units"]] == [1, 2, 4]
    assert list(frame["promo"]) == ["none", "mid", "high"]
    assert list(frame["region"]) == ["east", "west", "east"]
    assert encode_path(frame, variables) == pytest.approx(vector)

    baseline = {"price": 5.0, "units": 0, "promo": "none", "region": "north", "sku": "A"}
    assigned = pd.DataFrame(
        {
            "price": [5.5, 8.0, 10.0],
            "units": [0, 3, 6],
            "promo": ["high", "none", "mid"],
        }
    )
    assignment = encode_path(assigned, variables)
    from_baseline = decode_path(assignment, variables, baseline=baseline)
    assert len(from_baseline) == horizon
    assert list(from_baseline["region"]) == ["north", "north", "north"]
    assert list(from_baseline["sku"]) == ["A", "A", "A"]
    assert list(from_baseline["price"]) == pytest.approx([5.5, 8.0, 10.0])
    assert [int(value) for value in from_baseline["units"]] == [0, 3, 6]
    assert list(from_baseline["promo"]) == ["high", "none", "mid"]
    assert encode_path(from_baseline, variables) == pytest.approx(assignment)


def test_horizon_one_matches_scalar_parse():
    """horizon=1 keeps today's names, kinds, and bounds for every scalar form."""
    spec = {
        "price": (5.0, 10.0),
        "units": (1, 8, "integer"),
        "promo": ["none", "mid", "high"],
        "discount": {"type": "continuous", "low": 0.0, "high": 0.4},
    }
    scalar = parse_decision_vars(spec)
    expanded = expand_path_vars(spec, horizon=1)
    assert len(expanded) == len(scalar) == 4
    for got, expected in zip(expanded, scalar):
        assert got.name == expected.name
        assert got.kind == expected.kind
        assert got.low == expected.low
        assert got.high == expected.high
        assert got.levels == expected.levels

    assert "expand_path_vars" not in py_optimize.__all__
    assert "encode_path" not in py_optimize.__all__
    assert "decode_path" not in py_optimize.__all__
