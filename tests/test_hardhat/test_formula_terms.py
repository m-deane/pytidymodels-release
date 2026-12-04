"""Quote column names that formulaic cannot read as a bare identifier.

``formula_term`` is the single helper used when ``y ~ .`` is expanded (mold and
``ModelSpec.fit``) and when a workflow rebuilds a formula from baked columns.
An unquoted ``a.b`` is an attribute lookup; an unquoted ``col-a`` is subtraction.
``Q("...")`` is formulaic's quoting call.

``forge._validate_columns`` on the no-``model_spec`` fallback must unwrap that
``Q("...")`` / ``Q('...')`` form so it requires the raw column, not a column
named ``Q('a.b')``. Without the unwrap, predict raised
``Required base columns missing from new_data: {"Q('a.b')"}``.
"""

import copy

import numpy as np
import pandas as pd
import pytest

from py_hardhat import Blueprint, mold
from py_hardhat._formula_terms import formula_rhs, formula_term
from py_hardhat.forge import _validate_columns


def _strip_model_spec(blueprint):
    bp = copy.copy(blueprint)
    object.__setattr__(bp, "model_spec", None)
    return bp


def _fallback_blueprint(*predictor_roles: str) -> Blueprint:
    return Blueprint(
        formula="y ~ x",
        roles={"outcome": ("y",), "predictor": ("Intercept",) + predictor_roles},
        factor_levels={},
        column_order=predictor_roles,
        ptypes={},
        intercept=True,
        model_spec=None,
    )


@pytest.mark.parametrize(
    "name, expected",
    [
        ("x1", "x1"),
        ("_ok", "_ok"),
        ("Class", "Class"),
        ("class", 'Q("class")'),
        ("lambda", 'Q("lambda")'),
        ("for", 'Q("for")'),
        ("a.b", 'Q("a.b")'),
        ("col-a", 'Q("col-a")'),
        ("col name", 'Q("col name")'),
        ("1x", 'Q("1x")'),
        ("", 'Q("")'),
        ('a"b', r'Q("a\"b")'),
        ("a\\b", r'Q("a\\b")'),
    ],
)
def test_formula_term_quotes_only_names_formulaic_cannot_read_bare(name, expected):
    assert formula_term(name) == expected


def test_formula_rhs_quotes_each_term_and_joins_with_plus():
    assert formula_rhs(["x1", "class", "a.b"]) == 'x1 + Q("class") + Q("a.b")'
    assert formula_rhs([]) == ""


def test_mold_dot_expansion_with_datetime_quotes_dotted_and_keyword_names():
    df = pd.DataFrame(
        {
            "y": np.arange(4, dtype=float),
            "class": [0.1, 0.2, 0.3, 0.4],
            "a.b": [1.0, 2.0, 3.0, 4.0],
            "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]),
        }
    )
    molded = mold("y ~ .", df)
    assert 'Q("class")' in molded.blueprint.formula
    assert 'Q("a.b")' in molded.blueprint.formula
    assert "date" not in molded.blueprint.formula
    pred_cols = list(molded.predictors.columns)
    assert any("class" in c for c in pred_cols)
    assert any("a.b" in c for c in pred_cols)


@pytest.mark.parametrize("role", ['Q("a.b")', "Q('a.b')", 'Q("col name")', "Q('col name')"])
def test_fallback_quoted_term_requires_the_raw_column(role):
    raw = "a.b" if "a.b" in role else "col name"
    bp = _fallback_blueprint(role)
    _validate_columns(pd.DataFrame({raw: [1.0]}), bp)
    with pytest.raises(ValueError, match=raw.replace(".", r"\.")) as exc:
        _validate_columns(pd.DataFrame({"other": [1.0]}), bp)
    assert "Q(" not in str(exc.value)


def test_fallback_after_quoted_dot_expansion_accepts_the_raw_columns():
    df = pd.DataFrame(
        {
            "y": np.arange(4, dtype=float),
            "a.b": [0.1, 0.2, 0.3, 0.4],
            "class": [1.0, 2.0, 3.0, 4.0],
            "date": pd.to_datetime(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04"]),
        }
    )
    bp = _strip_model_spec(mold("y ~ .", df).blueprint)
    _validate_columns(pd.DataFrame({"a.b": [0.5], "class": [5.0]}), bp)
    with pytest.raises(ValueError, match=r"a\.b") as exc:
        _validate_columns(pd.DataFrame({"class": [5.0]}), bp)
    assert "Q(" not in str(exc.value)
