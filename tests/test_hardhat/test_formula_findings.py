"""check_formula: structured, non-raising twin of validate_formula."""

import pytest

from py_hardhat.formula_safety import check_formula, validate_formula

COLS = ["y", "price", "promo", "region", "col name"]

CORPUS = [
    "y ~ price + promo",
    "y ~ .",
    "y ~ price * promo",
    "y ~ price - 1",
    "y ~ C(region) + price",
    'y ~ Q("col name") + price',
    "y ~ pricee",
    "y ~ price + unknown",
    "y ~ I(price**2)",
    'y ~ I(__import__("os").system("x"))',
    "y ~ os.path",
    "y ~ price[0]",
    "y ~ price / promo",
    "y ~ (price + promo",
    'y ~ Q("missing col")',
    "y ~ __class__",
    "y ~ price + 3",
]


@pytest.mark.parametrize("formula", CORPUS)
def test_agrees_with_validate_formula(formula):
    """check_formula returns no findings exactly when validate_formula passes."""
    try:
        validate_formula(formula, COLS)
        passes = True
    except ValueError:
        passes = False
    assert (check_formula(formula, COLS) == []) is passes


def test_suggests_nearest_column():
    findings = check_formula("y ~ pricee + promo", COLS)
    assert [f.code for f in findings] == ["unknown_identifier"]
    assert findings[0].token == "pricee"
    assert findings[0].suggestion == "price"


def test_collects_all_problems_not_just_first():
    findings = check_formula("y ~ I(price) + nope + price[0]", COLS)
    codes = [f.code for f in findings]
    assert "eval_gateway" in codes
    assert "unknown_identifier" in codes
    assert "bracket_indexing" in codes


def test_no_suggestion_when_nothing_close():
    findings = check_formula("y ~ zzzzzz", COLS)
    assert findings[0].code == "unknown_identifier"
    assert findings[0].suggestion is None


def test_unbalanced_parentheses_reported_not_raised():
    findings = check_formula("y ~ (price + promo", COLS)
    assert [f.code for f in findings] == ["unparseable"]


def test_dunder_reported():
    findings = check_formula("y ~ __class__", COLS)
    assert findings and findings[0].code == "dunder"
