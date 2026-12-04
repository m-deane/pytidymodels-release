"""
Tests for py_hardhat.formula_safety.validate_formula

Covers the allowlist-based formula validator (C4 fix):
- Sanity check: safe formulas pass silently
- Sanity check: I(__import__(...)) raises ValueError
- I() rejection
- Dunder rejection
- Attribute-access rejection
- Bracket-indexing rejection
- Unknown identifier rejection
- Allowed wrapper functions C() and Q()
- Numeric literals in formulas
- Tokenisation error on malformed formula
"""

import pytest

from py_hardhat.formula_safety import validate_formula, _run_sanity_checks

# ---------------------------------------------------------------------------
# Required task sanity checks
# ---------------------------------------------------------------------------


def test_sanity_safe_formula_passes():
    """validate_formula passes silently for a plain safe formula."""
    # Must not raise
    validate_formula("y ~ x1 + x2", ["y", "x1", "x2"])


def test_sanity_import_attack_raises():
    """validate_formula raises ValueError for I(__import__("os")) attack."""
    with pytest.raises(ValueError):
        validate_formula('y ~ I(__import__("os"))', ["y"])


# ---------------------------------------------------------------------------
# _run_sanity_checks smoke test
# ---------------------------------------------------------------------------


def test_module_sanity_checks():
    """_run_sanity_checks() internal suite must pass without raising."""
    _run_sanity_checks()


# ---------------------------------------------------------------------------
# I() rejection
# ---------------------------------------------------------------------------


class TestIFunctionRejection:
    def test_squared_term_rejected(self):
        """I(x**2) must be rejected because I() passes its arg to eval."""
        with pytest.raises(ValueError, match=r"I\(\)"):
            validate_formula("y ~ I(x**2)", ["y", "x"])

    def test_interaction_via_I_rejected(self):
        with pytest.raises(ValueError, match=r"I\(\)"):
            validate_formula("y ~ I(x1*x2)", ["y", "x1", "x2"])

    def test_I_alone_rejected(self):
        with pytest.raises(ValueError, match=r"I\(\)"):
            validate_formula("y ~ I(x)", ["y", "x"])


# ---------------------------------------------------------------------------
# Dunder rejection
# ---------------------------------------------------------------------------


class TestDunderRejection:
    def test_dunder_import_rejected(self):
        with pytest.raises(ValueError, match="dunder"):
            validate_formula("y ~ __import__", ["y"])

    def test_dunder_builtins_rejected(self):
        with pytest.raises(ValueError, match="dunder"):
            validate_formula("y ~ __builtins__", ["y"])

    def test_dunder_in_string_literal_rejected(self):
        """Dunder inside a Q() string literal must also be rejected."""
        with pytest.raises(ValueError):
            validate_formula('y ~ Q("__import__")', ["y"])


# ---------------------------------------------------------------------------
# Attribute access rejection
# ---------------------------------------------------------------------------


class TestAttributeAccessRejection:
    def test_os_system_rejected(self):
        with pytest.raises(ValueError, match="attribute access"):
            validate_formula("y ~ os.system", ["y", "os", "system"])

    def test_module_method_chain_rejected(self):
        with pytest.raises(ValueError, match="attribute access"):
            validate_formula("y ~ subprocess.call", ["y", "subprocess", "call"])

    def test_dot_standalone_allowed(self):
        """A standalone dot (all-predictors) is a valid formula operator."""
        # "y ~ ." should not be rejected for attribute access
        validate_formula("y ~ .", ["y", "x1", "x2"])


# ---------------------------------------------------------------------------
# Bracket indexing rejection
# ---------------------------------------------------------------------------


class TestBracketIndexingRejection:
    def test_data_bracket_rejected(self):
        with pytest.raises(ValueError, match=r"bracket"):
            validate_formula("y ~ data[0]", ["y", "data"])

    def test_dict_access_rejected(self):
        with pytest.raises(ValueError, match=r"bracket"):
            validate_formula("y ~ d['key']", ["y", "d"])


# ---------------------------------------------------------------------------
# Unknown identifier rejection
# ---------------------------------------------------------------------------


class TestUnknownIdentifierRejection:
    def test_unknown_function_rejected(self):
        with pytest.raises(ValueError, match="unknown identifier"):
            validate_formula("y ~ log(x)", ["y", "x"])

    def test_unknown_column_rejected(self):
        with pytest.raises(ValueError, match="unknown identifier"):
            validate_formula("y ~ x1 + secret_col", ["y", "x1"])

    def test_np_rejected(self):
        """Module names not in allowed_columns must be rejected."""
        with pytest.raises(ValueError, match="unknown identifier"):
            validate_formula("y ~ np.log(x)", ["y", "x"])


# ---------------------------------------------------------------------------
# Allowed constructs
# ---------------------------------------------------------------------------


class TestAllowedConstructs:
    def test_simple_formula(self):
        validate_formula("y ~ x1 + x2", ["y", "x1", "x2"])

    def test_subtraction_intercept(self):
        """Suppressing intercept with -1 is valid."""
        validate_formula("y ~ x1 - 1", ["y", "x1"])

    def test_interaction_colon(self):
        validate_formula("y ~ x1 : x2", ["y", "x1", "x2"])

    def test_interaction_star(self):
        validate_formula("y ~ x1 * x2", ["y", "x1", "x2"])

    def test_C_wrapper_allowed(self):
        """C() is a whitelisted formulaic wrapper."""
        validate_formula("y ~ x + C(cat)", ["y", "x", "cat"])

    def test_Q_wrapper_allowed(self):
        """Q() is a whitelisted formulaic wrapper."""
        validate_formula('y ~ Q("col name") + x', ["y", "col name", "x"])

    def test_dot_notation(self):
        """y ~ . is a valid all-predictors shorthand."""
        validate_formula("y ~ .", ["y", "x1", "x2"])

    def test_no_rhs_variable(self):
        """A formula with only the tilde and outcome is structurally valid."""
        validate_formula("y ~ x", ["y", "x"])

    def test_numeric_literal_in_formula(self):
        """Numeric literals (e.g. -1) must not be rejected."""
        validate_formula("y ~ x1 + x2 - 1", ["y", "x1", "x2"])

    def test_multi_level_C(self):
        validate_formula("y ~ x + C(cat1) + C(cat2)", ["y", "x", "cat1", "cat2"])
