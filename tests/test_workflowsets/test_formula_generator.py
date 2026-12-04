"""
Tests for formula combination generator.

Tests cover:
- Combination mode (all subsets of predictors)
- Positional mode (Cartesian product of position lists)
- Interaction term generation
- Polynomial term generation
- Input validation and error handling
"""

import pytest
from py_workflowsets import generate_formula_combinations, leave_out_formula_vars

# ============================================================================
# Combination Mode Tests (8 tests)
# ============================================================================


def test_combination_basic():
    """Test basic combination mode with simple predictors."""
    formulas = generate_formula_combinations(outcome="y", predictors=["x1", "x2"])

    assert "y ~ x1" in formulas
    assert "y ~ x2" in formulas
    assert "y ~ x1 + x2" in formulas
    assert len(formulas) == 3  # C(2,1) + C(2,2) = 2 + 1


def test_combination_max_predictors():
    """Test combination mode with max_predictors constraint."""
    formulas = generate_formula_combinations(
        outcome="sales", predictors=["price", "promotion", "temperature"], max_predictors=2
    )

    # Should have all 1-predictor and 2-predictor combinations
    assert "sales ~ price" in formulas
    assert "sales ~ promotion" in formulas
    assert "sales ~ temperature" in formulas
    assert "sales ~ price + promotion" in formulas
    assert "sales ~ price + temperature" in formulas
    assert "sales ~ promotion + temperature" in formulas

    # Should NOT have 3-predictor combination
    assert "sales ~ price + promotion + temperature" not in formulas

    assert len(formulas) == 6  # C(3,1) + C(3,2) = 3 + 3


def test_combination_min_predictors():
    """Test combination mode with min_predictors constraint."""
    formulas = generate_formula_combinations(
        outcome="y", predictors=["x1", "x2", "x3"], min_predictors=2
    )

    # Should NOT have 1-predictor formulas
    assert "y ~ x1" not in formulas
    assert "y ~ x2" not in formulas
    assert "y ~ x3" not in formulas

    # Should have 2-predictor and 3-predictor formulas
    assert "y ~ x1 + x2" in formulas
    assert "y ~ x1 + x2 + x3" in formulas

    assert len(formulas) == 4  # C(3,2) + C(3,3) = 3 + 1


def test_combination_min_max_predictors():
    """Test combination mode with both min and max constraints."""
    formulas = generate_formula_combinations(
        outcome="target", predictors=["a", "b", "c", "d"], min_predictors=2, max_predictors=3
    )

    # Should have only 2-predictor and 3-predictor combinations
    # C(4,2) + C(4,3) = 6 + 4 = 10
    assert len(formulas) == 10

    # Check no 1-predictor formulas
    assert "target ~ a" not in formulas

    # Check no 4-predictor formula
    assert "target ~ a + b + c + d" not in formulas


def test_combination_single_predictor():
    """Test combination mode with single predictor."""
    formulas = generate_formula_combinations(outcome="y", predictors=["x1"])

    assert formulas == ["y ~ x1"]


def test_combination_complexity_sorting():
    """Test that formulas are sorted by complexity (number of terms)."""
    formulas = generate_formula_combinations(
        outcome="y", predictors=["x1", "x2", "x3"], max_predictors=3
    )

    # Extract term counts (number of predictors in each formula)
    term_counts = []
    for formula in formulas:
        rhs = formula.split("~")[1].strip()
        term_count = rhs.count("+") + 1
        term_counts.append(term_count)

    # Check that term counts are non-decreasing (sorted by complexity)
    assert term_counts == sorted(term_counts)


def test_combination_with_interactions_basic():
    """Test combination mode with basic interactions."""
    formulas = generate_formula_combinations(
        outcome="y", predictors=["x1", "x2"], include_interactions=True
    )

    # Should have base formulas
    assert "y ~ x1" in formulas
    assert "y ~ x2" in formulas
    assert "y ~ x1 + x2" in formulas

    # Should have interaction variant for 2-predictor formula
    assert "y ~ x1 + x2 + I(x1*x2)" in formulas

    # 1-predictor formulas (no interactions): 2
    # 2-predictor formula (base + interaction): 2
    assert len(formulas) == 4


def test_leave_out_formula_vars_alias():
    """Test that leave_out_formula_vars is an alias for combination mode."""
    formulas1 = generate_formula_combinations(
        outcome="y", predictors=["x1", "x2", "x3"], max_predictors=2
    )

    formulas2 = leave_out_formula_vars(outcome="y", predictors=["x1", "x2", "x3"], max_predictors=2)

    assert formulas1 == formulas2


# ============================================================================
# Positional Mode Tests (12 tests)
# ============================================================================


def test_positional_basic():
    """Test basic positional mode with simple positions."""
    formulas = generate_formula_combinations(outcome="y", predictor_positions={1: ["x1", "x2"]})

    assert "y ~ x1" in formulas
    assert "y ~ x2" in formulas
    assert len(formulas) == 2


def test_positional_two_positions():
    """Test positional mode with two positions."""
    formulas = generate_formula_combinations(
        outcome="sales", predictor_positions={1: ["price", "cost"], 2: ["promotion", "discount"]}
    )

    # Position 1 only: 2 formulas
    assert "sales ~ price" in formulas
    assert "sales ~ cost" in formulas

    # Positions 1 + 2: 2 × 2 = 4 formulas
    assert "sales ~ price + promotion" in formulas
    assert "sales ~ price + discount" in formulas
    assert "sales ~ cost + promotion" in formulas
    assert "sales ~ cost + discount" in formulas

    assert len(formulas) == 6  # 2 + 4


def test_positional_three_positions():
    """Test positional mode with three positions (Cartesian product)."""
    formulas = generate_formula_combinations(
        outcome="y", predictor_positions={1: ["a", "b"], 2: ["c", "d"], 3: ["e", "f"]}
    )

    # Position 1: 2
    # Positions 1+2: 4
    # Positions 1+2+3: 8
    # Total: 2 + 4 + 8 = 14
    assert len(formulas) == 14

    # Check a few specific combinations
    assert "y ~ a" in formulas
    assert "y ~ a + c" in formulas
    assert "y ~ a + c + e" in formulas
    assert "y ~ b + d + f" in formulas


def test_positional_max_positions():
    """Test positional mode with max_positions constraint."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictor_positions={1: ["x1", "x2"], 2: ["x3", "x4"], 3: ["x5", "x6"]},
        max_positions=2,
    )

    # Should only use positions 1 and 1+2
    # Position 1: 2
    # Positions 1+2: 4
    # Total: 6
    assert len(formulas) == 6

    # Check that position 3 is NOT included
    assert "y ~ x1 + x3 + x5" not in formulas

    # But positions 1 and 2 are included
    assert "y ~ x1 + x3" in formulas


def test_positional_sequential_mode():
    """Test that sequential mode builds positions cumulatively."""
    formulas = generate_formula_combinations(
        outcome="y", predictor_positions={1: ["a"], 2: ["b"], 3: ["c"]}, position_mode="sequential"
    )

    # Sequential: 1, 1+2, 1+2+3
    assert "y ~ a" in formulas
    assert "y ~ a + b" in formulas
    assert "y ~ a + b + c" in formulas
    assert len(formulas) == 3


def test_positional_cumulative_mode_alias():
    """Test that cumulative mode is alias for sequential."""
    formulas1 = generate_formula_combinations(
        outcome="y", predictor_positions={1: ["x1"], 2: ["x2"]}, position_mode="sequential"
    )

    formulas2 = generate_formula_combinations(
        outcome="y", predictor_positions={1: ["x1"], 2: ["x2"]}, position_mode="cumulative"
    )

    assert formulas1 == formulas2


def test_positional_deduplication_enabled():
    """Test that deduplication removes duplicate variable formulas."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictor_positions={1: ["x1", "x2"], 2: ["x1", "x3"]},  # 'x1' appears in both positions
        deduplicate=True,
    )

    # Should NOT have 'y ~ x1 + x1' (invalid)
    assert "y ~ x1 + x1" not in formulas

    # Should have valid combinations
    assert "y ~ x1" in formulas
    assert "y ~ x1 + x3" in formulas
    assert "y ~ x2 + x1" in formulas
    assert "y ~ x2 + x3" in formulas


def test_positional_deduplication_disabled():
    """Test that deduplication can be disabled."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictor_positions={1: ["x1"], 2: ["x1"]},  # Same variable in both positions
        deduplicate=False,
    )

    # With deduplicate=False, should include 'y ~ x1 + x1'
    assert "y ~ x1" in formulas
    assert "y ~ x1 + x1" in formulas


def test_positional_uneven_position_sizes():
    """Test positional mode with different numbers of variables per position."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictor_positions={
            1: ["a", "b", "c"],  # 3 variables
            2: ["d", "e"],  # 2 variables
            3: ["f"],  # 1 variable
        },
    )

    # Position 1: 3
    # Positions 1+2: 3 × 2 = 6
    # Positions 1+2+3: 3 × 2 × 1 = 6
    # Total: 3 + 6 + 6 = 15
    assert len(formulas) == 15


def test_positional_single_variable_per_position():
    """Test positional mode with single variable per position."""
    formulas = generate_formula_combinations(
        outcome="target", predictor_positions={1: ["feature1"], 2: ["feature2"], 3: ["feature3"]}
    )

    # Should reduce to simple additive formulas
    assert "target ~ feature1" in formulas
    assert "target ~ feature1 + feature2" in formulas
    assert "target ~ feature1 + feature2 + feature3" in formulas
    assert len(formulas) == 3


def test_positional_large_cartesian_product():
    """Test that positional mode correctly handles larger Cartesian products."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictor_positions={1: ["a", "b", "c"], 2: ["d", "e", "f"], 3: ["g", "h"]},
        max_positions=2,  # Limit to prevent huge formula set
    )

    # Position 1: 3
    # Positions 1+2: 3 × 3 = 9
    # Total: 3 + 9 = 12
    assert len(formulas) == 12


def test_positional_with_interactions():
    """Test positional mode with interaction terms."""
    formulas = generate_formula_combinations(
        outcome="y", predictor_positions={1: ["a", "b"], 2: ["c", "d"]}, include_interactions=True
    )

    # Position 1 (no interactions for 1 predictor): 2
    # Positions 1+2 base: 4
    # Positions 1+2 with interactions: 4
    # Total: 2 + 4 + 4 = 10
    assert len(formulas) == 10

    # Check interaction variant exists
    assert "y ~ a + c + I(a*c)" in formulas
    assert "y ~ b + d + I(b*d)" in formulas


# ============================================================================
# Interaction Tests (5 tests)
# ============================================================================


def test_interactions_pairwise():
    """Test that interactions generate all pairwise combinations."""
    formulas = generate_formula_combinations(
        outcome="y", predictors=["x1", "x2", "x3"], min_predictors=3, include_interactions=True
    )

    # Should have base formula
    assert "y ~ x1 + x2 + x3" in formulas

    # Should have all 3 pairwise interactions
    interaction_formula = "y ~ x1 + x2 + x3 + I(x1*x2) + I(x1*x3) + I(x2*x3)"
    assert interaction_formula in formulas


def test_interactions_two_predictors():
    """Test interactions with exactly 2 predictors."""
    formulas = generate_formula_combinations(
        outcome="y", predictors=["a", "b"], min_predictors=2, include_interactions=True
    )

    assert "y ~ a + b" in formulas
    assert "y ~ a + b + I(a*b)" in formulas


def test_interactions_no_single_predictor():
    """Test that interactions are not generated for single predictor formulas."""
    formulas = generate_formula_combinations(
        outcome="y", predictors=["x1", "x2"], max_predictors=1, include_interactions=True
    )

    # Should have single-predictor formulas without interactions
    assert "y ~ x1" in formulas
    assert "y ~ x2" in formulas

    # Should NOT have any interaction terms (requires ≥2 predictors)
    for formula in formulas:
        assert "I(" not in formula


def test_interactions_combined_with_base():
    """Test that both base and interaction formulas are generated."""
    formulas = generate_formula_combinations(
        outcome="y", predictors=["x1", "x2"], include_interactions=True
    )

    # Should have BOTH base and interaction versions
    assert "y ~ x1 + x2" in formulas
    assert "y ~ x1 + x2 + I(x1*x2)" in formulas


def test_interactions_positional_deduplication():
    """Test interactions with positional mode and deduplication."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictor_positions={1: ["x1", "x2"], 2: ["x2", "x3"]},
        include_interactions=True,
        deduplicate=True,
    )

    # Should have interaction formula for valid combinations
    assert "y ~ x1 + x2 + I(x1*x2)" in formulas
    assert "y ~ x1 + x3 + I(x1*x3)" in formulas

    # Should NOT have 'y ~ x2 + x2' variants (deduplicated)
    invalid_formulas = [f for f in formulas if "x2 + x2" in f]
    assert len(invalid_formulas) == 0


# ============================================================================
# Polynomial Tests (5 tests)
# ============================================================================


def test_polynomials_basic():
    """Test basic polynomial term generation."""
    formulas = generate_formula_combinations(
        outcome="y", predictors=["x1", "x2"], include_polynomials=True, polynomial_degree=2
    )

    # Should have base formulas
    assert "y ~ x1" in formulas
    assert "y ~ x2" in formulas
    assert "y ~ x1 + x2" in formulas

    # Should have polynomial variants
    assert "y ~ x1 + I(x1**2)" in formulas
    assert "y ~ x2 + I(x2**2)" in formulas
    assert "y ~ x1 + x2 + I(x1**2) + I(x2**2)" in formulas


def test_polynomials_cubic():
    """Test cubic polynomial terms."""
    formulas = generate_formula_combinations(
        outcome="y", predictors=["x1"], include_polynomials=True, polynomial_degree=3
    )

    assert "y ~ x1 + I(x1**3)" in formulas


def test_polynomials_combined_with_interactions():
    """Test both polynomials and interactions together."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictors=["x1", "x2"],
        min_predictors=2,
        include_interactions=True,
        include_polynomials=True,
        polynomial_degree=2,
    )

    # Should have base formula
    assert "y ~ x1 + x2" in formulas

    # Should have interaction-only formula
    assert "y ~ x1 + x2 + I(x1*x2)" in formulas

    # Should have polynomial-only formula
    assert "y ~ x1 + x2 + I(x1**2) + I(x2**2)" in formulas

    # Should have BOTH interactions and polynomials
    full_formula = "y ~ x1 + x2 + I(x1*x2) + I(x1**2) + I(x2**2)"
    assert full_formula in formulas


def test_polynomials_positional_mode():
    """Test polynomials in positional mode."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictor_positions={1: ["a"], 2: ["b"]},
        include_polynomials=True,
        polynomial_degree=2,
    )

    # Should have polynomial variants for each position level
    assert "y ~ a + I(a**2)" in formulas
    assert "y ~ a + b + I(a**2) + I(b**2)" in formulas


def test_polynomials_degree_applied_to_all_vars():
    """Test that polynomial degree is applied to all variables."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictors=["x1", "x2", "x3"],
        min_predictors=3,
        include_polynomials=True,
        polynomial_degree=2,
    )

    poly_formula = "y ~ x1 + x2 + x3 + I(x1**2) + I(x2**2) + I(x3**2)"
    assert poly_formula in formulas


# ============================================================================
# Validation and Error Handling Tests (5 tests)
# ============================================================================


def test_error_both_predictors_and_positions():
    """Test error when both predictors and predictor_positions provided."""
    with pytest.raises(ValueError, match="Cannot specify both"):
        generate_formula_combinations(
            outcome="y", predictors=["x1", "x2"], predictor_positions={1: ["a", "b"]}
        )


def test_error_neither_predictors_nor_positions():
    """Test error when neither predictors nor predictor_positions provided."""
    with pytest.raises(ValueError, match="Must specify either"):
        generate_formula_combinations(outcome="y")


def test_error_non_consecutive_positions():
    """Test error when position keys are not consecutive."""
    with pytest.raises(ValueError, match="consecutive integers"):
        generate_formula_combinations(
            outcome="y", predictor_positions={1: ["x1"], 3: ["x3"]}  # Missing position 2
        )


def test_error_position_not_starting_at_one():
    """Test error when positions don't start at 1."""
    with pytest.raises(ValueError, match="consecutive integers"):
        generate_formula_combinations(outcome="y", predictor_positions={0: ["x1"], 1: ["x2"]})


def test_error_empty_position_list():
    """Test error when a position has empty variable list."""
    with pytest.raises(ValueError, match="empty variable list"):
        generate_formula_combinations(
            outcome="y", predictor_positions={1: ["x1"], 2: []}  # Empty list
        )


def test_error_invalid_position_mode():
    """Test error for invalid position_mode."""
    with pytest.raises(ValueError, match="position_mode must be"):
        generate_formula_combinations(
            outcome="y", predictor_positions={1: ["x1"]}, position_mode="invalid"
        )


def test_error_unsupported_interaction_depth():
    """Test error for unsupported interaction depth."""
    with pytest.raises(ValueError, match="Only interaction_depth=2"):
        generate_formula_combinations(
            outcome="y", predictors=["x1", "x2", "x3"], interaction_depth=3
        )


# ============================================================================
# Edge Cases and Special Scenarios (5 tests)
# ============================================================================


def test_empty_formula_list_returned():
    """Test that empty list is returned when constraints result in no formulas."""
    # This shouldn't actually happen with valid inputs, but test the edge case
    formulas = generate_formula_combinations(
        outcome="y", predictors=["x1"], min_predictors=2  # Impossible with 1 predictor
    )

    assert formulas == []


def test_complex_real_world_scenario():
    """Test realistic scenario with time series lags."""
    formulas = generate_formula_combinations(
        outcome="sales",
        predictor_positions={
            1: ["lag_1", "lag_2", "lag_3"],  # Short-term lags
            2: ["lag_7", "lag_14"],  # Weekly lags
            3: ["lag_30", "lag_60"],  # Monthly lags
        },
        max_positions=2,
        include_interactions=True,
    )

    # Position 1: 3
    # Positions 1+2 base: 6
    # Positions 1+2 interactions: 6
    # Total: 3 + 6 + 6 = 15
    assert len(formulas) == 15

    # Check specific combination
    assert "sales ~ lag_1 + lag_7 + I(lag_1*lag_7)" in formulas


def test_feature_group_exploration():
    """Test systematic feature group exploration."""
    formulas = generate_formula_combinations(
        outcome="target",
        predictor_positions={
            1: ["price", "cost", "margin"],  # Pricing features
            2: ["promotion", "discount", "coupon"],  # Promotion features
        },
        include_polynomials=True,
        polynomial_degree=2,
    )

    # Position 1: 3
    # Position 1 poly: 3
    # Positions 1+2 base: 9
    # Positions 1+2 poly: 9
    # Total: 3 + 3 + 9 + 9 = 24
    assert len(formulas) == 24


def test_all_features_enabled():
    """Test with all features enabled (interactions + polynomials + positions)."""
    formulas = generate_formula_combinations(
        outcome="y",
        predictor_positions={1: ["a", "b"], 2: ["c"]},
        include_interactions=True,
        include_polynomials=True,
        polynomial_degree=2,
    )

    # Should have various combinations
    assert "y ~ a" in formulas  # Base
    assert "y ~ a + I(a**2)" in formulas  # Polynomial
    assert "y ~ a + c" in formulas  # Base multi-position
    assert "y ~ a + c + I(a*c)" in formulas  # Interaction
    assert "y ~ a + c + I(a**2) + I(c**2)" in formulas  # Polynomial multi-position
    assert "y ~ a + c + I(a*c) + I(a**2) + I(c**2)" in formulas  # Full formula


def test_outcome_variable_names():
    """Test that various outcome variable names work correctly."""
    outcomes = ["y", "sales", "target", "conversion", "revenue"]

    for outcome in outcomes:
        formulas = generate_formula_combinations(outcome=outcome, predictors=["x1"])

        assert formulas[0].startswith(f"{outcome} ~")
