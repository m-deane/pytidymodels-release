"""GAP-07: generic recipe-step dispatch for catalog steps without an explicit
branch in the workflow_executor dispatcher.

The dashboard offered ~19 recipe steps the explicit if/elif chain did not handle.
After the GAP-03 fix those failed *visibly* (no silent drop), but several of them
genuinely exist as Recipe methods. The generic fallback dispatches those, while a
truly-absent method still raises a clear config error.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

# Make the dashboard backend importable.
_BACKEND = Path(__file__).resolve().parents[1] / "backend"
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from services.workflow_executor import _generic_recipe_step  # noqa: E402

from py_recipes import recipe  # noqa: E402


@pytest.fixture
def base_recipe():
    df = pd.DataFrame({
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        "x1": [0.1, 0.3, 0.2, 0.5, 0.4, 0.6, 0.5, 0.7],
        "x2": [1.0, 0.8, 1.2, 0.9, 1.1, 1.3, 1.0, 1.4],
    })
    return recipe("y ~ x1 + x2", df)


class TestGenericDispatch:
    @pytest.mark.parametrize("step_type", ["step_scaled_pca", "step_fpca"])
    def test_dispatches_existing_method(self, base_recipe, step_type):
        """A catalog step that exists as a Recipe method dispatches generically."""
        result = _generic_recipe_step(base_recipe, step_type, {}, "y")
        # Returns an updated Recipe (a step was added), not None / not the same length.
        assert result is not None
        assert hasattr(result, "steps")

    def test_forwards_only_matching_params(self, base_recipe):
        """Only params matching the method signature are forwarded (no TypeError
        from unexpected kwargs)."""
        # step_scaled_pca accepts num_comp; pass it plus a bogus param that must be dropped.
        result = _generic_recipe_step(
            base_recipe,
            "step_scaled_pca",
            {"num_comp": 1, "totally_unknown_param": 999},
            "y",
        )
        assert result is not None

    def test_absent_method_raises_attributeerror(self, base_recipe):
        """A genuinely-unknown step raises AttributeError so the caller surfaces a
        clear config error (never silently dropped)."""
        with pytest.raises(AttributeError, match="no method 'step_does_not_exist'"):
            _generic_recipe_step(base_recipe, "step_does_not_exist", {}, "y")

    def test_ta_lib_indicator_without_method_raises(self, base_recipe):
        """TA-Lib steps the frontend offers but py-recipes lacks still fail (visible)."""
        with pytest.raises(AttributeError):
            _generic_recipe_step(base_recipe, "step_rsi", {}, "y")

    def test_outcome_injected_when_accepted(self, base_recipe):
        """When the method signature accepts `outcome`, it is injected."""
        # step_select_powershap accepts outcome; should not raise for missing outcome.
        result = _generic_recipe_step(base_recipe, "step_select_powershap", {}, "y")
        assert result is not None
