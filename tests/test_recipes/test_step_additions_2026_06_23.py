"""Tests for the 2026-06-23 recipe-step additions.

Covers the five items implemented from the recipe-steps review:
  #1 step_poly(preserve_sign=...)        — signed even-degree powers
  #4 step_impute_roll(statistic="mean")  — string-statistic shortcut
  #3 step_impute_locf(...)               — LOCF/NOCB imputation
  #2 step_cumcount_sign(...)             — consecutive same-sign run length
  #5 step_hampel(...)                    — rolling-MAD despiker
"""

import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

from py_recipes.recipe import Recipe


def _df(cols: dict) -> pd.DataFrame:
    df = pd.DataFrame(cols)
    df.attrs["_recipe_outcome"] = "y"
    return df


# --------------------------------------------------------------------------- #
# #1 step_poly preserve_sign
# --------------------------------------------------------------------------- #
class TestPolyPreserveSign:
    def _baked(self, preserve_sign, degree=2, include_interactions=False, cols=("x",)):
        data = _df(
            {"x": [-2.0, -1.0, 0.0, 1.0, 2.0], "z": [-1.0, 1.0, -1.0, 1.0, -1.0], "y": range(5)}
        )
        rec = Recipe("y ~ x + z").step_poly(
            list(cols),
            degree=degree,
            include_interactions=include_interactions,
            inplace=False,
            preserve_sign=preserve_sign,
        )
        return rec.prep(data).bake(data)

    def test_even_power_signed_when_on(self):
        out = self._baked(preserve_sign=True)
        col = [c for c in out.columns if c.endswith("pow_2")][0]
        assert list(out[col].values) == [-4.0, -1.0, 0.0, 1.0, 4.0]

    def test_even_power_raw_when_off(self):
        out = self._baked(preserve_sign=False)
        col = [c for c in out.columns if c.endswith("pow_2")][0]
        assert list(out[col].values) == [4.0, 1.0, 0.0, 1.0, 4.0]

    def test_odd_power_identical_either_way(self):
        # Odd powers already carry the sign -> preserve_sign must not change them
        on = self._baked(preserve_sign=True, degree=3)
        off = self._baked(preserve_sign=False, degree=3)
        col = [c for c in on.columns if c.endswith("pow_3")][0]
        np.testing.assert_array_equal(on[col].values, off[col].values)

    def test_default_is_off_backward_compatible(self):
        # Not passing preserve_sign must reproduce raw even powers exactly
        data = _df({"x": [-3.0, -1.0, 2.0], "y": range(3)})
        out = Recipe("y ~ x").step_poly(["x"], degree=2, inplace=False).prep(data).bake(data)
        col = [c for c in out.columns if c.endswith("pow_2")][0]
        assert list(out[col].values) == [9.0, 1.0, 4.0]

    def test_interaction_term_left_raw(self):
        # x*z cross term keeps the raw product even with preserve_sign on
        out = self._baked(preserve_sign=True, include_interactions=True, cols=("x", "z"))
        inter = [c for c in out.columns if c in ("x_z", "z_x")]
        assert inter, f"no interaction column found in {list(out.columns)}"
        x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        z = np.array([-1.0, 1.0, -1.0, 1.0, -1.0])
        np.testing.assert_array_equal(out[inter[0]].values, x * z)


# --------------------------------------------------------------------------- #
# #4 step_impute_roll string statistic (median default preserved)
# --------------------------------------------------------------------------- #
class TestImputeRollStatistic:
    def test_default_remains_median(self):
        from py_recipes.steps.impute import StepImputeRoll

        assert StepImputeRoll(columns=["a"]).statistic is np.nanmedian

    def test_string_mean_resolves(self):
        from py_recipes.steps.impute import StepImputeRoll

        assert StepImputeRoll(columns=["a"], statistic="mean").statistic is np.nanmean

    def test_string_mean_fills_gap(self):
        data = _df({"a": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0], "y": range(7)})
        out = (
            Recipe("y ~ a")
            .step_impute_roll(["a"], window=3, statistic="mean")
            .prep(data)
            .bake(data)
        )
        assert not out["a"].isna().any()

    def test_callable_still_honored(self):
        from py_recipes.steps.impute import StepImputeRoll

        assert StepImputeRoll(columns=["a"], statistic=np.nanmax).statistic is np.nanmax

    def test_center_default_true_uses_future_values_r_parity(self):
        # R recipes::step_impute_roll semantics: the window spans both sides
        # of the missing point. Documented as leaky-by-default; center=False
        # is the leak-safe opt-out (tested below).
        from py_recipes.steps.impute import StepImputeRoll

        data = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, np.nan, 100.0, 7.0, 8.0, 9.0, 10.0]})
        baked = StepImputeRoll(columns=["a"], window=5, statistic="mean").prep(data).bake(data)
        # window=5, half_window=2: centered window at idx 4 spans idx 2-3
        # (3.0, 4.0) and idx 5-6 (100.0, 7.0) -- i.e. it sees the future 100.0.
        assert baked["a"][4] == pytest.approx(np.mean([3.0, 4.0, 100.0, 7.0]))

    def test_center_false_is_leak_safe_trailing_window(self):
        from py_recipes.steps.impute import StepImputeRoll

        data = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, np.nan, 100.0, 7.0, 8.0, 9.0, 10.0]})
        baked = (
            StepImputeRoll(columns=["a"], window=5, statistic="mean", center=False)
            .prep(data)
            .bake(data)
        )
        # Trailing window at idx 4 only sees idx 0-3 -- never the future 100.0.
        assert baked["a"][4] == pytest.approx(np.mean([1.0, 2.0, 3.0, 4.0]))

    def test_center_false_reachable_via_recipe_method(self):
        data = _df({"a": [1.0, 2.0, 3.0, 4.0, np.nan, 100.0, 7.0], "y": range(7)})
        out = (
            Recipe("y ~ a")
            .step_impute_roll(["a"], window=5, statistic="mean", center=False)
            .prep(data)
            .bake(data)
        )
        assert out["a"][4] == pytest.approx(np.mean([1.0, 2.0, 3.0, 4.0]))

    def test_unknown_string_raises(self):
        from py_recipes.steps.impute import StepImputeRoll

        with pytest.raises(ValueError, match="statistic must be one of"):
            StepImputeRoll(columns=["a"], statistic="bogus")


# --------------------------------------------------------------------------- #
# #3 step_impute_locf
# --------------------------------------------------------------------------- #
class TestImputeLocf:
    def test_forward_locf(self):
        data = _df({"a": [1.0, np.nan, np.nan, 4.0, np.nan], "y": range(5)})
        out = Recipe("y ~ a").step_impute_locf(["a"]).prep(data).bake(data)
        assert list(out["a"].values) == [1.0, 1.0, 1.0, 4.0, 4.0]

    def test_leading_nan_stays_nan_forward(self):
        data = _df({"a": [np.nan, np.nan, 3.0, np.nan], "y": range(4)})
        out = Recipe("y ~ a").step_impute_locf(["a"]).prep(data).bake(data)
        assert pd.isna(out["a"].values[0]) and pd.isna(out["a"].values[1])
        assert out["a"].values[3] == 3.0

    def test_max_gap_caps_fill(self):
        data = _df({"a": [1.0, np.nan, np.nan, 4.0], "y": range(4)})
        out = Recipe("y ~ a").step_impute_locf(["a"], max_gap=1).prep(data).bake(data)
        assert out["a"].values[1] == 1.0 and pd.isna(out["a"].values[2])

    def test_backward_warns_leakage(self):
        # Asserted in a fresh subprocess: importing statsmodels (pulled in
        # elsewhere in the recipes suite via pytimetk) globally breaks in-process
        # warning capture, so a clean interpreter is the only reliable check.
        code = (
            "import warnings\n"
            "from py_recipes.recipe import Recipe\n"
            "with warnings.catch_warnings(record=True) as w:\n"
            "    warnings.simplefilter('always')\n"
            "    Recipe('y ~ a').step_impute_locf(['a'], direction='backward')\n"
            "assert any('leak' in str(x.message).lower() for x in w), 'no leak warning'\n"
            "print('WARNED_OK')\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert "WARNED_OK" in result.stdout, result.stderr

    def test_forward_no_warning(self):
        code = (
            "import warnings\n"
            "from py_recipes.recipe import Recipe\n"
            "with warnings.catch_warnings(record=True) as w:\n"
            "    warnings.simplefilter('always')\n"
            "    Recipe('y ~ a').step_impute_locf(['a'], direction='forward')\n"
            "assert not any('leak' in str(x.message).lower() for x in w), 'unexpected warning'\n"
            "print('NO_WARN_OK')\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert "NO_WARN_OK" in result.stdout, result.stderr

    def test_bad_direction_raises(self):
        from py_recipes.steps.impute import StepImputeLocf

        with pytest.raises(ValueError, match="direction must be one of"):
            StepImputeLocf(columns=["a"], direction="sideways")

    def test_group_by_resets_per_series(self):
        # group g2 starts with NaN -> forward fill must NOT carry g1's last value
        data = _df(
            {
                "g": ["a", "a", "b", "b"],
                "v": [1.0, np.nan, np.nan, 4.0],
                "y": range(4),
            }
        )
        out = Recipe("y ~ v").step_impute_locf(["v"], group_by="g").prep(data).bake(data)
        assert out["v"].values[1] == 1.0  # filled within group a
        assert pd.isna(out["v"].values[2])  # group b leading NaN, not carried from a


# --------------------------------------------------------------------------- #
# #2 step_cumcount_sign
# --------------------------------------------------------------------------- #
class TestCumcountSign:
    def test_basic_streaks(self):
        data = _df({"r": [1.0, 2.0, -1.0, -3.0, -2.0, 5.0], "y": range(6)})
        out = Recipe("y ~ r").step_cumcount_sign(["r"]).prep(data).bake(data)
        assert list(out["r_signrun"].values) == [1.0, 2.0, 1.0, 2.0, 3.0, 1.0]

    def test_start_at_zero(self):
        data = _df({"r": [1.0, 2.0, -1.0], "y": range(3)})
        out = Recipe("y ~ r").step_cumcount_sign(["r"], start_at=0).prep(data).bake(data)
        assert list(out["r_signrun"].values) == [0.0, 1.0, 0.0]

    def test_zero_own_sign_resets(self):
        data = _df({"r": [1.0, 0.0, 1.0], "y": range(3)})
        out = (
            Recipe("y ~ r")
            .step_cumcount_sign(["r"], zero_handling="own_sign")
            .prep(data)
            .bake(data)
        )
        # 0 is its own sign code -> streak breaks then restarts
        assert list(out["r_signrun"].values) == [1.0, 1.0, 1.0]

    def test_zero_carry(self):
        data = _df({"r": [1.0, 0.0, 2.0], "y": range(3)})
        out = Recipe("y ~ r").step_cumcount_sign(["r"], zero_handling="carry").prep(data).bake(data)
        # 0 inherits previous + sign -> run continues
        assert list(out["r_signrun"].values) == [1.0, 2.0, 3.0]

    def test_nan_skip_preserves_state(self):
        data = _df({"r": [1.0, np.nan, 2.0], "y": range(3)})
        out = Recipe("y ~ r").step_cumcount_sign(["r"], nan_handling="skip").prep(data).bake(data)
        vals = out["r_signrun"].values
        assert vals[0] == 1.0 and pd.isna(vals[1]) and vals[2] == 2.0

    def test_nan_reset(self):
        data = _df({"r": [1.0, np.nan, 2.0], "y": range(3)})
        out = Recipe("y ~ r").step_cumcount_sign(["r"], nan_handling="reset").prep(data).bake(data)
        assert out["r_signrun"].values[2] == 1.0

    def test_nan_skip_with_zero_carry(self):
        # Regression: zero_handling='carry' used to funnel real NaNs through
        # the same replace/ffill/fillna chain as carried zeros, so a genuine
        # NaN row silently got a fabricated carried sign instead of emitting
        # NaN under nan_handling='skip'.
        data = _df({"r": [1.0, -1.0, np.nan, -1.0, -1.0], "y": range(5)})
        out = (
            Recipe("y ~ r")
            .step_cumcount_sign(["r"], zero_handling="carry", nan_handling="skip")
            .prep(data)
            .bake(data)
        )
        vals = out["r_signrun"].values
        assert vals[0] == 1.0 and vals[1] == 1.0
        assert pd.isna(vals[2])
        assert vals[3] == 2.0 and vals[4] == 3.0

    def test_nan_reset_with_zero_carry(self):
        # Regression companion: same fabricated-sign bug meant the streak kept
        # climbing through a NaN instead of resetting under nan_handling='reset'.
        data = _df({"r": [1.0, -1.0, np.nan, -1.0, -1.0], "y": range(5)})
        out = (
            Recipe("y ~ r")
            .step_cumcount_sign(["r"], zero_handling="carry", nan_handling="reset")
            .prep(data)
            .bake(data)
        )
        vals = out["r_signrun"].values
        assert pd.isna(vals[2])
        assert vals[3] == 1.0 and vals[4] == 2.0

    def test_leading_nan_with_zero_carry_not_fabricated(self):
        # A leading NaN must stay NaN under zero_handling='carry', not get
        # filled to a fabricated zero-sign by the carry's fillna(0).
        data = _df({"r": [np.nan, 1.0, -1.0], "y": range(3)})
        out = (
            Recipe("y ~ r")
            .step_cumcount_sign(["r"], zero_handling="carry", nan_handling="skip")
            .prep(data)
            .bake(data)
        )
        vals = out["r_signrun"].values
        assert pd.isna(vals[0])
        assert vals[1] == 1.0 and vals[2] == 1.0

    def test_group_by_resets(self):
        data = _df(
            {
                "g": ["a", "a", "b", "b"],
                "r": [1.0, 2.0, 3.0, 4.0],
                "y": range(4),
            }
        )
        out = Recipe("y ~ r").step_cumcount_sign(["r"], group_by="g").prep(data).bake(data)
        assert list(out["r_signrun"].values) == [1.0, 2.0, 1.0, 2.0]

    def test_causal_future_independent(self):
        # changing a later value must not change an earlier streak count
        base = _df({"r": [1.0, 2.0, 3.0, -1.0], "y": range(4)})
        changed = _df({"r": [1.0, 2.0, 3.0, 9.0], "y": range(4)})
        a = Recipe("y ~ r").step_cumcount_sign(["r"]).prep(base).bake(base)["r_signrun"]
        b = Recipe("y ~ r").step_cumcount_sign(["r"]).prep(changed).bake(changed)["r_signrun"]
        np.testing.assert_array_equal(a.values[:3], b.values[:3])

    def test_bad_zero_handling_raises(self):
        from py_recipes.steps.cumcount_sign import StepCumcountSign

        with pytest.raises(ValueError, match="zero_handling"):
            StepCumcountSign(columns=["r"], zero_handling="nope")


# --------------------------------------------------------------------------- #
# #5 step_hampel
# --------------------------------------------------------------------------- #
class TestHampel:
    def _series(self):
        return _df({"v": [10.0, 10.1, 9.9, 10.2, 50.0, 10.1, 9.8, 10.0, 10.2, 9.9], "y": range(10)})

    def test_flag_marks_spike(self):
        data = self._series()
        out = Recipe("y ~ v").step_hampel(["v"], window=5, strategy="flag").prep(data).bake(data)
        flagged = np.where(out["v_hampel_outlier"].values == 1)[0]
        assert 4 in flagged

    def test_flag_keeps_original_values(self):
        data = self._series()
        out = Recipe("y ~ v").step_hampel(["v"], window=5, strategy="flag").prep(data).bake(data)
        assert out["v"].values[4] == 50.0  # 'flag' does not modify the source

    def test_impute_replaces_spike(self):
        data = self._series()
        out = Recipe("y ~ v").step_hampel(["v"], window=5, strategy="impute").prep(data).bake(data)
        assert out["v"].values[4] != 50.0
        assert 9.0 < out["v"].values[4] < 11.0

    def test_cap_clips_spike(self):
        data = self._series()
        out = Recipe("y ~ v").step_hampel(["v"], window=5, strategy="cap").prep(data).bake(data)
        assert out["v"].values[4] < 50.0

    def test_trailing_window_is_leak_safe(self):
        # center=False: a future value must not change an earlier row's flag
        a = self._series()
        b = self._series()
        b.loc[8, "v"] = 999.0  # perturb a late point
        oa = (
            Recipe("y ~ v")
            .step_hampel(["v"], window=5, strategy="flag", center=False)
            .prep(a)
            .bake(a)
        )
        ob = (
            Recipe("y ~ v")
            .step_hampel(["v"], window=5, strategy="flag", center=False)
            .prep(b)
            .bake(b)
        )
        # rows strictly before the perturbed point's trailing-window reach are unchanged
        np.testing.assert_array_equal(
            oa["v_hampel_outlier"].values[:5], ob["v_hampel_outlier"].values[:5]
        )

    def test_bad_strategy_raises(self):
        from py_recipes.steps.hampel import StepHampel

        with pytest.raises(ValueError, match="strategy must be one of"):
            StepHampel(columns=["v"], strategy="zap")

    def test_window_too_small_raises(self):
        from py_recipes.steps.hampel import StepHampel

        with pytest.raises(ValueError, match="window must be at least 3"):
            StepHampel(columns=["v"], window=2)

    def test_group_by_independent_series(self):
        data = _df(
            {
                "g": ["a"] * 6 + ["b"] * 6,
                "v": [10, 10, 10, 50, 10, 10, 20, 20, 20, 20, 20, 20.0],
                "y": range(12),
            }
        )
        out = (
            Recipe("y ~ v")
            .step_hampel(["v"], window=3, strategy="flag", group_by="g")
            .prep(data)
            .bake(data)
        )
        # group b is constant -> no flags; group a spike at index 3
        b_flags = out.loc[out["g"] == "b", "v_hampel_outlier"].sum()
        assert b_flags == 0
