"""Regression tests for the dashboard executor's TS-CV option forwarding
(review 2026-06-23).

Two silent-no-op defects were found where the dashboard catalog advertised
time_series_cv-style CV windowing for a selection step but the executor failed to
make it effective:

  HIGH  — step_select_genetic_algorithm has a DEDICATED executor branch (it does
          not fall through to the generic signature-introspecting dispatcher), and
          that branch read named keys only, never forwarding _ts_cv_window_kwargs.
          The windowing controls rendered in the UI but did nothing.

  MEDIUM — step_select_fold_aware_importance's executor branch defaulted
          guard='holdout' while the catalog + Python step default 'inner_cv'.
          The windowing params are only consumed on the inner_cv path, so the
          advertised options were inert whenever the user accepted the displayed
          default.

These tests build the recipe through the REAL executor (_create_recipe) and
inspect the constructed step's fields. They FAIL on the pre-fix executor.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_recipes import Recipe  # noqa: E402

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _write_csv(tmp_path, n=120):
    np.random.seed(0)
    df = pd.DataFrame(
        {
            "x1": np.random.randn(n),
            "x2": np.random.rand(n) * 5,
            "x3": np.random.randn(n),
            "y": np.random.randn(n) + 3,
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _make_executor(tmp_path, config):
    path = _write_csv(tmp_path)
    return WorkflowExecutor(data_path=str(path), config=config, results_dir=tmp_path)


def _recipe_config(step_type, params=None):
    return {
        "name": "r1",
        "steps": [{"type": step_type, "params": params or {}, "columns": {}}],
    }


class TestGeneticForwardsWindowing:
    """HIGH: the genetic branch must forward cv_* windowing to the step."""

    def test_genetic_window_params_reach_step(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_select_genetic_algorithm",
                {"top_n": 2, "cv_initial": 30, "cv_assess": 10, "cv_window": "rolling"},
            )
        )
        step = recipe.steps[-1]
        # Pre-fix: these stayed at the step defaults (None / 'expanding').
        assert step.cv_initial == 30
        assert step.cv_assess == 10
        assert step.cv_window == "rolling"

    def test_genetic_without_window_uses_step_defaults(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config("step_select_genetic_algorithm", {"top_n": 2})
        )
        step = recipe.steps[-1]
        # No windowing requested -> step keeps its backward-compatible defaults.
        assert step.cv_initial is None
        assert step.cv_window == "expanding"


class TestFoldAwareGuardDefault:
    """MEDIUM: the executor's fold_aware guard default must match the catalog +
    Python step ('inner_cv'), so the advertised windowing is effective by default."""

    def test_default_guard_is_inner_cv(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config("step_select_fold_aware_importance", {"top_n": 2})
        )
        step = recipe.steps[-1]
        # Pre-fix the executor passed guard='holdout' here.
        assert step.guard == "inner_cv"

    def test_explicit_holdout_still_respected(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_select_fold_aware_importance", {"top_n": 2, "guard": "holdout"}
            )
        )
        step = recipe.steps[-1]
        assert step.guard == "holdout"

    def test_fold_aware_window_params_reach_step_on_default_guard(self, tmp_path):
        config = {"column_roles": {"target": "y"}}
        ex = _make_executor(tmp_path, config)
        recipe = ex._create_recipe(
            _recipe_config(
                "step_select_fold_aware_importance",
                {"top_n": 2, "cv_initial": 40, "cv_assess": 10},
            )
        )
        step = recipe.steps[-1]
        assert step.guard == "inner_cv"  # so the window params are actually consumed
        assert step.cv_initial == 40
        assert step.cv_assess == 10


# ===========================================================================
# EXTENSION 2026-06-24 — the other 6 CV-bearing selection steps
# ===========================================================================
#
# Same executor-construction approach as the genetic/fold_aware classes above,
# extended to every step that spreads ...TS_CV_PARAMS or ...TS_CV_WINDOW_PARAMS
# (or, for ts_stability, the bespoke inline window fields). For each we build
# the step through the REAL executor (_create_recipe) and assert every forwarded
# windowing value reaches the constructed step. These are DISCRIMINATING — each
# would FAIL if the executor branch dropped a param.
#
# Field-naming note (see CLAUDE.md): for shap/permutation/lofo/lasso/shaprfecv
# the framework `skip` attr is the recipe-step bake-skip BOOLEAN (default False);
# the WINDOW stride lives in `cv_skip`. So we assert step.cv_skip, never
# step.skip, for those. For ts_stability `skip` IS the window stride (its own
# bespoke schema) so we DO assert step.skip there.


def _build_step(tmp_path, step_type, params):
    """Construct one step through the real executor and return recipe.steps[-1]."""
    ex = _make_executor(tmp_path, {"column_roles": {"target": "y"}})
    recipe = ex._create_recipe(_recipe_config(step_type, params))
    return recipe.steps[-1]


class TestShapForwardsWindowing:
    """step_select_shap: FULL block — cv_type + cv_folds + cv_gap + windows."""

    def test_full_block_reaches_step(self, tmp_path):
        step = _build_step(
            tmp_path,
            "step_select_shap",
            {
                "top_n": 2,
                "cv_type": "blocked",
                "cv_folds": 4,
                "cv_initial": 40,
                "cv_assess": 10,
                "cv_skip": 5,
                "cv_slice_limit": 3,
                "cv_window": "rolling",
            },
        )
        assert step.cv_type == "blocked"
        assert step.cv_folds == 4
        assert step.cv_initial == 40
        assert step.cv_assess == 10
        assert step.cv_skip == 5  # window stride (NOT step.skip, the bake flag)
        assert step.cv_slice_limit == 3
        assert step.cv_window == "rolling"

    def test_blank_windows_keep_step_defaults(self, tmp_path):
        step = _build_step(tmp_path, "step_select_shap", {"top_n": 2})
        # _ts_cv_window_kwargs drops absent keys -> step's own defaults apply.
        assert step.cv_initial is None
        assert step.cv_assess is None
        assert step.cv_window == "expanding"
        assert step.cv_type == "timeseries"


class TestPermutationForwardsWindowing:
    """step_select_permutation: FULL block."""

    def test_full_block_reaches_step(self, tmp_path):
        step = _build_step(
            tmp_path,
            "step_select_permutation",
            {
                "top_n": 2,
                "n_repeats": 2,
                "cv_type": "timeseries",
                "cv_folds": 3,
                "cv_initial": 40,
                "cv_assess": 10,
                "cv_skip": 5,
                "cv_slice_limit": 3,
                "cv_window": "rolling",
            },
        )
        assert step.cv_type == "timeseries"
        assert step.cv_folds == 3
        assert step.cv_initial == 40
        assert step.cv_assess == 10
        assert step.cv_skip == 5
        assert step.cv_slice_limit == 3
        assert step.cv_window == "rolling"


class TestLofoForwardsWindowing:
    """step_select_lofo: FULL block (has cv_type/cv_folds)."""

    def test_full_block_reaches_step(self, tmp_path):
        step = _build_step(
            tmp_path,
            "step_select_lofo",
            {
                "top_n": 2,
                "cv_type": "blocked",
                "cv_folds": 4,
                "cv_initial": 50,
                "cv_assess": 10,
                "cv_skip": 5,
                "cv_slice_limit": 3,
                "cv_window": "rolling",
            },
        )
        assert step.cv_type == "blocked"
        assert step.cv_folds == 4
        assert step.cv_initial == 50
        assert step.cv_assess == 10
        assert step.cv_skip == 5
        assert step.cv_slice_limit == 3
        assert step.cv_window == "rolling"


class TestGeneticForwardsWindowingExtended:
    """step_select_genetic_algorithm: window subset — extend cv_skip/cv_slice_limit
    coverage beyond the existing TestGeneticForwardsWindowing class."""

    def test_full_window_subset_reaches_step(self, tmp_path):
        step = _build_step(
            tmp_path,
            "step_select_genetic_algorithm",
            {
                "top_n": 2,
                "cv_initial": 30,
                "cv_assess": 10,
                "cv_skip": 5,
                "cv_slice_limit": 2,
                "cv_window": "rolling",
            },
        )
        assert step.cv_initial == 30
        assert step.cv_assess == 10
        assert step.cv_skip == 5
        assert step.cv_slice_limit == 2
        assert step.cv_window == "rolling"


class TestShapRfecvForwardsWindowing:
    """step_select_shaprfecv: window subset via the GENERIC signature-introspecting
    dispatcher — there is NO dedicated executor branch. This proves the generic
    fallback forwards cv_* because they ARE in the step signature."""

    def test_window_subset_reaches_step_via_generic_dispatch(self, tmp_path):
        step = _build_step(
            tmp_path,
            "step_select_shaprfecv",
            {"cv": 3, "cv_initial": 40, "cv_assess": 10, "cv_skip": 5,
             "cv_slice_limit": 2, "cv_window": "rolling"},
        )
        assert step.cv == 3
        assert step.cv_initial == 40
        assert step.cv_assess == 10
        assert step.cv_skip == 5
        assert step.cv_slice_limit == 2
        assert step.cv_window == "rolling"


class TestFoldAwareForwardsWindowingExtended:
    """step_select_fold_aware_importance: window subset — extend the existing
    coverage with cv_skip/cv_slice_limit + n_splits on the default inner_cv guard."""

    def test_full_window_subset_reaches_step(self, tmp_path):
        step = _build_step(
            tmp_path,
            "step_select_fold_aware_importance",
            {
                "top_n": 2,
                "n_splits": 3,
                "cv_initial": 40,
                "cv_assess": 10,
                "cv_skip": 5,
                "cv_slice_limit": 2,
                "cv_window": "rolling",
            },
        )
        assert step.guard == "inner_cv"  # windowing only consumed on this path
        assert step.n_splits == 3
        assert step.cv_initial == 40
        assert step.cv_assess == 10
        assert step.cv_skip == 5
        assert step.cv_slice_limit == 2
        assert step.cv_window == "rolling"


class TestLassoForwardsWindowing:
    """step_select_lasso: window subset. alpha MUST be None so the LassoCV /
    resolve_cv_splitter path is reachable (a fixed alpha skips windowed CV)."""

    def test_window_subset_reaches_step_with_alpha_none(self, tmp_path):
        step = _build_step(
            tmp_path,
            "step_select_lasso",
            {"alpha": None, "cv": 3, "cv_initial": 40, "cv_assess": 10,
             "cv_skip": 5, "cv_slice_limit": 2, "cv_window": "rolling"},
        )
        assert step.alpha is None
        assert step.cv == 3
        assert step.cv_initial == 40
        assert step.cv_assess == 10
        assert step.cv_skip == 5
        assert step.cv_slice_limit == 2
        assert step.cv_window == "rolling"


class TestTsStabilityForwardsWindowing:
    """step_select_ts_stability: BESPOKE inline window field names (initial/assess/
    skip/slice_limit/cumulative + cv_folds), NOT cv_*-prefixed and NOT routed via
    _ts_cv_window_kwargs. Here `skip` IS the window stride."""

    def test_bespoke_window_fields_reach_step(self, tmp_path):
        step = _build_step(
            tmp_path,
            "step_select_ts_stability",
            {
                "top_n": 2,
                "cv_folds": 4,
                "initial": 60,
                "assess": 15,
                "skip": 5,
                "slice_limit": 2,
                "cumulative": False,
                "frequency_threshold": 0.6,
                "pool_mode": "pooled",
            },
        )
        assert step.cv_folds == 4
        assert step.initial == 60
        assert step.assess == 15
        assert step.skip == 5  # bespoke schema: skip IS the window stride here
        assert step.slice_limit == 2
        assert step.cumulative is False
        assert step.frequency_threshold == 0.6
        assert step.pool_mode == "pooled"
        # The executor injects a fold-aware base selector.
        assert hasattr(step, "base_step")
        assert step.base_step is not None


# ===========================================================================
# SPY-LEVEL forwarding proof — the windowing values are not just stored on the
# step object, they reach the splitter factory the step's prep() actually calls.
# ===========================================================================
#
# Each step's prep() builds its CV splitter through resolve_cv_splitter (source:
# py_recipes.utils.cv_utils.resolve_cv_splitter; two modules re-bind it at import
# time — filter_supervised + advanced_selection) or, for ts_stability, directly
# constructs WindowedTimeSeriesSplit. We monkeypatch the source + re-bindings
# with a recorder that captures the call kwargs then delegates to the real
# function, run a minimal prep(), and assert the captured
# cv_type/gap/initial/assess/skip(stride)/slice_limit/cumulative.

import py_recipes.utils.cv_utils as _cv_utils_mod  # noqa: E402
import py_recipes.steps.filter_supervised as _fs_mod  # noqa: E402
import py_recipes.steps.advanced_selection as _adv_mod  # noqa: E402
import py_recipes.utils.model_fitness as _mf_mod  # noqa: E402
import py_recipes.steps.ts_stability_selection as _ts_mod  # noqa: E402

_REAL_RESOLVE = _cv_utils_mod.resolve_cv_splitter
_REAL_WTSS = _ts_mod.WindowedTimeSeriesSplit


def _install_resolve_spy(monkeypatch):
    """Patch resolve_cv_splitter at its source AND both module re-bindings.

    Returns a list of dicts capturing each call's kwargs PLUS the concrete
    splitter object the factory returned (under key "_returned"). The recorder
    delegates to the real splitter factory so prep() still works.
    """
    calls = []

    def _recorder(*args, **kwargs):
        result = _REAL_RESOLVE(*args, **kwargs)
        rec = dict(kwargs)
        rec["_returned"] = result
        calls.append(rec)
        return result

    monkeypatch.setattr(_cv_utils_mod, "resolve_cv_splitter", _recorder)
    monkeypatch.setattr(_fs_mod, "resolve_cv_splitter", _recorder)
    monkeypatch.setattr(_adv_mod, "resolve_cv_splitter", _recorder)
    # model_fitness imports lazily from cv_utils, so the source patch covers it;
    # patch the name on the module too if it was already imported there.
    if hasattr(_mf_mod, "resolve_cv_splitter"):
        monkeypatch.setattr(_mf_mod, "resolve_cv_splitter", _recorder)
    return calls


def _prep_data(n=120):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.uniform(0, 5, size=n),
            "x3": rng.normal(size=n),
            "y": rng.normal(3, 1, size=n),
        }
    )
    df.attrs["_outcome"] = "y"
    return df


def _last_resolve_call(calls, step_name):
    """The most recent resolve_cv_splitter call recorded for a given step_name."""
    matching = [c for c in calls if c.get("step_name") == step_name]
    assert matching, f"resolve_cv_splitter was never called with step_name={step_name!r}"
    return matching[-1]


class TestResolveSplitterReceivesWindowing:
    """The windowing kwargs reach resolve_cv_splitter inside prep()."""

    def test_shap_prep_passes_windowing_to_resolver(self, tmp_path, monkeypatch):
        pytest.importorskip("shap")
        calls = _install_resolve_spy(monkeypatch)
        step = _build_step(
            tmp_path,
            "step_select_shap",
            {"top_n": 2, "cv_type": "blocked", "cv_folds": 3, "cv_gap": 2,
             "cv_initial": 40, "cv_assess": 10, "cv_skip": 5,
             "cv_slice_limit": 2, "cv_window": "rolling"},
        )
        data = _prep_data()
        Recipe("y ~ x1 + x2 + x3").add_step(step).prep(data)
        c = _last_resolve_call(calls, "StepSelectShap")
        assert c["cv_type"] == "blocked"
        assert c["gap"] == 2
        assert c["initial"] == 40
        assert c["assess"] == 10
        assert c["skip"] == 5  # stride
        assert c["slice_limit"] == 2
        assert c["cumulative"] is False  # cv_window='rolling' -> not cumulative

    def test_permutation_prep_passes_windowing_to_resolver(self, tmp_path, monkeypatch):
        calls = _install_resolve_spy(monkeypatch)
        step = _build_step(
            tmp_path,
            "step_select_permutation",
            {"top_n": 2, "n_repeats": 2, "cv_type": "timeseries", "cv_folds": 3,
             "cv_initial": 40, "cv_assess": 10, "cv_skip": 5,
             "cv_slice_limit": 2, "cv_window": "rolling"},
        )
        data = _prep_data()
        Recipe("y ~ x1 + x2 + x3").add_step(step).prep(data)
        c = _last_resolve_call(calls, "StepSelectPermutation")
        assert c["cv_type"] == "timeseries"
        assert c["initial"] == 40
        assert c["assess"] == 10
        assert c["skip"] == 5
        assert c["slice_limit"] == 2
        assert c["cumulative"] is False

    def test_lofo_prep_passes_windowing_to_resolver(self, tmp_path, monkeypatch):
        calls = _install_resolve_spy(monkeypatch)
        step = _build_step(
            tmp_path,
            "step_select_lofo",
            {"top_n": 2, "cv_type": "blocked", "cv_folds": 3, "cv_gap": 1,
             "cv_initial": 50, "cv_assess": 10, "cv_skip": 4,
             "cv_slice_limit": 2, "cv_window": "rolling"},
        )
        data = _prep_data()
        Recipe("y ~ x1 + x2 + x3").add_step(step).prep(data)
        c = _last_resolve_call(calls, "StepSelectLofo")
        assert c["cv_type"] == "blocked"
        assert c["gap"] == 1
        assert c["initial"] == 50
        assert c["assess"] == 10
        assert c["skip"] == 4
        assert c["slice_limit"] == 2
        assert c["cumulative"] is False

    def test_lasso_prep_passes_windowing_to_resolver(self, tmp_path, monkeypatch):
        # alpha=None reaches the LassoCV / resolve_cv_splitter branch.
        calls = _install_resolve_spy(monkeypatch)
        step = _build_step(
            tmp_path,
            "step_select_lasso",
            {"alpha": None, "cv": 3, "cv_initial": 40, "cv_assess": 10,
             "cv_skip": 5, "cv_slice_limit": 2, "cv_window": "rolling"},
        )
        data = _prep_data()
        Recipe("y ~ x1 + x2 + x3").add_step(step).prep(data)
        c = _last_resolve_call(calls, "StepSelectLasso")
        assert c["initial"] == 40
        assert c["assess"] == 10
        assert c["skip"] == 5
        assert c["slice_limit"] == 2
        assert c["cumulative"] is False

    def test_shaprfecv_prep_passes_windowing_to_resolver(self, tmp_path, monkeypatch):
        pytest.importorskip("probatus")
        calls = _install_resolve_spy(monkeypatch)
        step = _build_step(
            tmp_path,
            "step_select_shaprfecv",
            {"cv": 3, "cv_initial": 40, "cv_assess": 10, "cv_skip": 5,
             "cv_slice_limit": 2, "cv_window": "rolling"},
        )
        data = _prep_data()
        Recipe("y ~ x1 + x2 + x3").add_step(step).prep(data)
        c = _last_resolve_call(calls, "StepSelectShapRFECV")
        assert c["initial"] == 40
        assert c["assess"] == 10
        assert c["skip"] == 5
        assert c["slice_limit"] == 2
        assert c["cumulative"] is False

    def test_fold_aware_prep_passes_windowing_to_resolver(self, tmp_path, monkeypatch):
        calls = _install_resolve_spy(monkeypatch)
        step = _build_step(
            tmp_path,
            "step_select_fold_aware_importance",
            {"top_n": 2, "n_splits": 3, "cv_initial": 40, "cv_assess": 10,
             "cv_skip": 5, "cv_slice_limit": 2, "cv_window": "rolling"},
        )
        assert step.guard == "inner_cv"
        data = _prep_data()
        Recipe("y ~ x1 + x2 + x3").add_step(step).prep(data)
        c = _last_resolve_call(calls, "StepSelectFoldAwareImportance")
        assert c["initial"] == 40
        assert c["assess"] == 10
        assert c["skip"] == 5
        assert c["slice_limit"] == 2
        assert c["cumulative"] is False


class TestTsStabilityConstructsWindowedSplit:
    """ts_stability has no resolve_cv_splitter; it builds WindowedTimeSeriesSplit
    directly. Spy that constructor and assert the bespoke window fields land."""

    def test_prep_constructs_windowed_split_with_bespoke_fields(self, tmp_path, monkeypatch):
        captured = {}

        class _RecordingWTSS(_REAL_WTSS):
            def __init__(self, *args, **kwargs):
                captured.update(kwargs)
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(_ts_mod, "WindowedTimeSeriesSplit", _RecordingWTSS)
        step = _build_step(
            tmp_path,
            "step_select_ts_stability",
            {"top_n": 2, "cv_folds": 4, "initial": 60, "assess": 15, "skip": 5,
             "slice_limit": 2, "cumulative": False, "frequency_threshold": 0.6,
             "pool_mode": "pooled"},
        )
        data = _prep_data()
        Recipe("y ~ x1 + x2 + x3").add_step(step).prep(data)
        assert captured, "WindowedTimeSeriesSplit was never constructed in prep()"
        assert captured.get("initial") == 60
        assert captured.get("assess") == 15
        assert captured.get("skip") == 5
        assert captured.get("slice_limit") == 2
        assert captured.get("cumulative") is False


class TestCvConfigChangesSelection:
    """The forwarded windowing is not cosmetic: two different CV configs change
    the SELECTED feature set. On regime-dependent data (x1 drives the early half,
    x2 the late half) an early-weighted rolling window keeps x1 while a
    late-weighted rolling window keeps x2 — proving the windows reach the splitter
    and steer the per-fold importance estimate, not just the step's attributes."""

    @staticmethod
    def _regime_data(n=120):
        rng = np.random.default_rng(7)
        t = np.arange(n)
        x1 = rng.normal(size=n)
        x2 = rng.normal(size=n)
        x3 = rng.normal(size=n)
        early = (t < n // 2).astype(float)
        late = (t >= n // 2).astype(float)
        y = early * (3 * x1) + late * (3 * x2) + 0.3 * x3 + rng.normal(scale=0.3, size=n)
        df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})
        df.attrs["_outcome"] = "y"
        return df

    def _selected(self, tmp_path, params):
        # n_repeats/top_n/model seed pinned via the executor's defaults; we drive
        # selection through the REAL executor branch so the windowing path is the
        # production one.
        step = _build_step(tmp_path, "step_select_permutation", params)
        df = self._regime_data()
        prepped = Recipe("y ~ x1 + x2 + x3").add_step(step).prep(df)
        baked = prepped.bake(df)
        return sorted(c for c in baked.columns if c != "y")

    def test_two_cv_configs_select_different_features(self, tmp_path):
        early = self._selected(
            tmp_path,
            {"top_n": 1, "n_repeats": 4, "cv_type": "timeseries", "cv_folds": 2,
             "cv_initial": 20, "cv_assess": 15, "cv_skip": 0, "cv_slice_limit": 1,
             "cv_window": "rolling"},
        )
        late = self._selected(
            tmp_path,
            {"top_n": 1, "n_repeats": 4, "cv_type": "timeseries", "cv_folds": 4,
             "cv_initial": 70, "cv_assess": 15, "cv_skip": 0, "cv_window": "rolling"},
        )
        # Each keeps exactly one predictor (top_n=1) + the outcome is dropped.
        assert early == ["x1"], f"early-weighted window did not select x1: {early}"
        assert late == ["x2"], f"late-weighted window did not select x2: {late}"
        assert early != late  # the cv config materially changed the selection


class TestCvTypeBuildsCorrespondingSplitter:
    """cv_type selects the splitter class: blocked/timeseries+windows build a
    WindowedTimeSeriesSplit; a plain timeseries (no windows) builds a vanilla
    TimeSeriesSplit. Proven by spy-capturing the splitter the factory returns
    inside prep(). The blocked case ALSO carries the gap embargo."""

    def _resolve_for(self, tmp_path, monkeypatch, params):
        pytest.importorskip("shap")
        calls = _install_resolve_spy(monkeypatch)
        step = _build_step(tmp_path, "step_select_shap", params)
        data = _prep_data()
        Recipe("y ~ x1 + x2 + x3").add_step(step).prep(data)
        return _last_resolve_call(calls, "StepSelectShap")

    def test_blocked_with_gap_builds_windowed_split_with_embargo(self, tmp_path, monkeypatch):
        c = self._resolve_for(
            tmp_path,
            monkeypatch,
            {"top_n": 2, "cv_type": "blocked", "cv_folds": 3, "cv_gap": 2,
             "cv_initial": 40, "cv_assess": 10, "cv_window": "rolling"},
        )
        from py_recipes.steps.ts_stability_selection import WindowedTimeSeriesSplit

        assert c["cv_type"] == "blocked"
        assert c["gap"] == 2  # blocked embargo passed through
        assert isinstance(c["_returned"], WindowedTimeSeriesSplit)

    def test_timeseries_with_windows_builds_windowed_split(self, tmp_path, monkeypatch):
        c = self._resolve_for(
            tmp_path,
            monkeypatch,
            {"top_n": 2, "cv_type": "timeseries", "cv_folds": 3,
             "cv_initial": 40, "cv_assess": 10, "cv_window": "rolling"},
        )
        from py_recipes.steps.ts_stability_selection import WindowedTimeSeriesSplit

        assert c["cv_type"] == "timeseries"
        assert isinstance(c["_returned"], WindowedTimeSeriesSplit)

    def test_plain_timeseries_no_windows_builds_vanilla_timeseriessplit(
        self, tmp_path, monkeypatch
    ):
        from sklearn.model_selection import TimeSeriesSplit
        from py_recipes.steps.ts_stability_selection import WindowedTimeSeriesSplit

        c = self._resolve_for(
            tmp_path,
            monkeypatch,
            {"top_n": 2, "cv_type": "timeseries", "cv_folds": 3},
        )
        assert c["cv_type"] == "timeseries"
        assert c["initial"] is None and c["assess"] is None
        # No windows requested -> plain sklearn TimeSeriesSplit, not windowed.
        assert isinstance(c["_returned"], TimeSeriesSplit)
        assert not isinstance(c["_returned"], WindowedTimeSeriesSplit)
