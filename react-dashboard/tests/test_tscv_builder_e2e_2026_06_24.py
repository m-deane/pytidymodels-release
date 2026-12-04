"""SPLITTER-EFFECT (spy) + real-data END-TO-END tests for the workflow builder's
TS-CV params (2026-06-24).

This file is the *behavioural* half of the TS-CV builder coverage. Its sibling,
``test_executor_tscv_forwarding_2026_06_23.py``, proves the executor *forwards*
the catalog's cv_* / windowing keys onto the constructed recipe step
(``recipe.steps[-1].cv_initial == 40`` …). This file goes one level deeper and
proves those forwarded values are actually *consumed*:

  Part A — SPLITTER EFFECT.  For each selection step we monkeypatch the EXACT
  ``resolve_cv_splitter`` symbol that the step's ``prep()`` calls (the
  module-qualified rebinding for module-level importers + the cv_utils source for
  lazy ``from ... import`` importers), run a minimal ``prep()`` on REAL
  ``_md/__data/preem.csv`` data, and assert two things:
    (1) the spy captured the right cv_type / gap / initial / assess / skip(stride)
        / slice_limit / cumulative — i.e. the step propagated its configured
        controls verbatim into the splitter factory; and
    (2) the splitter the factory RETURNED is the correct concrete class:
          - cv_type='blocked' + NO windowing -> BlockedTimeSeriesSplit, and its
            first fold honours the gap embargo: test.min()-train.max()-1 == gap;
          - cv_type='timeseries' + NO windowing -> sklearn TimeSeriesSplit;
          - any windowing config (initial/assess/slice_limit/skip) -> the
            row-index WindowedTimeSeriesSplit (this is the documented override in
            cv_utils.resolve_cv_splitter: a windowing request supersedes the
            plain blocked/timeseries splitter — see cv_utils.py lines 301-319).
    Covered steps: step_select_shap, step_select_permutation, step_select_lasso
    (the three the task names) + step_select_lofo (a 2nd FULL-block step) +
    step_select_ts_stability (the windowing-only step, which builds
    WindowedTimeSeriesSplit DIRECTLY with no resolve_cv_splitter — spied via a
    recording subclass).

  Part B — END-TO-END.  A TS-CV-configured selection step
  (step_select_permutation, cv windowing) + linear_reg is run through the REAL
  dashboard ``WorkflowExecutor(...).execute()`` (mode='cross') on preem.csv. We
  assert status=='completed', no workflow errors, and a finite train RMSE for the
  ``recipe_1_linear_reg`` workflow. Then we prove two DIFFERENT cv configs change
  the *selected feature set* — both directly (the step's own ``_selected_features``
  under blocked vs kfold vs timeseries, and rolling vs expanding) AND end-to-end
  through ``execute()`` (the surviving model-coefficient terms differ for
  blocked vs kfold). Everything is deterministic (random_state=0).

FILE OWNERSHIP: this file does NOT re-assert the pure step-construction parity
(that is the sibling file's job) and edits no shared source. The data is the real
57-row monthly preem dataset; nothing is mocked.

SPLITTER-vs-WINDOW design note (load-bearing): because a windowing request
overrides cv_type in resolve_cv_splitter, the "returned class == BlockedTimeSeriesSplit
/ TimeSeriesSplit" assertions use NO windowing params, while the
"returned class == WindowedTimeSeriesSplit" assertions DO supply windowing. The
spy-kwargs assertions (cv_type/gap/initial/…) are checked on every variant.
"""

import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# repo root is two parents up from react-dashboard/tests/<thisfile>
REPO = Path(__file__).resolve().parents[2]  # .../py-tidymodels
sys.path.insert(0, str(REPO / "react-dashboard" / "backend"))  # MUST precede import

from services.workflow_executor import WorkflowExecutor  # noqa: E402

# Concrete splitter classes + the single source-of-truth factory.
from py_recipes.utils.cv_utils import (  # noqa: E402
    BlockedTimeSeriesSplit,
    WindowedTimeSeriesSplit,
    resolve_cv_splitter as _real_resolve_cv_splitter,
)
from sklearn.model_selection import TimeSeriesSplit  # noqa: E402

PREEM_CSV = REPO / "_md" / "__data" / "preem.csv"


# ---------------------------------------------------------------------------
# Real-data fixtures
# ---------------------------------------------------------------------------
def _load_preem():
    """Return (X predictors df, y series, predictor names) from real preem.csv.

    preem.csv: 57 monthly rows, a `date` col, 8 numeric predictors + `target`
    (`totaltar` is a constant-0 predictor — kept, it is a legitimate column the
    UI would offer). Columns are stripped of the leading BOM whitespace.
    """
    assert PREEM_CSV.exists(), f"missing dataset: {PREEM_CSV}"
    df = pd.read_csv(PREEM_CSV)
    df.columns = [c.strip() for c in df.columns]
    predictors = [c for c in df.select_dtypes("number").columns if c != "target"]
    X = df[predictors].reset_index(drop=True)
    y = df["target"].reset_index(drop=True)
    return X, y, predictors


@pytest.fixture(scope="module")
def preem_data():
    return _load_preem()


@pytest.fixture(scope="module")
def preem_Xy(preem_data):
    """A single supervised frame (predictors + `target`) ready to feed step.prep()."""
    X, y, predictors = preem_data
    Xy = X.copy()
    Xy["target"] = y.values
    return Xy, predictors


# ---------------------------------------------------------------------------
# Spy plumbing
# ---------------------------------------------------------------------------
class _SplitterSpy:
    """Records the kwargs of the last resolve_cv_splitter call and the splitter
    it returned, delegating to the REAL factory so the step still runs for real."""

    def __init__(self):
        self.kwargs = None
        self.returned = None

    def __call__(self, *args, **kwargs):
        self.kwargs = dict(kwargs)
        self.returned = _real_resolve_cv_splitter(*args, **kwargs)
        return self.returned


def _patch_resolve(monkeypatch, spy, *extra_module_objects):
    """Patch the cv_utils source symbol PLUS any module-level rebindings.

    Lazy ``from py_recipes.utils.cv_utils import resolve_cv_splitter`` callers
    (lasso/shaprfecv/fold_aware) re-read from cv_utils each call, so patching the
    source is enough for them. Module-level importers (filter_supervised,
    advanced_selection) bound their own name at import time, so those module
    attrs must be patched too — passed in via *extra_module_objects.
    """
    import py_recipes.utils.cv_utils as cv_utils

    monkeypatch.setattr(cv_utils, "resolve_cv_splitter", spy)
    for mod in extra_module_objects:
        if hasattr(mod, "resolve_cv_splitter"):
            monkeypatch.setattr(mod, "resolve_cv_splitter", spy)


def _run_prep(step, Xy):
    """Run step.prep(training=True) under silenced warnings; return the fitted step.

    Selection steps follow the dataclass-replace pattern: prep() returns a NEW
    fitted instance with ._selected_features populated (the receiver is NOT
    mutated). Return whichever object carries the result.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = step.prep(Xy.copy(), training=True)
    return out if (out is not None and out is not step) else step


def _selected(fitted_step):
    return tuple(sorted(getattr(fitted_step, "_selected_features")))


def _rf(n=20):
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(n_estimators=n, random_state=0)


# ===========================================================================
# Part A — SPLITTER EFFECT (spy)
# ===========================================================================
class TestShapSplitterEffect:
    """step_select_shap (FULL block) -> filter_supervised.resolve_cv_splitter."""

    def _step(self, predictors, **kw):
        pytest.importorskip("shap")
        from py_recipes.steps.filter_supervised import StepSelectShap

        return StepSelectShap(
            outcome="target", model=_rf(), top_n=2, columns=predictors, **kw
        )

    def test_blocked_no_window_builds_blocked_with_gap_embargo(
        self, monkeypatch, preem_Xy
    ):
        Xy, predictors = preem_Xy
        import py_recipes.steps.filter_supervised as fsmod

        spy = _SplitterSpy()
        _patch_resolve(monkeypatch, spy, fsmod)

        step = self._step(predictors, cv_type="blocked", cv_folds=3, cv_gap=2)
        self._run_prep_min = _run_prep(step, Xy)

        # (1) spy captured the configured controls verbatim.
        assert spy.kwargs is not None, "resolve_cv_splitter was never called"
        assert spy.kwargs["cv_type"] == "blocked"
        assert spy.kwargs["n_splits"] == 3
        assert spy.kwargs["gap"] == 2
        assert spy.kwargs["initial"] is None  # no windowing requested
        assert spy.kwargs["step_name"] == "StepSelectShap"

        # (2) returned splitter is BlockedTimeSeriesSplit honouring the gap embargo.
        ret = spy.returned
        assert isinstance(ret, BlockedTimeSeriesSplit)
        assert ret.gap == 2
        n = len(Xy)
        train_idx, test_idx = next(iter(ret.split(np.arange(n))))
        assert int(test_idx.min()) - int(train_idx.max()) - 1 == 2  # == gap

    def test_timeseries_no_window_builds_timeseriessplit(self, monkeypatch, preem_Xy):
        Xy, predictors = preem_Xy
        import py_recipes.steps.filter_supervised as fsmod

        spy = _SplitterSpy()
        _patch_resolve(monkeypatch, spy, fsmod)

        step = self._step(predictors, cv_type="timeseries", cv_folds=3)
        _run_prep(step, Xy)

        assert spy.kwargs["cv_type"] == "timeseries"
        assert spy.kwargs["n_splits"] == 3
        assert isinstance(spy.returned, TimeSeriesSplit)

    def test_windowed_rolling_builds_windowed_split(self, monkeypatch, preem_Xy):
        Xy, predictors = preem_Xy
        import py_recipes.steps.filter_supervised as fsmod

        spy = _SplitterSpy()
        _patch_resolve(monkeypatch, spy, fsmod)

        step = self._step(
            predictors,
            cv_type="timeseries",
            cv_folds=3,
            cv_initial=20,
            cv_assess=8,
            cv_skip=3,
            cv_slice_limit=3,
            cv_window="rolling",
        )
        _run_prep(step, Xy)

        # spy captured the full window spec; cumulative=False for rolling.
        assert spy.kwargs["initial"] == 20
        assert spy.kwargs["assess"] == 8
        assert spy.kwargs["skip"] == 3  # window STRIDE (cv_skip)
        assert spy.kwargs["slice_limit"] == 3
        assert spy.kwargs["cumulative"] is False  # cv_window='rolling'

        ret = spy.returned
        assert isinstance(ret, WindowedTimeSeriesSplit)
        assert ret.initial == 20 and ret.assess == 8
        assert ret.skip == 3 and ret.slice_limit == 3
        assert ret.cumulative is False
        # The configured window yields at least one real fold on 57 rows.
        assert ret.get_n_splits(np.arange(len(Xy))) >= 1


class TestPermutationSplitterEffect:
    """step_select_permutation (FULL block) -> filter_supervised.resolve_cv_splitter.

    Shares the module symbol with shap; patch per-test and run only this step.
    """

    def _step(self, predictors, **kw):
        from py_recipes.steps.filter_supervised import StepSelectPermutation

        return StepSelectPermutation(
            outcome="target",
            model=_rf(),
            top_n=2,
            n_repeats=2,
            columns=predictors,
            **kw,
        )

    def test_blocked_no_window_builds_blocked_with_gap_embargo(
        self, monkeypatch, preem_Xy
    ):
        Xy, predictors = preem_Xy
        import py_recipes.steps.filter_supervised as fsmod

        spy = _SplitterSpy()
        _patch_resolve(monkeypatch, spy, fsmod)

        step = self._step(predictors, cv_type="blocked", cv_folds=3, cv_gap=1)
        _run_prep(step, Xy)

        assert spy.kwargs["cv_type"] == "blocked"
        assert spy.kwargs["gap"] == 1
        assert spy.kwargs["step_name"] == "StepSelectPermutation"
        ret = spy.returned
        assert isinstance(ret, BlockedTimeSeriesSplit)
        train_idx, test_idx = next(iter(ret.split(np.arange(len(Xy)))))
        assert int(test_idx.min()) - int(train_idx.max()) - 1 == 1

    def test_windowed_rolling_builds_windowed_split(self, monkeypatch, preem_Xy):
        Xy, predictors = preem_Xy
        import py_recipes.steps.filter_supervised as fsmod

        spy = _SplitterSpy()
        _patch_resolve(monkeypatch, spy, fsmod)

        step = self._step(
            predictors,
            cv_type="timeseries",
            cv_folds=3,
            cv_initial=24,
            cv_assess=8,
            cv_window="rolling",
        )
        _run_prep(step, Xy)

        assert spy.kwargs["initial"] == 24
        assert spy.kwargs["assess"] == 8
        assert spy.kwargs["cumulative"] is False
        ret = spy.returned
        assert isinstance(ret, WindowedTimeSeriesSplit)
        assert ret.initial == 24 and ret.assess == 8 and ret.cumulative is False


class TestLofoSplitterEffect:
    """step_select_lofo (FULL block) -> advanced_selection.resolve_cv_splitter.

    A SECOND full-block step on a DIFFERENT module symbol — guards against the
    spy-patch only happening to work for filter_supervised's binding.
    """

    def _step(self, predictors, **kw):
        from py_recipes.steps.advanced_selection import StepSelectLofo

        return StepSelectLofo(outcome="target", top_n=2, columns=predictors, **kw)

    def test_blocked_no_window_builds_blocked_with_gap(self, monkeypatch, preem_Xy):
        Xy, predictors = preem_Xy
        import py_recipes.steps.advanced_selection as advmod

        spy = _SplitterSpy()
        _patch_resolve(monkeypatch, spy, advmod)

        step = self._step(predictors, cv_type="blocked", cv_folds=3, cv_gap=2)
        _run_prep(step, Xy)

        assert spy.kwargs is not None, "lofo never reached resolve_cv_splitter"
        assert spy.kwargs["cv_type"] == "blocked"
        assert spy.kwargs["gap"] == 2
        assert spy.kwargs["step_name"] == "StepSelectLofo"
        ret = spy.returned
        assert isinstance(ret, BlockedTimeSeriesSplit)
        train_idx, test_idx = next(iter(ret.split(np.arange(len(Xy)))))
        assert int(test_idx.min()) - int(train_idx.max()) - 1 == 2

    def test_windowed_rolling_builds_windowed_split(self, monkeypatch, preem_Xy):
        Xy, predictors = preem_Xy
        import py_recipes.steps.advanced_selection as advmod

        spy = _SplitterSpy()
        _patch_resolve(monkeypatch, spy, advmod)

        step = self._step(
            predictors,
            cv_type="blocked",
            cv_folds=3,
            cv_initial=20,
            cv_assess=8,
            cv_skip=4,
            cv_window="rolling",
        )
        _run_prep(step, Xy)

        assert spy.kwargs["initial"] == 20
        assert spy.kwargs["assess"] == 8
        assert spy.kwargs["skip"] == 4
        # blocked forces a rolling (fixed) window regardless of cv_window.
        assert spy.kwargs["cumulative"] is False
        ret = spy.returned
        assert isinstance(ret, WindowedTimeSeriesSplit)
        assert ret.initial == 20 and ret.assess == 8 and ret.skip == 4


class TestLassoSplitterEffect:
    """step_select_lasso (WINDOW subset) -> lazy cv_utils.resolve_cv_splitter.

    Only fires when alpha is None (LassoCV) AND cv_type=='timeseries'; the lazy
    `from py_recipes.utils.cv_utils import resolve_cv_splitter` re-reads the
    source symbol each call, so patching cv_utils alone suffices.
    """

    def _step(self, predictors, **kw):
        from py_recipes.steps.lasso_selection import StepSelectLasso

        # alpha=None -> LassoCV path that reaches resolve_cv_splitter.
        return StepSelectLasso(
            outcome="target", alpha=None, columns=predictors, **kw
        )

    def test_timeseries_no_window_builds_timeseriessplit(self, monkeypatch, preem_Xy):
        Xy, predictors = preem_Xy
        spy = _SplitterSpy()
        _patch_resolve(monkeypatch, spy)  # source-only patch (lazy importer)

        step = self._step(predictors, cv=3, cv_type="timeseries")
        _run_prep(step, Xy)

        assert spy.kwargs is not None, "lasso never reached resolve_cv_splitter"
        assert spy.kwargs["cv_type"] == "timeseries"
        assert spy.kwargs["n_splits"] == 3
        assert spy.kwargs["step_name"] == "StepSelectLasso"
        assert isinstance(spy.returned, TimeSeriesSplit)

    def test_windowed_rolling_builds_windowed_split(self, monkeypatch, preem_Xy):
        Xy, predictors = preem_Xy
        spy = _SplitterSpy()
        _patch_resolve(monkeypatch, spy)

        step = self._step(
            predictors,
            cv=3,
            cv_type="timeseries",
            cv_initial=20,
            cv_assess=8,
            cv_window="rolling",
        )
        _run_prep(step, Xy)

        assert spy.kwargs["initial"] == 20
        assert spy.kwargs["assess"] == 8
        assert spy.kwargs["cumulative"] is False
        ret = spy.returned
        assert isinstance(ret, WindowedTimeSeriesSplit)
        assert ret.initial == 20 and ret.assess == 8 and ret.cumulative is False


class TestTsStabilitySplitterEffect:
    """step_select_ts_stability (BESPOKE window fields) -> WindowedTimeSeriesSplit
    constructed DIRECTLY (no resolve_cv_splitter). Spied via a recording subclass.

    NOTE the step clamps `assess` to ``min(assess, n // (cv_folds+1))`` (its
    source, ts_stability_selection.py ~line 300). We pick assess small enough
    (10 < 57//5 = 11) that the clamp is a no-op so the captured value is exact;
    we ALSO assert the clamp ceiling explicitly so the intent is documented.
    """

    def test_direct_windowed_split_receives_bespoke_window(
        self, monkeypatch, preem_Xy
    ):
        Xy, predictors = preem_Xy
        import py_recipes.steps.ts_stability_selection as tss_mod
        from py_recipes.steps.fold_aware_selection import StepSelectFoldAwareImportance

        calls = []
        RealWTS = tss_mod.WindowedTimeSeriesSplit

        class RecordingWTS(RealWTS):
            def __init__(self, *a, **k):
                calls.append(dict(k))
                super().__init__(*a, **k)

        monkeypatch.setattr(tss_mod, "WindowedTimeSeriesSplit", RecordingWTS)

        from py_recipes.steps.ts_stability_selection import StepSelectTsStability

        base = StepSelectFoldAwareImportance(outcome="target")
        cv_folds, n = 4, len(Xy)
        assess_req = 10  # < n // (cv_folds + 1) == 11, so no clamp
        assert assess_req < n // (cv_folds + 1)

        step = StepSelectTsStability(
            outcome="target",
            base_step=base,
            cv_folds=cv_folds,
            initial=30,
            assess=assess_req,
            skip=5,
            slice_limit=2,
            cumulative=False,
            frequency_threshold=0.6,
            pool_mode="pooled",
            columns=predictors,
        )
        _run_prep(step, Xy)

        assert calls, "ts_stability never constructed a WindowedTimeSeriesSplit"
        k = calls[0]
        assert k["initial"] == 30
        assert k["assess"] == assess_req  # unclamped (assess < ceiling)
        assert k["skip"] == 5  # bespoke `skip` IS the window stride here
        assert k["slice_limit"] == 2
        assert k["cumulative"] is False
        assert k["n_splits"] == cv_folds


# ===========================================================================
# Part B — END-TO-END through WorkflowExecutor.execute()
# ===========================================================================
def _execute(config):
    results_dir = Path(tempfile.mkdtemp())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WorkflowExecutor(
            data_path=str(PREEM_CSV), config=config, results_dir=results_dir
        ).execute()


def _permutation_e2e_config(cv_params):
    """A from_cross config: one permutation-selection recipe + linear_reg.

    The selection step runs on the 8 RAW numeric predictors (no preceding NaN
    step), so no naomit interaction. ``cv_params`` injects the TS-CV controls.
    """
    params = {"outcome": "target", "top_n": 3, "n_repeats": 3, "random_state": 0}
    params.update(cv_params)
    return {
        "column_roles": {"target": "target", "date": "date"},
        "recipes": [
            {
                "name": "permsel_tscv",
                "formula": "target ~ .",
                "steps": [
                    {
                        "type": "step_select_permutation",
                        "columns": {"selector": "all_numeric_predictors"},
                        "params": params,
                        "enabled": True,
                    }
                ],
            }
        ],
        "models": [
            {"name": "lr", "model_type": "linear_reg", "engine": "sklearn", "params": {}}
        ],
        "workflow_set": {"mode": "cross", "fit_mode": "standard", "per_group_prep": False},
        "tuning": {"method": "none"},
        "cv": {"type": "vfold_cv", "v": 3},
        "metrics": {"primary": "rmse", "all": ["rmse", "mae", "r_squared"]},
        "execution": {"n_jobs": 1, "generate_shap": False, "strict_recipe_steps": True},
    }


def _train_rmse(result, wfid="recipe_1_linear_reg"):
    rows = [
        r
        for r in result["stats"]
        if r.get("wflow_id") == wfid
        and str(r.get("metric")).lower() == "rmse"
        and str(r.get("split", "train")).lower() == "train"
    ]
    assert rows, f"no train rmse row for {wfid}; stats={result['stats'][:3]}"
    return float(rows[0]["value"])


def _selected_terms(result, wfid="recipe_1_linear_reg"):
    """The set of predictor terms that SURVIVED selection into the fitted model,
    read from the model's coefficient table (excluding the Intercept)."""
    terms = set()
    for c in result["coefficients"]:
        if c.get("wflow_id") != wfid:
            continue
        term = c.get("variable") or c.get("term")
        if term and term != "Intercept":
            terms.add(term)
    return tuple(sorted(terms))


class TestEndToEndFiniteMetric:
    """A TS-CV-windowed permutation-selection step + linear_reg runs cleanly
    through execute() with a finite primary metric."""

    def test_windowed_permutation_selection_completes_finite(self):
        config = _permutation_e2e_config(
            {
                "cv_type": "timeseries",
                "cv_folds": 3,
                "cv_initial": 24,
                "cv_assess": 8,
                "cv_skip": 4,
                "cv_window": "rolling",
            }
        )
        result = _execute(config)
        assert result["status"] == "completed", result["workflow_errors"]
        assert result["workflow_errors"] == [], result["workflow_errors"]

        rmse = _train_rmse(result)
        assert np.isfinite(rmse), f"train rmse not finite: {rmse}"
        assert rmse >= 0.0, f"train rmse negative: {rmse}"

        # The selection step really reduced the design to top_n=3 features.
        terms = _selected_terms(result)
        assert len(terms) == 3, f"expected 3 selected features, got {terms}"


class TestConfigChangesSelection:
    """Two DIFFERENT cv configs change the selected feature set — proven both at
    the step level (deterministic ._selected_features) and end-to-end through
    execute() (the model-coefficient term sets differ)."""

    def _select_direct(self, preem_Xy, cv_type, **kw):
        from py_recipes.steps.filter_supervised import StepSelectPermutation

        Xy, predictors = preem_Xy
        step = StepSelectPermutation(
            outcome="target",
            model=_rf(n=30),
            top_n=3,
            n_repeats=5,
            cv_type=cv_type,
            cv_folds=3,
            random_state=0,
            columns=predictors,
            **kw,
        )
        return _selected(_run_prep(step, Xy))

    def test_blocked_vs_kfold_vs_timeseries_differ_direct(self, preem_Xy):
        blocked = self._select_direct(preem_Xy, "blocked")
        kfold = self._select_direct(preem_Xy, "kfold")
        timeseries = self._select_direct(preem_Xy, "timeseries")

        # Each is a genuine top-3 selection.
        for s in (blocked, kfold, timeseries):
            assert len(s) == 3, s

        # At least one pair must differ (in fact all three do on preem) — this is
        # the proof that cv_type is a load-bearing knob, not cosmetic.
        assert (
            blocked != kfold or blocked != timeseries or kfold != timeseries
        ), f"all cv_types selected identical features: {blocked}"
        # Document the observed (deterministic) outcome: all three differ.
        assert blocked != kfold, (blocked, kfold)
        assert blocked != timeseries, (blocked, timeseries)
        assert kfold != timeseries, (kfold, timeseries)

    def test_rolling_vs_expanding_window_differ_direct(self, preem_Xy):
        rolling = self._select_direct(
            preem_Xy, "timeseries", cv_initial=20, cv_assess=8, cv_window="rolling"
        )
        expanding = self._select_direct(
            preem_Xy, "timeseries", cv_initial=20, cv_assess=8, cv_window="expanding"
        )
        assert len(rolling) == 3 and len(expanding) == 3
        assert rolling != expanding, (
            f"rolling vs expanding window selected identical features: {rolling}"
        )

    def test_blocked_vs_kfold_change_selection_end_to_end(self):
        """Through the full executor: blocked vs kfold cv yield DIFFERENT model
        coefficient term sets (= different surviving features) on preem.csv."""
        blocked_cfg = _permutation_e2e_config(
            {"cv_type": "blocked", "cv_folds": 3, "n_repeats": 5}
        )
        kfold_cfg = _permutation_e2e_config(
            {"cv_type": "kfold", "cv_folds": 3, "n_repeats": 5}
        )
        blocked_res = _execute(blocked_cfg)
        kfold_res = _execute(kfold_cfg)

        assert blocked_res["status"] == "completed", blocked_res["workflow_errors"]
        assert kfold_res["status"] == "completed", kfold_res["workflow_errors"]

        blocked_terms = _selected_terms(blocked_res)
        kfold_terms = _selected_terms(kfold_res)
        assert len(blocked_terms) == 3 and len(kfold_terms) == 3, (
            blocked_terms,
            kfold_terms,
        )
        assert blocked_terms != kfold_terms, (
            "blocked vs kfold cv produced identical surviving features end-to-end: "
            f"{blocked_terms}"
        )
        # Both fits are valid (finite RMSE) so the difference is a real selection
        # divergence, not one config silently failing.
        assert np.isfinite(_train_rmse(blocked_res))
        assert np.isfinite(_train_rmse(kfold_res))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
