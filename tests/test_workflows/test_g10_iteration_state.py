"""
Tests for G10: IterationState — round-over-round reiteration state manager.

Covers:
  - Fresh state initialisation (round=0, empty history)
  - update() with minimize=True (RMSE) advances round, records best_wflow_id
  - update() with minimize=False (R²) picks maximum correctly
  - Convergence detection when relative improvement < threshold
  - Non-convergence when improvement is large
  - save() + load() round-trip (all field types preserved)
  - load() returns a fresh state when file does not exist
  - filter_new_formulas() excludes already-tried formulas
  - mark_formula_tried() accumulates correctly
  - extra dict survives save/load
  - Atomic save (tmp file used to avoid corruption)
  - update() raises ValueError for missing primary_metric
  - update() raises ValueError for missing required columns
  - IterationState importable from py_workflows
"""

import json
import math
import os
import tempfile
import warnings

import pandas as pd
import pytest

from py_workflows import IterationState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_metrics(wflow_ids, metric="rmse", values=None):
    """Build a minimal collect_metrics()-style DataFrame."""
    if values is None:
        values = [float(i) + 1.0 for i in range(len(wflow_ids))]
    rows = []
    for wid, v in zip(wflow_ids, values):
        rows.append({"wflow_id": wid, "metric": metric, "mean": v})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------


class TestIterationStateInit:
    def test_default_round_is_zero(self):
        state = IterationState()
        assert state.current_round == 0

    def test_best_metric_is_none_initially(self):
        state = IterationState()
        assert state.best_metric() is None

    def test_shortlist_empty_initially(self):
        state = IterationState()
        assert state.shortlist_ids == []

    def test_formulas_tried_empty_initially(self):
        state = IterationState()
        assert state.formulas_tried == []

    def test_convergence_threshold_default(self):
        state = IterationState()
        assert state.convergence_threshold == 1e-4

    def test_custom_threshold(self):
        state = IterationState(convergence_threshold=0.01)
        assert state.convergence_threshold == 0.01


# ---------------------------------------------------------------------------
# update() — minimize
# ---------------------------------------------------------------------------


class TestUpdateMinimize:
    def test_round_advances(self):
        state = IterationState()
        metrics = _make_metrics(["wf_a", "wf_b"], values=[1.5, 2.0])
        state.update(metrics, primary_metric="rmse", minimize=True)
        assert state.current_round == 1

    def test_best_wflow_id_is_lowest_metric(self):
        state = IterationState()
        metrics = _make_metrics(["wf_a", "wf_b"], values=[1.5, 0.8])
        state.update(metrics, primary_metric="rmse", minimize=True)
        assert state.best_wflow_id == "wf_b"

    def test_best_metric_recorded(self):
        state = IterationState()
        metrics = _make_metrics(["wf_a", "wf_b"], values=[1.5, 0.8])
        state.update(metrics, primary_metric="rmse", minimize=True)
        assert abs(state.best_metric() - 0.8) < 1e-9

    def test_shortlist_top_n(self):
        state = IterationState()
        metrics = _make_metrics(
            ["w1", "w2", "w3", "w4", "w5", "w6"],
            values=[5.0, 4.0, 3.0, 2.0, 1.0, 0.5],
        )
        state.update(metrics, primary_metric="rmse", minimize=True, top_n=3)
        assert len(state.shortlist_ids) == 3
        assert "w6" in state.shortlist_ids  # best

    def test_history_accumulates(self):
        state = IterationState()
        m1 = _make_metrics(["w1"], values=[2.0])
        m2 = _make_metrics(["w1"], values=[1.5])
        state.update(m1, minimize=True)
        state.update(m2, minimize=True)
        assert len(state.best_metric_history) == 2
        assert state.best_metric_history[0] == 2.0
        assert state.best_metric_history[1] == 1.5


# ---------------------------------------------------------------------------
# update() — maximize
# ---------------------------------------------------------------------------


class TestUpdateMaximize:
    def test_best_wflow_id_is_highest_metric(self):
        state = IterationState()
        metrics = _make_metrics(["w1", "w2"], metric="r_squared", values=[0.6, 0.9])
        state.update(metrics, primary_metric="r_squared", minimize=False)
        assert state.best_wflow_id == "w2"

    def test_best_metric_is_maximum(self):
        state = IterationState()
        metrics = _make_metrics(["w1", "w2"], metric="r_squared", values=[0.6, 0.9])
        state.update(metrics, primary_metric="r_squared", minimize=False)
        assert abs(state.best_metric() - 0.9) < 1e-9


# ---------------------------------------------------------------------------
# Convergence
# ---------------------------------------------------------------------------


class TestConvergence:
    def test_no_convergence_after_one_round(self):
        state = IterationState()
        m = _make_metrics(["w1"], values=[1.0])
        converged = state.update(m, minimize=True)
        assert not converged

    def test_convergence_when_improvement_below_threshold(self):
        state = IterationState(convergence_threshold=0.01)
        m1 = _make_metrics(["w1"], values=[1.0])
        m2 = _make_metrics(["w1"], values=[0.999])  # 0.1% improvement < 1% threshold
        state.update(m1, minimize=True)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            converged = state.update(m2, minimize=True)
        assert converged

    def test_no_convergence_when_improvement_large(self):
        state = IterationState(convergence_threshold=0.01)
        m1 = _make_metrics(["w1"], values=[2.0])
        m2 = _make_metrics(["w1"], values=[1.0])  # 50% improvement >> 1% threshold
        state.update(m1, minimize=True)
        converged = state.update(m2, minimize=True)
        assert not converged

    def test_convergence_emits_userwarning(self):
        state = IterationState(convergence_threshold=0.5)
        m1 = _make_metrics(["w1"], values=[1.0])
        m2 = _make_metrics(["w1"], values=[0.999])
        state.update(m1, minimize=True)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            state.update(m2, minimize=True)
        user_warns = [x for x in w if issubclass(x.category, UserWarning)]
        assert len(user_warns) >= 1
        assert any("convergence" in str(x.message).lower() for x in user_warns)


class TestRunningBestAndPatience:
    """F-14: a worse round must not stop the search or replace the best."""

    @staticmethod
    def _m(wid, value, formula):
        df = _make_metrics([wid], values=[value])
        df["formula"] = formula
        return df

    def test_worse_round_2_is_not_converged_and_keeps_best(self):
        state = IterationState()
        state.update(self._m("r1_a", 1.0, "y ~ a"), minimize=True)
        stop = state.update(self._m("r2_b", 1.5, "y ~ b"), minimize=True)
        assert stop is False
        assert state.stop_reason is None
        assert state.best_metric() == 1.0
        assert state.best_wflow_id == "r1_a"
        assert state.best_formula == "y ~ a"
        assert state.best_round == 1
        # per-round history still records what each round produced
        assert state.best_metric_history == [1.0, 1.5]

    def test_patience_exhausted_reports_no_improvement_not_converged(self):
        state = IterationState(patience=2)
        state.update(self._m("r1_a", 1.0, "y ~ a"), minimize=True)
        assert state.update(self._m("r2_b", 1.2, "y ~ b"), minimize=True) is False
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            stop = state.update(self._m("r3_c", 1.3, "y ~ c"), minimize=True)
        assert stop is True
        assert state.stop_reason == "no_improvement"
        assert state.best_metric() == 1.0

    def test_patience_default_is_two(self):
        assert IterationState().patience == 2

    def test_improvement_resets_patience_counter(self):
        state = IterationState(patience=2)
        state.update(self._m("r1_a", 1.0, "y ~ a"), minimize=True)
        state.update(self._m("r2_b", 1.2, "y ~ b"), minimize=True)
        assert state.update(self._m("r3_c", 0.5, "y ~ c"), minimize=True) is False
        assert state.update(self._m("r4_d", 0.9, "y ~ d"), minimize=True) is False
        assert state.best_formula == "y ~ c"
        assert state.best_round == 3

    def test_small_improvement_still_reports_converged(self):
        state = IterationState(convergence_threshold=0.01)
        state.update(self._m("r1_a", 1.0, "y ~ a"), minimize=True)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            stop = state.update(self._m("r2_b", 0.999, "y ~ b"), minimize=True)
        assert stop is True
        assert state.stop_reason == "converged"
        assert state.best_formula == "y ~ b"

    def test_threshold_zero_never_converges_on_improvement(self):
        state = IterationState(convergence_threshold=0.0)
        state.update(self._m("r1_a", 1.0, "y ~ a"), minimize=True)
        assert state.update(self._m("r2_b", 0.9999999, "y ~ b"), minimize=True) is False

    def test_maximize_keeps_running_best(self):
        state = IterationState()
        state.update(self._m("r1_a", 0.9, "y ~ a"), minimize=False)
        assert state.update(self._m("r2_b", 0.5, "y ~ b"), minimize=False) is False
        assert state.best_metric() == 0.9
        assert state.best_wflow_id == "r1_a"

    def test_round_trip_preserves_running_best(self, tmp_path):
        state = IterationState(patience=3)
        state.update(self._m("r1_a", 1.0, "y ~ a"), minimize=True)
        state.update(self._m("r2_b", 1.5, "y ~ b"), minimize=True)
        path = str(tmp_path / "s.json")
        state.save(path)
        loaded = IterationState.load(path)
        assert loaded.best_metric() == 1.0
        assert loaded.best_formula == "y ~ a"
        assert loaded.best_round == 1
        assert loaded.patience == 3
        # resumed worse round still does not displace the best
        loaded.update(self._m("r3_c", 2.0, "y ~ c"), minimize=True)
        assert loaded.best_wflow_id == "r1_a"

    def test_loads_legacy_state_file_without_new_fields(self, tmp_path):
        path = tmp_path / "old.json"
        path.write_text(
            json.dumps(
                {
                    "current_round": 2,
                    "best_metric_history": [2.0, 1.0],
                    "best_wflow_id": "formula_1_linear_reg",
                    "shortlist_ids": ["formula_1_linear_reg"],
                    "formulas_tried": ["y ~ a"],
                    "extra": {},
                    "convergence_threshold": 1e-4,
                }
            )
        )
        loaded = IterationState.load(str(path))
        assert loaded.best_metric() == 1.0
        assert loaded.best_wflow_id == "formula_1_linear_reg"
        assert loaded.patience == 2
        loaded.update(_make_metrics(["w9"], values=[3.0]), minimize=True)
        assert loaded.best_metric() == 1.0


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------


class TestUpdateValidation:
    def test_missing_metric_raises_valueerror(self):
        state = IterationState()
        metrics = _make_metrics(["w1"], metric="rmse", values=[1.0])
        with pytest.raises(ValueError, match="r_squared"):
            state.update(metrics, primary_metric="r_squared")

    def test_missing_columns_raises_valueerror(self):
        state = IterationState()
        bad_df = pd.DataFrame({"wflow_id": ["w1"], "value": [1.0]})
        with pytest.raises(ValueError, match="missing columns"):
            state.update(bad_df)


# ---------------------------------------------------------------------------
# Formula helpers
# ---------------------------------------------------------------------------


class TestFormulaHelpers:
    def test_mark_formula_tried(self):
        state = IterationState()
        state.mark_formula_tried("y ~ x1 + x2")
        assert "y ~ x1 + x2" in state.formulas_tried

    def test_mark_formula_tried_no_duplicates(self):
        state = IterationState()
        state.mark_formula_tried("y ~ x1")
        state.mark_formula_tried("y ~ x1")
        assert state.formulas_tried.count("y ~ x1") == 1

    def test_filter_new_formulas(self):
        state = IterationState()
        state.mark_formula_tried("y ~ x1")
        state.mark_formula_tried("y ~ x2")
        candidates = ["y ~ x1", "y ~ x3", "y ~ x4"]
        new_ones = state.filter_new_formulas(candidates)
        assert "y ~ x1" not in new_ones
        assert "y ~ x3" in new_ones
        assert "y ~ x4" in new_ones


# ---------------------------------------------------------------------------
# Save / Load round-trip
# ---------------------------------------------------------------------------


class TestSaveLoad:
    def test_load_returns_fresh_if_file_missing(self, tmp_path):
        state = IterationState.load(str(tmp_path / "nonexistent.json"))
        assert state.current_round == 0
        assert state.best_metric() is None

    def test_round_trip_preserves_round(self, tmp_path):
        path = str(tmp_path / "state.json")
        state = IterationState()
        m = _make_metrics(["w1"], values=[1.2])
        state.update(m, minimize=True)
        state.save(path)
        loaded = IterationState.load(path)
        assert loaded.current_round == 1

    def test_round_trip_preserves_best_wflow_id(self, tmp_path):
        path = str(tmp_path / "state.json")
        state = IterationState()
        m = _make_metrics(["w1", "w2"], values=[0.5, 1.0])
        state.update(m, minimize=True)
        state.save(path)
        loaded = IterationState.load(path)
        assert loaded.best_wflow_id == "w1"

    def test_round_trip_preserves_shortlist(self, tmp_path):
        path = str(tmp_path / "state.json")
        state = IterationState()
        m = _make_metrics(["w1", "w2", "w3"], values=[1.0, 2.0, 3.0])
        state.update(m, minimize=True, top_n=2)
        state.save(path)
        loaded = IterationState.load(path)
        assert set(loaded.shortlist_ids) == set(state.shortlist_ids)

    def test_round_trip_preserves_formulas_tried(self, tmp_path):
        path = str(tmp_path / "state.json")
        state = IterationState()
        state.mark_formula_tried("y ~ x1")
        state.mark_formula_tried("y ~ x2")
        state.save(path)
        loaded = IterationState.load(path)
        assert "y ~ x1" in loaded.formulas_tried
        assert "y ~ x2" in loaded.formulas_tried

    def test_round_trip_preserves_threshold(self, tmp_path):
        path = str(tmp_path / "state.json")
        state = IterationState(convergence_threshold=0.05)
        state.save(path)
        loaded = IterationState.load(path)
        assert abs(loaded.convergence_threshold - 0.05) < 1e-12

    def test_round_trip_preserves_extra(self, tmp_path):
        path = str(tmp_path / "state.json")
        state = IterationState()
        state.extra["run_tag"] = "experiment_1"
        state.extra["version"] = 3
        state.save(path)
        loaded = IterationState.load(path)
        assert loaded.extra["run_tag"] == "experiment_1"
        assert loaded.extra["version"] == 3

    def test_round_trip_handles_inf_in_history(self, tmp_path):
        """float('inf') must survive JSON serialisation without error."""
        path = str(tmp_path / "state.json")
        state = IterationState()
        state.best_metric_history.append(float("inf"))
        state.save(path)
        loaded = IterationState.load(path)
        assert math.isinf(loaded.best_metric_history[0])

    def test_save_is_atomic(self, tmp_path):
        """save() must not leave a .tmp file behind after success."""
        path = str(tmp_path / "state.json")
        state = IterationState()
        state.save(path)
        assert os.path.exists(path)
        assert not os.path.exists(path + ".tmp")

    def test_json_is_human_readable(self, tmp_path):
        """The persisted JSON must be valid and contain key fields."""
        path = str(tmp_path / "state.json")
        state = IterationState()
        m = _make_metrics(["w1"], values=[1.0])
        state.update(m, minimize=True)
        state.save(path)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        assert "current_round" in data
        assert "best_wflow_id" in data
        assert "shortlist_ids" in data
        assert "formulas_tried" in data


# ---------------------------------------------------------------------------
# Import from py_workflows
# ---------------------------------------------------------------------------


def test_importable_from_py_workflows():
    from py_workflows import IterationState as IS

    assert IS is IterationState


# ---------------------------------------------------------------------------
# Standard-error reporting (SE spike, 2026-10-02)
# ---------------------------------------------------------------------------


def _make_metrics_se(rows):
    """rows: list of (wflow_id, mean, std, n, formula)."""
    return pd.DataFrame(
        [
            {"wflow_id": w, "metric": "rmse", "mean": m, "std": s, "n": n, "formula": f}
            for w, m, s, n, f in rows
        ]
    )


class TestStandardErrorReporting:
    def test_best_se_is_std_over_sqrt_n_of_running_best(self):
        state = IterationState()
        state.update(
            _make_metrics_se([("r1_a", 1.0, 0.4, 4, "y ~ a"), ("r1_b", 1.5, 0.2, 4, "y ~ b")])
        )
        assert state.best_se == pytest.approx(0.2)  # 0.4 / sqrt(4)

    def test_best_se_follows_running_best_not_last_round(self):
        state = IterationState()
        state.update(_make_metrics_se([("r1_a", 1.0, 0.4, 4, "y ~ a")]))
        state.update(_make_metrics_se([("r2_b", 2.0, 1.0, 4, "y ~ b")]))
        assert state.best_formula == "y ~ a"
        assert state.best_se == pytest.approx(0.2)

    def test_n_near_ties_counts_other_candidates_within_one_se_across_rounds(self):
        state = IterationState()
        state.update(
            _make_metrics_se([("r1_a", 1.0, 0.4, 4, "y ~ a"), ("r1_b", 1.15, 0.2, 4, "y ~ b")])
        )
        # best = 1.0, se = 0.2 -> within: 1.15 (r1_b), 1.19 (r2_c); not 1.3 (r2_d)
        state.update(
            _make_metrics_se([("r2_c", 1.19, 0.2, 4, "y ~ c"), ("r2_d", 1.3, 0.2, 4, "y ~ d")])
        )
        assert state.n_near_ties == 2

    def test_n_near_ties_maximize(self):
        state = IterationState()
        state.update(
            _make_metrics_se([("r1_a", 0.9, 0.2, 4, "y ~ a"), ("r1_b", 0.85, 0.2, 4, "y ~ b")]),
            minimize=False,
        )
        assert state.best_wflow_id == "r1_a"
        assert state.n_near_ties == 1

    def test_score_table_records_every_candidate(self):
        state = IterationState()
        state.update(
            _make_metrics_se([("r1_a", 1.0, 0.4, 4, "y ~ a"), ("r1_b", 1.5, 0.2, 4, "y ~ b")])
        )
        state.update(_make_metrics_se([("r2_c", 1.2, 0.2, 4, "y ~ c")]))
        table = state.score_table
        assert [r["wflow_id"] for r in table] == ["r1_a", "r1_b", "r2_c"]
        assert [r["round"] for r in table] == [1, 1, 2]
        row = table[0]
        assert row["formula"] == "y ~ a"
        assert row["mean"] == pytest.approx(1.0)
        assert row["std_err"] == pytest.approx(0.2)
        assert row["n"] == 4

    def test_no_std_column_leaves_se_none(self):
        state = IterationState()
        state.update(_make_metrics(["w1", "w2"], values=[1.0, 2.0]))
        assert state.best_se is None
        assert state.n_near_ties is None
        assert state.score_table[0]["std_err"] is None

    def test_se_fields_round_trip(self, tmp_path):
        state = IterationState()
        state.update(
            _make_metrics_se([("r1_a", 1.0, 0.4, 4, "y ~ a"), ("r1_b", 1.1, 0.2, 4, "y ~ b")])
        )
        path = str(tmp_path / "se.json")
        state.save(path)
        loaded = IterationState.load(path)
        assert loaded.best_se == pytest.approx(0.2)
        assert loaded.n_near_ties == 1
        assert loaded.score_table == state.score_table

    def test_legacy_file_has_empty_score_table_and_no_se(self, tmp_path):
        path = tmp_path / "old.json"
        path.write_text(json.dumps({"current_round": 1, "best_metric_history": [1.0]}))
        loaded = IterationState.load(str(path))
        assert loaded.score_table == []
        assert loaded.best_se is None
        assert loaded.n_near_ties is None


# ---------------------------------------------------------------------------
# Data / resample fingerprint (resume spike, 2026-10-02)
# ---------------------------------------------------------------------------


@pytest.fixture
def fp_data():
    import numpy as np

    rng = np.random.default_rng(1)
    return pd.DataFrame({"x": rng.standard_normal(30), "y": rng.standard_normal(30)})


class TestSearchFingerprint:
    def test_identical_inputs_give_identical_fingerprint(self, fp_data):
        from py_rsample import vfold_cv
        from py_workflows.iteration_state import search_fingerprint

        a = search_fingerprint(fp_data, vfold_cv(fp_data, v=5, seed=1))
        b = search_fingerprint(fp_data.copy(), vfold_cv(fp_data, v=5, seed=1))
        assert a == b
        assert a["n_rows"] == 30
        assert a["n_splits"] == 5

    def test_fold_seed_changes_resample_hash_only(self, fp_data):
        from py_rsample import vfold_cv
        from py_workflows.iteration_state import search_fingerprint

        a = search_fingerprint(fp_data, vfold_cv(fp_data, v=5, seed=1))
        b = search_fingerprint(fp_data, vfold_cv(fp_data, v=5, seed=2))
        assert a["data_hash"] == b["data_hash"]
        assert a["resample_hash"] != b["resample_hash"]

    def test_changed_value_changes_data_hash(self, fp_data):
        from py_workflows.iteration_state import search_fingerprint

        changed = fp_data.copy()
        changed.loc[3, "y"] += 1.0
        assert search_fingerprint(fp_data)["data_hash"] != search_fingerprint(changed)["data_hash"]

    def test_without_resamples_resample_fields_are_none(self, fp_data):
        from py_workflows.iteration_state import search_fingerprint

        fp = search_fingerprint(fp_data)
        assert fp["resample_hash"] is None
        assert fp["n_splits"] is None

    def test_fingerprint_is_json_safe(self, fp_data):
        from py_rsample import vfold_cv
        from py_workflows.iteration_state import search_fingerprint

        fp = search_fingerprint(fp_data, vfold_cv(fp_data, v=3, seed=0))
        assert json.loads(json.dumps(fp)) == fp


class TestCheckFingerprint:
    FP = {"n_rows": 30, "n_cols": 2, "data_hash": "aa", "n_splits": 5, "resample_hash": "bb"}

    def test_first_check_stores_fingerprint(self):
        state = IterationState()
        assert state.fingerprint is None
        assert state.check_fingerprint(dict(self.FP)) is True
        assert state.fingerprint == self.FP

    def test_match_returns_true_without_warning(self):
        state = IterationState(fingerprint=dict(self.FP))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert state.check_fingerprint(dict(self.FP)) is True

    def test_mismatch_warns_names_fields_and_adopts_new(self):
        state = IterationState(fingerprint=dict(self.FP))
        new = dict(self.FP, resample_hash="cc", n_rows=31)
        with pytest.warns(UserWarning, match=r"fingerprint.*(n_rows|resample_hash)"):
            assert state.check_fingerprint(new) is False
        assert state.fingerprint == new

    def test_mismatch_raise(self):
        state = IterationState(fingerprint=dict(self.FP))
        with pytest.raises(ValueError, match="resample_hash"):
            state.check_fingerprint(dict(self.FP, resample_hash="cc"), on_mismatch="raise")
        assert state.fingerprint == self.FP

    def test_mismatch_ignore_is_silent(self):
        state = IterationState(fingerprint=dict(self.FP))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert (
                state.check_fingerprint(dict(self.FP, data_hash="zz"), on_mismatch="ignore")
                is False
            )

    def test_invalid_on_mismatch(self):
        with pytest.raises(ValueError, match="on_mismatch"):
            IterationState().check_fingerprint(dict(self.FP), on_mismatch="explode")

    def test_fingerprint_round_trip(self, tmp_path):
        state = IterationState(fingerprint=dict(self.FP))
        path = str(tmp_path / "fp.json")
        state.save(path)
        assert IterationState.load(path).fingerprint == self.FP

    def test_legacy_file_without_fingerprint_adopts_silently(self, tmp_path):
        path = tmp_path / "old.json"
        path.write_text(json.dumps({"current_round": 2, "best_metric_history": [2.0, 1.0]}))
        loaded = IterationState.load(str(path))
        assert loaded.fingerprint is None
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert loaded.check_fingerprint(dict(self.FP)) is True
        assert loaded.fingerprint == self.FP
