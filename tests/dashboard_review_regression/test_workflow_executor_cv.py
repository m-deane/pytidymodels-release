"""H-P3-1 regression test — CV-metrics pass must be opt-in.

Phase 3 walkthrough: a 10-group linear_reg nested fit (no tunables) took
~3 min because the CV-metrics pass ran by default. The executor's new
should_run_cv_metrics() helper encodes the gating rule; this test pins
the contract.
"""

import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parents[2] / "react-dashboard" / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


def test_cv_skipped_when_no_tunables_and_not_requested():
    """Plain nested fit (no tunables) → CV pass should NOT run.

    Uses vfold_cv rather than time_series_cv: time_series_cv has its own
    documented walk-forward-validation carve-out (see should_run_cv_metrics)
    that intentionally runs even without tunables, covered separately by
    test_cv_runs_when_user_explicitly_enables and friends.
    """
    from services.workflow_executor import should_run_cv_metrics

    cv = {"type": "vfold_cv", "v": 5}
    assert should_run_cv_metrics(cv, has_tunable_params=False) is False


def test_cv_runs_when_tunables_present():
    """Tuning requires CV — must run regardless of flags."""
    from services.workflow_executor import should_run_cv_metrics

    cv = {"type": "vfold_cv", "v": 5}
    assert should_run_cv_metrics(cv, has_tunable_params=True) is True


def test_cv_runs_when_user_explicitly_enables():
    from services.workflow_executor import should_run_cv_metrics

    cv = {"type": "time_series_cv", "v": 5, "enabled": True}
    assert should_run_cv_metrics(cv, has_tunable_params=False) is True


def test_cv_runs_when_include_cv_metrics_flag_set():
    from services.workflow_executor import should_run_cv_metrics

    cv = {"type": "time_series_cv", "v": 5, "include_cv_metrics": True}
    assert should_run_cv_metrics(cv, has_tunable_params=False) is True


def test_cv_skipped_when_no_type_configured():
    from services.workflow_executor import should_run_cv_metrics

    cv = {}
    assert should_run_cv_metrics(cv, has_tunable_params=False) is False
    # Even if tunables present, no cv.type means no CV.
    assert should_run_cv_metrics(cv, has_tunable_params=True) is False


def test_cv_enabled_false_always_wins():
    """enabled=False overrides every other flag."""
    from services.workflow_executor import should_run_cv_metrics

    cv = {
        "type": "time_series_cv",
        "v": 5,
        "enabled": False,
        "include_cv_metrics": True,
    }
    assert should_run_cv_metrics(cv, has_tunable_params=True) is False


def test_cv_accepts_cv_type_alias():
    """The legacy key `cv_type` should be recognised."""
    from services.workflow_executor import should_run_cv_metrics

    cv = {"cv_type": "vfold_cv", "v": 5, "enabled": True}
    assert should_run_cv_metrics(cv, has_tunable_params=False) is True


def test_cv_runs_when_tuning_method_is_fit_resamples():
    """Explicit tuning_method='fit_resamples' asks for CV-only evaluation."""
    from services.workflow_executor import should_run_cv_metrics

    cv = {"type": "vfold_cv", "v": 5}
    assert (
        should_run_cv_metrics(cv, has_tunable_params=False, tuning_method="fit_resamples") is True
    )
    # Case-insensitive / alias accepted.
    assert should_run_cv_metrics(cv, has_tunable_params=False, tuning_method="resamples") is True


def test_cv_skipped_when_tuning_method_is_none():
    from services.workflow_executor import should_run_cv_metrics

    cv = {"type": "vfold_cv", "v": 5}
    assert should_run_cv_metrics(cv, has_tunable_params=False, tuning_method="none") is False
