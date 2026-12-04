"""S1: one as-of job on GDIST FVM files, uploaded the way the Signals tab uploads them.

The job runs through ``run_job`` exactly as ``POST /api/signals/asof/run`` does
with ``data_source="upload"``: a two-plant fundamentals file and a curve file,
both from the repository generator. Real fits throughout.

Checked on the finished job:

* each candidate is scored on every tuning as-of date, not on a thinned subset;
* the assumptions shown with the result describe the uploaded data: they say
  the file was averaged to months, and they do not call the data generated.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import signals_gdist  # noqa: E402
from services import asof_signal_service as svc  # noqa: E402

N_SAMPLES = 1080  # 36 months of daily rows per plant
MIN_TRAIN_MONTHS = 14
HORIZONS = set(range(1, svc.MAX_HORIZON + 1))


@pytest.fixture(scope="module")
def job():
    fundamentals, curve = signals_gdist.upload_frames(N_SAMPLES, seed=7)
    cfg = svc.AsofConfig(data_source="upload", min_train_months=MIN_TRAIN_MONTHS, n_jobs=2)
    result, _figures = svc.run_job(cfg, fundamentals=fundamentals, curve=curve)
    return result


@pytest.fixture(scope="module")
def variant(job):
    """The uploaded variant: 36 months with a 14-month first window is 17 as-of dates, 12 of them tuning."""
    assert list(job["variants"]) == ["uploaded"]
    uploaded = job["variants"]["uploaded"]
    assert uploaded["groups"] == ["GOE_MED", "GOE_NW"]
    assert (uploaded["n_asof_dates"], uploaded["n_tuning_asof"], uploaded["n_holdout_asof"]) == (
        17,
        12,
        5,
    )
    return uploaded


@pytest.mark.parametrize("candidate", ["baseline", "ridge"])
def test_candidate_is_scored_on_every_tuning_as_of_date(variant, candidate):
    n_tuning = variant["n_tuning_asof"]
    n_groups = len(variant["groups"])
    errors = {
        r["horizon"]: r["n"] for r in variant["error_by_horizon"] if r["candidate"] == candidate
    }
    assert errors == {
        h: n_tuning * n_groups for h in HORIZONS
    }, f"{candidate}: predictions per horizon {errors}, expected {n_tuning} as-of dates x {n_groups} plants"
    as_of = {
        r["horizon"]: r["n_asof"]
        for r in variant["direction_by_horizon"]
        if r["candidate"] == candidate
    }
    assert as_of == {h: n_tuning for h in HORIZONS}


def test_assumptions_describe_the_uploaded_data(job):
    assumptions = " ".join(job["assumptions"]).lower()
    assert "averaged to months" in assumptions, job["assumptions"]
    assert "generated data is synthetic" not in assumptions
    assert "planted signal exists by construction" not in assumptions
