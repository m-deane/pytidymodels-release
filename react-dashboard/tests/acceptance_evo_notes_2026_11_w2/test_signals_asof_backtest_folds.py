"""S1: the as-of workflow backtests its candidates on the tuning as-of dates only.

The Signals tab says the candidates are backtested on the first 75% of as-of
dates and that the last 25% is the holdout. For the generator's default panel
(1,800 daily rows per plant, 18-month first training window) that is 27 monthly
as-of dates up to 2023-08-01 and 10 holdout dates after it.

The candidate backtest must therefore have one fold per tuning as-of month and
no fold whose as-of date lies in the holdout. A fold after the cutoff lets the
holdout decide which model is chosen.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import signals_gdist  # noqa: E402,F401  (puts the backend on sys.path)
from services import asof_signal_service as svc  # noqa: E402


@pytest.fixture(scope="module")
def default_design():
    """As-of dates of the dashboard's default request, and the backtest folds built for them."""
    cfg = svc.AsofConfig()
    inputs = svc.inputs_from_generator(
        "planted", cfg.planted_strength, cfg.seed, cfg.n_samples, cfg.n_groups, cfg.noise_scale
    )
    group = sorted(inputs.monthly)[0]
    months = list(inputs.monthly[group]["date"])
    initial = cfg.min_train_months
    as_of_dates = months[initial - 1 : len(months) - svc.MAX_HORIZON]
    n_tuning = int(np.floor(len(as_of_dates) * svc.TUNING_FRACTION))
    table = svc.build_vintage_table(inputs.monthly[group], inputs.features, cfg.seed)
    cv = svc.make_cv(table, initial, n_tuning)
    fold_dates = [pd.Timestamp(getattr(split, "split", split).vintage_date) for split in cv.splits]
    # The dashboard's own summary line for this request: 37 as-of dates, 27 tuning up to 2023-08-01.
    assert (len(as_of_dates), n_tuning) == (37, 27)
    assert pd.Timestamp(as_of_dates[n_tuning - 1]) == pd.Timestamp("2023-08-01")
    return {"as_of_dates": as_of_dates, "n_tuning": n_tuning, "fold_dates": fold_dates}


def test_backtest_has_one_fold_per_tuning_as_of_month(default_design):
    tuning_dates = [
        pd.Timestamp(d) for d in default_design["as_of_dates"][: default_design["n_tuning"]]
    ]
    assert default_design["fold_dates"] == tuning_dates, (
        f"expected {len(tuning_dates)} monthly folds from {tuning_dates[0]:%Y-%m} to "
        f"{tuning_dates[-1]:%Y-%m}, got {len(default_design['fold_dates'])}: "
        f"{[f'{d:%Y-%m}' for d in default_design['fold_dates']]}"
    )


def test_no_backtest_fold_has_an_as_of_date_in_the_holdout(default_design):
    cutoff = pd.Timestamp(default_design["as_of_dates"][default_design["n_tuning"] - 1])
    late = [f"{d:%Y-%m-%d}" for d in default_design["fold_dates"] if d > cutoff]
    assert (
        not late
    ), f"folds after the tuning cutoff {cutoff:%Y-%m-%d} (holdout as-of dates): {late}"
