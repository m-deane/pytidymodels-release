"""S1: the Signals form's three tables, built from the GDIST FVM generator.

One plant of the generator becomes the long vintage table, the forward curve
and the settlements the Signals tab asks for. ``run_signals`` refits a linear
model at each of the 24 forecast dates, point in time, exactly as
``POST /api/signals/run`` does.

The summary card prints the assessment (its confidence among other fields) and,
underneath, the report's key findings. Both describe "the signal", so a key
finding must not state a different confidence from the one shown above it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import signals_gdist  # noqa: E402
from services import signals_service as svc  # noqa: E402

DRIVERS = [
    "diesel_crack",
    "brent",
    "crude_inventory_days",
    "refinery_utilization",
    "seasonal_factor",
]


@pytest.fixture(scope="module")
def result():
    tables = signals_gdist.three_tables(DRIVERS)
    dataset = svc.build_dataset(
        tables["fundamentals"],
        tables["forwards"],
        tables["settlements"],
        signals_gdist.TARGET,
        DRIVERS,
        "spread",
    )
    dates = [f"{d:%Y-%m-%d}" for d in svc.list_vintages(dataset)[-24:]]
    assert len(dates) == 24
    _panel, out = svc.run_signals(dataset, dates, "linear_reg")
    # A real run: 24 complete cohorts and finite divergences on every row.
    assert out["n_complete_cohorts"] == 24
    assert np.isfinite(out["panel"]["divergence"].to_numpy(dtype=float)).all()
    return out


def test_key_findings_state_the_same_confidence_as_the_assessment(result):
    shown = str(result["assessment"]["confidence"]).lower()
    stated = [
        (finding, match.group(1).lower())
        for finding in result["key_findings"]
        for match in re.finditer(r"confidence:\s*([a-z_]+)", finding, flags=re.IGNORECASE)
    ]
    differing = [finding for finding, confidence in stated if confidence != shown]
    assert not differing, (
        f"the summary shows confidence '{shown}' for {result['assessed_period']}, "
        f"but a key finding under it says: {differing}"
    )
