"""signals_service._metric_record: a scored-but-undefined metric reports defined=False with its n."""

import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from services import signals_service  # noqa: E402


def test_undefined_value_keeps_its_cohort_count():
    rec = signals_service._metric_record(
        {"metric": "signal_ic", "value": float("nan"), "n": 14, "horizon": 1}
    )
    assert rec["defined"] is False and rec["n"] == 14 and rec["horizon"] == 1
    assert math.isnan(rec["value"])


def test_defined_value_is_flagged_defined():
    rec = signals_service._metric_record({"metric": "signal_ic", "value": 0.25, "n": 14})
    assert rec == {"metric": "signal_ic", "value": 0.25, "n": 14, "defined": True}


def test_accepts_a_dataframe_row():
    frame = pd.DataFrame([{"metric": "convergence_hit_rate", "value": 0.5, "n": 9, "horizon": 2}])
    rec = signals_service._metric_record(frame.iloc[0])
    assert rec["defined"] is True and rec["n"] == 9 and rec["horizon"] == 2
