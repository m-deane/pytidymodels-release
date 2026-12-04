"""AC1: collect_predictions_by_horizon works when VintageCV used date_column='ds', and matches the 'date' run."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from _fixture import DEFAULT, CUSTOM

a = DEFAULT.collect_predictions_by_horizon()
b = CUSTOM.collect_predictions_by_horizon()
assert len(b) == len(a) > 0, (len(a), len(b))
assert "ds" in b.columns, list(b.columns)
pd.testing.assert_frame_equal(a.drop(columns="date").reset_index(drop=True),
                              b.drop(columns="ds").reset_index(drop=True), check_like=True)
print("AC1 PASS")
