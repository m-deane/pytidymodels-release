"""AC2: compute_horizon_metrics works with date_column='ds' and equals the 'date' run."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from _fixture import DEFAULT, CUSTOM

a = DEFAULT.compute_horizon_metrics().reset_index(drop=True)
b = CUSTOM.compute_horizon_metrics().reset_index(drop=True)
assert len(a) > 0
pd.testing.assert_frame_equal(a, b, check_like=True)
print("AC2 PASS")
