"""AC3: diebold_mariano_test works with date_column='ds' and gives the same statistic and p-value as the 'date' run."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import math
from _fixture import DEFAULT, CUSTOM, IDS

a = DEFAULT.diebold_mariano_test(IDS[0], IDS[1])
b = CUSTOM.diebold_mariano_test(IDS[0], IDS[1])
for k in ("statistic", "p_value", "n_obs"):
    assert math.isclose(float(a[k]), float(b[k]), rel_tol=1e-12), (k, a[k], b[k])
print("AC3 PASS")
