"""AC1: on a raw-path TS fit, pfi and ale with no perturb= succeed and record perturb='raw'."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from _fixture import TS_FIT, TEST

for method, kw in (("pfi", {"n_repeats": 3}), ("ale", {})):
    r = TS_FIT.sensitivity(TEST, method=method, **kw)
    assert r.perturb == "raw", (method, r.perturb)
    assert len(r.scores) > 0, method
print("AC1 PASS")
