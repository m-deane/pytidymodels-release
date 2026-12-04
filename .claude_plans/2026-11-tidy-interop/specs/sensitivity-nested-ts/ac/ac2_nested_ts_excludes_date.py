"""AC2: date is never a scored feature in nested TS pfi/oat/pdp; x is, in both groups."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _fixture import NESTED, TEST

for method, kw in (("pfi", {"n_repeats": 3}), ("oat", {}), ("pdp", {})):
    r = NESTED.sensitivity(TEST, method=method, **kw)
    s = r.scores
    s = s[s["group"].isin(["A", "B"])]
    feats = set(s["feature"])
    assert "date" not in feats, (method, feats)
    for g in ("A", "B"):
        assert "x" in set(s[s["group"] == g]["feature"]), (method, g)
print("AC2 PASS")
