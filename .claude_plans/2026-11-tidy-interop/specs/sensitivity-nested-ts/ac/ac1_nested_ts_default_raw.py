"""AC1: NestedWorkflowFit.sensitivity with no perturb= on a TS panel succeeds; every group
records perturb='raw' (independent oracle: the SensitivityResult.perturb of each group's own fit
called directly)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _fixture import NESTED, TEST

for method, kw in (("pfi", {"n_repeats": 3}), ("ale", {})):
    r = NESTED.sensitivity(TEST, method=method, **kw)
    assert r.perturb == "raw", (method, r.perturb)
    assert set(r.scores["group"]) >= {"A", "B"}, r.scores["group"].unique()
    for g, fit in NESTED.group_fits.items():
        direct = fit.sensitivity(TEST[TEST.grp == g].drop(columns="grp"), method=method, **kw)
        assert direct.perturb == "raw", (g, direct.perturb)
print("AC1 PASS")
