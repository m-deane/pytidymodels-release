# audit_resamples cookbook

Chapter 91 is the long walkthrough: [purged, combinatorial and walk-forward resampling](../chapters/91-purged-and-combinatorial-cv.md). This page is the short twin. It keeps the same names and the same warning.

`audit_resamples` reads the folds you already built. `walk_forward_cv` scores one cross-section per rebalance date. An integer `rebalance` keeps that panel short. `combinatorial_purged_cv` splits the unique dates into contiguous groups and holds some groups out. Pass `target_horizon` as the number of rows the label spans. With `embargo=0` the nearest training row sits against the assessment block, so a horizon of 5 rows is too close. A finding's `.code` is then `insufficient_gap`.

The fence below calls both splitters and `audit_resamples` on a 12-date panel with two symbols. It does not fit a model. Adjust the panel only if a splitter returns no folds. Keep `embargo=0` and `target_horizon=5`.

```python
import pandas as pd
from py_rsample import audit_resamples, combinatorial_purged_cv, walk_forward_cv

dates = pd.date_range("2024-01-01", periods=12, freq="D")
panel = pd.DataFrame(
    {
        "date": list(dates.repeat(2)),
        "symbol": ["A", "B"] * len(dates),
        "y": list(range(len(dates) * 2)),
    }
)
walk = walk_forward_cv(panel, "date", rebalance=4, embargo=0, min_train=2)
combo = combinatorial_purged_cv(panel, "date", n_groups=4, k_test=1, horizon=0, embargo=0)
for splits in (walk, combo):
    audit = audit_resamples(splits, date_column="date", target_horizon=5)
    assert any(finding.code == "insufficient_gap" for finding in audit.findings)
```
