"""Panel leads stay inside each group.

``Recipe.step_lead(..., group_by=)`` must forward the key to ``StepLead``.
A lead of 1 on an interleaved two-group panel leaves the last row of each
group missing, and the first row of the second group does not take the next
value from the first group.
"""

import pandas as pd

from py_recipes import recipe


def test_lead_does_not_cross_groups():
    # Interleaved so an ungrouped shift(-1) would write group A's next value
    # (2.0) onto the first row of group B.
    panel = pd.DataFrame(
        {
            "store": ["A", "B", "A", "B"],
            "demand": [1.0, 10.0, 2.0, 20.0],
        }
    )
    baked = recipe().step_lead(["demand"], leads=[1], group_by="store").prep(panel).bake(panel)
    lead = baked["lead_demand_lead_1"]
    group_a = lead[baked["store"] == "A"].tolist()
    group_b = lead[baked["store"] == "B"].tolist()

    assert pd.isna(group_a[-1])
    assert pd.isna(group_b[-1])
    assert group_a[0] == 2.0
    assert group_b[0] == 20.0
    assert group_b[0] != 2.0
