"""Review-428: runs_test returns two rows and must declare itself not rankable."""

import numpy as np
import pandas as pd

from py_yardstick import runs_test


def test_runs_test_declares_not_rankable():
    assert getattr(runs_test, "rankable", True) is False
    assert getattr(runs_test, "direction", None) is None
    out = runs_test(pd.Series(np.random.default_rng(0).normal(size=100)))
    assert tuple(out["metric"]) == runs_test.output_metrics
