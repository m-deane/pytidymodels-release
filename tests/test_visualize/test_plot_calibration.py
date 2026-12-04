"""plot_calibration is a public plot, same as the other plot_* helpers."""

import numpy as np
import pandas as pd

from py_visualize import plot_calibration


def test_reliability_diagram_has_diagonal_and_observed():
    truth = np.arange(1, 13, dtype=float)
    preds = pd.DataFrame(
        {
            ".pred_q10": truth - 1,
            ".pred_q50": truth,
            ".pred_q90": truth + 1,
        }
    )
    fig = plot_calibration(truth, preds, plot_type="reliability")
    names = [trace.name for trace in fig.data]
    assert "perfect" in names
    assert "observed" in names
    perfect = next(trace for trace in fig.data if trace.name == "perfect")
    assert list(perfect.x) == [0, 1]
    assert list(perfect.y) == [0, 1]
    assert fig.layout.xaxis.title.text == "Nominal level"
