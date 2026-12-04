import numpy as np
import pandas as pd
import pytest

from py_yardstick import crps_from_quantiles, quantile_score, quantile_score_grid, pinball_loss
from ._gas import germany, ols_errors


def test_known_answer():
    # one obs y=0; q10=-1, q50=0, q90=2 -> pinball: .1*... y-q=1 ->0.1; 0; y-q=-2 -> (0.9-1)*-2=0.2
    q = pd.DataFrame({".pred_q10": [-1.0], ".pred_q50": [0.0], ".pred_q90": [2.0]})
    g = quantile_score_grid([0.0], q)
    assert g["value"].tolist() == pytest.approx([0.1, 0.0, 0.2])
    assert crps_from_quantiles([0.0], q)["value"].iloc[0] == pytest.approx(2 * 0.1)


def test_real_data_matches_pinball_average():
    df = germany()
    y, pred = ols_errors(df, ["temperature", "lag7"])
    resid = df[df["date"] < "2022-01-01"]
    alphas = [0.1, 0.25, 0.5, 0.75, 0.9]
    # empirical train-residual quantiles shifted onto the test mean forecast
    tr_y, tr_pred = ols_errors(df.assign(date=df["date"]), ["temperature", "lag7"])
    rq = np.quantile(y - pred, alphas)
    q = pd.DataFrame({f".pred_q{int(a*100)}": pred + r for a, r in zip(alphas, rq)})
    manual = np.mean(
        [
            pinball_loss(pd.Series(y), q[c], quantile=a)["value"].iloc[0]
            for a, c in zip(alphas, q.columns)
        ]
    )
    assert crps_from_quantiles(y, q)["value"].iloc[0] == pytest.approx(2 * manual, rel=1e-9)
    assert quantile_score(pd.Series(y), q)["value"].iloc[0] == pytest.approx(manual, rel=1e-9)
