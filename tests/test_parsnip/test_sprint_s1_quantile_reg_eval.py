"""Sprint S1: quantile_reg.extract_outputs must include evaluate() test rows/stats."""

import numpy as np
import pandas as pd

from py_parsnip import quantile_reg


def test_quantile_reg_evaluate_adds_test_rows_and_stats():
    rng = np.random.default_rng(1)
    d = pd.DataFrame({"x1": rng.normal(size=150), "x2": rng.normal(size=150)})
    d["y"] = 2 * d.x1 - d.x2 + rng.normal(scale=0.5, size=150) + 10
    train, test = d.iloc[:120], d.iloc[120:]
    fit = quantile_reg(quantile=0.5).fit(train, "y ~ x1 + x2").evaluate(test)
    outputs, _, stats = fit.extract_outputs()
    assert (outputs["split"] == "test").sum() == 30
    t = outputs[outputs["split"] == "test"]
    np.testing.assert_allclose(t["actuals"].to_numpy(), test["y"].to_numpy())
    np.testing.assert_allclose(t["residuals"], t["actuals"] - t["fitted"])
    assert {"rmse", "pinball_loss"} <= set(stats.loc[stats["split"] == "test", "metric"])
