"""tidy() for linear_reg, glm-shaped frames, trees, and a few recipe steps."""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import decision_tree, linear_reg, tidy
from py_parsnip.tidy import tidy_coefficients
from py_recipes import recipe, tidy_step


def _frame(n=40, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 2.0 * x1 - x2 + rng.normal(scale=0.1, size=n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def test_linear_reg_tidy_columns_and_sign():
    fit = linear_reg().fit(_frame(), "y ~ x1 + x2")
    table = fit.tidy()
    assert list(table.columns) == ["term", "estimate", "std_error", "statistic", "p_value"]
    by_term = table.set_index("term")["estimate"]
    assert float(by_term["x1"]) > 0
    assert float(by_term["x2"]) < 0
    assert tidy(fit).equals(table)


def test_tidy_coefficients_prefers_t_stat_and_maps_z_stat():
    z_frame = pd.DataFrame(
        {
            "variable": ["x"],
            "coefficient": [1.5],
            "std_error": [0.2],
            "z_stat": [7.5],
            "p_value": [0.01],
        }
    )
    z_tidy = tidy_coefficients(z_frame)
    assert float(z_tidy.loc[0, "statistic"]) == 7.5
    both = z_frame.copy()
    both["t_stat"] = [3.0]
    assert float(tidy_coefficients(both).loc[0, "statistic"]) == 3.0


def test_decision_tree_tidy_reports_importances():
    fit = decision_tree(tree_depth=3).fit(_frame(), "y ~ x1 + x2")
    table = fit.tidy()
    assert set(table["term"]) >= {"x1", "x2"}
    assert float(table["estimate"].sum()) == pytest.approx(1.0)


def test_recipe_tidy_pca_normalize_center_scale():
    data = _frame()
    pca = recipe().step_pca(columns=["x1", "x2"], num_comp=1).prep(data)
    loadings = tidy_step(pca.prepared_steps[0])
    assert set(loadings["term"]) == {"PC1:x1", "PC1:x2"}
    assert np.isfinite(loadings["estimate"]).all()

    normalized = recipe().step_normalize(columns=["x1"]).prep(data)
    norms = tidy_step(normalized.prepared_steps[0])
    assert {"x1:mean", "x1:scale"} <= set(norms["term"])

    centered = recipe().step_center(columns=["x1"]).prep(data)
    centers = tidy_step(centered.prepared_steps[0])
    assert list(centers["term"]) == ["x1"]
    assert float(centers["estimate"].iloc[0]) == pytest.approx(float(data["x1"].mean()))

    scaled = recipe().step_scale(columns=["x2"]).prep(data)
    scales = tidy_step(scaled.prepared_steps[0])
    assert list(scales["term"]) == ["x2"]
    assert float(scales["estimate"].iloc[0]) == pytest.approx(float(data["x2"].std()))


def test_tidy_step_rejects_unknown_prepared_step():
    data = pd.DataFrame({"x1": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 1.0, 1.0, 1.0]})
    fitted = recipe().step_log(columns=["x1"], offset=1.0).prep(data)
    with pytest.raises(TypeError, match="PreparedStepPCA"):
        tidy_step(fitted.prepared_steps[0])


def test_tidy_rejects_non_fit():
    with pytest.raises(TypeError, match="extract_outputs"):
        tidy(object())
