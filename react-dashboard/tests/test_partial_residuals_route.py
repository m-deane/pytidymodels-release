"""POST /api/results/partial-residuals matches the shared helper."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from py_parsnip import decision_tree, linear_reg  # noqa: E402
from py_visualize.partial_residuals import partial_residuals  # noqa: E402
from py_workflows import workflow  # noqa: E402


def _frame(seed, n=36):
    rng = np.random.default_rng(seed)
    price = np.linspace(2.0, 9.0, n)
    promo = rng.normal(size=n)
    temp = np.linspace(10.0, 20.0, n)
    sales = 2.5 * price + 0.3 * promo + rng.normal(scale=0.05, size=n)
    return pd.DataFrame({"price": price, "promo": promo, "temp": temp, "sales": sales})


def _linear(frame):
    return workflow().add_formula("sales ~ price + promo + temp").add_model(linear_reg()).fit(frame)


def test_two_linear_models_match_the_helper(monkeypatch):
    from api.routes.results import ComparePartialResidualsRequest, compare_partial_residuals

    frame_a = _frame(1)
    frame_b = _frame(2)
    fit_a = _linear(frame_a)
    fit_b = _linear(frame_b)
    monkeypatch.setattr(
        "api.routes.results._load_fitted_workflows",
        lambda job_id: {"linear_a": fit_a, "linear_b": fit_b},
    )

    response = compare_partial_residuals(
        ComparePartialResidualsRequest(
            job_id="job1",
            model_ids=["linear_a", "linear_b"],
            term="price",
            split="train",
        )
    )

    assert response.split == "train"
    assert response.term == "price"
    assert [panel.model_id for panel in response.panels] == ["linear_a", "linear_b"]
    for panel, fit, frame in (
        (response.panels[0], fit_a, frame_a),
        (response.panels[1], fit_b, frame_b),
    ):
        expected = partial_residuals(fit, frame, term="price", split="train")
        assert panel.error is None
        assert panel.n == len(expected)
        assert panel.n_available == len(expected)
        assert panel.sampled is False
        assert panel.split == "train"
        got_x = [point.x for point in panel.points]
        got_y = [point.partial_residual for point in panel.points]
        np.testing.assert_allclose(got_x, expected["x"].to_numpy())
        np.testing.assert_allclose(got_y, expected["partial_residual"].to_numpy())
        assert len(panel.smoother_x) == len(panel.smoother_y)
        assert len(panel.smoother_x) > 0


def test_tree_panel_explains_the_missing_additive_term(monkeypatch):
    from api.routes.results import ComparePartialResidualsRequest, compare_partial_residuals

    frame = _frame(3, n=40)
    fit = (
        workflow()
        .add_formula("sales ~ price + promo + temp")
        .add_model(decision_tree(tree_depth=2))
        .fit(frame)
    )
    monkeypatch.setattr(
        "api.routes.results._load_fitted_workflows",
        lambda job_id: {"tree": fit},
    )
    response = compare_partial_residuals(
        ComparePartialResidualsRequest(job_id="job1", model_ids=["tree"], term="price")
    )
    assert response.panels[0].points == []
    assert "additive" in response.panels[0].error


def test_missing_fit_is_404(monkeypatch):
    from api.routes.results import ComparePartialResidualsRequest, compare_partial_residuals

    monkeypatch.setattr("api.routes.results._load_fitted_workflows", lambda job_id: None)
    with pytest.raises(HTTPException) as caught:
        compare_partial_residuals(
            ComparePartialResidualsRequest(job_id="job1", model_ids=["linear_a"], term="price")
        )
    assert caught.value.status_code == 404
