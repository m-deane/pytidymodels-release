"""Review 428: influence_diagnostics must refuse every penalised sklearn linear_reg fit.

The OLS hat matrix X(X'X)^-1X' is not the hat matrix of a Ridge/Lasso/ElasticNet fit
(Ridge's is 11'/n + Xc(Xc'Xc + alpha I)^-1 Xc'), so presenting OLS leverage, Cook's D
or studentized residuals for those fits would be wrong. These tests lock the refusal in
for all three penalised estimators, directly and through a WorkflowFit, and check that
the refusal is not vacuous: the OLS leverage really differs from the ridge hat diagonal.
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg
from py_workflows import workflow
from py_yardstick import influence_diagnostics


@pytest.fixture
def data():
    rng = np.random.default_rng(428)
    n = 60
    d = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    d["y"] = 1.0 + 2.0 * d["x1"] - d["x2"] + rng.normal(size=n)
    return d


@pytest.mark.parametrize(
    "penalty,mixture,cls",
    [(5.0, 0.0, "Ridge"), (0.5, 1.0, "Lasso"), (0.5, 0.5, "ElasticNet")],
)
def test_penalised_sklearn_fit_refused(data, penalty, mixture, cls):
    fit = (
        linear_reg(penalty=penalty, mixture=mixture).set_engine("sklearn").fit(data, "y ~ x1 + x2")
    )
    assert fit.fit_data["model_class"] == cls
    with pytest.raises(NotImplementedError, match="Penalised"):
        influence_diagnostics(fit)


@pytest.mark.parametrize("penalty,mixture", [(5.0, 0.0), (0.5, 1.0), (0.5, 0.5)])
def test_penalised_workflow_fit_refused(data, penalty, mixture):
    wf_fit = (
        workflow()
        .add_formula("y ~ x1 + x2")
        .add_model(linear_reg(penalty=penalty, mixture=mixture).set_engine("sklearn"))
        .fit(data)
    )
    with pytest.raises(NotImplementedError, match="Penalised"):
        influence_diagnostics(wf_fit)


def test_unpenalised_sklearn_matches_direct_ols_hat(data):
    fit = linear_reg().set_engine("sklearn").fit(data, "y ~ x1 + x2")
    res = influence_diagnostics(fit)
    X = np.column_stack([np.ones(len(data)), data[["x1", "x2"]].to_numpy()])
    H = X @ np.linalg.solve(X.T @ X, X.T)
    np.testing.assert_allclose(res["leverage"].to_numpy(), np.diag(H), atol=1e-10)


def test_ols_leverage_is_not_the_ridge_hat(data):
    """The refusal guards a real difference: OLS leverage != ridge hat diagonal."""
    alpha = 5.0
    X = data[["x1", "x2"]].to_numpy()
    ols = influence_diagnostics(X, data["y"], add_intercept=True)["leverage"].to_numpy()
    Xc = X - X.mean(axis=0)
    H_ridge = np.full((len(X), len(X)), 1.0 / len(X)) + Xc @ np.linalg.solve(
        Xc.T @ Xc + alpha * np.eye(2), Xc.T
    )
    assert np.abs(ols - np.diag(H_ridge)).max() > 1e-3
