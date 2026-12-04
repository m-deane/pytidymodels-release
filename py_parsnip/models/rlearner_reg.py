"""
R-Learner model specification for heterogeneous treatment effect estimation.

Wraps py_causal.meta_learners.RLearner so it can run through py_workflows like
any other model (``add_model(rlearner_reg()).add_formula(...).fit(...)``).

The R-Learner is a Robinson-style orthogonal learner: it cross-fits nuisance
models for the conditional mean outcome and the propensity, forms residuals,
and fits the CATE model by minimising the Neyman-orthogonal R-loss. This makes
the CATE estimate first-order insensitive to nuisance-model errors.

Parameters
----------
base_model : sklearn-compatible regressor or None
    Base learner for the outcome and CATE stages. ``None`` (default) lets the
    engine instantiate a ``GradientBoostingRegressor`` with sensible defaults.
    Stored as ``None`` in ``args`` by default to keep the (frozen) spec
    serialisable; the engine instantiates the learner at fit time.
n_folds : int
    Number of cross-fitting folds for the nuisance estimates (default 2).
propensity_clip : float
    Propensity scores are clipped to ``[propensity_clip, 1 - propensity_clip]``
    to avoid exploding residual weights (default 0.01).
engine : str
    Computational engine (default ``"py_causal"``).
"""

from typing import Any, Optional

from py_parsnip.model_spec import ModelSpec


def rlearner_reg(
    base_model: Optional[Any] = None,
    n_folds: int = 2,
    propensity_clip: float = 0.01,
    engine: str = "py_causal",
) -> ModelSpec:
    """
    Create an R-Learner model specification for treatment effect estimation.

    Note:
        This model uses ``mode="regression"`` (the standard ModelSpec mode)
        rather than a custom ``"causal"`` mode, mirroring ``causal_forest``.
        The causal semantics -- the required binary ``treatment`` column, CATE
        estimation, ATE reporting -- are handled entirely by the ``py_causal``
        engine.

    Args:
        base_model: An sklearn-compatible regressor used for the outcome and
            CATE stages. ``None`` (default) defers to a
            GradientBoostingRegressor instantiated by the engine.
        n_folds: Number of cross-fitting folds for the nuisance estimates
            (default 2; minimum 2 is enforced by the learner).
        propensity_clip: Clip bound for propensity scores (default 0.01).
        engine: Computational engine (default ``"py_causal"``).

    Returns:
        ModelSpec for the R-Learner.

    Examples:
        >>> spec = rlearner_reg()
        >>> spec = rlearner_reg(n_folds=5, propensity_clip=0.05)
    """
    args = {
        "base_model": base_model,
        "n_folds": n_folds,
        "propensity_clip": propensity_clip,
    }

    return ModelSpec(
        model_type="rlearner_reg",
        engine=engine,
        mode="regression",  # Standard mode; causal semantics handled by the engine
        args=args,
    )
