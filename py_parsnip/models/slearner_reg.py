"""
S-Learner model specification for heterogeneous treatment effect estimation.

Wraps py_causal.meta_learners.SLearner so it can run through py_workflows like
any other model (``add_model(slearner_reg()).add_formula(...).fit(...)``).

The S-Learner fits a single outcome model with the treatment indicator as an
additional feature and estimates the CATE by toggling that indicator:
``CATE(x) = mu(x, T=1) - mu(x, T=0)``.

Parameters
----------
base_model : sklearn-compatible regressor or None
    Base learner for the single outcome model. ``None`` (default) lets the
    engine instantiate a ``GradientBoostingRegressor`` with sensible defaults.
    Stored as ``None`` in ``args`` by default to keep the (frozen) spec
    serialisable; the engine instantiates the learner at fit time.
engine : str
    Computational engine (default ``"py_causal"``).
"""

from typing import Any, Optional

from py_parsnip.model_spec import ModelSpec


def slearner_reg(
    base_model: Optional[Any] = None,
    engine: str = "py_causal",
) -> ModelSpec:
    """
    Create an S-Learner model specification for treatment effect estimation.

    Note:
        This model uses ``mode="regression"`` (the standard ModelSpec mode)
        rather than a custom ``"causal"`` mode, mirroring ``causal_forest``.
        The causal semantics -- the required binary ``treatment`` column, CATE
        estimation, ATE reporting -- are handled entirely by the ``py_causal``
        engine.

    Args:
        base_model: An sklearn-compatible regressor used for the single
            outcome model. ``None`` (default) defers to a
            GradientBoostingRegressor instantiated by the engine.
        engine: Computational engine (default ``"py_causal"``).

    Returns:
        ModelSpec for the S-Learner.

    Examples:
        >>> spec = slearner_reg()
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> spec = slearner_reg(base_model=RandomForestRegressor(n_estimators=50))
    """
    args = {"base_model": base_model}

    return ModelSpec(
        model_type="slearner_reg",
        engine=engine,
        mode="regression",  # Standard mode; causal semantics handled by the engine
        args=args,
    )
