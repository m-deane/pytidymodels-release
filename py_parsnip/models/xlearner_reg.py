"""
X-Learner model specification for heterogeneous treatment effect estimation.

Wraps py_causal.meta_learners.XLearner so it can run through py_workflows like
any other model (``add_model(xlearner_reg()).add_formula(...).fit(...)``).

The X-Learner is a two-stage cross-learner: it fits outcome models, imputes
treatment effects per group, fits CATE models on those imputed effects, then
combines them via propensity-score weighting.

Parameters
----------
base_model : sklearn-compatible regressor or None
    Base learner for the outcome and CATE stages. ``None`` (default) lets the
    engine instantiate a ``GradientBoostingRegressor`` with sensible defaults.
    Stored as ``None`` in ``args`` by default to keep the (frozen) spec
    serialisable; the engine instantiates the learner at fit time.
engine : str
    Computational engine (default ``"py_causal"``).
"""

from typing import Any, Optional

from py_parsnip.model_spec import ModelSpec


def xlearner_reg(
    base_model: Optional[Any] = None,
    engine: str = "py_causal",
) -> ModelSpec:
    """
    Create an X-Learner model specification for treatment effect estimation.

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
        engine: Computational engine (default ``"py_causal"``).

    Returns:
        ModelSpec for the X-Learner.

    Examples:
        >>> spec = xlearner_reg()
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> spec = xlearner_reg(base_model=RandomForestRegressor(n_estimators=50))
    """
    args = {"base_model": base_model}

    return ModelSpec(
        model_type="xlearner_reg",
        engine=engine,
        mode="regression",  # Standard mode; causal semantics handled by the engine
        args=args,
    )
