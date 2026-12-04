"""
T-Learner model specification for heterogeneous treatment effect estimation.

Wraps py_causal.meta_learners.TLearner so it can run through py_workflows like
any other model (``add_model(tlearner_reg()).add_formula(...).fit(...)``).

The T-Learner fits separate outcome models for the treated and control groups
and estimates the Conditional Average Treatment Effect (CATE) as the difference
in their predictions: ``CATE(x) = mu_1(x) - mu_0(x)``.

Parameters
----------
base_model : sklearn-compatible regressor or None
    Base learner for the two outcome models. ``None`` (default) lets the
    engine instantiate a ``GradientBoostingRegressor`` with sensible defaults.
    Stored as ``None`` in ``args`` by default to keep the (frozen) spec
    serialisable; the engine instantiates the learner at fit time.
engine : str
    Computational engine (default ``"py_causal"``).
"""

from typing import Any, Optional

from py_parsnip.model_spec import ModelSpec


def tlearner_reg(
    base_model: Optional[Any] = None,
    engine: str = "py_causal",
) -> ModelSpec:
    """
    Create a T-Learner model specification for treatment effect estimation.

    Note:
        This model uses ``mode="regression"`` (the standard ModelSpec mode)
        rather than a custom ``"causal"`` mode, mirroring ``causal_forest``.
        The causal semantics -- the required binary ``treatment`` column, CATE
        estimation, ATE reporting -- are handled entirely by the ``py_causal``
        engine.  Using the standard regression mode ensures the meta-learner
        participates correctly in mode-dependent branching throughout the
        framework.

    Args:
        base_model: An sklearn-compatible regressor used for both outcome
            models. ``None`` (default) defers to a GradientBoostingRegressor
            instantiated by the engine.
        engine: Computational engine (default ``"py_causal"``).

    Returns:
        ModelSpec for the T-Learner.

    Examples:
        >>> spec = tlearner_reg()
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> spec = tlearner_reg(base_model=RandomForestRegressor(n_estimators=50))
    """
    args = {"base_model": base_model}

    return ModelSpec(
        model_type="tlearner_reg",
        engine=engine,
        mode="regression",  # Standard mode; causal semantics handled by the engine
        args=args,
    )
