"""
Causal Forest model specification.

Wraps econml's CausalForestDML for heterogeneous treatment effect estimation.
econml is an optional dependency; the model spec is always importable but
will raise ImportError on fit if econml is not installed.

Parameters:
- n_estimators: Number of trees in the causal forest (default 200)
- max_depth: Maximum tree depth (default None = unlimited)
- min_samples_leaf: Minimum samples per leaf (default 5)
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def causal_forest(
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    min_samples_leaf: int = 5,
    engine: str = "econml",
) -> ModelSpec:
    """
    Create a causal forest model specification for treatment effect estimation.

    Uses econml's CausalForestDML (Double Machine Learning) to estimate
    heterogeneous treatment effects via a causal forest.

    Note:
        This model uses ``mode="regression"`` (the standard ModelSpec mode) rather
        than a custom ``"causal"`` mode.  The causal semantics -- treatment column,
        CATE estimation, etc. -- are handled entirely by the econml engine.
        Using the standard regression mode ensures causal_forest participates
        correctly in mode-dependent branching throughout the framework (e.g.,
        metric selection, WorkflowSet filtering).

    Args:
        n_estimators: Number of trees in the forest (default 200).
        max_depth: Maximum depth of each tree. None means unlimited.
        min_samples_leaf: Minimum number of samples at each leaf (default 5).
        engine: Computational engine (default "econml").

    Returns:
        ModelSpec for causal forest.

    Examples:
        >>> spec = causal_forest()
        >>> spec = causal_forest(n_estimators=500, max_depth=10)
    """
    args = {
        "n_estimators": n_estimators,
        "min_samples_leaf": min_samples_leaf,
    }
    if max_depth is not None:
        args["max_depth"] = max_depth

    return ModelSpec(
        model_type="causal_forest",
        engine=engine,
        mode="regression",  # Use standard mode; causal semantics handled by the engine
        args=args,
    )
