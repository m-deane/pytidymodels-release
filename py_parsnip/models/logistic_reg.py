"""Logistic regression model specification.

sklearn ``LogisticRegression`` engine. ``penalty`` is the tidymodels amount of
regularization (inverse of sklearn ``C``). ``mixture`` is the L1 ratio
(0 = ridge, 1 = lasso, in between = elastic net).
"""

from typing import Optional

from py_parsnip.model_spec import ModelSpec


def logistic_reg(
    penalty: Optional[float] = None,
    mixture: Optional[float] = None,
    engine: str = "sklearn",
) -> ModelSpec:
    """
    Create a logistic regression specification.

    Args:
        penalty: Regularization amount. ``None`` uses sklearn's default ``C=1``.
            ``0`` is unpenalized (a very large ``C``). Positive values map to
            ``C = 1 / penalty``.
        mixture: Elastic-net mixing parameter in ``[0, 1]``. ``0`` (default) is
            L2. Values above 0 select the saga solver so L1 is legal.
        engine: Computational engine. Only ``"sklearn"`` is registered.

    Returns:
        ModelSpec in classification mode.
    """
    args = {}
    if penalty is not None:
        args["penalty"] = penalty
    if mixture is not None:
        args["mixture"] = mixture

    return ModelSpec(
        model_type="logistic_reg",
        engine=engine,
        mode="classification",
        args=args,
    )
