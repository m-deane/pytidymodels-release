"""Quadratic Discriminant Analysis classification model specification."""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def discrim_quad(
    regularization: Optional[float] = None,
    engine: str = "sklearn",
) -> ModelSpec:
    """
    Create a Quadratic Discriminant Analysis (QDA) model specification.

    QDA fits a Gaussian density to each class with its own covariance matrix,
    which yields quadratic decision boundaries. It mirrors R's
    ``discrim::discrim_quad()``.

    Parameters
    ----------
    regularization : float, optional
        Amount of per-class covariance regularization, in ``[0, 1]``. Maps to
        sklearn's ``reg_param``: each class covariance is replaced by
        ``(1 - reg_param) * S + reg_param * I``. Default: None -> sklearn's own
        default of ``reg_param=0.0`` (no regularization).

        Regularization is the usual remedy when a class has fewer observations
        than predictors and its covariance matrix is singular (sklearn emits a
        "variables are collinear" warning in that case).
    engine : str, default="sklearn"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for quadratic discriminant analysis.

    Examples
    --------
    >>> from py_parsnip import discrim_quad
    >>> spec = discrim_quad()
    >>> spec = discrim_quad(regularization=0.1)
    """
    args = {}
    if regularization is not None:
        args["regularization"] = regularization

    return ModelSpec(
        model_type="discrim_quad",
        engine=engine,
        mode="classification",
        args=args,
    )
