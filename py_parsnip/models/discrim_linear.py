"""Linear Discriminant Analysis classification model specification."""

from typing import Optional, Union
from py_parsnip.model_spec import ModelSpec


def discrim_linear(
    penalty: Optional[float] = None,
    regularization_method: Optional[str] = None,
    engine: str = "sklearn",
) -> ModelSpec:
    """
    Create a Linear Discriminant Analysis (LDA) model specification.

    LDA fits a Gaussian density to each class assuming all classes share one
    covariance matrix, which yields linear decision boundaries. It mirrors
    R's ``discrim::discrim_linear()``.

    Parameters
    ----------
    penalty : float, optional
        Amount of covariance shrinkage, in ``[0, 1]``. Maps to sklearn's
        ``shrinkage``. ``0`` means no shrinkage (empirical covariance) and
        ``1`` means full shrinkage towards a diagonal matrix. Default: None ->
        sklearn's own default (``shrinkage=None`` with the ``svd`` solver, i.e.
        no shrinkage).

        sklearn's default ``svd`` solver cannot apply shrinkage, so supplying
        ``penalty`` switches the solver to ``lsqr`` unless an explicit
        ``solver`` is set via :meth:`ModelSpec.set_args`.
    regularization_method : str, optional
        tidymodels-style regularization selector. Supported values:

        - ``None`` — no regularization (sklearn default).
        - ``"shrink_cov"`` — shrink the covariance estimate. With no
          ``penalty`` this uses sklearn's Ledoit-Wolf ``shrinkage="auto"``;
          with a ``penalty`` that explicit amount is used instead.

        R's ``sparsediscrim`` engine additionally offers ``"diagonal"``,
        ``"min_distance"`` and ``"shrink_mean"``; sklearn has no equivalent,
        so those raise a ``ValueError`` at fit time.
    engine : str, default="sklearn"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for linear discriminant analysis.

    Examples
    --------
    >>> from py_parsnip import discrim_linear
    >>> spec = discrim_linear()
    >>> spec = discrim_linear(penalty=0.3)
    >>> spec = discrim_linear(regularization_method="shrink_cov")
    """
    args = {}
    if penalty is not None:
        args["penalty"] = penalty
    if regularization_method is not None:
        args["regularization_method"] = regularization_method  # type: ignore[assignment]

    return ModelSpec(
        model_type="discrim_linear",
        engine=engine,
        mode="classification",
        args=args,
    )
