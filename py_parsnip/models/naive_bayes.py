"""Naive Bayes classification model specification."""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def naive_bayes(
    smoothness: Optional[float] = None,
    engine: str = "sklearn",
) -> ModelSpec:
    """
    Create a Naive Bayes classification model specification.

    Naive Bayes classifiers are probabilistic classifiers based on
    Bayes' theorem with strong independence assumptions.

    Parameters
    ----------
    smoothness : float, optional
        Smoothing parameter (var_smoothing for the sklearn Gaussian engine).
        Default: None -> resolved at fit time to the engine's own default
        (sklearn's GaussianNB uses var_smoothing=1e-9, a numerical-stability
        epsilon added to each feature's variance). Pass an explicit float to
        override; note this is 9 orders of magnitude smaller than a naive
        smoothness=1.0 would suggest, so start from the engine default rather
        than guessing a value.
    engine : str, default="sklearn"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for Naive Bayes classification.
    """
    # Build args dict (only include non-None values) so the engine's own
    # default (sklearn var_smoothing=1e-9) applies unless the user overrides.
    args = {}
    if smoothness is not None:
        args["smoothness"] = smoothness

    return ModelSpec(
        model_type="naive_bayes",
        engine=engine,
        mode="classification",
        args=args,
    )
