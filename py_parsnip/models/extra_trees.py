"""Extra Trees regression model specification."""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def extra_trees(
    trees: Optional[int] = None,
    min_n: Optional[int] = None,
    mtry: Optional[int] = None,
    engine: str = "sklearn",
) -> ModelSpec:
    """
    Create an Extra Trees regression model specification.

    Extra Trees (Extremely Randomized Trees) is an ensemble method that
    builds multiple decision trees with random splits.

    Parameters
    ----------
    trees : int, optional
        Number of trees in the forest. None -> resolved at fit time to 300 (not an
        overfit lever; smoother ensemble than the old 100). Pass an int to override.
    min_n : int, optional
        Minimum samples required to split a node. None -> resolved at fit time to a
        conservative leaf-split floor (~5-8) instead of 2. Pass an int to override.
    mtry : int, optional
        Number of features to consider at each split. None -> resolved at fit time
        to ~0.5p (Extra Trees' random splits already decorrelate, so higher than
        rand_forest's p/3) instead of sklearn's all-features default. Override with int.
    engine : str, default="sklearn"
        Engine to use for fitting.

    Returns
    -------
    ModelSpec
        A model specification for Extra Trees regression.
    """
    # Build args dict (only include non-None values)
    args = {}
    if trees is not None:
        args["trees"] = trees
    if min_n is not None:
        args["min_n"] = min_n
    if mtry is not None:
        args["mtry"] = mtry

    return ModelSpec(
        model_type="extra_trees",
        engine=engine,
        mode="regression",
        args=args,
    )
