"""
C5-style rule-based classifier specification.

Counterpart of ``rules::C5_rules()`` from tidymodels.

IMPORTANT: there is no maintained Python binding of the C5.0 binary. The
``"c5"`` engine is a re-implementation of the C4.5/C5.0 *rule set* algorithm
(entropy decision tree -> one rule per leaf -> pessimistic-error rule
post-pruning -> confidence-weighted rule voting with a default class;
``trees > 1`` adds SAMME-style boosting over rule sets). It is not the C5.0
binary and will not reproduce its exact rules or predictions.

Parameters (tidymodels naming):
- trees: number of boosting iterations (1 = a single rule set)
- min_n: minimum number of training cases in each branch of a split
"""

from py_parsnip.model_spec import ModelSpec


def C5_rules(trees: int = 1, min_n: int = 2, engine: str = "c5") -> ModelSpec:
    """
    Create a C5-style rule-based classification model specification.

    Args:
        trees: Number of boosted rule sets (1-100). ``1`` fits a single rule
            set; larger values run SAMME boosting and combine the rule sets
            with a weighted vote. Boosting stops early when a rule set is
            error-free or no better than chance (as C5.0 does). Default 1.
        min_n: Minimum number of training cases in each branch of a split
            (C5.0 ``minCases``). Default 2.
        engine: Computational engine. ``"c5"`` is the pure-Python C5-style
            re-implementation described in the module docstring (needs only
            scikit-learn and scipy).

    Returns:
        ModelSpec for C5_rules (mode ``"classification"``).

    Examples:
        >>> spec = C5_rules(trees=10, min_n=5)
        >>> fit = spec.fit(train, "species ~ .")
        >>> fit.predict(test, type="prob")
    """
    if trees is None or int(trees) < 1 or int(trees) > 100:
        raise ValueError(f"trees must be an integer in [1, 100], got {trees!r}")
    if min_n is None or int(min_n) < 1:
        raise ValueError(f"min_n must be a positive integer, got {min_n!r}")

    return ModelSpec(
        model_type="C5_rules",
        engine=engine,
        mode="classification",
        args={"trees": int(trees), "min_n": int(min_n)},
    )
