"""
Cubist rule-based model tree specification.

Port of ``rules::cubist_rules()`` from tidymodels. Cubist (Quinlan) grows an
M5-style model tree, collapses each path into a rule with a linear model in
its consequent, optionally builds a boosting-like sequence of ``committees``
(each committee is fit to targets adjusted by the previous committee's
errors) and optionally applies an instance-based ``neighbors`` correction at
prediction time (Quinlan's composite model).

Parameters (tidymodels naming):
- committees: number of committee members (boosting-like iterations), 1-100
- neighbors: number of training instances used to adjust predictions, 0-9
- max_rules: maximum number of rules per committee
"""

from typing import Optional

from py_parsnip.model_spec import ModelSpec


def cubist_rules(
    committees: int = 1,
    neighbors: int = 0,
    max_rules: Optional[int] = None,
    engine: str = "cubist",
) -> ModelSpec:
    """
    Create a Cubist rule-based regression model specification.

    Args:
        committees: Number of committee members (1-100). Each committee after
            the first is fit to outcomes adjusted by the errors of the
            previous one; predictions average the committees. Default 1.
        neighbors: Number of nearest training instances (0-9) used to
            correct the rule-based prediction. ``0`` disables the
            instance-based correction. Default 0.
        max_rules: Maximum number of rules per committee. ``None`` uses the
            engine default (500, effectively unlimited).
        engine: Computational engine. ``"cubist"`` wraps the Python
            ``cubist`` package (a binding of Quinlan's open-source Cubist C
            code). Install it with ``pip install -e ".[cubist]"``.

    Returns:
        ModelSpec for cubist_rules (mode ``"regression"``).

    Examples:
        >>> spec = cubist_rules(committees=5, neighbors=3)
        >>> fit = spec.fit(train, "y ~ x1 + x2")
        >>> outputs, rules, stats = fit.extract_outputs()
    """
    if committees is None or int(committees) < 1 or int(committees) > 100:
        raise ValueError(f"committees must be an integer in [1, 100], got {committees!r}")
    if neighbors is None or int(neighbors) < 0 or int(neighbors) > 9:
        raise ValueError(f"neighbors must be an integer in [0, 9], got {neighbors!r}")
    if max_rules is not None and int(max_rules) < 1:
        raise ValueError(f"max_rules must be a positive integer, got {max_rules!r}")

    args = {"committees": int(committees), "neighbors": int(neighbors)}
    if max_rules is not None:
        args["max_rules"] = int(max_rules)

    return ModelSpec(
        model_type="cubist_rules",
        engine=engine,
        mode="regression",
        args=args,
    )
