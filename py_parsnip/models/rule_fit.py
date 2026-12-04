"""
RuleFit model specification

Supports interpretable rule-based modeling via imodels library.

Parameters (tidymodels naming):
- max_rules: Maximum number of rules to generate
- tree_depth: Maximum depth of trees for rule extraction
- penalty: L1 regularization penalty
- tree_generator: Algorithm for tree generation

xrf-style engine (``engine="xrf"``, XGBoost rule generator + L1 path) additionally takes
trees, learn_rate, min_n, loss_reduction, sample_size and mtry. The ``imodels`` engine
(default) does not support them and raises a ValueError naming the engine to use.
"""

from typing import Optional
from py_parsnip.model_spec import ModelSpec


def rule_fit(
    max_rules: Optional[int] = None,
    tree_depth: Optional[int] = None,
    penalty: Optional[float] = None,
    tree_generator: Optional[str] = None,
    engine: str = "imodels",
    trees: Optional[int] = None,
    learn_rate: Optional[float] = None,
    min_n: Optional[int] = None,
    loss_reduction: Optional[float] = None,
    sample_size: Optional[float] = None,
    mtry: Optional[int] = None,
) -> ModelSpec:
    """
    Create a RuleFit model specification.

    RuleFit is an interpretable rule-based model that combines:
    1. Linear model on original features
    2. Rules extracted from decision trees
    3. L1 regularization for sparsity

    Args:
        max_rules: Maximum number of terms (rules + linear terms) kept in
            the final lasso model
            - For imodels: maps to 'max_rules'
            - Default: 10
            - Ignored when ``penalty`` is set
        tree_depth: Maximum depth for tree generation
            - For imodels: maps to 'tree_size'
            - Default: 3
        penalty: L1 regularization penalty
            - For imodels: maps to 'alpha'
            - Default: unset. At fit time the frequency/length-aware resolver
              (``py_parsnip/utils/default_params.py``) may fill a value. When
              no penalty reaches the engine, imodels picks the CV-best L1
              strength that keeps at most ``max_rules`` terms.
            - A penalty OVERRIDES ``max_rules`` (imodels semantics).
        tree_generator: Algorithm for tree generation
            - For imodels: maps to 'tree_generator'
            - Default: None (uses default generator)
        trees: (``xrf`` only) number of XGBoost boosting rounds. Default 15.
        learn_rate: (``xrf`` only) XGBoost learning rate. Default 0.3.
        min_n: (``xrf`` only) minimum sum of instance hessian per child
            (``min_child_weight``). Default 1.
        loss_reduction: (``xrf`` only) minimum loss reduction to split (``gamma``). Default 0.
        sample_size: (``xrf`` only) row subsample fraction per tree, in (0, 1]. Default 1.
        mtry: (``xrf`` only) number of predictors sampled at each split (converted to
            ``colsample_bynode = mtry / n_predictors``). Default: all.
        engine: Computational engine to use: "imodels" (default) or "xrf". With ``xrf``,
            ``tree_depth`` is the XGBoost ``max_depth`` (default 6), ``penalty`` is the lasso
            lambda (glmnet scaling; unset -> chosen by 5-fold CV), and ``max_rules`` /
            ``tree_generator`` are rejected. ``stop_iter`` is not supported.
            Fitted-model helpers: :func:`rule_fit_penalty_path`, :func:`rule_fit_multi_predict`.

    Returns:
        ModelSpec for RuleFit

    Examples:
        >>> # Default RuleFit
        >>> spec = rule_fit()

        >>> # RuleFit with more rules
        >>> spec = rule_fit(max_rules=20)

        >>> # RuleFit with deeper trees
        >>> spec = rule_fit(tree_depth=5)

        >>> # RuleFit with L1 regularization
        >>> spec = rule_fit(penalty=0.01)

        >>> # Fully customized RuleFit
        >>> spec = rule_fit(max_rules=15, tree_depth=4, penalty=0.001)
    """
    # Build args dict (only include non-None values)
    args = {}
    if max_rules is not None:
        args["max_rules"] = max_rules
    if tree_depth is not None:
        args["tree_depth"] = tree_depth
    if penalty is not None:
        args["penalty"] = penalty  # type: ignore[assignment]
    if tree_generator is not None:
        args["tree_generator"] = tree_generator  # type: ignore[assignment]
    for key, value in (
        ("trees", trees),
        ("learn_rate", learn_rate),
        ("min_n", min_n),
        ("loss_reduction", loss_reduction),
        ("sample_size", sample_size),
        ("mtry", mtry),
    ):
        if value is not None:
            args[key] = value  # type: ignore[assignment]

    return ModelSpec(
        model_type="rule_fit",
        engine=engine,
        mode="unknown",  # Will be set via set_mode()
        args=args,
    )


def rule_fit_penalty_path(fit):
    """Lasso path of a fitted ``engine="xrf"`` rule_fit.

    Returns a DataFrame ``penalty`` (decreasing; first value is lambda_max, where every
    coefficient is zero) and ``n_nonzero`` (non-zero linear + rule terms at that penalty).
    """
    return _xrf_model(fit).penalty_path()


def rule_fit_multi_predict(fit, new_data, penalty=None):
    """Predictions at several penalties from one fitted ``engine="xrf"`` rule_fit.

    Mirrors ``parsnip::multi_predict``: the rules are generated once and only the lasso
    coefficients change. Returns a long DataFrame with ``penalty``, ``.row`` and ``.pred``
    (regression) or ``.pred_class`` plus ``.pred_<class>`` columns (classification).
    ``penalty=None`` uses the fitted path.
    """
    from py_hardhat import forge

    model = _xrf_model(fit)
    X = forge(new_data, fit.blueprint).predictors
    if "Intercept" in X.columns:
        X = X.drop(columns=["Intercept"])
    return model.multi_predict(X, penalty)


def _xrf_model(fit):
    inner = fit.fit if (not hasattr(fit, "fit_data") and hasattr(fit, "fit")) else fit
    model = getattr(inner, "fit_data", {}).get("model")
    if not hasattr(model, "penalty_path"):
        raise ValueError("this helper needs a rule_fit fitted with engine='xrf'")
    return model
