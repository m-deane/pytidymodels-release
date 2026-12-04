"""Optional sensitivity and MLflow bridges for fitted parsnip models.

``ModelFit`` and ``NestedModelFit`` keep the public methods and delegate here.
``py_sensitivity`` and ``py_mlflow`` are imported inside the functions so the
core package imports when those extras are not installed.
"""

from typing import Any, Dict, Optional

import pandas as pd


def model_fit_sensitivity(
    self,
    data: pd.DataFrame,
    method: str = "pfi",
    variables: Optional[list] = None,
    target: Optional[str] = None,
    perturb: Optional[str] = None,
    **method_kwargs: Any,
):
    """
    Run a model sensitivity analysis on this fit.

    Computes how prediction outputs respond to perturbations in input
    variables. The supported methods are those in
    ``py_sensitivity.SUPPORTED_METHODS``: ``'pfi'``, ``'pdp'``, ``'pdp_2d'``,
    ``'ice'``, ``'ale'``, ``'ale_2d'``, ``'oat'``, ``'tornado'``,
    ``'elasticity'``, ``'morris'`` and ``'h_statistic'``.

    Args:
        data: Evaluation DataFrame including the outcome column.
        method: Sensitivity method; one of ``py_sensitivity.SUPPORTED_METHODS``
            (default ``'pfi'``).
        variables: User-facing variable names to score. ``None`` = all.
        target: Outcome column name (auto-inferred from formula if None).
        perturb: ``'baked'`` (default for PFI) or ``'raw'``.
        **method_kwargs: Forwarded to the engine. Common kwargs:
            - ``n_repeats`` (int, default 10) for PFI
            - ``sample_size`` (int) to subsample the eval data
            - ``random_state`` (int)
            - ``exclude_deterministic`` (bool)
            - ``exclude_features`` (list[str])

    Returns:
        ``SensitivityResult`` with tidy ``scores`` (and optionally
        ``curves``) DataFrames. See ``py_sensitivity.SensitivityResult``.

    Examples:
        >>> from py_parsnip import linear_reg
        >>> spec = linear_reg().set_engine("sklearn")
        >>> fit = spec.fit(train_df, "sales ~ price + temp")
        >>> result = fit.sensitivity(test_df, method="pfi")
        >>> print(result.scores[["feature", "importance", "rank"]])
    """
    from py_sensitivity import sensitivity as _sensitivity

    return _sensitivity(
        fit=self,
        data=data,
        method=method,
        variables=variables,
        target=target,
        perturb=perturb,
        **method_kwargs,
    )


def model_fit_save_mlflow(
    self,
    path: str,
    conda_env: Optional[Any] = None,
    signature: Optional[Any] = None,
    input_example: Optional[pd.DataFrame] = None,
    registered_model_name: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save model to MLflow format for versioning and deployment.

    This method provides a convenient way to persist the ModelFit object
    using MLflow's model format, which enables:
    - Model versioning and lineage tracking
    - Deployment to various serving platforms
    - Model registry integration
    - Reproducible model artifacts

    Args:
        path: Directory path where model will be saved
        conda_env: Conda environment specification (optional)
        signature: Model signature for input/output schema validation.
                  Use "auto" to infer from input_example.
        input_example: Example input DataFrame for signature inference (optional)
        registered_model_name: Name to register model in MLflow Model Registry (optional)
        metadata: Additional custom metadata dict (optional)

    Returns:
        None

    Examples:
        >>> # Basic save
        >>> fit = spec.fit(train_data, "y ~ x1 + x2")
        >>> fit.save_mlflow("models/my_model")
        >>>
        >>> # Save with auto signature and registry
        >>> fit.save_mlflow(
        ...     path="models/my_model",
        ...     input_example=train_data.head(5),
        ...     signature="auto",
        ...     registered_model_name="MyModel"
        ... )
        >>>
        >>> # Load later
        >>> from py_mlflow import load_model
        >>> loaded = load_model("models/my_model")
        >>> predictions = loaded.predict(test_data)
    """
    from py_mlflow import save_model

    save_model(
        model=self,
        path=path,
        conda_env=conda_env,
        signature=signature,
        input_example=input_example,
        registered_model_name=registered_model_name,
        metadata=metadata,
    )


def nested_save_mlflow(
    self,
    path: str,
    conda_env: Optional[Any] = None,
    signature: Optional[Any] = None,
    input_example: Optional[pd.DataFrame] = None,
    registered_model_name: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save nested model (per-group models) to MLflow format.

    This method saves all group models into a single MLflow model package,
    preserving the grouped structure for later restoration.

    Args:
        path: Directory path where model will be saved
        conda_env: Conda environment specification (optional)
        signature: Model signature for input/output schema validation.
                  Use "auto" to infer from input_example.
        input_example: Example input DataFrame for signature inference (optional)
        registered_model_name: Name to register model in MLflow Model Registry (optional)
        metadata: Additional custom metadata dict (optional)

    Returns:
        None

    Examples:
        >>> # Fit nested model
        >>> spec = linear_reg()
        >>> nested_fit = spec.fit_nested(data, "sales ~ date", group_col="store_id")
        >>>
        >>> # Save nested model
        >>> nested_fit.save_mlflow("models/store_models")
        >>>
        >>> # Load and predict
        >>> from py_mlflow import load_model
        >>> loaded = load_model("models/store_models")
        >>> predictions = loaded.predict(test_data)  # Routes to correct group models
    """
    from py_mlflow import save_model

    save_model(
        model=self,
        path=path,
        conda_env=conda_env,
        signature=signature,
        input_example=input_example,
        registered_model_name=registered_model_name,
        metadata=metadata,
    )
