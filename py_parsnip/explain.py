"""SHAP explain bridges for fitted parsnip models.

``ModelFit`` and ``NestedModelFit`` keep the public methods and delegate here.
``py_interpret`` is imported inside the functions so the core package imports
when the interpret extra is not installed.
"""

from typing import Literal, Optional

import numpy as np
import pandas as pd


def model_fit_explain(
    self,
    data: pd.DataFrame,
    method: Literal["auto", "tree", "linear", "kernel"] = "auto",
    background_size: int = 100,
    background: Literal["sample", "kmeans"] = "sample",
    background_data: Optional[pd.DataFrame] = None,
    check_additivity: bool = True,
) -> pd.DataFrame:
    """
    Compute SHAP values to explain model predictions.

    Uses SHAP (SHapley Additive exPlanations) to compute feature contributions
    for each observation. Auto-selects best explainer based on model type.

    Hybrid time-series fits (arima_boost, prophet_boost, ...) are routed to a
    per-component attribution path: the XGBoost residual booster is explained
    with genuine tree SHAP, while the trend is attributed on its own terms —
    real ARIMA exogenous coefficients where available, otherwise reported as a
    single undecomposed component flagged ``explainability_flag=
    "undecomposable_trend"`` (Prophet / exog-free ARIMA have no honest
    per-feature trend attribution). Such results carry extra
    ``attribution_path`` and ``explainability_flag`` columns.

    Args:
        data: Data to explain (must contain all features used in model)
        method: Explainer method:
            - "auto": Auto-select based on model type (default)
            - "tree": TreeExplainer (for tree-based models)
            - "linear": LinearExplainer (for linear models)
            - "kernel": KernelExplainer (model-agnostic, slower)
        background_size: Number of background samples for KernelExplainer
        background: Background sampling strategy ("sample" or "kmeans")
        background_data: Custom background data (overrides background_size)
        check_additivity: Verify SHAP values sum to prediction - base_value

    Returns:
        DataFrame with SHAP values per variable per observation.
        Columns: observation_id, variable, shap_value, abs_shap, feature_value,
                 base_value, prediction, model, model_group_name

    Examples:
        >>> # Auto-select best explainer
        >>> shap_df = fit.explain(test_data)
        >>>
        >>> # Global feature importance
        >>> importance = shap_df.groupby("variable")["abs_shap"].mean()
        >>>
        >>> # Force specific method
        >>> shap_df = fit.explain(test_data, method="kernel")
    """
    from py_interpret import ShapEngine

    return ShapEngine.explain(
        fit=self,
        data=data,
        method=method,
        background_size=background_size,
        background=background,
        background_data=background_data,
        check_additivity=check_additivity,
    )


def model_fit_explain_plot(
    self,
    data: pd.DataFrame,
    plot_type: Literal["summary", "waterfall", "force", "dependence", "temporal"] = "summary",
    observation_id: Optional[int] = None,
    feature: Optional[str] = None,
    method: Literal["auto", "tree", "linear", "kernel"] = "auto",
    **kwargs,
):
    """
    Generate SHAP visualization for model interpretability.

    Convenience method that combines explain() with visualization functions.
    Supports 5 plot types for different analysis needs.

    Args:
        data: Data to explain
        plot_type: Type of visualization:
            - "summary": Global feature importance (beeswarm or bar)
            - "waterfall": Local explanation for single observation
            - "force": Interactive force plot for single observation
            - "dependence": Partial dependence for single feature
            - "temporal": SHAP values over time (requires date column)
        observation_id: Required for waterfall/force plots (which observation to explain)
        feature: Required for dependence plots (which feature to analyze)
        method: SHAP explainer method ("auto", "tree", "linear", "kernel")
        **kwargs: Additional arguments passed to plotting function:
            - summary: plot_type="beeswarm"|"bar", max_display=20
            - waterfall: max_display=10
            - force: matplotlib=False
            - dependence: interaction_feature="auto"
            - temporal: features=None, aggregation="mean", plot_type="line"

    Returns:
        matplotlib Figure object (or HTML for force plot with matplotlib=False)

    Raises:
        ValueError: If required arguments missing (e.g., observation_id for waterfall)

    Examples:
        >>> # Global feature importance
        >>> fig = fit.explain_plot(test_data, plot_type="summary")
        >>>
        >>> # Explain single prediction
        >>> fig = fit.explain_plot(test_data, plot_type="waterfall", observation_id=0)
        >>>
        >>> # Partial dependence
        >>> fig = fit.explain_plot(test_data, plot_type="dependence", feature="temperature")
        >>>
        >>> # Time series evolution
        >>> fig = fit.explain_plot(test_data, plot_type="temporal")
    """
    from py_interpret.visualizations import (
        summary_plot,
        waterfall_plot,
        force_plot,
        dependence_plot,
        temporal_plot,
    )

    # Get SHAP values
    shap_df = self.explain(data, method=method)

    # Route to appropriate plot function
    if plot_type == "summary":
        return summary_plot(shap_df, **kwargs)

    elif plot_type == "waterfall":
        if observation_id is None:
            raise ValueError(
                "observation_id required for waterfall plot. "
                "Specify which observation to explain (e.g., observation_id=0)"
            )
        return waterfall_plot(shap_df, observation_id=observation_id, **kwargs)

    elif plot_type == "force":
        if observation_id is None:
            raise ValueError(
                "observation_id required for force plot. "
                "Specify which observation to explain (e.g., observation_id=0)"
            )
        return force_plot(shap_df, observation_id=observation_id, **kwargs)

    elif plot_type == "dependence":
        if feature is None:
            raise ValueError(
                "feature required for dependence plot. "
                "Specify which feature to analyze (e.g., feature='temperature')"
            )
        return dependence_plot(shap_df, feature=feature, **kwargs)

    elif plot_type == "temporal":
        if "date" not in data.columns:
            raise ValueError(
                "Temporal plot requires 'date' column in data. "
                "Ensure your data has a date/datetime column."
            )
        return temporal_plot(shap_df, **kwargs)

    else:
        raise ValueError(
            f"Unknown plot_type: {plot_type}. "
            f"Must be 'summary', 'waterfall', 'force', 'dependence', or 'temporal'"
        )


def model_fit_explain_interactions(
    self,
    data: pd.DataFrame,
    background_size: int = 100,
    background: Literal["sample", "kmeans"] = "sample",
    background_data: Optional[pd.DataFrame] = None,
) -> np.ndarray:
    """
    Compute SHAP interaction values showing feature pair interactions.

    Only works with tree-based models (rand_forest, decision_tree, boost_tree).
    Returns 3D array where interaction_values[i, j, k] is the interaction
    between features j and k for observation i.

    Args:
        data: Data to explain
        background_size: Number of background samples (for fallback methods)
        background: Background sampling strategy ("sample" or "kmeans")
        background_data: Custom background data (optional)

    Returns:
        3D numpy array of shape (n_observations, n_features, n_features)

    Raises:
        NotImplementedError: If model type doesn't support interaction values

    Examples:
        >>> # Compute interactions for random forest
        >>> spec = rand_forest().set_mode('regression')
        >>> fit = spec.fit(train_data, 'y ~ x1 + x2 + x3')
        >>> interactions = fit.explain_interactions(test_data)
        >>>
        >>> # Get interaction between x1 and x2 for first observation
        >>> x1_x2_interaction = interactions[0, 0, 1]
    """
    from py_interpret import ShapEngine

    return ShapEngine.explain_interactions(
        fit=self,
        data=data,
        background_size=background_size,
        background=background,
        background_data=background_data,
    )


def nested_explain(
    self,
    data: pd.DataFrame,
    method: Literal["auto", "tree", "linear", "kernel"] = "auto",
    background_size: int = 100,
    background: Literal["sample", "kmeans"] = "sample",
    background_data: Optional[pd.DataFrame] = None,
    check_additivity: bool = True,
) -> pd.DataFrame:
    """
    Compute SHAP values for all group models.

    Computes SHAP values separately for each group and combines results
    with group column for comparison across groups.

    Args:
        data: Data to explain (must include group column)
        method: Explainer method ("auto", "tree", "linear", or "kernel")
        background_size: Number of background samples for KernelExplainer
        background: Background sampling strategy ("sample" or "kmeans")
        background_data: Custom background data (overrides background_size)
        check_additivity: Verify SHAP values sum to prediction - base_value

    Returns:
        DataFrame with SHAP values per variable per observation per group.
        Includes "group" column to identify which group each row belongs to.

    Examples:
        >>> # Compute SHAP for all groups
        >>> shap_df = nested_fit.explain(test_data)
        >>>
        >>> # Compare feature importance across groups
        >>> importance_by_group = shap_df.groupby(["group", "variable"])["abs_shap"].mean()
        >>> print(importance_by_group.unstack())
        >>>
        >>> # Filter to specific group
        >>> group_a_shap = shap_df[shap_df["group"] == "A"]
    """
    from py_interpret import ShapEngine

    if self.group_col not in data.columns:
        raise ValueError(f"Group column '{self.group_col}' not found in data")

    # Compute SHAP for each group
    all_shap = []

    for group, group_fit in self.group_fits.items():
        # Filter data for this group
        group_data = data[data[self.group_col] == group].copy()

        if len(group_data) == 0:
            continue  # Skip groups not in data

        # Remove group column before SHAP computation
        group_data_no_group = group_data.drop(columns=[self.group_col])

        # Compute SHAP for this group's model
        group_shap = ShapEngine.explain(
            fit=group_fit,
            data=group_data_no_group,
            method=method,
            background_size=background_size,
            background=background,
            background_data=background_data,
            check_additivity=check_additivity,
        )

        # Add group column
        group_shap[self.group_col] = group

        all_shap.append(group_shap)

    if len(all_shap) == 0:
        raise ValueError("No matching groups found in data")

    # Combine SHAP values from all groups
    combined_shap = pd.concat(all_shap, ignore_index=True)

    # Rename group_col to "group" for consistency with extract_outputs()
    combined_shap = combined_shap.rename(columns={self.group_col: "group"})

    return combined_shap
