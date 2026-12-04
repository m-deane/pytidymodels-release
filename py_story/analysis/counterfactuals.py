"""
Counterfactual explanations for model predictions (Phase 5).

Generates "what-if" scenarios showing what would need to change
for a different prediction outcome.

Usage:
    from py_story.analysis import generate_counterfactuals

    cf = generate_counterfactuals(fit, observation, desired_outcome)
"""

from typing import Optional, List
import pandas as pd
import numpy as np

from py_parsnip.model_spec import ModelFit

# Absolute distance from the desired outcome at which the search stops and counts it as reached.
_TARGET_TOL = 0.01


def _series_to_dataframe(series: pd.Series) -> pd.DataFrame:
    """
    Convert Series to single-row DataFrame with correct structure.

    Uses iloc[[0]] pattern to maintain DataFrame structure for patsy.
    """
    # Create DataFrame from Series, then get single row with proper structure
    df = pd.DataFrame([series])
    return df


def generate_counterfactuals(
    fit: "ModelFit",
    observation: pd.Series,
    desired_outcome: float,
    features_to_vary: Optional[List[str]] = None,
    n_counterfactuals: int = 5,
    max_iterations: int = 100,
) -> pd.DataFrame:
    """
    Generate counterfactual explanations.

    Finds minimal changes to feature values that would result
    in the desired prediction outcome.

    Parameters
    ----------
    fit : ModelFit
        Fitted model
    observation : pd.Series
        Original observation to explain
    desired_outcome : float
        Target prediction value
    features_to_vary : list of str, optional
        Features allowed to change (default: all numeric features)
    n_counterfactuals : int
        Number of counterfactuals to generate
    max_iterations : int
        Maximum optimization iterations

    Returns
    -------
    pd.DataFrame
        Counterfactual examples with columns:
        - Feature columns (modified values)
        - prediction: Predicted outcome
        - distance: Distance from original observation
        - feasibility: Estimated feasibility score (0-1)
        - changes: Summary of what changed, prefixed with "Target not reached" or
          "Overshot target" when the final prediction is 0.01 or more from desired_outcome

    Examples
    --------
    >>> # Find changes to increase sales prediction
    >>> cf = generate_counterfactuals(
    ...     fit,
    ...     observation=test_data.iloc[0],
    ...     desired_outcome=100.0,  # Want sales = 100
    ...     features_to_vary=['temperature', 'promotion'],
    ...     n_counterfactuals=3
    ... )
    >>> print(cf[['temperature', 'promotion', 'prediction', 'changes']])
    """
    # Get prediction for original observation
    observation_df = _series_to_dataframe(observation)
    original_pred = fit.predict(observation_df)[".pred"].values[0]

    if features_to_vary is None:
        # All numeric features (filter from Series index)
        features_to_vary = [
            col for col in observation.index if pd.api.types.is_number(observation[col])
        ]

    # Generate counterfactuals using gradient-based search
    counterfactuals = []
    start_pred = fit.predict(_series_to_dataframe(observation))[".pred"].values[0]

    for i in range(n_counterfactuals):
        # Random perturbation as starting point
        cf_obs = observation.copy()

        # Optimize to reach desired outcome
        for iteration in range(max_iterations):
            # Get current prediction
            cf_obs_df = _series_to_dataframe(cf_obs)
            current_pred = fit.predict(cf_obs_df)[".pred"].values[0]

            # Check if we've reached target
            if abs(current_pred - desired_outcome) < _TARGET_TOL:
                break

            # Gradient approximation (finite differences), every slope measured at the
            # same point so one input's move does not leak into the next input's slope
            gradients = {}
            for feature in features_to_vary:
                # Small perturbation
                delta = cf_obs[feature] * 0.01 if cf_obs[feature] != 0 else 0.1

                cf_obs_plus = cf_obs.copy()
                cf_obs_plus[feature] += delta

                cf_obs_plus_df = _series_to_dataframe(cf_obs_plus)
                pred_plus = fit.predict(cf_obs_plus_df)[".pred"].values[0]

                gradients[feature] = (pred_plus - current_pred) / delta

            # Step along the signed gradient: toward the target, an input whose slope is
            # negative has to go down when the prediction must go up
            step_size = 0.1
            direction = 1 if desired_outcome > current_pred else -1
            for feature, gradient in gradients.items():
                cf_obs[feature] += direction * step_size * gradient

        # Calculate distance from original
        distance = np.sqrt(sum((cf_obs[f] - observation[f]) ** 2 for f in features_to_vary))

        # Calculate feasibility (simple heuristic)
        feasibility = _calculate_feasibility(observation, cf_obs, features_to_vary)

        # Get final prediction
        cf_obs_final_df = _series_to_dataframe(cf_obs)
        final_pred = fit.predict(cf_obs_final_df)[".pred"].values[0]

        # Summarize changes
        changes = _summarize_changes(observation, cf_obs, features_to_vary)
        # Same tolerance as the search's own stopping rule, so a miss the search did not
        # accept as reached is never reported as reached.
        # A prediction on the far side of the target from where the search started went
        # past it (the fixed step overshoots); one still on the near side fell short.
        gap = final_pred - desired_outcome
        if abs(gap) >= _TARGET_TOL:
            overshot = (start_pred - desired_outcome) * gap < 0
            label = "Overshot target" if overshot else "Target not reached"
            changes = (
                f"{label} (prediction {final_pred:.2f} vs desired "
                f"{desired_outcome:.2f}); {changes}"
            )

        # Add to results
        cf_result = cf_obs.to_dict()
        cf_result["prediction"] = final_pred
        cf_result["distance"] = distance
        cf_result["feasibility"] = feasibility
        cf_result["changes"] = changes

        counterfactuals.append(cf_result)

    # Convert to DataFrame
    cf_df = pd.DataFrame(counterfactuals)

    # Sort by feasibility (most feasible first)
    cf_df = cf_df.sort_values("feasibility", ascending=False).reset_index(drop=True)

    return cf_df


def _calculate_feasibility(
    original: pd.Series, counterfactual: pd.Series, features: List[str]
) -> float:
    """
    Calculate feasibility score for counterfactual.

    Heuristic based on:
    - Magnitude of changes
    - Number of features changed
    - Staying within reasonable bounds

    Returns score 0-1 (1 = most feasible)
    """
    # Number of features changed significantly
    n_changed = sum(
        abs(counterfactual[f] - original[f]) / (abs(original[f]) + 1e-6) > 0.1 for f in features
    )

    # Average relative change
    avg_change = np.mean(
        [abs(counterfactual[f] - original[f]) / (abs(original[f]) + 1e-6) for f in features]
    )

    # Feasibility score (penalize large changes and many changes)
    feasibility = 1.0 / (1.0 + avg_change + 0.1 * n_changed)

    return min(1.0, max(0.0, feasibility))


def _summarize_changes(original: pd.Series, counterfactual: pd.Series, features: List[str]) -> str:
    """
    Summarize what changed in plain language.

    Returns human-readable description of changes.
    """
    changes = []

    for feature in features:
        orig_val = original[feature]
        cf_val = counterfactual[feature]

        if abs(cf_val - orig_val) / (abs(orig_val) + 1e-6) > 0.001:  # Any visible change
            if cf_val > orig_val:
                direction = "increase"
            else:
                direction = "decrease"

            pct_change = abs((cf_val - orig_val) / (orig_val + 1e-6)) * 100

            changes.append(f"{feature}: {direction} by {pct_change:.1f}%")

    if not changes:
        return "No change from the original observation"

    return "; ".join(changes[:3])  # Top 3 changes
