"""
Variable-target relationship analysis module.

Provides methods for analyzing and visualizing how individual features
relate to the target variable:

- Partial Dependence Plots (PDPs): Average effect of a feature
- Individual Conditional Expectation (ICE): Per-observation effects
- Accumulated Local Effects (ALE): Unbiased feature effects (avoids extrapolation)

These methods help distinguish linear, nonlinear, threshold, and interaction
relationships between features and the target.
"""

import warnings
from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Union

import numpy as np
import pandas as pd

from py_core.numeric_clean import clean_numeric_frame

#: Points on the curve used to label a relationship, whatever ``grid_resolution`` is.
CLASSIFICATION_GRID = 50

if TYPE_CHECKING:
    from py_parsnip import ModelFit
    from py_workflows import WorkflowFit


class RelationshipAnalyzer:
    """
    Analyzes variable-target relationships using PDP, ICE, and ALE methods.
    """

    def __init__(self, fit: Union["ModelFit", "WorkflowFit"], data: pd.DataFrame, target_col: str):
        """
        Initialize relationship analyzer.

        Parameters
        ----------
        fit : ModelFit or WorkflowFit
            Fitted model to analyze
        data : pd.DataFrame
            Training data
        target_col : str
            Target variable name
        """
        self.fit = fit
        self.data = data
        self.target_col = target_col
        self._pdp_cache = {}
        self._ice_cache = {}

    def analyze(
        self,
        features: Optional[List[str]] = None,
        method: Literal["pdp", "ice", "ale"] = "pdp",
        grid_resolution: int = 50,
        sample_size: Optional[int] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Analyze relationships for specified features.

        Parameters
        ----------
        features : list of str, optional
            Features to analyze. If None, analyzes top 10 by importance.
        method : str
            Analysis method:
            - "pdp": Partial Dependence Plot (average effect)
            - "ice": Individual Conditional Expectation (per-obs effect)
            - "ale": Accumulated Local Effects (unbiased)
        grid_resolution : int
            Number of grid points for feature axis. The ``relationship_type``,
            ``linear_r_squared``, ``slope`` and ``threshold_value`` columns are
            always computed on a ``CLASSIFICATION_GRID``-point (50) curve, so the
            label does not change with this value.
        sample_size : int, optional
            Subsample data for faster computation (ICE only)

        Returns
        -------
        dict
            Maps feature name → relationship DataFrame with columns:
            - feature_value: Feature values on grid
            - effect: Predicted target value or change
            - [observation_id]: For ICE, one column per observation

        Examples
        --------
        >>> analyzer = RelationshipAnalyzer(fit, train_data, 'sales')
        >>> pdps = analyzer.analyze(features=['temperature', 'promotion'], method='pdp')
        >>> print(pdps['temperature'].head())
        """
        # Get features to analyze
        if features is None:
            features = self._get_top_features()

        # Get preprocessed data for validation
        # This handles recipes that create new features (step_lag, step_poly, step_pca, etc.)
        preprocessed_data = self._get_feature_data()

        # Validate features exist in PREPROCESSED data (not raw data)
        # This allows recipe-created features like lag_1, poly_x_2, PC1 to be analyzed
        missing = set(features) - set(preprocessed_data.columns)
        if missing:
            # Try to provide helpful error message
            available_features = list(preprocessed_data.columns[:20])
            if len(preprocessed_data.columns) > 20:
                available_features.append(f"... and {len(preprocessed_data.columns) - 20} more")
            raise ValueError(
                f"Features not found in preprocessed data: {missing}\n"
                f"Available features: {available_features}"
            )

        # Compute relationships
        if method == "pdp":
            return self._compute_pdp(features, grid_resolution)
        elif method == "ice":
            return self._compute_ice(features, grid_resolution, sample_size)
        elif method == "ale":
            return self._compute_ale(features, grid_resolution)
        else:
            raise ValueError(f"Unknown method: {method}")

    def _get_top_features(self, top_n: int = 10) -> List[str]:
        """Get top N features by importance."""
        try:
            from py_story.analysis.importance import analyze_importance

            importance = analyze_importance(self.fit, self.data, self.target_col, top_n=top_n)
            return importance["feature"].tolist()
        except Exception:
            # Fall back to all numeric columns
            warnings.warn("Could not compute importance. Using all numeric features.")
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            return [col for col in numeric_cols if col != self.target_col][:top_n]

    def _compute_pdp(self, features: List[str], grid_resolution: int) -> Dict[str, pd.DataFrame]:
        """
        Compute Partial Dependence Plots.

        Delegates to py_sensitivity.sensitivity(method='pdp') and unpacks
        the resulting curves frame into the py_story-native dict format
        (one DataFrame per feature with feature_value/effect columns).

        Note: py_sensitivity centers PDP curves so their mean is zero; the
        py_story API historically returned uncentered absolute predictions.
        Downstream code already uses these for shape inspection and
        relationship classification (linear / nonlinear / threshold), both
        of which are invariant to centering.
        """
        from py_sensitivity import sensitivity as _sensitivity

        # Variables passed to py_sensitivity must be the names that resolve
        # in the bridge — for raw ModelFit/WorkflowFit, these are the model
        # feature columns, possibly with engine-specific renaming.
        transformed_features = self._transform_feature_names(features)

        try:
            result = _sensitivity(
                fit=self.fit,
                data=self.data,
                method="pdp",
                variables=transformed_features,
                target=self.target_col,
                grid_resolution=grid_resolution,
                exclude_deterministic=False,
                caveats=False,
            )
        except Exception as exc:
            warnings.warn(f"py_sensitivity PDP failed: {exc}. Returning empty result.")
            return {}

        results = {}
        if result.curves is None or result.curves.empty:
            return results

        for feat_name, transformed_name in zip(features, transformed_features):
            cache_key = (feat_name, grid_resolution, "pdp")
            if cache_key in self._pdp_cache:
                results[feat_name] = self._pdp_cache[cache_key]
                continue

            sub = result.curves[result.curves["feature"] == transformed_name]
            if sub.empty:
                warnings.warn(f"Feature '{feat_name}' not found in PDP curves. Skipping.")
                continue

            df = pd.DataFrame(
                {
                    "feature_value": sub["feature_value"].values,
                    "effect": sub["effect"].values,
                }
            )

            # Characterize relationship (linear / nonlinear / threshold etc.) on the
            # fixed classification grid, so the label does not depend on grid_resolution.
            df = self._classify_on_fixed_grid(df, feat_name, grid_resolution, "pdp")

            results[feat_name] = df
            self._pdp_cache[cache_key] = df

        return results

    def _compute_ice(
        self, features: List[str], grid_resolution: int, sample_size: Optional[int]
    ) -> Dict[str, pd.DataFrame]:
        """
        Compute Individual Conditional Expectation plots.

        Delegates to py_sensitivity.sensitivity(method='ice') and pivots the
        resulting tidy curves frame back into the py_story wide format
        (feature_value / obs_0 / obs_1 / ... / average columns per feature).
        """
        from py_sensitivity import sensitivity as _sensitivity

        transformed_features = self._transform_feature_names(features)

        try:
            result = _sensitivity(
                fit=self.fit,
                data=self.data,
                method="ice",
                variables=transformed_features,
                target=self.target_col,
                grid_resolution=grid_resolution,
                sample_size=sample_size,
                exclude_deterministic=False,
                caveats=False,
            )
        except Exception as exc:
            warnings.warn(f"py_sensitivity ICE failed: {exc}. Returning empty result.")
            return {}

        results = {}
        if result.curves is None or result.curves.empty:
            return results

        for feat_name, transformed_name in zip(features, transformed_features):
            cache_key = (feat_name, grid_resolution, sample_size, "ice")
            if cache_key in self._ice_cache:
                results[feat_name] = self._ice_cache[cache_key]
                continue

            sub = result.curves[result.curves["feature"] == transformed_name]
            if sub.empty:
                warnings.warn(f"Feature '{feat_name}' not found in ICE curves. Skipping.")
                continue

            # Pivot the long format (one row per (obs_id, grid_point)) back
            # into the wide format expected by downstream py_story code.
            wide = sub.pivot_table(
                index="feature_value",
                columns="observation_id",
                values="effect",
                aggfunc="mean",
            )
            wide = wide.reset_index()
            # Rename obs columns to obs_0, obs_1, ...
            obs_cols = [c for c in wide.columns if c != "feature_value"]
            rename_map = {c: f"obs_{i}" for i, c in enumerate(obs_cols)}
            wide = wide.rename(columns=rename_map)

            # Add average curve
            obs_only = wide[[f"obs_{i}" for i in range(len(obs_cols))]]
            wide["average"] = obs_only.mean(axis=1)

            results[feat_name] = wide
            self._ice_cache[cache_key] = wide

        return results

    def _compute_ale(self, features: List[str], grid_resolution: int) -> Dict[str, pd.DataFrame]:
        """
        Compute Accumulated Local Effects.

        Delegates to py_sensitivity.sensitivity(method='ale'). Returns the
        py_story-native format: dict[feature_name -> DataFrame] with
        feature_value/effect columns (the 'effect' column carries the ALE
        values for compatibility with code that consumes PDP and ALE
        through the same interface).
        """
        from py_sensitivity import sensitivity as _sensitivity

        transformed_features = self._transform_feature_names(features)

        try:
            result = _sensitivity(
                fit=self.fit,
                data=self.data,
                method="ale",
                variables=transformed_features,
                target=self.target_col,
                n_bins=grid_resolution,
                exclude_deterministic=False,
                caveats=False,
            )
        except Exception as exc:
            warnings.warn(f"py_sensitivity ALE failed: {exc}. Falling back to PDP.")
            return self._compute_pdp(features, grid_resolution)

        results = {}
        if result.curves is None or result.curves.empty:
            return results

        for feat_name, transformed_name in zip(features, transformed_features):
            sub = result.curves[result.curves["feature"] == transformed_name]
            if sub.empty:
                continue

            df = pd.DataFrame(
                {
                    "feature_value": sub["feature_value"].values,
                    "effect": sub["effect"].values,
                    "n_samples": sub["n_samples"].values,
                }
            )
            df = self._classify_on_fixed_grid(df, feat_name, grid_resolution, "ale")
            results[feat_name] = df

        return results

    def _classify_on_fixed_grid(
        self, df: pd.DataFrame, feat_name: str, grid_resolution: int, method: str
    ) -> pd.DataFrame:
        """Label the curve using a ``CLASSIFICATION_GRID``-point curve.

        ``relationship_type``, ``linear_r_squared``, ``slope`` and ``threshold_value``
        come from a curve computed on ``CLASSIFICATION_GRID`` points whatever
        ``grid_resolution`` the caller asked for. Classifying the caller's own grid
        made the label flip with the resolution (a 10-point and a 100-point curve of
        the same feature can read "linear" and "nonlinear").
        """
        if grid_resolution == CLASSIFICATION_GRID:
            return self._add_relationship_type(df, feat_name)
        compute = self._compute_pdp if method == "pdp" else self._compute_ale
        base = compute([feat_name], CLASSIFICATION_GRID).get(feat_name)
        if base is None or "relationship_type" not in base.columns:
            return self._add_relationship_type(df, feat_name)
        for col in ("relationship_type", "linear_r_squared", "slope", "threshold_value"):
            df[col] = base[col].iloc[0]
        return df

    def _get_estimator(self):
        """Extract sklearn estimator from fit object."""
        # For WorkflowFit, extract parsnip fit
        if hasattr(self.fit, "extract_fit_parsnip"):
            model_fit = self.fit.extract_fit_parsnip()
        else:
            model_fit = self.fit

        # Get sklearn estimator
        if "model" in model_fit.fit_data:
            return model_fit.fit_data["model"]
        elif "estimator" in model_fit.fit_data:
            return model_fit.fit_data["estimator"]
        else:
            raise ValueError(
                "Cannot extract sklearn estimator. " "Model may not support PDP/ICE analysis."
            )

    def _get_feature_data(self) -> pd.DataFrame:
        """
        Get preprocessed feature data.

        For WorkflowFit with recipes, applies recipe transformations.
        For ModelFit, uses original data.
        """
        # For WorkflowFit, apply preprocessing
        if hasattr(self.fit, "extract_preprocessed_data"):
            try:
                X = self.fit.extract_preprocessed_data(self.data)
                # Remove target and Intercept if present
                cols_to_drop = [self.target_col, "Intercept"]
                X = X.drop(columns=cols_to_drop, errors="ignore")
                # Clean numeric data
                X = clean_numeric_frame(X)
                # Handle XGBoost column renaming
                X = self._apply_engine_column_renaming(X)
                return X
            except Exception:
                pass

        # Fall back to raw data
        X = self.data.drop(columns=[self.target_col], errors="ignore")
        # Clean numeric data
        X = clean_numeric_frame(X)
        # Handle XGBoost column renaming
        X = self._apply_engine_column_renaming(X)

        # Filter to only features the model was trained on
        try:
            estimator = self._get_estimator()
            if hasattr(estimator, "feature_names_in_"):
                trained_features = list(estimator.feature_names_in_)
                # Add Intercept column if the model was trained with it
                if "Intercept" in trained_features and "Intercept" not in X.columns:
                    X = X.copy()
                    X.insert(0, "Intercept", 1.0)
                available = [f for f in trained_features if f in X.columns]
                if available:
                    X = X[available]
        except Exception:
            pass

        return X

    def _apply_engine_column_renaming(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply engine-specific column renaming to match training data.

        XGBoost doesn't like brackets in feature names, so the engine renames
        columns during training. We need to apply the same renaming here.
        """
        # Get model type and engine
        model_type, engine = self._get_model_info()

        # Handle XGBoost column renaming - XGBoost doesn't like brackets in feature names
        if model_type == "boost_tree" and engine == "xgboost":
            X = X.copy()
            X.columns = [
                col.replace("[", "_").replace("]", "_").replace("<", "_") for col in X.columns
            ]

        return X

    def _get_model_info(self):
        """
        Get model type and engine from fit object.

        Returns tuple of (model_type, engine) or (None, None) if not determinable.
        """
        # For WorkflowFit, extract parsnip fit
        if hasattr(self.fit, "extract_fit_parsnip"):
            model_fit = self.fit.extract_fit_parsnip()
        else:
            model_fit = self.fit

        # Get model type and engine
        if hasattr(model_fit, "spec"):
            return model_fit.spec.model_type, model_fit.spec.engine

        return None, None

    def _transform_feature_names(self, features: List[str]) -> List[str]:
        """
        Transform feature names to match engine-specific column naming.

        For XGBoost, brackets are replaced with underscores.
        """
        model_type, engine = self._get_model_info()

        if model_type == "boost_tree" and engine == "xgboost":
            return [f.replace("[", "_").replace("]", "_").replace("<", "_") for f in features]

        return features

    def _clean_numeric_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Private wrapper around :func:`py_core.numeric_clean.clean_numeric_frame`."""
        warnings.warn(
            "RelationshipAnalyzer._clean_numeric_data is private. "
            "Use py_core.numeric_clean.clean_numeric_frame.",
            DeprecationWarning,
            stacklevel=2,
        )
        return clean_numeric_frame(data)

    def _add_relationship_type(self, df: pd.DataFrame, feature_name: str) -> pd.DataFrame:
        """
        Characterize relationship type (linear, nonlinear, threshold, etc.).

        Adds 'relationship_type', 'linear_r_squared', 'slope', and
        'threshold_value' columns to DataFrame.
        """
        x = df["feature_value"].values
        y = df["effect"].values

        # Default values for new columns
        slope_val = np.nan
        threshold_val = np.nan

        # Handle degenerate inputs (< 2 points)
        if len(x) < 2:
            df["relationship_type"] = "unknown"
            df["linear_r_squared"] = np.nan
            df["slope"] = np.nan
            df["threshold_value"] = np.nan
            return df

        try:
            from scipy.stats import linregress

            slope_raw, intercept, r_value, p_value, std_err = linregress(x, y)
            r_squared = r_value**2
            slope_val = float(slope_raw)

            if r_squared > 0.95:
                relationship = "linear"
            elif r_squared > 0.7:
                relationship = "approximately_linear"
            else:
                # Check for threshold/step function
                # (large changes in small x regions)
                dy = np.diff(y)
                dx = np.diff(x)
                gradients = dy / (dx + 1e-10)
                grad_abs_mean = np.mean(np.abs(gradients))

                if grad_abs_mean > 0 and np.std(gradients) > 3 * grad_abs_mean:
                    relationship = "threshold"
                    # Estimate the threshold x-value: x where |gradient| is largest
                    max_grad_idx = int(np.argmax(np.abs(gradients)))
                    threshold_val = float(x[max_grad_idx])
                else:
                    relationship = "nonlinear"

            df["relationship_type"] = relationship
            df["linear_r_squared"] = r_squared
            df["slope"] = slope_val
            df["threshold_value"] = threshold_val

        except Exception:
            df["relationship_type"] = "unknown"
            df["linear_r_squared"] = np.nan
            df["slope"] = np.nan
            df["threshold_value"] = np.nan

        return df

    def get_relationship_summary(self, features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Get summary statistics for feature relationships.

        Parameters
        ----------
        features : list of str, optional
            Features to analyze

        Returns
        -------
        pd.DataFrame
            Summary with columns:
            - feature: Feature name
            - relationship_type: linear, nonlinear, threshold, etc.
            - effect_range: Range of target values across feature values
            - effect_direction: positive, negative, or nonmonotonic
            - linear_r_squared: R² of linear fit
            - slope: Linear PDP slope (from linregress)
            - threshold_value: x-value of sharpest gradient (NaN if not threshold)
            - effect_per_unit: Same as slope (alias for narrator compatibility)
            - effect_per_std: Slope * feature std in training data
            - feature_mean: Mean of feature in training data
            - feature_std: Std of feature in training data
            - feature_min: Min of feature in training data
            - feature_max: Max of feature in training data
            - grid_min: Lowest feature value on the PDP grid (effect_range is
              measured between grid_min and grid_max, a subset of the data range)
            - grid_max: Highest feature value on the PDP grid

        Examples
        --------
        >>> summary = analyzer.get_relationship_summary(['temperature', 'promotion'])
        >>> print(summary)
        """
        # Compute PDPs
        pdps = self.analyze(features, method="pdp")

        summaries = []
        for feat_name, pdp_df in pdps.items():
            x = pdp_df["feature_value"].values
            y = pdp_df["effect"].values

            # Effect range
            effect_range = float(y.max() - y.min())

            # Effect direction — use OLS slope of PDP to determine direction.
            # Tree models produce PDP curves with minor local fluctuations that
            # are not genuine direction reversals.  Using the global OLS R² and
            # slope avoids false "nonmonotonic" labels on genuinely monotone features.
            r2 = (
                float(pdp_df["linear_r_squared"].iloc[0])
                if "linear_r_squared" in pdp_df.columns
                else 0.0
            )
            ols_slope = float(pdp_df["slope"].iloc[0]) if "slope" in pdp_df.columns else 0.0

            if r2 > 0.8:
                # High R² — PDP is well-described by a line; use OLS slope sign
                if ols_slope > 0:
                    direction = "positive"
                elif ols_slope < 0:
                    direction = "negative"
                else:
                    direction = "flat"
            else:
                # Low R² — check for genuine direction reversals using smoothed PDP
                if len(y) >= 5:
                    kernel = np.ones(5) / 5
                    y_smooth = np.convolve(y, kernel, mode="valid")
                else:
                    y_smooth = y

                diffs = np.diff(y_smooth)
                n_positive = np.sum(diffs > 0)
                n_negative = np.sum(diffs < 0)
                total = len(diffs)

                if total > 0 and n_positive / total > 0.7:
                    direction = "positive"
                elif total > 0 and n_negative / total > 0.7:
                    direction = "negative"
                elif n_positive == 0 and n_negative == 0:
                    direction = "flat"
                else:
                    direction = "nonmonotonic"

            # Pull new columns from PDP DataFrame if present
            slope = float(pdp_df["slope"].iloc[0]) if "slope" in pdp_df.columns else np.nan
            threshold_value = (
                float(pdp_df["threshold_value"].iloc[0])
                if "threshold_value" in pdp_df.columns
                else np.nan
            )

            # Feature distribution stats from raw training data
            if feat_name in self.data.columns:
                col = self.data[feat_name].dropna()
                feat_mean = float(col.mean()) if len(col) > 0 else np.nan
                feat_std = float(col.std()) if len(col) > 1 else np.nan
                feat_min = float(col.min()) if len(col) > 0 else np.nan
                feat_max = float(col.max()) if len(col) > 0 else np.nan
            else:
                feat_mean = feat_std = feat_min = feat_max = np.nan

            # effect_per_std = slope * feature_std
            if not np.isnan(slope) and not np.isnan(feat_std):
                effect_per_std = slope * feat_std
            else:
                effect_per_std = np.nan

            summaries.append(
                {
                    "feature": feat_name,
                    "relationship_type": pdp_df["relationship_type"].iloc[0],
                    "effect_range": effect_range,
                    "effect_direction": direction,
                    "linear_r_squared": float(pdp_df["linear_r_squared"].iloc[0]),
                    "slope": slope,
                    "threshold_value": threshold_value,
                    "effect_per_unit": slope,  # alias for narrator compatibility
                    "effect_per_std": effect_per_std,
                    "feature_mean": feat_mean,
                    "feature_std": feat_std,
                    "feature_min": feat_min,
                    "feature_max": feat_max,
                    "grid_min": float(np.min(x)),
                    "grid_max": float(np.max(x)),
                }
            )

        return pd.DataFrame(summaries)

    def get_key_ranges(self, features: Optional[List[str]] = None) -> Dict[str, Dict]:
        """
        Identify the feature value ranges where the effect is strongest and weakest.

        For each feature, divides the PDP curve into decile-sized windows and
        measures the absolute gradient (rate of change of effect) in each window.
        The window with the highest average |gradient| is the "strongest_range"
        and the window with the lowest is the "weakest_range".

        Parameters
        ----------
        features : list of str, optional
            Features to analyze (default: all available in PDPs)

        Returns
        -------
        dict
            Maps feature name → dict with keys:
            - strongest_range: (x_start, x_end) tuple of floats
            - weakest_range: (x_start, x_end) tuple of floats
            - strongest_effect: float — absolute effect change in strongest window

        Notes
        -----
        Features whose PDP has fewer than 5 grid points are skipped (not included
        in the returned dict).

        Examples
        --------
        >>> ranges = analyzer.get_key_ranges(['temperature', 'promotion'])
        >>> print(ranges['temperature']['strongest_range'])
        (60.0, 80.0)
        """
        pdps = self.analyze(features, method="pdp")
        result: Dict[str, Dict] = {}

        for feat_name, pdp_df in pdps.items():
            x = pdp_df["feature_value"].values
            y = pdp_df["effect"].values

            if len(x) < 5:
                # Too few points to compute meaningful ranges — skip
                continue

            # Compute absolute gradient at each step
            dx = np.diff(x)
            dy = np.diff(y)
            gradients = np.abs(dy / (dx + 1e-10))

            # Split into ~10 equal-width windows (at least 1 step each)
            n_steps = len(gradients)
            n_windows = min(10, n_steps)
            window_size = max(1, n_steps // n_windows)

            window_grads = []
            window_starts = []
            window_ends = []
            for w in range(0, n_steps, window_size):
                end_w = min(w + window_size, n_steps)
                avg_grad = float(np.mean(gradients[w:end_w]))
                window_grads.append(avg_grad)
                # x-range corresponding to this window
                x_start = float(x[w])
                x_end = float(x[min(end_w, len(x) - 1)])
                window_starts.append(x_start)
                window_ends.append(x_end)

            window_grads_arr = np.array(window_grads)
            strongest_idx = int(np.argmax(window_grads_arr))
            weakest_idx = int(np.argmin(window_grads_arr))

            strongest_range = (
                float(window_starts[strongest_idx]),
                float(window_ends[strongest_idx]),
            )
            weakest_range = (
                float(window_starts[weakest_idx]),
                float(window_ends[weakest_idx]),
            )

            # Compute absolute effect change in strongest window
            w_start = strongest_idx * window_size
            w_end = min(w_start + window_size, len(y) - 1)
            strongest_effect = float(abs(y[w_end] - y[w_start]))

            result[feat_name] = {
                "strongest_range": strongest_range,
                "weakest_range": weakest_range,
                "strongest_effect": strongest_effect,
            }

        return result

    def characterize_shape(self, feature: str, grid_resolution: int = 50) -> Dict:
        """
        Characterize the shape of a feature's PDP curve.

        Computes the PDP, then analyses first and second derivatives to infer
        the qualitative shape of the feature-effect relationship.

        Parameters
        ----------
        feature : str
            Feature to characterise.
        grid_resolution : int
            Number of grid points for the PDP computation.

        Returns
        -------
        dict
            - shape_type: str — one of "linear", "diminishing_returns",
              "accelerating", "u_shaped", "inverted_u", "step_function",
              "s_curve", "complex"
            - inflection_points: list of float — x-values where curvature
              changes sign
            - peak_effect_range: tuple (x_start, x_end) — region with the
              largest |gradient|
            - diminishing_point: float or None — first x where |gradient|
              drops below 50% of its maximum
            - optimal_value: float or None — x at min(y) for u_shaped, at
              max(y) for inverted_u; None otherwise

        Examples
        --------
        >>> info = analyzer.characterize_shape('temperature')
        >>> print(info['shape_type'])
        'diminishing_returns'
        """
        # PDP computation
        pdps = self.analyze([feature], method="pdp", grid_resolution=grid_resolution)

        if feature not in pdps:
            return {
                "shape_type": "complex",
                "inflection_points": [],
                "peak_effect_range": (float("nan"), float("nan")),
                "diminishing_point": None,
                "optimal_value": None,
            }

        pdp_df = pdps[feature]
        x = pdp_df["feature_value"].values.astype(float)
        y = pdp_df["effect"].values.astype(float)

        # Edge case: fewer than 5 points — insufficient for shape analysis
        if len(x) < 5:
            return {
                "shape_type": "complex",
                "inflection_points": [],
                "peak_effect_range": (
                    float(x[0]) if len(x) > 0 else float("nan"),
                    float(x[-1]) if len(x) > 0 else float("nan"),
                ),
                "diminishing_point": None,
                "optimal_value": None,
            }

        # Edge case: flat curve (essentially no effect)
        y_range = float(np.ptp(y))
        if y_range < 1e-10:
            return {
                "shape_type": "linear",
                "inflection_points": [],
                "peak_effect_range": (float(x[0]), float(x[-1])),
                "diminishing_point": None,
                "optimal_value": None,
            }

        # --- First derivative (gradient) ---
        dx = np.diff(x)
        dy = np.diff(y)
        gradients_raw = dy / (dx + 1e-10)

        # Smooth with a small moving average (window=3)
        def _moving_avg(arr: np.ndarray, window: int = 3) -> np.ndarray:
            if len(arr) < window:
                return arr.copy()
            kernel = np.ones(window) / window
            return np.convolve(arr, kernel, mode="same")

        gradients = _moving_avg(gradients_raw, window=min(3, len(gradients_raw)))

        # --- Second derivative (curvature) ---
        curvatures_raw = np.diff(gradients)
        curvatures = _moving_avg(curvatures_raw, window=min(3, len(curvatures_raw)))

        # --- Linearity check ---
        linear_r_squared = np.nan
        try:
            from scipy.stats import linregress as _lr

            _, _, r_val, _, _ = _lr(x, y)
            linear_r_squared = r_val**2
        except Exception:
            pass

        if not np.isnan(linear_r_squared) and linear_r_squared > 0.95:
            shape_type = "linear"
        else:
            # Classify by sign patterns
            sign_changes_grad = int(np.sum(np.diff(np.sign(gradients)) != 0))
            positive_grad_frac = float(np.mean(gradients > 0))
            negative_grad_frac = float(np.mean(gradients < 0))

            mostly_positive = positive_grad_frac > 0.7
            mostly_negative = negative_grad_frac > 0.7
            mostly_monotone = mostly_positive or mostly_negative

            # Curvature sign fractions
            if len(curvatures) > 0:
                negative_curv_frac = float(np.mean(curvatures < 0))
                positive_curv_frac = float(np.mean(curvatures > 0))
            else:
                negative_curv_frac = 0.5
                positive_curv_frac = 0.5

            # Step function: a narrow region with very high |gradient|
            max_abs_grad = float(np.max(np.abs(gradients)))
            median_abs_grad = float(np.median(np.abs(gradients)))
            is_step = (
                median_abs_grad > 0
                and max_abs_grad > 5 * median_abs_grad
                and sign_changes_grad <= 2
            )

            if is_step:
                shape_type = "step_function"
            elif mostly_monotone and negative_curv_frac > 0.6:
                shape_type = "diminishing_returns"
            elif mostly_monotone and positive_curv_frac > 0.6:
                shape_type = "accelerating"
            elif sign_changes_grad == 1:
                # One gradient sign change: U or inverted-U
                y_start = float(y[0])
                y_end = float(y[-1])
                y_mid = float(y[len(y) // 2])

                if y_mid < min(y_start, y_end):
                    shape_type = "u_shaped"
                elif y_mid > max(y_start, y_end):
                    shape_type = "inverted_u"
                else:
                    # Check for S-curve: gradient sign change + curvature sign flip
                    if len(curvatures) > 2 and np.any(curvatures > 0) and np.any(curvatures < 0):
                        shape_type = "s_curve"
                    else:
                        shape_type = "complex"
            elif sign_changes_grad == 2 and len(curvatures) > 2:
                # Could be S-curve: positive gradient throughout but curvature flips
                if np.any(curvatures > 0) and np.any(curvatures < 0):
                    shape_type = "s_curve"
                else:
                    shape_type = "complex"
            else:
                shape_type = "complex"

        # --- Inflection points (where curvature changes sign) ---
        inflection_points: List[float] = []
        if len(curvatures) > 1:
            sign_changes = np.where(np.diff(np.sign(curvatures)) != 0)[0]
            for idx in sign_changes:
                # Map back to x: curvatures are offset by 2 from original x
                x_idx = min(idx + 2, len(x) - 1)
                inflection_points.append(float(x[x_idx]))

        # --- Peak effect range ---
        abs_grads = np.abs(gradients)
        peak_idx = int(np.argmax(abs_grads))
        peak_x_start = float(x[peak_idx])
        peak_x_end = float(x[min(peak_idx + 1, len(x) - 1)])
        peak_effect_range = (peak_x_start, peak_x_end)

        # --- Diminishing point: first x where |gradient| < 50% of max ---
        diminishing_point: Optional[float] = None
        max_abs = float(np.max(abs_grads))
        if max_abs > 0:
            threshold_50pct = 0.5 * max_abs
            below_mask = abs_grads < threshold_50pct
            if np.any(below_mask):
                first_below = int(np.argmax(below_mask))
                diminishing_point = float(x[first_below])

        # --- Optimal value ---
        optimal_value: Optional[float] = None
        if shape_type == "u_shaped":
            optimal_value = float(x[int(np.argmin(y))])
        elif shape_type == "inverted_u":
            optimal_value = float(x[int(np.argmax(y))])

        return {
            "shape_type": shape_type,
            "inflection_points": inflection_points,
            "peak_effect_range": peak_effect_range,
            "diminishing_point": diminishing_point,
            "optimal_value": optimal_value,
        }

    def compute_ice_heterogeneity(
        self,
        feature: str,
        sample_size: int = 100,
        grid_resolution: int = 50,
    ) -> Dict:
        """
        Measure heterogeneity in ICE curves for a feature.

        Computes per-observation ICE curves and measures how much the effect of
        the feature varies across observations using the coefficient of variation
        of the individual ICE slopes.

        Parameters
        ----------
        feature : str
            Feature to analyse.
        sample_size : int
            Maximum number of ICE curves to compute.
        grid_resolution : int
            Number of grid points for the ICE computation.

        Returns
        -------
        dict
            - heterogeneity_score: float — coefficient of variation of ICE
              slopes (std / |mean|).  NaN if mean slope is zero.
            - description: str — "homogeneous", "moderately heterogeneous",
              or "highly heterogeneous"
            - n_observations: int — number of ICE curves computed

        Examples
        --------
        >>> info = analyzer.compute_ice_heterogeneity('temperature')
        >>> print(info['description'])
        'moderately heterogeneous'
        """
        try:
            ice_results = self.analyze(
                [feature],
                method="ice",
                grid_resolution=grid_resolution,
                sample_size=sample_size,
            )
        except Exception:
            return {
                "heterogeneity_score": float("nan"),
                "description": "homogeneous",
                "n_observations": 0,
            }

        if feature not in ice_results:
            return {
                "heterogeneity_score": float("nan"),
                "description": "homogeneous",
                "n_observations": 0,
            }

        ice_df = ice_results[feature]

        # Identify per-observation columns (named obs_0, obs_1, …)
        obs_cols = [c for c in ice_df.columns if c.startswith("obs_")]
        if not obs_cols:
            return {
                "heterogeneity_score": float("nan"),
                "description": "homogeneous",
                "n_observations": 0,
            }

        x = ice_df["feature_value"].values.astype(float)
        slopes: List[float] = []

        try:
            from scipy.stats import linregress as _lr

            for col in obs_cols:
                y_obs = ice_df[col].values.astype(float)
                valid_mask = ~np.isnan(y_obs)
                if valid_mask.sum() < 2:
                    continue
                try:
                    slope, *_ = _lr(x[valid_mask], y_obs[valid_mask])
                    slopes.append(float(slope))
                except Exception:
                    continue
        except ImportError:
            # Fallback: simple linear slope via least squares
            for col in obs_cols:
                y_obs = ice_df[col].values.astype(float)
                valid_mask = ~np.isnan(y_obs)
                if valid_mask.sum() < 2:
                    continue
                x_v = x[valid_mask]
                y_v = y_obs[valid_mask]
                x_mean = float(np.mean(x_v))
                denom = float(np.sum((x_v - x_mean) ** 2))
                if denom < 1e-10:
                    continue
                slope = float(np.sum((x_v - x_mean) * (y_v - np.mean(y_v))) / denom)
                slopes.append(slope)

        n_obs = len(slopes)
        if n_obs == 0:
            return {
                "heterogeneity_score": float("nan"),
                "description": "homogeneous",
                "n_observations": 0,
            }

        slopes_arr = np.array(slopes)
        mean_slope = float(np.mean(slopes_arr))
        std_slope = float(np.std(slopes_arr))

        # Coefficient of variation (handle zero mean)
        abs_mean = abs(mean_slope)
        if abs_mean < 1e-10:
            cv = float("nan")
        else:
            cv = std_slope / abs_mean

        # Classification
        if np.isnan(cv):
            description = "homogeneous"
        elif cv < 0.3:
            description = "homogeneous"
        elif cv < 1.0:
            description = "moderately heterogeneous"
        else:
            description = "highly heterogeneous"

        return {
            "heterogeneity_score": float(cv) if not np.isnan(cv) else float("nan"),
            "description": description,
            "n_observations": n_obs,
        }


def analyze_relationships(
    fit: Union["ModelFit", "WorkflowFit"],
    data: pd.DataFrame,
    target_col: str,
    features: Optional[List[str]] = None,
    method: Literal["pdp", "ice", "ale"] = "pdp",
    grid_resolution: int = 50,
) -> Dict[str, pd.DataFrame]:
    """
    Convenience function for relationship analysis.

    Parameters
    ----------
    fit : ModelFit or WorkflowFit
        Fitted model
    data : pd.DataFrame
        Training data
    target_col : str
        Target variable name
    features : list of str, optional
        Features to analyze (default: top 10 by importance)
    method : str
        'pdp', 'ice', or 'ale'
    grid_resolution : int
        Grid resolution for feature axis

    Returns
    -------
    dict
        Maps feature → relationship DataFrame

    Examples
    --------
    >>> from py_story.analysis import analyze_relationships
    >>> pdps = analyze_relationships(fit, data, 'sales', method='pdp')
    >>> print(pdps['temperature'])
    """
    analyzer = RelationshipAnalyzer(fit, data, target_col)
    return analyzer.analyze(features, method, grid_resolution)
