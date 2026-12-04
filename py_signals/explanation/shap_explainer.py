"""
SHAP-based explanation of divergence drivers.

Provides tools to understand:
- Which features contribute most to current divergence
- How feature contributions change over time
- Feature importance rankings
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from py_signals.utils.validation import _series_keys

if TYPE_CHECKING:
    from py_signals.core.divergence_panel import DivergencePanel


@dataclass(frozen=True)
class FeatureContribution:
    """
    Contribution of a single feature to divergence.

    Attributes
    ----------
    feature_name : str
        Name of the feature
    contribution : float
        SHAP value / contribution amount
    feature_value : float
        Current value of the feature
    contribution_pct : float
        Contribution as percentage of total
    direction : str
        "positive" or "negative" contribution to divergence
    """

    feature_name: str
    contribution: float
    feature_value: float
    contribution_pct: float
    direction: str

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "feature_name": self.feature_name,
            "contribution": self.contribution,
            "feature_value": self.feature_value,
            "contribution_pct": self.contribution_pct,
            "direction": self.direction,
        }


@dataclass
class ExplanationResult:
    """
    Result of divergence explanation.

    Attributes
    ----------
    observation_date : pd.Timestamp
        Date of the explanation
    target_period : str
        Target period being explained
    divergence : float
        Total divergence being explained
    base_value : float
        Expected divergence (model baseline)
    contributions : list[FeatureContribution]
        Feature contributions sorted by absolute importance
    features_df : pd.DataFrame
        Feature values used in explanation
    shap_values : np.ndarray | None
        Raw SHAP values if available
    used_synthetic_features : bool
        True when the explainer rebuilt features from fundamental/forward
        levels (level reconstruction, not exogenous drivers).
    """

    observation_date: pd.Timestamp
    target_period: str
    divergence: float
    base_value: float
    contributions: list[FeatureContribution] = field(default_factory=list)
    features_df: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())
    shap_values: np.ndarray | None = None
    used_synthetic_features: bool = False

    @property
    def n_features(self) -> int:
        """Number of features in explanation."""
        return len(self.contributions)

    @property
    def top_positive(self) -> list[FeatureContribution]:
        """Top features with positive contribution."""
        return [c for c in self.contributions if c.direction == "positive"]

    @property
    def top_negative(self) -> list[FeatureContribution]:
        """Top features with negative contribution."""
        return [c for c in self.contributions if c.direction == "negative"]

    @property
    def confidence(self) -> float:
        """
        Confidence in explanation (0-1).

        Based on how well the SHAP values explain the total divergence.
        Higher values indicate better explanation coverage.
        """
        if not self.contributions:
            return 0.0
        total_contrib = sum(abs(c.contribution) for c in self.contributions)
        if total_contrib == 0:
            return 0.0
        # How much of divergence is explained by features
        explained = abs(self.divergence - self.base_value)
        if explained == 0:
            return 1.0
        coverage = min(1.0, total_contrib / (abs(explained) + 0.0001))
        return coverage

    @property
    def explained_divergence(self) -> float:
        """
        Portion of divergence explained by features.

        Sum of all feature contributions.
        """
        return sum(c.contribution for c in self.contributions)

    @property
    def dominant_factors(self) -> list[str]:
        """
        Features that contribute >10% to explanation.

        Returns list of feature names that are major drivers.
        """
        return [
            c.feature_name for c in self.contributions if abs(c.contribution_pct) > 10.0
        ]

    def top_features(self, n: int = 5) -> list[FeatureContribution]:
        """
        Get top N features by absolute contribution.

        Parameters
        ----------
        n : int, default 5
            Number of top features to return

        Returns
        -------
        list[FeatureContribution]
            Top N contributors sorted by absolute contribution
        """
        return sorted(
            self.contributions,
            key=lambda c: abs(c.contribution),
            reverse=True,
        )[:n]

    def to_dataframe(self) -> pd.DataFrame:
        """Convert contributions to DataFrame."""
        if not self.contributions:
            return pd.DataFrame(
                columns=[
                    "feature_name",
                    "contribution",
                    "feature_value",
                    "contribution_pct",
                    "direction",
                ]
            )
        return pd.DataFrame([c.to_dict() for c in self.contributions])

    def summary(self, top_n: int = 5) -> str:
        """Generate text summary of explanation."""
        lines = [
            f"Divergence Explanation for {self.target_period}",
            f"Date: {self.observation_date.date()}",
            "=" * 50,
            f"Total Divergence: {self.divergence:.2f}",
            f"Base Value: {self.base_value:.2f}",
            "",
            f"Top {top_n} Positive Contributors:",
        ]

        for c in self.top_positive[:top_n]:
            lines.append(
                f"  {c.feature_name}: +{c.contribution:.3f} "
                f"({c.contribution_pct:.1f}%)"
            )

        lines.append("")
        lines.append(f"Top {top_n} Negative Contributors:")

        for c in self.top_negative[:top_n]:
            lines.append(
                f"  {c.feature_name}: {c.contribution:.3f} "
                f"({c.contribution_pct:.1f}%)"
            )

        return "\n".join(lines)


class DivergenceExplainer:
    """
    Explains divergence using SHAP or feature decomposition.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    feature_columns : list[str], optional
        Columns to use as features. If None, uses all numeric columns
        except standard divergence columns.
    model_type : str, default "tree"
        Type of surrogate model for SHAP:
        - "tree": Uses TreeExplainer with gradient boosting
        - "linear": Uses LinearExplainer
        - "kernel": Uses KernelExplainer (slower but model-agnostic)
    """

    def __init__(
        self,
        panel: DivergencePanel,
        feature_columns: list[str] | None = None,
        model_type: str = "tree",
    ) -> None:
        self._panel = panel
        self._model_type = model_type
        self._model = None
        self._explainer = None
        self._feature_columns = feature_columns
        self._is_fitted = False
        self._used_synthetic_features = False

        # Get data
        self._df = panel.to_dataframe()

        # Determine feature columns
        if feature_columns is None:
            exclude_cols = {
                "observation_date",
                "target_period",
                "relative_horizon",
                "divergence",
                "fundamental_value",
                "forward_value",
                "settlement_value",
                "data_vintage",
            }
            self._feature_columns = [
                c
                for c in self._df.columns
                if c not in exclude_cols and self._df[c].dtype in [np.float64, np.int64]
            ]

        # If no features, create synthetic ones and label the path.
        if not self._feature_columns:
            self._create_synthetic_features()
            self._used_synthetic_features = True

    def _create_synthetic_features(self) -> None:
        """Create synthetic features from available data."""
        df = self._df.copy()

        # Create features from existing columns
        if "fundamental_value" in df.columns and "forward_value" in df.columns:
            df["fundamental_level"] = df["fundamental_value"]
            df["forward_level"] = df["forward_value"]
            # A zero forward has no defined ratio: NaN, so the existing dropna
            # excludes the row instead of training on a ~1e10 outlier.
            df["price_ratio"] = df["fundamental_value"] / df["forward_value"].where(
                df["forward_value"] != 0
            )

        if "relative_horizon" in df.columns:
            df["horizon_factor"] = df["relative_horizon"]
            df["near_settlement"] = (df["relative_horizon"] <= 2).astype(float)

        # Rolling features. More than one series rolls inside the series, in
        # observation-date order, so another group's rows cannot enter the window.
        if len(df) > 10:
            keys = _series_keys(df, "target_period")
            if "group" in keys:
                df = df.sort_values(
                    ["group", "target_period", "observation_date"], kind="mergesort"
                )
            df["divergence_ma5"] = df.groupby(keys, sort=False)["divergence"].transform(
                lambda x: x.rolling(5, min_periods=1).mean()
            )
            df["divergence_std5"] = df.groupby(keys, sort=False)[
                "divergence"
            ].transform(lambda x: x.rolling(5, min_periods=1).std())

        self._df = df
        self._feature_columns = [
            c
            for c in [
                "fundamental_level",
                "forward_level",
                "price_ratio",
                "horizon_factor",
                "near_settlement",
                "divergence_ma5",
                "divergence_std5",
            ]
            if c in df.columns
        ]

    def _fit_for_date(self, as_of: pd.Timestamp) -> None:
        """
        Fit the surrogate model using only data available up to `as_of`.

        This prevents look-ahead bias: the model is trained exclusively on
        observations where observation_date <= as_of.

        Parameters
        ----------
        as_of : pd.Timestamp
            The explanation date; only data on or before this date is used.
        """
        try:
            import shap
            from sklearn.ensemble import GradientBoostingRegressor
            from sklearn.linear_model import Ridge
        except ImportError as e:
            raise ImportError(
                "SHAP and scikit-learn required for explanation. "
                "Install with: pip install shap scikit-learn"
            ) from e

        # Filter to data available as-of the explanation date (no look-ahead)
        mask = pd.to_datetime(self._df["observation_date"]) <= as_of
        train_df = self._df[mask].dropna(subset=self._feature_columns + ["divergence"])
        X = train_df[self._feature_columns].values
        y = train_df["divergence"].values

        if len(X) < 10:
            raise ValueError(
                f"Insufficient data for fitting explainer as of {as_of.date()} "
                f"(need >= 10 rows, got {len(X)})"
            )

        # Fit surrogate model on as-of data only
        if self._model_type == "linear":
            self._model = Ridge(alpha=1.0)
            self._model.fit(X, y)
            self._explainer = shap.LinearExplainer(
                self._model,
                X,
                feature_names=self._feature_columns,
            )
        else:  # tree or kernel
            self._model = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=4,
                random_state=42,
            )
            self._model.fit(X, y)

            if self._model_type == "tree":
                self._explainer = shap.TreeExplainer(self._model)
            else:  # kernel
                background = shap.sample(X, min(100, len(X)))
                self._explainer = shap.KernelExplainer(self._model.predict, background)

        self._is_fitted = True
        self._fitted_as_of = as_of

    def fit(self) -> DivergenceExplainer:
        """
        Fit the surrogate model for SHAP explanation using all available data.

        For bias-free per-date explanations, use explain() directly which
        automatically re-fits the model on data available up to the explanation date.

        Returns
        -------
        self
            Fitted explainer
        """
        # Fit on all data — used only when called directly (not via explain())
        latest_date = pd.to_datetime(self._df["observation_date"]).max()
        self._fit_for_date(latest_date)
        return self

    def explain(
        self,
        observation_date: pd.Timestamp | str,
        target_period: str,
    ) -> ExplanationResult:
        """
        Explain divergence for a specific observation.

        Parameters
        ----------
        observation_date : pd.Timestamp or str
            Date to explain
        target_period : str
            Target period to explain

        Returns
        -------
        ExplanationResult
            Explanation with feature contributions
        """
        if isinstance(observation_date, str):
            observation_date = pd.Timestamp(observation_date)

        if self._used_synthetic_features:
            warnings.warn(
                "explain_divergence is using synthetic level-reconstruction "
                "features (fundamental_level, forward_level, price_ratio). "
                "These rebuild the divergence constituents; pass exogenous "
                "feature_columns for a causal explanation.",
                UserWarning,
                stacklevel=2,
            )

        # Find the observation
        mask = (self._df["observation_date"] == observation_date) & (
            self._df["target_period"] == target_period
        )
        obs_df = self._df[mask]

        if len(obs_df) == 0:
            raise ValueError(
                f"No observation found for date={observation_date}, "
                f"target_period={target_period}"
            )

        obs = obs_df.iloc[0]
        missing = [f for f in self._feature_columns if pd.isna(obs[f])]
        if missing:
            hint = (
                " (price_ratio is undefined where forward_value == 0)"
                if "price_ratio" in missing
                else ""
            )
            raise ValueError(
                f"Cannot explain date={observation_date}, target_period="
                f"{target_period}: feature(s) {missing} are undefined for this "
                f"observation{hint}."
            )

        # Re-fit the surrogate model on data available up to observation_date only.
        # This prevents look-ahead bias: each explanation uses only past data.
        self._fit_for_date(observation_date)

        X = obs[self._feature_columns].values.reshape(1, -1)
        divergence = obs["divergence"]

        # Get SHAP values
        shap_values = self._explainer.shap_values(X)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_values = shap_values.flatten()

        # TreeExplainer.expected_value is a scalar on some shap builds and a
        # one-element array on others. float() on the array raises, and the
        # check has to happen first. The fallback mean uses only rows on or
        # before the explanation date, matching the fit.
        raw_base = getattr(self._explainer, "expected_value", None)
        if raw_base is None:
            known = pd.to_datetime(self._df["observation_date"]) <= observation_date
            base_value = float(self._df.loc[known, "divergence"].mean())
        else:
            base_value = float(np.asarray(raw_base, dtype=float).reshape(-1)[0])

        # Create feature contributions
        total_abs = np.abs(shap_values).sum()
        contributions = []

        for i, feat in enumerate(self._feature_columns):
            contrib = float(shap_values[i])
            feat_val = float(X[0, i])
            contrib_pct = (abs(contrib) / total_abs * 100) if total_abs > 0 else 0

            contributions.append(
                FeatureContribution(
                    feature_name=feat,
                    contribution=contrib,
                    feature_value=feat_val,
                    contribution_pct=contrib_pct,
                    direction="positive" if contrib > 0 else "negative",
                )
            )

        # Sort by absolute contribution
        contributions.sort(key=lambda c: abs(c.contribution), reverse=True)

        return ExplanationResult(
            observation_date=observation_date,
            target_period=target_period,
            divergence=divergence,
            base_value=base_value,
            contributions=contributions,
            features_df=obs_df[self._feature_columns].copy(),
            shap_values=shap_values,
            used_synthetic_features=self._used_synthetic_features,
        )

    def explain_period(
        self,
        target_period: str,
        top_n: int = 5,
    ) -> pd.DataFrame:
        """
        Explain divergence evolution for an entire target period.

        Parameters
        ----------
        target_period : str
            Target period to explain
        top_n : int, default 5
            Number of top features to track

        Returns
        -------
        pd.DataFrame
            Time series of feature contributions
        """
        # Note: each call to self.explain() re-fits the model on as-of data to prevent
        # look-ahead bias. No top-level fit() call is needed here.
        mask = self._df["target_period"] == target_period
        period_df = self._df[mask].sort_values("observation_date")

        if len(period_df) == 0:
            raise ValueError(f"No data found for target_period={target_period}")

        results = []
        for _, row in period_df.iterrows():
            try:
                explanation = self.explain(
                    observation_date=row["observation_date"],
                    target_period=target_period,
                )

                result = {
                    "observation_date": row["observation_date"],
                    "divergence": explanation.divergence,
                }

                # Add top feature contributions
                for c in explanation.contributions[:top_n]:
                    result[f"{c.feature_name}_contrib"] = c.contribution

                results.append(result)
            except Exception:
                continue

        return pd.DataFrame(results)

    def feature_importance(self) -> pd.DataFrame:
        """
        Calculate overall feature importance across all observations.

        Returns
        -------
        pd.DataFrame
            Feature importance rankings
        """
        if not self._is_fitted:
            self.fit()

        # Get all valid observations
        df = self._df.dropna(subset=self._feature_columns + ["divergence"])
        X = df[self._feature_columns].values

        # Calculate SHAP values for all
        shap_values = self._explainer.shap_values(X)
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        # Calculate mean absolute SHAP values
        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        total = mean_abs_shap.sum()

        importance_data = []
        for i, feat in enumerate(self._feature_columns):
            importance_data.append(
                {
                    "feature": feat,
                    "importance": mean_abs_shap[i],
                    "importance_pct": (
                        (mean_abs_shap[i] / total * 100) if total > 0 else 0
                    ),
                }
            )

        importance_df = pd.DataFrame(importance_data)
        return importance_df.sort_values("importance", ascending=False).reset_index(
            drop=True
        )


def explain_divergence(
    panel: DivergencePanel,
    observation_date: pd.Timestamp | str,
    target_period: str,
    model_type: str = "tree",
) -> ExplanationResult:
    """
    Explain divergence for a specific observation.

    Convenience function that creates an explainer and explains in one step.

    Parameters
    ----------
    panel : DivergencePanel
        Panel with divergence data
    observation_date : pd.Timestamp or str
        Date to explain
    target_period : str
        Target period to explain
    model_type : str, default "tree"
        Type of surrogate model ("tree", "linear", "kernel")

    Returns
    -------
    ExplanationResult
        Explanation with feature contributions

    Examples
    --------
    >>> result = explain_divergence(panel, "2024-01-15", "2024-03")
    >>> print(result.summary())
    >>> top_features = result.top_positive[:3]
    """
    explainer = DivergenceExplainer(panel, model_type=model_type)
    return explainer.explain(observation_date, target_period)
