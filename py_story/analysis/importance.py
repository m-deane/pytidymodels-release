"""
Feature importance analysis module.

Provides unified feature importance scoring across multiple methods:
- SHAP values (model-agnostic)
- Permutation importance (model-agnostic)
- Model coefficients (linear models only)

Combines these into a single ranked DataFrame with importance categories.
"""

from typing import Optional, Union, Literal, TYPE_CHECKING
import pandas as pd
import numpy as np
import warnings

if TYPE_CHECKING:
    from py_parsnip import ModelFit
    from py_workflows import WorkflowFit

#: A feature holding at least this share of the total importance is "critical".
SHARE_CRITICAL = 0.30
#: A feature holding at least this share (and under ``SHARE_CRITICAL``) is "moderate".
SHARE_MODERATE = 0.10


def share_category(share: float) -> str:
    """Category for a feature's share of total importance.

    ``critical`` at 30% and up, ``moderate`` at 10% and up, else ``minor``. Unlike the
    rank band in ``importance_category`` this depends on how much importance a
    feature holds, so 5 near-equal features are not forced into "critical" and
    "minor" tiers.
    """
    if share is None or not np.isfinite(share):
        return "minor"
    if share >= SHARE_CRITICAL:
        return "critical"
    if share >= SHARE_MODERATE:
        return "moderate"
    return "minor"


class ImportanceAnalyzer:
    """
    Unified feature importance analysis.

    Combines SHAP values, permutation importance, and model coefficients
    into a single ranked importance DataFrame.
    """

    def __init__(self, fit: Union["ModelFit", "WorkflowFit"], data: pd.DataFrame, target_col: str):
        """
        Initialize importance analyzer.

        Parameters
        ----------
        fit : ModelFit or WorkflowFit
            Fitted model to analyze
        data : pd.DataFrame
            Training data used for importance calculation
        target_col : str
            Name of target variable
        """
        self.fit = fit
        self.data = data
        self.target_col = target_col
        self._shap_importance = None
        self._perm_importance = None
        self._coefficient_importance = None

    def analyze(
        self,
        method: Literal["auto", "shap", "permutation", "coefficients"] = "auto",
        top_n: Optional[int] = None,
        shap_background_size: int = 100,
    ) -> pd.DataFrame:
        """
        Compute feature importance using specified method(s).

        Parameters
        ----------
        method : str
            Importance method:
            - "auto": Use SHAP if available, fall back to permutation, then to
              coefficients (or native tree importances)
            - "shap": SHAP values only
            - "permutation": Permutation importance only
            - "coefficients": Model coefficients only (linear models)
        top_n : int, optional
            Return only top N features
        shap_background_size : int
            Background sample size for SHAP

        Returns
        -------
        pd.DataFrame
            Feature importance with columns:
            - feature: Variable name
            - shap_importance: Mean absolute SHAP value (if computed)
            - permutation_importance: Permutation importance (if computed)
            - coefficient: Model coefficient (if available)
            - coefficient_abs: Absolute coefficient (if available)
            - importance: Primary importance score (method-dependent). For
              ``method="coefficients"`` on a linear model this is the standardised
              coefficient ``|coefficient| * std(feature)``, so the ranking does not
              depend on the units a column is stored in.
            - coefficient_standardized: ``coefficient * std(feature)`` (coefficients
              method only)
            - rank: Overall importance rank (1 = most important)
            - importance_category: rank band: top 20% 'critical', next 30%
              'moderate', rest 'minor'
            - importance_share: the feature's share of the summed importance
            - importance_category_share: 'critical' (share >= 30%), 'moderate'
              (share >= 10%) or 'minor'; the narratives read this column

        Examples
        --------
        >>> analyzer = ImportanceAnalyzer(fit, train_data, 'sales')
        >>> importance_df = analyzer.analyze(method='auto', top_n=10)
        >>> print(importance_df[['feature', 'importance', 'importance_category']])
        """
        if method == "auto":
            # Try SHAP first, fall back to permutation, then coefficients/importances
            try:
                return self._analyze_shap(shap_background_size, top_n)
            except Exception as e:
                warnings.warn(f"SHAP analysis failed: {e}. Falling back to permutation.")
                try:
                    return self._analyze_permutation(top_n)
                except Exception as e2:
                    warnings.warn(
                        f"Permutation analysis failed: {e2}. Falling back to coefficients."
                    )
                    return self._analyze_coefficients(top_n)

        elif method == "shap":
            return self._analyze_shap(shap_background_size, top_n)

        elif method == "permutation":
            return self._analyze_permutation(top_n)

        elif method == "coefficients":
            return self._analyze_coefficients(top_n)

        else:
            raise ValueError(f"Unknown method: {method}")

    def _analyze_shap(self, background_size: int, top_n: Optional[int]) -> pd.DataFrame:
        """Compute SHAP-based importance."""
        # Get SHAP values from fit.explain()
        shap_df = self.fit.explain(
            self.data,
            method="auto",
            background_size=background_size,
            check_additivity=False,  # Skip for speed
        )

        # Aggregate by feature (mean absolute SHAP)
        importance = (
            shap_df.groupby("variable")["abs_shap"]
            .mean()
            .reset_index()
            .rename(columns={"variable": "feature", "abs_shap": "shap_importance"})
        )

        # Add coefficient info if available
        importance = self._add_coefficients(importance)

        # Set primary importance
        importance["importance"] = importance["shap_importance"]

        # Rank and categorize
        importance = self._rank_and_categorize(importance, top_n)

        self._shap_importance = importance
        return importance

    def _analyze_permutation(self, top_n: Optional[int]) -> pd.DataFrame:
        """
        Compute permutation-based importance.

        Delegates to py_sensitivity.sensitivity(method='pfi') as of the
        sensitivity package migration. The result is rebuilt into the
        py_story DataFrame schema (columns: feature, permutation_importance,
        permutation_std, coefficient, coefficient_abs, importance, rank,
        importance_category) so existing downstream code keeps working.
        """
        from py_sensitivity import sensitivity as _sensitivity

        result = _sensitivity(
            fit=self.fit,
            data=self.data,
            method="pfi",
            target=self.target_col,
            n_repeats=10,
            random_state=42,
            exclude_features=[self.target_col],
            caveats=False,
        )

        # Re-shape the SensitivityResult.scores frame into the py_story
        # importance schema. Extra columns from the sensitivity result are
        # dropped; the importance column is renamed to permutation_importance.
        scores = result.scores.copy()
        importance = pd.DataFrame(
            {
                "feature": scores["feature"].values,
                "permutation_importance": scores["importance"].values,
                "permutation_std": scores["importance_std"].values,
            }
        )

        # Add coefficient info if available
        importance = self._add_coefficients(importance)

        # Set primary importance
        importance["importance"] = importance["permutation_importance"]

        # Rank and categorize
        importance = self._rank_and_categorize(importance, top_n)

        self._perm_importance = importance
        return importance

    def _analyze_coefficients(self, top_n: Optional[int]) -> pd.DataFrame:
        """Extract model coefficients or feature importances as importance."""
        # Extract coefficients from model outputs
        _, coeffs, _ = self.fit.extract_outputs()

        if coeffs is None or len(coeffs) == 0:
            raise ValueError("No coefficients available (non-linear model?)")

        # Determine the name column (variable or term)
        name_col = "variable" if "variable" in coeffs.columns else "term"
        if name_col not in coeffs.columns:
            raise ValueError("No variable/term column in coefficients DataFrame")

        # Filter out intercept
        coeffs = coeffs[coeffs[name_col] != "Intercept"].copy()

        # NestedWorkflowFit.extract_outputs() stacks every group's coefficients
        # into this same frame tagged with a 'group' column — collapse those
        # per-group rows into one row per feature before building the
        # importance table, otherwise every feature is double-counted (once
        # per group) below.
        coeffs = self._collapse_group_coefficients(coeffs, name_col)

        # Tree-based models return 'importance' column instead of 'coefficient'
        if "coefficient" in coeffs.columns:
            # Check for real statistical coefficients (not tree feature importances)
            # Tree-based models may return feature importances as 'coefficient' but have
            # all-NaN std_error and p_value columns
            has_stats = True
            if "std_error" in coeffs.columns and coeffs["std_error"].isna().all():
                if "p_value" in coeffs.columns and coeffs["p_value"].isna().all():
                    has_stats = False

            importance = pd.DataFrame(
                {
                    "feature": coeffs[name_col].values,
                    "coefficient": coeffs["coefficient"].values,
                    "coefficient_abs": coeffs["coefficient_abs"].values,
                    "coefficient_std_error": (
                        coeffs["std_error"].values if "std_error" in coeffs.columns else np.nan
                    ),
                    "coefficient_p_value": (
                        coeffs["p_value"].values if "p_value" in coeffs.columns else np.nan
                    ),
                }
            )
            importance["importance"] = importance["coefficient_abs"]
            importance["method"] = "coefficients"
            if has_stats:
                importance = self._standardise_coefficients(importance)

        elif "importance" in coeffs.columns:
            # Tree-based models: use native feature importance
            importance = pd.DataFrame(
                {
                    "feature": coeffs[name_col].values,
                    "importance": coeffs["importance"].values,
                }
            )
            importance["method"] = "native_importance"
        else:
            raise ValueError("No coefficient or importance column in coefficients DataFrame")

        # Rank and categorize
        importance = self._rank_and_categorize(importance, top_n)

        self._coefficient_importance = importance
        return importance

    def _feature_stds(self, names) -> dict:
        """Standard deviation of each model input, as the model saw it.

        Uses the recipe-baked training data when the fit has a prepared recipe (so a
        ``step_normalize`` column has std 1), else the raw data. Names with no numeric
        column are left out.
        """
        frames = []
        pre = getattr(self.fit, "pre", None)
        if pre is not None and hasattr(pre, "bake"):
            try:
                frames.append(pre.bake(self.data))
            except Exception:
                pass
        frames.append(self.data)
        stds = {}
        for name in names:
            for frame in frames:
                if name in frame.columns and pd.api.types.is_numeric_dtype(frame[name]):
                    value = float(frame[name].std())
                    if np.isfinite(value):
                        stds[name] = value
                        break
        return stds

    def _standardise_coefficients(self, importance: pd.DataFrame) -> pd.DataFrame:
        """Rank by ``|coefficient| * std(feature)`` so the order ignores storage units.

        A raw ``|coefficient|`` ranks a column stored in cents below the same column
        stored in dollars. When a feature's spread cannot be found the table keeps the
        raw coefficient for every feature and warns, because a mix of scales ranks
        nothing.
        """
        stds = self._feature_stds(list(importance["feature"]))
        missing = [f for f in importance["feature"] if f not in stds]
        if missing:
            warnings.warn(
                "Coefficient importance could not be standardised because no numeric "
                f"column was found for {missing}; ranking by the raw |coefficient|, "
                "which depends on the units each column is stored in."
            )
            importance["importance_basis"] = "raw_coefficient"
            return importance
        importance["feature_std"] = importance["feature"].map(stds).values
        importance["coefficient_standardized"] = (
            importance["coefficient"] * importance["feature_std"]
        )
        importance["importance"] = importance["coefficient_standardized"].abs()
        importance["importance_basis"] = "standardized_coefficient"
        return importance

    def _add_coefficients(self, importance_df: pd.DataFrame) -> pd.DataFrame:
        """Add coefficient information to importance DataFrame."""
        try:
            _, coeffs, _ = self.fit.extract_outputs()
            if coeffs is not None and len(coeffs) > 0:
                # Determine the name column
                name_col = "variable" if "variable" in coeffs.columns else "term"

                # Filter out intercept
                coeffs = coeffs[coeffs[name_col] != "Intercept"].copy()

                if "coefficient" in coeffs.columns:
                    # NestedWorkflowFit stacks one coefficient row per (group,
                    # feature) — collapse to one row per feature *before*
                    # merging, otherwise the merge fans out and duplicates
                    # every row of importance_df that matches a multi-group
                    # feature (see _collapse_group_coefficients docstring).
                    coeffs = self._collapse_group_coefficients(coeffs, name_col)

                    # Linear models: merge coefficients
                    coef_subset = coeffs[[name_col, "coefficient", "coefficient_abs"]].rename(
                        columns={name_col: "feature"}
                    )

                    importance_df = importance_df.merge(coef_subset, on="feature", how="left")
                else:
                    # Tree-based: no linear coefficients
                    importance_df["coefficient"] = np.nan
                    importance_df["coefficient_abs"] = np.nan
        except Exception:
            # Model doesn't have coefficients (e.g., tree-based)
            if "coefficient" not in importance_df.columns:
                importance_df["coefficient"] = np.nan
                importance_df["coefficient_abs"] = np.nan

        return importance_df

    @staticmethod
    def _collapse_group_coefficients(coeffs: pd.DataFrame, name_col: str) -> pd.DataFrame:
        """Collapse NestedWorkflowFit's per-group coefficient rows into one row per feature.

        ``NestedWorkflowFit.extract_outputs()`` (``py_workflows/workflow.py``)
        stacks every group's coefficients into one long frame tagged with a
        ``group`` column, so a feature fit across N groups appears as N rows
        with N different coefficient values. Building (or merging) an
        importance table directly from that stacked frame double-counts the
        feature once per group, corrupting the row count, rank, and — via
        ``.iloc[0]`` lookups downstream — silently reporting whichever
        group's coefficient happens to sort first while dropping the rest.

        When *coeffs* has no ``group`` column (a plain ``ModelFit`` /
        ``WorkflowFit``, already one row per feature) it is returned
        unchanged aside from adding ``coefficient_abs`` if missing, so
        callers can rely on that column always being present.

        Uses the mean of each group's *absolute* coefficient for
        ``coefficient_abs`` (not the absolute value of the mean coefficient)
        so that groups whose coefficients disagree in sign don't cancel out
        into a falsely small importance score. Tree-based engines that report
        native ``importance`` instead of ``coefficient`` are collapsed the
        same way (plain mean, since feature importances are non-negative).
        """
        has_coefficient = "coefficient" in coeffs.columns
        has_importance = "importance" in coeffs.columns
        if not has_coefficient and not has_importance:
            return coeffs

        if "group" not in coeffs.columns:
            if has_coefficient and "coefficient_abs" not in coeffs.columns:
                coeffs = coeffs.copy()
                coeffs["coefficient_abs"] = coeffs["coefficient"].abs()
            return coeffs

        agg_kwargs = {"n_groups": ("group", "nunique")}
        if has_coefficient:
            agg_kwargs["coefficient"] = ("coefficient", "mean")
            agg_kwargs["coefficient_abs"] = ("coefficient", lambda s: s.abs().mean())
        if has_importance:
            agg_kwargs["importance"] = ("importance", "mean")
        if "std_error" in coeffs.columns:
            agg_kwargs["std_error"] = ("std_error", "mean")
        if "p_value" in coeffs.columns:
            agg_kwargs["p_value"] = ("p_value", "mean")

        return coeffs.groupby(name_col, sort=False).agg(**agg_kwargs).reset_index()

    def _rank_and_categorize(
        self, importance_df: pd.DataFrame, top_n: Optional[int]
    ) -> pd.DataFrame:
        """Add rank and category columns."""
        # Sort by importance
        importance_df = importance_df.sort_values("importance", ascending=False).reset_index(
            drop=True
        )

        # Add rank
        importance_df["rank"] = range(1, len(importance_df) + 1)

        # Categorize importance
        # Top 20% → critical, Next 30% → moderate, Rest → minor
        n_features = len(importance_df)
        critical_threshold = int(np.ceil(n_features * 0.2))
        moderate_threshold = int(np.ceil(n_features * 0.5))

        importance_df["importance_category"] = "minor"
        importance_df.loc[importance_df["rank"] <= moderate_threshold, "importance_category"] = (
            "moderate"
        )
        importance_df.loc[importance_df["rank"] <= critical_threshold, "importance_category"] = (
            "critical"
        )

        # Share-of-total categories (the narratives read these)
        total = importance_df["importance"].clip(lower=0).sum()
        if total > 0:
            importance_df["importance_share"] = importance_df["importance"].clip(lower=0) / total
        else:
            importance_df["importance_share"] = 0.0
        importance_df["importance_category_share"] = importance_df["importance_share"].map(
            share_category
        )

        # Filter to top N if requested
        if top_n is not None:
            importance_df = importance_df.head(top_n)

        return importance_df


def analyze_importance(
    fit: Union["ModelFit", "WorkflowFit"],
    data: pd.DataFrame,
    target_col: str,
    method: Literal["auto", "shap", "permutation", "coefficients"] = "auto",
    top_n: Optional[int] = None,
    shap_background_size: int = 100,
) -> pd.DataFrame:
    """
    Convenience function for feature importance analysis.

    Parameters
    ----------
    fit : ModelFit or WorkflowFit
        Fitted model to analyze
    data : pd.DataFrame
        Training data
    target_col : str
        Target variable name
    method : str
        Importance method ('auto', 'shap', 'permutation', 'coefficients')
    top_n : int, optional
        Return only top N features
    shap_background_size : int
        Background sample size for SHAP

    Returns
    -------
    pd.DataFrame
        Feature importance DataFrame

    Examples
    --------
    >>> from py_story.analysis import analyze_importance
    >>> importance = analyze_importance(fit, train_data, 'sales', method='shap', top_n=10)
    >>> print(importance[['feature', 'importance', 'importance_category']])
    """
    analyzer = ImportanceAnalyzer(fit, data, target_col)
    return analyzer.analyze(method, top_n, shap_background_size)
