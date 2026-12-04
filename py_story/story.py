"""
Core ModelStory and StorySet classes for stakeholder-friendly model explanations.
"""

from typing import Optional, Union, List, Dict, Literal, TYPE_CHECKING
import pandas as pd
import numpy as np
import warnings
import plotly.graph_objects as go

from py_story.analysis.importance import ImportanceAnalyzer
from py_story.analysis.relationships import RelationshipAnalyzer
from py_story.analysis.causal_attribution import CausalAnalyzer
from py_workflows.economic_constraints import check_sign_consistency

if TYPE_CHECKING:
    from py_parsnip import ModelFit
    from py_workflows import WorkflowFit


def _relationships_to_dataframe(relationships: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack a feature → DataFrame relationships dict into a single tidy DataFrame.

    Parameters
    ----------
    relationships : dict
        Mapping of feature name → per-feature relationship DataFrame, as
        returned by :meth:`ModelStory.analyze_relationships`.

    Returns
    -------
    pd.DataFrame
        Long-format table with ``feature`` as the first column, followed by
        all columns from each per-feature DataFrame.  An empty DataFrame
        (zero rows, zero columns) is returned when *relationships* is empty.
    """
    if not relationships:
        return pd.DataFrame()

    frames = []
    for feature_name, df in relationships.items():
        if df is None or len(df) == 0:
            continue
        frame = df.copy()
        frame.insert(0, "feature", feature_name)
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def _fit_spec(fit):
    """Return the ``ModelSpec`` behind a ``ModelFit`` or ``WorkflowFit``, or None.

    A ``ModelFit`` carries ``.spec``; a ``WorkflowFit`` carries the ``ModelFit`` as
    ``.fit``. ``.model_fit.spec`` is kept for wrapper objects that expose it.
    """
    for path in (("spec",), ("model_fit", "spec"), ("fit", "spec")):
        obj = fit
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    return None


def _stats_split(stats: pd.DataFrame) -> Optional[str]:
    """Split that ``_read_stat`` quotes from ``stats``: 'test' when present, else 'train'."""
    if stats is None or "split" not in getattr(stats, "columns", []):
        return None
    splits = set(stats["split"].astype(str))
    if "test" in splits:
        return "test"
    return "train" if "train" in splits else None


def _read_stat(stats: pd.DataFrame, metric: str) -> Optional[float]:
    """Read a scalar metric from a long-format ``stats`` DataFrame.

    The library ``stats`` contract is LONG format (``metric``/``value``
    columns) — see ``model_narrator._stat``. This mirrors that access so the
    StorySet performance-comparison section renders for every model set
    (previously it read stats as WIDE, so the lookups were always missing and
    the section was silently omitted).

    Aliases are tried in order (e.g. ``rsq`` resolves ``r_squared``). When a
    ``split`` column is present the test split is preferred (the out-of-sample
    value that matters for model selection), falling back to train / unlabelled
    rows. Wide-format frames are still supported via a column fallback.

    Parameters
    ----------
    stats : pd.DataFrame
        Model-level stats from ``extract_outputs()``.
    metric : str
        Canonical metric name (``"rsq"`` or ``"rmse"``).

    Returns
    -------
    Optional[float]
        The scalar value, or ``None`` if missing/NaN.
    """
    if stats is None or len(stats) == 0:
        return None

    aliases = {
        "rsq": ["rsq", "r_squared", "r2", "R2"],
        "rmse": ["rmse", "RMSE"],
    }
    names_to_try = aliases.get(metric, [metric])

    try:
        if "metric" in stats.columns and "value" in stats.columns:
            for name in names_to_try:
                match = stats.loc[stats["metric"].eq(name)]
                if len(match) == 0:
                    continue
                # Prefer the test split when a split column is present.
                if "split" in match.columns:
                    test_match = match.loc[match["split"].eq("test")]
                    if len(test_match) > 0:
                        match = test_match
                val = float(match["value"].iloc[0])
                return None if np.isnan(val) else val
            return None
        # Wide-format fallback (column-per-metric).
        for name in names_to_try:
            if name in stats.columns:
                val = float(stats[name].iloc[0])
                return None if np.isnan(val) else val
        return None
    except (IndexError, TypeError, ValueError):
        return None


class ModelStory:
    """
    Generate stakeholder-friendly explanations for a single model.

    Combines feature importance, relationship analysis, and causal attribution
    to create comprehensive narratives and visualizations for non-technical
    audiences.

    Parameters
    ----------
    fit : ModelFit or WorkflowFit
        Fitted model to explain
    data : pd.DataFrame
        Training data used for analysis
    target_col : str
        Target variable name
    causal_graph : pd.DataFrame, optional
        Accepted but not used (a ``UserWarning`` says so): labels come from the
        fit's recipe steps and ``domain_knowledge``.
    domain_knowledge : dict, optional
        User-provided causal knowledge mapping feature → description

    Examples
    --------
    >>> from py_story import ModelStory
    >>> from py_parsnip import linear_reg
    >>>
    >>> spec = linear_reg()
    >>> fit = spec.fit(data, 'sales ~ temperature + promotion')
    >>>
    >>> story = ModelStory(fit, data, target_col='sales')
    >>> print(story.generate_executive_summary())
    >>> importance = story.analyze_importance()
    >>> pdps = story.analyze_relationships()
    """

    def __init__(
        self,
        fit: Union["ModelFit", "WorkflowFit"],
        data: pd.DataFrame,
        target_col: str,
        causal_graph: Optional[pd.DataFrame] = None,
        domain_knowledge: Optional[Dict[str, str]] = None,
        feature_units: Optional[Dict[str, str]] = None,
    ):
        """Initialize ModelStory."""
        self.fit = fit
        self.data = data
        self.target_col = target_col
        self.causal_graph = causal_graph
        if causal_graph is not None:
            warnings.warn(
                "ModelStory(causal_graph=...) is stored but not used: causal evidence comes "
                "from the fit's recipe steps and domain_knowledge only, so this graph "
                "changes no label.",
                UserWarning,
                stacklevel=2,
            )
        self.domain_knowledge = domain_knowledge or {}
        self.feature_units = feature_units or {}

        # Analyzers (lazy initialization)
        self._importance_analyzer = None
        self._relationship_analyzer = None
        self._causal_analyzer = None

        # Cached results
        self._importance = None
        self._importance_full = None
        self._relationships = None
        self._causal_classification = None
        self._interactions = None
        self._shap_values = None

    # === HELPERS ===

    def _get_model_type(self) -> Optional[str]:
        """Extract model_type string from the underlying fit object."""
        try:
            spec = _fit_spec(self.fit)
            if spec is not None:
                return getattr(spec, "model_type", None)
            if hasattr(self.fit, "model_type"):
                return self.fit.model_type
        except Exception:
            pass
        return None

    # === ANALYSIS METHODS ===

    def selected_features(self) -> Dict[str, List[str]]:
        """Recipe selection rollup from the fitted workflow, if any.

        Delegates to ``WorkflowFit.selected_features()`` / ``PreparedRecipe``.
        Empty dict when the fit has no selection steps.
        """
        fit = self.fit
        getter = getattr(fit, "selected_features", None)
        if callable(getter):
            try:
                value = getter()
            except Exception:
                return {}
            return dict(value) if value else {}
        return {}

    def analyze_importance(
        self,
        method: Literal["auto", "shap", "permutation", "coefficients"] = "auto",
        top_n: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Analyze feature importance.

        Parameters
        ----------
        method : str
            Importance method ('auto', 'shap', 'permutation', 'coefficients')
        top_n : int, optional
            Return only top N features

        Returns
        -------
        pd.DataFrame
            Feature importance with columns:
            - feature: Variable name
            - importance: Primary importance score
            - rank: Overall importance rank
            - importance_category: 'critical', 'moderate', 'minor'
            - shap_importance: Mean absolute SHAP (if computed)
            - coefficient: Model coefficient (if available)

        Examples
        --------
        >>> importance = story.analyze_importance(method='shap', top_n=10)
        >>> print(importance[['feature', 'importance', 'importance_category']])
        """
        if self._importance_analyzer is None:
            self._importance_analyzer = ImportanceAnalyzer(self.fit, self.data, self.target_col)

        # Keep the whole table: executive summaries need the true feature count and
        # must be able to show a different number of drivers on a later call.
        self._importance_full = self._importance_analyzer.analyze(method, None)
        self._importance = (
            self._importance_full if top_n is None else self._importance_full.head(top_n)
        )
        return self._importance

    def analyze_relationships(
        self,
        features: Optional[List[str]] = None,
        method: Literal["pdp", "ice", "ale"] = "pdp",
        grid_resolution: int = 50,
        return_df: bool = False,
    ) -> Union[Dict[str, pd.DataFrame], pd.DataFrame]:
        """
        Analyze variable-target relationships.

        Parameters
        ----------
        features : list of str, optional
            Features to analyze (default: top 10 by importance)
        method : str
            'pdp' (Partial Dependence), 'ice' (Individual Conditional), 'ale' (Accumulated Local)
        grid_resolution : int
            Number of grid points
        return_df : bool, default False
            When ``True``, return a single tidy ``pd.DataFrame`` instead of a
            ``dict``. The DataFrame has an extra leading ``feature`` column
            (feature name) prepended to the per-feature columns so all features
            are stacked into one long table.  This is equivalent to calling
            ``story.analyze_relationships().to_dataframe()``.

        Returns
        -------
        dict or pd.DataFrame
            When *return_df* is ``False`` (default): maps feature name →
            relationship DataFrame with columns:

            - ``feature_value``: Feature values on grid
            - ``effect``: Predicted effect on target
            - ``relationship_type``: 'linear', 'nonlinear', 'threshold', etc.

            ``method="ice"`` returns wide frames instead (``feature_value``,
            ``obs_0`` ... and ``average``, no ``effect`` column) and does not
            replace the cached curves that ``plot_relationships()`` and
            ``relationships_to_dataframe()`` read.

            When *return_df* is ``True``: a single long-format DataFrame with an
            additional ``feature`` column prepended, enabling downstream
            filtering and plotting without manually looping over the dict.

        Examples
        --------
        >>> pdps = story.analyze_relationships(features=['temperature', 'promotion'])
        >>> temp_pdp = pdps['temperature']
        >>> print(temp_pdp)

        >>> # Tidy long-format table — easy to filter/plot
        >>> df = story.analyze_relationships(features=['temperature'], return_df=True)
        >>> print(df[df['feature'] == 'temperature'])
        """
        if self._relationship_analyzer is None:
            self._relationship_analyzer = RelationshipAnalyzer(self.fit, self.data, self.target_col)

        result = self._relationship_analyzer.analyze(features, method, grid_resolution)
        if method == "ice":
            # ICE frames are wide (feature_value, obs_*, average) with no ``effect``
            # column; they must not replace the curves other readers cache.
            if return_df:
                return _relationships_to_dataframe(result)
            return result
        self._relationships = result

        if return_df:
            return _relationships_to_dataframe(self._relationships)
        return self._relationships

    def relationships_to_dataframe(self) -> pd.DataFrame:
        """Return cached ``analyze_relationships()`` result as a tidy DataFrame.

        Convenience wrapper: call ``analyze_relationships()`` first, then call
        this to get the stacked long-format table without re-running the
        analysis.

        Returns
        -------
        pd.DataFrame
            Long-format table with columns ``feature``, plus the per-feature
            columns from each relationship DataFrame (typically
            ``feature_value``, ``effect``, ``relationship_type``).

        Raises
        ------
        RuntimeError
            If ``analyze_relationships()`` has not been called yet.

        Examples
        --------
        >>> _ = story.analyze_relationships(features=['x1', 'x2'])
        >>> tidy = story.relationships_to_dataframe()
        >>> print(tidy.head())
        """
        if self._relationships is None:
            raise RuntimeError("Call analyze_relationships() before relationships_to_dataframe().")
        return _relationships_to_dataframe(self._relationships)

    def distinguish_causal_predictive(self, features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Classify features as causal vs predictive.

        Parameters
        ----------
        features : list of str, optional
            Features to classify (default: all from importance analysis)

        Returns
        -------
        pd.DataFrame
            Classification with columns:
            - feature: Variable name
            - causal_evidence: 'strong', 'moderate', 'none' ('weak' is reserved, never returned)
            - causal_source: 'pcmci', 'varlingam', 'temporal', 'domain', 'none'
            - causal_strength: Numeric strength score
            - recommendation: How to communicate to stakeholders

        Examples
        --------
        >>> classification = story.distinguish_causal_predictive()
        >>> causal_features = classification[classification['causal_evidence'] == 'strong']
        >>> print(causal_features)
        """
        if self._causal_analyzer is None:
            self._causal_analyzer = CausalAnalyzer(self.fit, self.target_col, self.domain_knowledge)

        # Get features to classify
        if features is None:
            if self._importance is None:
                self.analyze_importance()
            features = self._importance["feature"].tolist()

        self._causal_classification = self._causal_analyzer.classify_relationships(features)
        return self._causal_classification

    def analyze_interactions(
        self, features: Optional[List[str]] = None, top_n: int = 10
    ) -> pd.DataFrame:
        """
        Analyze feature interactions using SHAP interaction values.

        SHAP interaction values quantify how the effect of one feature depends
        on the value of another feature. High interaction values indicate that
        features work together in complex ways.

        Parameters
        ----------
        features : list of str, optional
            Features to analyze interactions for
            Default: top features by importance
        top_n : int
            Return top N strongest interactions

        Returns
        -------
        pd.DataFrame
            Top interactions with columns:
            - feature_1: First feature in pair
            - feature_2: Second feature in pair
            - interaction_strength: Absolute mean SHAP interaction value
            - interaction_type: 'amplifying' or 'dampening'
            - interpretation: Plain-language description

        Examples
        --------
        >>> interactions = story.analyze_interactions(top_n=5)
        >>> print(interactions)
        """
        # Check if SHAP is available
        try:
            import shap
        except ImportError:
            raise ImportError(
                "SHAP required for interaction analysis. " "Install with: pip install shap"
            )

        # Get features to analyze
        if features is None:
            if self._importance is None:
                self.analyze_importance()
            # Use top 5 features by default (interaction matrix is n^2)
            features = self._importance.head(5)["feature"].tolist()

        # Get sklearn estimator and preprocessed features
        # (Same approach as ImportanceAnalyzer)
        if hasattr(self.fit, "extract_fit_parsnip"):
            model_fit = self.fit.extract_fit_parsnip()
            # Apply workflow preprocessing
            try:
                X = self.fit.extract_preprocessed_data(self.data)
                # Drop target and Intercept
                cols_to_drop = [self.target_col, "Intercept"]
                X = X.drop(columns=cols_to_drop, errors="ignore")
            except Exception:
                # Fallback to raw data
                X = self.data.drop(columns=[self.target_col])
        else:
            model_fit = self.fit
            X = self.data.drop(columns=[self.target_col])

        # Get sklearn estimator
        if "model" in model_fit.fit_data:
            estimator = model_fit.fit_data["model"]
        elif "estimator" in model_fit.fit_data:
            estimator = model_fit.fit_data["estimator"]
        else:
            raise ValueError("Cannot extract sklearn estimator for interaction analysis")

        # Filter features to those that exist in preprocessed data
        features_to_analyze = [f for f in features if f in X.columns]
        if len(features_to_analyze) < 2:
            raise ValueError("Need at least 2 features for interaction analysis")

        # Create SHAP explainer based on model type
        # IMPORTANT: Explainer must use ALL features the model was trained on
        try:
            # Try TreeExplainer first (faster and supports interactions)
            explainer = shap.TreeExplainer(estimator)
        except Exception:
            # Fall back to LinearExplainer or KernelExplainer
            try:
                # LinearExplainer needs ALL features the model was trained on
                explainer = shap.LinearExplainer(estimator, X)
            except Exception:
                # Last resort: KernelExplainer (slowest but works for any model)
                warnings.warn(
                    "Using KernelExplainer for interactions - this may be slow. "
                    "Consider using a tree-based model for faster interaction analysis."
                )
                # Background data must have ALL features
                background = shap.sample(X, min(100, len(X)))
                explainer = shap.KernelExplainer(lambda x: estimator.predict(x), background)

        # Compute SHAP interaction values on ALL features
        # (We'll filter to specific feature pairs later)
        if hasattr(explainer, "shap_interaction_values"):
            # TreeExplainer supports native interaction computation
            # Use subset of data for speed if needed
            X_for_shap = X.head(min(500, len(X)))
            interaction_values = explainer.shap_interaction_values(X_for_shap)
        else:
            # LinearExplainer and KernelExplainer don't support native interactions
            # For stakeholder communication, we'll provide a helpful message
            warnings.warn(
                "This model type does not support SHAP interaction analysis. "
                "Use a tree-based model (RandomForest, XGBoost, LightGBM) for feature interactions. "
                "Returning empty interaction results."
            )
            # Return empty results
            interactions_df = pd.DataFrame(
                columns=[
                    "feature_1",
                    "feature_2",
                    "interaction_strength",
                    "interaction_type",
                    "interpretation",
                ]
            )
            self._interactions = interactions_df
            return interactions_df

        # interaction_values shape: (n_samples, n_all_features, n_all_features)
        # Average absolute interaction across all samples
        avg_interactions = np.abs(interaction_values).mean(axis=0)

        # Get column indices for features we want to analyze
        all_feature_names = X.columns.tolist()
        feature_indices = [all_feature_names.index(f) for f in features_to_analyze]

        # Extract interactions only for the specified features
        interactions_list = []
        n_features_to_analyze = len(features_to_analyze)

        for i in range(n_features_to_analyze):
            for j in range(i + 1, n_features_to_analyze):  # Upper triangle only
                feat1 = features_to_analyze[i]
                feat2 = features_to_analyze[j]

                # Get indices in full feature matrix
                idx1 = feature_indices[i]
                idx2 = feature_indices[j]

                # Extract interaction strength from full matrix (absolute value
                # for consistent unsigned magnitude)
                strength = float(np.abs(avg_interactions[idx1, idx2]))

                # Determine interaction type using signed mean
                # Positive mean interaction = amplifying, negative = dampening
                mean_interaction = float(interaction_values[:, idx1, idx2].mean())

                if mean_interaction > 0:
                    int_type = "amplifying"
                    interpretation = (
                        f"When {feat1} and {feat2} are both high (or both low), "
                        f"their combined effect is stronger than expected."
                    )
                else:
                    int_type = "dampening"
                    interpretation = (
                        f"When {feat1} is high and {feat2} is low (or vice versa), "
                        f"their effects partially cancel out."
                    )

                interactions_list.append(
                    {
                        "feature_1": feat1,
                        "feature_2": feat2,
                        "interaction_strength": strength,
                        "interaction_type": int_type,
                        "interpretation": interpretation,
                    }
                )

        # Create DataFrame and sort by strength
        interactions_df = pd.DataFrame(interactions_list)
        interactions_df = (
            interactions_df.sort_values("interaction_strength", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )

        self._interactions = interactions_df
        return interactions_df

    # === NARRATIVE GENERATION ===

    def generate_executive_summary(
        self,
        max_features: int = 5,
        split: str = "test",
    ) -> str:
        """
        Generate executive summary (2-3 paragraphs).

        Parameters
        ----------
        max_features : int
            Number of top features to highlight
        split : str, default "test"
            Which split's metrics to headline in the performance paragraph.
            Allowed values: ``"test"`` (out-of-sample, recommended),
            ``"train"`` (in-sample), or ``"all"``. ``"all"`` does not pool the
            splits: it passes every stats row on and the narrator quotes the
            first match, which is the train row on an evaluated fit, so it
            headlines the same in-sample numbers as ``"train"``.

            Using the default ``split="test"`` prevents the summary from
            reporting in-sample R²≈1 as the headline figure for models that
            have been evaluated on a held-out set.  When no test split is
            available in the stats DataFrame the function falls back to
            ``"train"`` with a warning.

        Returns
        -------
        str
            Executive summary narrative

        Examples
        --------
        >>> summary = story.generate_executive_summary(max_features=5)
        >>> print(summary)

        >>> # Report in-sample stats (old behaviour)
        >>> summary = story.generate_executive_summary(split="train")
        >>> print(summary)
        """
        _VALID_SPLITS = {"test", "train", "all"}
        if split not in _VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(_VALID_SPLITS)!r}, got {split!r}")

        from py_story.narrative.model_narrator import ModelNarrator
        from py_story.narrative.feature_narrator import FeatureNarrator

        # Ensure we have importance and causal classification
        if self._importance_full is None:
            self.analyze_importance()
        importance_all = self._importance_full

        if self._causal_classification is None:
            self.distinguish_causal_predictive()

        # --- Gather target stats from training data ---
        target_stats = {}
        try:
            y = self.data[self.target_col].dropna()
            target_stats = {
                "mean": float(y.mean()),
                "std": float(y.std()),
                "min": float(y.min()),
                "max": float(y.max()),
            }
        except Exception:
            pass

        # Try to get target stats from extract_outputs actuals if self.data unavailable
        if not target_stats:
            try:
                outputs, _, _ = self.fit.extract_outputs()
                actuals_col = next(
                    (c for c in outputs.columns if c not in (".pred", "split", "residuals")), None
                )
                if actuals_col:
                    y = outputs[actuals_col].dropna()
                    target_stats = {
                        "mean": float(y.mean()),
                        "std": float(y.std()),
                        "min": float(y.min()),
                        "max": float(y.max()),
                    }
            except Exception:
                pass

        # --- Gather model stats, filtered to requested split ---
        stats = None
        try:
            _, _, _all_stats = self.fit.extract_outputs()
            if _all_stats is not None and len(_all_stats) > 0:
                if split == "all":
                    stats = _all_stats
                elif (
                    "split" in _all_stats.columns
                    and "metric" in _all_stats.columns
                    and "value" in _all_stats.columns
                ):
                    # Long-format stats: filter by split column
                    _split_stats = _all_stats[_all_stats["split"] == split]
                    if len(_split_stats) > 0:
                        stats = _split_stats
                    else:
                        # Requested split not available — fall back gracefully
                        _fallback = "train" if split == "test" else split
                        warnings.warn(
                            f"generate_executive_summary: split={split!r} not found in stats; "
                            f"falling back to {_fallback!r}.",
                            UserWarning,
                            stacklevel=2,
                        )
                        _fb_stats = _all_stats[_all_stats["split"] == _fallback]
                        stats = _fb_stats if len(_fb_stats) > 0 else _all_stats
                else:
                    # Wide-format or no split column — use as-is (legacy behaviour)
                    stats = _all_stats
        except Exception:
            pass

        # --- Gather relationship summary (best-effort) ---
        relationship_summary = None
        try:
            top_feats = importance_all.head(max_features)["feature"].tolist()
            ra = RelationshipAnalyzer(self.fit, self.data, self.target_col)
            relationship_summary = ra.get_relationship_summary(features=top_feats)
        except Exception:
            pass

        # --- Instantiate narrators ---
        model_narrator = ModelNarrator(target_col=self.target_col)
        feature_narrator = FeatureNarrator(
            target_col=self.target_col,
            target_stats=target_stats,
            model_type=self._get_model_type(),
        )

        # --- n_observations and n_features for data scope ---
        try:
            n_observations = len(self.data)
        except Exception:
            n_observations = 0
        n_features_total = max(1, len(importance_all))

        # --- Build the summary ---
        parts = ["EXECUTIVE SUMMARY\n\n"]

        # Data scope sentence
        try:
            scope_text = model_narrator.narrate_data_scope(
                n_observations=n_observations,
                n_features=n_features_total,
                target_stats=target_stats,
            )
            parts.append(scope_text + "\n\n")
        except Exception:
            pass

        # HOW THE MODEL WORKS section
        model_type = None
        model_args = {}
        try:
            spec = _fit_spec(self.fit)
            if spec is not None:
                model_type = getattr(spec, "model_type", None)
                if hasattr(spec, "args"):
                    model_args = dict(spec.args) if spec.args else {}
            elif hasattr(self.fit, "model_type"):
                model_type = self.fit.model_type
        except Exception:
            pass

        if model_type:
            try:
                mechanism_text = model_narrator.narrate_model_mechanism(
                    model_type=model_type,
                    model_args=model_args,
                    relationship_summary=relationship_summary,
                )
                if mechanism_text:
                    parts.append("HOW THE MODEL WORKS:\n")
                    parts.append(mechanism_text + "\n\n")
            except Exception:
                pass

        # Performance paragraph
        try:
            if stats is not None:
                perf_text = model_narrator.narrate_performance(
                    stats=stats,
                    target_stats=target_stats,
                )
                parts.append(perf_text + "\n\n")
        except Exception:
            pass

        # Residual patterns
        try:
            outputs, _, _ = self.fit.extract_outputs()
            if outputs is not None and split != "all" and "split" in outputs.columns:
                # Describe the residuals of the split the performance paragraph quotes.
                for wanted in (split, "train"):
                    rows = outputs[outputs["split"] == wanted]
                    if len(rows) > 0:
                        outputs = rows
                        break
            if outputs is not None and "residuals" in outputs.columns:
                residual_text = model_narrator.narrate_residual_patterns(outputs)
                if residual_text:
                    parts.append("RESIDUAL PATTERNS:\n")
                    parts.append(residual_text + "\n\n")
        except Exception:
            pass

        # Key drivers section
        top_features_df = importance_all.head(max_features)
        parts.append("KEY DRIVERS:\n")

        for _, row in top_features_df.iterrows():
            feature = row["feature"]

            # Icon logic (preserve existing causal level → icon mapping)
            causal_info = self._causal_classification[
                self._causal_classification["feature"] == feature
            ]
            if len(causal_info) > 0:
                causal_level = causal_info.iloc[0]["causal_evidence"]
                causal_source = causal_info.iloc[0]["causal_source"]
                if causal_level == "strong":
                    icon = "[CAUSAL]"
                elif causal_level == "moderate":
                    icon = "[LIKELY CAUSAL]"
                else:
                    icon = "[PREDICTIVE]"
                    causal_source = None
            else:
                causal_level = "none"
                causal_source = None
                icon = "[PREDICTIVE]"

            # Brief narrative from FeatureNarrator
            causal_row = causal_info.iloc[0] if len(causal_info) > 0 else None
            # Look up relationship_row for direction clause
            rel_row_brief = None
            if relationship_summary is not None and len(relationship_summary) > 0:
                rel_matches = relationship_summary[relationship_summary["feature"] == feature]
                if len(rel_matches) > 0:
                    rel_row_brief = rel_matches.iloc[0]
            try:
                brief = feature_narrator.narrate_feature_brief(
                    feature=feature,
                    importance_row=row,
                    causal_row=causal_row,
                    importance_df=importance_all,
                    relationship_row=rel_row_brief,
                )
            except Exception:
                importance_pct = (
                    row["importance"] * 100 if row["importance"] <= 1 else row["importance"]
                )
                brief = f"{feature} accounts for {importance_pct:.0f}% of model influence."

            parts.append(f"{icon} {feature}: {brief}\n")

        parts.append("\n")

        # Feature coverage paragraph
        try:
            coverage_text = model_narrator.narrate_feature_coverage(
                importance_df=importance_all,
                max_features=max_features,
            )
            parts.append(coverage_text + "\n\n")
        except Exception:
            pass

        # Actionable levers section (keep existing logic)
        try:
            causal_features = self._causal_classification[
                self._causal_classification["causal_evidence"].isin(["strong", "moderate"])
            ]
            if len(causal_features) > 0:
                parts.append("ACTIONABLE LEVERS:\n")
                _source_labels = {
                    "domain": "domain knowledge",
                    "temporal": "recipe lag step",
                    "pcmci": "PCMCI",
                    "varlingam": "VARLiNGAM",
                }
                described = [
                    f"{row.feature} ({_source_labels.get(str(row.causal_source), str(row.causal_source))})"
                    for row in causal_features.head(3).itertuples()
                ]
                parts.append(
                    f"Variables flagged as likely causal: {', '.join(described)}. "
                    f"The flag comes from the evidence source in brackets, not from this model's "
                    f"fit, and changing these variables has not been tested. Treat them as "
                    f"candidates for an experiment, not as proven levers.\n\n"
                )
        except Exception:
            pass

        # Strengths & limitations paragraph
        try:
            sl_text = model_narrator.narrate_strengths_limitations(
                stats=stats if stats is not None else pd.DataFrame(),
                importance_df=importance_all,
                relationship_summary=relationship_summary,
            )
            parts.append("MODEL STRENGTHS & LIMITATIONS:\n")
            parts.append(sl_text + "\n")
        except Exception:
            pass

        expected = getattr(self.fit, "expected_signs", None) or {}
        if expected:
            try:
                report = check_sign_consistency(self.fit)
                inconsistent = report.loc[~report["consistent"].astype(bool), "variable"].tolist()
                if inconsistent:
                    names = ", ".join(str(name) for name in inconsistent)
                    parts.append(
                        f"SIGN CHECK: coefficients for {names} disagree with the expected signs.\n"
                    )
                else:
                    parts.append("SIGN CHECK: coefficient signs match the expected directions.\n")
            except Exception:
                pass

        return "".join(parts)

    def generate_feature_stories(
        self, features: Optional[List[str]] = None, max_features: int = 5
    ) -> Dict[str, str]:
        """
        Generate narrative for each feature.

        Parameters
        ----------
        features : list of str, optional
            Features to generate stories for (default: top by importance)
        max_features : int
            Maximum number of feature stories

        Returns
        -------
        dict
            Maps feature name → story paragraph

        Examples
        --------
        >>> stories = story.generate_feature_stories(max_features=3)
        >>> print(stories['temperature'])
        """
        from py_story.narrative.feature_narrator import FeatureNarrator

        # Ensure we have required analyses
        if self._importance is None:
            self.analyze_importance()

        if self._causal_classification is None:
            self.distinguish_causal_predictive()

        if self._relationships is None:
            self.analyze_relationships(features=features)

        # Resolve features list
        if features is None:
            features = self._importance.head(max_features)["feature"].tolist()

        # --- Target stats for narrator context ---
        target_stats = {}
        try:
            y = self.data[self.target_col].dropna()
            target_stats = {
                "mean": float(y.mean()),
                "std": float(y.std()),
                "min": float(y.min()),
                "max": float(y.max()),
            }
        except Exception:
            pass

        # --- Relationship summary (best-effort, one call for all features) ---
        relationship_summary = None
        ra = None
        try:
            ra = RelationshipAnalyzer(self.fit, self.data, self.target_col)
            relationship_summary = ra.get_relationship_summary(features=features)
        except Exception:
            pass

        # --- Shape characterization and ICE heterogeneity (best-effort) ---
        shape_results = {}
        ice_results = {}
        if ra is not None:
            for feat in features:
                try:
                    shape_results[feat] = ra.characterize_shape(feat)
                except Exception:
                    pass
                try:
                    ice_results[feat] = ra.compute_ice_heterogeneity(feat)
                except Exception:
                    pass

        # --- Coefficients (best-effort, only for linear model types) ---
        coefficients = None
        _LINEAR_MODEL_TYPES = {
            "linear_reg",
            "poisson_reg",
            "gen_additive_mod",
            "poisson_bayes",
            "logistic_bayes",
            "panel_reg",
        }
        model_type = self._get_model_type()
        if model_type in _LINEAR_MODEL_TYPES:
            try:
                _, coefficients, _ = self.fit.extract_outputs()
            except Exception:
                pass

        # --- Instantiate narrator ---
        narrator = FeatureNarrator(
            target_col=self.target_col,
            target_stats=target_stats,
            feature_units=self.feature_units,
            model_type=self._get_model_type(),
        )

        stories = {}
        for feature in features:
            # importance_row
            imp_rows = self._importance[self._importance["feature"] == feature]
            if len(imp_rows) == 0:
                continue
            importance_row = imp_rows.iloc[0]

            # causal_row
            causal_rows = self._causal_classification[
                self._causal_classification["feature"] == feature
            ]
            causal_row = causal_rows.iloc[0] if len(causal_rows) > 0 else None

            # relationship_row — from summary DataFrame
            relationship_row = None
            if relationship_summary is not None and len(relationship_summary) > 0:
                rel_rows = relationship_summary[relationship_summary["feature"] == feature]
                if len(rel_rows) > 0:
                    relationship_row = rel_rows.iloc[0]

            # coefficient_row — check both 'variable' and 'term' column names
            coefficient_row = None
            if coefficients is not None and len(coefficients) > 0:
                name_col = None
                if "variable" in coefficients.columns:
                    name_col = "variable"
                elif "term" in coefficients.columns:
                    name_col = "term"

                if name_col is not None:
                    coef_rows = coefficients[coefficients[name_col] == feature]
                    if len(coef_rows) > 0:
                        coefficient_row = coef_rows.iloc[0]

            # interactions data
            interactions_data = None
            if self._interactions is not None:
                interactions_data = self._interactions

            # shape and ICE heterogeneity data
            shape_info = shape_results.get(feature)
            ice_info = ice_results.get(feature)

            # Generate rich narrative via FeatureNarrator
            try:
                story_text = narrator.narrate_feature(
                    feature=feature,
                    importance_row=importance_row,
                    causal_row=causal_row,
                    relationship_row=relationship_row,
                    coefficient_row=coefficient_row,
                    importance_df=self._importance,
                    interactions_df=interactions_data,
                    shape_info=shape_info,
                    ice_info=ice_info,
                )
            except Exception:
                # Graceful fallback to simple text
                importance_pct = (
                    importance_row["importance"] * 100
                    if importance_row["importance"] <= 1
                    else importance_row["importance"]
                )
                causal_level = causal_row["causal_evidence"] if causal_row is not None else "none"
                causal_desc = (
                    causal_row["description"] if causal_row is not None else "No causal evidence"
                )

                if causal_level == "strong":
                    opening = (
                        f"{feature} is a critical causal driver, explaining "
                        f"{importance_pct:.0f}% of variance."
                    )
                elif causal_level == "moderate":
                    opening = (
                        f"{feature} is an important predictor ({importance_pct:.0f}% influence) "
                        f"with likely causal effects."
                    )
                else:
                    opening = (
                        f"{feature} is a predictive indicator ({importance_pct:.0f}% influence), "
                        f"though causality is not established."
                    )

                if causal_level in ("strong", "moderate"):
                    recommendation = (
                        f"This variable can be treated as an actionable lever for changing "
                        f"{self.target_col}."
                    )
                else:
                    recommendation = (
                        f"Use this for prediction, but changing it may not directly affect "
                        f"{self.target_col}."
                    )

                story_text = f"{opening} {causal_desc}. {recommendation}"

            stories[feature] = story_text

        return stories

    def get_analysis_summary(self, include_interactions: bool = False) -> Dict[str, any]:
        """
        Get summary of all analyses.

        Parameters
        ----------
        include_interactions : bool
            Whether to compute and include SHAP interaction analysis
            (can be slow for large datasets)

        Returns
        -------
        dict
            Summary containing:
            - importance_df: Feature importance DataFrame
            - causal_classification: Causal vs predictive classification
            - relationships: Relationship DataFrames
            - top_features: Top 5 features by importance
            - causal_features: Features with causal evidence
            - interactions: Feature interactions (if include_interactions=True)

        Examples
        --------
        >>> summary = story.get_analysis_summary()
        >>> print(summary['top_features'])
        >>>
        >>> # With interactions
        >>> summary = story.get_analysis_summary(include_interactions=True)
        >>> print(summary['interactions'])
        """
        # Run all analyses if not already done
        if self._importance is None:
            self.analyze_importance()

        if self._causal_classification is None:
            self.distinguish_causal_predictive()

        if self._relationships is None:
            top_features = self._importance.head(5)["feature"].tolist()
            self.analyze_relationships(features=top_features)

        summary = {
            "importance_df": self._importance,
            "causal_classification": self._causal_classification,
            "relationships": self._relationships,
            "top_features": self._importance.head(5)["feature"].tolist(),
            "causal_features": self._causal_classification[
                self._causal_classification["causal_evidence"].isin(["strong", "moderate"])
            ]["feature"].tolist(),
        }

        # Optionally include interactions
        if include_interactions:
            if self._interactions is None:
                try:
                    self.analyze_interactions()
                except Exception as e:
                    warnings.warn(f"Could not compute interactions: {str(e)}")
                    summary["interactions"] = None
            summary["interactions"] = self._interactions

        return summary

    # === VISUALIZATION METHODS ===

    def plot_importance(
        self,
        top_n: Optional[int] = 10,
        show_causal: bool = True,
        title: str = "Feature Importance",
        height: int = 500,
        theme: str = "emerald_dark",
    ):
        """
        Create feature importance bar chart.

        Parameters
        ----------
        top_n : int, optional
            Show top N features (default: 10)
        show_causal : bool
            Show causal evidence indicators (default: True)
        title : str
            Chart title
        height : int
            Chart height in pixels
        theme : str
            Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
            Default: 'emerald_dark'

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive bar chart

        Examples
        --------
        >>> fig = story.plot_importance(top_n=10)
        >>> fig.show()
        """
        from py_story.visualizations import plot_importance

        # Ensure we have importance analysis
        if self._importance is None:
            self.analyze_importance(top_n=top_n)

        # Ensure we have causal classification if showing causal
        causal_class = None
        if show_causal:
            if self._causal_classification is None:
                self.distinguish_causal_predictive()
            causal_class = self._causal_classification

        return plot_importance(
            self._importance,
            top_n=top_n,
            show_causal=show_causal,
            causal_classification=causal_class,
            title=title,
            height=height,
            theme=theme,
        )

    def plot_relationships(
        self,
        features: Optional[List[str]] = None,
        ncols: int = 3,
        height_per_plot: int = 250,
        title: str = "Feature-Target Relationships",
        theme: str = "emerald_dark",
    ):
        """
        Create grid of relationship plots (PDPs).

        Parameters
        ----------
        features : list of str, optional
            Features to plot (default: top 6 by importance)
        ncols : int
            Number of columns in grid
        height_per_plot : int
            Height per subplot
        title : str
            Chart title
        theme : str
            Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
            Default: 'emerald_dark'

        Returns
        -------
        plotly.graph_objects.Figure
            Grid of PDP plots

        Examples
        --------
        >>> fig = story.plot_relationships(features=['temp', 'promo'])
        >>> fig.show()
        """
        from py_story.visualizations import plot_relationships as plot_rel

        # Ensure we have relationships
        if self._relationships is None:
            if features is None:
                # Get top 6 by importance
                if self._importance is None:
                    self.analyze_importance()
                features = self._importance.head(6)["feature"].tolist()
            self.analyze_relationships(features=features)

        return plot_rel(
            self._relationships,
            features=features,
            ncols=ncols,
            height_per_plot=height_per_plot,
            title=title,
            theme=theme,
        )

    def create_dashboard(
        self,
        title: str = "Model Story Dashboard",
        height: int = 800,
        width: int = 1400,
        theme: str = "emerald_dark",
    ):
        """
        Create unified 2x2 dashboard.

        Combines importance, relationships, metrics, and causal information
        into a single interactive visualization.

        Parameters
        ----------
        title : str
            Dashboard title
        height : int
            Dashboard height in pixels
        width : int
            Dashboard width in pixels
        theme : str
            Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
            Default: 'emerald_dark'

        Returns
        -------
        plotly.graph_objects.Figure
            Interactive dashboard

        Examples
        --------
        >>> fig = story.create_dashboard()
        >>> fig.show()
        >>> # Or save to HTML
        >>> fig.write_html('dashboard.html')
        """
        from py_story.visualizations import create_dashboard as create_dash

        # Run all analyses if needed
        if self._importance is None:
            self.analyze_importance(top_n=10)

        if self._causal_classification is None:
            self.distinguish_causal_predictive()

        if self._relationships is None:
            top_features = self._importance.head(3)["feature"].tolist()
            self.analyze_relationships(features=top_features)

        # Get stats
        try:
            _, _, stats = self.fit.extract_outputs()
        except Exception:
            # Create minimal stats if extraction fails
            stats = pd.DataFrame({"rmse": [np.nan], "rsq": [np.nan]})

        return create_dash(
            self._importance,
            self._relationships,
            stats,
            self._causal_classification,
            title=title,
            height=height,
            width=width,
            theme=theme,
        )

    # === EXPORT METHODS ===

    def export_report(
        self,
        output_path: str = "model_story_report.html",
        title: Optional[str] = None,
        include_code: bool = False,
        offline: bool = False,
    ) -> str:
        """
        Generate comprehensive HTML report.

        Creates a stakeholder-friendly HTML report with all analyses,
        visualizations, and narratives combined.

        Parameters
        ----------
        output_path : str
            Path to save HTML file (default: 'model_story_report.html')
        title : str, optional
            Custom report title
        include_code : bool
            Include code appendix (default: False)
        offline : bool
            Inline plotly.js (about 3.5 MB) so the report works offline and as a
            single forwarded file. Default False loads it from a CDN.

        Returns
        -------
        str
            Path to generated HTML file

        Examples
        --------
        >>> # Generate report
        >>> path = story.export_report('sales_model_report.html')
        >>> print(f"Report saved to: {path}")
        >>>
        >>> # Open in browser (optional)
        >>> import webbrowser
        >>> webbrowser.open(path)
        """
        from py_story.export import generate_html_report

        return generate_html_report(
            self,
            output_path=output_path,
            title=title,
            include_code=include_code,
            offline=offline,
        )

    def sensitivity_caveats(
        self,
        methods: Optional[List[str]] = None,
        n_bins: int = 20,
    ) -> List[dict]:
        """Suitability notes for the sensitivity methods a story uses.

        Importance and relationship analysis call ``sensitivity`` with
        ``caveats=False``, so a long run does not pay for the correlation scan.
        This method asks ``py_sensitivity.sensitivity_caveats`` when a report
        wants those notes. Each row is that function's dict plus ``method``.

        The import stays inside the method so importing ``ModelStory`` does not
        load the sensitivity engine registry. The analyzers do the same.
        """
        from py_sensitivity import sensitivity_caveats as _sensitivity_caveats

        chosen = ["pfi", "pdp", "ale"] if methods is None else list(methods)
        rows: List[dict] = []
        for method in chosen:
            found = _sensitivity_caveats(
                method,
                self.data,
                target=self.target_col,
                n_bins=n_bins if method == "ale" else None,
            )
            for item in found:
                rows.append({"method": method, **item})
        return rows

    def export_json(
        self,
        output_path: str = "model_story.json",
        top_n: int = 10,
        include_summary: bool = True,
        include_feature_stories: bool = True,
    ) -> str:
        """Write a JSON record of this story and return the path.

        The record holds the target, importance rows, sensitivity notes, and,
        unless turned off, the executive summary and feature stories. It does
        not embed figures.

        Imported lazily: ``py_story.export`` loads the PDF helper, which imports
        this module.
        """
        from py_story.export.json_report import generate_json_report

        return generate_json_report(
            self,
            output_path,
            top_n=top_n,
            include_summary=include_summary,
            include_feature_stories=include_feature_stories,
        )


class StorySet:
    """
    Compare explanations across multiple models from WorkflowSet.

    Parameters
    ----------
    workflow_set_results : WorkflowSetResults or WorkflowSetNestedResults
        Results from WorkflowSet evaluation
    data : pd.DataFrame
        Training data
    target_col : str
        Target variable name

    Examples
    --------
    >>> from py_story import StorySet
    >>> from py_workflowsets import WorkflowSet
    >>>
    >>> # Create and fit WorkflowSet
    >>> wf_set = WorkflowSet.from_cross(preproc=recipes, models=models)
    >>> results = wf_set.fit_resamples(folds, metrics)
    >>>
    >>> # Generate stories
    >>> story_set = StorySet(results, data, 'sales')
    >>> stories = story_set.generate_all_stories(top_n=3)
    >>> comparison = story_set.compare_importance()
    """

    def __init__(self, workflow_set_results, data: pd.DataFrame, target_col: str):
        """Initialize StorySet."""
        self.results = workflow_set_results
        self.data = data
        self.target_col = target_col
        self.stories = {}  # workflow_id → ModelStory

    @classmethod
    def from_stories(
        cls,
        stories: Dict[str, "ModelStory"],
        target_col: str,
    ) -> "StorySet":
        """Create a StorySet from a dict of pre-built ModelStory objects.

        This alternate constructor bypasses the need for a WorkflowSetResults
        object, allowing direct construction from independently fitted models.

        Parameters
        ----------
        stories : dict
            Mapping of model name to pre-built ModelStory instances.
            Each story should already have ``analyze_importance()`` called.
        target_col : str
            Target variable name.

        Returns
        -------
        StorySet
            A StorySet ready for ``compare_importance()``,
            ``identify_stable_features()``, and ``generate_consensus_story()``.

        Examples
        --------
        >>> story_lr = ModelStory(fit_lr, df, 'sales')
        >>> story_lr.analyze_importance()
        >>> story_bt = ModelStory(fit_bt, df, 'sales')
        >>> story_bt.analyze_importance()
        >>> ss = StorySet.from_stories(
        ...     {'linear': story_lr, 'xgboost': story_bt},
        ...     target_col='sales',
        ... )
        >>> consensus = ss.generate_consensus_story()
        """
        # Use first story's data as representative data
        first_story = next(iter(stories.values()))
        instance = cls(
            workflow_set_results=None,
            data=first_story.data,
            target_col=target_col,
        )
        instance.stories = dict(stories)
        return instance

    def generate_all_stories(
        self,
        top_n: int = 5,
        metric: str = "rmse",
        maximize: bool = False,
        domain_knowledge: Optional[Dict[str, Dict[str, str]]] = None,
        feature_units: Optional[Dict[str, str]] = None,
        test_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, "ModelStory"]:
        """
        Generate stories for top N workflows.

        Parameters
        ----------
        top_n : int
            Number of top workflows to generate stories for
        metric : str
            Performance metric to rank workflows by (default: 'rmse')
        maximize : bool
            Ignored: it is never passed to ``rank_results``, which takes the
            direction from its metric registry (rmse and mae are minimised,
            r_squared is maximised).
        domain_knowledge : dict, optional
            Domain knowledge for causal attribution, shared across all stories
            Format: {feature: {'evidence': 'strong/moderate', 'reason': '...'}}
        feature_units : dict, optional
            ``{feature: unit label}`` passed to every ``ModelStory``.
        test_data : DataFrame, optional
            Held-out rows. Each refit workflow is evaluated on them, so the stories'
            performance numbers come from the test split instead of the training rows.

        Returns
        -------
        dict
            Maps workflow_id → ModelStory

        Examples
        --------
        >>> stories = story_set.generate_all_stories(top_n=3)
        >>> best_story = stories[list(stories.keys())[0]]
        >>> print(best_story.generate_executive_summary())
        """

        # Get ranked workflows from results
        ranked = self.results.rank_results(metric=metric, n=top_n)

        # Extract WorkflowSet from results
        wf_set = self.results.workflow_set

        # Generate story for each top workflow
        for i, row in ranked.iterrows():
            wflow_id = row["wflow_id"]

            # Get the specific workflow
            workflow = wf_set[wflow_id]

            # Fit workflow on full data
            fit = workflow.fit(self.data)
            if test_data is not None:
                fit = fit.evaluate(test_data, inplace=True)

            # Create ModelStory
            story = ModelStory(
                fit=fit,
                data=self.data,
                target_col=self.target_col,
                domain_knowledge=domain_knowledge,
                feature_units=feature_units,
            )

            self.stories[wflow_id] = story

        return self.stories

    def compare_importance(
        self, metric: str = "importance", top_n: Optional[int] = None, normalize: bool = True
    ) -> pd.DataFrame:
        """
        Compare feature importance across models.

        Creates a wide-format DataFrame showing importance values for each
        feature across all workflows in the StorySet.

        Parameters
        ----------
        metric : str
            Column from importance DataFrame to compare
            Options: 'importance', 'shap_importance', 'rank'
        top_n : int, optional
            Only include top N features by average importance
        normalize : bool
            Normalize importance to 0-1 scale for each model

        Returns
        -------
        pd.DataFrame
            Wide DataFrame with features as rows, workflows as columns
            Additional columns: mean, std, rank

        Examples
        --------
        >>> comparison = story_set.compare_importance(metric='importance', top_n=10)
        >>> print(comparison.sort_values('mean', ascending=False))
        """
        if not self.stories:
            raise ValueError("No stories generated yet. Call generate_all_stories() first.")

        # Collect importance from all stories
        importance_dfs = []

        for wflow_id, story in self.stories.items():
            imp_df = story.analyze_importance()

            # Extract relevant column
            if metric not in imp_df.columns:
                raise ValueError(
                    f"Metric '{metric}' not found in importance DataFrame. "
                    f"Available: {imp_df.columns.tolist()}"
                )

            # Create series with feature as index
            imp_series = imp_df.set_index("feature")[metric]

            # Normalize if requested
            if normalize and metric != "rank":
                max_val = imp_series.max()
                if max_val > 0:
                    imp_series = imp_series / max_val

            # Add to collection with workflow ID as column name
            importance_dfs.append(imp_series.rename(wflow_id))

        # Combine into wide DataFrame
        comparison = pd.concat(importance_dfs, axis=1)

        # Add summary statistics
        # std is the spread across the models only; it must be taken before the
        # "mean" column exists, or the row mean would count as a further model.
        model_std = comparison.std(axis=1)
        comparison["mean"] = comparison.mean(axis=1)
        comparison["std"] = model_std
        comparison["rank"] = comparison["mean"].rank(ascending=False)

        # Filter to top N if requested
        if top_n is not None:
            comparison = comparison.nlargest(top_n, "mean")

        # Sort by mean importance
        comparison = comparison.sort_values("mean", ascending=False)

        return comparison

    def identify_stable_features(
        self, importance_threshold: float = 0.5, min_models: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Identify features that are consistently important across models.

        "Stable" features are those that appear in the top features across
        multiple models, so their predictive importance does not depend on one
        model specification. Stability says nothing about causation.

        Parameters
        ----------
        importance_threshold : float
            Minimum normalized importance (0-1) to consider feature "important"
        min_models : int, optional
            Minimum number of models feature must be important in
            Default: 50% of models (rounded up)

        Returns
        -------
        pd.DataFrame
            Stable features with columns:
            - feature: Feature name
            - n_models_important: Count of models where feature is important
            - avg_importance: Average importance across all models
            - std_importance: Standard deviation of importance
            - stability_score: n_models_important / total_models

        Examples
        --------
        >>> stable = story_set.identify_stable_features(importance_threshold=0.6)
        >>> print(stable.sort_values('stability_score', ascending=False))
        """
        if not self.stories:
            raise ValueError("No stories generated yet. Call generate_all_stories() first.")

        # Get importance comparison
        comparison = self.compare_importance(normalize=True)

        # Extract workflow columns (exclude mean, std, rank)
        wflow_cols = [col for col in comparison.columns if col not in ["mean", "std", "rank"]]

        n_models = len(wflow_cols)

        # Default min_models: at least 50% of models
        if min_models is None:
            min_models = (n_models + 1) // 2  # Round up

        # Count how many models have importance >= threshold for each feature
        important_counts = (comparison[wflow_cols] >= importance_threshold).sum(axis=1)

        # Filter to stable features
        stable_mask = important_counts >= min_models

        stable_features = pd.DataFrame(
            {
                "feature": comparison.index[stable_mask],
                "n_models_important": important_counts[stable_mask],
                "avg_importance": comparison.loc[stable_mask, "mean"],
                "std_importance": comparison.loc[stable_mask, "std"],
                "stability_score": important_counts[stable_mask] / n_models,
            }
        )

        # Sort by stability score, then average importance
        stable_features = stable_features.sort_values(
            ["stability_score", "avg_importance"], ascending=[False, False]
        ).reset_index(drop=True)

        return stable_features

    def generate_consensus_story(self, max_features: int = 5) -> str:
        """
        Generate meta-narrative across all models.

        Creates a consensus story focusing on features that are consistently
        important across multiple models, indicating robust relationships.

        Parameters
        ----------
        max_features : int
            Maximum number of stable features to include in narrative

        Returns
        -------
        str
            Plain-language consensus narrative

        Examples
        --------
        >>> consensus = story_set.generate_consensus_story(max_features=3)
        >>> print(consensus)
        """
        if not self.stories:
            raise ValueError("No stories generated yet. Call generate_all_stories() first.")

        # Get stable features
        stable = self.identify_stable_features()

        if len(stable) == 0:
            return (
                "No stable features found across models. This suggests high variability "
                "in feature importance across different modeling approaches."
            )

        # Limit to max_features
        stable = stable.head(max_features)

        # Retrieve the full per-model importance comparison for quantitative context
        try:
            comparison = self.compare_importance(normalize=True)
            wflow_cols = [c for c in comparison.columns if c not in ("mean", "std", "rank")]
        except Exception:
            comparison = None
            wflow_cols = []

        # Build narrative
        lines: list[str] = []
        lines.append("## Model Consensus Analysis\n")
        lines.append(
            f"Across {len(self.stories)} different modeling approaches, "
            f"the following features emerged as consistently important:\n"
        )

        for enum_idx, (_, row) in enumerate(stable.iterrows()):
            feat = row["feature"]
            stability = row["stability_score"]
            avg_imp = row["avg_importance"]
            std_imp = row.get("std_importance", float("nan"))
            n_models_important = row["n_models_important"]
            n_models_total = len(self.stories)

            # Stability description
            if stability >= 0.8:
                stability_desc = "highly stable"
            elif stability >= 0.6:
                stability_desc = "moderately stable"
            else:
                stability_desc = "somewhat stable"

            lines.append(f"\n### {enum_idx + 1}. {feat}")
            lines.append(
                f"**Stability:** {stability_desc} "
                f"({n_models_important}/{n_models_total} models)"
            )

            # Quantitative importance summary
            avg_pct = avg_imp * 100
            if not (std_imp != std_imp):  # not NaN
                std_pct = std_imp * 100
                lines.append(
                    f"**Average Importance:** {avg_pct:.1f}% "
                    f"(std: {std_pct:.1f}% across models)"
                )
            else:
                lines.append(f"**Average Importance:** {avg_pct:.1f}%")

            # Per-model importance breakdown for quantitative comparison
            if comparison is not None and feat in comparison.index and wflow_cols:
                per_model_parts = []
                for wf_col in wflow_cols:
                    val = comparison.loc[feat, wf_col]
                    try:
                        per_model_parts.append(f"{wf_col}: {float(val)*100:.1f}%")
                    except (TypeError, ValueError):
                        pass
                if per_model_parts:
                    lines.append("**Per-model importances:** " + ", ".join(per_model_parts))

            # Direction-of-effect agreement check across models
            directions = []
            for story_obj in self.stories.values():
                try:
                    imp_df = story_obj._importance
                    if imp_df is None:
                        imp_df = story_obj.analyze_importance()
                    causal_df = story_obj._causal_classification
                    if causal_df is None:
                        causal_df = story_obj.distinguish_causal_predictive()
                    causal_rows = causal_df[causal_df["feature"] == feat]
                    if len(causal_rows) > 0:
                        ev = causal_rows.iloc[0].get("causal_evidence", "")
                        if ev:
                            directions.append(str(ev))
                except Exception:
                    pass

            if directions:
                unique_dirs = set(d for d in directions if d and d != "none")
                if len(unique_dirs) == 1:
                    lines.append(
                        f"Models consistently agree on the causal classification "
                        f"of {feat} ({unique_dirs.pop()})."
                    )
                elif len(unique_dirs) > 1:
                    lines.append(
                        f"Models show mixed causal evidence for {feat} "
                        f"({', '.join(sorted(unique_dirs))}); "
                        f"further investigation is recommended."
                    )

            lines.append("")  # blank line after each feature block

        # --- Performance Comparison ---
        lines.append("\n## Performance Comparison\n")

        # Gather stats from each model
        model_stats = {}
        for name, story in self.stories.items():
            try:
                _, _, stats = story.fit.extract_outputs()
                # Stats follow the LONG-format contract (metric/value columns);
                # read via the long-format helper so the section renders.
                r2 = _read_stat(stats, "rsq")
                rmse = _read_stat(stats, "rmse")
                model_stats[name] = {"r2": r2, "rmse": rmse}
            except Exception:
                continue

        if model_stats:
            # Find best and worst by R²
            r2_models = {k: v["r2"] for k, v in model_stats.items() if v.get("r2") is not None}
            if len(r2_models) >= 2:
                best_name = max(r2_models, key=r2_models.get)
                worst_name = min(r2_models, key=r2_models.get)
                best_r2 = r2_models[best_name]
                worst_r2 = r2_models[worst_name]
                delta = best_r2 - worst_r2

                lines.append(f"**Best performing model:** {best_name} (R² = {best_r2:.3f})\n")
                lines.append(f"**Weakest model:** {worst_name} (R² = {worst_r2:.3f})\n")
                if delta > 0.01:
                    lines.append(
                        f"\nThe {best_name} model explains {delta*100:.1f} percentage points "
                        f"more variance than {worst_name}."
                    )

                # Model type suitability insight
                try:
                    best_spec = _fit_spec(self.stories[best_name].fit)
                    worst_spec = _fit_spec(self.stories[worst_name].fit)
                    best_type = getattr(best_spec, "model_type", None)
                    worst_type = getattr(worst_spec, "model_type", None)

                    tree_types = {
                        "boost_tree",
                        "rand_forest",
                        "decision_tree",
                        "extra_trees",
                        "bag_tree",
                        "lm_boost",
                    }
                    linear_types = {"linear_reg", "poisson_reg"}

                    if best_type in tree_types and worst_type in linear_types:
                        lines.append(
                            " This suggests the underlying relationships contain significant "
                            "nonlinearity or feature interactions that the linear model cannot capture."
                        )
                    elif best_type in linear_types and worst_type in tree_types:
                        lines.append(
                            " Interestingly, the simpler linear model outperforms the tree-based "
                            "model, suggesting the relationships are predominantly linear and the "
                            "tree model may be overfitting."
                        )
                except Exception:
                    pass

                lines.append("")

            # Say which split the numbers come from: unevaluated fits only have train.
            split_by_model = {}
            for name, story in self.stories.items():
                try:
                    split_by_model[name] = _stats_split(story.fit.extract_outputs()[2])
                except Exception:
                    split_by_model[name] = None
            used = {v for k, v in split_by_model.items() if k in model_stats}
            if used == {"test"}:
                lines.append("\nR² and RMSE below are from the test split.")
            elif used == {"train"}:
                lines.append(
                    "\nR² and RMSE below come from the training split (in-sample): none of "
                    "these models was evaluated on held-out data, so they flatter the fit."
                )
            elif used - {None}:
                labels = {"test": "test", "train": "training (in-sample)", None: "unknown"}
                parts_ = ", ".join(
                    f"{k}: {labels[v]}" for k, v in split_by_model.items() if k in model_stats
                )
                lines.append(f"\nThe splits behind R² and RMSE differ by model ({parts_}).")

            # Show all model stats in a table
            lines.append("\n| Model | R² | RMSE |")
            lines.append("|-------|-----|------|")
            for name, stats_dict in model_stats.items():
                r2_str = f"{stats_dict['r2']:.3f}" if stats_dict.get("r2") is not None else "N/A"
                rmse_str = (
                    f"{stats_dict['rmse']:.2f}" if stats_dict.get("rmse") is not None else "N/A"
                )
                lines.append(f"| {name} | {r2_str} | {rmse_str} |")
            lines.append("")

        # --- Feature Effect Agreement ---
        stable_full = self.identify_stable_features()
        if len(stable_full) > 0:
            lines.append("\n## Feature Effect Agreement\n")
            lines.append(
                "Percentages are each model's importance scaled so its top feature is 100%, "
                "the same scale as the feature sections above.\n"
            )

            for _, feat_row in stable_full.head(max_features).iterrows():
                feat = feat_row["feature"]

                # Collect importance and causal evidence per model
                model_details = []
                for name, story in self.stories.items():
                    if story._importance is None:
                        continue

                    feat_imp = story._importance[story._importance["feature"] == feat]
                    if len(feat_imp) == 0:
                        continue

                    imp_val = feat_imp.iloc[0]["importance"]
                    if comparison is not None and feat in comparison.index and name in comparison:
                        imp_val = float(comparison.loc[feat, name])

                    # Check causal classification
                    causal_level = "none"
                    if story._causal_classification is not None:
                        causal_rows = story._causal_classification[
                            story._causal_classification["feature"] == feat
                        ]
                        if len(causal_rows) > 0:
                            causal_level = causal_rows.iloc[0]["causal_evidence"]

                    model_details.append(
                        {
                            "name": name,
                            "importance": imp_val,
                            "causal": causal_level,
                        }
                    )

                if len(model_details) < 2:
                    continue

                # Check importance agreement
                importances = [d["importance"] for d in model_details]
                imp_ratio = max(importances) / max(min(importances), 1e-10)

                if imp_ratio < 2.0:
                    agreement = "All models agree on the relative importance"
                elif imp_ratio < 5.0:
                    agreement = "Models show moderate agreement on importance"
                else:
                    agreement = "Models disagree significantly on importance"

                lines.append(f"**{feat}:** {agreement}")

                # Show per-model breakdown
                detail_strs = []
                for d in model_details:
                    imp_pct = d["importance"] * 100 if d["importance"] <= 1 else d["importance"]
                    detail_strs.append(f"{d['name']}: {imp_pct:.1f}%")
                lines.append(f"  ({', '.join(detail_strs)})")

                # When models disagree, explain methodological reasons
                if imp_ratio >= 2.0:
                    methods = set()
                    for story_obj in self.stories.values():
                        try:
                            imp = story_obj._importance
                            if imp is None:
                                imp = story_obj.analyze_importance()
                            if "method" in imp.columns and len(imp) > 0:
                                methods.add(str(imp["method"].iloc[0]))
                        except Exception:
                            pass

                    method_note = self._methodological_disagreement_note(methods)
                    if method_note:
                        lines.append(f"  {method_note}")

                lines.append("")  # blank line

        # --- Unique Model Insights ---
        if len(self.stories) >= 2:
            lines.append("\n## Unique Model Insights\n")

            # Find features uniquely important in one model but absent from others' top features
            for name, story in self.stories.items():
                if story._importance is None:
                    continue

                top_features = story._importance.head(5)["feature"].tolist()

                for feat in top_features:
                    unique_to_this = True
                    for other_name, other_story in self.stories.items():
                        if other_name == name or other_story._importance is None:
                            continue
                        other_top = other_story._importance.head(10)["feature"].tolist()
                        if feat in other_top:
                            unique_to_this = False
                            break

                    if unique_to_this:
                        feat_imp = story._importance[story._importance["feature"] == feat]
                        if len(feat_imp) > 0:
                            raw_imp = feat_imp.iloc[0]["importance"]
                            imp_pct = raw_imp * 100 if raw_imp <= 1 else raw_imp
                            lines.append(
                                f"- **{name}** uniquely identifies **{feat}** as important "
                                f"({imp_pct:.1f}% influence), while other models rank it much lower. "
                                f"This may indicate an interaction effect or nonlinear pattern "
                                f"that only this model type captures.\n"
                            )

        # Interpretation section
        lines.append("\n## Interpretation\n")
        lines.append(
            "Features that are important across multiple modeling approaches are predictive "
            "signals that do not depend on any single model specification. Importance alone "
            "does not show causation. These features are good candidates for:\n"
        )
        lines.append("- Further investigation and validation")
        lines.append("- Operational deployment and monitoring")
        lines.append(
            "- Experiments, where an intervention is plausible, to test whether they cause the outcome"
        )

        return "\n".join(lines)

    @staticmethod
    def _methodological_disagreement_note(methods: set) -> str:
        """Generate a brief note explaining why models may disagree on rankings.

        Parameters
        ----------
        methods : set
            Set of importance method names used across models
            (e.g. ``{'coefficients', 'native_importance', 'shap'}``).

        Returns
        -------
        str
            Explanation sentence, or empty string if no methodological
            difference is detected.
        """
        if len(methods) < 2:
            return ""

        coef_methods = {"coefficients", "coefficient"}
        tree_methods = {"native_importance", "feature_importance", "gain", "weight"}
        shap_methods = {"shap", "shap_importance"}

        has_coef = bool(methods & coef_methods)
        has_tree = bool(methods & tree_methods)
        has_shap = bool(methods & shap_methods)

        if has_coef and (has_tree or has_shap):
            return (
                "Ranking differences may reflect methodological factors — "
                "coefficient-based importance is scale-sensitive, while "
                "tree-based importance captures nonlinear marginal contributions."
            )
        if has_tree and has_shap:
            return (
                "Ranking differences may reflect methodological factors — "
                "native tree importance measures split utility, while SHAP "
                "values measure marginal prediction contributions."
            )
        return ""

    def compare_relationships(
        self,
        features: Optional[List[str]] = None,
        max_features: int = 3,
        theme: str = "emerald_dark",
    ) -> "go.Figure":
        """
        Compare feature-target relationships across models.

        Creates overlay plots showing how different models capture the
        relationship between each feature and the target. Agreement across
        models suggests robust relationship, while disagreement may indicate
        model-specific artifacts or interactions.

        Parameters
        ----------
        features : list of str, optional
            Specific features to compare. If None, uses stable features
        max_features : int
            Maximum number of features to plot (if features=None)
        theme : str
            Visualization theme ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
            Default: 'emerald_dark'

        Returns
        -------
        plotly.graph_objects.Figure
            Multi-panel plot with overlaid PDPs from different models

        Examples
        --------
        >>> fig = story_set.compare_relationships(max_features=3)
        >>> fig.show()
        """
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            raise ImportError(
                "Plotly required for visualizations. Install with: pip install plotly>=5.0.0"
            )

        if not self.stories:
            raise ValueError("No stories generated yet. Call generate_all_stories() first.")

        # Determine features to plot
        if features is None:
            stable = self.identify_stable_features()
            if len(stable) == 0:
                raise ValueError("No stable features found. Specify features explicitly.")
            features = stable.head(max_features)["feature"].tolist()
        else:
            features = features[:max_features]

        n_features = len(features)

        # Create subplot grid
        ncols = min(3, n_features)
        nrows = (n_features + ncols - 1) // ncols

        fig = make_subplots(
            rows=nrows,
            cols=ncols,
            subplot_titles=[f"{feat}" for feat in features],
            vertical_spacing=0.12,
            horizontal_spacing=0.10,
        )

        # Color palette for different models (emerald dark theme)
        colors = [
            "#10b981",
            "#f59e0b",
            "#3b82f6",
            "#ef4444",
            "#8b5cf6",
            "#ec4899",
            "#14b8a6",
            "#f97316",
        ]

        # Plot each feature
        for feat_idx, feat in enumerate(features):
            row = (feat_idx // ncols) + 1
            col = (feat_idx % ncols) + 1

            # Collect PDPs from all models
            model_idx = 0
            for wflow_id, story in self.stories.items():
                # Get relationships
                pdps = story.analyze_relationships(features=[feat])

                if feat not in pdps:
                    continue  # Feature not available in this model

                pdp_df = pdps[feat]
                color = colors[model_idx % len(colors)]

                # Add trace
                fig.add_trace(
                    go.Scatter(
                        x=pdp_df["feature_value"],
                        y=pdp_df["effect"],
                        mode="lines",
                        name=wflow_id,
                        line=dict(color=color, width=2),
                        legendgroup=wflow_id,
                        showlegend=(feat_idx == 0),  # Only show legend for first feature
                        hovertemplate=f"<b>{wflow_id}</b><br>Value: %{{x:.2f}}<br>Effect: %{{y:.2f}}<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )

                model_idx += 1

            # Update axes (grid colors will be set by theme)
            fig.update_xaxes(title_text="Feature Value", row=row, col=col, showgrid=True)
            fig.update_yaxes(title_text="Effect on Target", row=row, col=col, showgrid=True)

        # Update layout (colors will be set by theme)
        fig.update_layout(
            title=dict(
                text="Feature-Target Relationships Across Models",
                font=dict(size=18),
                x=0.5,
                xanchor="center",
            ),
            height=400 * nrows,
            width=1400,
            showlegend=True,
            legend=dict(
                orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02, font=dict(size=10)
            ),
            hovermode="closest",
        )

        # Apply theme
        from py_story.visualizations.themes import apply_theme

        fig = apply_theme(fig, theme)

        return fig
