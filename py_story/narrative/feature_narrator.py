"""
Per-feature narrative generation for py-story.

The FeatureNarrator class consumes pre-computed analysis DataFrames and produces
rich, quantitative narratives covering importance rank, effect direction and
magnitude, relationship shape, distribution context, coefficient interpretation,
and causal evidence.

It does NOT perform any analysis itself — it only formats and interprets the
results passed to it.
"""

from typing import Optional, Dict
import math
import pandas as pd

from py_story.narrative.templates import (
    format_number,
    format_percentage,
    format_pvalue,
    describe_direction,
    describe_magnitude,
    ordinal,
    importance_comparison,
)


class FeatureNarrator:
    """
    Generates rich, quantitative narratives for individual features.

    All inputs to :meth:`narrate_feature` are optional except ``feature`` and
    ``importance_row``.  When data is missing the narrator degrades gracefully,
    omitting sentences that cannot be supported by the available data.

    Parameters
    ----------
    target_col : str
        Name of the target variable.
    target_stats : dict, optional
        Descriptive statistics for the target variable.
        Recognised keys: ``mean``, ``std``, ``min``, ``max``.
        Used to contextualise effect sizes as percentages of the average target.

    Examples
    --------
    >>> narrator = FeatureNarrator(target_col='sales')
    >>> narrative = narrator.narrate_feature(
    ...     feature='temperature',
    ...     importance_row=importance_df.loc[0],
    ...     causal_row=causal_df.loc[0],
    ...     relationship_row=rel_summary.loc[0],
    ... )
    >>> print(narrative)
    """

    def __init__(
        self,
        target_col: str,
        target_stats: Optional[Dict] = None,
        feature_units: Optional[Dict] = None,
        model_type: Optional[str] = None,
    ) -> None:
        self.target_col = target_col
        self.target_stats = target_stats or {}
        self.feature_units = feature_units or {}
        self.model_type = model_type

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def narrate_feature(
        self,
        feature: str,
        importance_row: pd.Series,
        causal_row: Optional[pd.Series] = None,
        relationship_row: Optional[pd.Series] = None,
        coefficient_row: Optional[pd.Series] = None,
        importance_df: Optional[pd.DataFrame] = None,
        shape_info: Optional[Dict] = None,
        ice_info: Optional[Dict] = None,
        interactions_df: Optional[pd.DataFrame] = None,
    ) -> str:
        """
        Generate a rich multi-sentence narrative for one feature.

        The narrative covers (when data is available):

        1. Importance rank and relative magnitude.
        2. Direction and per-unit magnitude (PDP slope).
        3. Effect range across the observed feature range.
        4. Relationship shape (linear / nonlinear / threshold / diminishing_returns
           / accelerating / u_shaped / inverted_u / s_curve / step_function).
        5. ICE heterogeneity (if ice_info is provided).
        6. Distribution context (feature range and mean).
        7. Coefficient interpretation for linear models.
        8. Causal evidence from PCMCI / VARLiNGAM / temporal precedence.
        9. Actionability recommendation.

        Parameters
        ----------
        feature : str
            Feature name.
        importance_row : pd.Series
            Row from the importance DataFrame produced by
            ``ImportanceAnalyzer.analyze()``.  Expected columns:
            ``importance``, ``rank``, ``importance_category``, ``method``
            (optional).
        causal_row : pd.Series, optional
            Row from ``CausalAnalyzer.classify_relationships()`` for this
            feature.  Expected columns: ``causal_evidence``, ``causal_source``,
            ``description``.
        relationship_row : pd.Series, optional
            Row from ``RelationshipAnalyzer.get_relationship_summary()`` or an
            enriched variant.  Expected columns: ``relationship_type``,
            ``effect_range``, ``effect_direction``, ``linear_r_squared``,
            and optionally ``slope``, ``threshold_value``, ``effect_per_unit``,
            ``effect_per_std``, ``feature_mean``, ``feature_std``,
            ``feature_min``, ``feature_max``.
        coefficient_row : pd.Series, optional
            Row from ``extract_outputs()`` coefficients DataFrame.  Expected
            columns: ``variable``, ``coefficient``, ``std_error``, ``p_value``,
            ``lower_ci``, ``upper_ci``.
        importance_df : pd.DataFrame, optional
            Full importance table used to compute relative comparisons (e.g.
            "3x more influential than the median feature").
        shape_info : dict, optional
            Output of ``RelationshipAnalyzer.characterize_shape()``.  When
            provided, nonlinear shape descriptions are enriched with specific
            sub-type language (diminishing returns, accelerating, U-shaped, etc.).
        ice_info : dict, optional
            Output of ``RelationshipAnalyzer.compute_ice_heterogeneity()``.
            When provided, an ICE heterogeneity sentence is appended after the
            shape sentence.
        interactions_df : pd.DataFrame, optional
            SHAP interaction values from ``ModelStory.analyze_interactions()``.
            Expected columns: ``feature_1``, ``feature_2``, ``interaction_strength``.
            When provided, a sentence describing the strongest interaction
            involving this feature is inserted after the causal sentence.

        Returns
        -------
        str
            3–9 sentence narrative paragraph.
        """
        sentences: list[str] = []

        # 1. Importance rank and relative magnitude
        sentences.append(self._sentence_importance(feature, importance_row, importance_df))

        # 2. Direction and magnitude — skip when direction is nonmonotonic or
        # mixed because the per-unit slope sentence is meaningless when the
        # slope varies across the range.
        _direction = ""
        if relationship_row is not None:
            _direction = self._safe_str(relationship_row, "effect_direction")
        if _direction not in ("nonmonotonic", "mixed"):
            direction_sentence = self._sentence_direction_magnitude(feature, relationship_row)
            if direction_sentence:
                sentences.append(direction_sentence)

        # 3. Effect range
        range_sentence = self._sentence_effect_range(feature, relationship_row)
        if range_sentence:
            sentences.append(range_sentence)

        # 4. Relationship shape (enriched with shape_info when available)
        shape_sentence = self._sentence_relationship_shape(
            feature, relationship_row, shape_info=shape_info
        )
        if shape_sentence:
            sentences.append(shape_sentence)

        # 5. ICE heterogeneity (new)
        ice_sentence = self._sentence_ice_heterogeneity(feature, ice_info)
        if ice_sentence:
            sentences.append(ice_sentence)

        # 6. Distribution context
        dist_sentence = self._sentence_distribution(feature, relationship_row)
        if dist_sentence:
            sentences.append(dist_sentence)

        # 7. Coefficient interpretation (linear models only)
        coef_sentence = self._sentence_coefficient(feature, coefficient_row)
        if coef_sentence:
            sentences.append(coef_sentence)

        # 8. Causal evidence
        causal_sentence = self._sentence_causal(feature, causal_row)
        if causal_sentence:
            sentences.append(causal_sentence)

        # 8b. Interaction sentence (inserted after causal, before recommendation)
        interaction_sentence = self._sentence_interaction(feature, interactions_df)
        if interaction_sentence:
            sentences.append(interaction_sentence)

        # 9. Actionability recommendation
        sentences.append(self._sentence_recommendation(feature, causal_row, relationship_row))

        return " ".join(s.strip() for s in sentences if s.strip())

    def narrate_feature_brief(
        self,
        feature: str,
        importance_row: pd.Series,
        causal_row: Optional[pd.Series] = None,
        importance_df: Optional[pd.DataFrame] = None,
        relationship_row: Optional[pd.Series] = None,
    ) -> str:
        """
        Generate a 1–2 sentence brief suitable for executive summary bullet points.

        Parameters
        ----------
        feature : str
            Feature name.
        importance_row : pd.Series
            Importance row (same format as :meth:`narrate_feature`).
        causal_row : pd.Series, optional
            Causal classification row.
        importance_df : pd.DataFrame, optional
            Full importance DataFrame for computing percentage shares.
        relationship_row : pd.Series, optional
            Relationship summary row for direction clause.

        Returns
        -------
        str
            One or two sentence brief.
        """
        sentences: list[str] = [
            self._sentence_importance(feature, importance_row, importance_df=importance_df)
        ]

        # Direction clause from relationship data
        if relationship_row is not None:
            direction_clause = self._brief_direction_clause(feature, relationship_row)
            if direction_clause:
                sentences.append(direction_clause)

        causal_brief = self._causal_brief(causal_row)
        if causal_brief:
            sentences.append(causal_brief)

        return " ".join(s.strip() for s in sentences if s.strip())

    # ------------------------------------------------------------------
    # Private sentence builders
    # ------------------------------------------------------------------

    def _sentence_importance(
        self,
        feature: str,
        importance_row: pd.Series,
        importance_df: Optional[pd.DataFrame],
    ) -> str:
        """Build the opening importance sentence."""
        importance = self._safe_float(importance_row, "importance")
        rank = self._safe_int(importance_row, "rank")
        # The qualifier reads the share-of-total category when the table has one;
        # the rank band ("critical" = top 20% by rank) only stands in for tables built
        # without it.
        category = self._safe_str(importance_row, "importance_category_share")
        if not category:
            category = self._safe_str(importance_row, "importance_category")
        method = self._safe_str(importance_row, "method", default="")

        # Normalize importance to fraction and display as percentage
        # When importance_df is available, compute share; otherwise use raw value
        if importance is not None:
            if importance_df is not None and len(importance_df) > 0:
                total = importance_df["importance"].dropna().sum()
                if total > 0:
                    frac = importance / total
                    imp_str = format_percentage(frac)
                else:
                    imp_str = (
                        format_percentage(importance)
                        if importance <= 1.0
                        else format_number(importance)
                    )
            elif importance <= 1.0:
                imp_str = format_percentage(importance)
            else:
                imp_str = format_number(importance)
        else:
            imp_str = None

        # Build rank phrase
        rank_phrase = (
            f"the {ordinal(rank)} most important predictor" if rank else "an important predictor"
        )
        if category == "critical":
            qualifier = "a critical"
        elif category == "moderate":
            qualifier = "a moderately important"
        else:
            qualifier = "a"

        # Build base sentence
        if imp_str:
            base = (
                f"{feature} is {qualifier} feature and ranks as {rank_phrase}, "
                f"accounting for {imp_str} of model influence"
            )
        else:
            base = f"{feature} is {qualifier} feature and ranks as {rank_phrase}"

        if method:
            base += f" (measured by {method})"

        # Append relative context
        if importance_df is not None and importance is not None:
            all_importances = importance_df["importance"].dropna()
            comparison = importance_comparison(importance, all_importances)
            if comparison:
                # Compute next-feature context if we are #1
                if rank == 1 and len(importance_df) > 1:
                    second_row = importance_df.iloc[1]
                    second_feature = self._safe_str(second_row, "feature", default="")
                    second_imp = self._safe_float(second_row, "importance")
                    if second_imp and second_imp > 0 and importance:
                        ratio = importance / second_imp
                        if second_feature:
                            # Show next feature's share as percentage too
                            total = importance_df["importance"].dropna().sum()
                            if total > 0:
                                second_pct = format_percentage(second_imp / total)
                            elif second_imp <= 1:
                                second_pct = format_percentage(second_imp)
                            else:
                                second_pct = format_number(second_imp)
                            base += (
                                f" — {ratio:.1f}x more influential than the next "
                                f"feature ({second_feature} at {second_pct})"
                            )
                        else:
                            base += f" — {comparison}"
                    else:
                        base += f" — {comparison}"
                else:
                    base += f" — {comparison}"

        return base + "."

    def _sentence_direction_magnitude(
        self,
        feature: str,
        relationship_row: Optional[pd.Series],
    ) -> str:
        """Build direction + per-unit magnitude sentence."""
        if relationship_row is None:
            return ""

        direction = self._safe_str(relationship_row, "effect_direction")
        if not direction or direction in ("unknown", ""):
            return ""

        # Prefer explicit slope / effect_per_unit columns if available
        slope = self._safe_float(relationship_row, "slope")
        effect_per_unit = self._safe_float(relationship_row, "effect_per_unit")
        active_slope = slope if slope is not None else effect_per_unit

        direction_sentence = describe_direction(direction, feature, self.target_col)

        # Detect binary 0/1 features from relationship_row stats
        is_binary = self._is_binary_feature(relationship_row)

        if active_slope is not None and not math.isnan(active_slope):
            target_mean = self._safe_float_dict(self.target_stats, "mean")
            magnitude_str = format_number(abs(active_slope))

            # Add percentage-of-mean context if target_stats available
            pct_context = ""
            if target_mean and target_mean != 0:
                pct = abs(active_slope) / abs(target_mean) * 100
                if pct < 200:  # Only show when sensible
                    pct_context = (
                        f", representing approximately {pct:.1f}% of the average {self.target_col}"
                    )

            if is_binary:
                change_verb = "an increase" if active_slope > 0 else "a decrease"
                direction_sentence = (
                    f"{direction_sentence} Switching {feature} from 0 to 1 is associated "
                    f"with {change_verb} of approximately {magnitude_str} in "
                    f"{self.target_col}{pct_context}."
                )
            else:
                unit = self.feature_units.get(feature, "unit")
                change_verb = "increases" if active_slope >= 0 else "decreases"
                direction_sentence = (
                    f"{direction_sentence} For every 1-{unit} increase in {feature}, "
                    f"{self.target_col} {change_verb} by approximately {magnitude_str}{pct_context}."
                )

        return direction_sentence

    def _sentence_effect_range(
        self,
        feature: str,
        relationship_row: Optional[pd.Series],
    ) -> str:
        """Build effect range sentence."""
        if relationship_row is None:
            return ""

        effect_range = self._safe_float(relationship_row, "effect_range")
        feat_min = self._safe_float(relationship_row, "feature_min")
        feat_max = self._safe_float(relationship_row, "feature_max")

        if effect_range is None or math.isnan(effect_range):
            return ""

        range_str = format_number(effect_range)

        grid_min = self._safe_float(relationship_row, "grid_min")
        grid_max = self._safe_float(relationship_row, "grid_max")

        if grid_min is not None and grid_max is not None:
            # The effect range was measured on the partial-dependence grid, which
            # does not reach the extremes of the data.
            feat_range_str = (
                f"across the {format_number(grid_min)} to {format_number(grid_max)} "
                f"span covered by its effect curve"
            )
        elif feat_min is not None and feat_max is not None:
            feat_range_str = (
                f"across its full observed range of "
                f"{format_number(feat_min)} to {format_number(feat_max)}"
            )
        else:
            feat_range_str = "across its observed range"

        # Contextualise against target mean
        target_mean = self._safe_float_dict(self.target_stats, "mean")
        pct_part = ""
        if target_mean and target_mean != 0:
            pct = effect_range / abs(target_mean) * 100
            if pct < 500:
                pct_part = f" ({pct:.1f}% of the average {self.target_col})"

        return (
            f"{feat_range_str.capitalize()}, {feature} shifts "
            f"{self.target_col} predictions by {range_str}{pct_part}."
        )

    def _sentence_relationship_shape(
        self,
        feature: str,
        relationship_row: Optional[pd.Series],
        shape_info: Optional[Dict] = None,
    ) -> str:
        """
        Build relationship shape sentence.

        When ``shape_info`` is provided and the relationship type is "nonlinear",
        the sentence is enriched with sub-type language (diminishing returns,
        accelerating, U-shaped, etc.).
        """
        if relationship_row is None:
            return ""

        rel_type = self._safe_str(relationship_row, "relationship_type")
        if not rel_type or rel_type == "unknown":
            return ""

        r2 = self._safe_float(relationship_row, "linear_r_squared")
        threshold_val = self._safe_float(relationship_row, "threshold_value")

        if rel_type == "linear":
            # For linear models (linear_reg, poisson_reg), R²=1.00 is a
            # mathematical artifact — PDP of a linear model is exactly linear
            # by construction — so report it as a modelling assumption.
            _linear_model_types = {"linear_reg", "poisson_reg"}
            if self.model_type in _linear_model_types:
                return (
                    f"The model assumes a linear relationship between {feature} "
                    f"and {self.target_col} — this is a modelling assumption, "
                    f"not an empirical finding."
                )
            r2_str = f" (R\u00b2 = {r2:.2f})" if r2 is not None else ""
            return (
                f"The relationship between {feature} and {self.target_col} is "
                f"approximately linear{r2_str}, making predictions straightforward "
                f"to interpret across the full range."
            )
        elif rel_type == "approximately_linear":
            return (
                f"The effect of {feature} on {self.target_col} is largely linear, "
                f"with minor nonlinear components at the extremes."
            )
        elif rel_type == "threshold":
            if threshold_val is not None:
                return (
                    f"The relationship shows clear threshold behaviour: the effect on "
                    f"{self.target_col} changes sharply near {format_number(threshold_val)}, "
                    f"suggesting a tipping point or regime shift."
                )
            return (
                f"The relationship shows threshold behaviour, with step-function changes "
                f"rather than a smooth gradient."
            )
        elif rel_type == "nonlinear":
            # Use shape_info for richer description if available
            if shape_info:
                return self._sentence_nonlinear_shape(feature, shape_info)
            return (
                f"The effect of {feature} on {self.target_col} is nonlinear — the "
                f"marginal impact varies across the feature's range, so simple linear "
                f"summaries may understate the true relationship."
            )

        return ""

    def _sentence_nonlinear_shape(self, feature: str, shape_info: Dict) -> str:
        """
        Generate a rich nonlinear shape sentence from characterize_shape() output.

        Parameters
        ----------
        feature : str
            Feature name.
        shape_info : dict
            Output of ``RelationshipAnalyzer.characterize_shape()``.

        Returns
        -------
        str
            One descriptive sentence about the nonlinear shape.
        """
        shape_type = shape_info.get("shape_type", "complex")

        if shape_type == "diminishing_returns":
            dim_point = shape_info.get("diminishing_point")
            if dim_point is not None:
                return (
                    f"The effect of {feature} on {self.target_col} shows diminishing returns — "
                    f"each additional unit has a progressively smaller impact, "
                    f"with returns diminishing noticeably above {format_number(dim_point)}."
                )
            return (
                f"The effect of {feature} on {self.target_col} shows diminishing returns — "
                f"each additional unit has a progressively smaller impact."
            )

        elif shape_type == "accelerating":
            return (
                f"The effect of {feature} on {self.target_col} accelerates — "
                f"each additional unit has a larger impact than the last, "
                f"with the strongest effects at the upper end of the range."
            )

        elif shape_type == "u_shaped":
            opt = shape_info.get("optimal_value")
            if opt is not None:
                return (
                    f"The effect of {feature} on {self.target_col} follows a U-shaped pattern, "
                    f"with minimum impact near {format_number(opt)} and stronger effects at both extremes."
                )
            return f"The effect of {feature} on {self.target_col} follows a U-shaped pattern."

        elif shape_type == "inverted_u":
            opt = shape_info.get("optimal_value")
            if opt is not None:
                return (
                    f"The effect of {feature} on {self.target_col} follows an inverted U-shape, "
                    f"peaking near {format_number(opt)} — both very low and very high values "
                    f"of {feature} are associated with lower {self.target_col}."
                )
            return (
                f"The effect of {feature} on {self.target_col} follows an inverted U-shape, "
                f"peaking at intermediate values."
            )

        elif shape_type == "s_curve":
            return (
                f"The effect of {feature} on {self.target_col} follows an S-curve pattern — "
                f"gradual change at the extremes with a rapid transition in the middle range."
            )

        elif shape_type == "step_function":
            return (
                f"The effect of {feature} shows an abrupt transition, "
                f"behaving almost like an on/off switch."
            )

        else:  # complex or linear (linear already handled above)
            return (
                f"The effect of {feature} on {self.target_col} is complex and nonlinear — "
                f"the marginal impact varies substantially across the feature's range. "
                f"That can come from interactions, noise, or the stepwise fit of a tree model."
            )

    def _sentence_ice_heterogeneity(
        self,
        feature: str,
        ice_info: Optional[Dict],
    ) -> str:
        """
        Build an ICE heterogeneity sentence from compute_ice_heterogeneity() output.

        Returns an empty string when ``ice_info`` is None or the description is
        "homogeneous" (no noteworthy heterogeneity to report).

        Parameters
        ----------
        feature : str
            Feature name.
        ice_info : dict, optional
            Output of ``RelationshipAnalyzer.compute_ice_heterogeneity()``.

        Returns
        -------
        str
            Heterogeneity sentence, or empty string.
        """
        if not ice_info:
            return ""

        desc = ice_info.get("description", "")

        if desc == "highly heterogeneous":
            return (
                f"Individual-level analysis reveals that the effect of {feature} "
                f"varies substantially across observations — for some data points, "
                f"the effect is much stronger or weaker than the average, "
                f"suggesting interactions with other unmeasured or measured factors."
            )
        elif desc == "moderately heterogeneous":
            return (
                f"The effect of {feature} shows moderate variation across observations, "
                f"indicating that its impact depends somewhat on the values of other features."
            )

        # Homogeneous: nothing noteworthy to add
        return ""

    def _sentence_distribution(
        self,
        feature: str,
        relationship_row: Optional[pd.Series],
    ) -> str:
        """Build feature distribution context sentence."""
        if relationship_row is None:
            return ""

        feat_mean = self._safe_float(relationship_row, "feature_mean")
        feat_std = self._safe_float(relationship_row, "feature_std")
        feat_min = self._safe_float(relationship_row, "feature_min")
        feat_max = self._safe_float(relationship_row, "feature_max")

        parts = []
        if feat_min is not None and feat_max is not None:
            parts.append(f"ranges from {format_number(feat_min)} to {format_number(feat_max)}")
        if feat_mean is not None:
            parts.append(f"with a mean of {format_number(feat_mean)}")
        if feat_std is not None:
            parts.append(f"and standard deviation of {format_number(feat_std)}")

        if not parts:
            return ""

        return f"In the training data, {feature} " + ", ".join(parts) + "."

    def _sentence_coefficient(
        self,
        feature: str,
        coefficient_row: Optional[pd.Series],
    ) -> str:
        """Build linear model coefficient interpretation sentence."""
        if coefficient_row is None:
            return ""

        coef = self._safe_float(coefficient_row, "coefficient")
        if coef is None or math.isnan(coef):
            return ""

        std_err = self._safe_float(coefficient_row, "std_error")
        p_value = self._safe_float(coefficient_row, "p_value")
        lower_ci = self._safe_float(coefficient_row, "lower_ci")
        upper_ci = self._safe_float(coefficient_row, "upper_ci")

        parts = [f"The linear model coefficient for {feature} is {format_number(coef)}"]

        if std_err is not None and not math.isnan(std_err):
            parts.append(f"(SE = {format_number(std_err)})")

        if p_value is not None and not math.isnan(p_value):
            sig_str = format_pvalue(p_value)
            is_sig = p_value < 0.05
            sig_label = "statistically significant" if is_sig else "not statistically significant"
            parts.append(f"— {sig_label} ({sig_str})")

        if lower_ci is not None and upper_ci is not None:
            parts.append(
                f"with a 95% confidence interval of "
                f"[{format_number(lower_ci)}, {format_number(upper_ci)}]"
            )

        return " ".join(parts) + "."

    def _sentence_causal(
        self,
        feature: str,
        causal_row: Optional[pd.Series],
    ) -> str:
        """Build causal evidence sentence."""
        if causal_row is None:
            return ""

        evidence = self._safe_str(causal_row, "causal_evidence")
        source = self._safe_str(causal_row, "causal_source")
        description = self._safe_str(causal_row, "description")

        if not evidence or evidence == "none":
            return (
                f"No formal causal analysis has been applied to {feature}; "
                f"the observed association may reflect correlation rather than causation."
            )

        source_label = (source or "").upper() if source and source != "none" else "causal analysis"

        if evidence == "strong":
            base = (
                f"{source_label} analysis provides strong evidence that "
                f"{feature} has a genuine causal effect on {self.target_col}"
            )
        elif evidence == "moderate":
            base = (
                f"{source_label} analysis suggests {feature} likely influences "
                f"{self.target_col} causally, though some uncertainty remains"
            )
        else:  # weak
            base = (
                f"There is weak causal evidence for {feature}, " f"based on {source_label.lower()}"
            )

        if description and description not in ("", "None"):
            return f"{base}: {description}."
        return base + "."

    def _sentence_interaction(
        self,
        feature: str,
        interactions_df: Optional[pd.DataFrame],
    ) -> str:
        """Build interaction sentence from SHAP interaction values."""
        if interactions_df is None or len(interactions_df) == 0:
            return ""

        # interactions_df expected columns: feature_1, feature_2, interaction_strength
        # Filter to interactions involving this feature
        relevant = interactions_df[
            (interactions_df["feature_1"] == feature) | (interactions_df["feature_2"] == feature)
        ]

        if len(relevant) == 0:
            return ""

        # Get the strongest interaction
        top = relevant.iloc[0]  # Assume sorted by interaction_strength descending
        other_feature = (
            top["feature_2"]
            if top.get("feature_1") == feature
            else top.get("feature_1", "another feature")
        )
        strength = top.get("interaction_strength", 0)

        if abs(strength) < 0.01:  # Below significance threshold
            return ""

        return (
            f"The effect of {feature} on {self.target_col} is modified by its "
            f"interaction with {other_feature}: when both features change together, "
            f"the combined effect differs from the sum of their individual effects "
            f"(interaction strength: {format_number(abs(strength))})."
        )

    def _sentence_recommendation(
        self,
        feature: str,
        causal_row: Optional[pd.Series],
        relationship_row: Optional[pd.Series] = None,
    ) -> str:
        """Build actionability recommendation sentence.

        Differentiates by feature type:
        - Features with causal evidence: actionable lever language.
        - Binary features (0/1): A/B testing suggestion.
        - Default: predictive value with investigation recommendation.
        """
        evidence = ""
        if causal_row is not None:
            evidence = self._safe_str(causal_row, "causal_evidence") or ""

        if evidence in ("strong", "moderate"):
            strength = "can" if evidence == "strong" else "may"
            return (
                f"{feature} is an actionable lever: interventions that change "
                f"{feature} {strength} directly impact {self.target_col} outcomes."
            )

        # Detect binary feature (0/1) from relationship_row
        if relationship_row is not None:
            feat_min = self._safe_float(relationship_row, "feature_min")
            feat_max = self._safe_float(relationship_row, "feature_max")
            if (
                feat_min is not None
                and feat_max is not None
                and feat_min == 0.0
                and feat_max == 1.0
            ):
                return (
                    f"{feature} is a binary intervention variable — consider "
                    f"A/B testing to establish whether activating it causally "
                    f"affects {self.target_col}."
                )

        # Default: predictive value with investigation recommendation
        return (
            f"{feature} shows predictive value but requires further investigation "
            f"(e.g., randomized experiment or causal analysis) to confirm "
            f"interventional impact on {self.target_col}."
        )

    def _causal_brief(self, causal_row: Optional[pd.Series]) -> str:
        """Short causal sentence for brief narrative."""
        if causal_row is None:
            return ""
        evidence = self._safe_str(causal_row, "causal_evidence")
        source = self._safe_str(causal_row, "causal_source")
        if not evidence or evidence == "none":
            return "Causality not established — treat as a predictive indicator only."
        source_label = source.upper() if source and source != "none" else "Causal analysis"
        if evidence == "strong":
            return f"{source_label} confirms a causal relationship — this is an actionable lever."
        elif evidence == "moderate":
            return f"{source_label} suggests likely causality — monitor and test before acting."
        return "Weak causal evidence — further analysis recommended."

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _safe_float(row: pd.Series, col: str) -> Optional[float]:
        """Return float value from Series, or None if missing/NaN."""
        if col not in row.index:
            return None
        val = row[col]
        if val is None:
            return None
        try:
            f = float(val)
            return None if math.isnan(f) else f
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_int(row: pd.Series, col: str) -> Optional[int]:
        """Return int value from Series, or None if missing."""
        if col not in row.index:
            return None
        val = row[col]
        if val is None:
            return None
        try:
            return int(val)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _safe_str(row: pd.Series, col: str, default: str = "") -> str:
        """Return string value from Series, or default if missing."""
        if col not in row.index:
            return default
        val = row[col]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return default
        return str(val)

    @staticmethod
    def _safe_float_dict(d: dict, key: str) -> Optional[float]:
        """Return float from dict, or None if missing/NaN."""
        val = d.get(key)
        if val is None:
            return None
        try:
            f = float(val)
            return None if math.isnan(f) else f
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    # Binary feature and direction helpers
    # ------------------------------------------------------------------

    def _is_binary_feature(self, relationship_row: Optional[pd.Series]) -> bool:
        """Return True if the feature appears to be binary (0/1)."""
        if relationship_row is None:
            return False
        feat_min = self._safe_float(relationship_row, "feature_min")
        feat_max = self._safe_float(relationship_row, "feature_max")
        if feat_min is None or feat_max is None:
            return False
        return abs(feat_min) < 1e-9 and abs(feat_max - 1.0) < 1e-9

    def _brief_direction_clause(
        self,
        feature: str,
        relationship_row: pd.Series,
    ) -> str:
        """Return a short direction clause for executive summary briefs."""
        direction = self._safe_str(relationship_row, "effect_direction")
        if not direction or direction in ("unknown", ""):
            return ""

        is_binary = self._is_binary_feature(relationship_row)

        slope = self._safe_float(relationship_row, "slope")
        effect_per_unit = self._safe_float(relationship_row, "effect_per_unit")
        active_slope = slope if slope is not None else effect_per_unit

        if is_binary and active_slope is not None and not math.isnan(active_slope):
            if active_slope >= 0:
                return (
                    f"Activating {feature} adds ~{format_number(abs(active_slope))} "
                    f"to {self.target_col}."
                )
            else:
                return (
                    f"Activating {feature} reduces {self.target_col} by "
                    f"~{format_number(abs(active_slope))}."
                )

        # Print the size next to the direction, so a near-flat curve reads as small
        # instead of as a driver: "... lower retail, by about 1.00 over its effect curve".
        effect_range = self._safe_float(relationship_row, "effect_range")
        size = ""
        if effect_range is not None and not math.isnan(effect_range):
            size = f", by about {format_number(effect_range)} over its effect curve"

        if direction == "positive":
            return f"Higher {feature} is associated with higher {self.target_col}{size}."
        elif direction == "negative":
            return f"Higher {feature} is associated with lower {self.target_col}{size}."

        # For nonmonotonic, infer from slope if available
        if active_slope is not None and not math.isnan(active_slope) and abs(active_slope) > 1e-9:
            verb = "higher" if active_slope > 0 else "lower"
            return f"Higher {feature} tends to be associated with {verb} {self.target_col}{size}."

        return ""
