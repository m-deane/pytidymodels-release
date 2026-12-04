"""
Model-level narrative generation for py-story.

The ModelNarrator class generates interpretive paragraphs about overall model
performance, feature importance distribution, strengths and limitations, and
data scope.  It consumes pre-computed DataFrames and does not call any analysis
functions itself.
"""

from typing import Optional, Dict, Tuple
import math
import pandas as pd

from py_story.narrative.templates import (
    format_number,
    format_percentage,
    describe_r_squared,
    describe_accuracy,
    _pluralise,
)


class ModelNarrator:
    """
    Generates rich, interpretive narratives about overall model performance.

    Parameters
    ----------
    target_col : str
        Name of the target variable used in all generated narratives.

    Examples
    --------
    >>> narrator = ModelNarrator(target_col='sales')
    >>> perf = narrator.narrate_performance(stats_df, target_stats={'mean': 5000.0})
    >>> print(perf)
    """

    def __init__(self, target_col: str) -> None:
        self.target_col = target_col

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def narrate_performance(
        self,
        stats: pd.DataFrame,
        target_stats: Optional[Dict] = None,
    ) -> str:
        """
        Generate a performance interpretation paragraph.

        Covers R² with qualitative assessment, RMSE relative to target scale,
        MAE, and MAPE when available for regression models; falls back to
        accuracy/precision/recall/F1/ROC AUC/log loss when the stats table
        instead contains classification metrics.

        Parameters
        ----------
        stats : pd.DataFrame
            Model statistics from ``extract_outputs()``.  Expected metric
            names include any subset of: ``rmse``, ``r_squared`` (aliases:
            ``rsq``, ``r2``, ``R2``), ``mae``, ``mape``, or the classification
            metrics ``accuracy``, ``precision``, ``recall``, ``f1_score``
            (aliases: ``f1``, ``f_meas``), ``roc_auc``, ``log_loss``. Supports
            both long-format (``metric``/``value`` columns) and wide-format
            DataFrames.
        target_stats : dict, optional
            Descriptive statistics for the target.  Recognised keys:
            ``mean``, ``std``, ``min``, ``max``.

        Returns
        -------
        str
            One or more sentences describing model performance.

        Examples
        --------
        >>> narrator.narrate_performance(stats_df, target_stats={'mean': 5000})
        'The model explains ...'
        """
        target_stats = target_stats or {}
        sentences: list[str] = []

        r2 = self._stat(stats, "r_squared")
        rmse = self._stat(stats, "rmse")
        mae = self._stat(stats, "mae")
        mape = self._stat(stats, "mape")
        accuracy = self._stat(stats, "accuracy")
        precision = self._stat(stats, "precision")
        recall = self._stat(stats, "recall")
        f1 = self._stat(stats, "f1_score")
        roc_auc = self._stat(stats, "roc_auc")
        log_loss = self._stat(stats, "log_loss")
        has_classification_metrics = any(
            m is not None for m in (accuracy, precision, recall, f1, roc_auc, log_loss)
        )

        # R² interpretation (regression) / accuracy interpretation (classification)
        if r2 is not None:
            quality_str = describe_r_squared(r2)
            sentences.append(
                f"The model achieves {quality_str} predictive fit for {self.target_col}, "
                f"explaining {format_percentage(r2)} of the total variance."
            )
        elif has_classification_metrics:
            if accuracy is not None:
                quality_str = describe_accuracy(accuracy)
                sentences.append(
                    f"The model achieves {quality_str} in classifying {self.target_col}."
                )
            if precision is not None and recall is not None:
                sentences.append(
                    f"Precision is {format_percentage(precision)} and recall is "
                    f"{format_percentage(recall)}, indicating the balance between "
                    f"false positives and false negatives."
                )
            elif precision is not None:
                sentences.append(f"Precision is {format_percentage(precision)}.")
            elif recall is not None:
                sentences.append(f"Recall is {format_percentage(recall)}.")

            if f1 is not None:
                sentences.append(
                    f"The F1 score is {f1:.2f}, balancing precision and recall "
                    f"into a single measure."
                )

            if roc_auc is not None:
                sentences.append(
                    f"The ROC AUC is {roc_auc:.2f}, reflecting the model's ability "
                    f"to discriminate between classes."
                )

            if log_loss is not None:
                sentences.append(
                    f"Log loss is {format_number(log_loss)}, measuring the "
                    f"confidence-weighted accuracy of predicted class probabilities."
                )
        else:
            sentences.append(f"R\u00b2 is not available for this model configuration.")

        # RMSE relative to scale
        if rmse is not None:
            target_mean = self._safe_float_dict(target_stats, "mean")
            rmse_str = format_number(rmse)
            if target_mean and target_mean != 0:
                pct = rmse / abs(target_mean) * 100
                sentences.append(
                    f"The root mean squared error (RMSE) is {rmse_str}, "
                    f"representing a typical prediction error of approximately "
                    f"{pct:.1f}% of the average {self.target_col}."
                )
            else:
                sentences.append(
                    f"The root mean squared error (RMSE) is {rmse_str}, "
                    f"indicating the typical magnitude of prediction errors."
                )

        # MAE
        if mae is not None:
            mae_str = format_number(mae)
            sentences.append(
                f"The mean absolute error (MAE) of {mae_str} reflects the mean "
                f"absolute deviation between predictions and actual {self.target_col} values."
            )

        # MAPE
        if mape is not None:
            # extract_outputs() (long-format stats) stores MAPE as a percentage; only
            # wide-format frames may carry a fraction, which the heuristic rescales.
            long_format = "metric" in stats.columns and "value" in stats.columns
            mape_pct = mape if long_format or mape > 1.0 else mape * 100
            sentences.append(
                f"On average, predictions deviate from actuals by {mape_pct:.1f}% "
                f"(mean absolute percentage error)."
            )

        return " ".join(sentences)

    def narrate_feature_coverage(
        self,
        importance_df: pd.DataFrame,
        max_features: int = 5,
    ) -> str:
        """
        Generate a narrative about feature importance distribution.

        Describes concentration of importance, dominant features, and the
        number of features contributing meaningfully.

        Parameters
        ----------
        importance_df : pd.DataFrame
            Full importance table with at minimum ``feature`` and ``importance``
            columns, sorted descending by importance.
        max_features : int
            Number of top features to highlight by name.

        Returns
        -------
        str
            Narrative paragraph.

        Examples
        --------
        >>> narrator.narrate_feature_coverage(importance_df, max_features=3)
        'The model relies on N features ...'
        """
        if importance_df is None or len(importance_df) == 0:
            return "Feature importance information is not available for this model."

        df = importance_df.copy()
        # Ensure sorted descending
        if "importance" in df.columns:
            df = df.sort_values("importance", ascending=False).reset_index(drop=True)

        total_importance = df["importance"].sum()
        n_features = len(df)
        sentences: list[str] = []

        # Total feature count
        sentences.append(
            f"The model uses {n_features} {_pluralise('feature', n_features)} " f"in total."
        )

        # Top-N concentration
        top_n = min(max_features, n_features)
        if top_n > 0 and total_importance > 0:
            top_importance = df.head(top_n)["importance"].sum()
            top_pct = top_importance / total_importance * 100
            top_names = df.head(top_n)["feature"].tolist()
            names_str = self._join_names(top_names)
            sentences.append(
                f"The top {top_n} {_pluralise('feature', top_n)} "
                f"({names_str}) account for {top_pct:.0f}% of total model influence."
            )

        # Dominant feature vs balanced
        if n_features >= 2 and total_importance > 0:
            top1_imp = df.iloc[0]["importance"]
            top2_imp = df.iloc[1]["importance"] if n_features > 1 else 0
            top1_share = top1_imp / total_importance * 100

            if top1_share >= 50:
                top1_name = df.iloc[0]["feature"]
                sentences.append(
                    f"Importance is highly concentrated: {top1_name} alone "
                    f"accounts for {top1_share:.0f}% of total influence, "
                    f"dwarfing the contributions of other features."
                )
            elif top2_imp > 0 and top1_imp / top2_imp < 2.0:
                sentences.append(
                    f"Importance is relatively balanced across the top features, "
                    f"with no single variable dominating predictions."
                )

        # Features with meaningful contribution (> 5%)
        if total_importance > 0:
            meaningful = df[df["importance"] / total_importance > 0.05]
            n_meaningful = len(meaningful)
            if n_meaningful < n_features:
                sentences.append(
                    f"{n_meaningful} {_pluralise('feature', n_meaningful)} "
                    f"contribute more than 5% of total importance; the remaining "
                    f"{n_features - n_meaningful} have minor individual impact."
                )

        return " ".join(sentences)

    def narrate_strengths_limitations(
        self,
        stats: pd.DataFrame,
        importance_df: pd.DataFrame,
        relationship_summary: Optional[pd.DataFrame] = None,
    ) -> str:
        """
        Generate a strengths and limitations paragraph.

        Parameters
        ----------
        stats : pd.DataFrame
            Model statistics (same format as :meth:`narrate_performance`).
        importance_df : pd.DataFrame
            Full importance table.
        relationship_summary : pd.DataFrame, optional
            Output of ``RelationshipAnalyzer.get_relationship_summary()``,
            with columns ``feature``, ``relationship_type``.

        Returns
        -------
        str
            Strengths and limitations paragraph.
        """
        strengths: list[str] = []
        limitations: list[str] = []

        r2 = self._stat(stats, "r_squared")

        # R²-based
        if r2 is not None:
            if r2 >= 0.75:
                strengths.append(f"strong overall predictive accuracy (R\u00b2 = {r2:.2f})")
            elif r2 >= 0.5:
                strengths.append(f"moderate predictive accuracy (R\u00b2 = {r2:.2f})")
            else:
                limitations.append(
                    f"limited explanatory power (R\u00b2 = {r2:.2f}), suggesting "
                    f"important drivers of {self.target_col} may be unmeasured"
                )
        else:
            # Classification-based fallback: R\u00b2 does not apply to classification
            # models, so fall back to accuracy (or F1 / ROC AUC when accuracy
            # itself is not reported) for the same strength/limitation call.
            accuracy = self._stat(stats, "accuracy")
            f1 = self._stat(stats, "f1_score")
            roc_auc = self._stat(stats, "roc_auc")

            if accuracy is not None:
                classification_metric, metric_label = accuracy, "accuracy"
            elif f1 is not None:
                classification_metric, metric_label = f1, "F1 score"
            elif roc_auc is not None:
                classification_metric, metric_label = roc_auc, "ROC AUC"
            else:
                classification_metric, metric_label = None, None

            if classification_metric is not None:
                if classification_metric >= 0.75:
                    strengths.append(
                        f"strong overall classification performance "
                        f"({metric_label} = {classification_metric:.2f})"
                    )
                elif classification_metric >= 0.5:
                    strengths.append(
                        f"moderate classification performance "
                        f"({metric_label} = {classification_metric:.2f})"
                    )
                else:
                    limitations.append(
                        f"limited classification performance "
                        f"({metric_label} = {classification_metric:.2f}), suggesting "
                        f"important drivers of {self.target_col} may be unmeasured"
                    )

        # Relationship types
        if relationship_summary is not None and len(relationship_summary) > 0:
            rel_types = relationship_summary["relationship_type"].value_counts()

            has_nonlinear = "nonlinear" in rel_types.index or "threshold" in rel_types.index
            n_nonlinear = rel_types.get("nonlinear", 0) + rel_types.get("threshold", 0)
            n_linear = rel_types.get("linear", 0) + rel_types.get("approximately_linear", 0)

            if has_nonlinear:
                strengths.append(
                    f"captures nonlinear and threshold effects "
                    f"({n_nonlinear} {_pluralise('feature', n_nonlinear)})"
                )
            if n_linear > 0 and not has_nonlinear:
                strengths.append("linear relationships that are easy to interpret")

        # Feature concentration
        if importance_df is not None and len(importance_df) > 0:
            total = importance_df["importance"].sum()
            if total > 0:
                top1_share = importance_df.iloc[0]["importance"] / total
                if top1_share >= 0.5:
                    top1_name = importance_df.iloc[0]["feature"]
                    limitations.append(
                        f"heavy reliance on a single feature ({top1_name}, "
                        f"{format_percentage(top1_share)} of influence), "
                        f"creating sensitivity if that variable becomes unavailable or noisy"
                    )
                elif len(importance_df) >= 5:
                    strengths.append(
                        "diverse feature set reduces dependence on any single variable"
                    )

        # Compose paragraph
        parts: list[str] = []
        if strengths:
            parts.append("Key strengths of this model include: " + "; ".join(strengths) + ".")
        if limitations:
            parts.append("Limitations to be aware of: " + "; ".join(limitations) + ".")
        if not parts:
            parts.append(
                "Insufficient information is available to assess model strengths "
                "and limitations in detail."
            )

        return " ".join(parts)

    def narrate_data_scope(
        self,
        n_observations: int,
        n_features: int,
        target_stats: Optional[Dict] = None,
        date_range: Optional[Tuple] = None,
    ) -> str:
        """
        Generate a data scope summary sentence.

        Parameters
        ----------
        n_observations : int
            Number of training rows.
        n_features : int
            Number of predictor columns.
        target_stats : dict, optional
            Target statistics (``mean``, ``std``, ``min``, ``max``).
        date_range : tuple of (start, end), optional
            Date range of the training data as strings or datetime-like values.

        Returns
        -------
        str
            One or two sentences describing the data scope.

        Examples
        --------
        >>> narrator.narrate_data_scope(1200, 8, date_range=('2020-01', '2023-12'))
        'The model was trained on 1,200 observations ...'
        """
        target_stats = target_stats or {}
        parts: list[str] = [
            f"The model was trained on {n_observations:,} "
            f"{_pluralise('observation', n_observations)} with "
            f"{n_features} predictor {_pluralise('variable', n_features)}"
        ]

        if date_range and len(date_range) == 2:
            start, end = date_range
            parts[0] += f", covering the period from {start} to {end}"

        parts[0] += "."

        # Target distribution
        target_mean = self._safe_float_dict(target_stats, "mean")
        target_std = self._safe_float_dict(target_stats, "std")
        t_min = self._safe_float_dict(target_stats, "min")
        t_max = self._safe_float_dict(target_stats, "max")

        stat_parts: list[str] = []
        if target_mean is not None:
            stat_parts.append(f"mean {format_number(target_mean)}")
        if target_std is not None:
            stat_parts.append(f"standard deviation {format_number(target_std)}")
        if t_min is not None and t_max is not None:
            stat_parts.append(f"range [{format_number(t_min)}, {format_number(t_max)}]")

        if stat_parts:
            parts.append(
                f"The target variable {self.target_col} has "
                + ", ".join(stat_parts)
                + " in the training set."
            )

        return " ".join(parts)

    def narrate_residual_patterns(
        self,
        outputs_df: pd.DataFrame,
    ) -> str:
        """
        Analyze residual patterns and generate narrative.

        Parameters
        ----------
        outputs_df : pd.DataFrame
            Outputs from extract_outputs() with columns including
            '.pred' and 'residuals' (and optionally the actuals column).

        Returns
        -------
        str
            Paragraph describing residual patterns, biases, and heteroscedasticity.
        """
        if outputs_df is None or "residuals" not in outputs_df.columns:
            return ""

        residuals = outputs_df["residuals"].dropna()
        if len(residuals) < 10:
            return ""

        sentences = []

        # 1. Overall bias check
        mean_residual = residuals.mean()
        std_residual = residuals.std()
        if std_residual > 0:
            bias_ratio = abs(mean_residual) / std_residual
            if bias_ratio > 0.1:
                direction = "overpredict" if mean_residual < 0 else "underpredict"
                sentences.append(
                    f"Residual analysis suggests the model tends to {direction} "
                    f"{self.target_col} on average (mean residual: {format_number(mean_residual)})."
                )
            else:
                sentences.append(
                    f"Residuals are approximately centered around zero (mean: "
                    f"{format_number(mean_residual)}), indicating no systematic bias."
                )

        # 2. Symmetry / normality check
        from scipy.stats import skew as scipy_skew

        try:
            skewness = float(scipy_skew(residuals))
            if abs(skewness) > 1.0:
                tail = "right" if skewness > 0 else "left"
                sentences.append(
                    f"The residual distribution is skewed to the {tail} "
                    f"(skewness: {skewness:.2f}), suggesting the model struggles more "
                    f"with {'high' if skewness > 0 else 'low'} {self.target_col} values."
                )
        except Exception:
            pass

        # 3. Heteroscedasticity check (residuals vs predictions)
        if ".pred" in outputs_df.columns:
            preds = outputs_df[".pred"].dropna()
            if len(preds) == len(residuals):
                try:
                    # Split predictions into low/high halves
                    median_pred = preds.median()
                    low_resid = residuals[preds <= median_pred]
                    high_resid = residuals[preds > median_pred]

                    if len(low_resid) > 5 and len(high_resid) > 5:
                        low_std = low_resid.std()
                        high_std = high_resid.std()

                        if low_std > 0:
                            ratio = high_std / low_std
                            if ratio > 1.5:
                                sentences.append(
                                    f"Prediction errors grow larger for higher predicted values "
                                    f"(error spread is {ratio:.1f}x larger for predictions above "
                                    f"the median), suggesting the model is less reliable for "
                                    f"extreme {self.target_col} values."
                                )
                            elif ratio < 0.67:
                                sentences.append(
                                    f"Prediction errors are larger for lower predicted values, "
                                    f"suggesting the model performs better at the upper end "
                                    f"of the {self.target_col} range."
                                )
                except Exception:
                    pass

        # 4. Extreme value accuracy
        if ".pred" in outputs_df.columns:
            try:
                preds = outputs_df[".pred"].dropna()
                p95 = preds.quantile(0.95)
                extreme_mask = preds >= p95
                if extreme_mask.sum() >= 3:
                    extreme_residuals = residuals[extreme_mask]
                    extreme_mean = extreme_residuals.mean()
                    if abs(extreme_mean) > std_residual * 0.5:
                        direction = "underpredicts" if extreme_mean > 0 else "overpredicts"
                        sentences.append(
                            f"For the highest predicted values (top 5%), the model "
                            f"systematically {direction} {self.target_col}."
                        )
            except Exception:
                pass

        if not sentences:
            return "Residual patterns appear well-behaved with no obvious systematic issues."

        return " ".join(sentences)

    def narrate_model_mechanism(
        self,
        model_type: str,
        model_args: Optional[Dict] = None,
        relationship_summary: Optional[pd.DataFrame] = None,
    ) -> str:
        """
        Explain HOW this model type makes predictions and WHY it may be suitable.

        Parameters
        ----------
        model_type : str
            The model type identifier (e.g., 'linear_reg', 'boost_tree', 'rand_forest')
        model_args : dict, optional
            Model specification arguments (penalty, mixture, trees, etc.)
        relationship_summary : pd.DataFrame, optional
            Relationship summary with 'relationship_type' column, used to assess
            model suitability for the data patterns.

        Returns
        -------
        str
            1-3 paragraph explanation of model mechanics and suitability.
        """
        model_args = model_args or {}
        target = self.target_col

        narrative = self._build_mechanism_narrative(model_type, model_args, target)

        # Suitability assessment based on relationship summary
        if relationship_summary is not None and len(relationship_summary) > 0:
            suitability = self._assess_suitability(model_type, relationship_summary, target)
            if suitability:
                narrative = narrative + " " + suitability

        return narrative

    # ------------------------------------------------------------------
    # Private mechanism builders
    # ------------------------------------------------------------------

    def _build_mechanism_narrative(self, model_type: str, model_args: Dict, target: str) -> str:
        """Dispatch to the appropriate model-specific narrative builder."""
        if model_type == "linear_reg":
            return self._narrative_linear_reg(model_args, target)
        elif model_type == "poisson_reg":
            return self._narrative_poisson_reg(target)
        elif model_type == "decision_tree":
            return self._narrative_decision_tree(target)
        elif model_type == "rand_forest":
            return self._narrative_rand_forest(model_args, target)
        elif model_type in ("boost_tree",):
            return self._narrative_boost_tree(model_args, target)
        elif model_type == "lm_boost":
            return self._narrative_lm_boost(target)
        elif model_type in ("svm_rbf", "svm_linear", "svm_poly"):
            return self._narrative_svm(model_type, target)
        elif model_type == "nearest_neighbor":
            return self._narrative_nearest_neighbor(model_args, target)
        elif model_type == "arima_reg":
            return self._narrative_arima_reg(target)
        elif model_type == "prophet_reg":
            return self._narrative_prophet_reg(target)
        elif model_type in ("arima_boost", "prophet_boost"):
            return self._narrative_hybrid_boost(model_type, target)
        elif model_type == "exp_smoothing":
            return self._narrative_exp_smoothing(target)
        else:
            return (
                f"This model uses the {model_type} algorithm to predict {target}. "
                f"Consult the model documentation for details on its specific mechanics."
            )

    def _narrative_linear_reg(self, model_args: Dict, target: str) -> str:
        """Narrative for linear_reg."""
        base = (
            f"This linear regression model computes predictions as a weighted sum of "
            f"feature values. Each coefficient represents the expected change in "
            f"{target} for a one-unit increase in that feature, holding all other "
            f"features constant."
        )

        # Regularization detail
        penalty = model_args.get("penalty")
        mixture = model_args.get("mixture")
        reg_sentence = ""

        if penalty is not None:
            try:
                penalty_val = float(penalty)
                mix_val = float(mixture) if mixture is not None else None

                if mix_val is None or mix_val < 0.01:
                    reg_sentence = (
                        f" L2 (Ridge) regularization is applied with penalty={penalty_val}, "
                        f"which prevents overfitting by shrinking large coefficients toward zero."
                    )
                elif mix_val > 0.99:
                    reg_sentence = (
                        f" L1 (Lasso) regularization is applied with penalty={penalty_val}, "
                        f"which encourages sparsity by driving less important coefficients "
                        f"to exactly zero."
                    )
                else:
                    reg_sentence = (
                        f" Elastic net regularization is applied with penalty={penalty_val} "
                        f"and mixture={mix_val:.2f}, combining L1 (Lasso) and L2 (Ridge) "
                        f"penalties to balance sparsity and coefficient shrinkage."
                    )
            except (TypeError, ValueError):
                pass

        return base + reg_sentence

    def _narrative_poisson_reg(self, target: str) -> str:
        """Narrative for poisson_reg."""
        return (
            f"This Poisson regression model is designed for count data, modeling "
            f"{target} as following a Poisson distribution. It uses a log link "
            f"function, meaning the model predicts the logarithm of the expected "
            f"count, ensuring predictions are always non-negative."
        )

    def _narrative_decision_tree(self, target: str) -> str:
        """Narrative for decision_tree."""
        return (
            f"This decision tree model partitions the data into regions using a "
            f"series of if-then rules based on feature values. At each split, it "
            f"identifies the feature and threshold that best separates observations "
            f"with different {target} values. "
            f"Decision trees are highly interpretable — each prediction can be "
            f"traced through a specific sequence of conditions. However, they can "
            f"be prone to overfitting without proper depth constraints."
        )

    def _narrative_rand_forest(self, model_args: Dict, target: str) -> str:
        """Narrative for rand_forest."""
        trees = model_args.get("trees", "many")
        try:
            trees_str = str(int(trees))
        except (TypeError, ValueError):
            trees_str = "many"

        return (
            f"This random forest model builds {trees_str} independent decision trees, "
            f"each trained on a random subset of observations and features. "
            f"The final prediction is the average across all trees. "
            f"By combining many diverse trees, the model reduces overfitting and "
            f"captures complex feature interactions that individual trees might miss. "
            f"The randomization also provides implicit feature importance through "
            f"out-of-bag estimation."
        )

    def _narrative_boost_tree(self, model_args: Dict, target: str) -> str:
        """Narrative for boost_tree."""
        learn_rate = model_args.get("learn_rate")

        base = (
            f"This gradient boosting model builds decision trees sequentially, "
            f"where each new tree focuses on correcting the errors of the previous "
            f"ones. Starting from a simple baseline prediction, it iteratively adds "
            f"trees that target the observations where prior predictions were least accurate."
        )

        lr_sentence = ""
        if learn_rate is not None:
            try:
                lr_val = float(learn_rate)
                lr_sentence = (
                    f" The learning rate of {lr_val} controls how much each tree "
                    f"contributes — lower rates require more trees but generally "
                    f"produce more robust models."
                )
            except (TypeError, ValueError):
                pass

        tail = (
            f" This iterative error-correction approach is particularly effective "
            f"at capturing complex nonlinear relationships and feature interactions."
        )

        return base + lr_sentence + tail

    def _narrative_lm_boost(self, target: str) -> str:
        """Narrative for lm_boost hybrid model."""
        return (
            f"This hybrid model uses a two-stage approach: first, a linear regression "
            f"captures the dominant linear patterns in the data, establishing baseline "
            f"coefficients for each feature. Then, gradient boosting is applied to the "
            f"residuals — the patterns that the linear model could not explain — to "
            f"capture nonlinear effects and interactions. "
            f"This combination provides the interpretability of linear coefficients "
            f"for the main effects while adding the flexibility of tree-based models "
            f"for complex patterns."
        )

    def _narrative_svm(self, model_type: str, target: str) -> str:
        """Narrative for SVM models."""
        kernel_map = {
            "svm_rbf": "radial basis function (RBF)",
            "svm_linear": "linear",
            "svm_poly": "polynomial",
        }
        kernel_type = kernel_map.get(model_type, model_type)
        return (
            f"This support vector machine model finds predictions by mapping the data "
            f"into a higher-dimensional space using a {kernel_type} kernel function, "
            f"then finding the optimal decision boundary."
        )

    def _narrative_nearest_neighbor(self, model_args: Dict, target: str) -> str:
        """Narrative for nearest_neighbor."""
        k = model_args.get("neighbors", model_args.get("k", "k"))
        try:
            k_str = str(int(k))
        except (TypeError, ValueError):
            k_str = str(k)

        return (
            f"This k-nearest neighbors model predicts by finding the {k_str} most "
            f"similar observations in the training data and averaging their {target} "
            f"values. It makes no assumptions about the shape of relationships, "
            f"instead relying entirely on local patterns."
        )

    def _narrative_arima_reg(self, target: str) -> str:
        """Narrative for arima_reg."""
        return (
            f"This ARIMA model captures temporal dynamics in {target} by combining "
            f"autoregressive terms (past values predict future values), differencing "
            f"(to achieve stationarity), and moving average terms (past forecast "
            f"errors improve current forecasts)."
        )

    def _narrative_prophet_reg(self, target: str) -> str:
        """Narrative for prophet_reg."""
        return (
            f"This Prophet model decomposes {target} into trend, seasonal, and "
            f"holiday components, fitting each separately. It is designed to handle "
            f"time series with strong seasonal patterns and missing data."
        )

    def _narrative_hybrid_boost(self, model_type: str, target: str) -> str:
        """Narrative for arima_boost and prophet_boost."""
        base_model_map = {
            "arima_boost": "ARIMA",
            "prophet_boost": "Prophet",
        }
        base_model = base_model_map.get(model_type, model_type)
        return (
            f"This hybrid model combines {base_model} for time series patterns with "
            f"gradient boosting for additional feature effects. The {base_model} "
            f"captures trend and seasonality, while boosting models the relationship "
            f"between external features and the residual variation."
        )

    def _narrative_exp_smoothing(self, target: str) -> str:
        """Narrative for exp_smoothing."""
        return (
            f"This exponential smoothing model gives progressively more weight to "
            f"recent observations when predicting {target}, with older data receiving "
            f"exponentially less influence."
        )

    def _assess_suitability(
        self,
        model_type: str,
        relationship_summary: pd.DataFrame,
        target: str,
    ) -> str:
        """
        Assess model suitability given observed feature relationship types.

        Returns an empty string if no meaningful assessment can be made.
        """
        if "relationship_type" not in relationship_summary.columns:
            return ""

        rel_types = relationship_summary["relationship_type"].value_counts()
        n_nonlinear = int(rel_types.get("nonlinear", 0)) + int(rel_types.get("threshold", 0))
        n_linear = int(rel_types.get("linear", 0)) + int(rel_types.get("approximately_linear", 0))
        total = len(relationship_summary)

        is_linear_model = model_type in ("linear_reg", "poisson_reg")
        is_tree_model = model_type in (
            "decision_tree",
            "rand_forest",
            "boost_tree",
            "extra_trees",
            "bag_tree",
            "lm_boost",
        )

        if is_linear_model and n_nonlinear > 0:
            nonlinear_features = relationship_summary[
                relationship_summary["relationship_type"].isin(["nonlinear", "threshold"])
            ]["feature"].tolist()
            features_str = ", ".join(nonlinear_features[:3])
            return (
                f"Note: {n_nonlinear} of {total} analyzed features show nonlinear "
                f"relationships with {target} ({features_str}). "
                f"A linear model cannot capture these patterns, which may limit accuracy."
            )
        elif is_tree_model and n_nonlinear > 0:
            return (
                f"This model type is well-suited to the data: {n_nonlinear} of "
                f"{total} analyzed features show nonlinear or threshold relationships "
                f"that tree-based models handle naturally."
            )
        elif is_tree_model and n_nonlinear == 0 and n_linear == total and total > 0:
            return (
                f"All {total} analyzed features show linear relationships. A simpler "
                f"linear model might achieve similar accuracy with better interpretability."
            )

        return ""

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    # Aliases for metric names across wide-format (test fixtures) and
    # long-format (extract_outputs).  Keys are canonical names used in
    # _stat() calls; values are alternative column/metric names.
    _METRIC_ALIASES: Dict[str, Tuple[str, ...]] = {
        "r_squared": ("rsq", "r2", "R2"),
        "rmse": ("RMSE",),
        "mae": ("MAE",),
        "mape": ("MAPE",),
        "accuracy": ("Accuracy",),
        "precision": ("Precision",),
        "recall": ("Recall",),
        "f1_score": ("f1", "f_meas", "F1"),
        "roc_auc": ("auc", "AUC", "ROC_AUC"),
        "log_loss": ("logloss", "LogLoss"),
    }

    @classmethod
    def _stat(cls, stats: pd.DataFrame, col: str) -> Optional[float]:
        """Safely extract a scalar stat from the stats DataFrame.

        Handles both wide-format (col is a column name) and long-format
        (metric/value columns) DataFrames.  Checks canonical name first,
        then aliases.
        """
        if stats is None or len(stats) == 0:
            return None

        # Build list of names to try: canonical first, then aliases
        names_to_try = [col] + list(cls._METRIC_ALIASES.get(col, ()))

        try:
            # Long-format: metric/value columns (from extract_outputs)
            if "metric" in stats.columns and "value" in stats.columns:
                for name in names_to_try:
                    match = stats[stats["metric"] == name]
                    if len(match) > 0:
                        val = match["value"].iloc[0]
                        f = float(val)
                        return None if math.isnan(f) else f
                return None
            else:
                # Wide-format fallback
                for name in names_to_try:
                    if name in stats.columns:
                        val = stats[name].iloc[0]
                        f = float(val)
                        return None if math.isnan(f) else f
                return None
        except (IndexError, TypeError, ValueError):
            return None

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

    @staticmethod
    def _join_names(names: list) -> str:
        """Join a list of names with commas and 'and'."""
        if not names:
            return ""
        if len(names) == 1:
            return names[0]
        if len(names) == 2:
            return f"{names[0]} and {names[1]}"
        return ", ".join(names[:-1]) + f", and {names[-1]}"
