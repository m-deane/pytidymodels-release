"""Per-group fitted workflow."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import warnings

import pandas as pd

from ._formula_terms import formula_rhs

from py_parsnip import ModelFit, ModelSpec

from .forecast_args import resolve_conf_level, resolve_horizon
from .workflow_fit import WorkflowFit
from .workflow_spec import Workflow


@dataclass
class NestedWorkflowFit:
    """
    Fitted workflow with separate models for each group (panel/grouped modeling).

    This class holds multiple fitted models, one per group, enabling
    independent forecasting for each group while maintaining a unified interface.

    When per_group_prep=True, also stores separate recipes per group, enabling
    group-specific feature engineering (e.g., different PCA components per group).

    Attributes:
        workflow: Original Workflow specification
        group_col: Column name containing group identifiers
        group_fits: Dict mapping group values to WorkflowFit objects
        group_recipes: Optional dict mapping group values to PreparedRecipe objects
                      (None if per_group_prep=False)
        group_train_data: Dict mapping group values to original training data
                         (for date extraction in extract_outputs)
        notices: Groups that were skipped, failed, fitted through the pooled
                 fallback, or appear in ``evaluate()``'s test data with no fit.
                 Each entry is ``{"kind", "group", "message"}``; the same text
                 is also raised as a warning.

    Examples:
        >>> # Standard nested fit (shared preprocessing)
        >>> wf = workflow().add_formula("sales ~ date").add_model(spec)
        >>> nested_fit = wf.fit_nested(data, group_col="store_id")
        >>>
        >>> # Nested fit with per-group feature engineering
        >>> wf_pca = (
        ...     workflow()
        ...     .add_recipe(recipe().step_pca(num_comp=5))
        ...     .add_model(linear_reg())
        ... )
        >>> nested_fit = wf_pca.fit_nested(
        ...     data,
        ...     group_col="store_id",
        ...     per_group_prep=True
        ... )
        >>>
        >>> # Predict for all groups (automatic routing)
        >>> predictions = nested_fit.predict(test_data)
        >>>
        >>> # Compare features across groups
        >>> feature_comp = nested_fit.get_feature_comparison()
        >>>
        >>> # Extract outputs with group column
        >>> outputs, coeffs, stats = nested_fit.extract_outputs()
        >>> print(outputs[["date", "group", "actuals", "forecast"]])
    """

    workflow: Workflow
    group_col: str
    group_fits: dict  # {group_value: WorkflowFit}
    group_recipes: Optional[dict]  # {group_value: PreparedRecipe} or None
    group_train_data: dict  # {group_value: DataFrame} - original training data with dates
    notices: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def group_names(self) -> list[str]:
        """Group identifiers this nested fit was trained on, in fit order."""
        return list(self.group_fits.keys())

    def get_group_fit(self, group: Any) -> WorkflowFit:
        """Return the fitted workflow for one group.

        Parameters
        ----------
        group
            A key of ``group_fits`` (the same objects ``group_names`` yields).

        Raises
        ------
        KeyError
            If ``group`` was not fitted.
        """
        try:
            return self.group_fits[group]
        except KeyError:
            available = list(self.group_fits.keys())
            raise KeyError(
                f"Group {group!r} was not fitted. Available groups: {available}"
            ) from None

    def predict(self, new_data: pd.DataFrame, type: str = "numeric") -> pd.DataFrame:
        """
        Generate predictions for all groups.

        Automatically routes each row to the appropriate group model.
        If per_group_prep=True was used during fitting, applies group-specific
        preprocessing (recipes) before prediction.

        Args:
            new_data: New data with group column
            type: Prediction type ("numeric", "conf_int", "pred_int", etc.)

        Returns:
            DataFrame with predictions and group column

        Raises:
            ValueError: If group_col not in new_data or new groups encountered

        Examples:
            >>> predictions = nested_fit.predict(test_data)
            >>> predictions = nested_fit.predict(test_data, type="pred_int")
        """
        if self.group_col not in new_data.columns:
            raise ValueError(f"Group column '{self.group_col}' not found in new_data")

        # Check for new groups not seen during training
        new_groups = set(new_data[self.group_col].unique())
        training_groups = set(self.group_fits.keys())
        unseen_groups = new_groups - training_groups

        if unseen_groups:
            raise ValueError(
                f"New group(s) not seen during training: {sorted(unseen_groups)}\n"
                f"Available groups: {sorted(training_groups)}\n"
                f"Cannot predict for unseen groups."
            )

        # Get predictions for each group
        all_predictions = []
        is_recursive = self.workflow.spec and self.workflow.spec.model_type == "recursive_reg"

        for group, group_fit in self.group_fits.items():
            # Filter data for this group
            group_data = new_data[new_data[self.group_col] == group].copy()

            if len(group_data) == 0:
                continue  # Skip groups not in new_data

            # For recursive models, set date as index if needed
            if (
                is_recursive
                and "date" in group_data.columns
                and not isinstance(group_data.index, pd.DatetimeIndex)
            ):
                # Set date as index before removing group column (recursive models need this)
                group_data = group_data.set_index("date")
                group_data_no_group = group_data.drop(columns=[self.group_col])
            else:
                # Remove group column before prediction
                group_data_no_group = group_data.drop(columns=[self.group_col])

            # Preprocessing (per-group recipe or shared) is applied inside
            # group_fit.predict() itself, via group_fit.pre.bake(...) -- pre
            # is the SAME recipe object stored in self.group_recipes[group]
            # for the per-group-prep path (see fit_nested/_fit_single_group).
            # Baking it here too would run the whole recipe pipeline TWICE
            # (double lag/selection/normalize), corrupting predictions and,
            # for any step whose columns no longer exist after the first
            # pass (e.g. a supervised selection step upstream of step_lag
            # pruned the raw column), raising on the second bake entirely.
            processed_data = group_data_no_group

            # Get predictions
            group_preds = group_fit.predict(processed_data, type=type)

            # Add group column back
            group_preds[self.group_col] = group

            all_predictions.append(group_preds)

        if len(all_predictions) == 0:
            raise ValueError("No matching groups found in new_data")

        # Combine predictions from all groups
        return pd.concat(all_predictions, ignore_index=True)

    def evaluate(
        self, test_data: pd.DataFrame, outcome_col: Optional[str] = None
    ) -> "NestedWorkflowFit":
        """
        Evaluate all group models on test data.

        Args:
            test_data: Test data with actual outcomes and group column
            outcome_col: Name of outcome column (auto-detected if None)

        Returns:
            Self for method chaining

        Examples:
            >>> nested_fit = wf.fit_nested(train, "store_id")
            >>> nested_fit = nested_fit.evaluate(test)
            >>> outputs, coeffs, stats = nested_fit.extract_outputs()
        """
        if self.group_col not in test_data.columns:
            raise ValueError(f"Group column '{self.group_col}' not found in test_data")

        # Store original test data per group for date extraction later
        # This is needed because recipes may exclude date columns during preprocessing
        if not hasattr(self, "group_test_data"):
            self.group_test_data = {}

        # Evaluate each group model
        is_recursive = self.workflow.spec and self.workflow.spec.model_type == "recursive_reg"

        for group, group_fit in self.group_fits.items():
            # Filter data for this group
            group_data = test_data[test_data[self.group_col] == group].copy()

            if len(group_data) == 0:
                continue  # Skip groups not in test_data

            # Store original group test data (WITH group column, date, etc.)
            # This preserves date column for later extraction in extract_outputs()
            self.group_test_data[group] = group_data.copy()

            # For recursive models, set date as index if needed
            if (
                is_recursive
                and "date" in group_data.columns
                and not isinstance(group_data.index, pd.DatetimeIndex)
            ):
                # Set date as index before removing group column (recursive models need this)
                group_data = group_data.set_index("date")
                group_data_no_group = group_data.drop(columns=[self.group_col])
            else:
                # Remove group column before evaluation
                group_data_no_group = group_data.drop(columns=[self.group_col])

            # Evaluate this group's model
            self.group_fits[group] = group_fit.evaluate(
                group_data_no_group, outcome_col, inplace=True
            )

        self._note_unfitted_test_groups(test_data)
        return self

    def _note_unfitted_test_groups(self, test_data: pd.DataFrame) -> None:
        """Warn about, and record, test groups that have no fitted model.

        A group whose rows all fall after the train/test cut never reaches
        ``fit_nested``, so nothing else names it; it would drop out of the
        evaluated outputs without a word.
        """
        if getattr(self, "notices", None) is None:
            self.notices = []
        noted = {n.get("group") for n in self.notices if n.get("group") is not None}
        counts = test_data[self.group_col].value_counts(dropna=True)
        for group, n_test in counts.items():
            if group in self.group_fits or group in noted:
                continue
            msg = (
                f"Group '{group}' has {int(n_test)} test rows but no fitted model: it had "
                f"no rows in the training data, so it was not fitted or scored."
            )
            warnings.warn(msg, UserWarning, stacklevel=3)
            self.notices.append({"kind": "no_training_rows", "group": group, "message": msg})

    def get_feature_comparison(self) -> pd.DataFrame:
        """
        Compare which features are used by each group.

        Only applicable when per_group_prep=True was used during fitting.
        Returns a DataFrame showing which features are present for each group,
        enabling cross-group comparison of feature engineering results.

        Returns:
            DataFrame with groups as rows, features as columns,
            bool values indicating if feature is present for that group.
            Returns None if per_group_prep=False (shared preprocessing).

        Examples:
            >>> # After fitting with per_group_prep=True
            >>> nested_fit = wf.fit_nested(data, group_col="country", per_group_prep=True)
            >>> comparison = nested_fit.get_feature_comparison()
            >>> print(comparison)
            #           PC1    PC2    PC3    PC4    PC5
            # USA      True   True   True   True  False
            # UK       True   True   True  False  False
            # Canada   True   True   True   True   True
            >>>
            >>> # See which features are shared vs group-specific
            >>> shared_features = comparison.columns[comparison.all()]
            >>> group_specific = comparison.columns[~comparison.all()]
        """
        if self.group_recipes is None:
            print("No per-group preprocessing. All groups use the same features.")
            return None

        # Get feature names from each group's workflow fit
        feature_usage = {}
        all_features = set()

        for group in self.group_fits.keys():
            try:
                # Method 1: Try to get from model fit's molded data
                group_fit = self.group_fits[group]
                if hasattr(group_fit.fit, "molded") and group_fit.fit.molded is not None:
                    features = list(group_fit.fit.molded.predictors.columns)
                    feature_usage[group] = set(features)
                    all_features.update(features)
                    continue

                # Method 2: Try to get from formula
                if hasattr(group_fit, "formula") and group_fit.formula:
                    # Parse formula to get predictor names
                    # Formula format: "outcome ~ pred1 + pred2 + pred3"
                    formula = group_fit.formula
                    if "~" in formula:
                        rhs = formula.split("~")[1].strip()
                        # Split by + and clean up whitespace
                        features = [f.strip() for f in rhs.split("+")]
                        feature_usage[group] = set(features)
                        all_features.update(features)
                        continue

                # Method 3: Get from model's training data or fit_data
                if hasattr(group_fit.fit, "fit_data") and "X" in group_fit.fit.fit_data:
                    X = group_fit.fit.fit_data["X"]
                    if hasattr(X, "columns"):
                        features = list(X.columns)
                        feature_usage[group] = set(features)
                        all_features.update(features)
                        continue

                # If all methods fail, mark as empty
                feature_usage[group] = set()

            except Exception as e:
                warnings.warn(
                    f"Could not extract feature names for group '{group}': {e}", UserWarning
                )
                feature_usage[group] = set()

        if not all_features:
            print("Could not determine feature names from any group.")
            return None

        # Create comparison DataFrame
        comparison = pd.DataFrame(
            {
                feature: [
                    feature in feature_usage.get(group, set())
                    for group in sorted(self.group_fits.keys())
                ]
                for feature in sorted(all_features)
            },
            index=sorted(self.group_fits.keys()),
        )

        return comparison

    def sensitivity(
        self,
        data: pd.DataFrame,
        method: str = "pfi",
        variables: Optional[list] = None,
        target: Optional[str] = None,
        perturb: Optional[str] = None,
        by_group: bool = True,
        aggregate: str = "mean",
        include_aggregate: bool = True,
        **method_kwargs: Any,
    ):
        """
        Run a sensitivity analysis per group, returning a merged result.

        For each group's fitted workflow, this runs the requested sensitivity
        method against the rows of ``data`` belonging to that group, tags the
        scores/curves with a ``group`` column, and concatenates. For
        aggregation-friendly methods (PFI, PDP, ICE, ALE), an additional row
        per feature is appended tagged ``group='__aggregate__'`` whose
        importance is the cross-group ``mean`` / ``median`` / ``max``.

        Morris and elasticity are never aggregated (mu_star and unit-free
        elasticities are not meaningful to average across groups).

        Args:
            data: Evaluation DataFrame including the group column.
            method: Sensitivity method (same as ``WorkflowFit.sensitivity``).
            variables: User-facing variable names to score.
            target: Outcome column name (auto-inferred from formula if None).
            perturb: ``'baked'`` or ``'raw'``.
            by_group: If False, concatenate data across groups and run
                sensitivity on each group fit with the full dataset instead
                of group-filtered subsets. Default True.
            aggregate: How to combine per-group importances — ``'mean'``,
                ``'median'``, or ``'max'``.
            include_aggregate: Whether to append the ``__aggregate__`` row.
                Automatically disabled for Morris and elasticity.
            **method_kwargs: Forwarded to the selected engine.

        Returns:
            ``SensitivityResult`` with per-group rows in the ``scores`` and
            ``curves`` frames, plus optional aggregate rows.

        Examples:
            >>> nested_fit = wf.fit_nested(train_df, group_col="store_id")
            >>> result = nested_fit.sensitivity(test_df, method="pfi")
            >>> # Per-group importance
            >>> print(result.scores[result.scores["group"] != "__aggregate__"])
            >>> # Cross-group aggregate
            >>> print(result.scores[result.scores["group"] == "__aggregate__"])
        """
        from py_sensitivity import compare_sensitivity

        if self.group_col not in data.columns:
            raise ValueError(f"Group column '{self.group_col}' not found in data")

        def selector(label, fit, full_data):
            if not by_group:
                return full_data.drop(columns=[self.group_col], errors="ignore")
            group_data = full_data[full_data[self.group_col] == label]
            if len(group_data) == 0:
                return None
            return group_data.drop(columns=[self.group_col], errors="ignore")

        return compare_sensitivity(
            fits=dict(self.group_fits),
            data=data,
            method=method,
            label="group",
            aggregate=aggregate,
            include_aggregate=include_aggregate,
            data_selector=selector,
            variables=variables,
            target=target,
            perturb=perturb,
            **method_kwargs,
        )

    def extract_outputs(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract comprehensive three-DataFrame outputs for all groups.

        Combines outputs from all group models and adds group column.

        Returns:
            Tuple of (outputs, coefficients, stats) DataFrames
            - outputs: Includes 'group' column showing which group each row belongs to
            - coefficients: Includes 'group' column
            - stats: Includes 'group' column

        Examples:
            >>> outputs, coefficients, stats = nested_fit.extract_outputs()
            >>>
            >>> # Filter to specific group
            >>> store_a_outputs = outputs[outputs["group"] == "A"]
            >>>
            >>> # Compare metrics across groups
            >>> test_rmse = stats[
            ...     (stats["metric"] == "rmse") &
            ...     (stats["split"] == "test")
            ... ][["group", "value"]]
        """
        # Check if any groups were successfully fitted
        if not self.group_fits:
            raise RuntimeError(
                "No groups were successfully fitted. This can happen if:\n"
                "1. All groups failed during fit_nested() due to errors (check for warnings)\n"
                "2. The group column has no unique values\n"
                "3. All groups had insufficient data for model fitting\n\n"
                "Tip: Try running fit_nested() with verbose=True to see per-group fitting status."
            )

        all_outputs = []
        all_coefficients = []
        all_stats = []
        extraction_errors = []

        for group, group_fit in self.group_fits.items():
            try:
                # Extract outputs for this group
                outputs, coefficients, stats = group_fit.extract_outputs()
            except Exception as e:
                extraction_errors.append(f"Group '{group}': {str(e)}")
                continue  # Skip this group and continue with others

            # Preserve date information if available in index or molded data
            # This is needed for plot_forecast() to work
            # Engine may not have date column if test data didn't include dates
            if "date" not in outputs.columns:
                # Make a copy to avoid SettingWithCopyWarning
                outputs = outputs.copy()

                # Try to get TRAINING dates from stored group_train_data (PRIMARY source)
                # This is more reliable than molded data because it preserves original unprocessed data
                if hasattr(self, "group_train_data") and group in self.group_train_data:
                    train_data_orig = self.group_train_data[group]
                    if "date" in train_data_orig.columns:
                        train_dates = train_data_orig["date"].values
                        train_mask = outputs["split"] == "train"
                        if train_mask.sum() == len(train_dates):
                            outputs.loc[train_mask, "date"] = train_dates
                    elif isinstance(train_data_orig.index, pd.DatetimeIndex):
                        train_dates = train_data_orig.index.values
                        train_mask = outputs["split"] == "train"
                        if train_mask.sum() == len(train_dates):
                            outputs.loc[train_mask, "date"] = train_dates
                # Fallback: Try to get date from the fit's molded data (training data)
                elif hasattr(group_fit.fit, "molded") and group_fit.fit.molded is not None:
                    molded_outcomes = group_fit.fit.molded.outcomes
                    if isinstance(molded_outcomes, pd.DataFrame) and isinstance(
                        molded_outcomes.index, pd.DatetimeIndex
                    ):
                        # Date is in the outcomes index
                        date_index = molded_outcomes.index
                        train_mask = outputs["split"] == "train"
                        if train_mask.sum() == len(date_index):
                            outputs.loc[train_mask, "date"] = date_index.values
                    elif isinstance(molded_outcomes, pd.Series) and isinstance(
                        molded_outcomes.index, pd.DatetimeIndex
                    ):
                        # Outcomes is a Series with date index
                        date_index = molded_outcomes.index
                        train_mask = outputs["split"] == "train"
                        if train_mask.sum() == len(date_index):
                            outputs.loc[train_mask, "date"] = date_index.values

                # Try to get TEST dates from stored group_test_data (PRIMARY source)
                # This is more reliable than evaluation_data because it preserves original unprocessed data
                test_mask = outputs["split"] == "test"
                test_count = test_mask.sum()

                if hasattr(self, "group_test_data") and group in self.group_test_data:
                    test_data_orig = self.group_test_data[group]
                    if "date" in test_data_orig.columns:
                        test_dates = test_data_orig["date"].values
                        if test_count == len(test_dates):
                            # Row counts match - simple assignment
                            outputs.loc[test_mask, "date"] = test_dates
                        elif test_count < len(test_dates):
                            # Recipes removed rows (e.g., StepNaOmit after StepLag)
                            # Try to get the processed test data indices to align dates
                            if (
                                hasattr(group_fit.fit, "evaluation_data")
                                and "test_data" in group_fit.fit.evaluation_data
                            ):
                                processed_test = group_fit.fit.evaluation_data["test_data"]
                                # Use the index of processed data to select correct dates from original
                                if (
                                    hasattr(processed_test, "index")
                                    and len(processed_test) == test_count
                                ):
                                    try:
                                        # Get dates for rows that survived preprocessing
                                        aligned_dates = test_data_orig.loc[
                                            processed_test.index, "date"
                                        ].values
                                        outputs.loc[test_mask, "date"] = aligned_dates
                                    except (KeyError, IndexError):
                                        # If index alignment fails, use last N dates as fallback
                                        outputs.loc[test_mask, "date"] = test_dates[-test_count:]
                                else:
                                    # Fallback: use last N dates (assumes rows removed from beginning)
                                    outputs.loc[test_mask, "date"] = test_dates[-test_count:]
                            else:
                                # Fallback: use last N dates (assumes rows removed from beginning)
                                outputs.loc[test_mask, "date"] = test_dates[-test_count:]
                    elif isinstance(test_data_orig.index, pd.DatetimeIndex):
                        test_dates = test_data_orig.index.values
                        if test_count == len(test_dates):
                            outputs.loc[test_mask, "date"] = test_dates
                        elif test_count < len(test_dates):
                            # Use last N dates as fallback
                            outputs.loc[test_mask, "date"] = test_dates[-test_count:]
                # Fallback: Try to get test dates from evaluation data (processed data - may not have date)
                elif (
                    hasattr(group_fit.fit, "evaluation_data")
                    and "test_data" in group_fit.fit.evaluation_data
                ):
                    test_data = group_fit.fit.evaluation_data["test_data"]
                    if "date" in test_data.columns:
                        test_dates = test_data["date"].values
                        if test_count == len(test_dates):
                            outputs.loc[test_mask, "date"] = test_dates
                    elif isinstance(test_data.index, pd.DatetimeIndex):
                        test_dates = test_data.index.values
                        if test_count == len(test_dates):
                            outputs.loc[test_mask, "date"] = test_dates
                    # Also check original_test_data in evaluation_data
                    elif "original_test_data" in group_fit.fit.evaluation_data:
                        orig_test = group_fit.fit.evaluation_data["original_test_data"]
                        if "date" in orig_test.columns:
                            test_dates = orig_test["date"].values
                            if test_count == len(test_dates):
                                outputs.loc[test_mask, "date"] = test_dates
                            elif test_count < len(test_dates):
                                # Use index alignment or fallback to last N dates
                                if hasattr(test_data, "index") and len(test_data) == test_count:
                                    try:
                                        aligned_dates = orig_test.loc[
                                            test_data.index, "date"
                                        ].values
                                        outputs.loc[test_mask, "date"] = aligned_dates
                                    except (KeyError, IndexError):
                                        outputs.loc[test_mask, "date"] = test_dates[-test_count:]
                                else:
                                    outputs.loc[test_mask, "date"] = test_dates[-test_count:]

            # Add group column (both specific and generic)
            outputs[self.group_col] = group
            coefficients[self.group_col] = group
            stats[self.group_col] = group

            # FIX: Also update the generic 'group' column
            # This ensures df[df['group'] == 'USA'] filtering works
            outputs["group"] = group
            coefficients["group"] = group
            stats["group"] = group

            all_outputs.append(outputs)
            all_coefficients.append(coefficients)
            all_stats.append(stats)

        # Check if any outputs were successfully extracted
        if not all_outputs:
            error_summary = "\n\nExtraction failed for all groups. Errors:\n"
            for i, error in enumerate(extraction_errors[:10], 1):
                error_summary += f"  {i}. {error}\n"
            if len(extraction_errors) > 10:
                error_summary += f"  ... and {len(extraction_errors) - 10} more errors\n"

            raise RuntimeError(
                f"extract_outputs() failed: No outputs could be extracted from {len(self.group_fits)} fitted groups.{error_summary}"
            )

        # Print warnings if some (but not all) groups failed
        if extraction_errors:
            error_details = [f"  - {e}" for e in extraction_errors[:5]]
            if len(extraction_errors) > 5:
                error_details.append(f"  ... and {len(extraction_errors) - 5} more errors")
            msg = (
                f"{len(extraction_errors)} group(s) failed during output extraction:\n"
                + "\n".join(error_details)
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

        # Combine all groups (preserve dates if present)
        combined_outputs = pd.concat(all_outputs, ignore_index=True)
        combined_coefficients = pd.concat(all_coefficients, ignore_index=True)
        combined_stats = pd.concat(all_stats, ignore_index=True)

        # Reorder columns for consistent ordering: date first, group second, then core columns
        from py_parsnip.utils.output_ordering import (
            reorder_outputs_columns,
            reorder_coefficients_columns,
            reorder_stats_columns,
        )

        combined_outputs = reorder_outputs_columns(combined_outputs, group_col=self.group_col)
        combined_coefficients = reorder_coefficients_columns(
            combined_coefficients, group_col=self.group_col
        )
        combined_stats = reorder_stats_columns(combined_stats, group_col=self.group_col)

        return combined_outputs, combined_coefficients, combined_stats

    def selected_features(self) -> Dict[str, Dict[str, List[str]]]:
        """Per-group rollup of recipe selection steps.

        Returns ``{group: {index_StepClass: [columns...]}}``.
        """
        out: Dict[str, Dict[str, List[str]]] = {}
        for group, group_fit in self.group_fits.items():
            if hasattr(group_fit, "selected_features"):
                out[str(group)] = group_fit.selected_features()
        return out

    def conformal_predict(
        self,
        new_data: pd.DataFrame,
        alpha: Union[float, list] = 0.05,
        method: str = "auto",
        calibration_data: Optional[pd.DataFrame] = None,
        per_group_calibration: bool = True,
        cv: int = 5,
        gamma: float = 0.005,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Generate conformal prediction intervals for all groups.

        ``method='aci'`` runs adaptive conformal inference per group (``gamma``
        is the online step size; ignored by other methods).

        This method performs per-group conformal prediction by default, where each
        group gets its own calibration set and conformal intervals. This respects
        group-specific patterns and heterogeneity.

        Parameters
        ----------
        new_data : DataFrame
            Test data for predictions with group column
        alpha : float or list of float, default=0.05
            Significance level(s). 0.05 gives 95% prediction intervals.
        method : str, default='auto'
            Conformal method to use (see ModelFit.conformal_predict for options)
        calibration_data : DataFrame, optional
            Separate calibration dataset with group column. If None, automatically
            splits from training data stored in group_fits.
        per_group_calibration : bool, default=True
            If True, each group gets its own calibration set (respects heterogeneity).
            If False, pools calibration data across groups (stronger assumptions).
        cv : int, default=5
            Number of CV folds for cross-validation-based methods (e.g. 'cv+').
            Threaded through to each group's WorkflowFit.conformal_predict so
            behaviour matches the single-fit path.
        **kwargs : dict
            Additional arguments passed to conformal prediction

        Returns
        -------
        DataFrame
            Predictions with conformal intervals and group column:
            - .pred: Point predictions
            - .pred_lower: Lower bound
            - .pred_upper: Upper bound
            - .conf_method: Method used
            - .conf_alpha: Significance level
            - group_col: Group identifier

        Examples
        --------
        Basic per-group conformal prediction:

        >>> from py_workflows import workflow
        >>> from py_parsnip import linear_reg
        >>> from py_recipes import recipe
        >>>
        >>> rec = recipe().step_normalize(all_numeric_predictors())
        >>> wf = workflow().add_recipe(rec).add_model(linear_reg())
        >>> nested_fit = wf.fit_nested(train_data, group_col='store_id')
        >>> preds = nested_fit.conformal_predict(test_data, alpha=0.05)
        >>> # Each store gets its own intervals

        With multiple confidence levels:

        >>> preds = nested_fit.conformal_predict(
        ...     test_data,
        ...     alpha=[0.05, 0.1, 0.2]
        ... )

        Notes
        -----
        **Per-Group vs Pooled Calibration:**
        - per_group_calibration=True (default): Each group has separate coverage.
          Use when groups have different uncertainty patterns.
        - per_group_calibration=False: All groups share calibration data.
          Use when groups are similar and you need more calibration samples.

        **Recipe Preprocessing:**
        - Recipes are applied before conformal calibration
        - Per-group recipes (if used) maintain group-specific transformations
        """
        if self.group_col not in new_data.columns:
            raise ValueError(f"Group column '{self.group_col}' not found in new_data")

        # Delegate to each group's WorkflowFit to handle conformal prediction
        # This automatically handles recipe preprocessing
        if per_group_calibration:
            all_predictions = []

            for group, group_fit in self.group_fits.items():
                # Filter data for this group
                group_data = new_data[new_data[self.group_col] == group].copy()

                if len(group_data) == 0:
                    continue  # Skip groups not in new_data

                # Remove group column before prediction (workflows don't expect it)
                group_data_no_group = group_data.drop(columns=[self.group_col])

                # Get group-specific calibration data if provided
                group_cal_data = None
                if calibration_data is not None:
                    group_cal_data = calibration_data[
                        calibration_data[self.group_col] == group
                    ].copy()
                    if len(group_cal_data) > 0:
                        group_cal_data = group_cal_data.drop(columns=[self.group_col])
                    else:
                        group_cal_data = None

                # Get conformal predictions for this group.
                # Route through the group's WorkflowFit (NOT its inner ModelFit):
                # WorkflowFit.conformal_predict bakes the group recipe before the
                # ModelFit sees the data. Calling group_fit.fit.conformal_predict
                # directly would feed RAW, un-baked data to the model and silently
                # produce wrong intervals for shape-preserving recipes such as
                # step_normalize (finding W3, ultra-review 2026-06-12).
                try:
                    group_preds = group_fit.conformal_predict(
                        group_data_no_group,
                        alpha=alpha,
                        method=method,
                        calibration_data=group_cal_data,
                        cv=cv,
                        **({"gamma": gamma} if method == "aci" else {}),
                        **kwargs,
                    )

                    # Add group columns back
                    group_preds[self.group_col] = group
                    group_preds["group"] = group
                    all_predictions.append(group_preds)

                except Exception as e:
                    warnings.warn(
                        f"Conformal prediction failed for group {group}: {str(e)}. Skipping this group.",
                        UserWarning,
                    )
                    continue

            if len(all_predictions) == 0:
                raise ValueError(
                    "No conformal predictions generated. Check that groups in new_data "
                    "match groups in fitted model and that calibration data is sufficient."
                )

            # Combine predictions from all groups
            return pd.concat(all_predictions, ignore_index=True)

        else:
            # Pooled calibration across groups (less common)
            raise NotImplementedError(
                "Pooled calibration (per_group_calibration=False) is not yet implemented. "
                "Use per_group_calibration=True for group-specific intervals."
            )

    def forecast(
        self,
        horizon: int = None,
        new_data: pd.DataFrame = None,
        conf_level: float = None,
        actual_data: pd.DataFrame = None,
        conf_interval: float = None,
        alpha: float = None,
        h: int = None,
        conf_method: str = None,
        keep_data: bool = False,
        arrange_index: bool = False,
        conf_by_id: str = None,
    ) -> pd.DataFrame:
        """Generate h-step ahead forecasts for all groups.

        Convenience method that generates future dates per group and calls
        each group's WorkflowFit.forecast(). ``actual_data`` and ``new_data``
        are split on ``group_col``. ``h``, ``conf_interval``, and ``alpha``
        match :meth:`WorkflowFit.forecast`.

        Args:
            horizon: Number of steps to forecast per group (must be > 0).
                A phrase is not counted here; each group counts from its own
                last date.
            new_data: Optional exogenous data for future periods. Must have
                a group column matching ``self.group_col`` and ``horizon``
                rows per group.
            conf_level: Optional confidence level for prediction intervals
            actual_data: Optional reference rows, split by group and labeled
                ``.key = "actual"``.
            conf_interval: Alias of ``conf_level``.
            alpha: Two-sided tail; coverage is ``1 - alpha``.
            h: Alias of ``horizon``. An integer is resolved once. A phrase is
                forwarded so each group counts its own steps.
            conf_method: Forwarded to each group fit.
            keep_data: Forwarded to each group fit. Default False.
            arrange_index: Forwarded to each group fit. Default False.
            conf_by_id: Accepted only when it equals ``group_col``. It is not
                stored and is not forwarded (a group fit has no calibration id).

        Returns:
            DataFrame with columns: date, .pred, group_col (and .pred_lower/.pred_upper
            if conf_level is set)

        Raises:
            ValueError: If horizon <= 0, ``conf_by_id`` is not ``group_col``,
                or every group forecast fails

        Examples:
            >>> fcast = nested_fit.forecast(horizon=12)
            >>> fcast = nested_fit.forecast(horizon=6, conf_level=0.95)
        """
        if conf_by_id is not None and conf_by_id != self.group_col:
            raise ValueError(
                "conf_by_id={0!r} does not match group_col={1!r}".format(conf_by_id, self.group_col)
            )
        conf_level = resolve_conf_level(conf_level, conf_interval, alpha)
        phrase_horizon = isinstance(horizon, str) or isinstance(h, str)
        if phrase_horizon:
            if isinstance(h, str) and isinstance(horizon, str):
                forwarded_horizon = horizon
                forwarded_h = h
            elif isinstance(h, str):
                forwarded_horizon = horizon
                forwarded_h = h
            else:
                forwarded_horizon = h
                forwarded_h = horizon
        else:
            if (
                horizon is None
                and h is None
                and new_data is not None
                and self.group_col in getattr(new_data, "columns", [])
            ):
                counts = new_data.groupby(self.group_col).size()
                if int(counts.nunique()) != 1:
                    raise ValueError(
                        "new_data must have the same number of rows in every group "
                        "when horizon is omitted"
                    )
                horizon = int(counts.iloc[0])
            forwarded_horizon = resolve_horizon(horizon, h, None, infer_from_new_data=False)
            forwarded_h = None
        if actual_data is not None and self.group_col not in actual_data.columns:
            raise ValueError("Group column '{0}' not found in actual_data".format(self.group_col))

        all_forecasts = []
        failures = []

        for group, group_fit in self.group_fits.items():
            # Extract group-specific exogenous data if provided
            group_new_data = None
            if new_data is not None:
                if self.group_col not in new_data.columns:
                    raise ValueError(f"Group column '{self.group_col}' not found in new_data")
                group_new_data = new_data[new_data[self.group_col] == group].copy()
                if len(group_new_data) == 0:
                    failures.append(f"{group}: no rows in new_data for this group")
                    continue
                group_new_data = group_new_data.drop(columns=[self.group_col])

            group_actual = None
            if actual_data is not None:
                group_actual = actual_data[actual_data[self.group_col] == group].copy()
                if len(group_actual) == 0:
                    group_actual = None
                else:
                    group_actual = group_actual.drop(columns=[self.group_col])

            try:
                group_fcast = group_fit.forecast(
                    horizon=forwarded_horizon,
                    h=forwarded_h,
                    new_data=group_new_data,
                    conf_level=conf_level,
                    actual_data=group_actual,
                    conf_method=conf_method,
                    keep_data=keep_data,
                    arrange_index=arrange_index,
                )
                group_fcast[self.group_col] = group
                all_forecasts.append(group_fcast)
            except Exception as e:
                failures.append(f"{group}: {e}")
                warnings.warn(
                    f"Forecast failed for group '{group}': {e}",
                    stacklevel=2,
                )
                continue

        if len(all_forecasts) == 0:
            # Ultrareview NEST-FC-EMPTY: empty success-shaped frames hide total
            # failure from callers / MCP. Match single-fit loud failure.
            preview = "; ".join(failures[:3]) if failures else "no group forecasts produced"
            more = f" (+{len(failures) - 3} more)" if len(failures) > 3 else ""
            raise ValueError(
                f"Nested forecast failed for all {len(self.group_fits)} group(s). "
                f"First errors: {preview}{more}. "
                "Multivariate / exogenous models usually need new_data with future "
                "predictor rows for each group."
            )

        if failures:
            warnings.warn(
                f"Nested forecast succeeded for {len(all_forecasts)} group(s) but "
                f"failed for {len(failures)}: {'; '.join(failures[:3])}",
                stacklevel=2,
            )

        return pd.concat(all_forecasts, ignore_index=True)

    def extract_preprocessed_data(self, data: pd.DataFrame, split: str = "train") -> pd.DataFrame:
        """
        Extract preprocessed data showing what the models see after recipe transformations.

        This is useful for inspecting how recipes transform your data, especially with
        per-group preprocessing where each group may have different transformations
        (e.g., different PCA components, different selected features).

        Args:
            data: Original data to preprocess (train or test data with group column)
            split: Which data split this is ("train" or "test") - for informational purposes

        Returns:
            DataFrame with preprocessed data for all groups, including group column

        Examples:
            >>> # Fit nested workflow with per-group preprocessing
            >>> wf = workflow().add_recipe(recipe().step_normalize()).add_model(linear_reg())
            >>> nested_fit = wf.fit_nested(train_data, group_col='country')
            >>>
            >>> # Extract preprocessed training data
            >>> processed_train = nested_fit.extract_preprocessed_data(train_data, split='train')
            >>> print(processed_train.head())
            >>>
            >>> # After evaluation, extract preprocessed test data
            >>> nested_fit = nested_fit.evaluate(test_data)
            >>> processed_test = nested_fit.extract_preprocessed_data(test_data, split='test')
            >>>
            >>> # Compare preprocessing across groups
            >>> for group in processed_train[nested_fit.group_col].unique():
            ...     group_data = processed_train[processed_train[nested_fit.group_col] == group]
            ...     print(f"{group}: mean={group_data['x1'].mean():.4f}, std={group_data['x1'].std():.4f}")
        """
        if self.group_col not in data.columns:
            raise ValueError(f"Group column '{self.group_col}' not found in data")

        # Process each group
        processed_groups = []

        for group in data[self.group_col].unique():
            # Get data for this group
            group_data = data[data[self.group_col] == group].copy()

            # Remove group column before preprocessing (it's metadata, not a predictor)
            group_data_no_group = group_data.drop(columns=[self.group_col])

            # Apply preprocessing based on whether per-group recipes exist
            if self.group_recipes is not None and group in self.group_recipes:
                # Per-group preprocessing: use group-specific recipe
                group_recipe = self.group_recipes[group]
                processed = group_recipe.bake(group_data_no_group)
            elif self.group_fits[group].pre is not None:
                # Shared preprocessing: use the recipe from group_fit
                preprocessor = self.group_fits[group].pre
                if hasattr(preprocessor, "bake"):
                    # It's a PreparedRecipe
                    processed = preprocessor.bake(group_data_no_group)
                else:
                    # It's a formula string - return original data (formula applied during fit/predict)
                    processed = group_data_no_group.copy()
            else:
                # No preprocessing
                processed = group_data_no_group.copy()

            # Add group column back
            processed[self.group_col] = group

            # Add metadata columns if they exist in original data
            for col in ["date", "split"]:
                if col in group_data.columns and col not in processed.columns:
                    processed[col] = group_data[col].values

            processed_groups.append(processed)

        # Combine all groups
        result = pd.concat(processed_groups, ignore_index=True)

        # Add split column if not already present
        if "split" not in result.columns:
            result["split"] = split

        # Reorder columns: date, group_col, then others
        cols = list(result.columns)
        priority_cols = []

        if "date" in cols:
            priority_cols.append("date")
            cols.remove("date")

        if self.group_col in cols:
            priority_cols.append(self.group_col)
            cols.remove(self.group_col)

        final_cols = priority_cols + cols
        result = result[final_cols]

        return result

    def extract_formula(self) -> dict:
        """
        Extract the formula used for each group.

        Returns a dictionary mapping group values to their formulas.
        Useful for understanding what formula was used for each group,
        especially when auto-generated or with per-group preprocessing.

        Returns:
            Dict mapping group values to formula strings

        Examples:
            >>> nested_fit = wf.fit_nested(train_data, group_col='country')
            >>> formulas = nested_fit.extract_formula()
            >>> print(formulas)
            >>> # {'USA': 'sales ~ x1 + x2 + x3', 'UK': 'sales ~ x1 + x2 + x3'}
            >>>
            >>> # Check if all groups use same formula
            >>> if len(set(formulas.values())) == 1:
            ...     print(f"All groups use: {list(formulas.values())[0]}")
        """
        formulas = {}
        for group, group_fit in self.group_fits.items():
            formulas[group] = group_fit.extract_formula()
        return formulas

    def extract_spec_parsnip(self) -> ModelSpec:
        """
        Extract the ModelSpec specification.

        This returns the shared model specification used across all groups.
        The spec is the same for all groups (e.g., linear_reg(), prophet_reg()).

        Returns:
            ModelSpec object

        Examples:
            >>> nested_fit = wf.fit_nested(train_data, group_col='country')
            >>> spec = nested_fit.extract_spec_parsnip()
            >>> print(f"Model type: {spec.model_type}")
            >>> print(f"Engine: {spec.engine}")
        """
        return self.workflow.spec

    def extract_preprocessor(self, group: Optional[str] = None) -> Union[Any, dict]:
        """
        Extract the preprocessor (formula or recipe) for groups.

        Args:
            group: If specified, returns preprocessor for that group only.
                  If None, returns dict mapping all groups to their preprocessors.

        Returns:
            If group is specified: Preprocessor for that group (formula string or PreparedRecipe)
            If group is None: Dict mapping group values to their preprocessors

        Raises:
            ValueError: If specified group not found

        Examples:
            >>> # Get preprocessor for specific group
            >>> usa_preprocessor = nested_fit.extract_preprocessor(group='USA')
            >>> if isinstance(usa_preprocessor, str):
            ...     print(f"USA uses formula: {usa_preprocessor}")
            >>> else:
            ...     print(f"USA uses recipe with {len(usa_preprocessor.steps)} steps")
            >>>
            >>> # Get all preprocessors
            >>> all_preprocessors = nested_fit.extract_preprocessor()
            >>> for group, prep in all_preprocessors.items():
            ...     print(f"{group}: {type(prep).__name__}")
        """
        if group is not None:
            # Return specific group's preprocessor
            if group not in self.group_fits:
                raise ValueError(
                    f"Group '{group}' not found. Available groups: {sorted(self.group_fits.keys())}"
                )
            return self.group_fits[group].extract_preprocessor()
        else:
            # Return dict of all preprocessors
            preprocessors = {}
            for grp, group_fit in self.group_fits.items():
                preprocessors[grp] = group_fit.extract_preprocessor()
            return preprocessors

    def extract_fit_parsnip(self, group: Optional[str] = None) -> Union[ModelFit, dict]:
        """
        Extract the fitted ModelFit object(s) for groups.

        Args:
            group: If specified, returns ModelFit for that group only.
                  If None, returns dict mapping all groups to their ModelFits.

        Returns:
            If group is specified: ModelFit for that group
            If group is None: Dict mapping group values to their ModelFits

        Raises:
            ValueError: If specified group not found

        Examples:
            >>> # Get ModelFit for specific group
            >>> usa_fit = nested_fit.extract_fit_parsnip(group='USA')
            >>> print(f"USA model type: {usa_fit.spec.model_type}")
            >>>
            >>> # Get all ModelFits
            >>> all_fits = nested_fit.extract_fit_parsnip()
            >>> for group, fit in all_fits.items():
            ...     outputs, _, stats = fit.extract_outputs()
            ...     print(f"{group} RMSE: {stats[stats['split']=='test']['rmse'].values[0]:.2f}")
        """
        if group is not None:
            # Return specific group's ModelFit
            if group not in self.group_fits:
                raise ValueError(
                    f"Group '{group}' not found. Available groups: {sorted(self.group_fits.keys())}"
                )
            return self.group_fits[group].extract_fit_parsnip()
        else:
            # Return dict of all ModelFits
            model_fits = {}
            for grp, group_fit in self.group_fits.items():
                model_fits[grp] = group_fit.extract_fit_parsnip()
            return model_fits

    def explain(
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

        Computes SHAP values separately for each group's workflow and combines
        results with group column for comparison across groups.

        Args:
            data: Data to explain (must include group column, unprocessed)
            method: Explainer method ("auto", "tree", "linear", or "kernel")
            background_size: Number of background samples for KernelExplainer
            background: Background sampling strategy ("sample" or "kmeans")
            background_data: Custom background data (overrides background_size)
            check_additivity: Verify SHAP values sum to prediction - base_value

        Returns:
            DataFrame with SHAP values per variable per observation per group.
            Includes "group" column to identify which group each row belongs to.
            Variables are the PREPROCESSED features (after recipe transformation).

        Examples:
            >>> # Fit nested workflow with recipe
            >>> from py_recipes import recipe
            >>> rec = recipe().step_normalize().step_pca(num_comp=5)
            >>> wf = workflow().add_recipe(rec).add_model(linear_reg())
            >>> nested_fit = wf.fit_nested(train_data, group_col='country')
            >>>
            >>> # Compute SHAP for all groups
            >>> shap_df = nested_fit.explain(test_data)
            >>>
            >>> # Compare feature importance across groups
            >>> importance_by_group = shap_df.groupby(["group", "variable"])["abs_shap"].mean()
            >>> print(importance_by_group.unstack())
            >>>
            >>> # Filter to specific group
            >>> usa_shap = shap_df[shap_df["group"] == "USA"]
        """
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

            # Compute SHAP for this group's workflow
            group_shap = group_fit.explain(
                data=group_data_no_group,
                method=method,
                background_size=background_size,
                background=background,
                background_data=background_data,
                check_additivity=check_additivity,
            )

            # Add group column
            group_shap["group"] = group

            all_shap.append(group_shap)

        if len(all_shap) == 0:
            raise ValueError("No matching groups found in data")

        # Combine SHAP values from all groups
        combined_shap = pd.concat(all_shap, ignore_index=True)

        return combined_shap

    def explain_plot(
        self,
        data: pd.DataFrame,
        plot_type: Literal["summary", "waterfall", "force", "dependence", "temporal"] = "summary",
        observation_id: Optional[int] = None,
        feature: Optional[str] = None,
        group: Optional[str] = None,
        method: Literal["auto", "tree", "linear", "kernel"] = "auto",
        **kwargs,
    ):
        """
        Generate SHAP visualization for nested workflow predictions.

        For nested models, can create plots for:
        - All groups combined (default)
        - Single specific group (when group parameter specified)

        Args:
            data: Data to explain (must include group column, unprocessed)
            plot_type: Type of visualization:
                - "summary": Global feature importance
                - "waterfall": Local explanation for single observation
                - "force": Interactive force plot for single observation
                - "dependence": Partial dependence for single feature
                - "temporal": SHAP values over time (requires date column)
            observation_id: Required for waterfall/force plots (observation index)
            feature: Required for dependence plots (preprocessed feature name)
            group: Optional group to filter to (if None, plots all groups)
            method: SHAP explainer method ("auto", "tree", "linear", "kernel")
            **kwargs: Additional arguments passed to plotting function

        Returns:
            matplotlib Figure object (or HTML for force plot with matplotlib=False)

        Examples:
            >>> # Global importance across all groups
            >>> fig = nested_fit.explain_plot(test_data, plot_type="summary")
            >>>
            >>> # Global importance for specific group
            >>> fig = nested_fit.explain_plot(test_data, plot_type="summary", group="USA")
            >>>
            >>> # Explain single prediction
            >>> fig = nested_fit.explain_plot(
            ...     test_data, plot_type="waterfall", observation_id=0
            ... )
            >>>
            >>> # Temporal evolution across groups
            >>> fig = nested_fit.explain_plot(test_data, plot_type="temporal")
        """
        from py_interpret.visualizations import (
            summary_plot,
            waterfall_plot,
            force_plot,
            dependence_plot,
            temporal_plot,
        )

        # Get SHAP values for all groups (or filtered group)
        shap_df = self.explain(data, method=method)

        # Filter to specific group if requested
        if group is not None:
            if group not in self.group_fits:
                raise ValueError(
                    f"Group '{group}' not found in fitted groups. "
                    f"Available groups: {sorted(self.group_fits.keys())}"
                )
            shap_df = shap_df[shap_df["group"] == group]

        # Route to appropriate plot function
        if plot_type == "summary":
            # Extract plot_type_detail if provided (for summary plot variants: beeswarm or bar)
            plot_type_detail = kwargs.pop("plot_type_detail", "beeswarm")
            return summary_plot(shap_df, plot_type=plot_type_detail, **kwargs)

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
            # Extract temporal_plot_type if provided (for temporal plot variants: line, area, bar)
            temporal_plot_type = kwargs.pop("temporal_plot_type", "line")
            return temporal_plot(shap_df, plot_type=temporal_plot_type, **kwargs)

        else:
            raise ValueError(
                f"Unknown plot_type: {plot_type}. "
                f"Must be 'summary', 'waterfall', 'force', 'dependence', or 'temporal'"
            )

    def explain_interactions(
        self,
        data: pd.DataFrame,
        group: Optional[str] = None,
        background_size: int = 100,
        background: Literal["sample", "kmeans"] = "sample",
        background_data: Optional[pd.DataFrame] = None,
    ):
        """
        Compute SHAP interaction values for nested workflow predictions.

        Only works with tree-based models. Returns dict mapping groups to
        interaction arrays, or single array if group specified.

        Args:
            data: Data to explain (must include group column, unprocessed)
            group: Optional specific group to compute interactions for.
                  If None, computes for all groups.
            background_size: Number of background samples
            background: Background sampling strategy ("sample" or "kmeans")
            background_data: Custom background data (optional)

        Returns:
            If group specified: 3D numpy array of shape (n_obs, n_features, n_features)
            If group is None: Dict mapping group names to 3D interaction arrays

        Raises:
            NotImplementedError: If model doesn't support interaction values

        Examples:
            >>> # Compute interactions for all groups
            >>> all_interactions = nested_fit.explain_interactions(test_data)
            >>> usa_interactions = all_interactions['USA']
            >>>
            >>> # Compute for specific group only
            >>> usa_interactions = nested_fit.explain_interactions(
            ...     test_data, group='USA'
            ... )
        """
        if self.group_col not in data.columns:
            raise ValueError(f"Group column '{self.group_col}' not found in data")

        # If specific group requested, compute for that group only
        if group is not None:
            if group not in self.group_fits:
                raise ValueError(
                    f"Group '{group}' not found. Available: {sorted(self.group_fits.keys())}"
                )

            # Filter to group
            group_data = data[data[self.group_col] == group].copy()
            group_data_no_group = group_data.drop(columns=[self.group_col])

            # Compute interactions for this group
            group_fit = self.group_fits[group]
            return group_fit.explain_interactions(
                data=group_data_no_group,
                background_size=background_size,
                background=background,
                background_data=background_data,
            )

        # Otherwise, compute for all groups
        all_interactions = {}

        for group_name, group_fit in self.group_fits.items():
            # Filter data for this group
            group_data = data[data[self.group_col] == group_name].copy()

            if len(group_data) == 0:
                continue  # Skip groups not in data

            # Remove group column
            group_data_no_group = group_data.drop(columns=[self.group_col])

            # Compute interactions for this group
            interactions = group_fit.explain_interactions(
                data=group_data_no_group,
                background_size=background_size,
                background=background,
                background_data=background_data,
            )

            all_interactions[group_name] = interactions

        return all_interactions

    # ------------------------------------------------------------------
    # G13: per-group residual loop
    # ------------------------------------------------------------------

    def get_group_residuals(self) -> Dict[str, pd.Series]:
        """
        Return per-group training residuals extracted from fitted models.

        Residuals are taken from the 'train' split rows of each group's
        ``extract_outputs()[0]`` DataFrame.  This is the lightweight
        alternative to ``fit_residuals()`` when you only need the residual
        series (e.g., to drive ``plot_residuals`` per group without a
        manual loop).

        Returns
        -------
        dict
            Mapping ``{group_value: pd.Series}`` where each Series contains
            the training residuals (``actuals - fitted``) for that group,
            indexed 0-based within the group.  Groups that fail extraction
            are silently skipped and a ``RuntimeWarning`` is issued.

        Examples
        --------
        >>> residuals = nested_fit.get_group_residuals()
        >>> for group, resid in residuals.items():
        ...     print(group, resid.mean())
        """
        result: Dict[str, pd.Series] = {}
        for group, group_fit in self.group_fits.items():
            try:
                outputs, _, _ = group_fit.extract_outputs()
                train_mask = outputs["split"] == "train"
                train_rows = outputs[train_mask]
                if "residuals" in train_rows.columns:
                    resid = train_rows["residuals"].reset_index(drop=True)
                elif "actuals" in train_rows.columns and "fitted" in train_rows.columns:
                    resid = (train_rows["actuals"] - train_rows["fitted"]).reset_index(drop=True)
                else:
                    warnings.warn(
                        f"Group '{group}': cannot compute residuals — "
                        "neither 'residuals' nor 'actuals'/'fitted' columns present.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                result[group] = resid
            except Exception as exc:
                warnings.warn(
                    f"Group '{group}': residual extraction failed — {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        return result

    def fit_residuals(
        self,
        residual_model_spec: Any,
        n_iterations: int = 1,
        verbose: bool = False,
    ) -> "NestedWorkflowFit":
        """
        Fit a stage-2 (residual) model on the training residuals of each group.

        For each group the training residuals ``(actuals - fitted)`` become
        the new target.  The same predictor columns that were present in the
        original training data are used as features.  The stage-2 fits are
        stored in ``self.residual_fits`` (a ``{group: WorkflowFit}`` dict) and
        returned on the updated ``NestedWorkflowFit`` (a new instance — the
        original is unchanged).

        Parameters
        ----------
        residual_model_spec : ModelSpec
            A parsnip model spec (e.g. ``linear_reg()``, ``rand_forest()``)
            to fit on the residuals.  Must have an engine set.
        n_iterations : int, default=1
            Number of sequential residual-fitting rounds.  Each round fits
            ``residual_model_spec`` on the residuals from the *previous* round
            (stage-1 residuals for round 1, stage-2 residuals for round 2, …).
            Predictions from all stages are summed at predict time (boosting
            interpretation).  Currently stored for reference; combined
            prediction is not automated — call ``predict()`` on each stage
            fit and sum manually.
        verbose : bool, default=False
            If True, print per-group fitting progress.

        Returns
        -------
        NestedWorkflowFit
            A new ``NestedWorkflowFit`` with ``.residual_fits`` populated.
            The original instance is unchanged.

        Raises
        ------
        ValueError
            If ``residual_model_spec`` has no engine set, or if no groups
            could be successfully fitted.

        Examples
        --------
        >>> base_fit = wf.fit_nested(train, group_col='region')
        >>> residual_spec = linear_reg().set_engine('sklearn')
        >>> base_fit2 = base_fit.fit_residuals(residual_spec)
        >>> # Per-group residual model available at:
        >>> base_fit2.residual_fits['East'].predict(test_data_east)
        """
        if getattr(residual_model_spec, "engine", None) is None:
            raise ValueError(
                "residual_model_spec must have an engine set "
                "(call .set_engine(...) before passing)."
            )

        # Build a mapping group -> residual workflow fits across iterations
        stage_fits: Dict[str, List[Any]] = {g: [] for g in self.group_fits}

        for iteration in range(n_iterations):
            fitted_in_round: Dict[str, Any] = {}
            errors: List[str] = []

            for group, group_fit in self.group_fits.items():
                try:
                    # Obtain the current residuals
                    if iteration == 0:
                        # Stage-1: residuals from the original base fit
                        outputs, _, _ = group_fit.extract_outputs()
                        train_mask = outputs["split"] == "train"
                        train_rows = outputs[train_mask].copy()
                    else:
                        # Stage-N: residuals from the previous residual fit
                        prev_stage_fit = stage_fits[group][-1]
                        outputs, _, _ = prev_stage_fit.extract_outputs()
                        train_mask = outputs["split"] == "train"
                        train_rows = outputs[train_mask].copy()

                    if "residuals" in train_rows.columns:
                        residuals = train_rows["residuals"].values
                    elif "actuals" in train_rows.columns and "fitted" in train_rows.columns:
                        residuals = (train_rows["actuals"] - train_rows["fitted"]).values
                    else:
                        errors.append(
                            f"Group '{group}' iter {iteration+1}: "
                            "no residual/actuals/fitted columns."
                        )
                        continue

                    # Retrieve original training data for this group
                    train_data = self.group_train_data.get(group)
                    if train_data is None:
                        errors.append(
                            f"Group '{group}' iter {iteration+1}: "
                            "no training data stored (group_train_data missing)."
                        )
                        continue

                    # Determine the outcome column from the base workflow
                    outcome_col = None
                    preprocessor = self.workflow.preprocessor
                    if isinstance(preprocessor, str) and "~" in preprocessor:
                        outcome_col = preprocessor.split("~")[0].strip()
                    else:
                        fit_formula = getattr(group_fit, "formula", None)
                        if isinstance(fit_formula, str) and "~" in fit_formula:
                            outcome_col = fit_formula.split("~")[0].strip()

                    if outcome_col is None:
                        errors.append(
                            f"Group '{group}' iter {iteration+1}: "
                            "cannot determine outcome column from workflow formula."
                        )
                        continue

                    # Build residual training frame: drop the original outcome,
                    # add __residual__ as the new target
                    resid_target = "__residual__"
                    train_no_group = train_data.drop(columns=[self.group_col], errors="ignore")

                    # Keep only rows that survived to the train split
                    if len(residuals) != len(train_no_group):
                        # `train_no_group` is the PRE-mold baked data (group_train_data),
                        # while `residuals` reflects mold()'s own NaN-drop behaviour
                        # inside the base fit — mold() drops ANY row with a NaN in the
                        # outcome/predictor columns, wherever it occurs, not only rows
                        # dropped from the start by step_lag/step_naomit. A blind tail
                        # trim (`.iloc[-n:]`) assumes the dropped row(s) were always
                        # leading, so when a NaN sits mid-series it keeps the wrong
                        # window and silently pairs residual targets with the wrong
                        # predictor rows. Re-mold the SAME data with the SAME formula
                        # the base model was fit on (mold()'s NaN-drop is a pure,
                        # deterministic function of formula + data, and preserves the
                        # original row order/index for surviving rows) to recover
                        # exactly which rows survived, then select those by index.
                        n = len(residuals)
                        fit_formula = getattr(group_fit, "formula", None)
                        aligned = False
                        if fit_formula:
                            try:
                                from py_hardhat import mold

                                remolded = mold(fit_formula, train_no_group)
                                survived_index = remolded.outcomes.index
                                if len(survived_index) == n:
                                    train_no_group = train_no_group.loc[survived_index].copy()
                                    aligned = True
                            except Exception:
                                aligned = False
                        if not aligned:
                            # Fallback: legacy tail trim (only correct when the
                            # dropped rows are leading, e.g. step_lag/step_naomit).
                            train_no_group = train_no_group.iloc[-n:].copy()

                    resid_frame = train_no_group.drop(columns=[outcome_col], errors="ignore").copy()
                    resid_frame[resid_target] = residuals

                    # Fit a simple formula-based workflow on the residuals
                    predictor_cols = [
                        c
                        for c in resid_frame.columns
                        if c != resid_target
                        and not pd.api.types.is_datetime64_any_dtype(resid_frame[c])
                    ]
                    if not predictor_cols:
                        errors.append(
                            f"Group '{group}' iter {iteration+1}: "
                            "no numeric predictor columns after dropping outcome/date."
                        )
                        continue

                    resid_formula = f"{resid_target} ~ " + formula_rhs(predictor_cols)
                    resid_wf = Workflow().add_formula(resid_formula).add_model(residual_model_spec)
                    resid_fit = resid_wf.fit(resid_frame)
                    stage_fits[group].append(resid_fit)
                    fitted_in_round[group] = resid_fit

                    if verbose:
                        print(f"  Group '{group}' iter {iteration+1}: residual fit done.")

                except Exception as exc:
                    errors.append(f"Group '{group}' iter {iteration+1}: {exc}")

            if errors:
                error_summary = "\n".join(f"  - {e}" for e in errors[:5])
                if len(errors) > 5:
                    error_summary += f"\n  ... and {len(errors) - 5} more"
                warnings.warn(
                    f"fit_residuals() iteration {iteration+1}: "
                    f"{len(errors)} group(s) failed:\n{error_summary}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if not any(stage_fits.values()):
            raise ValueError(
                "fit_residuals(): no groups could be successfully fitted. "
                "Check that group_train_data is populated and residual_model_spec "
                "is compatible with the predictor columns."
            )

        # Store the final iteration's residual fits (and all stages) on a new instance.
        # NestedWorkflowFit is a non-frozen @dataclass, so we copy and set extra attrs.
        import copy

        new_self = copy.copy(self)
        # residual_fits: last stage fit per group
        new_self.residual_fits = {g: fits[-1] for g, fits in stage_fits.items() if fits}
        # residual_stage_fits: all stage fits per group (for n_iterations > 1)
        new_self.residual_stage_fits = {g: fits for g, fits in stage_fits.items() if fits}
        if verbose:
            n_ok = sum(1 for fits in stage_fits.values() if fits)
            print(f"fit_residuals() complete: {n_ok} groups fitted.")
        return new_self

    def save_mlflow(
        self,
        path: str,
        conda_env: Optional[Any] = None,
        signature: Optional[Any] = None,
        input_example: Optional[pd.DataFrame] = None,
        registered_model_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save nested workflow (per-group workflows) to MLflow format.

        This method saves all group workflows into a single MLflow model package,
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
            >>> # Fit nested workflow
            >>> wf = workflow().add_formula("sales ~ date").add_model(linear_reg())
            >>> nested_fit = wf.fit_nested(data, group_col="store_id")
            >>>
            >>> # Save nested workflow
            >>> nested_fit.save_mlflow("models/store_workflows")
            >>>
            >>> # Load and predict
            >>> from py_mlflow import load_model
            >>> loaded = load_model("models/store_workflows")
            >>> predictions = loaded.predict(test_data)  # Routes to correct group workflows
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

    def reconcile(
        self,
        hierarchy: Any,
        method: Any,
        new_data: Optional[pd.DataFrame] = None,
        residuals: Optional[pd.DataFrame] = None,
    ) -> Any:
        """Reconcile forecasts from nested (per-group) models to be coherent.

        Applies hierarchical reconciliation so that forecasts at all levels
        of the hierarchy are consistent (children sum to parents).

        Requires the py_reconcile package.

        Args:
            hierarchy: HierarchySpec defining the hierarchical structure.
            method: Reconciliation method (e.g., BottomUp(), MinTrace("ols")).
            new_data: Optional new data to generate forecasts on before
                      reconciling. If None, uses training data predictions.
            residuals: Optional residuals DataFrame for methods that need
                       covariance information (WLS, MinT).

        Returns:
            ReconciliationResults with coherent forecasts.

        Examples:
            >>> from py_reconcile import HierarchySpec, MinTrace
            >>> spec = HierarchySpec.from_groups(data, levels=["region", "store"])
            >>> reconciled = nested_fit.reconcile(
            ...     hierarchy=spec,
            ...     method=MinTrace("ols"),
            ...     new_data=test_data,
            ... )
            >>> assert reconciled.coherence_check()
        """
        import numpy as np

        from py_reconcile import reconcile as _reconcile

        # Generate per-group predictions
        if new_data is not None:
            preds = self.predict(new_data)
        else:
            # G18: warn clearly that in-sample (training) predictions are used.
            # Silently reconciling on training data can be misleading for live
            # forecasting use-cases — the user should normally pass new_data.
            empty_groups = [g for g in self.group_fits if self.group_train_data.get(g) is None]
            warn_msg = (
                "reconcile(): new_data=None — reconciling on in-sample (training) "
                "predictions. Pass new_data= for out-of-sample reconciliation."
            )
            if empty_groups:
                warn_msg += (
                    f" Additionally, {len(empty_groups)} group(s) have no stored "
                    f"training data and will be skipped: {sorted(empty_groups)[:5]}"
                    + (" ..." if len(empty_groups) > 5 else "")
                    + ". These groups will be absent from the reconciled output."
                )
            warnings.warn(warn_msg, UserWarning, stacklevel=2)

            all_preds = []
            for group, group_fit in self.group_fits.items():
                train = self.group_train_data.get(group)
                if train is None:
                    continue
                train_no_group = train.drop(columns=[self.group_col], errors="ignore")
                group_preds = group_fit.predict(train_no_group)
                group_preds[self.group_col] = group
                all_preds.append(group_preds)
            if not all_preds:
                raise ValueError(
                    "reconcile(): new_data=None and no group training data is stored. "
                    "Pass new_data= explicitly."
                )
            preds = pd.concat(all_preds, ignore_index=True)

        # Pivot per-group predictions into series columns matching hierarchy names
        # Each bottom-level series name is derived from group values
        # Build a DataFrame with columns = hierarchy.names
        base_dict = {}
        groups = sorted(self.group_fits.keys())

        # Get outcome column name from the workflow preprocessor.
        # Workflow stores its formula in ``preprocessor`` (a str when added via
        # ``add_formula``); for the recipe path ``preprocessor`` is a Recipe, so
        # derive the outcome from a fitted group blueprint/formula instead.
        outcome_col = None
        preprocessor = self.workflow.preprocessor
        if isinstance(preprocessor, str) and "~" in preprocessor:
            outcome_col = preprocessor.split("~")[0].strip()
        else:
            # Recipe-based (or no) preprocessor: recover the outcome from a
            # fitted group's WorkflowFit, which records the model-fitting
            # formula and the (possibly recipe) fitted preprocessor.
            for group_fit in self.group_fits.values():
                fit_formula = getattr(group_fit, "formula", None)
                if isinstance(fit_formula, str) and "~" in fit_formula:
                    outcome_col = fit_formula.split("~")[0].strip()
                    break
                recipe_outcome = self.workflow._get_outcome_from_recipe(
                    getattr(group_fit, "pre", None)
                )
                if recipe_outcome:
                    outcome_col = recipe_outcome
                    break

        # Build bottom-level columns from per-group predictions
        pred_col = ".pred" if ".pred" in preds.columns else (outcome_col or preds.columns[0])

        for group in groups:
            group_mask = preds[self.group_col] == group
            group_preds = preds.loc[group_mask, pred_col].values
            if group_preds.size == 0:
                # No predictions for this group (e.g. its stored training data
                # was absent under new_data=None, so it was skipped above).
                # Leave it out of base_dict entirely rather than storing a
                # length-0 array: a present-but-empty entry would satisfy the
                # `bn in base_dict` membership check below and slip past the
                # actionable "no matching per-group forecast" guard, only to
                # crash later with an opaque numpy broadcast-shape error when
                # summed against other groups' full-length arrays.
                continue
            # Use group value as series name (bottom-level)
            base_dict[str(group)] = group_preds

        # Build aggregated series using the summing matrix
        n_time = len(next(iter(base_dict.values())))
        bottom_names = list(hierarchy.bottom_names)

        # Map bottom names to prediction arrays.
        #
        # Bottom-level series names from ``HierarchySpec.from_groups`` are the
        # group values joined by "/" (e.g. "East/S1" for levels
        # ["region", "store"]); per-group forecasts are keyed by the single
        # ``group_col`` value (e.g. "S1"). We must therefore bind each bottom
        # series to a group forecast WITHOUT substring matching: a substring
        # test (``key in bn``) lets "S1" match "East/S11" and bind the wrong
        # group's forecasts, yielding coherent-but-WRONG reconciliations.
        #
        # Match policy (exact only):
        #   1. exact full name  (bn == key) -- single-level hierarchies, and
        #      the case where the group_col already holds the full path.
        #   2. exact last path-segment  (bn.split("/")[-1] == key) -- the
        #      multi-level case where the group_col holds only the leaf value.
        # Ambiguous matches (a bottom name matching >1 group key, or a group
        # key claimed by >1 bottom name) and unmatched names both raise.
        bottom_arrays = {}
        for bn in bottom_names:
            if bn in base_dict:
                bottom_arrays[bn] = base_dict[bn]
                continue

            leaf = bn.split("/")[-1]
            exact_matches = [key for key in base_dict if key == leaf]
            if len(exact_matches) > 1:
                # Cannot happen for dict keys (unique), but guard defensively
                # in case base_dict is ever rebuilt from a non-unique source.
                raise ValueError(
                    f"Hierarchy bottom-level series '{bn}' matches multiple "
                    f"per-group forecasts {exact_matches}. The mapping from "
                    f"hierarchy bottom_names to fitted group values (group "
                    f"column '{self.group_col}') is ambiguous; rename so each "
                    f"bottom series maps to exactly one group."
                )
            if exact_matches:
                bottom_arrays[bn] = base_dict[exact_matches[0]]
            else:
                # No per-group forecast matches this bottom-level series.
                # Silently zero-filling would produce coherent-but-wrong
                # forecasts, so fail loudly with actionable detail.
                raise ValueError(
                    f"Hierarchy bottom-level series '{bn}' has no matching "
                    f"per-group forecast. Available group forecasts: "
                    f"{sorted(base_dict.keys())}. Ensure the hierarchy's "
                    f"bottom_names align with the fitted group values "
                    f"(group column '{self.group_col}')."
                )

        # Reject the inverse ambiguity: a single group forecast claimed by more
        # than one bottom-level series (e.g. group "S1" matched by both "S1"
        # and "East/S1"). Binding it twice would duplicate one series'
        # forecast across two coherent slots and silently misreconcile.
        claimed: Dict[str, List[str]] = {}
        for bn in bottom_names:
            arr = bottom_arrays[bn]
            for key, val in base_dict.items():
                if val is arr:
                    claimed.setdefault(key, []).append(bn)
                    break
        duplicates = {key: names for key, names in claimed.items() if len(names) > 1}
        if duplicates:
            raise ValueError(
                f"Per-group forecast(s) bound to multiple hierarchy "
                f"bottom-level series: {duplicates}. Each fitted group "
                f"(group column '{self.group_col}') must map to exactly one "
                f"bottom series; rename the hierarchy bottom_names so the "
                f"mapping is one-to-one."
            )

        # Build full base forecast DataFrame
        for i, name in enumerate(hierarchy.names):
            s_row = hierarchy.S[i]
            vals = np.zeros(n_time)
            for j, bn in enumerate(bottom_names):
                vals += s_row[j] * bottom_arrays[bn]
            base_dict[name] = vals

        base_df = pd.DataFrame({name: base_dict[name] for name in hierarchy.names})

        return _reconcile(
            base_forecasts=base_df,
            hierarchy=hierarchy,
            method=method,
            residuals=residuals,
        )
