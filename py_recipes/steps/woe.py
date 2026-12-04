"""
Step for Weight of Evidence (WoE) encoding.

Custom implementation of WoE encoding for binary classification targets.
WoE = ln(% of events / % of non-events) for each category.
"""

from dataclasses import dataclass
from typing import List, Dict, Union, Optional, Callable
import pandas as pd
import numpy as np
import warnings


@dataclass
class StepWoe:
    """
    Weight of Evidence encoding for categorical columns with binary targets.

    WoE measures the predictive power of each category for a binary outcome.
    Categories with positive WoE have more events than expected; negative WoE
    means fewer events than expected.

    Attributes:
        columns: Columns to encode. Can be:
            - str: single column name
            - List[str]: list of column names
            - Callable: selector function
        outcome: Name of the binary target column (required, must be 0/1)
        min_bin_size: Minimum observations per category (smaller bins merged to "Other")
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    columns: Union[str, List[str], Callable[[pd.DataFrame], List[str]]]
    outcome: str
    min_bin_size: int = 10

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepWoe":
        """
        Compute WoE values from training data.

        Args:
            data: Training data (must include binary outcome column)
            training: Whether this is training data

        Returns:
            PreparedStepWoe with computed WoE mappings
        """
        from py_recipes.selectors import resolve_selector

        cols = resolve_selector(self.columns, data)

        if self.outcome not in data.columns:
            raise ValueError(
                f"Outcome column '{self.outcome}' not found in data. "
                f"Available columns: {list(data.columns)}"
            )

        target = data[self.outcome]
        unique_vals = target.dropna().unique()
        if not set(unique_vals).issubset({0, 1}):
            raise ValueError(
                f"WoE requires a binary target (0/1). "
                f"Found unique values: {sorted(unique_vals)}"
            )

        total_events = target.sum()
        total_non_events = len(target) - total_events

        if total_events == 0 or total_non_events == 0:
            raise ValueError(
                "WoE requires both classes present in the target. "
                f"Events: {total_events}, Non-events: {total_non_events}"
            )

        woe_mappings: Dict[str, Dict] = {}

        for col in cols:
            mapping = self._compute_woe(data[col], target, total_events, total_non_events)
            woe_mappings[col] = mapping

        return PreparedStepWoe(
            columns=cols,
            woe_mappings=woe_mappings,
            outcome=self.outcome,
        )

    def _compute_woe(
        self,
        feature: pd.Series,
        target: pd.Series,
        total_events: int,
        total_non_events: int,
    ) -> Dict:
        """Compute WoE for a single feature."""
        # Group small categories into "Other"
        value_counts = feature.value_counts()
        small_cats = value_counts[value_counts < self.min_bin_size].index.tolist()

        feature_clean = feature.copy()
        if small_cats:
            feature_clean = feature_clean.replace(small_cats, "_Other_")

        mapping = {}
        for cat in feature_clean.dropna().unique():
            mask = feature_clean == cat
            events = target[mask].sum()
            non_events = mask.sum() - events

            # Laplace smoothing to avoid log(0)
            dist_events = (events + 0.5) / (total_events + 1)
            dist_non_events = (non_events + 0.5) / (total_non_events + 1)

            woe_val = np.log(dist_events / dist_non_events)
            mapping[cat] = woe_val

        # Map original small categories to the _Other_ value
        if small_cats and "_Other_" in mapping:
            other_woe = mapping["_Other_"]
            for cat in small_cats:
                mapping[cat] = other_woe

        return mapping


@dataclass
class PreparedStepWoe:
    """
    Fitted WoE encoding step.

    Attributes:
        columns: Columns to encode
        woe_mappings: Dict mapping column names to {category: woe_value} dicts
        outcome: Name of the outcome column
    """

    columns: List[str]
    woe_mappings: Dict[str, Dict]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply WoE encoding to new data.

        Unseen categories are mapped to 0.0 (neutral WoE).

        Args:
            data: Data to transform

        Returns:
            DataFrame with WoE-encoded columns
        """
        result = data.copy()

        for col in self.columns:
            if col not in result.columns:
                continue

            mapping = self.woe_mappings.get(col, {})
            result[col] = result[col].map(mapping).fillna(0.0)

        return result
