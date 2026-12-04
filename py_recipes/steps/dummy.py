"""
Step for creating dummy variables from categorical columns

Wraps sklearn OneHotEncoder for creating indicator variables.
"""

import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Union, Callable

import numpy as np
import pandas as pd

_CONTRASTS = ("treatment", "sum", "helmert", "poly")
_POLY_SUFFIX = ("L", "Q", "C")


@dataclass
class StepDummy:
    """
    Create dummy variables from categorical columns.

    Converts categorical variables to numeric using one-hot encoding.

    Attributes:
        columns: Categorical columns to encode (list of strings or selector function)
        one_hot: Use one-hot encoding (True) or integer encoding (False)
    """

    columns: Union[List[str], Callable]
    one_hot: bool = True
    contrasts: str = "treatment"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepDummy":
        """
        Fit encoder to training data.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepDummy with fitted encoder
        """
        from sklearn.preprocessing import OneHotEncoder, LabelEncoder
        from py_recipes.selectors import resolve_selector

        if self.contrasts not in _CONTRASTS:
            raise ValueError(
                "step_dummy contrasts must be one of " f"{list(_CONTRASTS)}; got {self.contrasts!r}"
            )

        # Resolve selector to column list
        if callable(self.columns):
            cols = resolve_selector(self.columns, data)
        elif self.columns is None:
            # None means "all nominal columns" - select object/category dtypes
            cols = [
                col
                for col in data.columns
                if data[col].dtype == "object" or str(data[col].dtype) == "category"
            ]
        else:
            cols = self.columns

        # Filter to existing columns (cols is guaranteed to be a list now)
        existing_cols = [col for col in cols if col in data.columns]

        # Exclude datetime columns (cannot be dummy encoded)
        existing_cols = [
            c for c in existing_cols if not pd.api.types.is_datetime64_any_dtype(data[c])
        ]

        if len(existing_cols) == 0:
            return PreparedStepDummy(
                columns=[],
                encoder=None,
                one_hot=self.one_hot,
                feature_names=[],
                contrasts=self.contrasts,
            )

        if self.contrasts != "treatment":
            coding, feature_names = _fit_contrasts(data, existing_cols, self.contrasts)
            return PreparedStepDummy(
                columns=existing_cols,
                encoder=None,
                one_hot=False,
                feature_names=feature_names,
                contrasts=self.contrasts,
                coding=coding,
            )

        if self.one_hot:
            # One-hot encoding
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            encoder.fit(data[existing_cols])

            # Get feature names (sanitize spaces to underscores for formula compatibility)
            feature_names = []
            for i, col in enumerate(existing_cols):
                categories = encoder.categories_[i]
                for cat in categories:
                    name = f"{col}_{cat}".replace(" ", "_")
                    feature_names.append(name)
        else:
            # Label encoding (integer encoding)
            encoder = {}
            for col in existing_cols:
                le = LabelEncoder()
                le.fit(data[col])
                encoder[col] = le
            feature_names = existing_cols

        return PreparedStepDummy(
            columns=existing_cols,
            encoder=encoder,
            one_hot=self.one_hot,
            feature_names=feature_names,
            contrasts=self.contrasts,
        )


@dataclass
class PreparedStepDummy:
    """
    Fitted dummy encoding step.

    Attributes:
        columns: Columns to encode
        encoder: Fitted sklearn encoder(s)
        one_hot: Whether using one-hot encoding
        feature_names: Names of created features
    """

    columns: List[str]
    encoder: Any
    one_hot: bool
    feature_names: List[str]
    contrasts: str = "treatment"
    coding: Optional[Dict[str, Tuple[List[Any], np.ndarray]]] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted encoder to new data.

        Args:
            data: Data to transform

        Returns:
            DataFrame with dummy columns added and original columns removed
        """
        if (self.encoder is None and not self.coding) or len(self.columns) == 0:
            return data.copy()

        result = data.copy()

        if self.contrasts != "treatment" and self.coding:
            return _bake_contrasts(result, self.columns, self.coding, self.feature_names)

        if self.one_hot:
            # One-hot encoding. OneHotEncoder(handle_unknown='ignore') silently
            # emits an all-zero row for a category unseen at prep time, so warn
            # here the same way the label-encoding branch below already does.
            encoded = self.encoder.transform(result[self.columns])
            for i, col in enumerate(self.columns):
                categories = self.encoder.categories_[i]
                unseen_mask = ~result[col].isin(categories)
                if unseen_mask.any():
                    unseen = sorted(set(result[col][unseen_mask].astype(str)))
                    warnings.warn(
                        f"step_dummy: column '{col}' contains categories unseen "
                        f"at prep time {unseen[:5]}; one-hot encoding them as all-zero.",
                        UserWarning,
                    )
            encoded_df = pd.DataFrame(encoded, columns=self.feature_names, index=result.index)

            # Remove original columns and add encoded ones
            result = result.drop(columns=self.columns)
            result = pd.concat([result, encoded_df], axis=1)
        else:
            # Label encoding. sklearn's LabelEncoder has no handle_unknown, so
            # map via the fitted classes_ and send unseen categories to -1
            # instead of crashing at predict time on new data.
            for col in self.columns:
                le = self.encoder[col]
                mapping = {cls: code for code, cls in enumerate(le.classes_)}
                encoded = result[col].map(mapping)
                if encoded.isna().any():
                    unseen = sorted(set(result[col][encoded.isna()].astype(str)))
                    warnings.warn(
                        f"step_dummy: column '{col}' contains categories unseen "
                        f"at prep time {unseen[:5]}; encoding them as -1.",
                        UserWarning,
                    )
                result[col] = encoded.fillna(-1).astype(int)

        return result


def _column_levels(series: pd.Series) -> List[Any]:
    """Category order matches an ordered or unordered Categorical, else sorted uniques."""
    if isinstance(series.dtype, pd.CategoricalDtype):
        return list(series.cat.categories)
    observed = series.dropna().unique().tolist()
    return sorted(observed, key=lambda value: (str(type(value)), str(value)))


def _contrast_matrix(n_levels: int, kind: str) -> np.ndarray:
    """Return an (n_levels, n_levels - 1) coding matrix matching R's contr.*."""
    if n_levels < 2:
        raise ValueError(f"step_dummy contrasts={kind!r} needs at least 2 levels; got {n_levels}")
    width = n_levels - 1
    if kind == "sum":
        matrix = np.zeros((n_levels, width), dtype=float)
        for column in range(width):
            matrix[column, column] = 1.0
        matrix[-1, :] = -1.0
        return matrix
    if kind == "helmert":
        matrix = np.zeros((n_levels, width), dtype=float)
        for column in range(width):
            matrix[: column + 1, column] = -1.0
            matrix[column + 1, column] = float(column + 1)
        return matrix
    scores = np.arange(1, n_levels + 1, dtype=float)
    scores = scores - scores.mean()
    powers = np.column_stack([scores**power for power in range(1, n_levels)])
    orthogonal, _r = np.linalg.qr(powers)
    for column in range(orthogonal.shape[1]):
        if orthogonal[-1, column] < 0:
            orthogonal[:, column] *= -1.0
    return orthogonal


def _poly_suffix(index: int) -> str:
    if index < len(_POLY_SUFFIX):
        return _POLY_SUFFIX[index]
    return f"^{index + 1}"


def _fit_contrasts(
    data: pd.DataFrame, columns: List[str], kind: str
) -> Tuple[Dict[str, Tuple[List[Any], np.ndarray]], List[str]]:
    coding: Dict[str, Tuple[List[Any], np.ndarray]] = {}
    feature_names: List[str] = []
    for col in columns:
        series = data[col]
        if kind == "poly":
            ordered = isinstance(series.dtype, pd.CategoricalDtype) and bool(series.cat.ordered)
            if not ordered:
                raise ValueError(
                    f"step_dummy(contrasts='poly') requires an ordered categorical; "
                    f"'{col}' is not ordered"
                )
        levels = _column_levels(series)
        matrix = _contrast_matrix(len(levels), kind)
        coding[col] = (levels, matrix)
        if kind == "poly":
            feature_names.extend(f"{col}_{_poly_suffix(i)}" for i in range(matrix.shape[1]))
        else:
            feature_names.extend(f"{col}_{level}".replace(" ", "_") for level in levels[:-1])
    return coding, feature_names


def _bake_contrasts(
    result: pd.DataFrame,
    columns: List[str],
    coding: Dict[str, Tuple[List[Any], np.ndarray]],
    feature_names: List[str],
) -> pd.DataFrame:
    frames = []
    pending_names = iter(feature_names)
    for col in columns:
        levels, matrix = coding[col]
        names = [next(pending_names) for _ in range(matrix.shape[1])]
        lookup = {level: row for row, level in enumerate(levels)}
        coded = np.zeros((len(result), matrix.shape[1]), dtype=float)
        unseen = []
        for position, value in enumerate(result[col].tolist()):
            row = lookup.get(value)
            if row is None:
                unseen.append(value)
                continue
            coded[position, :] = matrix[row, :]
        if unseen:
            shown = sorted({str(value) for value in unseen})[:5]
            warnings.warn(
                f"step_dummy: column '{col}' contains categories unseen "
                f"at prep time {shown}; contrast-coding them as zero.",
                UserWarning,
            )
        frames.append(pd.DataFrame(coded, columns=names, index=result.index))
    encoded = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=result.index)
    kept = result.drop(columns=columns)
    return pd.concat([kept, encoded], axis=1)
