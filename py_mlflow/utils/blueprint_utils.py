"""
Blueprint serialization utilities for MLflow.

Handles serialization and deserialization of hardhat Blueprint objects.
Since formulaic's ModelSpec is fully picklable (unlike patsy's DesignInfo),
Blueprint objects can now be directly pickled without complex workarounds.

This greatly simplifies the serialization logic that was previously needed
to extract metadata and reconstruct DesignInfo from synthetic data.
"""

import json
import pickle
import warnings
from typing import Dict, Any
from py_hardhat.blueprint import Blueprint


def extract_blueprint_metadata(blueprint: Blueprint) -> Dict[str, Any]:
    """
    Extract serializable metadata from a Blueprint.

    Since formulaic's ModelSpec is picklable, we can include it directly
    in the metadata (unlike patsy's DesignInfo which required complex workarounds).

    Args:
        blueprint: Blueprint object to extract metadata from

    Returns:
        Dict containing serializable blueprint metadata:
        - formula: Formula string (e.g., "y ~ x1 + x2")
        - roles: Dict mapping role names to column lists
        - factor_levels: Dict mapping categorical columns to their levels
        - column_order: Ordered list of predictor column names
        - ptypes: Dict mapping column names to pandas dtype strings
        - intercept: Whether intercept was included
        - indicators: Categorical encoding strategy
        - model_spec_state: Minimal state from ModelSpec (if present)
        - outcome_spec_state: Minimal state from outcome ModelSpec (if present)

    Examples:
        >>> blueprint = Blueprint(
        ...     formula="y ~ x1 + x2",
        ...     roles={"outcome": ["y"], "predictor": ["x1", "x2"]},
        ...     factor_levels={},
        ...     column_order=["x1", "x2"],
        ...     ptypes={"x1": "float64", "x2": "float64"},
        ...     intercept=True,
        ...     indicators="traditional",
        ...     model_spec=None,
        ...     outcome_spec=None
        ... )
        >>> metadata = extract_blueprint_metadata(blueprint)
        >>> metadata['formula']
        'y ~ x1 + x2'
    """
    # Extract ModelSpec info (for debugging/inspection - actual spec is pickled separately)
    model_spec_state = None
    if blueprint.model_spec is not None:
        try:
            model_spec_state = {
                "column_names": (
                    list(blueprint.model_spec.column_names)
                    if hasattr(blueprint.model_spec, "column_names")
                    else None
                ),
                "formula": (
                    str(blueprint.model_spec.formula)
                    if hasattr(blueprint.model_spec, "formula")
                    else None
                ),
            }
        except Exception as e:
            warnings.warn(f"Failed to extract model_spec metadata: {e}")
            model_spec_state = None

    outcome_spec_state = None
    if blueprint.outcome_spec is not None:
        try:
            outcome_spec_state = {
                "column_names": (
                    list(blueprint.outcome_spec.column_names)
                    if hasattr(blueprint.outcome_spec, "column_names")
                    else None
                ),
                "formula": (
                    str(blueprint.outcome_spec.formula)
                    if hasattr(blueprint.outcome_spec, "formula")
                    else None
                ),
            }
        except Exception as e:
            warnings.warn(f"Failed to extract outcome_spec metadata: {e}")
            outcome_spec_state = None

    # Create metadata dict with all serializable fields
    # Convert frozen types (MappingProxyType, tuple) back to plain dicts/lists for JSON
    def _to_serializable(obj):
        """Recursively convert MappingProxyType/tuple to dict/list for JSON."""
        from types import MappingProxyType

        if isinstance(obj, MappingProxyType):
            return {k: _to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, tuple):
            return [_to_serializable(v) for v in obj]
        elif isinstance(obj, dict):
            return {k: _to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_to_serializable(v) for v in obj]
        return obj

    blueprint_dict = {
        "formula": blueprint.formula,
        "roles": _to_serializable(blueprint.roles),
        "factor_levels": _to_serializable(blueprint.factor_levels),
        "column_order": _to_serializable(blueprint.column_order),
        "ptypes": _to_serializable(blueprint.ptypes),
        "intercept": blueprint.intercept,
        "indicators": blueprint.indicators,
        "model_spec": model_spec_state,
        "outcome_spec": outcome_spec_state,
    }

    return blueprint_dict


def reconstruct_blueprint(
    metadata: Dict[str, Any], model_spec=None, outcome_spec=None
) -> Blueprint:
    """
    Reconstruct a Blueprint from serialized metadata.

    Since formulaic's ModelSpec is picklable, we can simply pass the
    unpickled specs directly (no need for complex reconstruction from synthetic data).

    Args:
        metadata: Dict containing blueprint metadata (from extract_blueprint_metadata)
        model_spec: Optional formulaic ModelSpec (from pickle)
        outcome_spec: Optional formulaic ModelSpec for outcomes (from pickle)

    Returns:
        Reconstructed Blueprint object

    Examples:
        >>> metadata = {
        ...     'formula': 'y ~ x1 + x2',
        ...     'roles': {'outcome': ['y'], 'predictor': ['x1', 'x2']},
        ...     'factor_levels': {},
        ...     'column_order': ['x1', 'x2'],
        ...     'ptypes': {'x1': 'float64', 'x2': 'float64'},
        ...     'intercept': True,
        ...     'indicators': 'traditional',
        ...     'model_spec': None,
        ...     'outcome_spec': None
        ... }
        >>> blueprint = reconstruct_blueprint(metadata)
        >>> blueprint.formula
        'y ~ x1 + x2'
    """
    return Blueprint(
        formula=metadata["formula"],
        roles=metadata["roles"],
        factor_levels=metadata["factor_levels"],
        column_order=metadata["column_order"],
        ptypes=metadata["ptypes"],
        intercept=metadata.get("intercept", True),
        indicators=metadata.get("indicators", "traditional"),
        model_spec=model_spec,
        outcome_spec=outcome_spec,
    )


def save_blueprint(blueprint: Blueprint, path: str) -> None:
    """
    Save blueprint directly using pickle.

    Since formulaic's ModelSpec is fully picklable, we can pickle
    the entire Blueprint without any workarounds.

    Args:
        blueprint: Blueprint object to save
        path: Path to pickle file where blueprint will be saved

    Examples:
        >>> save_blueprint(blueprint, "model/blueprint.pkl")
    """
    with open(path, "wb") as f:
        pickle.dump(blueprint, f)


def load_blueprint(path: str, trusted_dir: str = None) -> Blueprint:
    """
    Load blueprint from pickle file.

    WARNING: Only load blueprints from trusted sources. Pickle deserialization
    can execute arbitrary code. For untrusted sources, use
    load_blueprint_metadata() which reads JSON and is safe.

    Args:
        path: Path to pickle file containing blueprint
        trusted_dir: Optional directory that ``path`` must reside within.
            Pass this when ``path`` originates from user input or an
            untrusted source to prevent path-traversal attacks.

    Returns:
        Blueprint object

    Raises:
        ValueError: If ``trusted_dir`` is provided and ``path`` escapes it.

    Examples:
        >>> blueprint = load_blueprint("model/blueprint.pkl")
        >>> # With directory lock (recommended when path comes from external input):
        >>> blueprint = load_blueprint(user_path, trusted_dir="/var/app/models")
    """
    from pathlib import Path as _Path

    p = _Path(path)
    if trusted_dir is not None:
        td = _Path(trusted_dir)
        try:
            p.resolve().relative_to(td.resolve())
        except ValueError:
            raise ValueError(
                f"Blueprint path '{path}' escapes the trusted directory "
                f"'{trusted_dir}'. Refusing to load."
            )
    with open(p, "rb") as f:
        return pickle.load(f)


def save_blueprint_metadata(blueprint: Blueprint, path: str) -> None:
    """
    Save blueprint metadata to a JSON file (without ModelSpec).

    This is useful for inspection or when you need a human-readable
    representation of the blueprint. Note that the ModelSpec is not
    included in the JSON (use save_blueprint for full serialization).

    Args:
        blueprint: Blueprint object to save
        path: Path to JSON file where metadata will be saved

    Examples:
        >>> save_blueprint_metadata(blueprint, "model/blueprint.json")
    """
    metadata = extract_blueprint_metadata(blueprint)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def load_blueprint_metadata(path: str) -> Blueprint:
    """
    Load blueprint metadata from a JSON file and reconstruct Blueprint.

    Note: This does NOT restore the ModelSpec (use load_blueprint for full restoration).
    The returned Blueprint will have model_spec=None and outcome_spec=None.

    Args:
        path: Path to JSON file containing blueprint metadata

    Returns:
        Reconstructed Blueprint object (without ModelSpec)

    Examples:
        >>> blueprint = load_blueprint_metadata("model/blueprint.json")
    """
    with open(path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return reconstruct_blueprint(metadata)
