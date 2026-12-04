"""
Engine Registry: Pluggable backend system for models

The engine registry allows different computational backends to be registered
for each model type. For example:
- linear_reg + sklearn → LinearRegression
- linear_reg + statsmodels → OLS
- rand_forest + sklearn → RandomForestRegressor

This uses a decorator pattern for clean registration.
"""

from typing import Any, Dict, Literal, Mapping, Tuple, Type
from abc import ABC, abstractmethod
import warnings
import pandas as pd

from py_parsnip.model_spec import ModelSpec, ModelFit
from py_parsnip.utils.inner_parallel import resolve_ensemble_n_jobs
from py_hardhat import MoldedData

# Global registry: (model_type, engine) → Engine class
ENGINE_REGISTRY: Dict[Tuple[str, str], Type["Engine"]] = {}

# Mapping of engine prefixes to their parallelism parameter names
# Used by inner_n_jobs feature to control model-level parallelism
ENGINE_PARALLEL_PARAMS: Dict[str, str] = {
    "xgboost": "n_jobs",
    "lightgbm": "num_threads",
    "catboost": "thread_count",
    "sklearn": "n_jobs",
    "skforecast": "n_jobs",
}


def get_engine_parallel_param(engine_name: str) -> str:
    """
    Get the parallelism parameter name for an engine.

    Args:
        engine_name: Full engine name (e.g., "xgboost", "sklearn_rand_forest")

    Returns:
        Parameter name (e.g., "n_jobs", "num_threads") or "n_jobs" as default

    Example:
        >>> get_engine_parallel_param("xgboost")
        'n_jobs'
        >>> get_engine_parallel_param("lightgbm")
        'num_threads'
        >>> get_engine_parallel_param("sklearn_rand_forest")
        'n_jobs'
    """
    # Check exact match first
    if engine_name in ENGINE_PARALLEL_PARAMS:
        return ENGINE_PARALLEL_PARAMS[engine_name]

    # Check prefix match (e.g., "sklearn_rand_forest" → "sklearn")
    for prefix, param in ENGINE_PARALLEL_PARAMS.items():
        if engine_name.startswith(prefix):
            return param

    # Default to n_jobs (most common)
    return "n_jobs"


class Engine(ABC):
    """
    Abstract base class for model engines.

    Each engine must implement:
    - fit(): Fit model to molded data
    - predict(): Make predictions on forged data
    - extract_outputs(): Extract standardized three-DataFrame output
    - translate_params(): Translate tidymodels params → engine params
    """

    # Parameter mapping: tidymodels name → engine name
    # Override in subclasses
    param_map: Dict[str, str] = {}

    @abstractmethod
    def fit(self, spec: ModelSpec, molded: MoldedData) -> Dict[str, Any]:
        """
        Fit model to molded data.

        Args:
            spec: ModelSpec with model configuration
            molded: MoldedData with outcomes and predictors

        Returns:
            Dict containing fitted model and metadata
        """

    @abstractmethod
    def predict(
        self,
        fit: ModelFit,
        molded: MoldedData,
        type: Literal["numeric", "class", "prob", "conf_int"],
    ) -> pd.DataFrame:
        """
        Make predictions on forged data.

        Args:
            fit: ModelFit with fitted model
            molded: MoldedData with predictors
            type: Prediction type

        Returns:
            DataFrame with predictions
        """

    @abstractmethod
    def extract_outputs(self, fit: ModelFit) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Extract standardized three-DataFrame output.

        Args:
            fit: ModelFit with fitted model

        Returns:
            Tuple of (model_outputs, coefficients, stats)
        """

    @classmethod
    def _validate_extract_outputs(
        cls,
        outputs: pd.DataFrame,
        coefficients: pd.DataFrame,
        stats: pd.DataFrame,
        engine_label: str = "",
        warn: bool = True,
    ) -> list:
        """
        Check the three-DataFrame contract and return a list of issues.

        Each issue is also emitted as a ``UserWarning`` (when ``warn`` is
        True) so callers who do not inspect the return value still see the
        problem. This method is **warn-only**: it never raises, even when
        the inputs are malformed (e.g. ``None`` or non-DataFrame values), so
        it is safe to call from the production ``ModelFit.extract_outputs()``
        path. A malformed-input case is reported as an issue, not an
        exception.

        Expected columns:

        * **outputs** — at least one of: ``actuals``, ``fitted``,
          ``residuals``, ``split``, ``model``
        * **coefficients** — (``variable`` OR ``term``) AND
          (``coefficient`` OR ``estimate``)
        * **stats** — ``metric`` AND ``value``

        Args:
            outputs: Observation-level DataFrame
            coefficients: Model parameter DataFrame
            stats: Model-level metrics DataFrame
            engine_label: Optional label for clearer messages
            warn: When True (default), each issue is also emitted as a
                ``UserWarning``. Set False to collect issues silently.

        Returns:
            List of issue description strings (empty if all valid).
        """
        prefix = f"[{engine_label}] " if engine_label else ""
        issues: list = []

        def _emit(msg: str) -> None:
            issues.append(msg)
            if warn:
                warnings.warn(msg, UserWarning, stacklevel=3)

        def _columns(df: Any, name: str):
            """Return the column set of ``df``, or None if it is not a
            DataFrame-like object. Records a contract issue when the type
            is wrong but never raises."""
            if df is None:
                return None
            cols = getattr(df, "columns", None)
            if cols is None:
                _emit(
                    f"{prefix}extract_outputs() '{name}' is not a DataFrame "
                    f"(got {type(df).__name__})."
                )
                return None
            try:
                return list(cols)
            except Exception:
                return None

        def _is_nonempty(df: Any) -> bool:
            try:
                return df is not None and len(df) > 0
            except Exception:
                return False

        # --- outputs ---
        output_cols = _columns(outputs, "outputs")
        if output_cols is not None and _is_nonempty(outputs):
            expected_output_cols = {"actuals", "fitted", "residuals", "split", "model"}
            present = set(output_cols) & expected_output_cols
            if not present:
                _emit(
                    f"{prefix}extract_outputs() 'outputs' DataFrame has none of "
                    f"the expected columns {sorted(expected_output_cols)}. "
                    f"Found: {sorted(output_cols)}"
                )

        # --- coefficients ---
        coef_cols = _columns(coefficients, "coefficients")
        if coef_cols is not None and _is_nonempty(coefficients):
            has_var = "variable" in coef_cols or "term" in coef_cols
            has_coef = "coefficient" in coef_cols or "estimate" in coef_cols
            missing = []
            if not has_var:
                missing.append("'variable' or 'term'")
            if not has_coef:
                missing.append("'coefficient' or 'estimate'")
            if missing:
                _emit(
                    f"{prefix}extract_outputs() 'coefficients' DataFrame is missing "
                    f"{', '.join(missing)}. Found: {sorted(coef_cols)}"
                )

        # --- stats ---
        stats_cols = _columns(stats, "stats")
        if stats_cols is not None and _is_nonempty(stats):
            missing_stat = []
            if "metric" not in stats_cols:
                missing_stat.append("'metric'")
            if "value" not in stats_cols:
                missing_stat.append("'value'")
            if missing_stat:
                _emit(
                    f"{prefix}extract_outputs() 'stats' DataFrame is missing "
                    f"{', '.join(missing_stat)}. Found: {sorted(stats_cols)}"
                )

        return issues

    def translate_params(self, params: Mapping[str, Any]) -> Dict[str, Any]:
        """
        Translate tidymodels params to engine-specific params.

        Args:
            params: Tidymodels-style parameters

        Returns:
            Engine-specific parameters

        Example:
            >>> # For sklearn Ridge:
            >>> params = {"penalty": 0.1, "mixture": 0.5}
            >>> translated = engine.translate_params(params)
            >>> # {"alpha": 0.1, "l1_ratio": 0.5}
        """
        translated = {}
        for key, value in params.items():
            # Use param_map if available, otherwise keep original name
            engine_key = self.param_map.get(key, key)
            translated[engine_key] = value
        return translated

    def _calculate_metrics(self, actuals, predictions):
        """Calculate performance metrics using centralized utility.

        Subclasses can override to customize (e.g., include Durbin-Watson).
        """
        from py_parsnip.utils.metrics_utils import calculate_engine_metrics

        return calculate_engine_metrics(actuals, predictions)

    def apply_inner_n_jobs(
        self, model_args: Dict[str, Any], spec: "ModelSpec", engine_name: str
    ) -> Dict[str, Any]:
        """
        Apply inner_n_jobs to model arguments if specified.

        This method should be called by engines that support parallelism
        to apply the inner_n_jobs setting from ModelSpec.

        Args:
            model_args: Current model arguments dict
            spec: ModelSpec with potential inner_n_jobs setting
            engine_name: Engine name (used to get correct param name)

        Returns:
            Updated model_args with parallelism parameter set

        Example:
            >>> model_args = self.translate_params(spec.args)
            >>> model_args = self.apply_inner_n_jobs(model_args, spec, "xgboost")
            >>> # If spec.inner_n_jobs=1, model_args["n_jobs"] = 1
        """
        if spec.inner_n_jobs is not None:
            param_name = get_engine_parallel_param(engine_name)
            model_args[param_name] = spec.inner_n_jobs
        return model_args

    def apply_ensemble_n_jobs(
        self,
        model_args: Dict[str, Any],
        spec: "ModelSpec",
        engine_name: str,
        n_rows: int,
        parallel_when_large: bool = False,
    ) -> Dict[str, Any]:
        """Set ensemble parallelism without nesting worker pools.

        ``parallel_when_large`` is for estimators whose own default is one
        thread (sklearn forests). Boosting libraries already use every core
        by default, so they only get clamped to one thread inside an outer
        ``parallel_map`` worker.
        """
        rows = int(n_rows) if parallel_when_large else 0
        resolved = resolve_ensemble_n_jobs(getattr(spec, "inner_n_jobs", None), rows)
        if resolved is not None:
            param_name = get_engine_parallel_param(engine_name)
            model_args[param_name] = resolved
        return model_args


def validate_extract_outputs(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    stats: pd.DataFrame,
    engine_label: str = "",
    warn: bool = True,
) -> list:
    """
    Module-level, warn-only wrapper around :meth:`Engine._validate_extract_outputs`.

    Provided so production call sites (e.g. ``ModelFit.extract_outputs()`` in
    ``model_spec.py``) can validate the three-DataFrame contract without
    needing an ``Engine`` *instance* in hand. It never raises — malformed
    inputs are reported as issues, not exceptions — making it safe to call on
    every ``extract_outputs()`` invocation in production.

    Args:
        outputs: Observation-level DataFrame
        coefficients: Model parameter DataFrame
        stats: Model-level metrics DataFrame
        engine_label: Optional label (e.g. ``"linear_reg/sklearn"``) for
            clearer warning messages.
        warn: When True (default), each issue is emitted as a ``UserWarning``.

    Returns:
        List of issue description strings (empty if all valid).

    Example:
        >>> from py_parsnip.engine_registry import validate_extract_outputs
        >>> outputs, coefs, stats = engine.extract_outputs(fit)
        >>> validate_extract_outputs(
        ...     outputs, coefs, stats,
        ...     engine_label=f"{spec.model_type}/{spec.engine}",
        ... )
    """
    return Engine._validate_extract_outputs(
        outputs, coefficients, stats, engine_label=engine_label, warn=warn
    )


def register_engine(model_type: str, engine: str):
    """
    Decorator to register an engine for a model type.

    Args:
        model_type: Model type (e.g., "linear_reg")
        engine: Engine name (e.g., "sklearn")

    Example:
        >>> @register_engine("linear_reg", "sklearn")
        ... class SklearnLinearEngine(Engine):
        ...     def fit(self, spec, molded):
        ...         ...
    """

    def decorator(engine_class: Type[Engine]):
        ENGINE_REGISTRY[(model_type, engine)] = engine_class
        return engine_class

    return decorator


def _ensure_optional_engines(model_type: str, engine: str) -> None:
    """Lazily import optional engine packages that register on import.

    Ultrareview ARCH-COUPLE: ``py_parsnip`` must not eagerly import ``py_bayes``
    (PyMC is an optional extra). Bayesian engines register when ``py_bayes`` is
    imported; do that on first ``get_engine`` miss for a ``pymc*`` engine.
    """
    if not str(engine).startswith("pymc"):
        return
    try:
        import py_bayes  # noqa: F401
    except ImportError:
        # Leave the miss in place so get_engine raises a clear ValueError.
        return


def get_engine(model_type: str, engine: str) -> Engine:
    """
    Get an engine instance for a model type.

    Args:
        model_type: Model type (e.g., "linear_reg")
        engine: Engine name (e.g., "sklearn")

    Returns:
        Engine instance

    Raises:
        ValueError: If engine not registered

    Example:
        >>> engine = get_engine("linear_reg", "sklearn")
        >>> fit_data = engine.fit(spec, molded)
    """
    key = (model_type, engine)
    if key not in ENGINE_REGISTRY:
        _ensure_optional_engines(model_type, engine)
    if key not in ENGINE_REGISTRY:
        # USE-06: list only the engines valid for the requested model_type,
        # rather than dumping all ~60 (model_type, engine) tuples — that list
        # is unreadable and never tells the user what they should have asked
        # for. Sorted + de-duplicated for a stable, readable message.
        valid_engines = sorted({eng for (mt, eng) in ENGINE_REGISTRY if mt == model_type})
        if valid_engines:
            raise ValueError(
                f"No engine registered for model_type='{model_type}', engine='{engine}'. "
                f"Valid engines for model_type='{model_type}': {valid_engines}"
            )
        # The model_type itself is unknown — surface the known model types so
        # the user can spot a typo without scanning every (type, engine) pair.
        known_model_types = sorted({mt for (mt, _eng) in ENGINE_REGISTRY})
        raise ValueError(
            f"No engine registered for model_type='{model_type}', engine='{engine}'. "
            f"Unknown model_type='{model_type}'. "
            f"Known model types: {known_model_types}"
        )

    engine_class = ENGINE_REGISTRY[key]
    return engine_class()


def list_engines() -> pd.DataFrame:
    """
    List all registered engines.

    Returns:
        DataFrame with model_type and engine columns

    Example:
        >>> list_engines()
           model_type    engine
        0  linear_reg   sklearn
        1  linear_reg   statsmodels
        2  rand_forest  sklearn
    """
    data = [
        {"model_type": model_type, "engine": engine}
        for model_type, engine in ENGINE_REGISTRY.keys()
    ]
    return pd.DataFrame(data)
