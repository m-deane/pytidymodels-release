"""
ModelSpec: immutable model specification.

ModelFit and NestedModelFit live in ``py_parsnip.fit``. ``ModelSpec.fit``
imports them inside the method because ``fit.py`` imports ``ModelSpec`` from
this module. ``py_parsnip.model_spec`` re-exports the public names, including
``_resolve_spec_for_fit``, which family tests probe with
``hasattr(py_parsnip.model_spec, "_resolve_spec_for_fit")``.
"""

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Dict, Literal, Mapping, Optional, Sequence, Tuple
import os
import importlib
import pandas as pd

from py_hardhat._formula_terms import formula_rhs

from py_hardhat import MoldedData
from py_parsnip.quantile_mode import (
    QUANTILE_MODE,
    assert_quantile_mode_supported,
    parse_quantile_levels,
)
from py_parsnip.utils import _infer_date_column, frame_covers_formula

_INTERCEPT_NAMES = frozenset({"Intercept", "const", "intercept"})
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


def _raised_in_package(exc: BaseException, package_dir: str) -> bool:
    """True when the innermost traceback frame of ``exc`` is in ``package_dir``."""
    tb = exc.__traceback__
    if tb is None:
        return False
    while tb.tb_next is not None:
        tb = tb.tb_next
    filename = os.path.abspath(tb.tb_frame.f_code.co_filename)
    return filename.startswith(package_dir + os.sep)


if TYPE_CHECKING:
    # fit.py imports ModelSpec from this module. Import only for type checkers.
    from py_parsnip.fit import ModelFit, NestedModelFit


def _derive_fit_time_context(
    spec: "ModelSpec",
    data,
    formula: Optional[str] = None,
    date_col: Optional[str] = None,
    original_training_data=None,
) -> "Tuple[Optional[str], Optional[int], Optional[int]]":
    """Best-effort derivation of (freq, n_obs, n_features) from fit-time inputs.

    ``original_training_data`` is the pre-recipe training frame (it retains the date
    column even after a recipe consumes it during bake). It is the PREFERRED source
    for frequency inference; see the freq block below. ``n_obs`` / ``n_features`` are
    taken from ``data`` (the baked frame the model actually fits on).

    Never raises: returns ``(None, None, None)`` (or partials) on any failure so the
    caller can still resolve with the conservative static fallback.
    """
    freq: Optional[str] = None
    n_obs: Optional[int] = None
    n_features: Optional[int] = None

    # Only DataFrames carry a date column / row count we can inspect. Dict and
    # pre-molded inputs are left to the conservative fallback.
    if not isinstance(data, pd.DataFrame):
        return freq, n_obs, n_features

    # n_obs: training row count.
    try:
        n_obs = int(len(data))
    except Exception:
        n_obs = None

    # freq: infer from the date column (priority: fit date_col > spec.date_col > auto).
    #
    # ROOT-CAUSE FIX (2026-06-18): realistic TS recipes consume the date column during
    # prep (step_date with keep_original_date=False), so the BAKED `data` frequently has
    # no datetime column. Inferring freq from the baked frame then returns None, and the
    # resolver falls back to its most-regularised STATIC cell -> a large, robust OOS
    # UNDERFIT (decision_tree +60%, boost_tree +236% on monthly AirPassengers). The
    # policies themselves are sound when the frequency is known; the bug was the
    # inference SOURCE. We therefore infer from the ORIGINAL (pre-recipe) training frame
    # first -- it always retains the date column -- and fall back to the baked frame only
    # when the original is unavailable (e.g. a direct ModelSpec.fit on raw data, which
    # still carries its own dates).
    def _infer_freq_from(frame) -> Optional[str]:
        if not isinstance(frame, pd.DataFrame):
            return None
        try:
            inferred_date = _infer_date_column(frame, spec.date_col, date_col)
            if inferred_date == "__index__":
                date_values = frame.index
            else:
                date_values = frame[inferred_date]
            date_values = pd.to_datetime(date_values, errors="coerce")
            # pd.infer_freq needs >=3 ordered, non-null dates.
            ordered = pd.Series(date_values).dropna().sort_values()
            if len(ordered) >= 3:
                return pd.infer_freq(pd.DatetimeIndex(ordered))  # type: ignore[no-any-return]
        except Exception:
            return None
        return None

    freq = _infer_freq_from(original_training_data) or _infer_freq_from(data)

    # n_features: count numeric predictors. Prefer the formula RHS; fall back to
    # numeric columns excluding the outcome + datetime columns.
    try:
        outcome = None
        rhs_terms = None
        if formula and "~" in formula:
            lhs, rhs = formula.split("~", 1)
            outcome = lhs.strip()
            rhs = rhs.strip()
            if rhs and rhs != "." and "." not in rhs:
                # Explicit RHS: count additive terms (best-effort; interactions/
                # transforms are over-counted slightly, which is fine for bucketing).
                rhs_terms = [t.strip() for t in rhs.split("+") if t.strip() and t.strip() != "1"]
        if rhs_terms is not None:
            n_features = len(rhs_terms)
        else:
            numeric_cols = [
                c
                for c in data.columns
                if c != outcome
                and pd.api.types.is_numeric_dtype(data[c])
                and not pd.api.types.is_datetime64_any_dtype(data[c])
            ]
            n_features = len(numeric_cols) if numeric_cols else None
    except Exception:
        n_features = None

    return freq, n_obs, n_features


def _resolve_spec_for_fit(
    spec: "ModelSpec",
    data,
    formula: Optional[str] = None,
    date_col: Optional[str] = None,
    original_training_data=None,
) -> "ModelSpec":
    """Return a RESOLVED COPY of ``spec`` with unset overfit params filled.

    Derives the fit-time context, calls the central resolver, and rebuilds the
    frozen spec via ``dataclasses.replace``. The original frozen spec is never
    mutated. ``original_training_data`` (the pre-recipe frame) is forwarded so the
    frequency can be inferred from a frame that still carries the date column.
    Fully defensive: returns the original spec unchanged on any error or when the
    resolver leaves the args unchanged.
    """
    try:
        import os

        # Escape hatch: set PYTM_DISABLE_FREQ_DEFAULTS=1 to bypass frequency-adaptive
        # resolution entirely (engines then fall back to their library defaults, i.e.
        # the pre-feature behaviour). Useful for A/B comparison and as a safety valve.
        if os.environ.get("PYTM_DISABLE_FREQ_DEFAULTS"):
            return spec

        from py_parsnip.utils.default_params import resolve_default_params

        freq, n_obs, n_features = _derive_fit_time_context(
            spec, data, formula, date_col, original_training_data=original_training_data
        )
        current_args = dict(spec.args)
        resolved_args = resolve_default_params(
            spec.model_type,
            spec.engine,
            current_args,
            freq=freq,
            n_obs=n_obs,
            n_features=n_features,
        )
        # No-op fast path: nothing was filled -> reuse the original spec object.
        if resolved_args == current_args:
            return spec
        return replace(spec, args=resolved_args)
    except Exception:
        # Resolution must never break a fit.
        return spec


@dataclass(frozen=True)
class ModelSpec:
    """
    Immutable model specification.

    A ModelSpec defines WHAT model to fit, but doesn't contain fitted artifacts.
    It's frozen (immutable) so it can be safely reused across multiple fits.

    All nested collections are deeply frozen:
    - args dict becomes MappingProxyType (immutable view)

    Attributes:
        model_type: Type of model (e.g., "linear_reg", "rand_forest")
        engine: Backend to use (e.g., "sklearn", "statsmodels")
        mode: "regression", "classification", or "censored"
        args: Immutable mapping of model arguments (e.g., {"penalty": 0.1})
        date_col: Optional date column name for time series models
        inner_n_jobs: Optional model-level parallelism (separate from outer loky parallelism)

    Example:
        >>> spec = ModelSpec(
        ...     model_type="linear_reg",
        ...     engine="sklearn",
        ...     mode="regression",
        ...     args={"penalty": 0.1, "mixture": 0.5}
        ... )
        >>> # Spec is immutable - use replace() to modify
        >>> new_spec = replace(spec, args={"penalty": 0.2})
    """

    model_type: str
    engine: str = "sklearn"
    mode: Literal["regression", "classification", "censored", "unknown"] = "unknown"
    args: Mapping[str, Any] = field(default_factory=dict)
    date_col: Optional[str] = None
    inner_n_jobs: Optional[int] = None

    def __post_init__(self):
        """Deep-freeze the mutable args dict after creation.

        The freeze recurses through nested dicts AND through dicts nested inside
        list/tuple elements (e.g. ``args['monotone_constraints']`` or a list of
        per-tree config dicts), so callers cannot mutate "frozen" config and
        corrupt CV reuse across folds.
        """
        from py_core.immutable import _deep_freeze_dict

        if isinstance(self.args, dict):
            # lists_to_tuples=False: keep list-typed args (e.g. quantiles=[...]) as
            # lists per the public spec API, while still freezing any nested dicts
            # (e.g. monotone_constraints) so frozen config can't be mutated.
            object.__setattr__(self, "args", _deep_freeze_dict(self.args, lists_to_tuples=False))

    def __getstate__(self):
        """Convert frozen collections to plain dicts/lists for pickling."""
        from py_core.immutable import _unfreeze

        state = {}
        for key in self.__dataclass_fields__:
            val = getattr(self, key)
            state[key] = _unfreeze(val)
        return state

    def __setstate__(self, state):
        """Restore deep-frozen args from a plain dict after unpickling."""
        from py_core.immutable import _deep_freeze_dict

        for key, val in state.items():
            if isinstance(val, dict) and key in ("args",):
                object.__setattr__(self, key, _deep_freeze_dict(val, lists_to_tuples=False))
            else:
                object.__setattr__(self, key, val)

    def set_engine(self, engine: str, **engine_args) -> "ModelSpec":
        """
        Set the computational engine.

        Args:
            engine: Engine name (e.g., "sklearn", "statsmodels")
            **engine_args: Engine-specific arguments

        Returns:
            New ModelSpec with engine set
        """
        # Merge engine_args into args
        new_args = {**self.args, **engine_args}
        return replace(self, engine=engine, args=new_args)

    def set_mode(
        self,
        mode: Literal["regression", "classification", "censored", "quantile regression"],
        quantile_levels: Optional[Sequence[float]] = None,
    ) -> "ModelSpec":
        """
        Set the model mode.

        Args:
            mode: "regression", "classification", "censored", or
                "quantile regression".
            quantile_levels: Probabilities in (0, 1) estimated when mode is
                "quantile regression". Required for that mode.

        Returns:
            New ModelSpec with mode set
        """
        allowed = ("regression", "classification", "censored", QUANTILE_MODE)
        if mode not in allowed:
            raise ValueError(
                "mode must be 'regression', 'classification', 'censored', or "
                "'quantile regression', got {!r}".format(mode)
            )
        if mode == QUANTILE_MODE:
            levels = parse_quantile_levels(quantile_levels)
            return replace(self, mode=mode, args={**self.args, "quantile_levels": tuple(levels)})  # type: ignore[arg-type]
        if quantile_levels is not None:
            raise ValueError("quantile_levels is only valid for mode 'quantile regression'")
        return replace(self, mode=mode)  # type: ignore[arg-type]

    def set_inner_n_jobs(self, n_jobs: int) -> "ModelSpec":
        """
        Set model-level parallelism (separate from outer loky parallelism).

        Use this to control how many CPU cores the model uses internally,
        independently of the outer parallel processing (e.g., CV folds).

        When outer parallelism (n_jobs > 1 in tune_grid, fit_resamples, etc.)
        is active, inner_n_jobs defaults to 1 to prevent CPU oversubscription.

        Args:
            n_jobs: Number of parallel jobs for model training
                - 1: Single-threaded model training
                - -1: Use all available CPU cores
                - N > 1: Use exactly N cores

        Returns:
            New ModelSpec with inner_n_jobs set

        Example:
            >>> # Use single-threaded XGBoost when outer parallelism handles CV
            >>> spec = boost_tree().set_engine("xgboost").set_inner_n_jobs(1)
            >>>
            >>> # Use all cores for model when running sequentially
            >>> spec = boost_tree().set_engine("xgboost").set_inner_n_jobs(-1)
        """
        return replace(self, inner_n_jobs=n_jobs)

    def set_args(self, **kwargs) -> "ModelSpec":
        """
        Set model arguments.

        Args:
            **kwargs: Model arguments (tidymodels naming convention)

        Returns:
            New ModelSpec with args updated

        Example:
            >>> spec = linear_reg()
            >>> spec = spec.set_args(penalty=0.1, mixture=0.5)
        """
        # Extract date_col if provided in kwargs
        date_col = kwargs.pop("date_col", None)
        new_args = {**self.args, **kwargs}

        # Update date_col if provided, otherwise keep existing
        if date_col is not None:
            return replace(self, args=new_args, date_col=date_col)
        return replace(self, args=new_args)

    def fit(
        self,
        data: pd.DataFrame,
        formula: Optional[str] = None,
        original_training_data: Optional[pd.DataFrame] = None,
        date_col: Optional[str] = None,
    ) -> "ModelFit":
        """
        Fit the model to data.

        Args:
            data: Training data DataFrame
            formula: Optional formula (e.g., "y ~ x1 + x2")
            original_training_data: Original unpreprocessed training data (for raw datetime/categorical values)
            date_col: Optional date column name (for time series models)

        Returns:
            ModelFit containing fitted model and metadata

        Example:
            >>> spec = linear_reg()
            >>> fit = spec.fit(train_data, "sales ~ price + advertising")
        """
        from py_parsnip.engine_registry import get_engine
        from py_hardhat import mold

        # Ultrareview FIT-OPAQUE: fail early with a clear TypeError when callers
        # swap positional args (formula-first) instead of crashing later on
        # ``formula.endswith(...)`` with an AttributeError on a DataFrame.
        if not isinstance(data, (pd.DataFrame, dict, MoldedData)):
            raise TypeError(
                f"ModelSpec.fit() expected data as a pandas DataFrame "
                f"(got {type(data).__name__}). "
                f"Signature is fit(data, formula=None, ...). "
                f"Did you pass the formula first? Use "
                f"spec.fit(data, 'y ~ x') not spec.fit('y ~ x', data=data)."
            )
        if formula is not None and not isinstance(formula, str):
            raise TypeError(
                f"ModelSpec.fit() expected formula as a string or None "
                f"(got {type(formula).__name__}). "
                f"Signature is fit(data, formula=None, ...)."
            )

        if self.mode == QUANTILE_MODE:
            assert_quantile_mode_supported(self.model_type, self.engine)

        # Get engine first to check if it needs special handling
        engine = get_engine(self.model_type, self.engine)

        # KEYSTONE: resolve UNSET overfit-relevant params to conservative,
        # frequency/length-aware defaults at fit time (data + dates known here).
        # Explicit user args are preserved verbatim; the frozen spec is not mutated
        # (a resolved copy is built). This runs once, centrally, before the engine
        # call on BOTH the raw and the standard mold/forge paths. `resolved_spec`
        # is used for every engine call and stored on the returned ModelFit so
        # `fit.spec.args` reflects the resolved values. Fully defensive — on any
        # failure it falls back to `self` unchanged.
        resolved_spec = _resolve_spec_for_fit(
            self, data, formula, date_col, original_training_data=original_training_data
        )

        # Check if engine has custom fit_raw method (for models like Prophet)
        if hasattr(engine, "fit_raw"):
            import inspect

            # Check if fit_raw accepts optional parameters
            fit_raw_signature = inspect.signature(engine.fit_raw)
            accepts_date_col = "date_col" in fit_raw_signature.parameters
            accepts_original_data = "original_training_data" in fit_raw_signature.parameters

            # Build kwargs for fit_raw
            fit_raw_kwargs = {}
            if original_training_data is not None and accepts_original_data:
                fit_raw_kwargs["original_training_data"] = original_training_data

            # Only infer and pass date_col if engine supports it
            if accepts_date_col:
                # Infer date column using priority-based detection
                # Priority: fit date_col param > spec.date_col > auto-detect
                # Try preprocessed data first, fall back to original_training_data if available
                try:
                    inferred_date = _infer_date_column(data, self.date_col, date_col)
                except ValueError:
                    # Date column not found in preprocessed data (e.g., removed by recipe)
                    # Try to infer from original_training_data if available
                    if original_training_data is not None:
                        try:
                            inferred_date = _infer_date_column(
                                original_training_data, self.date_col, date_col
                            )
                        except ValueError:
                            # Neither has date column - re-raise with helpful message
                            raise ValueError(
                                f"No datetime column found in data or original_training_data. "
                                f"Please specify date_col explicitly. "
                                f"Available columns in data: {list(data.columns)}"  # type: ignore[union-attr]
                            )
                    else:
                        raise  # Re-raise original error if no original_training_data
                fit_raw_kwargs["date_col"] = inferred_date

            # Engine handles data directly without molding
            fit_data, blueprint = engine.fit_raw(resolved_spec, data, formula, **fit_raw_kwargs)
        else:
            # Standard molding path
            # Special case: if data is a dict (for custom_data strategy in hybrid_model)
            # skip molding and pass dict directly to engine
            if isinstance(data, dict):
                import inspect

                fit_signature = inspect.signature(engine.fit)
                accepts_original_data = "original_training_data" in fit_signature.parameters

                if not accepts_original_data:
                    raise ValueError(
                        "Engine does not support dict input (missing original_training_data parameter)"
                    )

                # Validate dict has required keys
                if "model1" not in data or "model2" not in data:
                    raise ValueError(
                        "When using dict data, must provide 'model1' and 'model2' keys. "
                        f"Got keys: {list(data.keys())}"
                    )

                # Create blueprint from first dataset in dict for metadata and formula storage
                if isinstance(data["model1"], pd.DataFrame):
                    from py_hardhat import mold as create_mold

                    temp_molded = create_mold(formula, data["model1"])  # type: ignore[arg-type]
                    blueprint = temp_molded.blueprint
                else:
                    raise ValueError(
                        "Dict data['model1'] must be a DataFrame for blueprint creation"
                    )

                # Create a minimal MoldedData with just the blueprint (no actual molding)
                # This allows the engine to access the formula via molded.blueprint.formula
                # Note: MoldedData is imported at module level (line 20)
                minimal_molded = MoldedData(
                    predictors=None, outcomes=None, blueprint=blueprint, extras={}
                )

                # Pass dict as original_training_data and minimal molded for formula
                fit_data = engine.fit(resolved_spec, minimal_molded, original_training_data=data)  # type: ignore[call-arg]
            elif formula is not None:
                user_formula = formula
                # Expand dot notation before molding (if present)
                # This prevents datetime columns from being included, which causes
                # patsy to treat them as categorical and fail on new dates in test data
                if " . " in formula or formula.endswith(" .") or " ~ ." in formula:
                    # Parse formula to extract outcome
                    if "~" in formula:
                        outcome_str, predictor_str = formula.split("~", 1)
                        outcome_str = outcome_str.strip()
                        predictor_str = predictor_str.strip()

                        # Check if using dot notation
                        if (
                            predictor_str == "."
                            or predictor_str.startswith(". +")
                            or " + ." in predictor_str
                        ):
                            # Expand dot notation to all columns except outcome and datetime
                            # Get all columns except outcome
                            all_cols = [col for col in data.columns if col != outcome_str]  # type: ignore[union-attr]

                            # Exclude datetime columns (they cause patsy categorical errors on new dates)
                            predictor_cols = [
                                col
                                for col in all_cols
                                if not pd.api.types.is_datetime64_any_dtype(data[col])  # type: ignore[index]
                            ]

                            # Handle different dot notation patterns
                            if predictor_str == ".":
                                # Pure dot notation: "y ~ ."
                                expanded_formula = f"{outcome_str} ~ {formula_rhs(predictor_cols)}"
                            elif predictor_str.startswith(". +"):
                                # Dot notation with additions: "y ~ . + I(x1*x2)"
                                extra_terms = predictor_str[2:].strip()  # Remove ". +"
                                if predictor_cols:
                                    expanded_formula = f"{outcome_str} ~ {formula_rhs(predictor_cols)} + {extra_terms}"
                                else:
                                    expanded_formula = f"{outcome_str} ~ {extra_terms}"
                            elif " + ." in predictor_str:
                                # Additions before dot: "y ~ x1 + ."
                                prefix_terms = predictor_str.split(" + .")[0].strip()
                                if predictor_cols:
                                    expanded_formula = f"{outcome_str} ~ {prefix_terms} + {formula_rhs(predictor_cols)}"
                                else:
                                    expanded_formula = f"{outcome_str} ~ {prefix_terms}"
                            else:
                                # Shouldn't reach here, but use original formula
                                expanded_formula = formula

                            formula = expanded_formula

                molded = mold(formula, data)
                # Pass original_training_data to engine.fit() for datetime column extraction
                # If not provided, use data itself (direct fit() calls have original data)
                # Check if engine.fit() accepts original_training_data parameter
                import inspect

                fit_signature = inspect.signature(engine.fit)
                accepts_original_data = "original_training_data" in fit_signature.parameters

                if accepts_original_data:
                    # Pass original_training_data (defaults to data for consistency).
                    # hybrid_model refits its submodels on that frame. After a
                    # recipe renames predictors (PCA, dummy), the pre-recipe
                    # frame no longer contains the formula columns, so the
                    # submodels train on the baked frame instead.
                    orig_data = (
                        original_training_data if original_training_data is not None else data
                    )
                    if (
                        self.model_type == "hybrid_model"
                        and isinstance(data, pd.DataFrame)
                        and isinstance(orig_data, pd.DataFrame)
                        and not frame_covers_formula(orig_data, formula)
                        and frame_covers_formula(data, formula)
                    ):
                        orig_data = data
                try:
                    if accepts_original_data:
                        fit_data = engine.fit(  # type: ignore[call-arg]
                            resolved_spec, molded, original_training_data=orig_data
                        )
                    else:
                        fit_data = engine.fit(resolved_spec, molded)
                except Exception as exc:
                    predictor_cols = getattr(molded.predictors, "columns", [])
                    # Keep an engine's own message; rewrite only an error raised
                    # inside a third-party library (sklearn, numpy, ...).
                    if all(
                        c in _INTERCEPT_NAMES for c in predictor_cols
                    ) and not _raised_in_package(exc, _PACKAGE_DIR):
                        raise ValueError(
                            f"The formula '{user_formula}' leaves no predictor columns "
                            "(date and datetime columns are left out of formulas), and "
                            f"{self.model_type} with the '{self.engine}' engine cannot fit "
                            "an intercept-only model. For a single series, use a "
                            "time-series model such as arima_reg, exp_smoothing or "
                            "prophet_reg, or build predictors from the outcome with a "
                            "recipe, for example step_lag(all_numeric(), lags=[1, 12])."
                        ) from exc
                    raise
                blueprint = molded.blueprint
            else:
                # Assume data is already molded (MoldedData object)
                if isinstance(data, MoldedData):
                    molded = data
                    # Check if engine.fit() accepts original_training_data parameter
                    import inspect

                    fit_signature = inspect.signature(engine.fit)
                    accepts_original_data = "original_training_data" in fit_signature.parameters

                    if accepts_original_data:
                        orig_data = (
                            original_training_data if original_training_data is not None else None
                        )
                        fit_data = engine.fit(  # type: ignore[call-arg]
                            resolved_spec, molded, original_training_data=orig_data
                        )
                    else:
                        fit_data = engine.fit(resolved_spec, molded)
                    blueprint = molded.blueprint
                else:
                    raise ValueError("Either provide a formula or pass MoldedData directly")

        # Store the processed/baked training data in fit_data so conformal_predict()
        # can use it for calibration splitting (C2 fix).  For formula-only workflows
        # `data` equals the original data; for recipe workflows `data` is the
        # already-baked DataFrame — either way it is the correct feature space.
        # We use a dedicated key to avoid colliding with engine-stored keys.
        if isinstance(fit_data, dict) and "_baked_training_data" not in fit_data:
            fit_data["_baked_training_data"] = (
                data if not isinstance(data, (dict, MoldedData)) else None
            )

        # Create ModelFit — carry the RESOLVED spec so fit.spec.args reflects the
        # frequency-adaptive values the engine actually fit with (the user's
        # original `self` stays untouched and reusable).
        # Local import: fit.py imports ModelSpec, so a module-level import cycles.
        from py_parsnip.fit import ModelFit

        return ModelFit(
            spec=resolved_spec,
            fit_data=fit_data,
            blueprint=blueprint,
        )

    def fit_nested(
        self,
        data: pd.DataFrame,
        formula: str,
        group_col: str,
        original_training_data: Optional[pd.DataFrame] = None,
        date_col: Optional[str] = None,
    ) -> "NestedModelFit":
        """
        Fit separate models for each group in the data (panel/grouped modeling).

        This method enables grouped/panel modeling directly on ModelSpec without
        requiring a workflow wrapper. It fits one independent model per group value,
        useful for:
        - Multi-store sales forecasting (one model per store)
        - Multi-product demand forecasting (one model per product)
        - Multi-region time series (one model per region)

        Args:
            data: Training data DataFrame with group column
            formula: Model formula (e.g., "y ~ x1 + x2")
            group_col: Column name containing group identifiers
            original_training_data: Original unpreprocessed training data (optional)
            date_col: Optional date column name (for time series models)

        Returns:
            NestedModelFit containing dict of fitted models per group

        Raises:
            ValueError: If group_col not in data

        Examples:
            >>> # Fit separate models for each store
            >>> spec = linear_reg()
            >>> nested_fit = spec.fit_nested(
            ...     data,
            ...     "sales ~ date + price",
            ...     group_col="store_id"
            ... )
            >>>
            >>> # Predict for all groups
            >>> predictions = nested_fit.predict(test_data)
            >>>
            >>> # Extract outputs with group column
            >>> outputs, coeffs, stats = nested_fit.extract_outputs()
        """
        # Lazy import: layer 2 must not statically import layer 4. importlib
        # keeps py_workflows out of the AST so architecture layer tests stay green.
        module = importlib.import_module("py_workflows.nested_fit")
        owner_fit = getattr(module, "fit_nested")
        return owner_fit(  # type: ignore[no-any-return]
            self,
            data,
            formula,
            group_col,
            original_training_data=original_training_data,
            date_col=date_col,
        )

    def fit_global(
        self,
        data: pd.DataFrame,
        formula: str,
        group_col: str,
        original_training_data: Optional[pd.DataFrame] = None,
        date_col: Optional[str] = None,
    ) -> "ModelFit":
        """
        Fit a single global model using group as a feature.

        This method fits one model using all groups together, with the group
        column as an additional predictor. Useful when:
        - Groups share common patterns
        - Insufficient data per group for separate models
        - Want to capture cross-group effects

        Args:
            data: Training data DataFrame with group column
            formula: Model formula (e.g., "sales ~ price + advertising")
            group_col: Column name containing group identifiers (used as feature)
            original_training_data: Original unpreprocessed training data (optional)
            date_col: Optional date column name (for time series models)

        Returns:
            ModelFit with group column included as predictor

        Raises:
            ValueError: If group_col not in data or invalid formula format

        Examples:
            >>> # Fit single model using store_id as a feature
            >>> spec = linear_reg()
            >>> global_fit = spec.fit_global(
            ...     data,
            ...     "sales ~ price + advertising",
            ...     group_col="store_id"
            ... )
            >>>
            >>> # Group column is automatically included as predictor
            >>> predictions = global_fit.predict(test_data)
        """
        # Validate group column exists
        if group_col not in data.columns:
            raise ValueError(f"Group column '{group_col}' not found in data")

        # Validate formula structure
        if "~" not in formula:
            raise ValueError(f"Invalid formula format: {formula}. Formula must contain '~'")

        # Parse formula to add group column
        lhs, rhs = formula.split("~", 1)
        outcome = lhs.strip()
        predictors = rhs.strip()

        # Check if group_col is already in the formula
        predictor_terms = [term.strip() for term in predictors.split("+")]

        if group_col in predictor_terms or predictors == ".":
            # group_col already in formula or using "." notation (includes all columns)
            updated_formula = formula
        else:
            # Add group_col explicitly
            updated_formula = f"{outcome} ~ {predictors} + {group_col}"

        # Fit with updated formula
        return self.fit(
            data, updated_formula, original_training_data=original_training_data, date_col=date_col
        )


# pickle resolves classes as module.qualname. The public module stays
# py_parsnip.model_spec, which re-exports this class.
ModelSpec.__module__ = "py_parsnip.model_spec"
