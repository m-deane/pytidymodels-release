"""
Model stacking/ensembling via meta-learning

Combines predictions from multiple base models using elastic net regularization.
"""

from typing import Optional, Any, Tuple, List, Dict, Union
from dataclasses import dataclass, field
import warnings
import pandas as pd
import numpy as np


def stacks() -> "Stacks":
    """Create empty stacking ensemble.

    The R flow is ``add_candidates`` → ``blend_predictions`` → ``fit_members``.
    ``fit_members(train)`` refits only members whose stacking coefficient is
    not 0, on the full training set. When those members were registered with
    ``model_defs=``, ``predict`` raises until ``fit_members`` has been called.

    Returns
    -------
    Stacks
        Empty stacks object ready to receive candidate models

    Examples
    --------
    >>> from py_stacks import stacks
    >>> from py_workflowsets import workflow_set
    >>> from py_tune import tune_grid
    >>>
    >>> # Create workflow set and tune
    >>> wf_set = workflow_set(...)
    >>> results = wf_set.fit_resamples(cv_splits)
    >>>
    >>> # Create stack
    >>> stack = (
    ...     stacks()
    ...     .add_candidates(results)
    ...     .blend_predictions()
    ... )
    >>>
    >>> # Get model weights
    >>> weights = stack.get_model_weights()
    """
    return Stacks()


def _candidate_feature_names(predictions: Any, name: str) -> List[str]:
    """Feature names ``blend_predictions`` will create for one candidate.

    A candidate with no ``.config`` column is one member named ``name``.
    Each distinct ``.config`` value is its own member, ``{name}_{config}``.
    """
    if isinstance(predictions, pd.DataFrame) and ".config" in predictions.columns:
        configs = list(pd.Series(predictions[".config"]).unique())
        return [f"{name}_{config}" for config in configs]
    return [name]


def _nonzero_member_names(feature_names: List[str], coef: Any) -> List[str]:
    """Members with a stacking coefficient other than 0.

    The intercept is not a column of ``coef`` and is never a member. A
    coefficient of exactly 0 (R's ``estimate != 0``) is not refit. A
    non-linear meta-learner reports no coefficients (``coef is None``); it
    uses every candidate, so every candidate is a member.
    """
    if coef is None:
        return list(feature_names)
    weights = np.asarray(coef, dtype=float).ravel()
    if weights.shape[0] != len(feature_names):
        raise ValueError(
            "Stacking coefficients do not align with member names "
            f"({weights.shape[0]} coefficients, {len(feature_names)} members)."
        )
    return [member for member, weight in zip(feature_names, weights) if weight != 0.0]


def _fit_member_spec(spec: Any, data: pd.DataFrame, fit_kwargs: Dict[str, Any]) -> Any:
    """Refit one candidate definition on ``data``.

    ``spec`` is an unfitted workflow or model spec with ``fit(data)``. The
    object ``fit`` returns must provide ``predict``.
    """
    fit = getattr(spec, "fit", None)
    if not callable(fit):
        raise TypeError(
            f"Member model definition {type(spec).__name__} has no fit() method. "
            "Pass an unfitted workflow or model spec to add_candidates(model_defs=)."
        )
    fitted = fit(data, **fit_kwargs) if fit_kwargs else fit(data)
    if not hasattr(fitted, "predict"):
        raise TypeError(
            f"fit() on {type(spec).__name__} returned {type(fitted).__name__}, "
            "which has no predict()."
        )
    return fitted


@dataclass
class Stacks:
    """Model stacking/ensembling container.

    Collects predictions from base models (candidates) and learns optimal
    weights via meta-learning (elastic net regularization).

    Attributes
    ----------
    candidates : list
        List of candidate prediction DataFrames from workflow sets
    meta_learner : sklearn model, optional
        Fitted elastic net meta-learner
    blend_fit : BlendedStack, optional
        Fitted blended ensemble
    fitted_models : dict
        Dict of {name: fitted_model} for base models (ModelFit or WorkflowFit)
    model_defs : dict
        Dict of {feature_name: unfitted workflow or spec}. ``fit_members``
        refits the non-zero subset of these on the full training set.
    train_data : DataFrame, optional
        Full training set stored for ``fit_members`` when ``train=`` was
        passed to ``add_candidates``.
    """

    candidates: List[pd.DataFrame] = field(default_factory=list)
    candidate_names: List[str] = field(default_factory=list)
    meta_learner: Optional[Any] = None
    blend_fit: Optional["BlendedStack"] = None
    fitted_models: Dict[str, Any] = field(default_factory=dict)
    model_defs: Dict[str, Any] = field(default_factory=dict)
    train_data: Optional[pd.DataFrame] = None

    def add_candidates(
        self,
        results,  # WorkflowSetResults or similar
        name: Optional[str] = None,
        fitted_models: Optional[Dict[str, Any]] = None,
        model_defs: Optional[Dict[str, Any]] = None,
        train: Optional[pd.DataFrame] = None,
    ) -> "Stacks":
        """Add base model predictions as candidates for stacking.

        Parameters
        ----------
        results : WorkflowSetResults or DataFrame
            Results from workflow_set.fit_resamples() or tune_grid()
            containing cross-validated predictions, or a DataFrame with
            .pred and actual columns.
        name : str, optional
            Name for this set of candidates. If None, auto-generates.
        fitted_models : dict, optional
            Dict of {name: fitted_model} where fitted_model is a ModelFit
            or WorkflowFit. Required for BlendedStack.predict() to work
            when members are not refit with ``fit_members``.
        model_defs : dict, optional
            Dict of {feature_name: unfitted workflow or spec with ``fit(data)``}.
            Keys must be the candidate feature name (``name``, or
            ``{name}_{config}`` when predictions have a ``.config`` column).
            After ``blend_predictions``, ``fit_members`` refits only the
            definitions whose stacking coefficient is not 0. ``predict``
            raises until that refit.
        train : DataFrame, optional
            Full training set used later by ``fit_members()`` when ``data``
            is omitted. Every candidate must supply the same frame.

        Returns
        -------
        Stacks
            Self for method chaining

        Examples
        --------
        >>> from py_stacks import stacks
        >>>
        >>> # Add candidates with fitted models for prediction
        >>> stack = (
        ...     stacks()
        ...     .add_candidates(
        ...         linear_preds, name="linear",
        ...         fitted_models={"linear": linear_fit}
        ...     )
        ...     .add_candidates(
        ...         tree_preds, name="tree",
        ...         fitted_models={"tree": tree_fit}
        ...     )
        ... )
        """
        # Extract predictions from results
        # This depends on WorkflowSetResults structure
        try:
            predictions = results.collect_predictions()
        except AttributeError:
            # If results doesn't have collect_predictions, assume it's already a DataFrame
            predictions = results

        # Auto-generate name if not provided
        if name is None:
            name = f"candidates_{len(self.candidates) + 1}"

        # Reject a duplicate candidate name before any state mutation below.
        # Without this, a second add_candidates() call reusing `name` would
        # silently clobber the fitted_models entry registered by the earlier
        # call (plain dict.update()) and produce duplicate meta-feature
        # column labels, surfacing later as an opaque sklearn/narwhals error
        # (or, on older sklearn, a silently wrong blended prediction) instead
        # of a clear error naming the actual cause.
        if name in self.candidate_names:
            raise ValueError(
                f"Candidate name '{name}' is already registered "
                f"(existing candidate names: {self.candidate_names}). "
                "Reusing a candidate name would silently overwrite the "
                "previously-registered fitted model and create duplicate "
                "meta-feature columns. Pass a distinct `name=` for this "
                "add_candidates() call."
            )

        # Validate model definitions and the shared training frame before any
        # state mutation, so a bad key or a mismatched train= leaves the stack
        # unchanged.
        feature_names = _candidate_feature_names(predictions, name)
        if model_defs:
            unknown = [key for key in model_defs if key not in feature_names]
            if unknown:
                raise ValueError(
                    f"model_defs keys {unknown} do not match feature names "
                    f"{feature_names} for candidate '{name}'. With no .config "
                    f"column the only feature name is '{name}'. With a .config "
                    "column use '{name}_{config}'."
                )
            overlap = [key for key in model_defs if key in self.model_defs]
            if overlap:
                raise ValueError(
                    f"Model definition name(s) {overlap} are already registered "
                    f"(existing definitions: {list(self.model_defs)}). "
                    "Pass a distinct feature name for each candidate model."
                )
        if train is not None:
            if not isinstance(train, pd.DataFrame):
                raise TypeError(f"train must be a pandas DataFrame, got {type(train).__name__}.")
            if self.train_data is not None and not self.train_data.equals(train):
                raise ValueError(
                    "add_candidates() received a different train= frame than an "
                    "earlier candidate. fit_members() refits every member on one "
                    "full training set."
                )

        # A WorkflowSet result carries one ``wflow_id`` per workflow but the same
        # ``.config`` for each, and members are split by ``.config`` alone.
        if (
            isinstance(predictions, pd.DataFrame)
            and "wflow_id" in predictions.columns
            and predictions["wflow_id"].nunique() > 1
        ):
            warnings.warn(
                f"Candidate '{name}' holds {predictions['wflow_id'].nunique()} distinct "
                "'wflow_id' values, but candidates are split into members by '.config' "
                "only. Workflows that share a '.config' (every WorkflowSet workflow uses "
                "'config_001') are merged into a single member. Pass one frame per "
                "workflow, each with its own name=.",
                UserWarning,
                stacklevel=2,
            )

        # Warn if predictions don't appear to be out-of-fold
        if isinstance(predictions, pd.DataFrame):
            has_fold_col = ".fold" in predictions.columns or ".config" in predictions.columns
            if not has_fold_col and ".pred" in predictions.columns:
                warnings.warn(
                    "Candidate predictions have no '.fold' or '.config' column. "
                    "These may not be out-of-fold predictions, which can cause "
                    "data leakage in the meta-learner. Consider using "
                    "fit_resamples() to generate proper out-of-fold predictions.",
                    UserWarning,
                    stacklevel=2,
                )

        self.candidates.append(predictions)
        self.candidate_names.append(name)

        # Store fitted models if provided
        if fitted_models is not None:
            self.fitted_models.update(fitted_models)

        # R stores the candidate workflows (model_defs) and the training
        # data on the stack. fit_members() refits the non-zero subset.
        if model_defs:
            self.model_defs.update(dict(model_defs))

        # A single-member tune result carries the workflow to refit. Multi-config
        # results need one definition per '{name}_{config}' (finalize each config
        # yourself); one shared workflow is not silently reused for every config.
        workflow = getattr(results, "workflow", None)
        if (
            workflow is not None
            and len(feature_names) == 1
            and feature_names[0] not in self.model_defs
        ):
            self.model_defs[feature_names[0]] = workflow

        if train is not None and self.train_data is None:
            self.train_data = train

        return self

    def blend_predictions(
        self,
        penalty: float = 0.01,
        mixture: float = 1.0,
        non_negative: bool = True,
        metric: Optional[Any] = None,
        meta_learner: Optional[Any] = None,
        grid: Optional[Union[pd.DataFrame, Dict[str, List[Any]]]] = None,
        resamples: Union[str, List[Tuple[Any, Any]]] = "blocked",
        v: int = 5,
        seed: int = 42,
    ) -> "BlendedStack":
        """Fit meta-learner to learn optimal blend weights.

        By default uses elastic net regularization with optional non-negative
        constraint to learn interpretable weights for combining base model
        predictions. Pass any parsnip ``ModelSpec`` as ``meta_learner`` to stack
        with another model (modeltime.ensemble ``ensemble_model_spec``), and
        optionally tune it over ``grid`` with ``resamples``.

        Parameters
        ----------
        penalty : float, default=0.01
            Regularization strength (alpha in sklearn).
            Higher values = more regularization.
        mixture : float, default=1.0
            Elastic net mixing parameter (l1_ratio in sklearn).
            - 1.0 = Lasso (L1 regularization)
            - 0.0 = Ridge (L2 regularization)
            - Between 0 and 1 = Elastic net mix
        non_negative : bool, default=True
            If True, constrains weights to be non-negative.
            Makes interpretation easier (each model contributes positively).
        metric : metric function, optional
            Used only with ``grid``: a callable ``metric(truth, estimate) -> float``
            that scores each candidate; default RMSE. Its direction comes from a
            ``.direction`` attribute (``"minimize"``/``"maximize"``) when set,
            else from ``py_yardstick.resolve_metric_direction(metric.__name__)``
            (so ``r_squared`` is maximised; an unknown name warns and is
            minimised; target-valued metrics such as ``me`` raise). Without
            ``grid`` it is not used (the ElasticNet and a ``meta_learner`` fit
            minimise their own loss), and passing a value raises a ``UserWarning``.
        meta_learner : ModelSpec, optional
            Any parsnip regression ``ModelSpec`` (e.g. ``linear_reg()``,
            ``rand_forest().set_mode("regression")``, ``boost_tree(...)``). It is
            fit on the meta-features (one column per member) with the formula
            ``.outcome ~ <members>``. When None (default) the historical
            ElasticNet meta-learner is used and ``penalty``/``mixture``/
            ``non_negative`` apply; those three are ignored otherwise.
        grid : DataFrame or dict of lists, optional
            Candidate ``meta_learner`` argument values. A dict is expanded to
            its Cartesian product. Each row is applied with
            ``ModelSpec.set_args`` and scored by resampling the meta-feature
            rows; the best mean metric (in the metric's direction) is refit on
            all rows; ``tuning_results.attrs["direction"]`` records it. Requires
            ``meta_learner``.
        resamples : {"blocked", "vfold", "time_series"} or list of (train_idx, test_idx)
            Resampling used with ``grid``. ``"blocked"`` (default) is k-fold
            over contiguous, unshuffled blocks of the stacking rows in their
            stored order, so time-ordered OOF rows are not mixed past/future
            within a fold; ``"vfold"`` is shuffled k-fold (only for rows with
            no time order); ``"time_series"`` is an expanding-window split
            (rows must be in time order); or pass explicit positional index
            pairs.
        v : int, default 5
            Number of folds for ``"blocked"`` / ``"vfold"`` / ``"time_series"``.
        seed : int, default 42
            Shuffle seed for ``"vfold"``.

        Returns
        -------
        BlendedStack
            Fitted ensemble with meta-learner

        Examples
        --------
        >>> stack = (
        ...     stacks()
        ...     .add_candidates(results)
        ...     .blend_predictions(penalty=0.01, mixture=1.0)
        ... )
        >>>
        >>> # Get model weights
        >>> weights = stack.get_model_weights()
        >>> print(weights)
        """
        if len(self.candidates) == 0:
            raise ValueError("No candidates added. Use add_candidates() first.")

        if meta_learner is not None and not _is_model_spec(meta_learner):
            raise TypeError(
                "meta_learner must be a parsnip ModelSpec (e.g. linear_reg(), "
                f"rand_forest().set_mode('regression')), got {type(meta_learner).__name__}."
            )
        if grid is not None and meta_learner is None:
            raise ValueError(
                "grid= tunes a parsnip meta_learner; pass meta_learner=<ModelSpec> as well "
                "(the default ElasticNet is configured with penalty/mixture)."
            )
        if metric is not None and grid is None:
            warnings.warn(
                "blend_predictions(metric=...) is only used to score grid= candidates; "
                "without grid= the meta-learner minimises its own loss whatever metric "
                "is passed.",
                UserWarning,
                stacklevel=2,
            )

        # Prepare meta-features and target
        meta_X, meta_y, feature_names = self._prepare_meta_features()

        tuning_results = None
        best_params = None
        if meta_learner is None:
            # Fit meta-learner (historical default; unchanged)
            from sklearn.linear_model import ElasticNet

            meta_learner = ElasticNet(
                alpha=penalty,
                l1_ratio=mixture,
                positive=non_negative,
                fit_intercept=True,
                max_iter=10000,
                random_state=42,
            )

            meta_learner.fit(meta_X, meta_y)
        else:
            spec = meta_learner
            if grid is not None:
                tuning_results, best_params = _tune_meta_learner(
                    spec, meta_X, meta_y, grid, resamples, v, seed, metric
                )
                spec = spec.set_args(**best_params)
            meta_learner = _ParsnipMetaLearner(spec).fit(meta_X, meta_y)

        # Store meta-learner
        self.meta_learner = meta_learner

        # F-048 fix: record the EXACT meta-feature column order the meta-learner
        # was trained on. ElasticNet.predict() is positional, so predict() must
        # reindex its meta_X to this order or any reorder silently blends the
        # wrong coefficients onto the wrong columns.
        self._meta_columns = list(meta_X.columns)

        # Build model_name -> fitted_model mapping aligned with feature_names.
        # feature_names come from _prepare_meta_features and may include
        # "{candidate_name}_{config}" patterns; fitted_models maps name -> model.
        #
        # F-047 fix: bind by EXACT name only. The previous implementation fell
        # back to bidirectional prefix matching
        # (feat_name.startswith(model_name) or model_name.startswith(feat_name)),
        # so a fitted model registered as 'lin' would silently bind to the
        # meta-feature 'linear' (and vice-versa) -- attaching the WRONG model to
        # a column. We now attach a fitted model only when an exact key exists.
        #
        # Members with no exact match are left unbound here; predict() already
        # guards for that and reports them via its "Missing fitted models"
        # error. This preserves the prior contract that a stack built with
        # partial/empty fitted_models still constructs. However, if no exact
        # match exists yet a prefix/substring relationship DOES (i.e. the case
        # the old code would have mis-bound), we raise a clear KeyError so the
        # ambiguity surfaces loudly instead of binding by prefix.
        available = list(self.fitted_models.keys())
        member_models = {}
        for feat_name in feature_names:
            if feat_name in self.fitted_models:
                member_models[feat_name] = self.fitted_models[feat_name]
                continue
            # No exact match. Detect names the old prefix logic would have
            # (incorrectly) bound to, and refuse rather than guess.
            prefix_candidates = [
                model_name
                for model_name in self.fitted_models
                if feat_name.startswith(model_name) or model_name.startswith(feat_name)
            ]
            if prefix_candidates:
                raise KeyError(
                    f"No exact fitted-model match for member '{feat_name}'. "
                    f"Refusing to bind by prefix to ambiguous name(s) "
                    f"{prefix_candidates} (this would attach the wrong model). "
                    f"Rename the fitted model to exactly '{feat_name}'. "
                    f"Available fitted model names: {available}."
                )
            # Otherwise leave unbound; predict() reports it if needed.

        # Create BlendedStack
        self.blend_fit = BlendedStack(
            stacks=self,
            meta_learner=meta_learner,
            feature_names=feature_names,
            member_models=member_models,
            meta_columns=list(meta_X.columns),
            needs_fit_members=bool(self.model_defs),
            tuning_results=tuning_results,
            best_params=best_params,
        )

        return self.blend_fit

    def fit_members(self, data: Optional[pd.DataFrame] = None, **fit_kwargs: Any) -> "BlendedStack":
        """Fit members with non-zero stacking coefficients on the full training set.

        Parameters
        ----------
        data : DataFrame, optional
            Full training set. When omitted, the ``train=`` frame stored by
            ``add_candidates`` is used.
        **fit_kwargs
            Forwarded to each member's ``fit``.

        Returns
        -------
        BlendedStack
            The blended stack, now predict-ready.

        Raises
        ------
        ValueError
            If ``blend_predictions`` has not been called yet.
        """
        if self.blend_fit is None:
            raise ValueError(
                "The supplied model stack argument is a data stack rather than "
                "a model stack. Did you forget to first evaluate the ensemble's "
                "stacking coefficients with blend_predictions()?"
            )
        return self.blend_fit.fit_members(data, **fit_kwargs)

    def _prepare_meta_features(self) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Prepare meta-features from candidate predictions.

        Returns
        -------
        meta_X : DataFrame
            Meta-features (one column per base model prediction)
        meta_y : Series
            Actual values (target for meta-learner)
        feature_names : list of str
            Names of features (model identifiers)
        """
        if len(self.candidates) == 0:
            raise ValueError("No candidates to prepare")

        # Collect all predictions into meta-features.
        # meta_actuals is kept parallel to meta_features so cross-candidate
        # row alignment can be verified before positional stacking (M-5).
        meta_features = []
        meta_actuals = []
        feature_names = []

        def _actual_col(df: pd.DataFrame) -> Optional[str]:
            for col in ("actual", "actuals"):
                if col in df.columns:
                    return col
            return None

        for i, (candidate_df, candidate_name) in enumerate(
            zip(self.candidates, self.candidate_names)
        ):
            # Assuming candidate_df has columns: [.pred, actual, .config, etc.]
            # Each unique .config represents a different model
            actual_col = _actual_col(candidate_df)

            if ".config" in candidate_df.columns:
                # Multiple models in this candidate set
                configs = candidate_df[".config"].unique()

                for config in configs:
                    config_preds = candidate_df[candidate_df[".config"] == config]
                    meta_features.append(config_preds[".pred"].values)
                    meta_actuals.append(config_preds[actual_col].values if actual_col else None)
                    feature_names.append(f"{candidate_name}_{config}")
            else:
                # Single model in this candidate set
                meta_features.append(candidate_df[".pred"].values)
                meta_actuals.append(candidate_df[actual_col].values if actual_col else None)
                feature_names.append(candidate_name)

        # Warn if predictions don't appear to be out-of-fold.
        # If candidate DataFrames carry an index that overlaps with
        # what looks like a training set, the meta-learner will overfit.
        if len(self.candidates) >= 2:
            idx_sets = [set(c.index) for c in self.candidates]
            common = idx_sets[0]
            for s in idx_sets[1:]:
                common = common & s
            if len(common) > 0 and all(len(s) == len(common) for s in idx_sets):
                # All candidates have exactly the same index -- likely
                # full training-set predictions rather than OOF.
                if ".fold" not in self.candidates[0].columns:
                    warnings.warn(
                        "Candidate predictions share identical indices and "
                        "contain no '.fold' column. These may not be "
                        "out-of-fold predictions, which can cause the "
                        "meta-learner to overfit. Consider using "
                        "fit_resamples() to generate proper OOF predictions.",
                        UserWarning,
                        stacklevel=3,
                    )

        # M-5(b): verify cross-candidate row alignment BEFORE positional
        # stacking. Candidates generated from different CV configurations
        # (different folds, row counts, or row order) would otherwise be
        # silently blended on mismatched rows.
        lengths = {name: len(arr) for name, arr in zip(feature_names, meta_features)}
        if len(set(lengths.values())) > 1:
            raise ValueError(
                "Candidate predictions have mismatched row counts and cannot "
                f"be stacked positionally: {lengths}. All candidates must come "
                "from the same resampling configuration (same folds, same rows "
                "in the same order), e.g. a single fit_resamples() run."
            )

        reference_actuals = next((a for a in meta_actuals if a is not None), None)
        if reference_actuals is not None:
            ref = np.asarray(reference_actuals)
            for name, actuals in zip(feature_names, meta_actuals):
                if actuals is None:
                    continue
                cur = np.asarray(actuals)
                try:
                    aligned = np.allclose(cur.astype(float), ref.astype(float), equal_nan=True)
                except (TypeError, ValueError):
                    aligned = np.array_equal(cur, ref)
                if not aligned:
                    raise ValueError(
                        f"Candidate '{name}' has actual values that do not match "
                        "the other candidates row-for-row. Candidates appear to "
                        "be misaligned (different rows, row order, or CV "
                        "configuration); stacking them positionally would blend "
                        "predictions for different observations. Regenerate all "
                        "candidate predictions from the same resamples."
                    )

        # Stack into DataFrame
        meta_X = pd.DataFrame(np.column_stack(meta_features), columns=feature_names)

        # Extract actual values (should be the same across all candidates --
        # verified above). Use first candidate's actuals. When that candidate
        # holds several '.config' blocks the column repeats once per block, so
        # the target is the first block's rows (one value per meta-feature row).
        first = self.candidates[0]
        first_rows = first
        if ".config" in first.columns:
            first_rows = first[first[".config"] == first[".config"].iloc[0]]
        if "actual" in first.columns:
            meta_y = pd.Series(first_rows["actual"].values)
        elif "actuals" in first.columns:
            meta_y = pd.Series(first_rows["actuals"].values)
        else:
            # M-5(a) / B4: try to find the outcome column, excluding ALL
            # bookkeeping columns -- any dot-prefixed column (.pred, .config,
            # .fold, .row, ...), model/split identifiers, date-like columns,
            # and diagnostic/derived columns (residuals, fitted, indices). A
            # 'residual'/'fitted' column carries no dot prefix, so without
            # this it would silently become the meta-learner target when it is
            # the only surviving column. If more than one column survives, the
            # target is ambiguous: raise instead of silently training the
            # meta-learner on an arbitrary column.
            bookkeeping_names = {
                "model",
                "split",
                "wflow_id",
                "id",
                "group",
                "fold",
                "row",
            }
            date_like_names = {"date", "ds", "time", "timestamp", "index"}
            diagnostic_names = {
                "residual",
                "residuals",
                "resid",
                "fitted",
                "prediction",
                "pred",
                "forecast",
                "lower",
                "upper",
            }
            possible_cols = []
            for col in first.columns:
                col_str = str(col)
                if col_str.startswith("."):
                    continue
                if col_str.lower() in bookkeeping_names:
                    continue
                if col_str.lower() in date_like_names:
                    continue
                if col_str.lower() in diagnostic_names:
                    continue
                if pd.api.types.is_datetime64_any_dtype(first[col]):
                    continue
                possible_cols.append(col)
            if len(possible_cols) == 1:
                meta_y = pd.Series(first_rows[possible_cols[0]].values)
            elif len(possible_cols) > 1:
                raise ValueError(
                    "Ambiguous meta-learner target: candidates have no "
                    "'actual'/'actuals' column and multiple non-bookkeeping "
                    f"columns remain: {possible_cols}. Rename the outcome "
                    "column to 'actual' so the stacking target is unambiguous."
                )
            else:
                raise ValueError("Could not find actual values column in candidates")

        return meta_X, meta_y, feature_names


@dataclass
class BlendedStack:
    """Fitted stacked ensemble.

    Represents a complete ensemble with trained meta-learner that can
    make predictions and report model weights.

    Attributes
    ----------
    stacks : Stacks
        Parent Stacks object with candidate models
    meta_learner : sklearn model
        Fitted elastic net meta-learner
    feature_names : list of str
        Names of base models
    member_models : dict
        Dict of {feature_name: fitted_model} for generating predictions.
        After ``fit_members``, this holds only members with a non-zero
        stacking coefficient, refit on the full training set.
    meta_columns : list of str
        Exact meta-feature column order the meta-learner was fitted on.
        predict() reindexes its meta-feature matrix to this order before
        calling the (positional) meta-learner. Defaults to feature_names for
        backward compatibility with directly-constructed BlendedStack objects.
    needs_fit_members : bool
        True when candidate model definitions were registered. ``predict``
        then raises until ``fit_members`` has refit the non-zero members.
    members_fitted : bool
        True after ``fit_members`` has refit the selected members.
    tuning_results : DataFrame, optional
        When the meta-learner was tuned (``blend_predictions(grid=...)``): one
        row per grid candidate with its parameters, ``mean`` / ``std_err`` of
        the resampled metric and ``n`` (number of resamples).
    best_params : dict, optional
        Selected grid parameters (None when not tuned).
    """

    stacks: Stacks
    meta_learner: Any
    feature_names: List[str]
    member_models: Dict[str, Any] = field(default_factory=dict)
    meta_columns: Optional[List[str]] = None
    needs_fit_members: bool = False
    members_fitted: bool = False
    tuning_results: Optional[pd.DataFrame] = None
    best_params: Optional[Dict[str, Any]] = None
    _calibration_residuals: Optional[np.ndarray] = field(
        default=None, init=False, repr=False, compare=False
    )
    # Cache of the cross-fitted meta residuals: (data fingerprint, the
    # meta-learner object they were computed for, residuals). Keyed on the
    # learner object too, so replacing ``meta_learner`` invalidates it.
    _crossfit_cache: Optional[Tuple[str, Any, np.ndarray]] = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        # F-048 fix: ensure a fit-time column order is always available, even
        # for BlendedStack objects constructed directly (or unpickled from an
        # older payload) without meta_columns. The meta-learner's coefficients
        # are aligned to feature_names in that path, so it is the correct
        # fallback order.
        if self.meta_columns is None:
            self.meta_columns = list(self.feature_names)

    def predict(
        self, new_data: pd.DataFrame, type: str = "numeric", alpha: float = 0.05
    ) -> pd.DataFrame:
        """Generate ensemble predictions.

        Gets predictions from each base model, applies learned stacking
        weights, and returns blended predictions.

        Parameters
        ----------
        new_data : DataFrame
            New data to make predictions on
        type : {"numeric", "pred_int"}, default "numeric"
            ``"pred_int"`` adds ``.pred_lower`` / ``.pred_upper``: a constant
            conformal half-width, symmetric around ``.pred``. It uses the
            residuals from ``calibrate()`` when the stack has been calibrated
            (split conformal on a hold-out window), and otherwise the
            *cross-fitted* meta-learner residuals: the meta-learner is refit on
            contiguous K-fold blocks of the out-of-fold candidate rows and
            scored on the held-out block (see :meth:`_meta_residuals`). It is
            the same band ``forecast(alpha=)`` uses.
        alpha : float, default 0.05
            Two-sided tail for ``type="pred_int"`` (coverage ``1 - alpha``).

        Returns
        -------
        DataFrame
            Predictions with column ".pred" (plus ".pred_lower" / ".pred_upper"
            when ``type="pred_int"``)

        Raises
        ------
        ValueError
            If model definitions were registered and ``fit_members`` has not
            been called, or if no fitted base models are available

        Examples
        --------
        >>> predictions = stack.predict(test_data)
        >>> print(predictions)
        """
        if type not in ("numeric", "pred_int"):
            raise ValueError(f"type must be 'numeric' or 'pred_int', got {type!r}.")
        if type == "pred_int":
            alpha = _validate_alpha(alpha)
        weight_set = self._check_members()

        # Get predictions from each base model. Dropped (zero-weight) members
        # contribute nothing, so their meta-feature column is filled with 0.
        base_preds = {}
        n_rows = len(new_data)
        for feat_name in self.feature_names:
            if self.members_fitted and feat_name not in weight_set:
                base_preds[feat_name] = np.zeros(n_rows, dtype=float)
                continue
            model = self.member_models[feat_name]
            preds = model.predict(new_data)
            base_preds[feat_name] = preds[".pred"].values

        ensemble_preds = self._blend(base_preds)

        out = pd.DataFrame({".pred": ensemble_preds})
        if type == "pred_int":
            q = _conformal_abs_quantile(self.get_calibration_residuals(), alpha)
            out[".pred_lower"] = ensemble_preds - q
            out[".pred_upper"] = ensemble_preds + q
        return out

    def _active_members(self, weight_set: set) -> List[str]:
        """Candidates whose fitted model is needed (all of them until fit_members)."""
        if self.members_fitted:
            return [name for name in self.feature_names if name in weight_set]
        return list(self.feature_names)

    def _check_members(self) -> set:
        """Validate that the stack can predict; return the non-zero member names."""
        if self.needs_fit_members and not self.members_fitted:
            raise ValueError(
                "The supplied model stack hasn't been fitted yet. "
                "Please fit the necessary members with fit_members() to predict on new data."
            )

        if not self.member_models:
            raise ValueError(
                "No fitted base models available for prediction. "
                "Pass fitted_models to add_candidates() when building the stack, "
                "or pass model_defs= and call fit_members() on the full training set."
            )

        weights = _nonzero_member_names(self.feature_names, self.meta_learner.coef_)
        weight_set = set(weights)
        if self.members_fitted:
            # Zero-coefficient candidates are not members and were not refit.
            # Their contribution is 0, so they are not required here.
            missing = [name for name in weight_set if name not in self.member_models]
        else:
            missing = [name for name in self.feature_names if name not in self.member_models]
        if missing:
            raise ValueError(
                f"Missing fitted models for: {missing}. "
                f"Available: {list(self.member_models.keys())}"
            )

        return weight_set

    def _blend(self, base_preds: Dict[str, np.ndarray]) -> np.ndarray:
        """Apply the meta-learner to per-member prediction vectors."""
        # Stack into meta-feature matrix
        meta_X = pd.DataFrame(base_preds)

        # F-048 fix: the meta-learner (ElasticNet) predicts POSITIONALLY, so the
        # column order here must exactly match the order used at fit time. Reindex
        # to the stored fit-time order; raise a clear error if a required column
        # is missing rather than silently producing a misaligned blend.
        missing_cols = [c for c in self.meta_columns if c not in meta_X.columns]
        if missing_cols:
            raise ValueError(
                f"Meta-feature matrix is missing required column(s): "
                f"{missing_cols}. Expected fit-time order: {self.meta_columns}; "
                f"got columns: {list(meta_X.columns)}."
            )
        meta_X = meta_X[self.meta_columns]

        # Apply meta-learner
        return np.asarray(self.meta_learner.predict(meta_X), dtype=float)

    def forecast(
        self,
        h: Optional[int] = None,
        new_data: Optional[pd.DataFrame] = None,
        alpha: Optional[float] = None,
        horizon: Optional[int] = None,
    ) -> pd.DataFrame:
        """Forecast ``h`` steps ahead by blending member ``forecast()`` output.

        Each member must expose ``forecast(horizon=, new_data=)`` (e.g.
        ``WorkflowFit``); the member forecasts are fed to the fitted
        meta-learner exactly like :meth:`predict` feeds member predictions.

        Parameters
        ----------
        h : int, optional
            Forecast horizon (``horizon`` is an alias). When omitted and
            ``new_data`` is given, the horizon is ``len(new_data)``.
        new_data : DataFrame, optional
            Future exogenous predictors passed to every member.
        alpha : float, optional
            When set, adds ``.pred_lower`` / ``.pred_upper`` with nominal
            coverage ``1 - alpha``: a constant conformal half-width (the same
            at every horizon step). The residuals are those from
            :meth:`calibrate` when it was called (split conformal on a
            hold-out window, preferred for multi-step forecasts), else the
            cross-fitted meta-learner residuals on the out-of-fold candidate
            rows (the meta-learner is refit with each contiguous block held
            out, so the residuals are out-of-sample at the meta level too).
            Neither widens with the horizon, so for ``h > 1`` calibrate on a
            window of the matching horizon.

        Returns
        -------
        DataFrame
            ``date`` (when members return one), ``.pred`` and optional interval
            columns, with a RangeIndex.
        """
        if h is not None and horizon is not None and h != horizon:
            raise ValueError("Pass only one of h / horizon (they are aliases).")
        h = h if h is not None else horizon
        if alpha is not None:
            alpha = _validate_alpha(alpha)
        weight_set = self._check_members()
        active = self._active_members(weight_set)
        models = {name: self.member_models[name] for name in active}
        member_preds, dates = _collect_member_forecasts(models, h, new_data)
        # Zero-weight candidates dropped by fit_members() contribute 0.
        n_rows = len(next(iter(member_preds.values())))
        for name in self.feature_names:
            member_preds.setdefault(name, np.zeros(n_rows, dtype=float))
        pred = self._blend(member_preds)
        out = pd.DataFrame({".pred": pred})
        if dates is not None and len(dates) == len(out):
            out.insert(0, "date", dates.values)
        if alpha is not None:
            q = _conformal_abs_quantile(self.get_calibration_residuals(), alpha)
            out[".pred_lower"] = pred - q
            out[".pred_upper"] = pred + q
        return out

    def _meta_residuals(self, cross_fit: bool = True) -> np.ndarray:
        """Meta-level residuals on the candidate (out-of-fold) predictions.

        With ``cross_fit=True`` (default, used for intervals) the meta-learner
        is cross-fitted: the OOF candidate rows are split into
        ``_META_CROSSFIT_FOLDS`` contiguous blocks in their stored (time)
        order, without shuffling; a fresh copy of the meta-learner (same
        configuration, including any tuned ``grid`` parameters) is fitted on
        the other blocks and predicts the held-out block. Each residual is
        therefore out-of-sample for both the members and the meta-learner.

        The residuals of the full-data meta-learner on the rows it was fitted
        on (``cross_fit=False``) are in-sample at the meta level. They are
        close to training error for flexible meta-learners (``rand_forest``,
        ``boost_tree``, ``decision_tree``) and produce intervals that cover
        less than nominal. They are kept for diagnostics only.

        When the meta-learner cannot be copied (a directly constructed stack
        with a non-sklearn, non-parsnip meta-learner) or there are fewer than
        4 rows, the in-sample residuals are returned with a ``UserWarning``.
        """
        meta_X, meta_y, _ = self.stacks._prepare_meta_features()
        meta_X = meta_X[self.meta_columns].reset_index(drop=True)
        y = np.asarray(meta_y, dtype=float)
        if not cross_fit:
            resid = y - np.asarray(self.meta_learner.predict(meta_X), dtype=float)
            return resid[np.isfinite(resid)]

        key = _meta_data_key(meta_X, y)
        cache = self._crossfit_cache
        if cache is not None and cache[0] == key and cache[1] is self.meta_learner:
            return np.array(cache[2], dtype=float)

        n = len(meta_X)
        template = _clone_meta_learner(self.meta_learner)
        if template is None or n < 4:
            reason = (
                f"only {n} stacking rows"
                if n < 4
                else f"the meta-learner ({type(self.meta_learner).__name__}) cannot be copied"
            )
            warnings.warn(
                f"Cross-fitted meta residuals are unavailable ({reason}); interval "
                "widths use the meta-learner's in-sample residuals and can under-cover. "
                "Call calibrate() on a hold-out window for honest intervals.",
                UserWarning,
                stacklevel=3,
            )
            return self._meta_residuals(cross_fit=False)

        resid = np.full(n, np.nan, dtype=float)
        for tr, te in _contiguous_folds(n, min(_META_CROSSFIT_FOLDS, n // 2)):
            learner = _clone_meta_learner(self.meta_learner)
            learner.fit(meta_X.iloc[tr], y[tr])
            resid[te] = y[te] - np.asarray(learner.predict(meta_X.iloc[te]), dtype=float)
        resid = resid[np.isfinite(resid)]
        self._crossfit_cache = (key, self.meta_learner, resid)
        return np.array(resid, dtype=float)

    def calibrate(self, data: pd.DataFrame, outcome: Optional[str] = None) -> "BlendedStack":
        """Store out-of-sample stack residuals for prediction intervals.

        Analogue of ``modeltime_calibrate()`` (mirrors
        :meth:`SimpleEnsemble.calibrate`): ``data`` should be a hold-out window
        the members were *not* trained on. Residuals are
        ``data[outcome] - predict(data)``.

        Parameters
        ----------
        data : DataFrame
            Calibration data including the outcome column.
        outcome : str, optional
            Outcome column; inferred from the members when omitted.

        Returns
        -------
        BlendedStack
            Self, with calibration residuals stored.
        """
        if outcome is None:
            for model in self.member_models.values():
                outcome = _member_outcome(model)
                if outcome:
                    break
        if not outcome or outcome not in data.columns:
            raise ValueError(
                f"calibrate() needs the outcome column in data (outcome={outcome!r}); "
                "pass outcome= explicitly if it cannot be inferred."
            )
        pred = self.predict(data)[".pred"].to_numpy()
        actual = np.asarray(data[outcome].values, dtype=float)
        if len(actual) != len(pred):
            raise ValueError(
                "Calibration predictions do not align with data rows "
                f"({len(pred)} vs {len(actual)}); remove rows with missing values."
            )
        self._calibration_residuals = actual - pred
        return self

    def get_calibration_residuals(self) -> np.ndarray:
        """Residuals used for intervals: :meth:`calibrate` residuals if set, else
        the cross-fitted meta-learner residuals on the out-of-fold stacking rows
        (:meth:`_meta_residuals`)."""
        if self._calibration_residuals is not None:
            return np.asarray(self._calibration_residuals, dtype=float)
        return self._meta_residuals()

    def refit(self, data: pd.DataFrame, **fit_kwargs) -> "BlendedStack":
        """Refit every member on ``data`` and return a new stack.

        Analogue of ``modeltime_refit()`` for a stacked ensemble: each member's
        workflow (``WorkflowFit.workflow``) is re-fitted on ``data`` (typically
        the full history before forecasting) while the fitted meta-learner,
        its column order, tuning results and any :meth:`calibrate` residuals carry
        over unchanged. The original stack is not modified.
        """
        weight_set = self._check_members()
        refitted = dict(self.member_models)
        for name in self._active_members(weight_set):
            refitted[name] = _refit_member(name, self.member_models[name], data, **fit_kwargs)
        new = BlendedStack(
            stacks=self.stacks,
            meta_learner=self.meta_learner,
            feature_names=list(self.feature_names),
            member_models=refitted,
            meta_columns=list(self.meta_columns),
            needs_fit_members=self.needs_fit_members,
            members_fitted=self.members_fitted,
            tuning_results=self.tuning_results,
            best_params=None if self.best_params is None else dict(self.best_params),
        )
        if self._calibration_residuals is not None:
            new._calibration_residuals = np.array(self._calibration_residuals, dtype=float)
        new._crossfit_cache = self._crossfit_cache
        return new

    def fit_members(self, data: Optional[pd.DataFrame] = None, **fit_kwargs: Any) -> "BlendedStack":
        """Refit members with non-zero stacking coefficients on the full training set.

        Analogue of ``stacks::fit_members()``. After ``blend_predictions``,
        candidates with a stacking coefficient of exactly 0 are not members
        and are not refit. Candidates with any other coefficient are refit on
        the full training set, and this stack becomes predict-ready.

        Calling this before ``blend_predictions`` is rejected from ``Stacks``.
        Calling it again warns and refits, matching R. ``predict`` raises
        until the first successful call when model definitions were registered.

        Parameters
        ----------
        data : DataFrame, optional
            Full training set. When omitted, the ``train=`` frame stored by
            ``add_candidates`` is used.
        **fit_kwargs
            Forwarded to each selected member's ``fit``.

        Returns
        -------
        BlendedStack
            Self, with ``member_models`` holding only the refit members.

        Raises
        ------
        ValueError
            If no model definitions were registered, no training data is
            available, or every stacking coefficient is 0.
        TypeError
            If ``data`` is not a DataFrame, or a definition cannot be fit.
        """
        if self.members_fitted:
            warnings.warn(
                "The members in the supplied model stack have already been fitted "
                "and need not be fitted again.",
                UserWarning,
                stacklevel=2,
            )

        parent = self.stacks
        if parent is None:
            raise ValueError(
                "This stack has no parent Stacks object holding candidate model definitions."
            )

        train = data if data is not None else parent.train_data
        if train is None:
            raise ValueError(
                "fit_members() needs the full training set. Pass data= or supply "
                "train= to add_candidates()."
            )
        if not isinstance(train, pd.DataFrame):
            raise TypeError(f"data must be a pandas DataFrame, got {type(train).__name__}.")

        model_defs = parent.model_defs
        if not model_defs:
            raise ValueError(
                "No candidate model definitions are registered, so fit_members() "
                "has nothing to refit. Pass model_defs={name: unfitted_workflow} "
                "to add_candidates(). Stacks built only with fitted_models= are "
                "already predict-ready and do not use fit_members()."
            )

        member_names = _nonzero_member_names(self.feature_names, self.meta_learner.coef_)
        if not member_names:
            raise ValueError(
                "blend_predictions() assigned every candidate a stacking coefficient "
                "of 0, so there are no members to fit. Lower penalty= or add "
                "candidates whose out-of-fold predictions track the outcome."
            )

        missing = [name for name in member_names if name not in model_defs]
        if missing:
            raise ValueError(
                f"No model definition for non-zero member(s) {missing}. "
                "Register them with add_candidates(model_defs=...) using the "
                f"candidate feature name. Registered definitions: {list(model_defs)}."
            )

        refitted: Dict[str, Any] = {}
        for name in member_names:
            refitted[name] = _fit_member_spec(model_defs[name], train, fit_kwargs)

        self.member_models = refitted
        self.members_fitted = True
        return self

    def get_model_weights(self) -> pd.DataFrame:
        """Extract and interpret meta-learner weights.

        Shows contribution of each base model to the ensemble prediction.

        Returns
        -------
        DataFrame
            Model weights with columns: model, weight
            Sorted by weight (descending)

        Examples
        --------
        >>> weights = stack.get_model_weights()
        >>> print(weights)
           model                    weight
        0  linear_models_config_1   0.45
        1  tree_models_config_3     0.35
        2  tree_models_config_1     0.15
        3  linear_models_config_2   0.05
        """
        if getattr(self.meta_learner, "coef_", None) is None:
            raise ValueError(
                f"The meta-learner ({getattr(self.meta_learner, 'model_type', 'model')}) has "
                "no linear blend weights (no intercept + per-member coefficients). Use "
                "compare_to_candidates() or a linear meta_learner such as linear_reg()."
            )
        weights = pd.DataFrame({"model": self.feature_names, "weight": self.meta_learner.coef_})

        # Add intercept info
        intercept_row = pd.DataFrame(
            {"model": ["(Intercept)"], "weight": [self.meta_learner.intercept_]}
        )

        weights = pd.concat([weights, intercept_row], ignore_index=True)

        # Sort by absolute weight (descending)
        weights = weights.iloc[:-1].sort_values("weight", ascending=False, key=abs)

        # Add intercept back at end
        weights = pd.concat([weights, intercept_row], ignore_index=True)

        # Add percentage contribution (excluding intercept)
        total_weight = weights.iloc[:-1]["weight"].abs().sum()
        if total_weight > 0:
            weights.loc[weights.index[:-1], "contribution_pct"] = (
                weights.iloc[:-1]["weight"].abs() / total_weight * 100
            )
        else:
            weights.loc[weights.index[:-1], "contribution_pct"] = 0.0

        weights.loc[weights.index[-1], "contribution_pct"] = np.nan

        return weights

    def get_metrics(self) -> pd.DataFrame:
        """Calculate ensemble performance metrics.

        Returns
        -------
        DataFrame
            Performance metrics (RMSE, MAE, R^2) on training/CV data

        Examples
        --------
        >>> metrics = stack.get_metrics()
        >>> print(metrics)
        """
        # H-F2 fix: metrics here are computed on the exact meta-features the
        # meta-learner was trained on, so they are in-sample and optimistically
        # biased. Warn the caller so they know to use a held-out set for
        # unbiased estimates.
        warnings.warn(
            "get_metrics() / compare_to_candidates() report in-sample meta-learner "
            "performance. Use a held-out validation set for unbiased estimates.",
            UserWarning,
            stacklevel=2,
        )
        # Extract meta-features and actuals
        meta_X, meta_y, _ = self.stacks._prepare_meta_features()

        # Generate predictions
        ensemble_preds = self.meta_learner.predict(meta_X)

        # Calculate metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        metrics = pd.DataFrame(
            {
                "metric": ["rmse", "mae", "r_squared"],
                "value": [
                    np.sqrt(mean_squared_error(meta_y, ensemble_preds)),
                    mean_absolute_error(meta_y, ensemble_preds),
                    r2_score(meta_y, ensemble_preds),
                ],
            }
        )

        return metrics

    def compare_to_candidates(self) -> pd.DataFrame:
        """Compare ensemble performance to individual base models.

        Returns
        -------
        DataFrame
            Metrics for ensemble vs each candidate model

        Examples
        --------
        >>> comparison = stack.compare_to_candidates()
        >>> print(comparison)
        """
        # H-F2 fix: metrics here are computed on the exact meta-features the
        # meta-learner was trained on, so they are in-sample and optimistically
        # biased. Warn the caller so they know to use a held-out set for
        # unbiased estimates.
        warnings.warn(
            "get_metrics() / compare_to_candidates() report in-sample meta-learner "
            "performance. Use a held-out validation set for unbiased estimates.",
            UserWarning,
            stacklevel=2,
        )
        # Get ensemble metrics
        ensemble_metrics = self.get_metrics()

        # Calculate metrics for each candidate
        meta_X, meta_y, feature_names = self.stacks._prepare_meta_features()

        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        all_metrics = []

        # Ensemble
        ensemble_preds = self.meta_learner.predict(meta_X)
        all_metrics.append(
            {
                "model": "Ensemble",
                "rmse": np.sqrt(mean_squared_error(meta_y, ensemble_preds)),
                "mae": mean_absolute_error(meta_y, ensemble_preds),
                "r_squared": r2_score(meta_y, ensemble_preds),
            }
        )

        # Individual candidates
        for i, feature_name in enumerate(feature_names):
            candidate_preds = meta_X.iloc[:, i]
            all_metrics.append(
                {
                    "model": feature_name,
                    "rmse": np.sqrt(mean_squared_error(meta_y, candidate_preds)),
                    "mae": mean_absolute_error(meta_y, candidate_preds),
                    "r_squared": r2_score(meta_y, candidate_preds),
                }
            )

        comparison = pd.DataFrame(all_metrics)
        comparison = comparison.sort_values("rmse")

        return comparison


_SIMPLE_ENSEMBLE_TYPES = ("mean", "median")


_META_CROSSFIT_FOLDS = 5


def _contiguous_folds(n: int, k: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """``k`` contiguous, unshuffled blocks of ``range(n)`` as (train, test) pairs."""
    idx = np.arange(n)
    blocks = np.array_split(idx, k)
    return [(np.setdiff1d(idx, b, assume_unique=True), b) for b in blocks]


def _clone_meta_learner(meta_learner: Any) -> Optional[Any]:
    """Unfitted copy of a meta-learner with the same configuration, or None."""
    if isinstance(meta_learner, _ParsnipMetaLearner):
        return _ParsnipMetaLearner(meta_learner.spec)
    try:
        from sklearn.base import clone

        return clone(meta_learner)
    except Exception:
        return None


def _meta_data_key(meta_X: pd.DataFrame, y: np.ndarray) -> str:
    import hashlib

    h = hashlib.sha1()
    h.update(repr(list(meta_X.columns)).encode())
    h.update(np.ascontiguousarray(meta_X.to_numpy(dtype=float)).tobytes())
    h.update(np.ascontiguousarray(y, dtype=float).tobytes())
    return h.hexdigest()


def _conformal_abs_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Finite-sample split-conformal quantile of absolute residuals.

    The half-width is the ``k``-th smallest absolute residual with
    ``k = ceil((n + 1)(1 - alpha))``. When ``k > n`` (``alpha < 1 / (n + 1)``)
    exact split conformal is infinite; the largest residual is returned
    instead, with a ``UserWarning``, and the coverage guarantee does not hold.
    """
    abs_r = np.abs(np.asarray(residuals, dtype=float))
    abs_r = abs_r[np.isfinite(abs_r)]
    n = len(abs_r)
    if n == 0:
        raise ValueError("No finite calibration residuals available for intervals.")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        warnings.warn(
            f"alpha={alpha} needs more than {n} calibration residuals for a finite "
            f"split-conformal interval (k = ceil((n + 1)(1 - alpha)) = {k} > n). The "
            "largest residual is used, so the finite-sample coverage guarantee does "
            "not hold. Calibrate on more rows or use a larger alpha.",
            UserWarning,
            stacklevel=3,
        )
        k = n
    return float(np.sort(abs_r)[max(k, 1) - 1])


def _validate_alpha(alpha: float) -> float:
    if (
        isinstance(alpha, bool)
        or not isinstance(alpha, (int, float, np.floating))
        or not (0.0 < float(alpha) < 1.0)
    ):
        raise ValueError(f"alpha must be a number in (0, 1), got {alpha!r}.")
    return float(alpha)


def _member_outcome(model: Any) -> Optional[str]:
    """Best-effort outcome column name of a fitted member."""
    getter = getattr(model, "_forecast_outcome_column", None)
    if callable(getter):
        try:
            col = getter()
            if col:
                return col
        except Exception:
            pass
    blueprint = getattr(model, "blueprint", None)
    formula = getattr(blueprint, "formula", None)
    if isinstance(formula, str) and "~" in formula:
        return formula.split("~")[0].strip()
    return None


def _collect_member_forecasts(
    models: Dict[str, Any], h: Optional[int], new_data: Optional[pd.DataFrame]
) -> Tuple[Dict[str, np.ndarray], Optional[pd.Series]]:
    """Call ``forecast(horizon=h, new_data=)`` on every member.

    Returns per-member ``.pred`` vectors and the shared forecast dates (None
    when members return no ``date`` column). Raises when a member cannot
    forecast, dates disagree, or horizons differ.
    """
    member_preds: Dict[str, np.ndarray] = {}
    dates = None
    for name, model in models.items():
        if not hasattr(model, "forecast"):
            raise TypeError(
                f"Member {name!r} ({type(model).__name__}) has no forecast() method; "
                "use WorkflowFit members or call predict() with future data."
            )
        fc = model.forecast(horizon=h, new_data=new_data)
        fc = fc.reset_index(drop=True)
        member_preds[name] = np.asarray(fc[".pred"].values, dtype=float)
        if "date" in fc.columns:
            member_dates = pd.Series(fc["date"].values)
            if dates is None:
                dates = member_dates
            elif len(member_dates) == len(dates) and not member_dates.equals(dates):
                raise ValueError(
                    f"Member {name!r} forecast dates differ from the other members'; "
                    "members must share the training date index and frequency."
                )
    lengths = {k: len(v) for k, v in member_preds.items()}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"Member forecasts have different lengths: {lengths}")
    return member_preds, dates


def _refit_member(name: str, model: Any, data: pd.DataFrame, **fit_kwargs) -> Any:
    """Refit one ensemble member on ``data`` (WorkflowFit via ``.workflow``,
    or an unfitted Workflow)."""
    spec = getattr(model, "workflow", None)
    if spec is not None and hasattr(spec, "fit"):
        return spec.fit(data, **fit_kwargs)
    if not hasattr(model, "predict") and hasattr(model, "fit"):
        return model.fit(data, **fit_kwargs)
    raise TypeError(
        f"Member {name!r} ({type(model).__name__}) cannot be refitted: "
        "expected a WorkflowFit (with .workflow) or an unfitted Workflow."
    )


# ----------------------------------------------------------------------
# parsnip meta-learner support (modeltime.ensemble ensemble_model_spec)
# ----------------------------------------------------------------------
_META_TARGET = "meta_outcome_"


def _is_model_spec(obj: Any) -> bool:
    try:
        from py_parsnip.model_spec import ModelSpec
    except ImportError:  # pragma: no cover - py_parsnip is a core package
        return False
    return isinstance(obj, ModelSpec)


def _safe_meta_names(names: List[str]) -> List[str]:
    """Formula-safe, unique column names for meta-features."""
    import re

    safe: List[str] = []
    for i, n in enumerate(names):
        s = re.sub(r"\W", "_", str(n))
        if not s or s[0].isdigit() or s.startswith("_"):
            s = f"m{i}_{s}"
        base, k = s, 1
        while s in safe or s == _META_TARGET:
            s = f"{base}_{k}"
            k += 1
        safe.append(s)
    return safe


class _ParsnipMetaLearner:
    """Adapter that fits a parsnip ``ModelSpec`` on stacking meta-features and
    exposes the sklearn-style ``predict`` / ``coef_`` / ``intercept_`` surface
    BlendedStack relies on.

    ``coef_`` / ``intercept_`` are populated only when the fitted model reports
    an intercept plus one coefficient per member (a linear blend); otherwise
    they stay None.
    """

    def __init__(self, spec: Any):
        self.spec = spec
        self.fit_ = None
        self.columns_: Optional[List[str]] = None
        self.safe_columns_: Optional[List[str]] = None
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: Optional[float] = None

    @property
    def model_type(self) -> str:
        return getattr(self.spec, "model_type", type(self.spec).__name__)

    def _to_safe(self, X: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(X)
        cols = list(X.columns)
        if cols != self.columns_:
            # Columns are matched by NAME only. A frame with the right number of
            # columns but different names (renamed, or a bare array) is refused:
            # mapping it by position would silently feed one member's
            # predictions into another member's slot.
            missing = [c for c in self.columns_ if c not in cols]
            if missing:
                raise ValueError(
                    f"Meta-learner expects columns {self.columns_}, got {cols}; "
                    f"missing {missing}. Columns are matched by name, not position."
                )
            X = X[self.columns_]
        X = X.copy()
        X.columns = self.safe_columns_
        return X.reset_index(drop=True)

    def fit(self, meta_X: pd.DataFrame, meta_y: Any) -> "_ParsnipMetaLearner":
        self.columns_ = list(meta_X.columns)
        self.safe_columns_ = _safe_meta_names(self.columns_)
        df = self._to_safe(meta_X)
        df[_META_TARGET] = np.asarray(meta_y, dtype=float)
        formula = f"{_META_TARGET} ~ " + " + ".join(self.safe_columns_)
        self.fit_ = self.spec.fit(df, formula)
        self.coef_, self.intercept_ = self._linear_coefficients()
        return self

    def _linear_coefficients(self) -> Tuple[Optional[np.ndarray], Optional[float]]:
        try:
            coefs = self.fit_.extract_outputs()[1]
        except Exception:
            return None, None
        if not isinstance(coefs, pd.DataFrame) or "variable" not in coefs.columns:
            return None, None
        value_col = next((c for c in ("coefficient", "estimate") if c in coefs.columns), None)
        if value_col is None:
            return None, None
        lookup = dict(zip(coefs["variable"].astype(str), coefs[value_col]))
        intercept_key = next(
            (k for k in ("Intercept", "(Intercept)", "intercept") if k in lookup), None
        )
        if intercept_key is None or not all(c in lookup for c in self.safe_columns_):
            return None, None
        try:
            coef = np.array([float(lookup[c]) for c in self.safe_columns_], dtype=float)
            return coef, float(lookup[intercept_key])
        except (TypeError, ValueError):
            return None, None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.fit_ is None:
            raise ValueError("Meta-learner is not fitted.")
        out = self.fit_.predict(self._to_safe(X))
        return np.asarray(out[".pred"].values, dtype=float)

    def __repr__(self) -> str:
        return f"_ParsnipMetaLearner(model_type={self.model_type!r})"


def _python_scalar(v: Any) -> Any:
    return v.item() if isinstance(v, np.generic) else v


def _meta_resample_splits(
    n: int, resamples: Any, v: int, seed: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if isinstance(resamples, str):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 2:
            raise ValueError(f"v must be an integer >= 2, got {v!r}.")
        if resamples == "blocked":
            if int(v) > n:
                raise ValueError(f"v={v} exceeds the number of stacking rows ({n}).")
            return _contiguous_folds(n, int(v))
        if resamples == "vfold":
            from sklearn.model_selection import KFold

            splitter = KFold(n_splits=int(v), shuffle=True, random_state=seed)
        elif resamples == "time_series":
            from sklearn.model_selection import TimeSeriesSplit

            splitter = TimeSeriesSplit(n_splits=int(v))
        else:
            raise ValueError(
                "resamples must be 'blocked', 'vfold', 'time_series' or a list of "
                f"(train_idx, test_idx) pairs, got {resamples!r}."
            )
        return [(np.asarray(a), np.asarray(b)) for a, b in splitter.split(np.arange(n))]
    try:
        splits = [(np.asarray(a, dtype=int), np.asarray(b, dtype=int)) for a, b in resamples]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "resamples must be 'blocked', 'vfold', 'time_series' or a list of "
            "(train_idx, test_idx) positional index pairs."
        ) from exc
    if not splits:
        raise ValueError("resamples list is empty.")
    for tr, te in splits:
        if (
            len(tr) == 0
            or len(te) == 0
            or tr.max() >= n
            or te.max() >= n
            or min(tr.min(), te.min()) < 0
        ):
            raise ValueError(
                f"resamples index pairs must be non-empty positions within 0..{n - 1}."
            )
    return splits


def _meta_score(metric: Any, truth: np.ndarray, estimate: np.ndarray) -> float:
    if metric is None:
        return float(np.sqrt(np.mean((truth - estimate) ** 2)))
    if not callable(metric):
        raise ValueError("metric must be a callable metric(truth, estimate) when tuning.")
    res = metric(pd.Series(truth), pd.Series(estimate))
    if isinstance(res, pd.DataFrame):
        res = res["value"].iloc[0] if "value" in res.columns else res.iloc[0, -1]
    return float(res)


def _meta_metric_direction(metric: Any) -> str:
    """``"minimize"`` or ``"maximize"`` for a grid-scoring metric callable."""
    if metric is None:
        return "minimize"  # default RMSE
    if not callable(metric):
        raise ValueError("metric must be a callable metric(truth, estimate) when tuning.")
    direction = getattr(metric, "direction", None)
    if direction is not None:
        direction = str(direction).lower()
        if direction not in ("minimize", "maximize"):
            raise ValueError(
                f"metric.direction must be 'minimize' or 'maximize', got {direction!r}."
            )
        return direction
    from py_yardstick import resolve_metric_direction

    name = getattr(metric, "__name__", None) or type(metric).__name__
    return resolve_metric_direction(str(name), stacklevel=5)


def _check_meta_grid_params(spec: Any, columns: List[Any]) -> None:
    """Raise ``ValueError`` naming grid columns the meta-learner does not accept.

    Valid names are the arguments already set on the spec plus the parameters of
    its parsnip constructor (``py_parsnip.<model_type>``). Validation is skipped
    when that constructor cannot be resolved or takes ``**kwargs``.
    """
    import inspect

    import py_parsnip

    ctor = getattr(py_parsnip, str(getattr(spec, "model_type", "")), None)
    if ctor is None or not callable(ctor):
        return
    try:
        params = inspect.signature(ctor).parameters
    except (TypeError, ValueError):
        return
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return
    valid = set(params) | set(getattr(spec, "args", {}) or {})
    unknown = [str(c) for c in columns if c not in valid]
    if unknown:
        raise ValueError(
            f"grid parameter(s) {unknown} are not arguments of the "
            f"{spec.model_type!r} meta-learner; valid arguments: {sorted(valid)}."
        )


def _tune_meta_learner(
    spec: Any,
    meta_X: pd.DataFrame,
    meta_y: pd.Series,
    grid: Any,
    resamples: Any,
    v: int,
    seed: int,
    metric: Any,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Grid-search a parsnip meta-learner by resampling meta-feature rows."""
    import itertools

    if isinstance(grid, pd.DataFrame):
        grid_df = grid.reset_index(drop=True)
    elif isinstance(grid, dict):
        keys = list(grid.keys())
        values = [list(grid[k]) if np.ndim(grid[k]) else [grid[k]] for k in keys]
        grid_df = pd.DataFrame(list(itertools.product(*values)), columns=keys)
    else:
        raise ValueError("grid must be a DataFrame or a dict of {arg: [values]}.")
    if grid_df.empty or grid_df.shape[1] == 0:
        raise ValueError("grid has no candidate parameter values.")
    _check_meta_grid_params(spec, list(grid_df.columns))

    direction = _meta_metric_direction(metric)
    splits = _meta_resample_splits(len(meta_X), resamples, v, seed)
    y = np.asarray(meta_y, dtype=float)
    rows = []
    for _, cand in grid_df.iterrows():
        params = {k: _python_scalar(val) for k, val in cand.items()}
        cand_spec = spec.set_args(**params)
        scores = []
        for tr, te in splits:
            learner = _ParsnipMetaLearner(cand_spec).fit(meta_X.iloc[tr], y[tr])
            scores.append(_meta_score(metric, y[te], learner.predict(meta_X.iloc[te])))
        scores = np.asarray(scores, dtype=float)
        n = len(scores)
        rows.append(
            {
                **params,
                "mean": float(np.mean(scores)),
                "std_err": float(np.std(scores, ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
                "n": n,
            }
        )
    results = pd.DataFrame(rows)
    if not np.isfinite(results["mean"]).any():
        raise ValueError("Every meta-learner grid candidate produced a non-finite metric.")
    results.attrs["direction"] = direction
    means = results["mean"].to_numpy()
    best_idx = int(np.nanargmax(means) if direction == "maximize" else np.nanargmin(means))
    best = {k: _python_scalar(results.loc[best_idx, k]) for k in grid_df.columns}
    return results, best


@dataclass
class SimpleEnsemble:
    """Simple model ensemble with equal or custom weights.

    Combines predictions from multiple fitted models via weighted averaging
    (or an unweighted median) without the full stacking/meta-learning
    machinery. Mirrors modeltime.ensemble's ``ensemble_average(type=)`` and
    ``ensemble_weighted(loadings, scale_loadings=)``, including forecasting,
    residual-calibrated prediction intervals and refitting.

    Parameters
    ----------
    models : dict
        Dict of {name: fitted_model} where fitted_model is a ModelFit
        or WorkflowFit with a predict() method.
    weights : dict, optional
        Dict of {name: weight} (modeltime "loadings") for each model. If None,
        uses equal weights. Only valid with ``type="mean"``.
    type : {"mean", "median"}, default "mean"
        Combination rule. ``"median"`` takes the unweighted per-row median of
        member predictions; passing ``weights`` with it raises ``ValueError``.
    scale_loadings : bool, default True
        When True, weights are normalized to sum to 1 (the historical
        behaviour). When False, raw weights are used as given, so the ensemble
        is ``sum_k w_k * pred_k``.

    Examples
    --------
    >>> ensemble = SimpleEnsemble(
    ...     models={"linear": linear_fit, "tree": tree_fit},
    ...     weights={"linear": 0.6, "tree": 0.4}
    ... )
    >>> predictions = ensemble.predict(test_data)
    >>> ens = SimpleEnsemble(models={"arima": arima_wf_fit, "ets": ets_wf_fit})
    >>> ens = ens.calibrate(holdout)            # residuals for intervals
    >>> ens.forecast(h=12, alpha=0.05)          # date, .pred, .pred_lower, .pred_upper
    >>> ens_full = ens.refit(full_history)      # refit every member
    """

    models: Dict[str, Any]
    weights: Optional[Dict[str, float]] = None
    type: str = "mean"
    scale_loadings: bool = True
    _is_fitted: bool = field(default=False, repr=False)
    _calibration_residuals: Optional[np.ndarray] = field(default=None, repr=False)

    def __post_init__(self):
        if len(self.models) == 0:
            raise ValueError("At least one model is required.")
        if self.type not in _SIMPLE_ENSEMBLE_TYPES:
            raise ValueError(f"type must be one of {_SIMPLE_ENSEMBLE_TYPES}, got {self.type!r}.")
        if self.type == "median":
            if self.weights is not None:
                raise ValueError(
                    "type='median' is an unweighted combination; weights must be None. "
                    "Use type='mean' for a weighted ensemble."
                )
            n = len(self.models)
            self.weights = {k: 1.0 / n for k in self.models}
        elif self.weights is not None:
            missing = set(self.models.keys()) - set(self.weights.keys())
            if missing:
                raise ValueError(f"Weights missing for models: {missing}")
            extra = set(self.weights.keys()) - set(self.models.keys())
            if extra:
                raise ValueError(f"Weights given for models not in the ensemble: {extra}")
            if not all(np.isfinite(float(v)) for v in self.weights.values()):
                raise ValueError("Weights must be finite numbers.")
            if self.scale_loadings:
                # Normalize weights
                total = sum(self.weights.values())
                if total <= 0:
                    raise ValueError("Weights must sum to a positive value.")
                self.weights = {k: v / total for k, v in self.weights.items()}
            else:
                self.weights = {k: float(v) for k, v in self.weights.items()}
        else:
            n = len(self.models)
            self.weights = {k: 1.0 / n for k in self.models}
        if self._calibration_residuals is not None:
            self._calibration_residuals = np.asarray(self._calibration_residuals, dtype=float)
        # Fitted models (ModelFit/WorkflowFit) already expose predict(); unfitted
        # specs (ModelSpec/Workflow) only expose fit(). Only the former can serve
        # predict() immediately, so derive _is_fitted from that instead of
        # hardcoding True — otherwise the "call fit() first" guard below can
        # never fire.
        self._is_fitted = all(hasattr(model, "predict") for model in self.models.values())

    # ------------------------------------------------------------------
    # combination helpers
    # ------------------------------------------------------------------
    def _combine(self, member_preds: Dict[str, np.ndarray]) -> np.ndarray:
        """Combine aligned per-member prediction vectors."""
        if self.type == "median":
            return np.median(np.vstack([member_preds[k] for k in self.models]), axis=0)
        weighted_sum = np.zeros(len(next(iter(member_preds.values()))))
        for name in self.models:
            weighted_sum += self.weights[name] * member_preds[name]
        return weighted_sum

    def _member_predictions(self, new_data: pd.DataFrame) -> Dict[str, np.ndarray]:
        preds = {}
        for name, model in self.models.items():
            p = np.asarray(model.predict(new_data)[".pred"].values, dtype=float)
            preds[name] = p
        lengths = {k: len(v) for k, v in preds.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(
                f"Member predictions have different lengths {lengths}; a member's "
                "preprocessing dropped rows. Remove NaNs from new_data first."
            )
        return preds

    def _interval_half_width(self, alpha: float) -> float:
        if self._calibration_residuals is None:
            warnings.warn(
                "Prediction intervals use the members' in-sample training residuals "
                "because calibrate() has not been called. In-sample residuals are "
                "smaller than out-of-sample errors, so these bands under-cover. Call "
                "calibrate(holdout) with weeks the members were not trained on.",
                UserWarning,
                stacklevel=3,
            )
        residuals = self.get_calibration_residuals()
        return _conformal_abs_quantile(residuals, alpha)

    def predict(
        self, new_data: pd.DataFrame, type: str = "numeric", alpha: float = 0.05
    ) -> pd.DataFrame:
        """Generate ensemble predictions.

        Parameters
        ----------
        new_data : DataFrame
            New data to make predictions on
        type : {"numeric", "pred_int"}, default "numeric"
            ``"pred_int"`` adds residual-calibrated ``.pred_lower`` /
            ``.pred_upper`` (symmetric split-conformal interval from
            :meth:`calibrate` residuals, else in-sample ensemble residuals).
        alpha : float, default 0.05
            Two-sided tail for ``type="pred_int"`` (coverage ``1 - alpha``).

        Returns
        -------
        DataFrame
            Predictions with column ".pred" (plus ".pred_lower"/".pred_upper"
            when ``type="pred_int"``)
        """
        if type not in ("numeric", "pred_int"):
            raise ValueError(f"type must be 'numeric' or 'pred_int', got {type!r}.")
        if type == "pred_int":
            alpha = _validate_alpha(alpha)
        if not self._is_fitted:
            raise ValueError("Ensemble has no fitted models. Call fit() first.")

        pred = self._combine(self._member_predictions(new_data))
        out = pd.DataFrame({".pred": pred})
        if type == "pred_int":
            q = self._interval_half_width(alpha)
            out[".pred_lower"] = pred - q
            out[".pred_upper"] = pred + q
        return out

    def forecast(
        self,
        h: Optional[int] = None,
        new_data: Optional[pd.DataFrame] = None,
        alpha: Optional[float] = None,
        horizon: Optional[int] = None,
    ) -> pd.DataFrame:
        """Forecast ``h`` steps ahead by combining member ``forecast()`` output.

        Each member must expose ``forecast(horizon=, new_data=)`` (e.g.
        ``WorkflowFit``), which generates the future dates from its training
        dates. Member forecasts are combined with the ensemble rule.

        Parameters
        ----------
        h : int, optional
            Forecast horizon. ``horizon`` is an alias. When omitted and
            ``new_data`` is given, the horizon is ``len(new_data)``.
        new_data : DataFrame, optional
            Future exogenous predictors passed to every member.
        alpha : float, optional
            When set, adds residual-calibrated ``.pred_lower`` / ``.pred_upper``
            with coverage ``1 - alpha`` (constant half-width, as in
            modeltime's calibration-based ensemble intervals).

        Returns
        -------
        DataFrame
            ``date`` (when members return one), ``.pred`` and optional
            ``.pred_lower`` / ``.pred_upper``, with a RangeIndex.
        """
        if h is not None and horizon is not None and h != horizon:
            raise ValueError("Pass only one of h / horizon (they are aliases).")
        h = h if h is not None else horizon
        if alpha is not None:
            alpha = _validate_alpha(alpha)
        if not self._is_fitted:
            raise ValueError("Ensemble has no fitted models. Call fit() first.")

        member_preds, dates = _collect_member_forecasts(self.models, h, new_data)

        pred = self._combine(member_preds)
        out = pd.DataFrame({".pred": pred})
        if dates is not None and len(dates) == len(out):
            out.insert(0, "date", dates.values)
        if alpha is not None:
            q = self._interval_half_width(alpha)
            out[".pred_lower"] = pred - q
            out[".pred_upper"] = pred + q
        return out

    # ------------------------------------------------------------------
    # calibration / intervals
    # ------------------------------------------------------------------
    def calibrate(self, data: pd.DataFrame, outcome: Optional[str] = None) -> "SimpleEnsemble":
        """Store out-of-sample ensemble residuals for prediction intervals.

        Analogue of ``modeltime_calibrate()``: ``data`` should be a hold-out
        window the members were *not* trained on. Residuals are
        ``data[outcome] - ensemble.predict(data)``.

        Parameters
        ----------
        data : DataFrame
            Calibration data including the outcome column.
        outcome : str, optional
            Outcome column; inferred from the members' formula when omitted.

        Returns
        -------
        SimpleEnsemble
            A new ensemble with the calibration residuals stored (like
            :meth:`refit`); this ensemble is unchanged. Use the return value:
            ``ens = ens.calibrate(holdout)``.
        """
        if not self._is_fitted:
            raise ValueError("Ensemble has no fitted models. Call fit() first.")
        if outcome is None:
            for model in self.models.values():
                outcome = _member_outcome(model)
                if outcome:
                    break
        if not outcome or outcome not in data.columns:
            raise ValueError(
                f"calibrate() needs the outcome column in data (outcome={outcome!r}); "
                "pass outcome= explicitly if it cannot be inferred."
            )
        pred = self.predict(data)[".pred"].to_numpy()
        actual = np.asarray(data[outcome].values, dtype=float)
        if len(actual) != len(pred):
            raise ValueError(
                "Calibration predictions do not align with data rows "
                f"({len(pred)} vs {len(actual)}); remove rows with missing values."
            )
        return self._copy_with(_calibration_residuals=actual - pred)

    def _copy_with(self, **overrides: Any) -> "SimpleEnsemble":
        """A new ensemble with the same members and settings, plus ``overrides``."""
        kwargs = dict(
            models=dict(self.models),
            weights=None if self.type == "median" else dict(self.weights),
            type=self.type,
            scale_loadings=self.scale_loadings,
            _calibration_residuals=(
                None
                if self._calibration_residuals is None
                else np.array(self._calibration_residuals, dtype=float)
            ),
        )
        kwargs.update(overrides)
        return SimpleEnsemble(**kwargs)

    def _training_residuals(self) -> np.ndarray:
        """In-sample ensemble residuals from members' extract_outputs()."""
        actuals = None
        fitted: Dict[str, np.ndarray] = {}
        for name, model in self.models.items():
            if not hasattr(model, "extract_outputs"):
                raise ValueError(
                    f"Member {name!r} has no extract_outputs(); call calibrate(data) "
                    "to supply residuals for prediction intervals."
                )
            outputs = model.extract_outputs()[0]
            if "split" in outputs.columns:
                outputs = outputs[outputs["split"] == "train"]
            fitted[name] = np.asarray(outputs["fitted"].values, dtype=float)
            if actuals is None:
                actuals = np.asarray(outputs["actuals"].values, dtype=float)
        lengths = {k: len(v) for k, v in fitted.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(
                f"Members have different numbers of training rows {lengths}; call "
                "calibrate(data) to supply residuals for prediction intervals."
            )
        resid = actuals - self._combine(fitted)
        return resid[np.isfinite(resid)]

    def get_calibration_residuals(self) -> np.ndarray:
        """Residuals used for intervals: calibrate() residuals if set, else
        in-sample ensemble training residuals."""
        if self._calibration_residuals is not None:
            return np.asarray(self._calibration_residuals, dtype=float)
        return self._training_residuals()

    # ------------------------------------------------------------------
    # refitting
    # ------------------------------------------------------------------
    def refit(
        self,
        data: pd.DataFrame,
        recalibrate: Optional[pd.DataFrame] = None,
        **fit_kwargs,
    ) -> "SimpleEnsemble":
        """Refit every member on ``data`` and return a new ensemble.

        Analogue of ``modeltime_refit()``: each member's underlying workflow
        (``WorkflowFit.workflow``) is re-fitted on ``data``, typically the full
        history before forecasting. Weights, ``type`` and ``scale_loadings``
        carry over; the original is unchanged.

        Parameters
        ----------
        data : DataFrame
            Data every member is refit on.
        recalibrate : DataFrame, optional
            Hold-out window the refit members were *not* trained on. When given,
            the refit ensemble is calibrated on it, so its intervals describe
            the new members. When omitted, any residuals stored by
            :meth:`calibrate` are carried over unchanged and a ``UserWarning``
            says the band still describes the old members (it is usually wider
            than the new members need, so it stays conservative).
        **fit_kwargs
            Passed to each member's refit.
        """
        refitted = {
            name: _refit_member(name, model, data, **fit_kwargs)
            for name, model in self.models.items()
        }
        out = self._copy_with(models=refitted)
        if recalibrate is not None:
            return out.calibrate(recalibrate)
        if self._calibration_residuals is not None:
            warnings.warn(
                "refit() carries the calibration residuals of the old members over to "
                "the refit ensemble, so prediction intervals still describe the old "
                "members. Pass recalibrate=<hold-out frame> to calibrate the new members.",
                UserWarning,
                stacklevel=2,
            )
        return out

    def fit(self, data: pd.DataFrame, outcome: str, **fit_kwargs) -> "SimpleEnsemble":
        """Fit all base models on the provided data.

        This is a convenience method that fits each model in the ensemble.
        Models must be unfitted Workflow objects (with fit() method that
        accepts a DataFrame).

        Parameters
        ----------
        data : DataFrame
            Training data
        outcome : str
            Name of the outcome column (unused directly, but models
            use it via their formula/recipe)
        **fit_kwargs
            Additional keyword arguments passed to each model's fit()

        Returns
        -------
        SimpleEnsemble
            Self with fitted models
        """
        fitted = {}
        for name, model in self.models.items():
            if hasattr(model, "fit"):
                fitted[name] = model.fit(data, **fit_kwargs)
            else:
                # Already fitted
                fitted[name] = model

        self.models = fitted
        self._is_fitted = True
        return self

    def get_model_weights(self) -> pd.DataFrame:
        """Return model weights as a DataFrame.

        For ``type="median"`` the 1/n weights are placeholders: the median
        combination does not read them, so they are not used to form the
        prediction and the table does not describe an equal-weight mean.

        Returns
        -------
        DataFrame
            Columns: model, weight
        """
        return pd.DataFrame(
            {"model": list(self.weights.keys()), "weight": list(self.weights.values())}
        )


# ----------------------------------------------------------------------
# Nested (per-group) ensembles: modeltime.ensemble ensemble_nested_average /
# ensemble_nested_weighted
# ----------------------------------------------------------------------
_NESTED_ENSEMBLE_TYPES = ("average", "weighted")
_NESTED_AVERAGE_TYPES = ("mean", "median")
# metric name -> True when larger is better
_NESTED_METRICS = {"rmse": False, "mae": False, "mape": False, "smape": False, "r_squared": True}


def _accuracy_metrics(truth: np.ndarray, estimate: np.ndarray) -> Dict[str, float]:
    truth = np.asarray(truth, dtype=float)
    estimate = np.asarray(estimate, dtype=float)
    ok = np.isfinite(truth) & np.isfinite(estimate)
    t, e = truth[ok], estimate[ok]
    n = int(len(t))
    if n == 0:
        return {m: np.nan for m in _NESTED_METRICS} | {"n": 0}
    err = t - e
    nz = t != 0
    denom = np.abs(t) + np.abs(e)
    sst = float(np.sum((t - t.mean()) ** 2))
    return {
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "mape": float(np.mean(np.abs(err[nz] / t[nz])) * 100) if nz.any() else np.nan,
        "smape": (
            float(np.mean(np.where(denom > 0, 2 * np.abs(err) / np.where(denom > 0, denom, 1), 0)))
            * 100
        ),
        "r_squared": float(1 - np.sum(err**2) / sst) if sst > 0 else np.nan,
        "n": n,
    }


@dataclass
class NestedEnsemble:
    """Per-group ensemble of several ``NestedWorkflowFit`` members.

    Python counterpart of modeltime.ensemble ``ensemble_nested_average()`` and
    ``ensemble_nested_weighted()``. Every member is a ``Workflow.fit_nested()``
    result on the same group column; the ensemble combines, *within each
    group*, that group's member models.

    Parameters
    ----------
    models : dict
        ``{name: NestedWorkflowFit}``. All members must share ``group_col``.
    type : {"average", "weighted"}, default "average"
        ``"average"`` combines members with ``average`` (mean or median).
        ``"weighted"`` ranks members per group by ``metric`` on ``test_data``
        and gives the top ``model_id_sel`` ranks the (scaled) ``loadings``;
        lower-ranked members get weight 0.
    average : {"mean", "median"}, default "mean"
        Combination rule for ``type="average"``.
    test_data : DataFrame, optional
        Hold-out rows (with the group column and outcome) used for per-group
        ranking (``type="weighted"``), :meth:`accuracy` and forecast
        intervals. When omitted, the rows stored by the members'
        ``evaluate()`` calls are used if every member was evaluated.
    metric : {"rmse", "mae", "mape", "smape", "r_squared"}, default "rmse"
        Ranking metric for ``type="weighted"`` (``r_squared`` is maximised).
    loadings : list of float, optional
        Rank loadings (rank 1 first). Defaults to ``k, k-1, ..., 1`` where
        ``k = model_id_sel`` (or the number of members). Its length sets
        ``k`` when ``model_id_sel`` is omitted.
    model_id_sel : int, optional
        Number of top-ranked members kept per group.
    scale_loadings : bool, default True
        Normalise each group's selected loadings to sum to 1.
    outcome : str, optional
        Outcome column; inferred from the members' formula when omitted.
    group_weights : dict, optional
        Explicit ``{group: {member: weight}}`` for ``type="average"`` with
        ``average="mean"``; overrides the equal weights of the named groups
        (groups not named keep equal weights, members not named in a group get
        weight 0). Unknown groups or members raise ``ValueError``. Weights are
        normalised to sum to 1 per group when ``scale_loadings``.

    Examples
    --------
    >>> lin = workflow().add_formula("y ~ x").add_model(linear_reg()).fit_nested(train, "store")
    >>> rf = workflow().add_formula("y ~ x").add_model(rf_spec).fit_nested(train, "store")
    >>> ens = NestedEnsemble({"lin": lin, "rf": rf}, type="weighted",
    ...                      test_data=test, metric="rmse", model_id_sel=1)
    >>> ens.get_model_weights()      # store, model, rank, rmse, weight
    >>> ens.predict(test)            # store, .pred (row order of test)
    >>> ens.accuracy()               # per-group accuracy of members + ensemble
    """

    models: Dict[str, Any]
    type: str = "average"
    average: str = "mean"
    test_data: Optional[pd.DataFrame] = None
    metric: str = "rmse"
    loadings: Optional[List[float]] = None
    model_id_sel: Optional[int] = None
    scale_loadings: bool = True
    outcome: Optional[str] = None
    group_weights: Optional[Dict[Any, Dict[str, float]]] = None
    group_col: str = field(init=False)
    _calibrated: bool = field(init=False, repr=False, default=False)
    _weights: Dict[Any, Dict[str, float]] = field(init=False, repr=False)
    _ranks: Dict[Any, Dict[str, float]] = field(init=False, repr=False)
    _scores: Dict[Any, Dict[str, float]] = field(init=False, repr=False)
    _group_residuals: Optional[Dict[Any, np.ndarray]] = field(init=False, repr=False)

    def __post_init__(self):
        if not self.models:
            raise ValueError("At least one NestedWorkflowFit member is required.")
        for name, m in self.models.items():
            if not (hasattr(m, "group_fits") and hasattr(m, "group_col") and hasattr(m, "predict")):
                raise TypeError(
                    f"Member {name!r} ({type(m).__name__}) is not a NestedWorkflowFit "
                    "(from Workflow.fit_nested())."
                )
        group_cols = {name: m.group_col for name, m in self.models.items()}
        if len(set(group_cols.values())) > 1:
            raise ValueError(f"All members must share the same group column; got {group_cols}.")
        self.group_col = next(iter(group_cols.values()))
        if self.type not in _NESTED_ENSEMBLE_TYPES:
            raise ValueError(f"type must be one of {_NESTED_ENSEMBLE_TYPES}, got {self.type!r}.")
        if self.average not in _NESTED_AVERAGE_TYPES:
            raise ValueError(
                f"average must be one of {_NESTED_AVERAGE_TYPES}, got {self.average!r}."
            )

        if self.outcome is None:
            for m in self.models.values():
                for gfit in m.group_fits.values():
                    self.outcome = _member_outcome(gfit)
                    break
                if self.outcome:
                    break
        if self.test_data is None:
            self.test_data = self._evaluated_test_data()
        if self.test_data is not None and self.group_col not in self.test_data.columns:
            raise ValueError(f"test_data has no group column {self.group_col!r}.")

        self._group_residuals = None
        self._calibrated = False
        self._ranks, self._scores = {}, {}
        if self.type == "weighted":
            if self.group_weights is not None:
                raise ValueError("group_weights requires type='average', not 'weighted'.")
            self._weights = self._rank_weights()
        else:
            self._weights = {
                g: {name: 1.0 / len(members) for name in members}
                for g, members in self._group_members().items()
            }
            if self.group_weights is not None:
                self._apply_group_weights()

    def _apply_group_weights(self) -> None:
        """Validate ``group_weights`` and overlay them on the equal weights."""
        if self.average != "mean":
            raise ValueError("group_weights requires average='mean'.")
        members_by_group = self._group_members()
        unknown = [g for g in self.group_weights if g not in members_by_group]
        if unknown:
            raise ValueError(
                f"group_weights names group(s) not in the members: {unknown}; "
                f"available groups: {list(members_by_group)}."
            )
        checked: Dict[Any, Dict[str, float]] = {}
        for g, w in self.group_weights.items():
            bad = [n for n in w if n not in members_by_group[g]]
            if bad:
                raise ValueError(
                    f"group_weights for group {g!r} names unknown member(s) {bad}; "
                    f"members for this group: {members_by_group[g]}."
                )
            vals = {n: float(w.get(n, 0.0)) for n in members_by_group[g]}
            if not all(np.isfinite(v) and v >= 0 for v in vals.values()) or sum(vals.values()) <= 0:
                raise ValueError(
                    f"group_weights for group {g!r} must be finite, non-negative and sum to > 0."
                )
            if self.scale_loadings:
                total = sum(vals.values())
                vals = {n: v / total for n, v in vals.items()}
            checked[g] = vals
        self._weights.update(checked)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _group_members(self) -> Dict[Any, List[str]]:
        """Ordered {group: [member names that fitted this group]}."""
        out: Dict[Any, List[str]] = {}
        for name, m in self.models.items():
            for g in m.group_fits:
                out.setdefault(g, []).append(name)
        return out

    def _evaluated_test_data(self) -> Optional[pd.DataFrame]:
        stored = [getattr(m, "group_test_data", None) for m in self.models.values()]
        if not all(stored):
            return None
        first = stored[0]
        return pd.concat([first[g] for g in first], ignore_index=True)

    def _member_group_preds(self, group: Any, rows: pd.DataFrame) -> Dict[str, np.ndarray]:
        preds = {}
        for name in self._group_members().get(group, []):
            p = np.asarray(self.models[name].predict(rows)[".pred"].values, dtype=float)
            if len(p) != len(rows):
                raise ValueError(
                    f"Member {name!r} returned {len(p)} predictions for {len(rows)} rows of "
                    f"group {group!r}; a member's preprocessing dropped rows. Remove NaNs first."
                )
            preds[name] = p
        return preds

    def _combine_group(self, group: Any, preds: Dict[str, np.ndarray]) -> np.ndarray:
        if self.type == "average" and self.average == "median":
            return np.median(np.vstack([preds[k] for k in preds]), axis=0)
        weights = self._weights[group]
        out = np.zeros(len(next(iter(preds.values()))))
        for name, p in preds.items():
            w = weights.get(name, 0.0)
            if w != 0.0:
                out = out + w * p
        return out

    def _require_test_data(self, purpose: str) -> pd.DataFrame:
        if self.test_data is None:
            raise ValueError(
                f"{purpose} needs hold-out test_data (with group column and outcome); pass "
                "test_data= or call evaluate(test) on every member first."
            )
        if not self.outcome or self.outcome not in self.test_data.columns:
            raise ValueError(
                f"test_data has no outcome column {self.outcome!r}; pass outcome= explicitly."
            )
        return self.test_data

    def _rank_weights(self) -> Dict[Any, Dict[str, float]]:
        test = self._require_test_data("type='weighted'")
        if self.metric not in _NESTED_METRICS:
            raise ValueError(
                f"metric must be one of {tuple(_NESTED_METRICS)}, got {self.metric!r}."
            )
        n_members = len(self.models)
        k = self.model_id_sel
        if k is not None:
            if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
                raise ValueError(f"model_id_sel must be a positive integer, got {k!r}.")
            if k > n_members:
                raise ValueError(f"model_id_sel={k} exceeds the number of members ({n_members}).")
        if self.loadings is not None:
            loads = [float(x) for x in self.loadings]
            if k is None:
                k = len(loads)
            if len(loads) != k or k > n_members:
                raise ValueError(
                    f"loadings must have one value per selected rank (model_id_sel={k}, "
                    f"members={n_members}); got {len(loads)} loadings."
                )
            if not all(np.isfinite(x) and x >= 0 for x in loads) or sum(loads) <= 0:
                raise ValueError("loadings must be finite, non-negative and sum to > 0.")
        else:
            k = k if k is not None else n_members
            loads = [float(k - i) for i in range(k)]

        larger_better = _NESTED_METRICS[self.metric]
        weights: Dict[Any, Dict[str, float]] = {}
        for g, members in self._group_members().items():
            rows = test[test[self.group_col] == g]
            weights[g] = {name: 0.0 for name in members}
            if len(rows) == 0:
                raise ValueError(
                    f"test_data has no rows for group {g!r}; cannot rank members for it."
                )
            preds = self._member_group_preds(g, rows)
            truth = rows[self.outcome].to_numpy(dtype=float)
            scores = {n: _accuracy_metrics(truth, p)[self.metric] for n, p in preds.items()}
            self._scores[g] = scores

            def sort_key(name, _scores=scores):
                s = _scores[name]
                if not np.isfinite(s):
                    return (1, 0.0)
                return (0, -s if larger_better else s)

            order = sorted(members, key=sort_key)  # stable: member order breaks ties
            self._ranks[g] = {name: float(i + 1) for i, name in enumerate(order)}
            selected = order[: min(k, len(order))]
            sel_loads = np.asarray(loads[: len(selected)], dtype=float)
            if self.scale_loadings:
                total = sel_loads.sum()
                if total <= 0:
                    raise ValueError(f"Selected loadings for group {g!r} sum to zero.")
                sel_loads = sel_loads / total
            for name, w in zip(selected, sel_loads):
                weights[g][name] = float(w)
        return weights

    def _compute_residuals(self, data: pd.DataFrame) -> Dict[Any, np.ndarray]:
        """Per-group ensemble residuals on ``data`` (groups without rows omitted)."""
        res = {}
        for g in self._group_members():
            rows = data[data[self.group_col] == g]
            if len(rows) == 0:
                continue
            pred = self._combine_group(g, self._member_group_preds(g, rows))
            r = rows[self.outcome].to_numpy(dtype=float) - pred
            res[g] = r[np.isfinite(r)]
        return res

    def _residuals_by_group(self) -> Dict[Any, np.ndarray]:
        if self._group_residuals is None:
            test = self._require_test_data("Prediction intervals")
            self._group_residuals = self._compute_residuals(test)
        return self._group_residuals

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    @property
    def group_names(self) -> List[Any]:
        return list(self._group_members().keys())

    def predict(
        self,
        new_data: pd.DataFrame,
        keep_submodels: bool = False,
        type: str = "numeric",
        alpha: float = 0.05,
    ) -> pd.DataFrame:
        """Per-group ensemble predictions in ``new_data`` row order.

        Parameters
        ----------
        new_data : DataFrame
            Rows with the group column.
        keep_submodels : bool, default False
            Add one ``.pred_<member>`` column per member (NaN for a group the
            member did not fit).
        type : {"numeric", "pred_int"}, default "numeric"
            ``"pred_int"`` adds ``.pred_lower`` / ``.pred_upper`` from a
            per-group split-conformal half-width of the ensemble's residuals
            (from :meth:`calibrate`, else ``test_data``).
        alpha : float, default 0.05
            Two-sided tail for ``type="pred_int"`` (coverage ``1 - alpha``).

        Returns
        -------
        DataFrame
            ``group_col``, ``date`` (when present in ``new_data``), ``.pred``,
            plus interval and member columns when requested.
        """
        if type not in ("numeric", "pred_int"):
            raise ValueError(f"type must be 'numeric' or 'pred_int', got {type!r}.")
        if type == "pred_int":
            alpha = _validate_alpha(alpha)
        if self.group_col not in new_data.columns:
            raise ValueError(f"Group column '{self.group_col}' not found in new_data")
        members_by_group = self._group_members()
        groups = list(pd.unique(new_data[self.group_col]))
        unseen = [g for g in groups if g not in members_by_group]
        if unseen:
            raise ValueError(
                f"New group(s) not seen during training: {unseen}. "
                f"Available groups: {list(members_by_group)}"
            )
        residuals = self._residuals_by_group() if type == "pred_int" else {}
        pred = np.full(len(new_data), np.nan)
        lower = np.full(len(new_data), np.nan)
        upper = np.full(len(new_data), np.nan)
        sub = {name: np.full(len(new_data), np.nan) for name in self.models}
        gvals = new_data[self.group_col].to_numpy()
        for g in groups:
            pos = np.flatnonzero(gvals == g)
            rows = new_data.iloc[pos]
            member_preds = self._member_group_preds(g, rows)
            pred[pos] = self._combine_group(g, member_preds)
            for name, p in member_preds.items():
                sub[name][pos] = p
            if type == "pred_int":
                if g not in residuals or len(residuals[g]) == 0:
                    raise ValueError(f"No calibration residuals for group {g!r}.")
                q = _conformal_abs_quantile(residuals[g], alpha)
                lower[pos] = pred[pos] - q
                upper[pos] = pred[pos] + q
        out = pd.DataFrame({self.group_col: gvals})
        if "date" in new_data.columns:
            out["date"] = new_data["date"].to_numpy()
        out[".pred"] = pred
        if type == "pred_int":
            out[".pred_lower"] = lower
            out[".pred_upper"] = upper
        if keep_submodels:
            for name, p in sub.items():
                out[f".pred_{name}"] = p
        return out

    def calibrate(self, data: pd.DataFrame, outcome: Optional[str] = None) -> "NestedEnsemble":
        """Store per-group out-of-sample residuals for prediction intervals.

        Analogue of ``modeltime_nested_calibrate()``: ``data`` should be a
        hold-out window the members were *not* trained on and must contain
        rows for every group. Residuals are ``data[outcome] - predict(data)``
        per group and replace the ``test_data`` residuals used by
        :meth:`predict` (``type="pred_int"``) and :meth:`forecast`.

        Parameters
        ----------
        data : DataFrame
            Calibration rows with the group column and outcome.
        outcome : str, optional
            Outcome column; defaults to the ensemble's ``outcome``.

        Returns
        -------
        NestedEnsemble
            Self, with calibration residuals stored.
        """
        if outcome is not None:
            self.outcome = outcome
        if not self.outcome or self.outcome not in data.columns:
            raise ValueError(
                f"calibrate() needs the outcome column in data (outcome={self.outcome!r}); "
                "pass outcome= explicitly if it cannot be inferred."
            )
        if self.group_col not in data.columns:
            raise ValueError(f"data has no group column {self.group_col!r}.")
        present = set(pd.unique(data[self.group_col]))
        missing = [g for g in self._group_members() if g not in present]
        if missing:
            raise ValueError(
                f"calibrate() needs calibration rows for every group; missing group(s): {missing}."
            )
        res = self._compute_residuals(data)
        empty = [g for g, r in res.items() if len(r) == 0]
        if empty:
            raise ValueError(f"No finite calibration residuals for group(s) {empty}.")
        self._group_residuals = res
        self._calibrated = True
        return self

    def get_calibration_residuals(self) -> Dict[Any, np.ndarray]:
        """Per-group residuals used for intervals (from :meth:`calibrate` or
        ``test_data``)."""
        return {g: np.array(r, dtype=float) for g, r in self._residuals_by_group().items()}

    def refit(self, data: pd.DataFrame, **fit_kwargs) -> "NestedEnsemble":
        """Refit every group of every member on ``data`` and return a new ensemble.

        Analogue of ``modeltime_nested_refit()``: each group's
        ``WorkflowFit.workflow`` is refitted on that group's rows of ``data``
        (typically the full history before forecasting). The per-group weights
        (and ranks/scores) and any :meth:`calibrate` residuals carry over
        unchanged -- weights are not re-ranked on the new fits. The original
        ensemble is unchanged.
        """
        import copy
        import dataclasses

        if self.group_col not in data.columns:
            raise ValueError(f"data has no group column {self.group_col!r}.")
        present = set(pd.unique(data[self.group_col]))
        missing = [g for g in self._group_members() if g not in present]
        if missing:
            raise ValueError(f"refit() needs rows for every group; missing group(s): {missing}.")
        new_members = {}
        for name, m in self.models.items():
            fits, train_data = {}, {}
            for g, gfit in m.group_fits.items():
                rows = data[data[self.group_col] == g]
                fits[g] = _refit_member(f"{name}[{g}]", gfit, rows, **fit_kwargs)
                train_data[g] = rows.copy()
            recipes = None
            if m.group_recipes is not None:
                recipes = {g: fits[g].pre for g in fits if g in m.group_recipes}
            new_members[name] = dataclasses.replace(
                m, group_fits=fits, group_recipes=recipes, group_train_data=train_data
            )
        new = copy.copy(self)
        new.models = new_members
        new._weights = copy.deepcopy(self._weights)
        new._ranks = copy.deepcopy(self._ranks)
        new._scores = copy.deepcopy(self._scores)
        new.group_weights = copy.deepcopy(self.group_weights)
        new._group_residuals = (
            {g: np.array(r, dtype=float) for g, r in self._group_residuals.items()}
            if self._calibrated
            else None
        )
        return new

    def select_models(self, model_ids: List[str]) -> "NestedEnsemble":
        """New ensemble over a subset of members (modeltime ``model_ids``).

        The constructor settings are kept (a ``type="weighted"`` ensemble is
        re-ranked among the retained members, so ``model_id_sel`` / ``loadings``
        must still fit the smaller set); ``group_weights`` are restricted to the
        retained members. Calibration residuals are dropped.
        """
        ids = list(model_ids)
        unknown = [i for i in ids if i not in self.models]
        if not ids or unknown:
            raise ValueError(
                f"model_ids must be a non-empty subset of {list(self.models)}; "
                f"unknown: {unknown}."
            )
        gw = None
        if self.group_weights is not None:
            gw = {g: {k: w[k] for k in ids if k in w} for g, w in self.group_weights.items()}
        return NestedEnsemble(
            models={k: self.models[k] for k in ids},
            type=self.type,
            average=self.average,
            test_data=self.test_data,
            metric=self.metric,
            loadings=None if self.loadings is None else list(self.loadings),
            model_id_sel=self.model_id_sel,
            scale_loadings=self.scale_loadings,
            outcome=self.outcome,
            group_weights=gw,
        )

    def forecast(
        self,
        h: Optional[int] = None,
        new_data: Optional[pd.DataFrame] = None,
        alpha: Optional[float] = None,
        horizon: Optional[int] = None,
    ) -> pd.DataFrame:
        """Per-group ``h``-step forecast from member ``NestedWorkflowFit.forecast``.

        Parameters
        ----------
        h : int, optional
            Horizon per group (``horizon`` is an alias).
        new_data : DataFrame, optional
            Future exogenous rows with the group column (forwarded to members).
        alpha : float, optional
            Adds ``.pred_lower`` / ``.pred_upper`` (coverage ``1 - alpha``) from a
            per-group split-conformal half-width of the ensemble's residuals on
            ``test_data``.

        Returns
        -------
        DataFrame
            ``date``, ``group_col``, ``.pred`` (+ interval columns), groups in
            fit order.
        """
        if h is not None and horizon is not None and h != horizon:
            raise ValueError("Pass only one of h / horizon (they are aliases).")
        h = h if h is not None else horizon
        if alpha is not None:
            alpha = _validate_alpha(alpha)
            residuals = self._residuals_by_group()
        member_fc = {
            name: m.forecast(horizon=h, new_data=new_data) for name, m in self.models.items()
        }
        frames = []
        for g, members in self._group_members().items():
            preds, dates = {}, None
            for name in members:
                fc = member_fc[name]
                fc = fc[fc[self.group_col] == g].reset_index(drop=True)
                if len(fc) == 0:
                    continue
                preds[name] = np.asarray(fc[".pred"].values, dtype=float)
                if "date" in fc.columns:
                    d = pd.Series(fc["date"].values)
                    if dates is None:
                        dates = d
                    elif not d.equals(dates):
                        raise ValueError(
                            f"Member {name!r} forecast dates for group {g!r} differ from "
                            "the other members'."
                        )
            if not preds:
                continue
            lengths = {k: len(v) for k, v in preds.items()}
            if len(set(lengths.values())) > 1:
                raise ValueError(f"Member forecasts for group {g!r} differ in length: {lengths}")
            if self.type == "weighted" and not any(self._weights[g].get(n, 0) for n in preds):
                raise ValueError(f"No positively-weighted member forecast for group {g!r}.")
            pred = self._combine_group(g, preds)
            frame = pd.DataFrame({self.group_col: g, ".pred": pred})
            if dates is not None:
                frame.insert(0, "date", dates.values)
            if alpha is not None:
                if g not in residuals or len(residuals[g]) == 0:
                    raise ValueError(f"No calibration residuals for group {g!r} in test_data.")
                q = _conformal_abs_quantile(residuals[g], alpha)
                frame[".pred_lower"] = pred - q
                frame[".pred_upper"] = pred + q
            frames.append(frame)
        if not frames:
            raise ValueError("No member produced a forecast for any group.")
        return pd.concat(frames, ignore_index=True)

    def accuracy(
        self, data: Optional[pd.DataFrame] = None, keep_submodels: bool = True
    ) -> pd.DataFrame:
        """Per-group accuracy of each member and of the ensemble.

        Parameters
        ----------
        data : DataFrame, optional
            Rows with group column and outcome; defaults to ``test_data``.
        keep_submodels : bool, default True
            Include member rows (otherwise only the ``"ensemble"`` rows).

        Returns
        -------
        DataFrame
            ``group_col, model, rmse, mae, mape, smape, r_squared, n`` with one
            row per group and model (``model == "ensemble"`` for the ensemble).
        """
        if data is None:
            if self.test_data is None:
                raise ValueError(
                    "accuracy() needs data (or test_data / evaluated members) with the outcome."
                )
            data = self.test_data
        if not self.outcome or self.outcome not in data.columns:
            raise ValueError(f"data has no outcome column {self.outcome!r}; pass outcome=.")
        if self.group_col not in data.columns:
            raise ValueError(f"data has no group column {self.group_col!r}.")
        members_by_group = self._group_members()
        records = []
        for g in pd.unique(data[self.group_col]):
            if g not in members_by_group:
                continue
            rows = data[data[self.group_col] == g]
            truth = rows[self.outcome].to_numpy(dtype=float)
            preds = self._member_group_preds(g, rows)
            if keep_submodels:
                for name, p in preds.items():
                    records.append(
                        {self.group_col: g, "model": name, **_accuracy_metrics(truth, p)}
                    )
            ens = self._combine_group(g, preds)
            records.append(
                {self.group_col: g, "model": "ensemble", **_accuracy_metrics(truth, ens)}
            )
        cols = [self.group_col, "model", "rmse", "mae", "mape", "smape", "r_squared", "n"]
        return pd.DataFrame(records, columns=cols)

    def get_model_weights(self) -> pd.DataFrame:
        """Per-group member weights.

        Returns
        -------
        DataFrame
            ``group_col, model, weight``; for ``type="weighted"`` also ``rank``
            and the ranking ``metric`` value.
        """
        records = []
        for g, members in self._group_members().items():
            for name in members:
                rec = {self.group_col: g, "model": name}
                if self.type == "weighted":
                    rec["rank"] = self._ranks[g][name]
                    rec[self.metric] = self._scores[g][name]
                rec["weight"] = self._weights[g].get(name, 0.0)
                records.append(rec)
        return pd.DataFrame(records)
