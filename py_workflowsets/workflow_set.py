"""WorkflowSet: a collection of workflows fit and compared together.

``py_backtest`` is imported inside ``fit_backtests`` and
``fit_backtests_grouped`` so importing this module does not load it.
"""

from dataclasses import dataclass
import importlib
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union
import copy
import dataclasses
import warnings

import numpy as np
import pandas as pd

from py_workflows.nested_fit import fit_nested as _fit_nested_owner

from .backtest_align import (
    _align_backtest_truth,
    _fallback_outcome_col,
    _compute_metrics_with_train,
    _trim_to_common_length,
)
from .parallel_utils import (
    align_truth_to_baked,
    check_windows_compatibility,
    format_parallel_info,
    parallel_map,
    suppress_all_warnings,
    validate_n_jobs,
)
from .tune_fanout import _per_workflow_dict
from .workflow_set_nested_resamples import WorkflowSetNestedResamples
from .workflow_set_results import WorkflowSetResults

if TYPE_CHECKING:
    from py_backtest import BacktestResults, BacktestResultsGrouped  # string annotations only

    from .workflow_set_nested_results import WorkflowSetNestedResults
    from .nested_tune import WorkflowSetNestedTuneResults
    from .nested_workflow_map import NestedResultsSet


class GlobalGroupSplitResamples:
    """Full-panel resamples assembled from per-group splits.

    Fold ``k`` is the union of every group's fold ``k``, expressed as positional
    indices into ``panel_data`` (the whole panel, stably sorted by date). It
    exposes the contract ``WorkflowSet.fit_global_resamples`` reads:
    ``date_column``, ``splits`` (``RSplit`` objects with ``_split.in_id`` /
    ``out_id``) and ``panel_data``.

    Attributes:
        panel_data: Full panel the indices refer to (date-sorted, index reset).
        splits: One ``RSplit`` per fold, indices ascending (date order).
        truncated_groups: Groups that produced more folds than the minimum and
            were cut back to the shared fold count.
        group_fold_counts: Fold count each group produced on its own rows.
    """

    def __init__(self, panel_data, date_column, splits, truncated_groups, group_fold_counts):
        self.panel_data = panel_data
        self.data = panel_data
        self.date_column = date_column
        self.splits = splits
        self.truncated_groups = list(truncated_groups)
        self.group_fold_counts = dict(group_fold_counts)

    def __len__(self):
        return len(self.splits)

    def __iter__(self):
        return iter(self.splits)


def global_resamples_from_group_splits(
    data: pd.DataFrame,
    group_col: str,
    date_column: Optional[str],
    splitter: Callable[[pd.DataFrame], Any],
    min_group_rows: int = 20,
) -> Dict[str, GlobalGroupSplitResamples]:
    """Build ``fit_global_resamples`` input by splitting each group's rows.

    ``splitter`` is called on every group's own rows (for example a closure over
    ``walk_forward_cv``, ``purged_cv``, ``combinatorial_purged_cv``,
    ``sliding_index`` or ``sliding_period``) and returns a resampling object whose
    splits index positionally into the frame it was given. Each fold's per-group
    positions are mapped back to full-panel row positions and unioned across
    groups, fold by fold: global fold ``k`` trains on every group's fold-``k``
    analysis rows and is assessed on every group's fold-``k`` assessment rows.

    Groups can yield different fold counts. The shared count is the minimum; the
    surplus (later) folds of the longer groups are dropped and a ``UserWarning``
    names those groups. Groups with fewer than ``min_group_rows`` rows, or whose
    splitter raises or yields no folds, are left out (with a warning) and so are not evaluated.

    Folds come from each group's own calendar, so when groups cover different
    date ranges a fold's training rows from one group can post-date another
    group's assessment rows. Align the group date ranges if that matters.

    Returns:
        ``{group: GlobalGroupSplitResamples}`` (every group shares one object),
        or ``{}`` when no group could be split.
    """
    if group_col not in data.columns:
        raise ValueError(
            f"Group column '{group_col}' not found in data. "
            f"Available columns: {list(data.columns)}"
        )
    base = data.reset_index(drop=True)
    if date_column is not None:
        order = np.argsort(base[date_column].to_numpy(), kind="stable")
    else:
        order = np.arange(len(base))
    panel = base.iloc[order].reset_index(drop=True)
    to_panel = np.empty(len(base), dtype=np.int64)
    to_panel[order] = np.arange(len(base))

    group_cvs: Dict[Any, Any] = {}
    skipped = []
    for group in base[group_col].unique():
        frame = base[base[group_col] == group]
        if len(frame) < min_group_rows:
            skipped.append(f"{group} ({len(frame)} rows)")
            continue
        try:
            cv = splitter(frame)
        except Exception as exc:  # noqa: BLE001 - one bad group must not sink the panel
            skipped.append(f"{group} ({exc})")
            continue
        if len(cv) == 0:
            skipped.append(f"{group} (no folds from {len(frame)} rows)")
            continue
        group_cvs[group] = cv
    if skipped:
        warnings.warn(
            "Global per-group splits skipped these groups, which are not "
            f"cross-validated: {', '.join(skipped)}.",
            UserWarning,
            stacklevel=2,
        )

    counts = {g: len(cv) for g, cv in group_cvs.items()}
    if not counts:
        return {}
    n_folds = min(counts.values())
    truncated = [str(g) for g, c in counts.items() if c > n_folds]
    if truncated:
        warnings.warn(
            f"Groups produced different fold counts ({counts}); using the minimum "
            f"fold count ({n_folds}). Extra folds of {', '.join(truncated)} were dropped.",
            UserWarning,
            stacklevel=2,
        )

    from py_rsample.split import RSplit, Split

    splits = []
    for k in range(n_folds):
        in_parts, out_parts = [], []
        for cv in group_cvs.values():
            inner = list(cv)[k]._split
            labels = inner.data.index
            in_parts.append(to_panel[labels[inner.in_id].to_numpy()])
            out_parts.append(to_panel[labels[inner.out_id].to_numpy()])
        splits.append(
            RSplit(
                Split(
                    data=panel,
                    in_id=np.sort(np.concatenate(in_parts)),
                    out_id=np.sort(np.concatenate(out_parts)),
                    id=f"Slice{k + 1:03d}",
                )
            )
        )

    shared = GlobalGroupSplitResamples(panel, date_column, splits, truncated, counts)
    return {group: shared for group in group_cvs}


_ON_ALL_FAILED = (None, "warn", "raise")

_ALL_FAILED_HINT = (
    "With future_predictors='unavailable', test predictors may have been unpublished at "
    "the forecast date. Pass future_predictors='persistence' (carry the last published "
    "value forward) or a callable fill to VintageCV. For calendar or scheduled "
    "predictors whose future values are known at forecast time, pass "
    "known_in_advance=[...] to VintageCV instead."
)


def _validate_on_all_failed(on_all_failed: Optional[str]) -> None:
    """Raise ValueError unless ``on_all_failed`` is None, 'warn' or 'raise'."""
    if on_all_failed not in _ON_ALL_FAILED:
        raise ValueError(f"on_all_failed must be None, 'warn' or 'raise', got {on_all_failed!r}")


def _warn_total_backtest_failure(
    resamples: Any, n_failed: int, first_error: str, on_all_failed: Optional[str] = None
) -> None:
    """Handle a backtest call in which nothing succeeded.

    ``on_all_failed="raise"`` raises ``ValueError``. Otherwise one ``UserWarning`` is
    emitted, and under the default (``None``) one ``FutureWarning`` announces that the
    default will become ``"raise"``.
    """
    msg = (
        f"All {n_failed} backtest fit(s) failed; no results were produced. "
        f"First error: {first_error}"
    )
    if on_all_failed == "raise":
        raise ValueError(f"{msg} {_ALL_FAILED_HINT}")
    if getattr(resamples, "future_predictors", None) == "unavailable":
        msg += f" {_ALL_FAILED_HINT}"
    warnings.warn(msg, UserWarning, stacklevel=3)
    if on_all_failed is None:
        warnings.warn(
            "A backtest in which every fit fails currently returns an empty result with a "
            "warning. The default of on_all_failed will become 'raise' in a future "
            "release; pass on_all_failed='warn' to keep the current behaviour or "
            "on_all_failed='raise' to opt in now.",
            FutureWarning,
            stacklevel=3,
        )


def _store_fold_fit(fold_record: Dict[str, Any], fit: Any, test: pd.DataFrame, resamples: Any):
    """Add the fold's fit, test frame and ``future_predictors`` text (``keep_fits=True``)."""
    policy = getattr(resamples, "future_predictors", None)
    fold_record["fit"] = fit
    fold_record["test"] = test
    fold_record["future_predictors"] = (
        "callable" if callable(policy) else (None if policy is None else str(policy))
    )


def _refuse_unpicklable_fits(
    wf_id: str, outcome: Tuple[Optional[Dict[str, Any]], Optional[str]], group: Any = None
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Turn fold fits that loky cannot send back into a named per-workflow error.

    Runs inside the worker with ``keep_fits=True`` and ``n_jobs > 1``. It uses
    the pickler loky itself uses (cloudpickle), so an engine that would crash the
    pool on return is caught here and reported in ``.errors`` instead.
    """
    result, error = outcome
    if error or not result:
        return outcome
    fold: Dict[str, Any] = {}
    try:
        try:
            import cloudpickle
        except ImportError:  # pragma: no cover - joblib vendors a copy
            from joblib.externals import cloudpickle
        for fold in result.get("folds") or []:
            if "fit" in fold:
                cloudpickle.dumps(fold["fit"])
    except Exception as exc:
        engine = type(getattr(fold.get("fit"), "fit", fold.get("fit"))).__name__
        where = "Workflow '%s'" % wf_id
        if group is not None:
            where += " on group '%s'" % (group,)
        message = (
            "%s failed: keep_fits=True but the fitted %s cannot be pickled for the n_jobs>1 "
            "return; use n_jobs=1 or keep_fits=False (%s)" % (where, engine, exc)
        )
        return (None, message)
    return outcome


def _warn_partial_backtest_failure(n_failed: int, n_total: int, first_error: str) -> None:
    """Emit one aggregated UserWarning when some, but not all, backtest fits failed."""
    warnings.warn(
        f"{n_failed} of {n_total} backtest fit(s) failed; the remaining fits "
        f"produced results. First error: {first_error}. All messages are in "
        f"the results' .errors.",
        UserWarning,
        stacklevel=3,
    )


@dataclass
class WorkflowSet:
    """
    Collection of workflows for multi-model comparison.

    A WorkflowSet allows you to compare multiple workflows, either by
    providing them directly or by creating all combinations of preprocessors
    and models (cross-product).

    Attributes:
        workflows: Dictionary mapping workflow IDs to Workflow objects
        info: Metadata about each workflow (preprocessor type, model type, etc.)
    """

    workflows: Dict[str, Any]
    info: pd.DataFrame

    @classmethod
    def from_workflows(cls, workflows: List[Any], ids: Optional[List[str]] = None):
        """
        Create WorkflowSet from a list of workflows.

        Args:
            workflows: List of Workflow objects OR list of (id, workflow) tuples
            ids: Optional list of IDs for workflows (auto-generated if None)
                 Ignored if workflows is a list of tuples

        Returns:
            WorkflowSet instance

        Examples:
            >>> wf1 = workflow().add_formula("y ~ x1").add_model(linear_reg())
            >>> wf2 = workflow().add_formula("y ~ x1 + x2").add_model(rand_forest())
            >>> # Method 1: Separate workflows and IDs
            >>> wf_set = WorkflowSet.from_workflows([wf1, wf2], ids=["linear", "rf"])
            >>> # Method 2: List of tuples
            >>> wf_set = WorkflowSet.from_workflows([("linear", wf1), ("rf", wf2)])
        """
        # Check if workflows is a list of tuples (id, workflow)
        if workflows and isinstance(workflows[0], tuple) and len(workflows[0]) == 2:
            # Extract IDs and workflows from tuples
            ids = [wf_id for wf_id, _ in workflows]
            workflows = [wf for _, wf in workflows]

        if ids is None:
            ids = [f"workflow_{i+1}" for i in range(len(workflows))]

        if len(ids) != len(workflows):
            raise ValueError("Length of ids must match length of workflows")

        workflow_dict = dict(zip(ids, workflows))

        # Create info DataFrame
        info_data = []
        for wf_id, wf in workflow_dict.items():
            preprocessor_type = "formula" if wf.preprocessor is not None else "none"
            model_type = wf.spec.model_type if wf.spec is not None else "none"

            info_data.append(
                {
                    "wflow_id": wf_id,
                    "info": f"{preprocessor_type}_{model_type}",
                    "option": wf_id,
                    "preprocessor": preprocessor_type,
                    "model": model_type,
                }
            )

        info_df = pd.DataFrame(info_data)

        return cls(workflows=workflow_dict, info=info_df)

    @classmethod
    def from_cross(
        cls,
        preproc: Optional[
            Union[
                List[Union[str, Any]], Dict[str, Union[str, Any]], List[Tuple[str, Union[str, Any]]]
            ]
        ] = None,
        models: Optional[Union[List[Any], Dict[str, Any], List[Tuple[str, Any]]]] = None,
        ids: Optional[List[str]] = None,
        formulas: Optional[List[str]] = None,
        recipes: Optional[Union[List[Any], Dict[str, Any]]] = None,
    ):
        """
        Create WorkflowSet from cross-product of preprocessors and models.

        Creates all combinations of preprocessors (formulas or recipes) and models.

        Args:
            preproc: (DEPRECATED but maintained for backward compatibility)
                Preprocessors in one of three formats:
                - List: [recipe1, recipe2] or ["y ~ x1", "y ~ x2"] (generic IDs: prep_1, prep_2, ...)
                - Dict: {'rec_lags': recipe1, 'rec_pca': recipe2} (uses keys as IDs)
                - List of tuples: [('rec_lags', recipe1), ('rec_pca', recipe2)] (uses names as IDs)
                Cannot be used with `formulas` or `recipes` parameters.

            models: ModelSpec objects in one of three formats:
                - List: [linear_reg(), rand_forest()] (uses model_type as name)
                - Dict: {'lr': linear_reg(), 'rf': rand_forest()} (uses keys as names)
                - List of tuples: [('lr', linear_reg()), ('rf', rand_forest())] (uses names)

            ids: Optional list of ID prefixes, one per preprocessor, used with the list
                ``preproc`` format and with ``formulas`` (positionally). Entries
                beyond the list's length fall back to generated names.

            formulas: Optional list of formula strings (e.g., ["y ~ x1", "y ~ x1 + x2"])
                Can be combined with `recipes` parameter.
                Cannot be used with `preproc` parameter.

            recipes: Recipe objects in one of two formats:
                - List: [recipe1, recipe2] (generic IDs: recipe_1, recipe_2, ...)
                - Dict: {'name1': recipe1, 'name2': recipe2} (uses keys as IDs)
                  Note: Dict format is common when using generate_recipe_grid().
                Can be combined with `formulas` parameter.
                Cannot be used with `preproc` parameter.

        Returns:
            WorkflowSet instance

        Raises:
            ValueError: If `preproc` is used with `formulas` or `recipes`
            ValueError: If neither `preproc` nor (`formulas`/`recipes`) provided
            ValueError: If `models` is None

        Examples:
            >>> # NEW: Separate formulas and recipes (combined in cross-product)
            >>> formulas = ["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + x3"]
            >>> rec1 = recipe().step_normalize(all_numeric_predictors())
            >>> rec2 = recipe().step_pca(num_comp=2)
            >>> models = [linear_reg(), rand_forest().set_mode('regression')]
            >>> wf_set = WorkflowSet.from_cross(formulas=formulas, recipes=[rec1, rec2], models=models)
            # Creates: (3 formulas + 2 recipes) × 2 models = 10 workflows

            >>> # Backward compatible: List format with generic IDs
            >>> formulas = ["y ~ x1", "y ~ x1 + x2"]
            >>> models = [linear_reg(), rand_forest()]
            >>> wf_set = WorkflowSet.from_cross(formulas, models)
            # Creates: prep_1_linear_reg, prep_1_rand_forest, prep_2_linear_reg, prep_2_rand_forest

            >>> # Dict format with custom model names
            >>> models = {'lr': linear_reg(), 'rf': rand_forest()}
            >>> wf_set = WorkflowSet.from_cross(formulas=["y ~ x"], models=models)
            # Creates: formula_1_lr, formula_1_rf

            >>> # Dict format for both preprocessors and models
            >>> rec_lags = recipe().step_lag(['x1'], lag=7)
            >>> rec_pca = recipe().step_pca(num_comp=3)
            >>> wf_set = WorkflowSet.from_cross({'rec_lags': rec_lags, 'rec_pca': rec_pca}, models)
            # Creates: rec_lags_lr, rec_lags_rf, rec_pca_lr, rec_pca_rf

            >>> # Tuple format with custom names
            >>> models = [('lr', linear_reg()), ('rf', rand_forest())]
            >>> wf_set = WorkflowSet.from_cross([('rec_lags', rec_lags)], models)
            # Creates: rec_lags_lr, rec_lags_rf
        """
        from py_workflows import workflow

        # Emit deprecation warning for preproc parameter
        if preproc is not None:
            warnings.warn(
                "The 'preproc' parameter is deprecated. Use 'formulas' and/or "
                "'recipes' parameters instead.",
                DeprecationWarning,
                stacklevel=2,
            )

        # Validate parameter combinations
        if preproc is not None and (formulas is not None or recipes is not None):
            raise ValueError(
                "Cannot use 'preproc' parameter with 'formulas' or 'recipes' parameters. "
                "Use either 'preproc' (deprecated) or 'formulas'/'recipes' (new API)."
            )

        if preproc is None and formulas is None and recipes is None:
            raise ValueError(
                "Must specify either 'preproc' (deprecated) or at least one of 'formulas'/'recipes'."
            )

        if models is None:
            raise ValueError("'models' parameter is required")

        # Validate that formulas/recipes are not empty lists
        if formulas is not None and isinstance(formulas, list) and len(formulas) == 0:
            raise ValueError(
                "'formulas' cannot be an empty list. Provide at least one formula string "
                "or use 'recipes' instead."
            )

        if recipes is not None and isinstance(recipes, (list, dict)) and len(recipes) == 0:
            raise ValueError(
                "'recipes' cannot be an empty list/dict. Provide at least one recipe "
                "or use 'formulas' instead."
            )

        if isinstance(models, (list, dict)) and len(models) == 0:
            raise ValueError("'models' cannot be an empty list/dict. Provide at least one model.")

        workflows_dict = {}
        info_data = []

        # Normalize models to list of (name, model) tuples
        model_items = []
        if isinstance(models, dict):
            # Dict format: {'lr': linear_reg(), 'rf': rand_forest()}
            model_items = list(models.items())
        elif isinstance(models, list) and len(models) > 0 and isinstance(models[0], tuple):
            # Tuple format: [('lr', linear_reg()), ('rf', rand_forest())]
            model_items = models
        else:
            # List format (backward compatible): [linear_reg(), rand_forest()]
            # Use model_type as the name, with index suffix for duplicates
            model_type_counts = {}
            for m in models:
                model_type = m.model_type
                if model_type not in model_type_counts:
                    model_type_counts[model_type] = 0
                model_type_counts[model_type] += 1

            # Check if any model_type has duplicates
            has_duplicates = any(count > 1 for count in model_type_counts.values())

            if has_duplicates:
                # Track indices per model_type
                model_type_indices = {}
                for m in models:
                    model_type = m.model_type
                    if model_type not in model_type_indices:
                        model_type_indices[model_type] = 0
                    model_type_indices[model_type] += 1
                    # Add index suffix for all models when duplicates exist
                    model_items.append((f"{model_type}_{model_type_indices[model_type]}", m))
            else:
                # No duplicates - use model_type as name
                model_items = [(m.model_type, m) for m in models]

        # Normalize preprocessors to list of (name, preprocessor) tuples
        prep_items = []

        if preproc is not None:
            # Backward compatible path using preproc
            if isinstance(preproc, dict):
                # Dict format: {'rec_lags': recipe1, 'rec_pca': recipe2}
                prep_items = list(preproc.items())
            elif isinstance(preproc, list) and len(preproc) > 0 and isinstance(preproc[0], tuple):
                # Tuple format: [('rec_lags', recipe1), ('rec_pca', recipe2)]
                prep_items = preproc
            else:
                # List format (backward compatible): [recipe1, recipe2] or ["y ~ x1", "y ~ x2"]
                if ids is None:
                    ids = [f"prep_{i+1}" for i in range(len(preproc))]
                prep_items = [
                    (ids[i] if i < len(ids) else f"prep_{i+1}", p) for i, p in enumerate(preproc)
                ]

        else:
            # New path using formulas and/or recipes
            formula_counter = 0
            recipe_counter = 0

            # Add formulas
            if formulas is not None:
                for formula in formulas:
                    formula_counter += 1
                    # ``ids`` names formulas positionally, as on the list-preproc
                    # path; any formula beyond len(ids) keeps the generated name.
                    if ids is not None and formula_counter <= len(ids):
                        name = ids[formula_counter - 1]
                    else:
                        name = f"formula_{formula_counter}"
                    prep_items.append((name, formula))

            # Add recipes
            if recipes is not None:
                if isinstance(recipes, dict):
                    # Handle dict from generate_recipe_grid - use dict keys as names
                    for name, recipe in recipes.items():
                        prep_items.append((name, recipe))
                else:
                    # List of recipes - generate names
                    for recipe in recipes:
                        recipe_counter += 1
                        prep_items.append((f"recipe_{recipe_counter}", recipe))

        # Create workflows from cross-product
        for prep_id, prep in prep_items:
            for model_name, model in model_items:
                model_type = model.model_type
                # Create workflow ID from preprocessor and model names
                wf_id = f"{prep_id}_{model_name}"

                # Create workflow
                wf = workflow()

                # Add preprocessor
                if isinstance(prep, str):
                    wf = wf.add_formula(prep)
                    prep_type = "formula"
                else:
                    # L-W3: deepcopy recipes so stateful steps (PCA components,
                    # normalization statistics, cached selectors, ...) cannot
                    # leak across workflows in the cross-product. Recipe is
                    # not frozen, so sharing-by-reference would cause a
                    # second workflow to start with state from the first.
                    import copy as _copy

                    wf = wf.add_recipe(_copy.deepcopy(prep))
                    prep_type = "recipe"

                # Add model
                wf = wf.add_model(model)

                if wf_id in workflows_dict:
                    raise ValueError(
                        f"Duplicate wflow_id '{wf_id}' produced by preprocessor "
                        f"'{prep_id}' x model '{model_name}'. This happens when the "
                        f"deprecated 'ids=' list contains a duplicate, or when a "
                        f"user-supplied 'recipes' dict key collides with the "
                        f"auto-generated 'formula_N'/'recipe_N' naming used for "
                        f"'formulas'/list-'recipes' in the same call. Rename the "
                        f"colliding preprocessor id/key so every (preprocessor, model) "
                        f"pair maps to a unique wflow_id."
                    )

                workflows_dict[wf_id] = wf

                info_data.append(
                    {
                        "wflow_id": wf_id,
                        "info": f"{prep_type}_{model_type}",
                        "option": prep_id,
                        "preprocessor": prep_type,
                        "model": model_type,
                        "model_name": model_name,  # Custom model name if provided
                    }
                )

        info_df = pd.DataFrame(info_data)

        return cls(workflows=workflows_dict, info=info_df)

    def __len__(self):
        """Number of workflows in the set"""
        return len(self.workflows)

    def __iter__(self):
        """Iterate over workflow IDs"""
        return iter(self.workflows.keys())

    def __getitem__(self, key):
        """Get workflow by ID"""
        return self.workflows[key]

    @property
    def workflow_ids(self):
        """Get list of workflow IDs"""
        return list(self.workflows.keys())

    def sensitivity(
        self,
        train_data=None,
        eval_data=None,
        method: str = "pfi",
        model_ids=None,
        fits=None,
        variables=None,
        target=None,
        perturb=None,
        aggregate: str = "mean",
        include_aggregate: bool = True,
        **method_kwargs,
    ):
        """
        Run sensitivity analysis across every workflow in this set.

        Two usage patterns:

        1. **Stateless** (default): pass ``train_data``; every workflow is
           fit on it and then sensitivity runs against ``eval_data`` (or
           ``train_data`` if ``eval_data`` is None). Each call refits from
           scratch — simple but expensive for large workflow sets.

        2. **Cached fits**: pass ``fits={wf_id: WorkflowFit}`` with
           pre-fitted workflows (e.g. from a previous ``WorkflowSet.fit``
           or per-workflow ``.fit()`` calls). ``train_data`` may be
           omitted in this mode; ``eval_data`` becomes required. This
           avoids the refit-every-call cost and is the recommended path
           for repeat sensitivity runs against the same models.

        Results are concatenated with a ``model_id`` column identifying
        the workflow. For aggregation-friendly methods (PFI, PDP, ICE,
        ALE), an extra row per feature is appended tagged
        ``model_id='__aggregate__'`` — see
        ``py_sensitivity.compare_sensitivity``.

        Args:
            train_data: Training DataFrame for the per-workflow fit. Ignored
                when ``fits`` is provided.
            eval_data: Evaluation DataFrame (required when ``fits`` is
                provided). In the stateless mode it still defaults to
                ``train_data``, but that emits a ``FutureWarning`` and
                ``eval_data`` will be required.
            method: Sensitivity method (``'pfi'``, ``'pdp'``, ``'ale'``, etc.).
            model_ids: Optional list restricting which workflows to run.
            fits: Optional dict of pre-fitted workflows keyed by id, used
                instead of refitting from ``train_data``.
            variables: User-facing variable names to score.
            target: Outcome column name (auto-inferred from formula if None).
            perturb: ``'baked'`` or ``'raw'``.
            aggregate: Aggregation rule for the cross-model summary row.
            include_aggregate: Whether to append the ``__aggregate__`` row.
            **method_kwargs: Forwarded to the underlying engine.

        Returns:
            ``py_sensitivity.SensitivityResult`` with per-model rows.

        Examples:
            >>> # Stateless: refits per call
            >>> result = wf_set.sensitivity(train_df, test_df, method="pfi")
            >>>
            >>> # Cached: reuse pre-fitted workflows
            >>> cached = {wid: wf.fit(train_df) for wid, wf in wf_set.workflows.items()}
            >>> result = wf_set.sensitivity(eval_data=test_df, fits=cached)
        """
        from py_sensitivity import compare_sensitivity

        if fits is None:
            if train_data is None:
                raise ValueError(
                    "sensitivity() requires either train_data (stateless "
                    "refit) or fits= (pre-fitted workflows)."
                )
            if eval_data is None:
                warnings.warn(
                    "WorkflowSet.sensitivity() scored on train_data because "
                    "eval_data was omitted; in a future release eval_data will "
                    "be required. Pass eval_data= (held-out rows) explicitly.",
                    FutureWarning,
                    stacklevel=2,
                )
                eval_data = train_data

            ids = model_ids if model_ids is not None else list(self.workflows.keys())
            fits = {}
            for wf_id in ids:
                wf = self.workflows[wf_id]
                if wf.spec is None:
                    continue
                if wf.preprocessor is None:
                    continue
                fits[wf_id] = wf.fit(train_data)
        else:
            if eval_data is None:
                raise ValueError(
                    "sensitivity(fits=...) requires eval_data; there is no "
                    "training frame to fall back to in cached mode."
                )
            if model_ids is not None:
                fits = {k: v for k, v in fits.items() if k in set(model_ids)}

        return compare_sensitivity(
            fits=fits,
            data=eval_data,
            method=method,
            label="model_id",
            aggregate=aggregate,
            include_aggregate=include_aggregate,
            variables=variables,
            target=target,
            perturb=perturb,
            **method_kwargs,
        )

    def workflow_map(
        self,
        fn: str,
        resamples: Any = None,
        metrics: Any = None,
        grid: Any = None,
        param_info: Any = None,
        **kwargs,
    ) -> "WorkflowSetResults":
        """
        Apply a function to all workflows.

        Args:
            fn: Function name to apply ("fit_resamples", "tune_grid", "tune_bayes",
                "tune_random", "tune_race_anova", "tune_race_win_loss",
                "tune_sim_anneal", or "tune_genetic")
            resamples: Resampling object (from py_rsample)
            metrics: Metric set (from py_yardstick)
            grid: Parameter grid (for tune_grid/tune_race_anova/tune_race_win_loss)
            param_info: Parameter search-space spec (for tune_bayes/tune_random/
                tune_race_anova/tune_race_win_loss/tune_sim_anneal/tune_genetic)
            **kwargs: Additional arguments passed to the function

        Returns:
            WorkflowSetResults object

        Examples:
            >>> results = wf_set.workflow_map(
            ...     "fit_resamples",
            ...     resamples=folds,
            ...     metrics=metric_set(rmse, mae)
            ... )
        """
        if fn == "fit_resamples":
            return self.fit_resamples(resamples=resamples, metrics=metrics, **kwargs)
        elif fn == "tune_grid":
            return self.tune_grid(resamples=resamples, grid=grid, metrics=metrics, **kwargs)
        elif fn == "tune_bayes":
            return self.tune_bayes(
                resamples=resamples, param_info=param_info, metrics=metrics, **kwargs
            )
        elif fn == "tune_random":
            return self.tune_random(
                resamples=resamples, param_info=param_info, metrics=metrics, **kwargs
            )
        elif fn == "tune_race_anova":
            return self.tune_race_anova(
                resamples=resamples, grid=grid, param_info=param_info, metrics=metrics, **kwargs
            )
        elif fn == "tune_race_win_loss":
            return self.tune_race_win_loss(
                resamples=resamples, grid=grid, param_info=param_info, metrics=metrics, **kwargs
            )
        elif fn == "tune_sim_anneal":
            return self.tune_sim_anneal(
                resamples=resamples, param_info=param_info, metrics=metrics, **kwargs
            )
        elif fn == "tune_genetic":
            return self.tune_genetic(
                resamples=resamples, param_info=param_info, metrics=metrics, **kwargs
            )
        else:
            raise ValueError(f"Unknown function: {fn}")

    def _fit_single_workflow_resamples(
        self, wf_id: str, wf: Any, resamples: Any, metrics: Any, control: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Fit single workflow across all resamples.

        Helper function for parallel execution in fit_resamples.

        Args:
            wf_id: Workflow ID
            wf: Workflow object
            resamples: Resampling object
            metrics: Metric set
            control: Control parameters

        Returns:
            Tuple of (result_dict, error_msg)
        """
        from py_tune import fit_resamples as fit_resamples_fn

        try:
            # Fit resamples for this workflow (n_jobs=1 to avoid nested parallelism)
            tune_results = fit_resamples_fn(
                wf, resamples, metrics=metrics, control=control, n_jobs=1
            )

            # Collect metrics
            metrics_df = tune_results.collect_metrics()
            metrics_df["wflow_id"] = wf_id

            result = {"wflow_id": wf_id, "tune_results": tune_results, "metrics": metrics_df}

            return (result, None)

        except Exception as e:
            error_msg = f"Workflow '{wf_id}' failed: {str(e)}"
            return (None, error_msg)

    def fit_resamples(
        self,
        resamples: Any,
        metrics: Any = None,
        control: Optional[Dict[str, Any]] = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        show_progress: bool = False,
        suppress_warnings: bool = False,
    ) -> "WorkflowSetResults":
        """
        Fit all workflows to all resamples and evaluate.

        Args:
            resamples: Resampling object (VFoldCV, TimeSeriesCV, etc.)
            metrics: Metric set for evaluation
            control: Control parameters (e.g., {'save_pred': True})
            n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                    -1 for all CPU cores, or positive integer for specific number of cores.
            verbose: If True, display detailed progress messages
            show_progress: If True, display a progress bar instead of verbose text.
                          Takes precedence over verbose when both are True.
            suppress_warnings: If True, suppress all warning messages (fitting errors
                             will still be captured but not printed).

        Returns:
            WorkflowSetResults containing metrics and predictions

        Examples:
            >>> folds = vfold_cv(data, v=5)
            >>> metrics = metric_set(rmse, mae, r_squared)
            >>>
            >>> # Sequential execution
            >>> results = wf_set.fit_resamples(folds, metrics)
            >>>
            >>> # Parallel execution
            >>> results = wf_set.fit_resamples(folds, metrics, n_jobs=-1, verbose=True)
            >>>
            >>> # With progress bar and suppressed warnings
            >>> results = wf_set.fit_resamples(folds, metrics, show_progress=True, suppress_warnings=True)
            >>> results.rank_results("rmse")
        """
        control = control or {}

        # Prepare work items
        work_items = [
            (wf_id, wf, resamples, metrics, control) for wf_id, wf in self.workflows.items()
        ]

        # Validate and resolve n_jobs with warnings (suppress if requested)
        if suppress_warnings:
            with suppress_all_warnings():
                effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=False)
        else:
            effective_n_jobs = validate_n_jobs(
                n_jobs, len(work_items), verbose=verbose and not show_progress
            )

        if verbose and not show_progress:
            info = format_parallel_info(effective_n_jobs, len(work_items), "workflows")
            print(f"{info}...")

        # Define worker function for parallel_map
        def fit_workflow(args):
            wf_id, wf, resamples, metrics, control = args
            if suppress_warnings:
                with suppress_all_warnings():
                    return self._fit_single_workflow_resamples(
                        wf_id, wf, resamples, metrics, control
                    )
            else:
                return self._fit_single_workflow_resamples(wf_id, wf, resamples, metrics, control)

        # Execute with parallel_map (handles both sequential and parallel)
        results = parallel_map(
            fit_workflow,
            work_items,
            n_jobs=effective_n_jobs,
            verbose=verbose and not show_progress,
            show_progress=show_progress,
            desc="Fitting workflows",
        )

        # Process results
        all_results = []
        errors = []
        errors_by_id: Dict[str, str] = {}

        for (wf_id, _wf, _resamples, _metrics, _control), (result_dict, error_msg) in zip(
            work_items, results
        ):
            if error_msg:
                errors.append(error_msg)
                errors_by_id[wf_id] = error_msg
            else:
                all_results.append(result_dict)

        # Print errors (unless suppressed)
        if not suppress_warnings:
            for error in errors:
                print(f"Warning: {error}")

        if verbose and not show_progress:
            print(f"✓ Workflow evaluation complete: {len(all_results)} successful")

        return WorkflowSetResults(
            results=all_results, workflow_set=self, metrics=metrics, errors=errors_by_id
        )

    def tune_grid(
        self,
        resamples: Any,
        grid: Any,
        metrics: Any = None,
        control: Optional[Dict[str, Any]] = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
    ) -> "WorkflowSetResults":
        """
        Tune all workflows over parameter grids.

        Workflow-level parallelism is driven by ``parallel_map`` (loky
        backend) so that ``n_jobs`` scales across the workflows, not just
        the inner CV folds. The inner ``tune_grid`` call runs with
        ``n_jobs=1`` to avoid nested parallelism.

        Args:
            resamples: Resampling object
            grid: Parameter grid or dict of grids (one per workflow)
            metrics: Metric set for evaluation
            control: Control parameters
            n_jobs: Number of parallel workers across workflows. None or 1
                for sequential execution, -1 for all CPU cores.
            verbose: If True, display progress messages.

        Returns:
            WorkflowSetResults containing tuning results
        """
        from py_tune import tune_grid as tune_grid_fn

        control = control or {}

        # Handle single grid vs per-workflow grids. A per-workflow grid is a
        # dict keyed by wflow_id whose values are DataFrames / list-of-dicts
        # grids — distinguish from a single shared dict-shaped grid by checking
        # whether any keys intersect the workflow ids (same pattern as
        # tune_bayes / tune_random param_info).
        if isinstance(grid, dict) and set(grid.keys()) & set(self.workflows.keys()):
            grids = grid
            work_items = [
                (wf_id, wf, resamples, grids[wf_id], metrics, control)
                for wf_id, wf in self.workflows.items()
                if wf_id in grids and grids[wf_id] is not None
            ]
        else:
            # Use same grid for all workflows
            grids = {wf_id: grid for wf_id in self.workflows}
            work_items = [
                (wf_id, wf, resamples, grids[wf_id], metrics, control)
                for wf_id, wf in self.workflows.items()
            ]

        if not work_items:
            return WorkflowSetResults(results=[], workflow_set=self, metrics=metrics)

        # Validate and resolve n_jobs (same pattern as fit_resamples)
        effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=verbose)

        if verbose:
            info = format_parallel_info(effective_n_jobs, len(work_items), "workflows")
            print(f"Tuning workflows: {info}...")

        # Define worker function — inner tune_grid uses n_jobs=1 to prevent
        # nested parallelism when the outer loop is itself parallel.
        def tune_workflow(args):
            wf_id_i, wf_i, resamples_i, wf_grid_i, metrics_i, control_i = args
            # Mirror _fit_single_workflow_resamples: catch per-workflow failures and
            # return them as (None, error_msg) so one bad workflow does not crash the
            # whole set (with return_exceptions=True a raised error would otherwise
            # propagate as an opaque tuple-unpacking TypeError downstream).
            try:
                tune_results = tune_grid_fn(
                    wf_i,
                    resamples_i,
                    grid=wf_grid_i,
                    metrics=metrics_i,
                    control=control_i,
                    n_jobs=1,
                )
                metrics_df = tune_results.collect_metrics()
                metrics_df["wflow_id"] = wf_id_i
                return (
                    {
                        "wflow_id": wf_id_i,
                        "tune_results": tune_results,
                        "metrics": metrics_df,
                    },
                    None,
                )
            except Exception as e:
                error_msg = f"Workflow '{wf_id_i}' failed: {str(e)}"
                return (None, error_msg)

        results = parallel_map(
            tune_workflow,
            work_items,
            n_jobs=effective_n_jobs,
            verbose=verbose,
            desc="Tuning workflows",
        )

        all_results = []
        errors_by_id: Dict[str, str] = {}
        for (wf_id, _wf, _resamples, _grid, _metrics, _control), (result_dict, error_msg) in zip(
            work_items, results
        ):
            if error_msg:
                print(f"Warning: {error_msg}")
                errors_by_id[wf_id] = error_msg
                continue
            all_results.append(result_dict)

        return WorkflowSetResults(
            results=all_results, workflow_set=self, metrics=metrics, errors=errors_by_id
        )

    def tune_bayes(
        self,
        resamples: Any,
        param_info: Any,
        metrics: Any = None,
        control: Any = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
    ) -> "WorkflowSetResults":
        """
        Tune all workflows via sequential Bayesian optimization (py_tune.tune_bayes).

        Mirrors tune_grid()'s structure: workflow-level parallelism is driven by
        parallel_map so n_jobs scales across the workflows, not just the inner
        Gaussian-Process-guided search; each per-workflow tune_bayes call runs
        with n_jobs=1 to avoid nested parallelism.

        Args:
            resamples: Resampling object
            param_info: Parameter search-space spec (e.g.
                {'penalty': {'range': (0.001, 1.0), 'trans': 'log'}}), or a dict
                of {wflow_id: param_info} to use a different search space per
                workflow (mirrors tune_grid's per-workflow grid dict).
            metrics: Metric set for evaluation
            control: BayesControl instance (see py_tune.control_bayes)
            n_jobs: Number of parallel workers across workflows. None or 1
                for sequential execution, -1 for all CPU cores.
            verbose: If True, display progress messages.
            seed: Random seed forwarded to each per-workflow tune_bayes() call
                for reproducibility.

        Returns:
            WorkflowSetResults containing tuning results
        """
        from py_tune import tune_bayes as tune_bayes_fn

        # Handle single param_info vs per-workflow param_info. A per-workflow
        # spec is a dict keyed by wflow_id whose values are themselves dicts of
        # per-parameter specs (each with a 'range' key) — distinguish the two
        # shapes by checking whether the values look like per-workflow specs.
        if isinstance(param_info, dict) and set(param_info.keys()) & set(self.workflows.keys()):
            param_infos = param_info
        else:
            param_infos = {wf_id: param_info for wf_id in self.workflows}

        # Prepare work items
        work_items = [
            (wf_id, wf, resamples, param_infos.get(wf_id, param_info), metrics, control)
            for wf_id, wf in self.workflows.items()
        ]

        # Validate and resolve n_jobs (same pattern as tune_grid)
        effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=verbose)

        if verbose:
            info = format_parallel_info(effective_n_jobs, len(work_items), "workflows")
            print(f"Bayesian-tuning workflows: {info}...")

        # Define worker function — inner tune_bayes uses n_jobs=1 to prevent
        # nested parallelism when the outer loop is itself parallel.
        def tune_workflow(args):
            wf_id_i, wf_i, resamples_i, param_info_i, metrics_i, control_i = args
            # Mirror tune_grid: catch per-workflow failures and return them as
            # (None, error_msg) so one bad workflow does not crash the whole set.
            try:
                tune_results = tune_bayes_fn(
                    wf_i,
                    resamples_i,
                    param_info=param_info_i,
                    metrics=metrics_i,
                    control=control_i,
                    n_jobs=1,
                    seed=seed,
                )
                metrics_df = tune_results.collect_metrics()
                metrics_df["wflow_id"] = wf_id_i
                return (
                    {
                        "wflow_id": wf_id_i,
                        "tune_results": tune_results,
                        "metrics": metrics_df,
                    },
                    None,
                )
            except Exception as e:
                error_msg = f"Workflow '{wf_id_i}' failed: {str(e)}"
                return (None, error_msg)

        results = parallel_map(
            tune_workflow,
            work_items,
            n_jobs=effective_n_jobs,
            verbose=verbose,
            desc="Bayesian-tuning workflows",
        )

        all_results = []
        errors_by_id: Dict[str, str] = {}
        for (wf_id, _wf, _resamples, _param_info, _metrics, _control), (
            result_dict,
            error_msg,
        ) in zip(work_items, results):
            if error_msg:
                print(f"Warning: {error_msg}")
                errors_by_id[wf_id] = error_msg
                continue
            all_results.append(result_dict)

        return WorkflowSetResults(
            results=all_results, workflow_set=self, metrics=metrics, errors=errors_by_id
        )

    def _per_workflow_dict(self, value: Any) -> Dict[str, Any]:
        """Resolve a shared-or-per-workflow value into a {wflow_id: value} dict.

        Mirrors tune_grid()'s/tune_bayes()'s existing convention: a dict whose
        keys intersect this set's wflow_ids is treated as already per-workflow
        (one entry per workflow); anything else (including a plain dict that
        isn't keyed by wflow_id, e.g. a shared param_info spec) is broadcast
        to every workflow unchanged.
        """
        return _per_workflow_dict(self.workflows.keys(), value)

    def _tune_workflows_parallel(
        self,
        tune_fn: Callable,
        resamples: Any,
        param_info: Any,
        call_kwargs: Dict[str, Any],
        metrics_for_results: Any = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        desc: str = "Tuning workflows",
        per_workflow_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> "WorkflowSetResults":
        """
        Shared per-workflow parallel-fan-out driver for the py_tune methods
        that take ``(workflow, resamples, param_info=..., n_jobs=..., ...)``.

        Mirrors tune_grid()'s/tune_bayes()'s structure: workflow-level
        parallelism via parallel_map (n_jobs scales across workflows, not
        just the inner search), a per-workflow param_info dict is honoured
        (see _per_workflow_dict), each per-workflow call runs with n_jobs=1
        to avoid nested parallelism, and a failing workflow is dropped with
        a warning rather than crashing the whole set.

        Args:
            tune_fn: The py_tune free function to call per workflow (e.g.
                py_tune.tune_random).
            resamples: Resampling object, shared across all workflows.
            param_info: Parameter search-space spec, shared or per-workflow
                (dict keyed by wflow_id -- see _per_workflow_dict).
            call_kwargs: Extra keyword arguments forwarded to tune_fn for
                EVERY workflow verbatim (e.g. {"size": 20, "control": ctrl}).
                Callers assemble this themselves since the 5 py_tune methods
                this drives do not share one keyword signature (e.g.
                tune_random has no `control`, tune_bayes has no `grid`).
            metrics_for_results: Metric set attached to the returned
                WorkflowSetResults (informational; each per-workflow call
                already received its own `metrics` via call_kwargs).
            n_jobs: Number of parallel workers across workflows.
            verbose: If True, display progress messages.
            desc: Progress-bar / log label.
            per_workflow_kwargs: Optional {wflow_id: {kwarg: value}} overrides
                merged into call_kwargs for that specific workflow (e.g. a
                per-workflow `grid` for the racing methods, mirroring
                tune_grid's per-workflow grid dict).

        Returns:
            WorkflowSetResults containing tuning results.
        """
        # workflowset.py imports this module, so the helper is resolved on the
        # facade at call time. A module-level import would cycle, and patches of
        # py_workflowsets.workflowset._run_tune_workflows_parallel must still apply.
        facade = importlib.import_module("py_workflowsets.workflowset")
        all_results, errors_by_id = facade._run_tune_workflows_parallel(
            self.workflows,
            tune_fn,
            resamples,
            param_info,
            call_kwargs,
            n_jobs=n_jobs,
            verbose=verbose,
            desc=desc,
            per_workflow_kwargs=per_workflow_kwargs,
        )
        return WorkflowSetResults(
            results=all_results, workflow_set=self, metrics=metrics_for_results, errors=errors_by_id
        )

    def tune_random(
        self,
        resamples: Any,
        param_info: Any = None,
        size: int = 20,
        metrics: Any = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
    ) -> "WorkflowSetResults":
        """
        Tune all workflows via random search (py_tune.tune_random).

        Args:
            resamples: Resampling object
            param_info: Parameter search-space spec (shared or per-workflow
                dict keyed by wflow_id). When omitted, each workflow
                auto-discovers its own tunables from its `tune()` markers
                (py_tune.tune_random's existing behaviour).
            size: Number of random configurations to evaluate per workflow.
            metrics: Metric set for evaluation
            n_jobs: Number of parallel workers across workflows.
            verbose: If True, display progress messages.
            seed: Random seed forwarded to each per-workflow tune_random() call.

        Returns:
            WorkflowSetResults containing tuning results
        """
        from py_tune import tune_random as tune_random_fn

        return self._tune_workflows_parallel(
            tune_random_fn,
            resamples,
            param_info,
            call_kwargs={"size": size, "metrics": metrics, "seed": seed},
            metrics_for_results=metrics,
            n_jobs=n_jobs,
            verbose=verbose,
            desc="Random-searching workflows",
        )

    def tune_race_anova(
        self,
        resamples: Any,
        grid: Any = None,
        param_info: Any = None,
        metrics: Any = None,
        eval_time: Optional[float] = None,
        control: Any = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
    ) -> "WorkflowSetResults":
        """
        Tune all workflows via racing with ANOVA (py_tune.tune_race_anova).

        Args:
            resamples: Resampling object
            grid: Parameter grid (int size, DataFrame, or per-workflow dict
                keyed by wflow_id -- mirrors tune_grid's per-workflow grid).
            param_info: Parameter search-space spec (shared or per-workflow).
            metrics: Metric set for evaluation
            eval_time: Optional evaluation time budget forwarded per workflow.
            control: RaceControl instance (see py_tune.control_race)
            n_jobs: Number of parallel workers across workflows.
            verbose: If True, display progress messages.
            seed: Seed for the order in which resamples are raced, forwarded
                to every workflow's py_tune.tune_race_anova call. ``None``
                (default) keeps a fresh random order per call.

        Returns:
            WorkflowSetResults containing tuning results
        """
        from py_tune import tune_race_anova as tune_race_anova_fn

        grids = self._per_workflow_dict(grid)
        return self._tune_workflows_parallel(
            tune_race_anova_fn,
            resamples,
            param_info,
            call_kwargs={
                "metrics": metrics,
                "eval_time": eval_time,
                "control": control,
                "seed": seed,
            },
            per_workflow_kwargs={wf_id: {"grid": grids[wf_id]} for wf_id in self.workflows},
            metrics_for_results=metrics,
            n_jobs=n_jobs,
            verbose=verbose,
            desc="ANOVA-racing workflows",
        )

    def tune_race_win_loss(
        self,
        resamples: Any,
        grid: Any = None,
        param_info: Any = None,
        metrics: Any = None,
        eval_time: Optional[float] = None,
        control: Any = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
    ) -> "WorkflowSetResults":
        """
        Tune all workflows via racing with win/loss models (py_tune.tune_race_win_loss).

        Args: see tune_race_anova (identical shape; different racing statistic).

        Returns:
            WorkflowSetResults containing tuning results
        """
        from py_tune import tune_race_win_loss as tune_race_win_loss_fn

        grids = self._per_workflow_dict(grid)
        return self._tune_workflows_parallel(
            tune_race_win_loss_fn,
            resamples,
            param_info,
            call_kwargs={
                "metrics": metrics,
                "eval_time": eval_time,
                "control": control,
                "seed": seed,
            },
            per_workflow_kwargs={wf_id: {"grid": grids[wf_id]} for wf_id in self.workflows},
            metrics_for_results=metrics,
            n_jobs=n_jobs,
            verbose=verbose,
            desc="Win/loss-racing workflows",
        )

    def tune_sim_anneal(
        self,
        resamples: Any,
        param_info: Any = None,
        initial: Optional[Dict[str, Any]] = None,
        metrics: Any = None,
        control: Any = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
    ) -> "WorkflowSetResults":
        """
        Tune all workflows via simulated annealing (py_tune.tune_sim_anneal).

        Args:
            resamples: Resampling object
            param_info: Parameter search-space spec (shared or per-workflow).
            initial: Optional starting configuration, shared across all
                workflows (per-workflow overrides are not supported --
                a single starting point rarely makes sense across different
                model types anyway).
            metrics: Metric set for evaluation
            control: SimAnnealControl instance (see py_tune.control_sim_anneal)
            n_jobs: Number of parallel workers across workflows.
            verbose: If True, display progress messages.
            seed: Random seed forwarded to each per-workflow tune_sim_anneal() call.

        Returns:
            WorkflowSetResults containing tuning results
        """
        from py_tune import tune_sim_anneal as tune_sim_anneal_fn

        return self._tune_workflows_parallel(
            tune_sim_anneal_fn,
            resamples,
            param_info,
            call_kwargs={
                "initial": initial,
                "metrics": metrics,
                "control": control,
                "seed": seed,
            },
            metrics_for_results=metrics,
            n_jobs=n_jobs,
            verbose=verbose,
            desc="Simulated-annealing workflows",
        )

    def tune_genetic(
        self,
        resamples: Any,
        param_info: Any = None,
        metrics: Any = None,
        control: Any = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        seed: Optional[int] = None,
        use_raw_evaluator: bool = False,
    ) -> "WorkflowSetResults":
        """
        Tune all workflows via genetic algorithm (py_tune.tune_genetic).

        Args:
            resamples: Resampling object
            param_info: Parameter search-space spec (shared or per-workflow).
            metrics: Metric set for evaluation
            control: GeneticControl instance (see py_tune.control_genetic)
            n_jobs: Number of parallel workers across workflows.
            verbose: If True, display progress messages.
            seed: Random seed forwarded to each per-workflow tune_genetic() call.
            use_raw_evaluator: Opt-in fast path forwarded to each per-workflow
                tune_genetic() call (see py_tune.genetic).

        Returns:
            WorkflowSetResults containing tuning results
        """
        from py_tune import tune_genetic as tune_genetic_fn

        return self._tune_workflows_parallel(
            tune_genetic_fn,
            resamples,
            param_info,
            call_kwargs={
                "metrics": metrics,
                "control": control,
                "seed": seed,
                "use_raw_evaluator": use_raw_evaluator,
            },
            metrics_for_results=metrics,
            n_jobs=n_jobs,
            verbose=verbose,
            desc="Genetic-algorithm-tuning workflows",
        )

    def _fit_single_workflow_backtest(
        self, wf_id: str, wf: Any, resamples: Any, metrics: Any, keep_fits: bool = False
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Fit single workflow across all vintage folds.

        Helper function for fit_backtests().

        Args:
            wf_id: Workflow ID
            wf: Workflow object
            resamples: VintageCV object
            metrics: Metric set
            keep_fits: If True, each fold dict also holds ``"fit"`` (the
                ``WorkflowFit`` trained on that vintage), ``"test"`` (the
                point-in-time test frame it was evaluated on) and
                ``"future_predictors"`` (the VintageCV policy, as text). When
                False (default) the fold dicts are unchanged.

        Returns:
            Tuple of (result_dict, error_msg)
        """
        try:
            fold_results = []
            from py_recipes.fold_context import FoldContext, VintageContext

            n_folds = len(resamples)

            # Fit workflow on each vintage fold
            for fold_idx, split in enumerate(resamples):
                # Get training and test data
                train = split.training()
                test = split.testing()
                vintage_info = split.get_vintage_info()

                # Build fold context carrying the as-of date for vintage-aware steps
                as_of = vintage_info.get("vintage_date")
                fold_ctx = FoldContext(
                    fold_index=fold_idx,
                    n_folds=n_folds,
                    as_of_date=as_of,
                    extra=(
                        {
                            "vintage": VintageContext(
                                as_of_date=as_of,
                                vintage_index=fold_idx,
                                n_vintages=n_folds,
                            )
                        }
                        if as_of is not None
                        else {}
                    ),
                )

                # Fit workflow on training data
                fit = wf.fit(train, _fold_context=fold_ctx)

                # Predict on test data
                predictions = fit.predict(test)

                # Evaluate predictions
                # Get outcome column from fit object
                outcome_col = None
                from py_workflows.workflow import WorkflowFit

                if isinstance(fit, WorkflowFit):
                    preproc = fit.extract_preprocessor()
                    # Check if preproc is a formula string (e.g., "y ~ x1 + x2")
                    if isinstance(preproc, str) and "~" in preproc:
                        # Parse outcome from formula: "outcome ~ predictors"
                        outcome_col = preproc.split("~")[0].strip()
                    elif hasattr(preproc, "recipe") and hasattr(preproc.recipe, "formula"):
                        # PreparedRecipe from py_recipes - extract outcome from recipe formula
                        formula = preproc.recipe.formula
                        if formula and "~" in formula:
                            outcome_col = formula.split("~")[0].strip()
                    elif hasattr(preproc, "blueprint") and hasattr(
                        preproc.blueprint, "outcome_col"
                    ):
                        outcome_col = preproc.blueprint.outcome_col

                if outcome_col is None or outcome_col not in test.columns:
                    outcome_col = _fallback_outcome_col(test, predictions, resamples)

                if (
                    outcome_col is not None
                    and outcome_col in test.columns
                    and ".pred" in predictions.columns
                ):
                    # Calculate all metrics using metric_set function
                    # metric_set returns a function that takes (truth, estimate) as Series
                    #
                    # Row alignment: when a recipe drops rows (step_lag + step_naomit,
                    # step_outlier(strategy='remove'), ...) the prediction vector is
                    # SHORTER than ``test`` and must be matched to the surviving rows
                    # by their original index, mirroring the fit_resamples CV path.
                    # When index-based alignment is not possible (or a raw-path TS
                    # model forecasts MORE steps than there are test rows), fall back
                    # to trimming both vectors to their common leading length so
                    # metrics are computed on aligned data instead of crashing/
                    # misaligning on a raw ``.values`` comparison.
                    truth, aligned_test = _align_backtest_truth(fit, test, predictions, outcome_col)
                    estimate = pd.Series(predictions[".pred"].values, name="estimate")
                    truth, estimate = _trim_to_common_length(truth, estimate)
                    # Thread the fold's training-outcome series for scale-free TS
                    # metrics (mase/rmsse); other metrics ignore it.
                    train_outcome = (
                        pd.Series(train[outcome_col].values, name="train")
                        if outcome_col in train.columns
                        else None
                    )
                    metrics_df = _compute_metrics_with_train(
                        metrics, truth, estimate, train_outcome
                    )

                    # Store actuals and residuals alongside predictions, using the
                    # aligned truth so the lengths always match ``predictions``.
                    predictions = predictions.copy()
                    actual_vals = aligned_test[outcome_col].values
                    if len(actual_vals) != len(predictions):
                        n_common = min(len(actual_vals), len(predictions))
                        predictions = predictions.iloc[:n_common].copy()
                        actual_vals = actual_vals[:n_common]
                        aligned_test = aligned_test.iloc[:n_common]
                    predictions["actual"] = actual_vals
                    predictions["residual"] = predictions["actual"] - predictions[".pred"]
                    # Carry the fold's date column using the VintageCV's configured
                    # date column (resamples.date_col), not a hardcoded "date" — so
                    # non-default date columns (e.g. date_column="ds") still populate
                    # the per-fold predictions for timeline plots.  Pull dates from
                    # the row-aligned test subset (``aligned_test``), not the raw
                    # ``test`` split, so a row-dropping recipe does not raise a
                    # length mismatch ("Length of values (N) does not match length
                    # of index (M)") when predictions are shorter than the split.
                    date_col = getattr(resamples, "date_col", "date")
                    if date_col in aligned_test.columns:
                        predictions[date_col] = aligned_test[date_col].values
                else:
                    # No outcome column found - create empty metrics
                    metrics_df = pd.DataFrame(columns=["metric", "value"])

                fold_record = {
                    "fold_idx": fold_idx,
                    "vintage_info": vintage_info,
                    "predictions": predictions,
                    "metrics": metrics_df,
                }
                if keep_fits:
                    _store_fold_fit(fold_record, fit, test, resamples)
                fold_results.append(fold_record)

            result = {"wflow_id": wf_id, "folds": fold_results}

            return (result, None)

        except Exception as e:
            error_msg = f"Workflow '{wf_id}' failed: {str(e)}"
            return (None, error_msg)

    def fit_backtests(
        self,
        resamples: Any,
        metrics: Any = None,
        group_col: Optional[str] = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        suppress_warnings: bool = False,
        on_all_failed: Optional[str] = None,
        keep_fits: bool = False,
    ) -> "BacktestResults":
        """
        Fit all workflows across vintage folds for backtesting.

        Evaluates all workflows using vintage cross-validation to simulate
        production forecasting conditions with point-in-time data.

        Args:
            resamples: VintageCV object with vintage-aware splits
            metrics: Metric set for evaluation
            group_col: Deprecated. Use ``fit_backtests_grouped(resamples, group_col=...)``.
                    When given, emits a ``DeprecationWarning`` and delegates to
                    ``fit_backtests_grouped``, returning its ``BacktestResultsGrouped``.
            n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                    -1 for all CPU cores, or positive integer for specific number of cores.
            verbose: If True, display progress messages
            suppress_warnings: If True, suppress all warning messages (fitting errors
                    still reported). Useful for reducing noise in parallel execution.
                    A total failure still warns.
            on_all_failed: What to do when every workflow fit fails (partial failure
                    never raises). ``None`` (default) behaves like ``"warn"``, and in
                    addition emits one ``FutureWarning`` (only when all fits failed)
                    announcing that the default will become ``"raise"``. ``"warn"``
                    emits one ``UserWarning`` and returns an empty ``BacktestResults``
                    with the failures in ``.errors``. ``"raise"`` raises ``ValueError``
                    carrying the failure count, the first error and the
                    ``future_predictors='persistence'`` / ``known_in_advance`` hint.
            keep_fits: If True, keep each vintage's fitted ``WorkflowFit`` and the
                point-in-time test frame it was scored on in the fold dicts
                (``"fit"``, ``"test"``), so ``BacktestResults.sensitivity()`` can
                score the fits that were actually backtested. Default False keeps
                memory and pickles as they were. With ``n_jobs > 1`` the fits
                travel back through the loky return; a workflow whose fitted
                engine cannot be pickled is recorded in ``.errors`` with a
                message naming ``keep_fits`` instead of crashing the pool.

        Returns:
            BacktestResults object containing vintage-specific analysis methods

        Raises:
            ValueError: If ``on_all_failed`` is not ``None``, ``"warn"`` or ``"raise"``,
                or if it is ``"raise"`` and every fit failed.

        Examples:
            >>> from py_backtest import VintageCV
            >>> from py_workflowsets import WorkflowSet
            >>> from py_yardstick import metric_set, rmse, mae
            >>>
            >>> # Create workflow set
            >>> wf_set = WorkflowSet.from_cross(
            ...     preproc=["y ~ x1", "y ~ x1 + x2"],
            ...     models=[linear_reg(), rand_forest().set_mode("regression")]
            ... )
            >>>
            >>> # Create vintage CV
            >>> vintage_cv = VintageCV(
            ...     data=vintage_df,
            ...     as_of_col="as_of_date",
            ...     date_column="date",
            ...     initial="2 years",
            ...     assess="3 months",
            ...     outcome_col="y",
            ...     future_predictors="persistence"
            ... )
            >>>
            >>> # Backtest all workflows
            >>> results = wf_set.fit_backtests(
            ...     vintage_cv,
            ...     metrics=metric_set(rmse, mae),
            ...     verbose=True
            ... )
            >>>
            >>> # Analyze results
            >>> top_models = results.rank_results("rmse", n=5)
            >>> drift = results.analyze_vintage_drift("rmse")
        """
        from py_backtest import BacktestResults

        if metrics is None:
            from py_yardstick import metric_set, rmse, mae, r_squared

            metrics = metric_set(rmse, mae, r_squared)

        _validate_on_all_failed(on_all_failed)

        if group_col is not None:
            warnings.warn(
                "Grouped backtesting via fit_backtests(group_col=...) is deprecated; "
                "call fit_backtests_grouped(resamples, group_col=...) directly. "
                "Delegating to fit_backtests_grouped.",
                DeprecationWarning,
                stacklevel=2,
            )
            return self.fit_backtests_grouped(
                resamples,
                group_col=group_col,
                metrics=metrics,
                n_jobs=n_jobs,
                verbose=verbose,
                suppress_warnings=suppress_warnings,
                on_all_failed=on_all_failed,
                keep_fits=keep_fits,
            )

        # A VintageCV carrying group_by produces panel folds, but this pooled
        # path drops the group column from predictions/metrics. Refuse rather
        # than silently returning pooled results.
        cv_group_by = getattr(resamples, "group_by", None)
        if cv_group_by is not None:
            raise NotImplementedError(
                f"Grouped backtesting via VintageCV(group_col={cv_group_by!r}) (formerly group_by) is not "
                "supported by fit_backtests(): predictions and metrics would be "
                "pooled across groups without the group column. Use "
                "fit_backtests_grouped(resamples, group_col=...) for per-group "
                "backtesting, or build the VintageCV without group_by for a "
                "pooled backtest."
            )

        # Prepare work items
        work_items = [(wf_id, wf, resamples, metrics) for wf_id, wf in self.workflows.items()]

        # Validate and resolve n_jobs
        effective_n_jobs = validate_n_jobs(
            n_jobs, len(work_items), verbose=verbose and not suppress_warnings
        )

        if verbose and not suppress_warnings:
            info = format_parallel_info(effective_n_jobs, len(work_items), "workflows")
            print(f"Backtesting {info}...")

        # Define worker function for parallel_map
        def backtest_workflow(args):
            wf_id, wf, resamples, metrics = args
            if suppress_warnings:
                with suppress_all_warnings():
                    outcome = self._fit_single_workflow_backtest(
                        wf_id, wf, resamples, metrics, keep_fits=keep_fits
                    )
            else:
                outcome = self._fit_single_workflow_backtest(
                    wf_id, wf, resamples, metrics, keep_fits=keep_fits
                )
            if keep_fits and effective_n_jobs > 1:
                outcome = _refuse_unpicklable_fits(wf_id, outcome)
            return outcome

        # Execute with parallel_map (handles both sequential and parallel)
        results = parallel_map(
            backtest_workflow,
            work_items,
            n_jobs=effective_n_jobs,
            verbose=verbose,
            desc="Backtesting workflow",
        )

        # Process results
        backtest_results = {}
        errors = {}

        for (wf_id, _wf, _resamples, _metrics), (result_dict, error_msg) in zip(
            work_items, results
        ):
            if error_msg:
                errors[wf_id] = error_msg
            else:
                backtest_results[result_dict["wflow_id"]] = result_dict

        # Partial failure: one aggregated warning (errors stay in .errors)
        if errors and backtest_results and not suppress_warnings:
            _warn_partial_backtest_failure(
                len(errors), len(work_items), next(iter(errors.values()))
            )

        if verbose and not suppress_warnings:
            print(f"Backtest evaluation complete: {len(backtest_results)} successful")

        if errors and not backtest_results:
            _warn_total_backtest_failure(
                resamples, len(errors), next(iter(errors.values())), on_all_failed
            )

        return BacktestResults(
            results=backtest_results,
            errors=errors,
            date_column=getattr(resamples, "date_col", None) or "date",
            workflows=dict(self.workflows),
            resamples=resamples,
        )

    def fit_backtests_grouped(
        self,
        resamples: Any,
        group_col: str,
        metrics: Any = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        suppress_warnings: bool = False,
        on_all_failed: Optional[str] = None,
        keep_fits: bool = False,
    ) -> "BacktestResultsGrouped":
        """
        Fit all workflows across vintage folds for each group separately.

        Creates separate backtest results per group, enabling group-specific
        analysis of forecast accuracy with vintage data.

        Args:
            resamples: VintageCV object with vintage-aware splits
            group_col: Column name identifying groups (regions, products, etc.)
            metrics: Metric set for evaluation
            n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                    -1 for all CPU cores, or positive integer for specific number of cores.
            verbose: If True, display progress messages
            suppress_warnings: If True, suppress the aggregated partial-failure
                warning (a total failure still warns). Failures stay in ``.errors``.
            on_all_failed: What to do when every workflow-group fit fails (partial
                failure never raises). ``None`` (default) behaves like ``"warn"`` and
                also emits one ``FutureWarning`` (only when all fits failed) announcing
                that the default will become ``"raise"``. ``"warn"`` emits one
                ``UserWarning`` and returns an empty result. ``"raise"`` raises
                ``ValueError`` with the failure count, the first error and the
                ``future_predictors='persistence'`` / ``known_in_advance`` hint.
            keep_fits: If True, keep each group's per-vintage ``WorkflowFit`` and
                the group-filtered test frame in the fold dicts (``"fit"``,
                ``"test"``), so ``BacktestResultsGrouped.sensitivity()`` can score
                them. Default False keeps memory and pickles unchanged. With
                ``n_jobs > 1`` an unpicklable fitted engine is recorded in
                ``.errors`` with a message naming ``keep_fits``.

        Returns:
            BacktestResultsGrouped object with group-aware analysis methods

        Raises:
            ValueError: If the group column is missing, if ``on_all_failed`` is not
                ``None``, ``"warn"`` or ``"raise"``, or if it is ``"raise"`` and every
                fit failed.

        Example:
            >>> from py_backtest import VintageCV
            >>> from py_workflowsets import WorkflowSet
            >>> from py_yardstick import metric_set, rmse, mae
            >>>
            >>> # Create workflow set
            >>> wf_set = WorkflowSet.from_cross(
            ...     preproc=["y ~ x1", "y ~ x1 + x2"],
            ...     models=[linear_reg(), rand_forest().set_mode("regression")]
            ... )
            >>>
            >>> # Create vintage CV
            >>> vintage_cv = VintageCV(
            ...     data=vintage_df,
            ...     as_of_col="as_of_date",
            ...     date_column="date",
            ...     initial="2 years",
            ...     assess="3 months",
            ...     group_col="region",
            ...     outcome_col="y",
            ...     future_predictors="persistence"
            ... )
            >>>
            >>> # Backtest all workflows per group
            >>> results = wf_set.fit_backtests_grouped(
            ...     vintage_cv,
            ...     group_col="region",
            ...     metrics=metric_set(rmse, mae),
            ...     verbose=True
            ... )
            >>>
            >>> # Analyze results
            >>> group_comparison = results.compare_groups("rmse")
            >>> problems = results.identify_problem_groups("rmse")
        """
        from py_backtest import BacktestResultsGrouped

        _validate_on_all_failed(on_all_failed)

        if metrics is None:
            from py_yardstick import metric_set, rmse, mae, r_squared

            metrics = metric_set(rmse, mae, r_squared)

        # Validate group column exists in data
        if group_col not in resamples.data.columns:
            raise ValueError(
                f"Group column '{group_col}' not found in data. "
                f"Available columns: {list(resamples.data.columns)}"
            )

        # Get unique groups
        groups = resamples.data[group_col].unique().tolist()

        if verbose:
            print(f"Backtesting across {len(groups)} groups: {groups}")

        # Prepare work items (workflow × group combinations)
        work_items = []
        for wf_id, wf in self.workflows.items():
            for group in groups:
                work_items.append((wf_id, wf, resamples, metrics, group_col, group))

        # Validate and resolve n_jobs
        effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=verbose)

        if verbose:
            info = format_parallel_info(
                effective_n_jobs, len(work_items), "workflow-group combinations"
            )
            print(f"Backtesting {info}...")

        # Define worker function for parallel_map
        def backtest_grouped(args):
            wf_id, wf, resamples, metrics, group_col, group = args
            outcome = self._fit_single_workflow_backtest_grouped(
                wf_id, wf, resamples, metrics, group_col, group, keep_fits=keep_fits
            )
            if keep_fits and effective_n_jobs > 1:
                outcome = _refuse_unpicklable_fits(wf_id, outcome, group=group)
            return outcome

        # Execute with parallel_map (handles both sequential and parallel)
        results_list = parallel_map(
            backtest_grouped,
            work_items,
            n_jobs=effective_n_jobs,
            verbose=verbose,
            desc="Backtesting workflow-group",
        )

        # Organize results by workflow, then by group
        backtest_results = {}
        errors = {}

        for item, (result_dict, error_msg) in zip(work_items, results_list):
            if error_msg:
                errors[(item[0], item[5])] = error_msg
            else:
                wf_id = result_dict["wflow_id"]
                group = result_dict["group"]

                if wf_id not in backtest_results:
                    backtest_results[wf_id] = {"groups": {}}

                n_folds = len(result_dict.get("folds") or [])
                if n_folds == 0:
                    warnings.warn(
                        f"Grouped backtest for workflow '{wf_id}' group "
                        f"'{group}' produced 0 folds. Not counting this group "
                        f"as a success. Pass group_col= on VintageCV for panel "
                        f"data, or drop groups that cannot form a fold.",
                        UserWarning,
                    )
                    continue

                backtest_results[wf_id]["groups"][group] = {
                    "folds": result_dict["folds"],
                    "metrics": result_dict.get("metrics"),
                }

        if verbose:
            n_successful = sum(len(wr["groups"]) for wr in backtest_results.values())
            print(
                f"✓ Grouped backtest evaluation complete: {n_successful} workflow-group combinations successful"
            )

        n_successful_pairs = sum(len(wr["groups"]) for wr in backtest_results.values())
        if errors and n_successful_pairs == 0:
            _warn_total_backtest_failure(
                resamples, len(errors), next(iter(errors.values())), on_all_failed
            )
        elif errors and not suppress_warnings:
            _warn_partial_backtest_failure(
                len(errors), len(work_items), next(iter(errors.values()))
            )

        return BacktestResultsGrouped(
            results=backtest_results,
            group_col=group_col,
            groups=groups,
            errors=errors,
            date_column=getattr(resamples, "date_col", None) or "date",
        )

    def _fit_single_workflow_backtest_grouped(
        self,
        wf_id: str,
        wf: Any,
        resamples: Any,
        metrics: Any,
        group_col: str,
        group: str,
        keep_fits: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Fit single workflow on a single group across all vintage folds.

        Helper function for fit_backtests_grouped().

        Args:
            wf_id: Workflow ID
            wf: Workflow object
            resamples: VintageCV object
            metrics: Metric set
            group_col: Group column name
            group: Group value to filter data
            keep_fits: If True, each fold dict also holds ``"fit"``, the
                group-filtered ``"test"`` frame and ``"future_predictors"``.
                Default False leaves the fold dicts unchanged.

        Returns:
            Tuple of (result_dict, error_msg)
        """
        try:
            fold_results = []
            from py_recipes.fold_context import FoldContext, VintageContext

            n_folds = len(resamples)

            # Fit workflow on each vintage fold, filtered to this group
            for fold_idx, split in enumerate(resamples):
                # Get training and test data
                train_full = split.training()
                test_full = split.testing()
                vintage_info = split.get_vintage_info()

                # Build fold context carrying the as-of date for vintage-aware steps
                # (same context for all groups in this fold — as_of_date is fold-level)
                as_of = vintage_info.get("vintage_date")
                fold_ctx = FoldContext(
                    fold_index=fold_idx,
                    n_folds=n_folds,
                    as_of_date=as_of,
                    extra=(
                        {
                            "vintage": VintageContext(
                                as_of_date=as_of,
                                vintage_index=fold_idx,
                                n_vintages=n_folds,
                            )
                        }
                        if as_of is not None
                        else {}
                    ),
                )

                # Filter to this group
                train = train_full[train_full[group_col] == group].copy()
                test = test_full[test_full[group_col] == group].copy()

                if len(train) == 0:
                    # No data for this group in this fold
                    continue

                if len(test) == 0:
                    # No test data for this group
                    continue

                # Fit workflow on training data
                fit = wf.fit(train, _fold_context=fold_ctx)

                # Predict on test data
                predictions = fit.predict(test)

                # Evaluate predictions
                outcome_col = None
                from py_workflows.workflow import WorkflowFit

                if isinstance(fit, WorkflowFit):
                    preproc = fit.extract_preprocessor()
                    if isinstance(preproc, str) and "~" in preproc:
                        outcome_col = preproc.split("~")[0].strip()
                    elif hasattr(preproc, "recipe") and hasattr(preproc.recipe, "formula"):
                        formula = preproc.recipe.formula
                        if formula and "~" in formula:
                            outcome_col = formula.split("~")[0].strip()
                    elif hasattr(preproc, "blueprint") and hasattr(
                        preproc.blueprint, "outcome_col"
                    ):
                        outcome_col = preproc.blueprint.outcome_col

                if outcome_col is None or outcome_col not in test.columns:
                    outcome_col = _fallback_outcome_col(
                        test, predictions, resamples, group_col=group_col
                    )

                if (
                    outcome_col is not None
                    and outcome_col in test.columns
                    and ".pred" in predictions.columns
                ):
                    # Row alignment (see the per-fold backtest path above): match
                    # truth to the rows that survived recipe baking, then trim to a
                    # common length so a row-dropping recipe or a longer TS forecast
                    # never produces misaligned truth/estimate vectors.
                    truth, aligned_test = _align_backtest_truth(fit, test, predictions, outcome_col)
                    estimate = pd.Series(predictions[".pred"].values, name="estimate")
                    truth, estimate = _trim_to_common_length(truth, estimate)
                    # Thread the group's training-outcome series for scale-free TS
                    # metrics (mase/rmsse); other metrics ignore it.
                    train_outcome = (
                        pd.Series(train[outcome_col].values, name="train")
                        if outcome_col in train.columns
                        else None
                    )
                    metrics_df = _compute_metrics_with_train(
                        metrics, truth, estimate, train_outcome
                    )

                    # Same per-fold columns as the ungrouped path, so a group's
                    # BacktestResults supports horizon/timeline methods
                    # (compute_horizon_metrics, collect_predictions_by_horizon)
                    # that need the actuals and the VintageCV date column.
                    predictions = predictions.copy()
                    actual_vals = aligned_test[outcome_col].values
                    if len(actual_vals) != len(predictions):
                        n_common = min(len(actual_vals), len(predictions))
                        predictions = predictions.iloc[:n_common].copy()
                        actual_vals = actual_vals[:n_common]
                        aligned_test = aligned_test.iloc[:n_common]
                    predictions["actual"] = actual_vals
                    predictions["residual"] = predictions["actual"] - predictions[".pred"]
                    date_col = getattr(resamples, "date_col", "date")
                    if date_col in aligned_test.columns:
                        predictions[date_col] = aligned_test[date_col].values
                else:
                    metrics_df = pd.DataFrame(columns=["metric", "value"])

                # Update vintage info with group-specific counts
                group_vintage_info = vintage_info.copy()
                group_vintage_info["n_train_obs"] = len(train)
                group_vintage_info["n_test_obs"] = len(test)

                fold_record = {
                    "fold_idx": fold_idx,
                    "vintage_info": group_vintage_info,
                    "predictions": predictions,
                    "metrics": metrics_df,
                }
                if keep_fits:
                    _store_fold_fit(fold_record, fit, test, resamples)
                fold_results.append(fold_record)

            result = {"wflow_id": wf_id, "group": group, "folds": fold_results}

            return (result, None)

        except Exception as e:
            error_msg = f"Workflow '{wf_id}' on group '{group}' failed: {str(e)}"
            result = {"wflow_id": wf_id, "group": group, "folds": [], "error": str(e)}
            return (result, error_msg)

    def _fit_single_workflow_nested(
        self,
        wf_id: str,
        wf: Any,
        data: pd.DataFrame,
        group_col: str,
        per_group_prep: bool,
        min_group_size: int,
        allow_pooled_fallback: bool = False,
        inner_n_jobs: Optional[int] = 1,
        defer_outputs: bool = False,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Fit single workflow across all groups.

        Helper function for parallel execution in fit_nested.

        Args:
            wf_id: Workflow ID
            wf: Workflow object
            data: Training data
            group_col: Group column name
            per_group_prep: Per-group preprocessing flag
            min_group_size: Minimum group size
            allow_pooled_fallback: Forwarded to ``Workflow.fit_nested``.
            inner_n_jobs: Worker count for the per-group fit. ``1`` when this
                set has several workflows (the outer pool is the only pool).
                The caller's ``n_jobs`` when the set has a single workflow.
            defer_outputs: Leave ``outputs``/``coefs``/``stats`` as ``None``
                (``outputs_deferred`` set) for ``evaluate()`` to fill.

        Returns:
            Tuple of (result_dict, error_msg)
        """
        try:
            # Several workflows: keep this fit sequential so the outer
            # parallel_map is the only pool. One workflow: honor the caller's
            # n_jobs so groups fan out and the 120-group OOM cap can apply.
            nested_fit = wf.fit_nested(
                data,
                group_col=group_col,
                per_group_prep=per_group_prep,
                min_group_size=min_group_size,
                n_jobs=inner_n_jobs,
                allow_pooled_fallback=allow_pooled_fallback,
            )

            if defer_outputs:
                # evaluate() extracts them from the evaluated fit, which
                # replaces anything extracted here.
                outputs = coefs = stats = None
            else:
                # Extract outputs with group column
                outputs, coefs, stats = nested_fit.extract_outputs()

            result = {
                "wflow_id": wf_id,
                "nested_fit": nested_fit,
                "outputs": outputs,
                "coefs": coefs,
                "stats": stats,
            }
            if defer_outputs:
                result["outputs_deferred"] = True

            return (result, None)

        except Exception as e:
            error_msg = f"Workflow '{wf_id}' failed: {str(e)}"
            # Return error result with NaN metrics
            result = {
                "wflow_id": wf_id,
                "nested_fit": None,
                "outputs": None,
                "coefs": None,
                "stats": None,
                "error": str(e),
            }
            return (result, error_msg)

    def fit_nested(
        self,
        data: pd.DataFrame,
        group_col: str,
        per_group_prep: bool = True,
        min_group_size: int = 30,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        show_progress: bool = False,
        suppress_warnings: bool = False,
        allow_pooled_fallback: bool = False,
        defer_outputs: bool = False,
    ) -> "WorkflowSetNestedResults":
        """
        Fit all workflows across all groups independently (nested/panel modeling).

        Fits a separate model for each group within each workflow. This allows
        different groups to have different model parameters and optionally
        different preprocessing.

        Args:
            data: Training data with group column
            group_col: Column name identifying groups
            per_group_prep: If True, fit a separate recipe for each group so per-group
                statistics (e.g. normalization mean/std, imputation values) never leak
                across groups (default: True, leak-safe). Pass False to prep the recipe
                once globally — faster for runs with many groups, at the cost of
                cross-group statistic leakage.
            min_group_size: Minimum samples for group-specific prep (default: 30)
            allow_pooled_fallback: If False (default), undersized groups are
                skipped rather than prepped on pooled data. See
                ``Workflow.fit_nested``.
            n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                    -1 for all CPU cores, or positive integer for specific number of cores.
            verbose: If True, display detailed progress messages
            show_progress: If True, display a progress bar instead of verbose text.
                          Takes precedence over verbose when both are True.
            suppress_warnings: If True, suppress all warning messages (fitting errors
                             will still be captured but not printed).
            defer_outputs: If True, skip the train-only ``extract_outputs()`` at
                fit time. Use it when ``evaluate()`` follows at once: evaluate
                extracts outputs from the evaluated fit, which replace the
                fit-time ones anyway. Until then each result's
                ``outputs``/``coefs``/``stats`` are ``None``; a workflow whose
                evaluation fails gets its train-only outputs then, the same as
                without this flag. Default False (unchanged).

        Returns:
            WorkflowSetNestedResults with group-aware metrics and outputs

        Examples:
            >>> # Create workflowset
            >>> wf_set = WorkflowSet.from_cross(
            ...     preproc=["y ~ x1", "y ~ x1 + x2"],
            ...     models=[linear_reg(), rand_forest()]
            ... )
            >>>
            >>> # Fit all workflows on all groups (sequential)
            >>> results = wf_set.fit_nested(train_data, group_col='country')
            >>>
            >>> # Fit with parallel execution
            >>> results = wf_set.fit_nested(train_data, group_col='country', n_jobs=-1, verbose=True)
            >>>
            >>> # Fit with progress bar (silences verbose output)
            >>> results = wf_set.fit_nested(train_data, group_col='country', show_progress=True)
            >>>
            >>> # Fit with progress bar and suppressed warnings (cleanest output)
            >>> results = wf_set.fit_nested(train_data, group_col='country',
            ...                             show_progress=True, suppress_warnings=True)
            >>>
            >>> # Get metrics by workflow and group
            >>> metrics = results.collect_metrics(by_group=True)
            >>>
            >>> # Rank workflows overall (average across groups)
            >>> ranked = results.rank_results('rmse', by_group=False, n=5)
            >>>
            >>> # Get best workflow per group
            >>> best_by_group = results.extract_best_workflow('rmse', by_group=True)
        """
        return _fit_nested_owner(
            self,
            data,
            group_col,
            per_group_prep=per_group_prep,
            min_group_size=min_group_size,
            n_jobs=n_jobs,
            verbose=verbose,
            show_progress=show_progress,
            suppress_warnings=suppress_warnings,
            allow_pooled_fallback=allow_pooled_fallback,
            defer_outputs=defer_outputs,
        )

    def fit_global(
        self,
        data: pd.DataFrame,
        group_col: str,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        show_progress: bool = False,
        suppress_warnings: bool = False,
    ) -> "WorkflowSetResults":
        """
        Fit all workflows globally with group as a feature.

        Fits a single model per workflow using all groups, with the group
        column included as a predictor. This assumes groups share similar
        patterns and can be modeled together.

        Args:
            data: Training data with group column
            group_col: Column name identifying groups
            n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                    -1 for all CPU cores, or positive integer for specific number of cores.
            verbose: If True, display detailed progress messages
            show_progress: If True, display a progress bar instead of verbose text.
                          Takes precedence over verbose when both are True.
            suppress_warnings: If True, suppress all warning messages (fitting errors
                             will still be captured but not printed).

        Returns:
            WorkflowSetResults containing global fits

        Examples:
            >>> # Create workflowset
            >>> wf_set = WorkflowSet.from_cross(
            ...     preproc=["y ~ x1", "y ~ x1 + x2"],
            ...     models=[linear_reg(), rand_forest()]
            ... )
            >>>
            >>> # Fit all workflows globally
            >>> results = wf_set.fit_global(train_data, group_col='country')
            >>>
            >>> # Fit with progress bar
            >>> results = wf_set.fit_global(train_data, group_col='country', show_progress=True)
            >>>
            >>> # Collect metrics
            >>> metrics = results.collect_metrics()
        """
        # Prepare work items
        work_items = [(wf_id, wf, data, group_col) for wf_id, wf in self.workflows.items()]

        # Validate and resolve n_jobs with warnings (suppress if requested)
        if suppress_warnings:
            with suppress_all_warnings():
                effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=False)
        else:
            effective_n_jobs = validate_n_jobs(
                n_jobs, len(work_items), verbose=verbose and not show_progress
            )

        # Windows compatibility check
        if effective_n_jobs > 1:
            check_windows_compatibility(
                verbose=verbose and not show_progress and n_jobs is not None
            )

        # Only show parallel info message if not using progress bar
        if verbose and not show_progress:
            info = format_parallel_info(effective_n_jobs, len(work_items), "workflows")
            print(f"Fitting globally: {info}...")

        # Define worker function
        def fit_single_global(args):
            wf_id, wf, data_arg, group_col_arg = args
            if suppress_warnings:
                with suppress_all_warnings():
                    return self._fit_single_global_impl(wf_id, wf, data_arg, group_col_arg)
            else:
                return self._fit_single_global_impl(wf_id, wf, data_arg, group_col_arg)

        # Execute with parallel_map
        results = parallel_map(
            fit_single_global,
            work_items,
            n_jobs=effective_n_jobs,
            verbose=verbose and not show_progress,
            show_progress=show_progress,
            desc="Fitting global workflows",
        )

        # Process results
        all_results = []
        errors = []
        errors_by_id: Dict[str, str] = {}

        for result_dict, error_msg in results:
            all_results.append(result_dict)
            if error_msg:
                errors.append(error_msg)
                errors_by_id[result_dict["wflow_id"]] = error_msg

        # Print errors (unless suppressed)
        if not suppress_warnings:
            for error in errors:
                print(f"  Warning: {error}")

        if verbose and not show_progress:
            successful = len([r for r in all_results if r.get("fit") is not None])
            print(f"Global fitting complete: {successful}/{len(all_results)} workflows successful")

        return WorkflowSetResults(
            results=all_results, workflow_set=self, metrics=None, errors=errors_by_id
        )

    def _fit_single_global_impl(self, wf_id, wf, data_arg, group_col_arg):
        """Internal implementation for fitting a single global workflow."""
        try:
            # Fit global workflow
            global_fit = wf.fit_global(data_arg, group_col=group_col_arg)

            # Extract outputs
            outputs, coefs, stats = global_fit.extract_outputs()

            result = {
                "wflow_id": wf_id,
                "fit": global_fit,
                "metrics": stats,
                "outputs": outputs,
                "coefs": coefs,
            }
            return result, None

        except Exception as e:
            result = {
                "wflow_id": wf_id,
                "fit": None,
                "metrics": None,
                "outputs": None,
                "coefs": None,
                "error": str(e),
            }
            return result, f"Error fitting {wf_id}: {e}"

    def _prep_recipe_for_workflow(
        self, wf_id: str, wf: Any, train_data: pd.DataFrame, fold_context: Any = None
    ) -> Any:
        """Prep ``wf``'s recipe on ``train_data``; ``None`` if it has no Recipe.

        Mirrors the prep that ``Workflow.fit()`` would do, with the supervised /
        predictors-only split of ``Workflow.fit_nested()``, and stamps
        ``fold_context`` so fold-aware steps see their CV position.
        """
        try:
            from py_recipes import Recipe
        except ImportError:
            return None  # py_recipes not available

        if not (hasattr(wf, "preprocessor") and isinstance(wf.preprocessor, Recipe)):
            return None

        # H-W1: mirror Workflow.fit_nested() lines 927-936 —
        # supervised recipes (StepTargetEncode, StepBoruta, StepVip,
        # StepSelectCorr, ...) need the outcome column during prep;
        # everything else should prep on predictors-only so the
        # feature space matches what the downstream fit() builds.
        recipe_obj = wf.preprocessor
        try:
            needs_outcome = wf._recipe_requires_outcome(recipe_obj)
        except Exception as exc:
            # WS-1 fix (ultra review 2026-06-10): if the
            # supervised check itself errors, default to True —
            # the SAFE direction. Defaulting to False silently
            # prepped supervised recipes predictors-only, so
            # supervised steps (target encoding, PLS, Boruta,
            # ...) ran as zero-signal no-ops. Worst case of
            # True: the outcome column is present during prep.
            warnings.warn(
                f"Could not determine whether the recipe for "
                f"workflow '{wf_id}' requires the outcome "
                f"({type(exc).__name__}: {exc}). Assuming it "
                f"does and keeping the outcome column during "
                f"prep.",
                UserWarning,
            )
            needs_outcome = True

        if needs_outcome:
            return recipe_obj.prep(train_data, fold_context=fold_context)

        # Drop the outcome column if it can be detected
        outcome_col = None
        try:
            outcome_col = wf._get_outcome_from_recipe(recipe_obj)
        except Exception:
            outcome_col = None
        if outcome_col is None:
            try:
                outcome_col = wf._detect_outcome(train_data)
            except Exception:
                outcome_col = None
        if outcome_col is not None and outcome_col in train_data.columns:
            predictors = train_data.drop(columns=[outcome_col])
        else:
            predictors = train_data
        return recipe_obj.prep(predictors, fold_context=fold_context)

    def _pre_prep_recipes_per_fold(
        self, resamples: Dict[str, Any], group_col: str, verbose: bool = False
    ) -> Dict[str, Dict[str, List[Any]]]:
        """
        Pre-prep each recipe once per (group, fold) on that fold's own training rows.

        Used by ``fit_nested_resamples(flatten_folds=True, pre_prep_recipes=True)``.
        Each fold's recipe is fitted only on that fold's training data and carries
        a ``FoldContext(fold_index, n_folds)``, so no later-fold information leaks
        into earlier folds (the legacy last-fold sharing did, for expanding windows).

        Returns:
            Dict mapping group_name -> {wflow_id -> [PreparedRecipe per fold]}
        """
        from py_recipes.fold_context import FoldContext

        prepped: Dict[str, Dict[str, List[Any]]] = {}
        for group_name, cv_splits in resamples.items():
            n_folds = len(cv_splits)
            if n_folds == 0:
                continue
            prepped[group_name] = {}
            for wf_id, wf in self.workflows.items():
                per_fold: List[Any] = []
                for fold_idx, split in enumerate(cv_splits):
                    train_data = split.training().drop(columns=[group_col], errors="ignore")
                    # Prep a deep copy per fold: steps whose prep() stores state on
                    # themselves and returns self would otherwise be shared, so
                    # every cached fold would hold the last fold's fit.
                    fold_wf = dataclasses.replace(wf, preprocessor=copy.deepcopy(wf.preprocessor))
                    prepared = self._prep_recipe_for_workflow(
                        wf_id,
                        fold_wf,
                        train_data,
                        fold_context=FoldContext(fold_index=fold_idx, n_folds=n_folds),
                    )
                    if prepared is None:
                        per_fold = []
                        break
                    per_fold.append(prepared)
                if per_fold:
                    prepped[group_name][wf_id] = per_fold
                    if verbose:
                        print(
                            f"  Pre-prepped {n_folds} per-fold recipes for '{wf_id}' "
                            f"on group '{group_name}'"
                        )
        return prepped

    def _pre_prep_recipes_for_groups(
        self, resamples: Dict[str, Any], group_col: str, verbose: bool = False
    ) -> Dict[str, Dict[str, Any]]:
        """
        Pre-prep recipes once per group on the LAST fold's training data.

        Legacy single-recipe-per-group helper. Sharing the last fold's recipe with
        every fold leaks later information into earlier folds on expanding windows,
        so ``fit_nested_resamples`` no longer uses it (see
        ``_pre_prep_recipes_per_fold``); it is kept for direct callers.

        Args:
            resamples: Dict mapping group names to CV split objects
            group_col: Name of the column identifying groups
            verbose: If True, print progress

        Returns:
            Dict mapping group_name -> {wflow_id -> PreparedRecipe}
        """
        from py_recipes.fold_context import FoldContext

        prepped_recipes: Dict[str, Dict[str, Any]] = {}

        for group_name, cv_splits in resamples.items():
            if len(cv_splits) == 0:
                continue

            last_split = cv_splits[-1]
            train_data = last_split.training().drop(columns=[group_col], errors="ignore")
            fold_ctx = FoldContext(fold_index=len(cv_splits) - 1, n_folds=len(cv_splits))

            prepped_recipes[group_name] = {}
            for wf_id, wf in self.workflows.items():
                prepared = self._prep_recipe_for_workflow(
                    wf_id, wf, train_data, fold_context=fold_ctx
                )
                if prepared is not None:
                    prepped_recipes[group_name][wf_id] = prepared
                    if verbose:
                        print(f"  Pre-prepped recipe for '{wf_id}' on group '{group_name}'")

        return prepped_recipes

    def _fit_single_fold_for_group(
        self,
        wf_id: str,
        wf: Any,
        group_name: str,
        fold_idx: int,
        train_data: pd.DataFrame,
        test_data: pd.DataFrame,
        metrics: Any,
        prepared_recipe: Any = None,
        n_folds: Optional[int] = None,
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Fit single fold for a workflow on a group (flattened parallelism).

        This helper is used when flatten_folds=True to parallelize at the
        (workflow × group × fold) level instead of (workflow × group).

        Args:
            wf_id: Workflow ID
            wf: Workflow object
            group_name: Group name
            fold_idx: Fold index (0-based)
            train_data: Training data for this fold (group col already removed)
            test_data: Test data for this fold (group col already removed)
            metrics: Metric set callable for evaluation (``metric_set(...)``)
            prepared_recipe: Optional pre-prepped recipe (pre_prep_recipes opt)
            n_folds: Total number of folds for this (workflow, group). Threaded
                into the FoldContext so fold-aware recipe steps can adapt to
                fold position on the flatten_folds path.

        Returns:
            Tuple of (result_dict, error_msg)
        """
        try:
            # Build a FoldContext so fold-aware recipe steps see the fold
            # position on the flatten_folds path (the non-flatten path threads
            # this via py_tune; without it those steps would see ``None``).
            from py_recipes.fold_context import FoldContext

            fold_ctx = FoldContext(
                fold_index=fold_idx,
                n_folds=n_folds if n_folds is not None else 1,
            )

            # Fit workflow on training data
            # Pass prepared_recipe if available (pre_prep_recipes optimization)
            wf_fit = wf.fit(train_data, _prepared_recipe=prepared_recipe, _fold_context=fold_ctx)

            # Predict on test data
            predictions = wf_fit.predict(test_data)

            # Get outcome column name from the workflow preprocessor.
            # Workflow.preprocessor is either a formula string or a Recipe object —
            # there is no separate `.formula` attribute on Workflow.
            outcome_col = None
            preprocessor = wf.preprocessor if hasattr(wf, "preprocessor") else None
            if isinstance(preprocessor, str) and "~" in preprocessor:
                outcome_col = preprocessor.split("~")[0].strip()
            elif preprocessor is not None:
                # Recipe — inspect its formula attribute
                try:
                    from py_recipes.recipe import Recipe

                    if isinstance(preprocessor, Recipe) and preprocessor.formula:
                        outcome_col = preprocessor.formula.split("~")[0].strip()
                except ImportError:
                    pass

            # Align truth to baked predictions using index-based alignment so
            # rows dropped anywhere (start, interior, arbitrary) are matched
            # correctly.  The old len(predictions)==len(actuals) guard silently
            # skipped metrics whenever any recipe step removed rows; the old
            # iloc[-len(baked):] tail-slice was wrong for interior drops (e.g.
            # step_outlier(strategy='remove')).
            #
            # ``fold_metrics`` is emitted in LONG format (one row per metric
            # with 'metric'/'value' columns) so the downstream
            # WorkflowSetNestedResamples.collect_metrics() — which groups on a
            # 'metric' column and aggregates 'value' — can read it. The previous
            # wide {metric_name: value} dict raised KeyError('metric').
            fold_metrics = pd.DataFrame(columns=["metric", "value"])
            if outcome_col and outcome_col in test_data.columns:
                predictions_series = (
                    predictions[".pred"]
                    if ".pred" in predictions.columns
                    else predictions.iloc[:, 0]
                )

                from py_recipes.recipe import PreparedRecipe

                if (
                    len(predictions) < len(test_data)
                    and hasattr(wf_fit, "pre")
                    and isinstance(wf_fit.pre, PreparedRecipe)
                ):
                    # Rows were dropped by recipe baking.  Re-bake the test
                    # predictors (without outcome) to recover the surviving index,
                    # then slice the corresponding truth values.
                    test_pred_only = test_data.drop(columns=[outcome_col], errors="ignore")
                    baked_test = wf_fit.pre.bake(test_pred_only)
                    actuals = align_truth_to_baked(test_data, baked_test, outcome_col)
                else:
                    actuals = test_data[outcome_col].reset_index(drop=True)

                # Reuse the shared metric helper (same one the non-flatten /
                # backtest paths use) so a default ``metric_set(...)`` works
                # (it is a single callable, not an iterable) and scale-free TS
                # metrics (mase/rmsse) get the fold's training-outcome series.
                actuals = pd.Series(np.asarray(actuals), name="truth")
                estimate = pd.Series(np.asarray(predictions_series), name="estimate")
                train_outcome = (
                    pd.Series(train_data[outcome_col].values, name="train")
                    if outcome_col in train_data.columns
                    else None
                )
                fold_metrics = _compute_metrics_with_train(
                    metrics, actuals, estimate, train_outcome
                )

            result = {
                "wflow_id": wf_id,
                "group": group_name,
                "fold_idx": fold_idx,
                "fold_metrics": fold_metrics,
                "n_train": len(train_data),
                "n_test": len(test_data),
            }

            return (result, None)

        except Exception as e:
            error_msg = (
                f"Workflow '{wf_id}', Group '{group_name}', Fold {fold_idx} failed: {str(e)}"
            )
            return (None, error_msg)

    def _fit_single_workflow_group_resamples(
        self, wf_id: str, wf: Any, group_name: str, cv_splits: Any, group_col: str, metrics: Any
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Fit single workflow on single group's CV splits.

        Helper function for parallel execution in fit_nested_resamples.

        Args:
            wf_id: Workflow ID
            wf: Workflow object
            group_name: Group name
            cv_splits: CV splits for this group
            group_col: Group column name
            metrics: Metric set

        Returns:
            Tuple of (result_dict, error_msg)
        """
        try:
            # Drop group column from CV splits to prevent it from being passed to models
            # This is critical for supervised feature selection steps
            from py_rsample import Split, RSplit

            cv_splits_no_group = []
            for rsplit in cv_splits:
                # Get original data and drop group column
                data_no_group = rsplit._split.data.drop(columns=[group_col])

                # Create new Split with modified data (same indices)
                new_split = Split(
                    data=data_no_group,
                    in_id=rsplit._split.in_id,
                    out_id=rsplit._split.out_id,
                    id=rsplit._split.id,
                )

                # Wrap in RSplit
                cv_splits_no_group.append(RSplit(new_split))

            # Evaluate workflow on this group's CV splits (without group column, n_jobs=1 to avoid nested parallelism)
            from py_tune import fit_resamples as tune_fit_resamples

            cv_results = tune_fit_resamples(
                wf, resamples=cv_splits_no_group, metrics=metrics, n_jobs=1
            )

            # Extract metrics (fold-level)
            fold_metrics = cv_results.collect_metrics()

            # Add metadata columns
            fold_metrics["wflow_id"] = wf_id
            fold_metrics["group"] = group_name

            # Add fold column if not present
            if "fold" not in fold_metrics.columns and "id" in fold_metrics.columns:
                fold_metrics["fold"] = fold_metrics["id"]

            result = {
                "wflow_id": wf_id,
                "group": group_name,
                "cv_results": cv_results,
                "fold_metrics": fold_metrics,
            }

            return (result, None)

        except Exception as e:
            error_msg = f"Workflow '{wf_id}', Group '{group_name}' failed: {str(e)}"
            return (None, error_msg)

    def nested_tune_per_group(
        self,
        data: pd.DataFrame,
        group_col: str,
        *,
        tuner_args: Optional[dict] = None,
        **kwargs: Any,
    ) -> "WorkflowSetNestedTuneResults":
        """Nested-tune every workflow separately on every series of a panel.

        Maps :func:`py_workflowsets.nested_tune_per_group` over the set's
        workflows in order. ``tuner_args`` is shared, or a dict keyed by
        ``wflow_id``; every other keyword (``outside``, ``outside_args``,
        ``inside``, ``inside_args``, ``tuner``, ``metrics``, ``select``,
        ``seed``, ``min_group_size``, ``n_jobs``, ...) is shared. Undersized
        groups are skipped with a warning; there is no pooled fallback.

        Returns:
            :class:`WorkflowSetNestedTuneResults`, whose readers add a leading
            ``wflow_id`` column to the per-group tables.
        """
        from .nested_tune import nested_tune_per_group_set

        return nested_tune_per_group_set(
            self.workflows, data, group_col, tuner_args=tuner_args, **kwargs
        )

    def nested_workflow_map(
        self,
        resamples: Any,
        fn: str = "nested_tune_grid",
        **kwargs: Any,
    ) -> "NestedResultsSet":
        """Run every workflow through one nested CV design (shared folds and seeds).

        Thin wrapper over :func:`py_workflowsets.nested_workflow_map`: tuned
        workflows go through ``fn`` (``"nested_tune_grid"`` by default),
        workflows with no ``tune()`` placeholder through
        ``nested_fit_resamples``. ``tuner_args`` is shared or keyed by
        ``wflow_id``; every other keyword (``metrics``, ``select``, ``seed``,
        ``n_jobs``, ``inner_n_jobs``, ``on_fold_error``, ``verbose``) is shared.

        Returns:
            :class:`NestedResultsSet`, whose readers lead with ``wflow_id``.
        """
        from .nested_workflow_map import nested_workflow_map

        return nested_workflow_map(self, resamples, fn, **kwargs)

    def fit_nested_resamples(
        self,
        resamples: Dict[str, Any],
        group_col: str,
        metrics: Optional[Any] = None,
        n_jobs: Optional[int] = None,
        flatten_folds: bool = False,
        pre_prep_recipes: bool = False,
        verbose: bool = False,
        show_progress: bool = False,
        suppress_warnings: bool = False,
    ) -> "WorkflowSetNestedResamples":
        """
        Fit all workflows per group using pre-defined CV splits.

        Evaluates all workflows on pre-created CV splits for each group.
        This provides robust per-group model evaluation with full control
        over CV strategy.

        Args:
            resamples: Dict mapping group names to CV split objects
                      Example: {'USA': cv_usa, 'Germany': cv_germany, ...}
            group_col: Name of the column identifying groups
            metrics: Metric set for evaluation
            n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                    -1 for all CPU cores, or positive integer for specific number of cores.
            flatten_folds: If True, parallelize across (workflow × group × fold) instead
                          of (workflow × group). This creates more parallel tasks for
                          better CPU utilization. Default False for backward compatibility.
            pre_prep_recipes: If True, prep each fold's recipe up front in the parent
                             process, each on that fold's own training rows with its
                             FoldContext (no sharing across folds, so no later-fold
                             leakage); workers then skip prep. Only affects workflows
                             with Recipe preprocessors.
                             Requires flatten_folds=True to take effect.
                             Default False for backward compatibility.
            verbose: If True, print detailed progress (workflow, group, fold)
            show_progress: If True, display a progress bar instead of verbose text.
                          Takes precedence over verbose when both are True.
            suppress_warnings: If True, suppress all warning messages (fitting errors
                             will still be captured but not printed).

        Returns:
            WorkflowSetNestedResamples with group-aware CV results

        Examples:
            >>> # Create CV splits per group
            >>> from py_rsample import time_series_cv
            >>>
            >>> cv_by_group = {}
            >>> for country in ['USA', 'Germany', 'Japan']:
            ...     country_data = data[data['country'] == country]
            ...     cv_by_group[country] = time_series_cv(
            ...         country_data,
            ...         date_column='date',
            ...         initial='4 years',
            ...         assess='1 year'
            ...     )
            >>>
            >>> # Evaluate all workflows on each group's CV splits (sequential)
            >>> results = wf_set.fit_nested_resamples(
            ...     resamples=cv_by_group,
            ...     group_col='country',
            ...     metrics=metric_set(rmse, mae),
            ...     verbose=True
            ... )
            >>>
            >>> # With progress bar and suppressed warnings
            >>> results = wf_set.fit_nested_resamples(
            ...     resamples=cv_by_group,
            ...     group_col='country',
            ...     metrics=metric_set(rmse, mae),
            ...     show_progress=True,
            ...     suppress_warnings=True
            ... )
            >>>
            >>> # Collect and analyze results
            >>> metrics_by_group = results.collect_metrics(by_group=True)
            >>> ranked = results.rank_results('rmse', by_group=False)
            >>> best = results.extract_best_workflow('rmse')
        """
        if metrics is None:
            from py_yardstick import metric_set, rmse, mae, r_squared

            metrics = metric_set(rmse, mae, r_squared)
        elif isinstance(metrics, (list, tuple)):
            # The flatten_folds path computes metrics via the shared
            # _compute_metrics_with_train helper, which expects a single
            # metric_set callable. Normalize a bare list/tuple of metric
            # functions so it works exactly like the default. (The non-flatten
            # path forwards the list straight to py_tune, which accepts both.)
            from py_yardstick import metric_set as _metric_set

            metrics = _metric_set(*metrics)

        groups = list(resamples.keys())
        use_verbose = verbose and not show_progress

        # Choose parallelization strategy
        if flatten_folds and n_jobs != 1:
            # FLATTENED PARALLELISM: Parallelize across (workflow × group × fold)
            # This creates more parallel tasks for better CPU utilization

            # Pre-prep recipes if requested (optimization)
            prepped_recipes: Dict[str, Dict[str, List[Any]]] = {}
            if pre_prep_recipes:
                if use_verbose:
                    print("Pre-prepping recipes for all groups (per fold)...")
                prepped_recipes = self._pre_prep_recipes_per_fold(
                    resamples, group_col, verbose=use_verbose
                )

            # Build flattened work items
            work_items = []
            for wf_id, wf in self.workflows.items():
                for group_name, cv_splits in resamples.items():
                    # Per-fold pre-prepped recipes for this workflow+group (if available)
                    fold_recipes = prepped_recipes.get(group_name, {}).get(wf_id, None)

                    # Total folds for this (workflow, group) — threaded into the
                    # FoldContext so fold-aware steps can read their position.
                    n_folds_for_group = len(cv_splits)

                    for fold_idx, rsplit in enumerate(cv_splits):
                        prepared_recipe = fold_recipes[fold_idx] if fold_recipes else None
                        # Extract train/test data and remove group column
                        train_data = rsplit.training().drop(columns=[group_col], errors="ignore")
                        test_data = rsplit.testing().drop(columns=[group_col], errors="ignore")
                        work_items.append(
                            (
                                wf_id,
                                wf,
                                group_name,
                                fold_idx,
                                train_data,
                                test_data,
                                metrics,
                                prepared_recipe,
                                n_folds_for_group,
                            )
                        )

            # Validate n_jobs for flattened task count
            if suppress_warnings:
                with suppress_all_warnings():
                    effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=False)
            else:
                effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=use_verbose)

            if effective_n_jobs > 1:
                check_windows_compatibility(verbose=use_verbose and n_jobs is not None)

            # Worker function for flattened parallelism
            def fit_single_fold(args):
                (
                    wf_id,
                    wf,
                    group_name,
                    fold_idx,
                    train_data,
                    test_data,
                    metrics_arg,
                    prep_recipe,
                    n_folds_arg,
                ) = args
                if suppress_warnings:
                    with suppress_all_warnings():
                        return self._fit_single_fold_for_group(
                            wf_id,
                            wf,
                            group_name,
                            fold_idx,
                            train_data,
                            test_data,
                            metrics_arg,
                            prep_recipe,
                            n_folds_arg,
                        )
                else:
                    return self._fit_single_fold_for_group(
                        wf_id,
                        wf,
                        group_name,
                        fold_idx,
                        train_data,
                        test_data,
                        metrics_arg,
                        prep_recipe,
                        n_folds_arg,
                    )

            if use_verbose:
                n_workflows = len(self.workflows)
                n_groups = len(groups)
                n_folds = (
                    len(work_items) // (n_workflows * n_groups) if n_workflows * n_groups > 0 else 0
                )
                info = format_parallel_info(effective_n_jobs, len(work_items), "fold tasks")
                print(
                    f"{info} (flattened: {n_workflows} workflows × {n_groups} groups × {n_folds} folds)..."
                )

            # Execute flattened parallel tasks
            fold_results = parallel_map(
                fit_single_fold,
                work_items,
                n_jobs=effective_n_jobs,
                verbose=use_verbose,
                show_progress=show_progress,
                desc="Fitting folds",
            )

            # Aggregate fold results back into (workflow × group) structure
            all_cv_results = []
            errors = []

            # Group results by (wflow_id, group)
            from collections import defaultdict

            grouped_results = defaultdict(list)
            for result_dict, error_msg in fold_results:
                if error_msg:
                    errors.append(error_msg)
                elif result_dict:
                    key = (result_dict["wflow_id"], result_dict["group"])
                    grouped_results[key].append(result_dict)

            # Convert grouped results to expected format.
            # Each fold's "fold_metrics" is a LONG-format DataFrame
            # ('metric'/'value' rows). Stamp the fold index on each and concat
            # so the result is the long format collect_metrics() groups on.
            for (wf_id, group_name), fold_list in grouped_results.items():
                per_fold_frames = []
                for fold_result in sorted(fold_list, key=lambda x: x["fold_idx"]):
                    fm = fold_result["fold_metrics"]
                    if fm is None or len(fm) == 0:
                        continue
                    fm = fm.copy()
                    fm["fold"] = fold_result["fold_idx"]
                    per_fold_frames.append(fm)

                if per_fold_frames:
                    fold_metrics_df = pd.concat(per_fold_frames, ignore_index=True)
                else:
                    fold_metrics_df = pd.DataFrame(columns=["metric", "value", "fold"])

                fold_metrics_df["wflow_id"] = wf_id
                fold_metrics_df["group"] = group_name

                all_cv_results.append(
                    {
                        "wflow_id": wf_id,
                        "group": group_name,
                        "cv_results": None,  # Not available in flattened mode
                        "fold_metrics": fold_metrics_df,
                    }
                )

        else:
            # STANDARD PARALLELISM: Parallelize across (workflow × group)
            # Each task processes all CV folds sequentially

            # Note: pre_prep_recipes only works with flatten_folds=True
            if pre_prep_recipes and use_verbose:
                print("Note: pre_prep_recipes optimization only applies when flatten_folds=True")

            # Prepare work items (flatten workflows × groups)
            work_items = [
                (wf_id, wf, group_name, cv_splits, group_col, metrics)
                for wf_id, wf in self.workflows.items()
                for group_name, cv_splits in resamples.items()
            ]

            # Validate and resolve n_jobs with warnings
            if suppress_warnings:
                with suppress_all_warnings():
                    effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=False)
            else:
                effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=use_verbose)

            # Windows compatibility check
            if effective_n_jobs > 1:
                check_windows_compatibility(verbose=use_verbose and n_jobs is not None)

            # Define worker function for parallel_map
            def fit_workflow_group(args):
                wf_id, wf, group_name, cv_splits_arg, group_col_arg, metrics_arg = args
                if suppress_warnings:
                    with suppress_all_warnings():
                        return self._fit_single_workflow_group_resamples(
                            wf_id, wf, group_name, cv_splits_arg, group_col_arg, metrics_arg
                        )
                else:
                    return self._fit_single_workflow_group_resamples(
                        wf_id, wf, group_name, cv_splits_arg, group_col_arg, metrics_arg
                    )

            if use_verbose:
                total_folds = sum(len(cv_splits) for cv_splits in resamples.values())
                info = format_parallel_info(
                    effective_n_jobs, len(work_items), "workflow-group combinations"
                )
                print(f"{info} with CV...")
                print(f"Total evaluations: {len(work_items)} (workflows × groups)")

            # Execute with parallel_map (handles both sequential and parallel)
            results = parallel_map(
                fit_workflow_group,
                work_items,
                n_jobs=effective_n_jobs,
                verbose=use_verbose,
                show_progress=show_progress,
                desc="Fitting workflow-groups",
            )

            # Process results
            all_cv_results = []
            errors = []

            for result_dict, error_msg in results:
                if error_msg:
                    errors.append(error_msg)
                else:
                    all_cv_results.append(result_dict)

        # Print errors (unless suppressed)
        if not suppress_warnings:
            for error in errors:
                print(f"Warning: {error}")

        if (use_verbose or n_jobs != 1) and not show_progress:
            print(
                f"\n✓ CV evaluation complete: {len(all_cv_results)}/{len(self.workflows) * len(groups)} successful"
            )

        return WorkflowSetNestedResamples(
            results=all_cv_results, workflow_set=self, group_col=group_col, metrics=metrics
        )

    def _fit_single_workflow_group_global(
        self,
        wf_id: str,
        wf,
        group_name: str,
        cv_splits,
        data: pd.DataFrame,
        group_col: str,
        metrics,
    ):
        """
        Fit single global workflow on single group's CV splits.

        Helper function for parallel execution in fit_global_resamples().

        Args:
            wf_id: Workflow ID
            wf: Workflow object
            group_name: Name of the group
            cv_splits: CV split object for this group (created on full dataset)
            data: Full training data (all groups)
            group_col: Column name identifying groups
            metrics: Metric set for evaluation

        Returns:
            Tuple of (result_dict, error_msg)
        """
        try:
            # Sort data by date to match the order used when creating cv_splits.
            # time_series_global_cv() sorts the full dataset before creating splits,
            # so the positional indices in cv_splits reference the sorted order.
            # Resamples assembled by global_resamples_from_group_splits carry the
            # exact panel their indices refer to.
            sorted_data = getattr(cv_splits, "panel_data", None)
            if sorted_data is None:
                sorted_data = data.sort_values(cv_splits.date_column).reset_index(drop=True)

            # For each fold, fit global model and evaluate per-group
            fold_results = []
            for fold_num, split in enumerate(cv_splits.splits):
                # Extract train/test indices from RSplit object.
                # These are positional indices into the FULL sorted dataset.
                train_idx = split._split.in_id
                test_idx = split._split.out_id

                # Global training fold: use ALL groups (global model trains on all groups)
                fold_train = sorted_data.iloc[train_idx].copy()

                # Test fold: apply indices to full data, then filter to this group
                fold_test_full = sorted_data.iloc[test_idx].copy()
                fold_test = fold_test_full[fold_test_full[group_col] == group_name].copy()

                # Skip if no test data for this group in this fold
                if len(fold_test) == 0:
                    continue

                # Fit global workflow on training fold (all groups)
                # Thread the CV position so fold-aware recipe steps adapt per fold
                from py_recipes.fold_context import FoldContext

                fold_ctx = FoldContext(fold_index=fold_num, n_folds=len(cv_splits.splits))
                fold_fit = wf.fit_global(fold_train, group_col=group_col, _fold_context=fold_ctx)

                # Predict on group-filtered test fold
                predictions = fold_fit.predict(fold_test)

                # Calculate metrics using the threaded metric set (the user's
                # requested metrics), falling back to the default rmse/mae/r_squared
                # only when no metrics were supplied.
                outcome_col = fold_fit.extract_formula().split("~")[0].strip()
                truth = fold_test[outcome_col]
                # Train-requiring metrics (mase, rmsse) scale by this group's own
                # training series; without it metric_set skips them.
                group_train = fold_train.loc[fold_train[group_col] == group_name, outcome_col]

                eval_metrics = metrics
                if eval_metrics is None:
                    from py_yardstick import metric_set, rmse, mae, r_squared

                    eval_metrics = metric_set(rmse, mae, r_squared)

                # A metric_set callable returns a long-format frame with one row
                # per configured metric (columns: "metric", "value").
                result_df = eval_metrics(truth, predictions[".pred"], train=group_train)
                for _, metric_row in result_df.iterrows():
                    fold_results.append(
                        {
                            "wflow_id": wf_id,
                            "group": group_name,
                            "fold": fold_num + 1,
                            "metric": metric_row["metric"],
                            "value": metric_row["value"],
                        }
                    )

            fold_metrics_df = pd.DataFrame(fold_results)

            result = {
                "wflow_id": wf_id,
                "group": group_name,
                "cv_results": None,  # Not using standard fit_resamples
                "fold_metrics": fold_metrics_df,
            }

            return (result, None)

        except Exception as e:
            error_msg = f"Workflow '{wf_id}', Group '{group_name}' failed: {str(e)}"
            return (None, error_msg)

    def fit_global_resamples(
        self,
        data: pd.DataFrame,
        resamples: Dict[str, Any],
        group_col: str,
        metrics: Optional[Any] = None,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        show_progress: bool = False,
        suppress_warnings: bool = False,
    ) -> "WorkflowSetNestedResamples":
        """
        Fit all workflows globally (with group as feature) using pre-defined per-group CV.

        Evaluates global models (with group as a feature) on pre-created CV splits
        for each group. This shows how a global model performs per-group.

        Args:
            data: Full training data with group column
            resamples: Dict mapping group names to CV split objects
                      Example: {'USA': cv_usa, 'Germany': cv_germany, ...}
            group_col: Column name identifying groups
            metrics: Metric set for evaluation
            n_jobs: Number of parallel jobs. None or 1 for sequential,
                   -1 for all cores, or positive integer for specific cores.
            verbose: If True, display detailed progress messages
            show_progress: If True, display a progress bar instead of verbose text.
                          Takes precedence over verbose when both are True.
            suppress_warnings: If True, suppress all warning messages (fitting errors
                             will still be captured but not printed).

        Returns:
            WorkflowSetNestedResamples with per-group CV results for global models

        Examples:
            >>> # Create CV splits per group
            >>> from py_rsample import time_series_cv
            >>>
            >>> cv_by_group = {}
            >>> for country in ['USA', 'Germany', 'Japan']:
            ...     country_data = data[data['country'] == country]
            ...     cv_by_group[country] = time_series_cv(
            ...         country_data,
            ...         date_column='date',
            ...         initial='4 years',
            ...         assess='1 year'
            ...     )
            >>>
            >>> # Evaluate global workflows per-group (sequential)
            >>> results = wf_set.fit_global_resamples(
            ...     data=data,
            ...     resamples=cv_by_group,
            ...     group_col='country',
            ...     metrics=metric_set(rmse, mae)
            ... )
            >>>
            >>> # With progress bar and suppressed warnings
            >>> results = wf_set.fit_global_resamples(
            ...     data=data,
            ...     resamples=cv_by_group,
            ...     group_col='country',
            ...     metrics=metric_set(rmse, mae),
            ...     show_progress=True,
            ...     suppress_warnings=True
            ... )
            >>>
            >>> # Compare performance across groups
            >>> metrics_by_group = results.collect_metrics(by_group=True)
        """
        if metrics is None:
            from py_yardstick import metric_set, rmse, mae, r_squared

            metrics = metric_set(rmse, mae, r_squared)

        groups = list(resamples.keys())
        use_verbose = verbose and not show_progress

        # Prepare work items: workflows × groups
        work_items = [
            (wf_id, wf, group_name, resamples[group_name], data, group_col, metrics)
            for wf_id, wf in self.workflows.items()
            for group_name in groups
        ]

        # Validate and resolve n_jobs with warnings (suppress if requested)
        if suppress_warnings:
            with suppress_all_warnings():
                effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=False)
        else:
            effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=use_verbose)

        # Windows compatibility check
        if effective_n_jobs > 1:
            check_windows_compatibility(verbose=use_verbose and n_jobs is not None)

        # Sequential or parallel execution
        # Define worker function for parallel_map
        def fit_global_workflow_group(args):
            wf_id, wf, group_name, cv_splits_arg, data_item, group_col_item, metrics_item = args
            if suppress_warnings:
                with suppress_all_warnings():
                    return self._fit_single_workflow_group_global(
                        wf_id,
                        wf,
                        group_name,
                        cv_splits_arg,
                        data_item,
                        group_col_item,
                        metrics_item,
                    )
            else:
                return self._fit_single_workflow_group_global(
                    wf_id, wf, group_name, cv_splits_arg, data_item, group_col_item, metrics_item
                )

        if use_verbose:
            info = format_parallel_info(
                effective_n_jobs, len(work_items), "global workflow evaluations"
            )
            print(f"{info} with per-group CV across {len(groups)} groups...")
            print(f"Total evaluations: {len(work_items)} (workflows × groups)")
            print()

        # Execute with parallel_map (handles both sequential and parallel)
        results = parallel_map(
            fit_global_workflow_group,
            work_items,
            n_jobs=effective_n_jobs,
            verbose=use_verbose,
            show_progress=show_progress,
            desc="Fitting global workflows",
        )

        # Process results
        all_cv_results = []
        errors = []

        for result, error_msg in results:
            if error_msg:
                errors.append(error_msg)
            else:
                all_cv_results.append(result)

        # Print errors if any (unless suppressed)
        if not suppress_warnings:
            for error in errors:
                print(f"⚠ Warning: {error}")

        if use_verbose:
            print(f"\n✓ Global CV evaluation complete: {len(all_cv_results)} successful")

        return WorkflowSetNestedResamples(
            results=all_cv_results, workflow_set=self, group_col=group_col, metrics=metrics
        )

    def compare_conformal(
        self,
        data: pd.DataFrame,
        alpha: Union[float, list] = 0.05,
        method: str = "auto",
        n_jobs: Optional[int] = None,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """
        Fit all workflows and compare conformal prediction intervals.

        Useful for understanding which preprocessing strategy or model
        provides tighter or better-calibrated prediction intervals.

        Args:
            data: Data to fit workflows on and get conformal predictions for
            alpha: Confidence level (0.05 for 95% CI) or list of levels
            method: Conformal method ('auto', 'split', 'cv+', 'jackknife+', 'enbpi')
            n_jobs: Number of parallel jobs. None or 1 for sequential execution,
                    -1 for all CPU cores, or positive integer for specific number of cores.
            verbose: If True, display progress messages

        Returns:
            DataFrame comparing conformal intervals across workflows with columns:
            - wflow_id: Workflow identifier
            - model: Model type
            - preprocessor: Preprocessor type
            - conf_method: Conformal method used
            - avg_interval_width: Average width of prediction intervals
            - median_interval_width: Median width of prediction intervals
            - coverage: Empirical coverage (if actuals available)
            - n_predictions: Number of predictions

        Examples:
            >>> # Create multiple workflows
            >>> wf_set = WorkflowSet.from_cross(
            ...     preproc=["y ~ x1", "y ~ x1 + x2", "y ~ x1 + x2 + I(x1*x2)"],
            ...     models=[linear_reg(), linear_reg(penalty=0.1)]
            ... )
            >>>
            >>> # Compare conformal intervals
            >>> comparison = wf_set.compare_conformal(train_data, alpha=0.05)
            >>> print(comparison.sort_values('avg_interval_width'))
            >>>
            >>> # Find workflow with tightest intervals
            >>> best_wf_id = comparison.loc[comparison['avg_interval_width'].idxmin(), 'wflow_id']
        """
        # C10: `compare_conformal` fits each workflow on `data` and then calls
        # `conformal_predict(data, ...)` against that same frame. Split-conformal
        # coverage requires a held-out calibration set; using training rows
        # produces artificially narrow intervals and inflated coverage. Emit a
        # UserWarning so callers know the reported coverage is in-sample.
        warnings.warn(
            "compare_conformal() fits and calibrates on the same data. "
            "Coverage and interval widths reflect in-sample performance only. "
            "Pass separate calibration_data for valid out-of-sample estimates.",
            UserWarning,
            stacklevel=2,
        )

        # Prepare work items
        work_items = [
            (wf_id, wf, data, alpha, method, self.info) for wf_id, wf in self.workflows.items()
        ]

        # Validate and resolve n_jobs
        effective_n_jobs = validate_n_jobs(n_jobs, len(work_items), verbose=verbose)

        if verbose:
            info = format_parallel_info(effective_n_jobs, len(work_items), "workflows")
            print(f"Comparing conformal intervals: {info}...")

        # Define worker function
        def compare_single_conformal(args):
            wf_id, wf, data_arg, alpha_arg, method_arg, info_df = args
            try:
                # Fit workflow
                fit = wf.fit(data_arg)

                # Get conformal predictions
                conformal_preds = fit.conformal_predict(
                    data_arg, alpha=alpha_arg, method=method_arg
                )

                # Determine column names based on alpha
                if isinstance(alpha_arg, list):
                    # Multiple alphas - compute stats for all alpha values
                    alpha_results = []
                    for alpha_val in alpha_arg:
                        conf_level = int((1 - alpha_val) * 100)
                        lower_col = f".pred_lower_{conf_level}"
                        upper_col = f".pred_upper_{conf_level}"

                        if (
                            lower_col in conformal_preds.columns
                            and upper_col in conformal_preds.columns
                        ):
                            interval_widths = (
                                conformal_preds[upper_col] - conformal_preds[lower_col]
                            )
                            alpha_results.append(
                                {
                                    "alpha": alpha_val,
                                    "conf_level": conf_level,
                                    "avg_interval_width": interval_widths.mean(),
                                    "median_interval_width": interval_widths.median(),
                                    "lower_col": lower_col,
                                    "upper_col": upper_col,
                                }
                            )
                else:
                    # Single alpha
                    lower_col = ".pred_lower"
                    upper_col = ".pred_upper"
                    alpha_results = [
                        {
                            "alpha": alpha_arg,
                            "conf_level": int((1 - alpha_arg) * 100),
                            "avg_interval_width": (
                                conformal_preds[upper_col] - conformal_preds[lower_col]
                            ).mean(),
                            "median_interval_width": (
                                conformal_preds[upper_col] - conformal_preds[lower_col]
                            ).median(),
                            "lower_col": lower_col,
                            "upper_col": upper_col,
                        }
                    ]

                conf_method_used = conformal_preds[".conf_method"].iloc[0]

                # Get workflow info
                wf_info = info_df[info_df["wflow_id"] == wf_id].iloc[0]

                # Build result rows (one per alpha value)
                results = []
                for ar in alpha_results:
                    # Try to calculate coverage if actuals available
                    coverage = np.nan
                    try:
                        formula = fit.extract_formula()
                        outcome_col = formula.split("~")[0].strip()

                        if outcome_col in data_arg.columns:
                            actuals = data_arg[outcome_col].values
                            in_interval = (actuals >= conformal_preds[ar["lower_col"]].values) & (
                                actuals <= conformal_preds[ar["upper_col"]].values
                            )
                            coverage = in_interval.mean()
                    except (ValueError, KeyError, IndexError, AttributeError):
                        pass

                    result = {
                        "wflow_id": wf_id,
                        "model": wf_info["model"],
                        "preprocessor": wf_info["preprocessor"],
                        "conf_method": conf_method_used,
                        "avg_interval_width": ar["avg_interval_width"],
                        "median_interval_width": ar["median_interval_width"],
                        "coverage": coverage,
                        "n_predictions": len(conformal_preds),
                    }
                    if isinstance(alpha_arg, list):
                        result["alpha"] = ar["alpha"]
                        result["conf_level"] = ar["conf_level"]
                    results.append(result)

                return results, None

            except Exception as e:
                wf_info = info_df[info_df["wflow_id"] == wf_id].iloc[0]
                failed_result = {
                    "wflow_id": wf_id,
                    "model": wf_info["model"],
                    "preprocessor": wf_info["preprocessor"],
                    "conf_method": "failed",
                    "avg_interval_width": np.nan,
                    "median_interval_width": np.nan,
                    "coverage": np.nan,
                    "n_predictions": 0,
                }
                if isinstance(alpha_arg, list):
                    failed_result["alpha"] = np.nan
                    failed_result["conf_level"] = np.nan
                return [failed_result], f"Error with {wf_id}: {e}"

        # Execute with parallel_map
        results = parallel_map(
            compare_single_conformal,
            work_items,
            n_jobs=effective_n_jobs,
            verbose=verbose,
            desc="Comparing conformal intervals",
        )

        # Collect results
        comparison_results = []
        for result_list, error_msg in results:
            if error_msg and verbose:
                print(f"  Warning: {error_msg}")
            comparison_results.extend(result_list)

        comparison_df = pd.DataFrame(comparison_results)

        # Sort by average interval width (tighter is better)
        comparison_df = comparison_df.sort_values("avg_interval_width")

        if verbose:
            print(f"Conformal comparison complete: {len(comparison_df)} results")

        return comparison_df
