"""Single owner for nested (per-group) fitting.

``ModelSpec.fit_nested``, ``Workflow.fit_nested``, and ``WorkflowSet.fit_nested``
delegate here. ModelSpec reaches this module through ``importlib`` so layer 2
does not statically import layer 4.

Defaults live on the public methods and are repeated here:
``per_group_prep=True``, ``allow_pooled_fallback=False``, ``min_group_size=30``.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any, Optional

import pandas as pd

from py_parsnip.model_spec import ModelSpec, NestedModelFit


def fit_nested(owner: Any, data: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
    """Fit one model per group. The only ``fit_nested`` implementation."""
    if isinstance(owner, ModelSpec):
        return _fit_model_spec(owner, data, *args, **kwargs)

    workflow_mod = importlib.import_module("py_workflows.workflow")
    if isinstance(owner, workflow_mod.Workflow):
        return _fit_workflow(owner, data, *args, **kwargs)

    workflowset_mod = importlib.import_module("py_workflowsets.workflowset")
    if isinstance(owner, workflowset_mod.WorkflowSet):
        return _fit_workflow_set(owner, data, *args, **kwargs)

    raise TypeError(
        "fit_nested owner must be a ModelSpec, Workflow, or WorkflowSet; "
        f"got {type(owner).__name__}"
    )


def _fit_model_spec(
    self,
    data: pd.DataFrame,
    formula: str,
    group_col: str,
    original_training_data: Optional[pd.DataFrame] = None,
    date_col: Optional[str] = None,
) -> NestedModelFit:
    """ModelSpec.fit_nested body.

    ``stacklevel`` is 4 so the warning still points at the caller: the public
    method and ``fit_nested`` sit between that caller and ``warnings.warn``.
    """

    # Validate group column exists
    if group_col not in data.columns:
        raise ValueError(f"Group column '{group_col}' not found in data")

    # Get unique groups
    groups = data[group_col].unique()

    # Warn if only one group
    if len(groups) == 1:
        warnings.warn(
            f"Only one group found in '{group_col}'. Consider using fit() instead of fit_nested().",
            UserWarning,
            stacklevel=4,
        )

    # Fit separate model for each group
    group_fits = {}
    group_train_data = {}  # Store original training data per group

    for group in groups:
        group_data = data[data[group_col] == group].copy()

        # Store original group training data (before dropping group column)
        # This preserves date column for later extraction
        group_train_data[group] = group_data.copy()

        # For recursive models, set date as index if needed
        is_recursive = self.model_type == "recursive_reg"
        if (
            is_recursive
            and "date" in group_data.columns
            and not isinstance(group_data.index, pd.DatetimeIndex)
        ):
            # Set date as index before removing group column (recursive models need this)
            group_data = group_data.set_index("date")
            group_data = group_data.drop(columns=[group_col])
        else:
            # Remove group column before fitting (it's not a predictor)
            group_data = group_data.drop(columns=[group_col])

        # Fit this group's model
        group_fits[group] = self.fit(
            group_data,
            formula,
            original_training_data=original_training_data,
            date_col=date_col,
        )

    return NestedModelFit(
        spec=self,
        group_col=group_col,
        group_fits=group_fits,
        formula=formula,
        group_train_data=group_train_data,
    )


def _fit_workflow(
    self,
    data: pd.DataFrame,
    group_col: str,
    per_group_prep: bool = True,
    min_group_size: int = 30,
    n_jobs: Optional[int] = None,
    verbose: bool = False,
    allow_pooled_fallback: bool = False,
):
    """Workflow.fit_nested body.

    Names are read from ``py_workflows.workflow`` so tests that monkeypatch
    ``validate_n_jobs`` on that module still observe the call. ``stacklevel``
    is 4 so warnings still point at the caller (two delegate frames).
    """
    workflow_mod = importlib.import_module("py_workflows.workflow")
    Recipe = workflow_mod.Recipe
    validate_n_jobs = workflow_mod.validate_n_jobs
    check_windows_compatibility = workflow_mod.check_windows_compatibility
    format_parallel_info = workflow_mod.format_parallel_info
    parallel_map = workflow_mod.parallel_map
    NestedWorkflowFit = workflow_mod.NestedWorkflowFit
    pd = workflow_mod.pd
    warnings = workflow_mod.warnings
    undersized_group_messages = importlib.import_module(
        "py_workflows.workflow_spec"
    ).undersized_group_messages

    if self.spec is None:
        raise ValueError("Workflow must have a model specification")

    if (
        self.post is not None
        and self.post.calibrate is not None
        and not isinstance(self.preprocessor, str)
    ):
        raise ValueError(
            "fit_nested cannot calibrate a recipe workflow without refitting "
            "each group through Workflow.fit. Use a formula, or call "
            "Workflow.fit on each group with its own calibration split."
        )

    if group_col not in data.columns:
        raise ValueError(f"Group column '{group_col}' not found in data")

    # Get unique groups
    groups = data[group_col].unique()

    # For per-group prep, we need a recipe (not just formula)
    if per_group_prep and not isinstance(self.preprocessor, Recipe):
        warnings.warn(
            "per_group_prep=True requires a recipe preprocessor. "
            "Workflow uses formula-only preprocessing. "
            "Falling back to per_group_prep=False.",
            UserWarning,
        )
        per_group_prep = False

    # The pooled recipe is eager only when a group will actually bake
    # through it. Per-group prep (the default) fits each large group on
    # its own rows, so prepping the full panel first is wasted work.
    global_recipe = None
    outcome_col_global = None
    if per_group_prep or isinstance(self.preprocessor, Recipe):
        outcome_col_global = self._get_outcome_from_recipe(self.preprocessor)
        if outcome_col_global is None:
            outcome_col_global = self._detect_outcome(data)

    if self._nested_needs_eager_global_recipe(
        data,
        group_col,
        per_group_prep,
        min_group_size,
        allow_pooled_fallback,
    ):
        global_recipe = self._prep_nested_global_recipe(data, group_col, outcome_col_global)

    # Fit separate model for each group
    group_fits = {}
    group_recipes = {} if per_group_prep else None
    group_train_data = {}  # Store original training data per group (for date extraction)

    # One groupby pass instead of a full-frame mask per group.
    group_data_list = self._group_frames(data, group_col, groups)

    # Validate and resolve n_jobs with warnings.
    # Pass group_count so the per-group fan-out is capped at large group
    # counts (OOM guard) — see cap_workers_for_large_groups in parallel_utils.
    effective_n_jobs = validate_n_jobs(
        n_jobs, len(groups), verbose=verbose, group_count=len(groups)
    )

    # Check for formula-based workflows without a preprocessor
    if effective_n_jobs > 1 and self.preprocessor is None:
        # Formula-only workflows without a preprocessor may not be parallelizable
        if verbose or n_jobs is not None:
            warnings.warn(
                "Formula-based workflows without a preprocessor cannot be parallelized. "
                "Falling back to sequential execution. "
                "To enable parallel processing, use a recipe instead of a formula.",
                UserWarning,
            )
        effective_n_jobs = 1

    # Windows compatibility check
    if effective_n_jobs > 1:
        check_windows_compatibility(verbose=verbose and n_jobs is not None)

    # Skip, pooled-fallback and failure notices, kept on the result as data:
    # warnings raised in loky workers or captured from another thread are lost.
    notices = []

    # Every group under the threshold has no larger series to pool against.
    # Skipping them all raises "fitted 0 of N". Prep each group on its own
    # rows instead. Mixed panels (at least one group large enough) keep the
    # skip, so a short group is never baked through the other groups' recipe.
    if (
        per_group_prep
        and group_data_list
        and all(len(gdf) < min_group_size for _, gdf in group_data_list)
    ):
        smallest = min(len(gdf) for _, gdf in group_data_list)
        all_below_msg = (
            f"Every group is below min_group_size={min_group_size} "
            f"(smallest has {smallest} rows). Each group will be prepped "
            f"on its own rows. No pooled recipe is used, so other groups' "
            f"rows do not enter preprocessing."
        )
        warnings.warn(all_below_msg, UserWarning, stacklevel=4)
        notices.append(
            {"kind": "all_below_min_group_size", "group": None, "message": all_below_msg}
        )
        min_group_size = smallest

    # Define worker function for parallel_map
    def fit_group(args):
        group, group_data = args
        result = self._fit_single_group(
            group,
            group_data,
            group_col,
            per_group_prep,
            min_group_size,
            global_recipe,
            outcome_col_global,
            allow_pooled_fallback,
        )
        return (group, result)

    if verbose:
        info = format_parallel_info(effective_n_jobs, len(groups), "groups")
        print(f"{info}...")

    # Execute with parallel_map (handles both sequential and parallel)
    results = parallel_map(
        fit_group,
        group_data_list,
        n_jobs=effective_n_jobs,
        verbose=verbose,
        desc="Fitting group",
    )

    # Process results
    errors = []
    skipped = []
    deferred_groups = []

    group_sizes = {key: len(frame) for key, frame in group_data_list}
    skip_prefix = "__skip_undersized__:"

    def _record_group(group, group_fit, group_recipe, g_train_data, error_msg, allow_defer):
        if error_msg:
            if str(error_msg).startswith(skip_prefix):
                skipped.append(group)
                notices.append(
                    {
                        "kind": "skipped_undersized",
                        "group": group,
                        "message": str(error_msg)[len(skip_prefix) :],
                    }
                )
                return
            if allow_defer and str(error_msg).startswith("__deferred_global_prep__:"):
                deferred_groups.append(group)
                return
            errors.append(error_msg)
            notices.append(
                {
                    "kind": "group_failure",
                    "group": group,
                    "message": f"Group '{group}' failed to fit and was left out: {error_msg}",
                }
            )
            return
        n_rows = group_sizes.get(group)
        if per_group_prep and n_rows is not None and n_rows < min_group_size:
            notices.append(
                {
                    "kind": "pooled_fallback",
                    "group": group,
                    "message": undersized_group_messages(group, n_rows, min_group_size)[1],
                }
            )
        group_fits[group] = group_fit
        if per_group_prep and group_recipe is not None:
            group_recipes[group] = group_recipe
        if g_train_data is not None:
            group_train_data[group] = g_train_data

    for group, (group_fit, group_recipe, g_train_data, error_msg) in results:
        _record_group(group, group_fit, group_recipe, g_train_data, error_msg, True)

    if deferred_groups:
        if global_recipe is None:
            global_recipe = self._prep_nested_global_recipe(data, group_col, outcome_col_global)

        def _frame_for(group):
            for key, frame in group_data_list:
                if key == group:
                    return frame
                try:
                    if pd.isna(key) and pd.isna(group):
                        return frame
                except (TypeError, ValueError):
                    continue
            raise KeyError(group)

        for group in deferred_groups:
            group_fit, group_recipe, g_train_data, error_msg = self._fit_single_group(
                group,
                _frame_for(group),
                group_col,
                per_group_prep,
                min_group_size,
                global_recipe,
                outcome_col_global,
                allow_pooled_fallback,
            )
            _record_group(group, group_fit, group_recipe, g_train_data, error_msg, False)

    # Emit warnings for partial failures (skips already warned in _fit_single_group)
    for error in errors:
        warnings.warn(f"fit_nested() group failure: {error}", RuntimeWarning, stacklevel=4)
    if skipped and verbose:
        print(
            f"Skipped {len(skipped)} undersized group(s) "
            f"(allow_pooled_fallback=False): {skipped}"
        )

    # Check if any groups were successfully fitted
    if not group_fits:
        error_summary = f"\n\nAll {len(groups)} groups failed to fit. Errors:\n"
        for i, error in enumerate(errors[:10], 1):  # Show first 10 errors
            error_summary += f"  {i}. {error}\n"
        if len(errors) > 10:
            error_summary += f"  ... and {len(errors) - 10} more errors\n"

        raise RuntimeError(
            f"fit_nested() failed: No groups were successfully fitted out of {len(groups)} total groups.{error_summary}"
        )

    if verbose:
        print(f"✓ Nested fitting complete: {len(group_fits)} successful groups")

    # Skip the original loop code below (lines 820-1001)
    # Return early to avoid duplicate processing
    return NestedWorkflowFit(
        workflow=self,
        group_col=group_col,
        group_fits=group_fits,
        group_recipes=group_recipes,
        group_train_data=group_train_data,
        notices=notices,
    )


def _fit_workflow_set(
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
):
    """WorkflowSet.fit_nested body.

    Names are read from ``py_workflowsets.workflowset`` so tests that
    monkeypatch ``parallel_map`` on that module still observe the call.
    """
    workflowset_mod = importlib.import_module("py_workflowsets.workflowset")
    validate_n_jobs = workflowset_mod.validate_n_jobs
    check_windows_compatibility = workflowset_mod.check_windows_compatibility
    format_parallel_info = workflowset_mod.format_parallel_info
    parallel_map = workflowset_mod.parallel_map
    suppress_all_warnings = workflowset_mod.suppress_all_warnings
    WorkflowSetNestedResults = workflowset_mod.WorkflowSetNestedResults

    # One workflow has no outer fan-out, so the caller's n_jobs belongs on
    # the per-group fit (where the 120-group cap lives). Several workflows
    # keep that inner fit sequential and spend n_jobs on the outer pool.
    inner_n_jobs: Optional[int] = n_jobs if len(self.workflows) == 1 else 1

    # Prepare work items
    work_items = [
        (
            wf_id,
            wf,
            data,
            group_col,
            per_group_prep,
            min_group_size,
            allow_pooled_fallback,
            defer_outputs,
            inner_n_jobs,
        )
        for wf_id, wf in self.workflows.items()
    ]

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
        check_windows_compatibility(verbose=verbose and not show_progress and n_jobs is not None)

    # Sequential or parallel execution
    # Define worker function for parallel_map
    def fit_workflow(args):
        (
            wf_id,
            wf,
            data_arg,
            group_col_arg,
            per_group_prep_arg,
            min_group_size_arg,
            allow_pooled_fallback_arg,
            defer_outputs_arg,
            inner_n_jobs_arg,
        ) = args
        if suppress_warnings:
            with suppress_all_warnings():
                return self._fit_single_workflow_nested(
                    wf_id,
                    wf,
                    data_arg,
                    group_col_arg,
                    per_group_prep_arg,
                    min_group_size_arg,
                    allow_pooled_fallback_arg,
                    inner_n_jobs_arg,
                    defer_outputs=defer_outputs_arg,
                )
        else:
            return self._fit_single_workflow_nested(
                wf_id,
                wf,
                data_arg,
                group_col_arg,
                per_group_prep_arg,
                min_group_size_arg,
                allow_pooled_fallback_arg,
                inner_n_jobs_arg,
                defer_outputs=defer_outputs_arg,
            )

    # Only show parallel info message if not using progress bar
    if verbose and not show_progress:
        info = format_parallel_info(effective_n_jobs, len(work_items), "workflows")
        print(f"{info} across all groups...")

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

    for result_dict, error_msg in results:
        all_results.append(result_dict)
        if error_msg:
            errors.append(error_msg)

    # Print errors (unless suppressed)
    if not suppress_warnings:
        for error in errors:
            print(f"Warning: {error}")

    if verbose and not show_progress:
        successful = len([r for r in all_results if r.get("nested_fit") is not None])
        print(f"✓ Nested fitting complete: {successful}/{len(all_results)} workflows successful")

    return WorkflowSetNestedResults(results=all_results, workflow_set=self, group_col=group_col)
