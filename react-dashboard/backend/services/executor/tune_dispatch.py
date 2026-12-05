"""Fit and tune the workflow set inside WorkflowExecutor.execute.

Extracted so ``execute`` stays under 400 lines. The statements are the original
fit/tune block, including the standard-path ``fitted_workflows`` local.
"""

from __future__ import annotations

import traceback

import numpy as np
import pandas as pd

from py_tune.bayes import BayesControl
from py_tune.genetic import GeneticControl
from py_tune.racing import RaceControl
from py_tune.sim_anneal import SimAnnealControl
from py_tune import finalize_workflow
from py_workflowsets import WorkflowSet, WorkflowSetResults

from services.cv_fold_windows import cv_fold_windows
from services.executor.classification import (
    accuracy_rows,
    add_classification_test_columns,
    is_classification_fit,
    predict_test,
)


def align_truth_to_preds(truth: pd.Series, preds: pd.DataFrame) -> pd.Series:
    """Return the rows of ``truth`` that line up with ``preds``.

    A recipe step can drop test rows anywhere (``step_naomit`` on a predictor
    with interior NaNs drops rows in the middle; lag steps drop leading rows).
    Predictions keep the surviving rows' original index labels, so truth is
    aligned by index label whenever that is unambiguous:

    * equal lengths: ``truth`` is returned unchanged (positional, as before);
    * ``preds.index`` is a unique subset of a unique ``truth.index``:
      ``truth.loc[preds.index]``. This includes ``RangeIndex(len(preds))``:
      ``WorkflowFit.predict`` keeps the baked rows' labels, and pandas returns a
      contiguous ``RangeIndex`` when ``step_naomit`` drops only trailing rows,
      so those labels are real (tail-aligning them pairs every prediction with
      the wrong row);
    * otherwise (e.g. a ``DatetimeIndex`` from a time-series engine, or labels
      outside ``truth.index``): the legacy tail alignment
      ``truth.iloc[-len(preds):]``.
    """
    n = len(preds)
    if len(truth) == n:
        return truth
    pidx = preds.index
    if (
        not isinstance(pidx, pd.DatetimeIndex)
        and truth.index.is_unique
        and pidx.is_unique
        and pidx.isin(truth.index).all()
    ):
        return truth.loc[pidx]
    return truth.iloc[-n:] if n else truth.iloc[:0]


def nested_evaluate_error_entry(result_dict: dict):
    """The ``workflow_errors`` entry for a nested result whose test evaluation failed.

    ``WorkflowSetNestedResults.evaluate`` keeps such a workflow with its train
    rows only and records the failure as ``evaluate_error``. Without this entry
    the run shows a model with no test split and no reason. ``None`` when the
    evaluation succeeded.
    """
    error = result_dict.get("evaluate_error")
    if not error:
        return None
    return {
        "wflow_id": result_dict.get("wflow_id", "unknown"),
        "error": f"Test evaluation failed, so this model has no test rows or test "
        f"metrics: {error}",
    }


def _record_nested_notices(workflow_errors, nested_results):
    """Add each nested fit's group notices to ``workflow_errors`` once.

    Skip, pooled-fallback, all-below-minimum and no-training-rows notices are
    the same for every workflow, so they are stored once under ``_nested``.
    A group failure belongs to its workflow. A notice already in
    ``workflow_errors`` (a second pass for tuned refits) is not added again.
    """
    seen = {(e.get("wflow_id"), e.get("error")) for e in workflow_errors}
    for result_dict in nested_results:
        nested_fit = result_dict.get("nested_fit")
        for notice in getattr(nested_fit, "notices", None) or []:
            wf_id = (
                result_dict.get("wflow_id", "unknown")
                if notice.get("kind") == "group_failure"
                else "_nested"
            )
            key = (wf_id, notice.get("message"))
            if key in seen:
                continue
            seen.add(key)
            workflow_errors.append({"wflow_id": wf_id, "error": key[1], "kind": "warning"})


def _opt(tuning_config, key, default):
    """Wire value for ``key``; absent, None or "" mean unset (library default).

    The Pydantic TuningConfig dumps unset optional knobs as None.
    """
    value = tuning_config.get(key)
    return default if value in (None, "") else value


def build_bayes_control(tuning_config, n_iter):
    """BayesControl from the wire config; unset knobs keep library defaults."""
    d = BayesControl()
    return BayesControl(
        n_initial=int(_opt(tuning_config, "bayes_n_initial", d.n_initial)),
        n_iter=n_iter,
        acquisition=_opt(tuning_config, "bayes_acquisition", d.acquisition),
        kappa=float(_opt(tuning_config, "bayes_kappa", d.kappa)),
        xi=float(_opt(tuning_config, "bayes_xi", d.xi)),
        no_improve=int(_opt(tuning_config, "bayes_no_improve", d.no_improve)),
    )


def build_race_control(burn_in, alpha):
    """RaceControl for ANOVA racing (alpha = significance level)."""
    return RaceControl(burn_in=burn_in, alpha=alpha)


def build_win_loss_race_control(tuning_config, burn_in):
    """RaceControl for win/loss racing.

    RaceControl has no margin field: win/loss racing eliminates a candidate when
    a one-sided binomial test on its win/loss record has p < alpha. The wire key
    ``race_min_margin`` is kept for payload compatibility; its value IS that
    significance level (the UI labels it as such).
    """
    return RaceControl(burn_in=burn_in, alpha=float(tuning_config.get("race_min_margin", 0.05)))


def build_sim_anneal_control(tuning_config, max_iter, cooling_rate):
    """SimAnnealControl from the wire config.

    ``sim_anneal_restart`` (bool, legacy) keeps its historical restart_after=10
    when true; an explicit ``sim_anneal_restart_after`` overrides it.
    """
    d = SimAnnealControl()
    restart_after = 10 if tuning_config.get("sim_anneal_restart", True) else None
    if tuning_config.get("sim_anneal_restart_after") is not None:
        restart_after = int(tuning_config["sim_anneal_restart_after"])
    return SimAnnealControl(
        initial_temp=float(_opt(tuning_config, "sim_anneal_initial_temp", d.initial_temp)),
        cooling_schedule=_opt(tuning_config, "sim_anneal_cooling_schedule", d.cooling_schedule),
        cooling_rate=cooling_rate,
        max_iter=max_iter,
        restart_after=restart_after,
        no_improve=int(_opt(tuning_config, "sim_anneal_no_improve", d.no_improve)),
    )


def build_genetic_control(tuning_config, verbose):
    """GeneticControl from the wire config; unset knobs keep library defaults."""
    d = GeneticControl()
    return GeneticControl(
        population_size=int(_opt(tuning_config, "genetic_population_size", d.population_size)),
        n_generations=int(tuning_config.get("max_iterations", d.n_generations)),
        crossover_rate=float(_opt(tuning_config, "genetic_crossover_rate", d.crossover_rate)),
        mutation_rate=float(_opt(tuning_config, "genetic_mutation_rate", d.mutation_rate)),
        mutation_scale=float(_opt(tuning_config, "genetic_mutation_scale", d.mutation_scale)),
        elite_count=int(_opt(tuning_config, "genetic_elite_count", d.elite_count)),
        selection_method=_opt(tuning_config, "genetic_selection", d.selection_method),
        tournament_size=int(_opt(tuning_config, "genetic_tournament_size", d.tournament_size)),
        crossover_method=_opt(tuning_config, "genetic_crossover", d.crossover_method),
        blend_alpha=float(_opt(tuning_config, "genetic_blend_alpha", d.blend_alpha)),
        no_improve=int(_opt(tuning_config, "genetic_no_improve", d.no_improve)),
        verbose=verbose,
    )


def dispatch_fit_and_tune(
    self,
    *,
    cv,
    fit_mode,
    group_column,
    has_group,
    metrics,
    models_config,
    tuning_config,
    wf_set,
    workflow_errors,
    workflow_set_config,
):
    """Train/test split, fit, optional tuning, and tuned-workflow finalization.

    Returns the names ``execute`` used to keep in locals for result assembly.
    ``fitted_workflows_bound`` is False when this fit mode never assigned that
    local (nested and global). Result serialization still treats an unbound
    name as "no standard fits".
    """
    # Lazy: workflow_executor imports this module. These helpers stay there.
    from services import workflow_executor as _executor

    _TuneResultsCollection = _executor._TuneResultsCollection
    _baked_outcome_for_test = _executor._baked_outcome_for_test
    _compute_expanded_test_metrics = _executor._compute_expanded_test_metrics
    _extract_hyperparameters = _executor._extract_hyperparameters
    _outcome_is_transformed = _executor._outcome_is_transformed
    _test_metrics_to_long_rows = _executor._test_metrics_to_long_rows
    coefficient_records = _executor.coefficient_records
    frame_records = _executor.frame_records
    # Look these up on workflow_executor so tests that monkeypatch
    # services.workflow_executor.initial_time_split still intercept the split.
    initial_split = _executor.initial_split
    initial_time_split = _executor.initial_time_split
    logger = _executor.logger
    prefit_standard_workflows = _executor.prefit_standard_workflows
    resolve_standard_fit_workers = _executor.resolve_standard_fit_workers
    should_run_cv_metrics = _executor.should_run_cv_metrics
    _fitted_workflows_bound = False

    self.on_progress(50, "Executing workflow...")

    # Execute based on tuning method
    tuning_method = tuning_config.get("method", "none")

    # Check if any model has tunable parameters and extract param_info
    has_tunable_params = False
    for model_config in models_config:
        params = model_config.get("params", {})
        for value in params.values():
            if isinstance(value, dict) and value.get("type") == "tune":
                has_tunable_params = True
                break

    # Pre-extract param_info for all tune methods
    tune_param_info = self._extract_param_info(models_config) if has_tunable_params else {}

    # Control parameters to save predictions for output collection
    control = {"save_pred": True}

    # Get date column (fit_mode, group_column, has_group already determined above)
    date_column = self.config.get("column_roles", {}).get("date")

    # Auto-detect date column if not configured
    if not date_column:
        for col in self.data.columns:
            if pd.api.types.is_datetime64_any_dtype(self.data[col]):
                date_column = col
                logger.info(f"Auto-detected date column: '{col}'")
                break

    logger.info(
        f"Fit mode: {fit_mode}, group_column: {group_column}, has_group: {has_group}, date_column: {date_column}"
    )

    # Get the single train/test split config from the frontend. The
    # split panel sends either an explicit-date spec
    # ({type, train_start, train_end, test_start, test_end}) or a
    # proportion spec ({type, prop}); `type` is 'initial_split' for a
    # random split and 'initial_time_split' for a chronological one.
    split_config = self.config.get("split_config", self.config.get("split", {}))
    train_prop = split_config.get("prop", split_config.get("train_proportion", 0.8))
    split_type = split_config.get("type")
    train_start = split_config.get("train_start")
    train_end = split_config.get("train_end")
    test_start = split_config.get("test_start")
    test_end = split_config.get("test_end")
    explicit_dates = all(
        v not in (None, "") for v in (train_start, train_end, test_start, test_end)
    )

    # Always do train/test split first to get actual predictions
    self.on_progress(55, "Splitting data into train/test sets...")

    target_col = self.config.get("column_roles", {}).get("target")
    has_date_col = bool(date_column and date_column in self.data.columns)
    # A time split needs the rows in date order. A panel is usually stored
    # series by series (and an as-of snapshot comes back that way), so split
    # a stable date-sorted copy; initial_time_split then cuts at a date
    # boundary, so one date never has rows on both sides.
    time_ordered = self._sorted_by_date(date_column) if has_date_col else self.data

    if explicit_dates:
        # Explicit-date mode requires a date column to map boundaries to
        # row indices. Honour the four user-supplied boundaries verbatim.
        if has_date_col:
            split = initial_time_split(
                time_ordered,
                date_column=date_column,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                target=target_col,
            )
            logger.info(
                "Explicit-date split: train %s..%s, test %s..%s on '%s'",
                train_start,
                train_end,
                test_start,
                test_end,
                date_column,
            )
        else:
            # No usable date column — explicit dates cannot be applied.
            # Surface the downgrade rather than silently using a prop split.
            self._add_run_warning(
                "Explicit train/test dates were configured but no date column "
                "was found in the data, so the date boundaries could not be "
                f"applied. Fell back to a {train_prop:.0%} proportion split. "
                "Set a date column to use explicit dates."
            )
            split = initial_split(self.data, prop=train_prop, target=target_col)
    elif split_type == "initial_split":
        # User explicitly chose a random split (split panel 'random'); do
        # not coerce to a time split even when a date column is present.
        split = initial_split(self.data, prop=train_prop, target=target_col)
    elif has_date_col:
        # Time-based proportion split for time series.
        split = initial_time_split(
            time_ordered,
            prop=train_prop,
            date_column=date_column,
            target=target_col,
        )
    else:
        # Random split for non-time-series
        split = initial_split(self.data, prop=train_prop, target=target_col)

    train_data = split.training()
    test_data = split.testing()
    if has_group and time_ordered is not self.data:
        # Back to the file's series-by-series layout on each side.
        train_data = self._in_file_order(train_data)
        test_data = self._in_file_order(test_data)

    # Enforce the predictor allowlist on the REAL fit/predict frames.
    # A `target ~ .` recipe formula otherwise re-expands against the full
    # wide train_data at mold() time, bypassing the recipe-template
    # restriction done in _create_recipe() and over-parameterising the
    # model (overfit detector fires). Drop the undeclared predictor
    # columns recorded during recipe construction so the dot expansion is
    # confined to the declared predictors on the actual fit path. No-op
    # when no recipe declared an allowlist with a `~ .` formula.
    if self._recipe_dropped_undeclared:
        _before = train_data.shape[1]
        train_data = self._restrict_to_allowlist(train_data)
        test_data = self._restrict_to_allowlist(test_data)
        if train_data.shape[1] != _before:
            logger.info(
                f"Restricted fit/predict data to declared predictors: "
                f"{_before} -> {train_data.shape[1]} columns "
                f"(dropped {_before - train_data.shape[1]} undeclared '~ .' columns)"
            )

    self._test_data = test_data  # Persist for PDP/ALE/SHAP endpoints

    logger.info(f"Train/test split: {len(train_data)} train, {len(test_data)} test rows")

    # Initialize result containers early to avoid unbound variable errors
    outputs = []
    coefficients = []
    stats = []
    model_stats = []
    cv_results = []  # genuine fold-level CV output only (findings 05#2, 21#2)
    cv_fold_metrics = []  # genuine PER-FOLD CV series for leaderboard sparklines (I9)
    ranked_results = []  # train/test ranking (NOT cross-validation)
    # (workflow_errors already initialized above, near recipe creation)
    # Note: wf_set was already created above (lines ~1334-1359)

    # Extract execution config for parallel fitting and reproducibility
    _exec_cfg = self.config.get("execution", {})
    n_jobs = int(_exec_cfg.get("n_jobs", 1))
    random_seed = int(_exec_cfg.get("random_seed", 42))
    # Parallel workers use loky. main.py sets LOKY_START_METHOD and
    # JOBLIB_START_METHOD to spawn, then registers that method with
    # loky, so pools do not fork inside the uvicorn process.
    logger.info(f"Parallel workers: n_jobs={n_jobs}, random_seed={random_seed}")

    # BE6: Extract max grid size enforcement
    max_grid_size = int(tuning_config.get("max_grid_size", 0))
    enforce_max_grid = bool(tuning_config.get("enforce_max_grid_size", False))
    logger.info(f"Grid size enforcement: max_grid_size={max_grid_size}, enforce={enforce_max_grid}")

    # POLICY (2026-06-04): default per_group_prep=True so each group's
    # recipe is prepped independently (per-group normalization/selection
    # statistics never leak across series). Frontend store + Pydantic
    # config default True to match; direct-API callers that omit the
    # field get the same correctness-first behaviour. Users can still
    # disable it explicitly via the UI toggle for speed on many groups.
    per_group_prep = workflow_set_config.get("per_group_prep", True)
    logger.info(f"per_group_prep={per_group_prep}")

    # BE9: Read advanced fitting/execution options
    min_group_size = int(workflow_set_config.get("min_group_size", 30))
    allow_pooled_fallback = bool(workflow_set_config.get("allow_pooled_fallback", False))
    flatten_folds = bool(workflow_set_config.get("flatten_folds", False))
    verbose = bool(_exec_cfg.get("verbose", True))
    suppress_warnings = bool(_exec_cfg.get("suppress_warnings", False))
    show_progress = bool(_exec_cfg.get("show_progress", False))
    logger.info(
        f"BE9 options: min_group_size={min_group_size}, "
        f"allow_pooled_fallback={allow_pooled_fallback}, "
        f"flatten_folds={flatten_folds}, "
        f"verbose={verbose}, suppress_warnings={suppress_warnings}, show_progress={show_progress}"
    )

    def _fit_nested_set(nested_set, progress, message):
        """Fit ``nested_set`` per group, evaluate it on the test rows and register its fits.

        Used for the first nested fit and again for the workflows whose tuned
        hyperparameters are applied after tuning.
        """
        # Grouped/nested modeling - fit separate model per group
        self.on_progress(progress, message)

        # Use fit_nested which returns WorkflowSetNestedResults with extract_outputs
        results = nested_set.fit_nested(
            data=train_data,
            group_col=group_column,
            per_group_prep=per_group_prep,
            min_group_size=min_group_size,
            allow_pooled_fallback=allow_pooled_fallback,
            verbose=verbose,
            show_progress=show_progress,
            suppress_warnings=suppress_warnings,
            n_jobs=n_jobs,
            # evaluate() below extracts outputs from the evaluated fits;
            # the train-only extract at fit time would be discarded.
            defer_outputs=True,
        )

        self.on_progress(progress + 1, "Evaluating on test data...")

        # Evaluate on test data to get test metrics and predictions.
        # Parallel across workflows (loky) — same n_jobs as the fit pass.
        results = results.evaluate(
            test_data,
            n_jobs=n_jobs,
            verbose=verbose,
            show_progress=show_progress,
            suppress_warnings=suppress_warnings,
        )

        # Group notices (skipped, pooled fallback, failed, no training rows)
        # come back as data on each nested fit. Capturing warnings here was
        # not thread-safe (concurrent runs swapped or lost them) and missed
        # warnings raised in loky workers.
        _record_nested_notices(workflow_errors, results.results)

        # Extract per-workflow errors and persist fitted workflows
        for result_dict in results.results:
            wf_id = result_dict.get("wflow_id", "unknown")
            nested_fit = result_dict.get("nested_fit")

            # Capture per-workflow errors from nested fitting
            if result_dict.get("error"):
                workflow_errors.append(
                    {
                        "wflow_id": wf_id,
                        "error": result_dict["error"],
                    }
                )
                logger.warning(f"Nested workflow '{wf_id}' failed: {result_dict['error']}")

            evaluate_entry = nested_evaluate_error_entry(result_dict)
            if evaluate_entry is not None:
                workflow_errors.append(evaluate_entry)
                logger.warning(f"Nested workflow '{wf_id}': {evaluate_entry['error']}")

            if nested_fit is not None and hasattr(nested_fit, "group_fits"):
                # Each group's own WorkflowFit, under "<wf_id>__<group>".
                for group_name, wf_fit in nested_fit.group_fits.items():
                    key = f"{wf_id}__{group_name}"
                    self._fitted_workflows[key] = wf_fit
                # The first group's fit also stays under the plain wf_id: routes
                # that only need the workflow's spec (backtest refits it per
                # fold, export) read it there. It is NOT a pooled model, so a
                # reader that scores or explains rows must detect the
                # "<wf_id>__" keys and use a group's own fit (shap_on_demand,
                # whatif._select_workflow, stacks.build_ensemble).
                first_group = next(iter(nested_fit.group_fits.values()), None)
                if first_group is not None:
                    self._fitted_workflows[wf_id] = first_group
                # Ultrareview FEAT-RESID: keep the NestedWorkflowFit itself so
                # fit_residuals / nested forecast+reconcile can reload it.
                if not hasattr(self, "_nested_fits"):
                    self._nested_fits = {}
                self._nested_fits[wf_id] = nested_fit
        return results

    if fit_mode == "nested" and has_group:
        # Grouped/nested modeling - fit separate model per group
        results = _fit_nested_set(
            wf_set,
            60,
            f"Fitting nested models for {len(train_data[group_column].unique())} groups...",
        )

    elif fit_mode == "global" and has_group:
        # Global modeling - fit single model with group as feature
        self.on_progress(60, f"Fitting global models with {group_column} as feature...")

        # Use fit_global which returns WorkflowSetResults with group as predictor
        results = wf_set.fit_global(
            data=train_data,
            group_col=group_column,
            verbose=verbose,
            show_progress=show_progress,
            suppress_warnings=suppress_warnings,
            n_jobs=n_jobs,
        )

        self.on_progress(75, "Evaluating on test data...")

        # Collect outputs from global fits
        # WorkflowSetResults.results is a list of dicts with "wflow_id", "fit", "metrics", etc.
        workflow_outputs = []
        workflow_coefficients = []
        workflow_stats = []

        for result_dict in results.results:
            wf_id = result_dict.get("wflow_id", "unknown")
            wf_fit = result_dict.get("fit")

            # Capture per-workflow errors from global fitting
            if result_dict.get("error"):
                workflow_errors.append(
                    {
                        "wflow_id": wf_id,
                        "error": result_dict["error"],
                    }
                )
                logger.warning(f"Global workflow '{wf_id}' failed: {result_dict['error']}")

            if wf_fit is None:
                logger.warning(f"Skipping {wf_id} - no fit available")
                continue

            # Persist global-path fitted workflows for What-If / forecast
            self._fitted_workflows[wf_id] = wf_fit

            try:
                # Get predictions on test data
                test_preds = predict_test(wf_fit, test_data)

                # Get already-extracted outputs from fit_global results
                out_df = result_dict.get("outputs")
                coef_df = result_dict.get("coefs")
                stats_df = result_dict.get("metrics")

                if out_df is not None and len(out_df) > 0:
                    out_df = out_df.copy()
                    out_df["wflow_id"] = wf_id
                    out_df["model_id"] = wf_id
                    out_df["fit_mode"] = "global"
                    if "split" not in out_df.columns:
                        out_df["split"] = "train"
                    workflow_outputs.append(out_df)

                if coef_df is not None and len(coef_df) > 0:
                    coef_df = coef_df.copy()
                    coef_df["wflow_id"] = wf_id
                    coef_df["model_id"] = wf_id
                    workflow_coefficients.append(coef_df)

                if stats_df is not None and len(stats_df) > 0:
                    stats_df = stats_df.copy()
                    stats_df["wflow_id"] = wf_id
                    stats_df["model_id"] = wf_id
                    workflow_stats.append(stats_df)

                # Inject hyperparameters from the fitted model's spec.args
                try:
                    hp_rows = _extract_hyperparameters(
                        wf_fit,
                        model_id=wf_id,
                        wflow_id=wf_id,
                    )
                    if hp_rows:
                        workflow_stats.append(pd.DataFrame(hp_rows))
                except Exception as e:
                    logger.debug(f"Could not extract hyperparams for global {wf_id}: {e}")

                # Build test output rows from test predictions
                target_col = self.config["column_roles"].get("target", "y")
                date_col = self.config["column_roles"].get("date")
                try:
                    y_pred = (
                        test_preds[".pred"]
                        if ".pred" in test_preds.columns
                        else test_preds.iloc[:, 0]
                    )
                    n_preds_rows = len(y_pred)

                    if n_preds_rows > 0:
                        # Scale-consistency fix (findings 19#1, 38#1): bake the
                        # test outcome to the prediction scale when the recipe
                        # transforms the outcome, so train/test actuals and
                        # fitted are all on one scale.
                        global_scale_flagged = False
                        if target_col in test_data.columns:
                            if _outcome_is_transformed(wf_fit, target_col, train_data):
                                baked_actuals = _baked_outcome_for_test(
                                    wf_fit, target_col, test_data, n_preds_rows
                                )
                                if baked_actuals is not None:
                                    test_actuals = baked_actuals
                                else:
                                    test_actuals = np.full(n_preds_rows, np.nan)
                                    global_scale_flagged = True
                                    msg = (
                                        f"{wf_id}: outcome '{target_col}' is "
                                        f"transformed but could not be baked "
                                        f"onto the prediction scale; test "
                                        f"actuals set to NaN (global path)"
                                    )
                                    logger.warning(msg)
                                    workflow_errors.append({"wflow_id": wf_id, "error": msg})
                            else:
                                test_target = align_truth_to_preds(
                                    test_data[target_col], test_preds
                                )
                                test_actuals = test_target.values
                        else:
                            test_actuals = np.full(n_preds_rows, np.nan)

                        test_out = pd.DataFrame(
                            {
                                "actuals": test_actuals,
                                "fitted": y_pred.values,
                                # B3: held-out predictions are out-of-sample
                                # forecasts — populate `forecast` so the
                                # contract `fitted (training) / forecast (test)`
                                # holds and the forecast view / CSV export carry
                                # real values for test rows.
                                "forecast": y_pred.values,
                            }
                        )
                        if is_classification_fit(wf_fit):
                            add_classification_test_columns(test_out, test_preds)
                        else:
                            test_out["residuals"] = test_out["actuals"] - test_out["fitted"]
                        test_out["split"] = "test"
                        test_out["wflow_id"] = wf_id
                        test_out["model_id"] = wf_id
                        test_out["fit_mode"] = "global"
                        if global_scale_flagged:
                            test_out["scale_warning"] = "outcome_transform_unrecoverable"

                        if isinstance(test_preds.index, pd.DatetimeIndex):
                            test_out["date"] = test_preds.index.values[:n_preds_rows]
                        elif date_col and date_col in test_data.columns:
                            date_vals = align_truth_to_preds(test_data[date_col], test_preds)
                            test_out["date"] = date_vals.values

                        if has_group and group_column in test_data.columns:
                            grp_vals = align_truth_to_preds(test_data[group_column], test_preds)
                            test_out["group"] = grp_vals.values

                        workflow_outputs.append(test_out)
                except Exception as e:
                    logger.warning(f"Could not build test outputs for global {wf_id}: {e}")

                # Compute expanded test metrics
                if is_classification_fit(wf_fit) and target_col in test_data.columns:
                    workflow_stats.extend(
                        accuracy_rows(
                            align_truth_to_preds(test_data[target_col], test_preds),
                            test_preds[".pred"],
                            wf_id,
                        )
                    )
                elif target_col in test_data.columns:
                    y_pred = (
                        test_preds[".pred"]
                        if ".pred" in test_preds.columns
                        else test_preds.iloc[:, 0]
                    )
                    n_preds = len(self.config["column_roles"].get("predictors", []))

                    # Scale-consistency (findings 19#1, 38#1): align truth and
                    # MASE train series to the baked (prediction) scale when the
                    # outcome is transformed.
                    _skip_global_metrics = False
                    if _outcome_is_transformed(wf_fit, target_col, train_data):
                        baked_true = _baked_outcome_for_test(
                            wf_fit, target_col, test_data, len(y_pred)
                        )
                        baked_train = _baked_outcome_for_test(
                            wf_fit, target_col, train_data, len(train_data)
                        )
                        if baked_true is None:
                            _skip_global_metrics = True
                            logger.warning(
                                f"{wf_id}: outcome transformed but baked test "
                                f"outcome unavailable; skipping global test "
                                f"metrics to avoid mixed-scale artifacts"
                            )
                        else:
                            y_true = pd.Series(baked_true)
                            y_train = pd.Series(baked_train) if baked_train is not None else None
                    else:
                        y_true = test_data[target_col]
                        y_train = (
                            train_data[target_col] if target_col in train_data.columns else None
                        )

                    if not _skip_global_metrics:
                        test_metrics = _compute_expanded_test_metrics(
                            y_true,
                            y_pred,
                            wf_id,
                            fit_mode="global",
                            n_predictors=max(n_preds, 1),
                            y_train=y_train,
                        )
                        if "test_rmse" in test_metrics:
                            # Collect as dict; build DataFrame once at the end
                            workflow_stats.append(test_metrics)
                            # C4-server: long-format split="test" rows so
                            # the leaderboard/_stat_value can find them.
                            workflow_stats.extend(_test_metrics_to_long_rows(test_metrics))

            except Exception as e:
                logger.warning(f"Could not process global fit {wf_id}: {e}")
                traceback.print_exc()

        # Combine all outputs
        if workflow_outputs:
            # reset_index() preserves any date stored as DataFrame index
            combined = pd.concat(workflow_outputs, ignore_index=False)
            if combined.index.name == "date":
                combined = combined.reset_index()
            else:
                combined = combined.reset_index(drop=True)
            outputs = frame_records(combined)
        if workflow_coefficients:
            coefficients = coefficient_records(pd.concat(workflow_coefficients, ignore_index=True))
        if workflow_stats:
            # workflow_stats may contain DataFrames and plain dicts
            stat_dfs = [s for s in workflow_stats if isinstance(s, pd.DataFrame)]
            stat_dicts = [s for s in workflow_stats if isinstance(s, dict)]
            parts = stat_dfs.copy()
            if stat_dicts:
                parts.append(pd.DataFrame(stat_dicts))
            if parts:
                stats_combined = pd.concat(parts, ignore_index=True)
                stats = stats_combined.to_dict("records")
            model_stats = stats

    else:
        # Standard modeling - fit each workflow on training data.
        # Several workflows and n_jobs > 1 fan out through loky. One
        # workflow, or n_jobs of 1, stays in this process.
        fitted_workflows = {}
        _fitted_workflows_bound = True
        workflow_outputs = []
        workflow_coefficients = []
        workflow_stats = []

        total_workflows = len(wf_set.workflows)
        effective_workers = resolve_standard_fit_workers(n_jobs, total_workflows)
        if effective_workers > 1:
            self.on_progress(
                60,
                f"Fitting {total_workflows} workflows with {effective_workers} workers...",
            )
        else:
            self.on_progress(60, "Fitting models on training data...")
        prefitted, prefit_errors = prefit_standard_workflows(
            wf_set.workflows,
            train_data,
            n_jobs,
            effective_workers=effective_workers,
        )
        for idx, (wf_id, wf) in enumerate(wf_set.workflows.items()):
            # Report progress proportionally across the 60-75% range.
            # Use (idx+0.5)/total to report mid-workflow progress so
            # single-workflow runs don't stay stuck at 60%.
            progress = 60 + ((idx + 0.5) / max(total_workflows, 1)) * 15
            self.on_progress(progress, f"Fitting {wf_id}...")

            try:
                # Fit on training data. A parallel prefit either supplies
                # the WorkflowFit or the worker's exception.
                if wf_id in prefit_errors:
                    raise prefit_errors[wf_id]
                if wf_id in prefitted:
                    wf_fit = prefitted[wf_id]
                else:
                    wf_fit = wf.fit(train_data)
                fitted_workflows[wf_id] = wf_fit
                self._fitted_workflows[wf_id] = wf_fit

                # Get predictions on test data
                test_preds = predict_test(wf_fit, test_data)

                # Extract outputs from fitted workflow
                try:
                    out_df, coef_df, stats_df = wf_fit.extract_outputs()

                    # Add workflow identifier and mark as train split
                    if out_df is not None and len(out_df) > 0:
                        out_df["wflow_id"] = wf_id
                        out_df["model_id"] = wf_id
                        if "split" not in out_df.columns:
                            out_df["split"] = "train"
                        workflow_outputs.append(out_df)

                    if coef_df is not None and len(coef_df) > 0:
                        coef_df["wflow_id"] = wf_id
                        coef_df["model_id"] = wf_id
                        workflow_coefficients.append(coef_df)

                    if stats_df is not None and len(stats_df) > 0:
                        stats_df["wflow_id"] = wf_id
                        stats_df["model_id"] = wf_id
                        workflow_stats.append(stats_df)

                    # Inject hyperparameters from the fitted model's spec.args
                    try:
                        hp_rows = _extract_hyperparameters(
                            wf_fit,
                            model_id=wf_id,
                            wflow_id=wf_id,
                        )
                        if hp_rows:
                            workflow_stats.append(pd.DataFrame(hp_rows))
                    except Exception as e:
                        logger.debug(f"Could not extract hyperparams for {wf_id}: {e}")
                except Exception as e:
                    logger.warning(f"Could not extract outputs for {wf_id}: {e}")

                # Build test output rows from test predictions
                try:
                    target_col = self.config["column_roles"].get("target", "y")
                    date_col = self.config["column_roles"].get("date")
                    y_pred = (
                        test_preds[".pred"]
                        if ".pred" in test_preds.columns
                        else test_preds.iloc[:, 0]
                    )
                    n_preds_rows = len(y_pred)

                    if n_preds_rows == 0:
                        raise ValueError("No test predictions returned")

                    # Align test data with predictions (TS models may drop rows).
                    #
                    # Scale-consistency fix (findings 19#1, 38#1): predictions
                    # (`fitted`) are on the recipe's *baked* outcome scale.  If
                    # the recipe transforms the outcome (e.g. normalizes it),
                    # raw test_data[target] is on a different scale and mixing
                    # the two inside one `actuals` column makes test metrics
                    # meaningless.  When the outcome is transformed we bake the
                    # test outcome to the prediction scale so train/test
                    # `actuals` and `fitted` are all on one consistent scale.
                    outcome_scale_flagged = False
                    if target_col in test_data.columns:
                        if _outcome_is_transformed(wf_fit, target_col, train_data):
                            baked_actuals = _baked_outcome_for_test(
                                wf_fit, target_col, test_data, n_preds_rows
                            )
                            if baked_actuals is not None:
                                test_actuals = baked_actuals
                                logger.info(
                                    f"{wf_id}: recipe transforms outcome "
                                    f"'{target_col}'; using baked test outcome "
                                    f"so test actuals match prediction scale"
                                )
                            else:
                                # Could not recover the outcome on the
                                # prediction scale — do NOT silently compare
                                # mixed scales.  Emit NaN actuals and flag so
                                # the run is marked completed_with_errors.
                                test_actuals = np.full(n_preds_rows, np.nan)
                                outcome_scale_flagged = True
                                msg = (
                                    f"{wf_id}: outcome '{target_col}' is "
                                    f"transformed by the recipe but could not "
                                    f"be baked onto the prediction scale; test "
                                    f"actuals set to NaN to avoid mixed-scale "
                                    f"metrics"
                                )
                                logger.warning(msg)
                                workflow_errors.append({"wflow_id": wf_id, "error": msg})
                        else:
                            # Index-align when rows were dropped mid-frame
                            # (step_naomit); tail-align fallback for TS models
                            # that drop leading rows for lags.
                            test_target = align_truth_to_preds(test_data[target_col], test_preds)
                            test_actuals = test_target.values
                    else:
                        test_actuals = np.full(n_preds_rows, np.nan)

                    test_out = pd.DataFrame(
                        {
                            "actuals": test_actuals,
                            "fitted": y_pred.values,
                            # B3: held-out predictions are out-of-sample
                            # forecasts — populate `forecast` so the contract
                            # `fitted (training) / forecast (test)` holds and
                            # the dashboard forecast view / CSV export carry
                            # real values for test rows (was an empty column).
                            "forecast": y_pred.values,
                        }
                    )
                    if is_classification_fit(wf_fit):
                        add_classification_test_columns(test_out, test_preds)
                    else:
                        test_out["residuals"] = test_out["actuals"] - test_out["fitted"]
                    test_out["split"] = "test"
                    test_out["wflow_id"] = wf_id
                    test_out["model_id"] = wf_id
                    if outcome_scale_flagged:
                        test_out["scale_warning"] = "outcome_transform_unrecoverable"

                    # Extract dates: prefer test_preds index (TS models set DatetimeIndex)
                    has_date = False
                    if isinstance(test_preds.index, pd.DatetimeIndex):
                        test_out["date"] = test_preds.index.values[:n_preds_rows]
                        has_date = True
                    elif date_col and date_col in test_data.columns:
                        date_vals = align_truth_to_preds(test_data[date_col], test_preds)
                        test_out["date"] = date_vals.values
                        has_date = True
                    else:
                        # Auto-detect datetime column in test_data
                        for col in test_data.columns:
                            if pd.api.types.is_datetime64_any_dtype(test_data[col]):
                                date_vals = align_truth_to_preds(test_data[col], test_preds)
                                test_out["date"] = date_vals.values
                                has_date = True
                                logger.debug(f"Auto-detected test date column: '{col}' for {wf_id}")
                                break
                        # Also check test_data index as last resort
                        if not has_date and isinstance(test_data.index, pd.DatetimeIndex):
                            idx_vals = test_data.index
                            if len(idx_vals) != n_preds_rows:
                                idx_vals = idx_vals[-n_preds_rows:]
                            test_out["date"] = idx_vals.values
                            has_date = True
                            logger.debug(f"Used test_data DatetimeIndex for {wf_id}")

                    # Copy group column if present
                    if has_group and group_column in test_data.columns:
                        grp_vals = align_truth_to_preds(test_data[group_column], test_preds)
                        test_out["group"] = grp_vals.values

                    workflow_outputs.append(test_out)
                    logger.info(
                        f"Added {n_preds_rows} test output rows for {wf_id} (has_date={has_date})"
                    )
                except Exception as e:
                    logger.warning(f"Could not build test outputs for {wf_id}: {e}")

                # Compute expanded test metrics
                try:
                    target_col = self.config.get("column_roles", {}).get(
                        "target"
                    ) or self.config.get("column_roles", {}).get("outcome")
                    if not target_col or target_col not in test_data.columns:
                        raise KeyError(
                            f"Target column '{target_col}' not found in test_data columns: {list(test_data.columns[:10])}"
                        )
                    if is_classification_fit(wf_fit):
                        workflow_stats.extend(
                            accuracy_rows(
                                align_truth_to_preds(test_data[target_col], test_preds),
                                test_preds[".pred"],
                                wf_id,
                            )
                        )
                        continue
                    y_pred = (
                        test_preds[".pred"]
                        if ".pred" in test_preds.columns
                        else test_preds.iloc[:, 0]
                    )
                    n_preds = len(self.config["column_roles"].get("predictors", []))

                    # Scale-consistency (findings 19#1, 38#1): y_true and the
                    # MASE training series must be on the same (baked) scale as
                    # the predictions whenever the recipe transforms the
                    # outcome.  Otherwise test_rsq/test_rmse compare raw actuals
                    # to baked-scale predictions and are pure artifacts.
                    if _outcome_is_transformed(wf_fit, target_col, train_data):
                        n_pred_rows = len(y_pred)
                        baked_true = _baked_outcome_for_test(
                            wf_fit, target_col, test_data, n_pred_rows
                        )
                        baked_train = _baked_outcome_for_test(
                            wf_fit, target_col, train_data, len(train_data)
                        )
                        if baked_true is None:
                            # Cannot align scales — skip the (otherwise
                            # invalid) test metrics rather than report
                            # mixed-scale artifacts.
                            logger.warning(
                                f"{wf_id}: outcome transformed but baked test "
                                f"outcome unavailable; skipping test metrics to "
                                f"avoid mixed-scale artifacts"
                            )
                            raise ValueError("outcome_scale_unrecoverable")
                        y_true = pd.Series(baked_true)
                        y_train = pd.Series(baked_train) if baked_train is not None else None
                    else:
                        y_true = test_data[target_col]
                        y_train = (
                            train_data[target_col] if target_col in train_data.columns else None
                        )

                    test_metrics = _compute_expanded_test_metrics(
                        y_true,
                        y_pred,
                        wf_id,
                        fit_mode="standard",
                        n_predictors=max(n_preds, 1),
                        y_train=y_train,
                    )
                    if "test_rmse" in test_metrics:
                        # Collect as dict; build DataFrame once at the end
                        # (avoids creating N single-row DataFrames)
                        workflow_stats.append(test_metrics)
                        # C4-server: long-format split="test" rows are what
                        # results.py's leaderboard (_stat_value) and
                        # _build_landscape_from_stats actually read; the wide
                        # test_rmse/... dict above has no metric/value/split
                        # columns so it was previously invisible to both,
                        # leaving the stats table train-only (0 test rows).
                        workflow_stats.extend(_test_metrics_to_long_rows(test_metrics))
                except ValueError as e:
                    if "outcome_scale_unrecoverable" not in str(e):
                        logger.warning(f"Could not compute test metrics for {wf_id}: {e}")
                except Exception as e:
                    logger.warning(f"Could not compute test metrics for {wf_id}: {e}")

            except Exception as e:
                logger.warning(f"Failed to fit workflow {wf_id}: {e}")
                logger.warning(f"Full traceback:\n{traceback.format_exc()}")
                workflow_errors.append({"wflow_id": wf_id, "error": str(e)})

        self.on_progress(75, "Combining results...")

        # Combine all outputs.
        # Performance: pd.concat on a list of DataFrames is O(total_rows).
        # The to_dict("records") conversion is similarly O(total_rows).
        # Both are fast relative to model fitting.
        if workflow_outputs:
            # reset_index() preserves any date stored as DataFrame index
            combined = pd.concat(workflow_outputs, ignore_index=False)
            if combined.index.name == "date":
                combined = combined.reset_index()
            else:
                combined = combined.reset_index(drop=True)
            outputs = frame_records(combined)
        if workflow_coefficients:
            coefficients = coefficient_records(pd.concat(workflow_coefficients, ignore_index=True))
        if workflow_stats:
            # workflow_stats may contain a mix of DataFrames (from
            # extract_outputs) and plain dicts (from test metrics).
            # Separate them to build efficiently.
            stat_dfs = [s for s in workflow_stats if isinstance(s, pd.DataFrame)]
            stat_dicts = [s for s in workflow_stats if isinstance(s, dict)]
            parts = stat_dfs.copy()
            if stat_dicts:
                parts.append(pd.DataFrame(stat_dicts))
            if parts:
                stats_combined = pd.concat(parts, ignore_index=True)
                stats = stats_combined.to_dict("records")
                model_stats = stats

        # Create a simple results object for ranking
        class SimpleResults:
            def __init__(self, stats_df):
                self.stats_df = stats_df

            def rank_results(self, metric="rmse", n=20):
                if self.stats_df is None or len(self.stats_df) == 0:
                    return None
                metric_col = (
                    f"test_{metric}" if f"test_{metric}" in self.stats_df.columns else metric
                )
                if metric_col not in self.stats_df.columns:
                    return self.stats_df.head(n)
                _maximize = {
                    "test_rsq",
                    "rsq",
                    "r_squared",
                    "test_rsq_trad",
                    "test_adj_rsq",
                    "test_mda",
                    "mda",
                    "adjusted_r_squared",
                    "rsq_trad",
                }
                ascending = metric_col not in _maximize
                return self.stats_df.sort_values(metric_col, ascending=ascending).head(n)

        results = SimpleResults(pd.DataFrame(model_stats) if model_stats else None)

    # Optional: Run cross-validation for resample metrics if requested
    cv_config = self.config.get("cv", {})
    self._cv_fold_windows = {}
    run_cv = should_run_cv_metrics(
        cv_config,
        bool(has_tunable_params),
        tuning_method=tuning_method,
    )
    if (cv_config.get("type") or cv_config.get("cv_type")) and not run_cv:
        logger.info(
            "CV-metrics step skipped (H-P3-1): no tunables, "
            "cv.enabled != true, include_cv_metrics=false. "
            "Set cv.include_cv_metrics=true to re-enable."
        )

    cv_results_data = None
    tuning_active = bool(has_tunable_params) and tuning_method not in (
        "none",
        "fit_resamples",
        "resamples",
    )
    if run_cv and tuning_active:
        # Hyperparameters are chosen on these folds and the chosen model is then
        # scored on test_data, so the folds must hold training rows only. The
        # folds built in execute() cover the whole file, test rows included.
        try:
            cv = self._create_cv_splits(data=train_data)
        except Exception as e:
            msg = (
                "Tuning was skipped: the cross-validation folds could not be built "
                f"from the {len(train_data)} training rows alone ({e}). The models "
                "were fitted with their default hyperparameters. Use fewer or "
                "smaller folds, or a larger training split."
            )
            logger.warning(msg)
            workflow_errors.append({"wflow_id": "tuning", "error": msg})
            run_cv = False
    if run_cv:
        self.on_progress(78, "Running cross-validation for resample metrics...")
        try:
            # Check if we should use per-group resamples for nested/global modes.
            # When tuning is active, fall back to standard CV so tune_grid/tune_race/etc
            # can run the full parameter grid. Per-group CV doesn't support tune_grid.
            #
            # I10: group_vfold_cv must NOT use the per-group path. The per-group
            # path filters the data to ONE group at a time and then evaluates
            # folds via fit_global_resamples / fit_nested_resamples, both of
            # which assume a TIME-SERIES CV split (they read cv_splits.date_column
            # to re-sort the fold). group_vfold_cv produces a VFoldCV (no
            # date_column), so every group fold raised
            # "'VFoldCV' object has no attribute 'date_column'" and the run
            # silently produced ZERO genuine CV metrics. group_vfold_cv is also
            # semantically a WHOLE-DATASET split (it holds out entire groups per
            # fold), so filtering to a single group is meaningless. Route it to
            # the standard CV path, where _create_cv_splits() returns a single
            # group_vfold_cv() over the full data that fit_resamples consumes.
            _cv_type = cv_config.get("type") or cv_config.get("cv_type") or "vfold_cv"
            use_per_group_cv = (
                has_group
                and fit_mode in ("nested", "global")
                and cv_config.get("per_group", True)
                and not has_tunable_params  # tuning requires standard CV path
                and _cv_type != "group_vfold_cv"  # I10: whole-dataset split
            )
            if (
                has_group
                and fit_mode in ("nested", "global")
                and cv_config.get("per_group", True)
                and not has_tunable_params
                and _cv_type == "group_vfold_cv"
            ):
                logger.info(
                    "I10: cv.type='group_vfold_cv' with fit_mode=%s and a group "
                    "column -> routing to the STANDARD CV path (a single "
                    "group_vfold_cv split over the full dataset). The per-group "
                    "path is skipped because group_vfold_cv is a whole-dataset "
                    "split (it holds out entire groups per fold) and the "
                    "per-group evaluators require a time-series CV with a "
                    "date_column, which VFoldCV does not have.",
                    fit_mode,
                )

            # Read pre_prep_recipes from workflow_set config
            pre_prep_recipes = workflow_set_config.get("pre_prep_recipes", False)
            logger.info(f"pre_prep_recipes={pre_prep_recipes}")

            if use_per_group_cv:
                # Create per-group CV splits
                logger.info(f"Creating per-group CV splits for {fit_mode} mode...")
                per_group_cv = self._create_per_group_cv_splits(train_data, group_column)

                if per_group_cv:
                    if fit_mode == "nested":
                        # Use fit_nested_resamples for nested modeling with per-group CV
                        logger.info("Running fit_nested_resamples...")
                        cv_results_data = wf_set.fit_nested_resamples(
                            resamples=per_group_cv,
                            group_col=group_column,
                            metrics=metrics,
                            pre_prep_recipes=pre_prep_recipes,
                            flatten_folds=flatten_folds,
                            verbose=verbose,
                            show_progress=show_progress,
                            suppress_warnings=suppress_warnings,
                            n_jobs=n_jobs,
                        )
                    elif fit_mode == "global":
                        # Use fit_global_resamples for global modeling evaluated per-group
                        logger.info("Running fit_global_resamples...")
                        cv_results_data = wf_set.fit_global_resamples(
                            data=train_data,
                            resamples=per_group_cv,
                            group_col=group_column,
                            metrics=metrics,
                            verbose=verbose,
                            show_progress=show_progress,
                            suppress_warnings=suppress_warnings,
                            n_jobs=n_jobs,
                        )
                else:
                    logger.warning("No per-group CV splits created, falling back to simple CV")
                    use_per_group_cv = False

            if not use_per_group_cv:
                # Standard CV (not per-group)
                # Where each fold sits in time, for the per-fold metric rows.
                try:
                    _fold_date_column = self._resolve_date_column()
                except Exception:  # noqa: BLE001 - the dates are only a label
                    _fold_date_column = None
                self._cv_fold_windows = cv_fold_windows(cv, _fold_date_column)
                if has_tunable_params and tuning_method in ("tune_grid", "grid"):
                    # Grid search tuning — WorkflowSet.tune_grid() drives
                    # workflow-level parallel_map fan-out (n_jobs scales
                    # across workflows) instead of a sequential loop.
                    # Each workflow still gets its own grid built from
                    # only that model type's tunable params.
                    grid_levels = tuning_config.get("grid_levels", 5)
                    _max_total = max_grid_size if enforce_max_grid and max_grid_size > 0 else 0
                    logger.info(
                        f"Running WorkflowSet.tune_grid (levels={grid_levels}, max_total={_max_total})..."
                    )
                    wf_grids = {}
                    for wf_id, wf in wf_set.workflows.items():
                        try:
                            wf_spec = getattr(wf, "spec", None)
                            wf_model_type = getattr(wf_spec, "model_type", "") if wf_spec else ""
                            wf_models = [
                                mc for mc in models_config if mc.get("model_type") == wf_model_type
                            ]
                            wf_param_info = self._extract_param_info(wf_models or models_config)
                            if not wf_param_info:
                                logger.debug(
                                    f"No tunable params for {wf_id} ({wf_model_type}), skipping"
                                )
                                continue
                            wf_grid = self._build_tune_grid(
                                wf_models or models_config,
                                grid_levels,
                                max_total=_max_total,
                                param_info=wf_param_info,
                            )
                            if wf_grid is None:
                                continue
                            logger.info(
                                f"tune_grid {wf_id}: {len(wf_grid)} combos for params {list(wf_param_info.keys())}"
                            )
                            wf_grids[wf_id] = wf_grid
                        except Exception as e:
                            logger.warning(f"tune_grid grid-build failed for {wf_id}: {e}")
                    try:
                        if wf_grids:
                            cv_results_data = wf_set.tune_grid(
                                resamples=cv,
                                grid=wf_grids,
                                metrics=metrics,
                                control=control,
                                n_jobs=n_jobs,
                            )
                            if not cv_results_data.results:
                                cv_results_data = None
                        else:
                            cv_results_data = None
                    except Exception as e:
                        logger.warning(f"Grid search tuning failed: {e}")
                        cv_results_data = None
                elif has_tunable_params and tuning_method in ("tune_random", "random"):
                    # Random search tuning — WorkflowSet.tune_random() drives
                    # workflow-level parallel_map fan-out (n_jobs scales across
                    # workflows, not just the inner search) instead of this
                    # file's own sequential per-workflow loop.
                    grid_levels = tuning_config.get("grid_levels", 10)
                    logger.info(
                        f"Running random search tuning (size={grid_levels}, params={list(tune_param_info.keys())})..."
                    )
                    # Per-workflow filter: tune_param_info merges every
                    # configured model's tunable params, which mixes params
                    # across model TYPES in a multi-model set (see
                    # _per_workflow_param_info docstring). A workflow with no
                    # tunable params of its own gets an empty dict, which
                    # tune_random raises ValueError on — caught per-workflow by
                    # WorkflowSet's shared driver and dropped with a warning,
                    # same net effect as the old "skip" continue.
                    wf_param_infos = {
                        wf_id: (self._per_workflow_param_info(wf, models_config) or {})
                        for wf_id, wf in wf_set.workflows.items()
                    }
                    try:
                        cv_results_data = wf_set.tune_random(
                            resamples=cv,
                            param_info=wf_param_infos,
                            size=grid_levels,
                            metrics=metrics,
                            n_jobs=n_jobs,
                            # The run's seed: the same config draws the same
                            # candidates and picks the same winner each run.
                            seed=random_seed,
                        )
                        if not cv_results_data.results:
                            cv_results_data = None
                    except Exception as e:
                        logger.warning(f"Random search tuning failed: {e}")
                        cv_results_data = None

                elif has_tunable_params and tuning_method in ("tune_bayes", "bayes"):
                    # Bayesian optimization — WorkflowSet.tune_bayes() drives
                    # workflow-level parallel_map fan-out instead of this
                    # file's own sequential per-workflow loop.
                    max_iterations = int(tuning_config.get("max_iterations", 50))
                    bayes_control = build_bayes_control(tuning_config, max_iterations)
                    logger.info(
                        f"Running Bayesian optimization tuning (params={list(tune_param_info.keys())}, n_iter={max_iterations})..."
                    )
                    # Per-workflow filter: tune_param_info merges every
                    # configured model's tunable params, which mixes params
                    # across model TYPES in a multi-model set (see
                    # _per_workflow_param_info docstring). Passing the
                    # unfiltered merge previously made tune_bayes inject
                    # irrelevant kwargs into every workflow except (by luck)
                    # ones matching the last model type merged, failing every
                    # fold and silently dropping the workflow from
                    # cv_results_data. A workflow with no tunable params of its
                    # own gets an empty dict, which tune_bayes raises on —
                    # caught per-workflow by WorkflowSet's shared driver and
                    # dropped with a warning, same net effect as the old skip.
                    wf_param_infos = {
                        wf_id: (self._per_workflow_param_info(wf, models_config) or {})
                        for wf_id, wf in wf_set.workflows.items()
                    }
                    try:
                        cv_results_data = wf_set.tune_bayes(
                            resamples=cv,
                            param_info=wf_param_infos,
                            metrics=metrics,
                            control=bayes_control,
                            n_jobs=n_jobs,
                            # The run's seed: the same config draws the same
                            # candidates and picks the same winner each run.
                            seed=random_seed,
                        )
                        if not cv_results_data.results:
                            cv_results_data = None
                    except Exception as e:
                        logger.warning(f"Bayesian tuning failed: {e}")
                        cv_results_data = None

                elif has_tunable_params and tuning_method in (
                    "tune_race_anova",
                    "race_anova",
                ):
                    # Racing with ANOVA - tune each workflow individually
                    race_burn_in = int(tuning_config.get("race_burn_in", 4))
                    race_confidence = float(tuning_config.get("race_confidence", 0.05))
                    grid_levels = tuning_config.get("grid_levels", 10)
                    _max_total = max_grid_size if enforce_max_grid and max_grid_size > 0 else 0
                    # Auto-adjust burn_in if it's >= number of CV folds
                    n_cv_folds = len(cv) if cv is not None else 5
                    if race_burn_in >= n_cv_folds:
                        race_burn_in = max(1, n_cv_folds - 1)
                        logger.warning(
                            f"Racing burn_in adjusted to {race_burn_in} (must be < {n_cv_folds} CV folds)"
                        )
                    logger.info(
                        f"Running ANOVA racing tuning (burn_in={race_burn_in}, alpha={race_confidence}, params={list(tune_param_info.keys())})..."
                    )
                    race_control = build_race_control(race_burn_in, race_confidence)
                    # WorkflowSet.tune_race_anova() drives workflow-level
                    # parallel_map fan-out instead of this file's own
                    # sequential per-workflow loop. Per-workflow filter (see
                    # _per_workflow_param_info docstring): the grid must be
                    # built from THIS workflow's own model-type params too,
                    # not the multi-model merge, or the grid carries
                    # irrelevant columns for every other model type.
                    wf_param_infos = {}
                    wf_grids = {}
                    for wf_id, wf in wf_set.workflows.items():
                        wf_models = self._per_workflow_models(wf, models_config)
                        wf_param_info = self._extract_param_info(wf_models)
                        wf_param_infos[wf_id] = wf_param_info or {}
                        if wf_param_info:
                            wf_grid_df = self._build_tune_grid(
                                wf_models,
                                grid_levels,
                                max_total=_max_total,
                                param_info=wf_param_info,
                            )
                            wf_grids[wf_id] = wf_grid_df if wf_grid_df is not None else grid_levels
                        else:
                            wf_grids[wf_id] = grid_levels
                    try:
                        cv_results_data = wf_set.tune_race_anova(
                            resamples=cv,
                            grid=wf_grids,
                            param_info=wf_param_infos,
                            metrics=metrics,
                            control=race_control,
                            n_jobs=n_jobs,
                            # Seeds the race's fold shuffle; unseeded, the
                            # order (so the fits run and the winner) changed
                            # from run to run.
                            seed=random_seed,
                        )
                        if not cv_results_data.results:
                            cv_results_data = None
                    except Exception as e:
                        logger.warning(f"ANOVA racing failed: {e}")
                        cv_results_data = None

                elif has_tunable_params and tuning_method in (
                    "tune_race_win_loss",
                    "race_win_loss",
                ):
                    # Racing with win/loss - tune each workflow individually
                    race_burn_in = int(tuning_config.get("race_burn_in", 4))
                    race_min_margin = float(tuning_config.get("race_min_margin", 0.05))
                    grid_levels = tuning_config.get("grid_levels", 10)
                    _max_total = max_grid_size if enforce_max_grid and max_grid_size > 0 else 0
                    # Auto-adjust burn_in if it's >= number of CV folds
                    n_cv_folds = len(cv) if cv is not None else 5
                    if race_burn_in >= n_cv_folds:
                        race_burn_in = max(1, n_cv_folds - 1)
                        logger.warning(
                            f"Racing burn_in adjusted to {race_burn_in} (must be < {n_cv_folds} CV folds)"
                        )
                    logger.info(
                        f"Running win/loss racing tuning (burn_in={race_burn_in}, alpha={race_min_margin}, params={list(tune_param_info.keys())})..."
                    )
                    race_control = build_win_loss_race_control(tuning_config, race_burn_in)
                    # WorkflowSet.tune_race_win_loss() drives workflow-level
                    # parallel_map fan-out instead of this file's own
                    # sequential per-workflow loop. Per-workflow filter — see
                    # _per_workflow_param_info docstring (same fix as the
                    # ANOVA racing branch above).
                    wf_param_infos = {}
                    wf_grids = {}
                    for wf_id, wf in wf_set.workflows.items():
                        wf_models = self._per_workflow_models(wf, models_config)
                        wf_param_info = self._extract_param_info(wf_models)
                        wf_param_infos[wf_id] = wf_param_info or {}
                        if wf_param_info:
                            wf_grid_df = self._build_tune_grid(
                                wf_models,
                                grid_levels,
                                max_total=_max_total,
                                param_info=wf_param_info,
                            )
                            wf_grids[wf_id] = wf_grid_df if wf_grid_df is not None else grid_levels
                        else:
                            wf_grids[wf_id] = grid_levels
                    try:
                        cv_results_data = wf_set.tune_race_win_loss(
                            resamples=cv,
                            grid=wf_grids,
                            param_info=wf_param_infos,
                            metrics=metrics,
                            control=race_control,
                            n_jobs=n_jobs,
                            # Seeds the race's fold shuffle; unseeded, the
                            # order (so the fits run and the winner) changed
                            # from run to run.
                            seed=random_seed,
                        )
                        if not cv_results_data.results:
                            cv_results_data = None
                    except Exception as e:
                        logger.warning(f"Win/loss racing failed: {e}")
                        cv_results_data = None

                elif has_tunable_params and tuning_method in (
                    "tune_sim_anneal",
                    "sim_anneal",
                ):
                    # Simulated annealing - tune each workflow individually
                    sa_restart = tuning_config.get("sim_anneal_restart", True)
                    sa_cooling = float(tuning_config.get("sim_anneal_cooling", 0.9))
                    sa_max_iter = int(tuning_config.get("max_iterations", 50))
                    logger.info(
                        f"Running simulated annealing tuning (restart={sa_restart}, cooling={sa_cooling}, max_iter={sa_max_iter}, params={list(tune_param_info.keys())})..."
                    )
                    sa_control = build_sim_anneal_control(tuning_config, sa_max_iter, sa_cooling)
                    # WorkflowSet.tune_sim_anneal() drives workflow-level
                    # parallel_map fan-out instead of this file's own
                    # sequential per-workflow loop. Per-workflow filter — see
                    # _per_workflow_param_info docstring.
                    wf_param_infos = {
                        wf_id: (self._per_workflow_param_info(wf, models_config) or {})
                        for wf_id, wf in wf_set.workflows.items()
                    }
                    try:
                        cv_results_data = wf_set.tune_sim_anneal(
                            resamples=cv,
                            param_info=wf_param_infos,
                            metrics=metrics,
                            control=sa_control,
                            n_jobs=n_jobs,
                            # The run's seed: the same config draws the same
                            # candidates and picks the same winner each run.
                            seed=random_seed,
                        )
                        if not cv_results_data.results:
                            cv_results_data = None
                    except Exception as e:
                        logger.warning(f"Simulated annealing failed: {e}")
                        cv_results_data = None

                elif has_tunable_params and tuning_method in ("tune_genetic", "genetic"):
                    # Genetic algorithm - tune each workflow individually
                    ga_pop_size = int(tuning_config.get("genetic_population_size", 50))
                    ga_max_gen = int(tuning_config.get("max_iterations", 25))
                    logger.info(
                        f"Running genetic algorithm tuning (pop_size={ga_pop_size}, generations={ga_max_gen}, params={list(tune_param_info.keys())})..."
                    )
                    ga_control = build_genetic_control(tuning_config, verbose)
                    # WorkflowSet.tune_genetic() drives workflow-level
                    # parallel_map fan-out instead of this file's own
                    # sequential per-workflow loop. Per-workflow filter — see
                    # _per_workflow_param_info docstring.
                    wf_param_infos = {
                        wf_id: (self._per_workflow_param_info(wf, models_config) or {})
                        for wf_id, wf in wf_set.workflows.items()
                    }
                    try:
                        cv_results_data = wf_set.tune_genetic(
                            resamples=cv,
                            param_info=wf_param_infos,
                            metrics=metrics,
                            control=ga_control,
                            n_jobs=n_jobs,
                            # The run's seed: the same config draws the same
                            # candidates and picks the same winner each run.
                            seed=random_seed,
                        )
                        if not cv_results_data.results:
                            cv_results_data = None
                    except Exception as e:
                        logger.warning(f"Genetic algorithm failed: {e}")
                        cv_results_data = None

                else:
                    # GAP-02 sibling: distinguish "no tuning requested" from
                    # "tuning requested but the method is unrecognized". The
                    # latter previously fell through here and ran an UNTUNED
                    # fit silently while the UI implied tuning. Surface it.
                    _KNOWN_TUNING_METHODS = {
                        "none",
                        "",
                        None,
                        "tune_grid",
                        "grid",
                        "tune_random",
                        "random",
                        "tune_bayes",
                        "bayes",
                        "tune_race_anova",
                        "race_anova",
                        "tune_race_win_loss",
                        "race_win_loss",
                        "tune_sim_anneal",
                        "sim_anneal",
                        "tune_genetic",
                        "genetic",
                    }
                    if has_tunable_params and tuning_method not in _KNOWN_TUNING_METHODS:
                        msg = (
                            f"Unrecognized tuning method '{tuning_method}'. "
                            f"Tunable parameters were configured but no tuning was "
                            f"performed. Valid methods: tune_grid, tune_random, "
                            f"tune_bayes, tune_race_anova, tune_race_win_loss, "
                            f"tune_sim_anneal, tune_genetic."
                        )
                        logger.warning(msg)
                        workflow_errors.append({"wflow_id": "tuning", "error": msg})

                    # Simple CV evaluation without tuning
                    cv_results_data = wf_set.fit_resamples(
                        resamples=cv,
                        metrics=metrics,
                        control=control,
                        verbose=verbose,
                        show_progress=show_progress,
                        suppress_warnings=suppress_warnings,
                        n_jobs=n_jobs,
                    )
        except Exception as e:
            logger.warning(f"Cross-validation failed (continuing with train/test results): {e}")
            traceback.print_exc()

    # BE-1: finalize tuned workflows.  Tuning above only produced
    # cross-validated tune results; the workflows persisted/extracted
    # below were fit with UNTUNED defaults.  Apply select_best ->
    # finalize_workflow -> refit so the persisted model and its
    # outputs/coefficients/stats reflect the chosen hyperparameters.
    if (
        tuning_active
        and fit_mode == "nested"
        and has_group
        and hasattr(results, "extract_outputs")
        and isinstance(cv_results_data, (_TuneResultsCollection, WorkflowSetResults))
    ):
        # Nested path: the per-group models above were fitted before tuning ran,
        # with default hyperparameters. Refit the tuned workflows per group with
        # the selected values so every tab shows the model the Tuning tab names.
        self.on_progress(79, "Refitting per-group models with tuned hyperparameters...")
        finalize_metric = self._resolve_primary_metric(self.config.get("metrics", {}))
        tuned_workflows = []
        for entry in cv_results_data.results:
            wf_id = entry.get("wflow_id")
            tune_result = entry.get("tune_results")
            if not wf_id or wf_id not in wf_set.workflows:
                continue
            if tune_result is None or not hasattr(tune_result, "select_best"):
                continue
            try:
                best_params = tune_result.select_best(finalize_metric)
                if not best_params:
                    continue
                tuned_workflows.append(
                    (wf_id, finalize_workflow(wf_set.workflows[wf_id], best_params))
                )
            except Exception as e:
                msg = (
                    f"The tuned hyperparameters could not be applied to '{wf_id}' "
                    f"({e}); its per-group models use default hyperparameters."
                )
                logger.warning(msg)
                workflow_errors.append({"wflow_id": wf_id, "error": msg})
        if tuned_workflows:
            try:
                tuned_results = _fit_nested_set(
                    WorkflowSet.from_workflows(tuned_workflows),
                    79,
                    "Refitting per-group models with tuned hyperparameters...",
                )
                tuned_by_id = {r.get("wflow_id"): r for r in tuned_results.results}
                results.results = [tuned_by_id.get(r.get("wflow_id"), r) for r in results.results]
                for wf_id, final_wf in tuned_workflows:
                    wf_set.workflows[wf_id] = final_wf
                self._add_run_warning(
                    "Hyperparameters were tuned once on folds pooled across all groups "
                    "(training rows only), and the selected values were applied to "
                    "every group's model."
                )
            except Exception as e:
                msg = (
                    f"Refitting the per-group models with tuned hyperparameters failed ({e}); "
                    "they use default hyperparameters."
                )
                logger.warning(msg)
                traceback.print_exc()
                workflow_errors.append({"wflow_id": "tuning", "error": msg})
    elif (
        tuning_active
        and not hasattr(results, "extract_outputs")  # standard (non-nested) path
        and isinstance(cv_results_data, (_TuneResultsCollection, WorkflowSetResults))
    ):
        self.on_progress(79, "Finalizing tuned models with best hyperparameters...")
        try:
            finalize_metric = self._resolve_primary_metric(self.config.get("metrics", {}))
            outputs, coefficients, stats, model_stats = self._finalize_tuned_workflows(
                cv_results_data=cv_results_data,
                wf_set=wf_set,
                train_data=train_data,
                test_data=test_data,
                metric=finalize_metric,
                outputs=outputs,
                coefficients=coefficients,
                stats=stats,
                model_stats=model_stats,
                has_group=has_group,
                group_column=group_column,
                workflow_errors=workflow_errors,
            )
        except Exception as e:
            logger.warning(f"Tuned-workflow finalization failed (keeping untuned fit): {e}")
            traceback.print_exc()

    return {
        "coefficients": coefficients,
        "cv_fold_metrics": cv_fold_metrics,
        "cv_results": cv_results,
        "cv_results_data": cv_results_data,
        "fitted_workflows": fitted_workflows if _fitted_workflows_bound else None,
        "fitted_workflows_bound": _fitted_workflows_bound,
        "has_tunable_params": has_tunable_params,
        "model_stats": model_stats,
        "outputs": outputs,
        "ranked_results": ranked_results,
        "results": results,
        "run_cv": run_cv,
        "stats": stats,
        "test_data": test_data,
        "tuning_method": tuning_method,
    }
