"""Assemble WorkflowExecutor.execute's result dictionary.

Extracted from the tail of ``execute`` (outputs, metrics, conformal, SHAP).
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from services.postprocessor_payload import adjust_output_records
from services.shap_availability import (
    NESTED_SHAP_MAX_GROUPS,
    NO_TEST_ROWS_REASON,
    ROW_GROUP_FIELD,
    shap_unavailable_reason,
)

try:  # pragma: no cover - same optional import as workflow_executor
    from py_interpret.shap_engine import ShapEngine

    SHAP_AVAILABLE = True
except ImportError:  # pragma: no cover
    SHAP_AVAILABLE = False


def _submitted_config(config: Any) -> Optional[Dict[str, Any]]:
    """A JSON-safe copy of the submitted workflow configuration, or None.

    Private keys (leading underscore) are left out. A configuration that
    cannot be written as JSON is not stored; the run itself is unaffected.
    """
    if not isinstance(config, dict):
        return None
    try:
        public = {key: value for key, value in config.items() if not str(key).startswith("_")}
        return json.loads(json.dumps(public, default=str))
    except (TypeError, ValueError):
        return None


def _tag_explained_rows(
    shap_df: pd.DataFrame,
    explained: pd.DataFrame,
    group_column,
    date_column,
) -> pd.DataFrame:
    """Record the panel group (and date) of each explained test row.

    ``observation_id`` is the row's position in ``explained``. A pooled model
    (global fit, or a standard fit on panel data) is explained on a sample of
    every group's test rows; the row group lets the SHAP routes show a
    group's own rows. ShapEngine only copies a column literally named "date",
    so another date column is copied here.
    """
    if "observation_id" not in shap_df.columns:
        return shap_df
    positions = pd.to_numeric(shap_df["observation_id"], errors="coerce")
    n_rows = len(explained)

    def _at(values):
        return [values[int(i)] if i == i and 0 <= int(i) < n_rows else None for i in positions]

    if group_column and group_column in explained.columns:
        groups = explained[group_column].astype(str).tolist()
        shap_df[ROW_GROUP_FIELD] = _at(groups)
    if "date" not in shap_df.columns and date_column and date_column in explained.columns:
        shap_df["date"] = _at(explained[date_column].tolist())
    return shap_df


# Rows of the test set a run explains, and the background rows SHAP averages over.
SHAP_RUN_SAMPLE = 100
SHAP_BACKGROUND = 50


def shap_run_sample(test_data: pd.DataFrame) -> pd.DataFrame:
    """The test rows a run explains: all of them, or a 100-row seed-42 sample."""
    if len(test_data) > SHAP_RUN_SAMPLE:
        return test_data.sample(n=SHAP_RUN_SAMPLE, random_state=42)
    return test_data


def _model_rows(wf_fit, rows: pd.DataFrame, context: Optional[pd.DataFrame] = None):
    """``rows`` as the fitted model sees them: ``(model_rows, raw_rows)``.

    A recipe workflow's model was fitted on baked rows, so the rows are baked
    with the workflow's own recipe first; a formula workflow's rows go as they
    are (forge handles them). Recipes with history steps (lags, rolling
    windows) bake with the fit's training rows prepended, as ``predict`` does,
    and over ``context`` (the frame ``rows`` were drawn from) so a sampled
    row's lags come from its real predecessors. ``raw_rows`` are the rows of
    ``rows`` that survived the bake, in the same order as ``model_rows``.
    """
    from py_recipes.recipe import PreparedRecipe

    pre = getattr(wf_fit, "pre", None)
    if not isinstance(pre, PreparedRecipe):
        return rows, rows
    from py_workflows.history_bake import bake_with_history, recipe_needs_history

    history = getattr(wf_fit, "_raw_training_data", None) if recipe_needs_history(pre) else None
    if history is not None:
        frame = rows
        if (
            context is not None
            and context.index.is_unique
            and rows.index.is_unique
            and rows.index.isin(context.index).all()
        ):
            frame = context
        baked = bake_with_history(pre, frame, history)
    else:
        frame = rows
        baked = pre.bake(rows)
        if len(baked) == len(rows):
            baked.index = rows.index
    if not baked.index.is_unique or not baked.index.isin(frame.index).all():
        raise ValueError(
            "the workflow's recipe changed the rows, so its output cannot be matched "
            "to the test rows"
        )
    kept = [label for label in rows.index if label in baked.index]
    if not kept:
        raise ValueError("the workflow's recipe left none of the test rows to explain")
    return baked.loc[kept], rows.loc[kept]


def explain_workflow_rows(
    wf_fit,
    rows: pd.DataFrame,
    context: Optional[pd.DataFrame] = None,
    background_size: int = 50,
):
    """SHAP rows of a fitted workflow on ``rows``: ``(shap_df, explained_rows)``.

    The rows go through the workflow's recipe first (see ``_model_rows``), so a
    model fitted on recipe-made columns (lags and the like) is explained on
    those columns. ``explained_rows`` are the raw rows the values describe;
    ``observation_id`` is the position in it.
    """
    model_rows, raw_rows = _model_rows(wf_fit, rows, context)
    shap_df = ShapEngine.explain(
        wf_fit.fit,
        model_rows,
        method="auto",
        background_size=min(background_size, len(model_rows)),
    )
    return shap_df, raw_rows


def explain_fit_rows(
    wf_id: str,
    wf_fit,
    rows: pd.DataFrame,
    group_column,
    date_column,
    context: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """SHAP rows of one fitted workflow on ``rows``, tagged with its id.

    The one step both the run and "compute SHAP now" use for a model fitted
    once (a standard fit, or a global fit on panel data), so values computed
    later are the ones the run itself would have saved. ``context`` is the
    test frame ``rows`` were sampled from (lag context for recipe steps).
    """
    shap_df, explained = explain_workflow_rows(wf_fit, rows, context, SHAP_BACKGROUND)
    shap_df = _tag_explained_rows(shap_df, explained, group_column, date_column)
    shap_df["wflow_id"] = wf_id
    shap_df["model_id"] = wf_id
    return shap_df


def _selected_tune_configs(cv_results_data, metric: str) -> Dict[str, str]:
    """wflow_id -> the ``.config`` that ``select_best(metric)`` picks.

    That is the configuration the run refits as the tuned model
    (``WorkflowExecutor._finalize_tuned_workflows`` calls ``select_best`` with
    the same metric, and ``select_best`` reads ``show_best(metric, n=1)``).
    Workflows with a single configuration, or whose tuning results cannot
    rank, are left out.
    """
    selected: Dict[str, str] = {}
    for entry in getattr(cv_results_data, "results", None) or []:
        if not isinstance(entry, dict):
            continue
        wf_id = entry.get("wflow_id")
        tune_results = entry.get("tune_results")
        if not wf_id or tune_results is None or not hasattr(tune_results, "show_best"):
            continue
        grid = getattr(tune_results, "grid", None)
        if not isinstance(grid, pd.DataFrame) or ".config" not in grid.columns:
            continue
        if grid[".config"].nunique() < 2:
            continue
        try:
            best = tune_results.show_best(metric, n=1)
        except Exception:  # noqa: BLE001 - no ranking means no selection
            continue
        if isinstance(best, pd.DataFrame) and len(best) and ".config" in best.columns:
            selected[str(wf_id)] = str(best[".config"].iloc[0])
    return selected


def _selected_config_summary(fold_df, wf_id: str, config: str):
    """Mean/std per (group, metric) over the folds of one tuned configuration.

    Same aggregation as ``collect_metrics(summarize=True)`` (mean and sample
    std of the fold values), restricted to the selected configuration so the
    CV score is that model's, not an average over every candidate.
    Returns None when the fold frame has no rows of that configuration.
    """
    if fold_df is None or len(fold_df) == 0 or ".config" not in fold_df.columns:
        return None
    rows = fold_df[
        (fold_df["wflow_id"].astype(str) == wf_id) & (fold_df[".config"].astype(str) == config)
    ]
    if len(rows) == 0:
        return None
    rows = rows.assign(value=pd.to_numeric(rows["value"], errors="coerce"))
    keys = ["metric"]
    if "group" in rows.columns and rows["group"].notna().any():
        keys = ["group", "metric"]
    return rows.groupby(keys, dropna=False)["value"].agg(mean="mean", std="std").reset_index()


def _model_id_by_workflow(outputs, stats) -> Dict[str, str]:
    """Map wflow_id -> the model_id the run's outputs (then stats) carry.

    Outputs win: they are what the Model Details selector keys on. A standard
    or global fit keys its rows by the bare wflow_id, a nested fit by
    ``"<wflow_id> | <model>"``.
    """
    id_by_wf: Dict[str, str] = {}
    for rows in (outputs, stats):
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            wf_id = row.get("wflow_id")
            model_id = row.get("model_id")
            if isinstance(wf_id, str) and wf_id and isinstance(model_id, str) and model_id:
                id_by_wf.setdefault(wf_id, model_id)
    return id_by_wf


def _model_id_for_workflow(wf_id: str, model_type: str, id_by_wf: Dict[str, str]) -> str:
    """The model_id CV rows of ``wf_id`` should carry (falls back to "wf | type")."""
    known = id_by_wf.get(wf_id)
    if known:
        return known
    return f"{wf_id} | {model_type}" if model_type else wf_id


def serialize_execution_results(
    self,
    *,
    coefficients,
    cv_fold_metrics,
    cv_results,
    cv_results_data,
    fit_mode,
    fitted_workflows_bound,
    fitted_workflows_value,
    formulas,
    group_column,
    has_group,
    has_tunable_params,
    model_stats,
    models,
    outputs,
    ranked_results,
    recipes,
    results,
    run_cv,
    stats,
    test_data,
    tuning_method,
    use_recipes,
    wf_set,
    workflow_errors,
):
    """Turn a fitted workflow set into the dashboard result dict.

    ``fitted_workflows`` is bound only when the fit path assigned it, so
    ``locals().get("fitted_workflows")`` still means "standard fits exist".
    """
    # Lazy: workflow_executor imports this module. Helpers stay on that module.
    from services import workflow_executor as _executor

    _align_truth_to_conformal = _executor._align_truth_to_conformal
    _collect_fold_level_metrics_safe = _executor._collect_fold_level_metrics_safe
    _collect_metrics_safe = _executor._collect_metrics_safe
    _collect_selected_features = _executor._collect_selected_features
    _compute_interval_calibration = _executor._compute_interval_calibration
    _conformal_value_columns = _executor._conformal_value_columns
    _extract_hyperparameters = _executor._extract_hyperparameters
    coefficient_records = _executor.coefficient_records
    compose_model_id = _executor.compose_model_id
    frame_records = _executor.frame_records
    logger = _executor.logger
    serialize_tune_landscape = _executor.serialize_tune_landscape
    if fitted_workflows_bound:
        fitted_workflows = fitted_workflows_value

    self.on_progress(80, "Extracting outputs...")

    # Check if results have extract_outputs (WorkflowSetNestedResults)
    if hasattr(results, "extract_outputs"):
        try:
            self.on_progress(82, "Extracting outputs, coefficients, and stats...")
            outputs_df, coefs_df, stats_df = results.extract_outputs()

            # Convert DataFrames to list of dicts
            # Note: model_id should NOT include group - group is a separate field for filtering
            if outputs_df is not None and len(outputs_df) > 0:
                # Ensure group column is string for frontend compatibility
                if "group" in outputs_df.columns:
                    outputs_df["group"] = outputs_df["group"].astype(str)
                # Add model_id for frontend compatibility (without group in the id)
                if "model_id" not in outputs_df.columns:
                    outputs_df["model_id"] = compose_model_id(outputs_df)
                outputs = frame_records(outputs_df)
                logger.info(f"Extracted {len(outputs)} output rows")

            if coefs_df is not None and len(coefs_df) > 0:
                # Ensure group column is string for frontend compatibility
                if "group" in coefs_df.columns:
                    coefs_df["group"] = coefs_df["group"].astype(str)
                # Add model_id for frontend compatibility (without group in the id)
                if "model_id" not in coefs_df.columns:
                    coefs_df["model_id"] = compose_model_id(coefs_df)
                coefficients = coefficient_records(coefs_df)
                logger.info(f"Extracted {len(coefficients)} coefficient rows")

            if stats_df is not None and len(stats_df) > 0:
                # Ensure group column is string for frontend compatibility
                if "group" in stats_df.columns:
                    stats_df["group"] = stats_df["group"].astype(str)
                # Add model_id for frontend compatibility (without group in the id)
                if "model_id" not in stats_df.columns:
                    stats_df["model_id"] = compose_model_id(stats_df)

                # Inject hyperparameters from fitted workflows (prefer fitted over unfitted)
                # For nested fits, _fitted_workflows has composite keys like "wf_id__group"
                # and also plain keys. Only use plain keys to avoid group-suffixed entries.
                hp_frames = []
                hp_sources = (
                    self._fitted_workflows
                    if self._fitted_workflows
                    else (wf_set.workflows if wf_set is not None else {})
                )
                hp_seen_wf_ids = set()
                for wf_id_hp, wf_hp in hp_sources.items():
                    # Skip composite keys (e.g. "Recipe 1_Linear Regression__Algeria")
                    # to avoid duplicating hp rows per group
                    if "__" in wf_id_hp and wf_id_hp.split("__")[0] in hp_sources:
                        continue
                    # Strip group suffix if only composite keys exist (no plain key)
                    plain_wf_id = wf_id_hp.split("__")[0] if "__" in wf_id_hp else wf_id_hp
                    if plain_wf_id in hp_seen_wf_ids:
                        continue
                    hp_seen_wf_ids.add(plain_wf_id)
                    try:
                        hp_rows = _extract_hyperparameters(
                            wf_hp,
                            model_id=plain_wf_id,
                            wflow_id=plain_wf_id,
                        )
                        if hp_rows:
                            hp_frames.append(pd.DataFrame(hp_rows))
                    except Exception as e:
                        logger.debug(f"Could not extract hyperparams for {plain_wf_id}: {e}")
                if hp_frames:
                    hp_df = pd.concat(hp_frames, ignore_index=True)
                    # Match model_id column format used above
                    if "model" in hp_df.columns:
                        hp_df["model_id"] = compose_model_id(hp_df)
                    # For nested/grouped results, replicate hp rows for each group
                    # so the frontend can associate hp data with each group's entry
                    if "group" in stats_df.columns and "group" not in hp_df.columns:
                        unique_groups = stats_df["group"].dropna().unique()
                        if len(unique_groups) > 0:
                            replicated = []
                            for grp in unique_groups:
                                grp_hp = hp_df.copy()
                                grp_hp["group"] = str(grp)
                                replicated.append(grp_hp)
                            hp_df = pd.concat(replicated, ignore_index=True)
                    stats_df = pd.concat([stats_df, hp_df], ignore_index=True)

                stats = frame_records(stats_df)
                model_stats = stats  # Use stats as model_stats too
                logger.info(f"Extracted {len(stats)} stats rows")

        except Exception as e:
            logger.warning(f"Could not extract outputs: {e}")
            traceback.print_exc()

    else:
        # Fallback for WorkflowSetResults (CV results without extract_outputs)
        # Collect predictions/outputs
        if hasattr(results, "collect_predictions"):
            try:
                preds_df = results.collect_predictions()
                if preds_df is not None and len(preds_df) > 0:
                    outputs = preds_df.to_dict("records")
            except Exception as e:
                logger.warning(f"Could not collect predictions: {e}")

    self.on_progress(85, "Collecting metrics...")

    # Collect metrics if not already populated
    if not model_stats and hasattr(results, "collect_metrics"):
        try:
            # Check if this is nested results (has by_group parameter)
            import inspect

            sig = inspect.signature(results.collect_metrics)
            if "by_group" in sig.parameters:
                # Nested results - get per-group metrics
                metrics_df = results.collect_metrics(by_group=True, summarize=True)
            else:
                # Regular results
                metrics_df = results.collect_metrics(summarize=True)

            if metrics_df is not None and len(metrics_df) > 0:
                # Add model_id so frontend can match CV rows to their model.
                # Pattern: "wflow_id | model_type" (same as extract_outputs path).
                if "model_id" not in metrics_df.columns:

                    def _make_model_id(row):
                        wf_id_val = row.get("wflow_id", "")
                        model_type_val = row.get("model", "")
                        if (
                            not model_type_val
                            and wf_set is not None
                            and hasattr(wf_set, "workflows")
                        ):
                            wf_obj = wf_set.workflows.get(wf_id_val)
                            if wf_obj is not None:
                                spec = getattr(wf_obj, "spec", None)
                                if spec is not None:
                                    model_type_val = getattr(spec, "model_type", "")
                        return f"{wf_id_val} | {model_type_val}" if model_type_val else wf_id_val

                    metrics_df["model_id"] = metrics_df.apply(_make_model_id, axis=1)
                model_stats = metrics_df.to_dict("records")
        except Exception as e:
            logger.warning(f"Could not collect metrics: {e}")

    self.on_progress(90, "Formatting results...")

    # Get ranked results for summary (from TRAIN/TEST results).
    #
    # Misrepresentation fix (findings 05#2, 21#2): the train/test ranking
    # from `results.rank_results()` is NOT cross-validation output — it is
    # single in-sample/holdout diagnostics (n_leaves, breusch_pagan_p,
    # r_squared, ...).  Previously it was stored under `cv_results`, so a
    # run where genuine CV produced ZERO metrics still surfaced 20 rows of
    # train diagnostics under the cv_results field, presenting a failed CV
    # as a successful one.  It now goes to its own `ranked_results` field;
    # `cv_results` is populated ONLY from real fold-level resampling output
    # below (and stays empty when no CV ran).
    if hasattr(results, "rank_results"):
        try:
            # Use primary metric from configuration for ranking
            primary_metric = self._resolve_primary_metric(self.config.get("metrics", {}))

            # Check if this is nested results (has by_group parameter)
            import inspect

            sig = inspect.signature(results.rank_results)
            if "by_group" in sig.parameters:
                # Nested results - get per-group rankings
                ranked_df = results.rank_results(metric=primary_metric, by_group=True, n=20)
            else:
                # Regular results
                ranked_df = results.rank_results(metric=primary_metric, n=20)

            if ranked_df is not None and len(ranked_df) > 0:
                ranked_results = ranked_df.to_dict("records")
        except Exception as e:
            logger.warning(f"Could not rank results: {e}")

    # If CV was run, merge CV metrics into model_stats so the
    # frontend can display them in the Model Comparison dashboard.
    if cv_results_data is not None and hasattr(cv_results_data, "collect_metrics"):
        # CV rows reuse the model_id the fit rows of the same workflow carry,
        # so the selected model finds its CV summary and per-fold series.
        id_by_wf = _model_id_by_workflow(outputs, stats)

        # A tuned workflow's CV score and fold series are those of the
        # configuration the run selects and refits, not a mix of every
        # candidate configuration.
        selected_configs: Dict[str, str] = {}
        if has_tunable_params:
            try:
                selected_configs = _selected_tune_configs(
                    cv_results_data,
                    self._resolve_primary_metric(self.config.get("metrics", {})),
                )
            except Exception as e:
                logger.warning(f"Could not resolve the selected tuning configurations: {e}")
        try:
            fold_df = _collect_fold_level_metrics_safe(cv_results_data)
        except Exception as e:
            fold_df = None
            logger.warning(f"Could not collect per-fold CV metrics: {e}")
        selected_summaries = {}
        for _wf_id, _config in selected_configs.items():
            _summary = _selected_config_summary(fold_df, _wf_id, _config)
            if _summary is not None:
                selected_summaries[_wf_id] = _summary

        try:
            cv_metrics_df = _collect_metrics_safe(cv_results_data)
            if cv_metrics_df is not None and len(cv_metrics_df) > 0:
                # Genuine fold-level resampling output -> cv_results.
                cv_results = cv_metrics_df.to_dict("records")
                cv_stat_rows = []
                summary_rows = []
                for _, row in cv_metrics_df.iterrows():
                    wf_id = row.get("wflow_id", "")
                    if str(wf_id) in selected_summaries:
                        continue  # replaced by the selected configuration below
                    row_config = row.get(".config")
                    if (
                        str(wf_id) in selected_configs
                        and row_config is not None
                        and not (isinstance(row_config, float) and np.isnan(row_config))
                        and str(row_config) != selected_configs[str(wf_id)]
                    ):
                        continue
                    summary_rows.append(
                        (
                            wf_id,
                            row.get("metric", ""),
                            row.get("mean"),
                            row.get("std"),
                            row.get("group"),
                        )
                    )
                for _wf_id, _summary in selected_summaries.items():
                    for _, srow in _summary.iterrows():
                        summary_rows.append(
                            (_wf_id, srow["metric"], srow["mean"], srow["std"], srow.get("group"))
                        )
                for wf_id, metric_name, mean_val, std_val, grp in summary_rows:
                    if grp is not None and isinstance(grp, float) and np.isnan(grp):
                        grp = None

                    # Look up model type from the workflow set.
                    # Workflow stores the spec as .spec (not ._model).
                    model_type = ""
                    if wf_set is not None and hasattr(wf_set, "workflows"):
                        wf_obj = wf_set.workflows.get(wf_id)
                        if wf_obj is not None:
                            spec = getattr(wf_obj, "spec", None)
                            if spec is not None:
                                model_type = getattr(spec, "model_type", "")

                    # Same model_id the outputs carry for this workflow
                    # (bare wflow_id for standard/global fits,
                    # "wflow_id | model_type" for nested fits).
                    full_model_id = _model_id_for_workflow(wf_id, model_type, id_by_wf)
                    base = {
                        "model_id": full_model_id,
                        "wflow_id": wf_id,
                        "model": model_type,
                    }
                    if grp is not None:
                        base["group"] = str(grp)

                    # Add the mean value entry
                    if mean_val is not None and not (
                        isinstance(mean_val, float) and np.isnan(mean_val)
                    ):
                        cv_stat_rows.append(
                            {
                                **base,
                                "metric": metric_name,
                                "value": float(mean_val),
                                "split": "cv",
                            }
                        )
                    # Add the std entry
                    if std_val is not None and not (
                        isinstance(std_val, float) and np.isnan(std_val)
                    ):
                        cv_stat_rows.append(
                            {
                                **base,
                                "metric": f"{metric_name}_std",
                                "value": float(std_val),
                                "split": "cv",
                            }
                        )

                if cv_stat_rows:
                    model_stats = list(model_stats) + cv_stat_rows
                    stats = list(stats) + cv_stat_rows
                    logger.info(
                        f"Merged {len(cv_stat_rows)} CV metric entries into model_stats and stats"
                    )
        except Exception as e:
            logger.warning(f"Could not collect CV metrics: {e}")

        # HONESTY HOLD (I9): persist GENUINE per-fold CV series so the
        # leaderboard can draw real sparkline trajectories. The block
        # above stores only the summarized mean/std (per-fold detail is
        # gone). Here we re-collect the UN-summarized fold-level frame
        # and emit one row per (model, group, metric, fold) -- never an
        # average, never an interpolation. When no genuine fold-level
        # data exists, cv_fold_metrics stays empty and the sparkline
        # stays an explicit "pending" downstream.
        try:
            if fold_df is not None and len(fold_df) > 0:
                # Map wflow_id -> model_type; the model_id itself comes from
                # the outputs (same rule as the summarized path above).
                model_type_by_wf = {}
                if wf_set is not None and hasattr(wf_set, "workflows"):
                    for _wf_id, _wf_obj in wf_set.workflows.items():
                        _spec = getattr(_wf_obj, "spec", None)
                        model_type_by_wf[_wf_id] = (
                            getattr(_spec, "model_type", "") if _spec is not None else ""
                        )
                fold_windows = getattr(self, "_cv_fold_windows", None) or {}
                for _, frow in fold_df.iterrows():
                    wf_id = frow.get("wflow_id", "")
                    metric_name = frow.get("metric", "")
                    fold_label = frow.get("fold")
                    val = frow.get("value")
                    grp = frow.get("group")
                    cfg = frow.get(".config")
                    if val is None or (isinstance(val, float) and np.isnan(val)):
                        continue
                    model_type = model_type_by_wf.get(wf_id, "")
                    full_model_id = _model_id_for_workflow(wf_id, model_type, id_by_wf)
                    entry = {
                        "model_id": full_model_id,
                        "wflow_id": wf_id,
                        "model": model_type,
                        "metric": metric_name,
                        "fold": (str(fold_label) if fold_label is not None else None),
                        "value": float(val),
                    }
                    if grp is not None and not (isinstance(grp, float) and np.isnan(grp)):
                        entry["group"] = str(grp)
                    elif entry["fold"] in fold_windows:
                        # Whole-dataset folds: the rows each fold was scored on.
                        entry.update(fold_windows[entry["fold"]])
                    if cfg is not None and not (isinstance(cfg, float) and np.isnan(cfg)):
                        entry["config"] = str(cfg)
                        if str(wf_id) in selected_configs:
                            # The configuration the tuned model was refitted with.
                            entry["selected"] = str(cfg) == selected_configs[str(wf_id)]
                    cv_fold_metrics.append(entry)
                if cv_fold_metrics:
                    logger.info(
                        f"Collected {len(cv_fold_metrics)} genuine per-fold "
                        f"CV metric rows for leaderboard sparklines"
                    )
        except Exception as e:
            logger.warning(f"Could not collect per-fold CV metrics: {e}")

    # Serialize tune landscape for hyperparameter visualisation
    tune_landscape = None
    if has_tunable_params and cv_results_data is not None:
        _primary_metric = self._resolve_primary_metric(self.config.get("metrics", {}))
        logger.info(
            f"Attempting tune landscape serialization: "
            f"cv_results_data type={type(cv_results_data).__name__}, "
            f"primary_metric={_primary_metric}"
        )
        tune_landscape = serialize_tune_landscape(cv_results_data, primary_metric=_primary_metric)
        if tune_landscape:
            logger.info(
                f"Serialized tune landscape: "
                f"{len(tune_landscape.get('combinations', []))} combinations"
            )
        else:
            logger.warning("serialize_tune_landscape returned None")
    else:
        logger.debug(
            f"Skipping tune landscape: has_tunable_params={has_tunable_params}, "
            f"cv_results_data={'None' if cv_results_data is None else type(cv_results_data).__name__}"
        )

    # Generate conformal prediction intervals if requested
    conformal_predictions = []
    # R1: per-(model, alpha) interval-calibration records, computed from
    # real yardstick metrics on the run's real intervals + truth. Stays
    # empty (-> None in the result) unless conformal intervals run.
    calibration_records: List[Dict[str, Any]] = []
    conformal_target_col = self.config.get("column_roles", {}).get("target") or self.config.get(
        "column_roles", {}
    ).get("outcome")
    execution_config = self.config.get("execution", {})
    generate_conformal = execution_config.get("conformal_intervals", False)
    conformal_method = execution_config.get("conformal_method", "auto")
    # GAP-06: support a multi-alpha conformal sweep. The frontend may send
    # either a single `conformal_alpha` (legacy) or a list of alphas via
    # `conformal_alphas` (e.g. [0.05, 0.1, 0.2] as in notebook 06). Each
    # output row is tagged with the `alpha` it was generated at so the
    # dashboard can render nested coverage bands.
    conformal_alphas = self._resolve_conformal_alphas(execution_config)

    if generate_conformal and test_data is not None and len(test_data) > 0:
        self.on_progress(95, "Generating conformal prediction intervals...")

        conformal_failures: Dict[str, str] = {}
        try:

            def _conformal_model_id(wf_id_val):
                """Build full model_id matching extract_outputs pattern."""
                model_type_val = ""
                if wf_set is not None and hasattr(wf_set, "workflows"):
                    wf_obj = wf_set.workflows.get(wf_id_val)
                    if wf_obj is not None:
                        spec = getattr(wf_obj, "spec", None)
                        if spec is not None:
                            model_type_val = getattr(spec, "model_type", "")
                return f"{wf_id_val} | {model_type_val}" if model_type_val else wf_id_val

            def _conformal_for(fit_obj, wf_id_val):
                """Run conformal_predict for every alpha in the sweep.

                Each per-alpha frame is tagged with `alpha`, `wflow_id`
                and `model_id`. A failure at one alpha is logged and
                skipped without aborting the remaining alphas.
                """
                for a in conformal_alphas:
                    try:
                        cdf = fit_obj.conformal_predict(
                            test_data,
                            alpha=a,
                            method=conformal_method,
                        )
                        cdf = cdf.copy()
                        cdf["alpha"] = a
                        cdf["wflow_id"] = wf_id_val
                        model_id_val = _conformal_model_id(wf_id_val)
                        cdf["model_id"] = model_id_val

                        # R1: attach the REAL truth and compute genuine
                        # interval-calibration metrics (yardstick) for
                        # this (model, alpha) frame. The conformal route
                        # and the calibration chart both read normalised
                        # keys (actual/prediction/lower/upper), so mirror
                        # the library's `.pred*` columns onto them.
                        truth = _align_truth_to_conformal(
                            cdf,
                            test_data,
                            conformal_target_col,
                            group_column=group_column,
                        )
                        if truth is not None:
                            cdf["actual"] = truth
                        cols = _conformal_value_columns(cdf)
                        if cols is not None:
                            pred_c, lower_c, upper_c = cols
                            # Normalised aliases for the conformal route
                            # (reads prediction/lower/upper) + the
                            # calibration chart (reads conf_lo/conf_hi).
                            if pred_c in cdf.columns:
                                cdf["prediction"] = cdf[pred_c]
                            cdf["lower"] = cdf[lower_c]
                            cdf["upper"] = cdf[upper_c]
                            cdf["conf_lo"] = cdf[lower_c]
                            cdf["conf_hi"] = cdf[upper_c]
                        if truth is not None:
                            record = _compute_interval_calibration(
                                cdf, truth, a, model_id_val, wf_id_val
                            )
                            if record is not None:
                                calibration_records.append(record)

                        conformal_predictions.append(cdf)
                    except Exception as e:
                        logger.warning(
                            f"Could not generate conformal predictions for "
                            f"{wf_id_val} at alpha={a}: {e}"
                        )
                        conformal_failures.setdefault(wf_id_val, str(e) or type(e).__name__)

            if fit_mode == "nested" and has_group:
                # B2: nested workflow — call conformal_predict on each
                # NestedWorkflowFit (it splits per group internally). The
                # previous guard checked results.group_fits (never present)
                # and iterated results._nested_fits (never set), so nested
                # conformal fell through to the standard branch and raised
                # UnboundLocalError on the unbound `fitted_workflows`,
                # silently zeroing all conformal output. Mirror the SHAP
                # nested path: iterate results.results -> "nested_fit".
                for result_dict in results.results:
                    wf_id = result_dict.get("wflow_id", "unknown")
                    nested_fit = result_dict.get("nested_fit")
                    if nested_fit is not None and hasattr(nested_fit, "conformal_predict"):
                        _conformal_for(nested_fit, wf_id)

            elif fit_mode == "global" and has_group:
                # Global fits - iterate through results
                for result_dict in results.results:
                    wf_id = result_dict.get("wflow_id", "unknown")
                    wf_fit = result_dict.get("fit")
                    if wf_fit is not None:
                        _conformal_for(wf_fit, wf_id)

            else:
                # Standard fits - iterate fitted_workflows. Default to empty
                # if unbound (non-standard fit mode) so a stray fall-through
                # never raises UnboundLocalError and swallows conformal (B2).
                for wf_id, wf_fit in (locals().get("fitted_workflows") or {}).items():
                    _conformal_for(wf_fit, wf_id)

            # A model whose intervals could not be made (a raw-path time
            # series model, for one) is named in a run warning, not only
            # logged, so the missing band is explained.
            for wf_id_val, reason in conformal_failures.items():
                workflow_errors.append(
                    {
                        "wflow_id": wf_id_val,
                        "error": f"Conformal prediction intervals were not computed: {reason}",
                        "kind": "warning",
                    }
                )

            if conformal_predictions:
                conformal_df_combined = pd.concat(conformal_predictions, ignore_index=True)
                conformal_predictions = conformal_df_combined.to_dict("records")
                logger.info(
                    f"Generated {len(conformal_predictions)} conformal prediction rows "
                    f"across {len(conformal_alphas)} alpha level(s): {conformal_alphas}"
                )

        except Exception as e:
            logger.warning(f"Conformal prediction generation failed: {e}")
            traceback.print_exc()

    # Generate SHAP values if requested and available
    shap_values = []
    generate_shap = execution_config.get("generate_shap", False)
    # Why SHAP is (not) on the run, persisted so the SHAP routes can tell the
    # user the real reason instead of asking them to enable it.
    shap_failures: Dict[str, str] = {}
    shap_reason = None
    if generate_shap:
        shap_reason = shap_unavailable_reason()
        if shap_reason is None and not SHAP_AVAILABLE:
            shap_reason = (
                "SHAP values were not computed: the SHAP engine could not be "
                "imported when the server started."
            )
        if shap_reason is None and (test_data is None or len(test_data) == 0):
            shap_reason = NO_TEST_ROWS_REASON

    if generate_shap and shap_reason is None:
        self.on_progress(97, "Computing SHAP values...")

        # Limit SHAP computation to a subset for performance
        shap_test_data = shap_run_sample(test_data)

        try:
            shap_date_column = self._resolve_date_column()
        except Exception:  # noqa: BLE001 - the date is only a label here
            shap_date_column = None
        shap_group_column = group_column if has_group else None

        try:
            if fit_mode == "global" and has_group:
                # Global fits - iterate through results
                for result_dict in results.results:
                    wf_id = result_dict.get("wflow_id", "unknown")
                    wf_fit = result_dict.get("fit")
                    if wf_fit is not None and hasattr(wf_fit, "fit"):
                        try:
                            shap_df = explain_fit_rows(
                                wf_id,
                                wf_fit,
                                shap_test_data,
                                shap_group_column,
                                shap_date_column,
                                context=test_data,
                            )
                            shap_values.append(shap_df)
                            logger.info(f"Generated SHAP values for {wf_id}: {len(shap_df)} rows")
                        except Exception as e:
                            shap_failures[str(wf_id)] = str(e)
                            logger.warning(f"Could not generate SHAP values for {wf_id}: {e}")

            elif fit_mode == "nested" and has_group:
                # Nested fits - iterate through nested results, compute SHAP per group
                for result_dict in results.results:
                    wf_id = result_dict.get("wflow_id", "unknown")
                    nested_fit = result_dict.get("nested_fit")
                    if nested_fit is None or not hasattr(nested_fit, "group_fits"):
                        continue
                    # Compute SHAP for a few groups only, to keep it fast
                    group_count = 0
                    for group_name, wf_fit in nested_fit.group_fits.items():
                        if group_count >= NESTED_SHAP_MAX_GROUPS:
                            break
                        if not hasattr(wf_fit, "fit") or wf_fit.fit is None:
                            continue
                        try:
                            # Filter test data for this group
                            group_test = shap_test_data[shap_test_data[group_column] == group_name]
                            if len(group_test) == 0:
                                continue
                            group_sample = group_test.head(min(50, len(group_test)))
                            shap_df, explained = explain_workflow_rows(
                                wf_fit,
                                group_sample,
                                context=test_data[test_data[group_column] == group_name],
                                background_size=30,
                            )
                            shap_df = _tag_explained_rows(
                                shap_df, explained, None, shap_date_column
                            )
                            shap_df["wflow_id"] = wf_id
                            shap_df["model_id"] = wf_id
                            shap_df["group"] = group_name
                            shap_values.append(shap_df)
                            group_count += 1
                            logger.info(
                                f"Generated SHAP values for {wf_id}/{group_name}: {len(shap_df)} rows"
                            )
                        except Exception as e:
                            shap_failures[f"{wf_id}/{group_name}"] = str(e)
                            logger.warning(
                                f"Could not generate SHAP values for {wf_id}/{group_name}: {e}"
                            )

            else:
                # Standard fits - iterate through fitted_workflows
                for wf_id, wf_fit in fitted_workflows.items():
                    if hasattr(wf_fit, "fit"):
                        try:
                            shap_df = explain_fit_rows(
                                wf_id,
                                wf_fit,
                                shap_test_data,
                                shap_group_column,
                                shap_date_column,
                                context=test_data,
                            )
                            shap_values.append(shap_df)
                            logger.info(f"Generated SHAP values for {wf_id}: {len(shap_df)} rows")
                        except Exception as e:
                            shap_failures[str(wf_id)] = str(e)
                            logger.warning(f"Could not generate SHAP values for {wf_id}: {e}")

            if shap_values:
                shap_df_combined = pd.concat(shap_values, ignore_index=True)
                shap_values = shap_df_combined.to_dict("records")
                logger.info(f"Generated {len(shap_values)} total SHAP value rows")

        except Exception as e:
            shap_failures.setdefault("run", str(e))
            logger.warning(f"SHAP value generation failed: {e}")
            traceback.print_exc()

    elif generate_shap:
        logger.warning(shap_reason)

    shap_status = {
        "requested": bool(generate_shap),
        "generated": bool(shap_values),
        "reason": shap_reason,
        "failures": shap_failures,
    }

    self.on_progress(100, "Complete!")
    outputs = adjust_output_records(outputs, self.config.get("postprocessor"))

    # No-silent-fallback: if cross-validation was requested (run_cv) but
    # produced ZERO fold-level metrics, every fold failed (e.g. an outcome
    # the model rejects, or too few rows to form a fold). Surface that
    # explicitly instead of returning a silent 'completed' run with an
    # empty cv_results the user cannot account for. The cv_results vs
    # ranked_results split already prevents fake-CV; this closes the
    # remaining gap where a dead CV looked like an ordinary success.
    if run_cv and not cv_results:
        workflow_errors.append(
            {
                "wflow_id": "cv",
                "error": (
                    "Cross-validation was requested but produced no fold-level "
                    "metrics — all folds failed (see server logs for the per-fold "
                    "reason, e.g. an outcome the model cannot fit, or insufficient "
                    "rows per fold). CV metrics are unavailable for this run."
                ),
            }
        )

    # Mark the run completed_with_errors when any configured recipe step
    # was skipped (lenient mode) or any workflow failed.  Strict-mode
    # step-construction failures raise before reaching here.
    had_skipped_steps = bool(getattr(self, "_skipped_steps", None))
    run_status = "completed_with_errors" if (workflow_errors or had_skipped_steps) else "completed"

    selected_features = {}
    try:
        selected_features = _collect_selected_features(getattr(self, "_fitted_workflows", {}))
    except Exception as e:
        logger.debug("selected_features rollup skipped: %s", e)

    return {
        "status": run_status,
        "outputs": outputs,
        "selected_features": selected_features,
        "coefficients": coefficients,
        "stats": stats,
        # cv_results now holds ONLY genuine fold-level resampling output
        # (empty when no CV ran). The train/test ranking lives in
        # ranked_results so the two are never conflated (findings 05#2,
        # 21#2).
        "cv_results": cv_results,
        # I9: genuine per-fold CV series (one row per model/group/metric/fold)
        # for leaderboard sparklines. Empty when no fold-level CV ran; the
        # endpoint then reports the sparkline as an explicit "pending".
        "cv_fold_metrics": cv_fold_metrics,
        "ranked_results": ranked_results if ranked_results else [],
        "model_stats": model_stats,
        "tune_landscape": tune_landscape,
        "conformal_predictions": conformal_predictions if conformal_predictions else None,
        # R1: real interval-calibration metrics (yardstick coverage /
        # interval_width / winkler) per (model, alpha). None unless
        # conformal intervals ran with an alignable truth column, so the
        # frontend can gate the calibration chart on availability.
        "calibration": calibration_records if calibration_records else None,
        "shap_values": shap_values if shap_values else None,
        "workflow_errors": workflow_errors if workflow_errors else [],
        "skipped_steps": getattr(self, "_skipped_steps", []) or [],
        "metadata": {
            "n_workflows": len(wf_set.workflows) if wf_set is not None else 0,
            "n_models": len(models),
            "n_recipes": len(recipes) if use_recipes else len(formulas),
            "tuning_method": tuning_method,
            # How the workflows were fitted: one model per group ("nested"),
            # one model pooled across groups ("global"), or a single series
            # ("standard"). A nested/global request without a usable group
            # column runs as standard.
            "fit_mode": fit_mode if fit_mode in ("nested", "global") and has_group else "standard",
            "cv_type": self.config.get("cv", {}).get("type", "vfold_cv"),
            "conformal_intervals": generate_conformal,
            # GAP-06: report the full alpha sweep. `conformal_alpha`
            # remains for backward compatibility (first/only alpha).
            "conformal_alpha": (
                conformal_alphas[0] if generate_conformal and conformal_alphas else None
            ),
            "conformal_alphas": conformal_alphas if generate_conformal else None,
            "conformal_method": conformal_method if generate_conformal else None,
            "shap_generated": bool(shap_values),
            "shap_status": shap_status,
            # Panel group column of the run (None when ungrouped): SHAP for a
            # nested group explained after the run reads its test rows by it.
            "group_column": group_column if has_group else None,
            "fit_mode": fit_mode,
            # Non-fatal run warnings surfaced to the user (e.g. a
            # walk-forward CV request downgraded to vfold_cv because no
            # date column was found, or explicit split dates that could
            # not be applied). Empty when nothing was downgraded.
            "warnings": list(self._run_warnings),
            "random_seed": (self.config.get("execution") or {}).get("random_seed"),
            "expected_signs": dict(self.config.get("expected_signs") or {}),
            "date_window": getattr(self, "_date_window_stats", None),
            "as_of": getattr(self, "_as_of_meta", None),
            # What the run-history listing shows without the job record: the
            # data file the run read (an upload is stored as "<file_id>.<ext>")
            # and the metric the run was configured to rank on.
            "data_file": Path(self.data_path).name if getattr(self, "data_path", None) else None,
            "data_file_name": self.config.get("data_file_name") or None,
            "primary_metric": (self.config.get("metrics") or {}).get("primary"),
            # The configuration the run was submitted with, so a reopened run
            # can show and restore its settings after the job store forgot it.
            "workflow_config": _submitted_config(self.config),
        },
    }
