"""
Vintage backtesting routes for point-in-time cross-validation.

Executes real backtests using py_backtest (VintageCV, BacktestResults).
Results are persisted to RESULTS_DIR for durability across restarts.
"""

import asyncio
import threading

from fastapi import APIRouter, HTTPException, Query, Request
from typing import List, Dict, Any, Literal, Optional, Union
from pydantic import BaseModel
import pandas as pd
import numpy as np
import uuid
import json
import logging
from datetime import datetime
from pathlib import Path

from config import settings
from api.validation import validate_safe_id, validate_path_within_directory
from services.as_of import apply_as_of, normalize_as_of

router = APIRouter()
logger = logging.getLogger(__name__)

# In-memory cache for backtest metadata; actual results are persisted to disk.
_backtests: Dict[str, Dict[str, Any]] = {}
# Route bodies run in worker threads. Every change to the store or to a
# backtest's files happens under this lock, and a running backtest's entry is
# completed with one ``dict.update`` call, so a reader never sees a backtest
# marked completed without its results, or a file that is half written.
_backtests_lock = threading.RLock()

# Rows the list route returns: its default and the most a caller may ask for.
_LIST_DEFAULT_LIMIT = 50
_LIST_MAX_LIMIT = 200

# Subdirectory within RESULTS_DIR for backtest artifacts
_BACKTEST_DIR = settings.RESULTS_DIR / "backtests"
_BACKTEST_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Pydantic request / response models
# ---------------------------------------------------------------------------


FuturePredictorsPolicy = Literal["unavailable", "first_release", "persistence"]


class VintageCVConfig(BaseModel):
    """Configuration for vintage cross-validation.

    ``skip`` and ``lag`` are periods such as ``"1 month"``; when omitted (or a
    bare number such as ``"0"``) they are a count of observation dates.

    ``future_predictors`` is how each fold treats test predictors that have no
    revision published by the forecast date (see ``py_backtest.VintageCV``):
    ``"unavailable"`` blanks them (strict point-in-time), ``"persistence"``
    fills them with the last value known in the fold's training rows, and
    ``"first_release"`` fills them with their first release, which is
    published after the forecast date (not point-in-time). When omitted, the
    backtest run uses ``"persistence"`` if the outcome column is known and
    ``"unavailable"`` otherwise.
    """

    vintage_col: str
    date_col: str
    initial: str  # e.g., "2 years"
    assess: str  # e.g., "3 months"
    skip: Optional[str] = None  # e.g., "1 month"
    lag: Optional[str] = None  # e.g., "1 week"
    vintage_selection: str = "latest"  # latest, exact
    slice_limit: Optional[int] = None
    future_predictors: Optional[FuturePredictorsPolicy] = None


def _period_arg(value: Optional[str]) -> Union[int, str]:
    """VintageCV ``skip``/``lag`` argument for a request value.

    ``None``, an empty string or a bare whole number (``"0"``, ``"2"``) becomes
    an integer count of observation dates, which py_rsample's period parser
    does not accept as a string. Anything else (``"1 month"``) passes through.
    """
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    if text.isdigit():
        return int(text)
    return text


def _published_by_as_of(
    data: pd.DataFrame, as_of: Any, date_column: Optional[str] = None
) -> pd.DataFrame:
    """Rows of a vintage table published on or before the as-of date.

    Unlike ``apply_as_of``, which keeps one vintage per date (the snapshot a
    model is fitted on), every vintage published by the as-of date is kept.
    The backtest folds are built from these rows, so each fold can pick the
    vintage that was current at its own forecast date, and the revisions known
    at the as-of date can be measured. The vintage column, and ``date_column``
    when given, are returned as datetimes. A frame without the as-of vintage
    column is returned unchanged (``apply_as_of`` reports it).
    """
    spec = normalize_as_of(as_of)
    if spec is None or spec["vintage_column"] not in data.columns:
        return data
    vintages = pd.to_datetime(data[spec["vintage_column"]], errors="coerce")
    cutoff = pd.Timestamp(spec["as_of_date"])
    published = data.loc[vintages <= cutoff].copy()
    published[spec["vintage_column"]] = vintages[vintages <= cutoff]
    if date_column and date_column in published.columns:
        published[date_column] = pd.to_datetime(published[date_column], errors="coerce")
    return published.reset_index(drop=True)


def _refuse_several_series(data: pd.DataFrame, date_col: str, vintage_col: str) -> None:
    """Refuse a vintage table that holds more than one series.

    Revisions of one series share an observation date across vintages. Two
    rows with the same observation date *and* vintage belong to different
    series, and a backtest run has no series column to keep them apart:
    ``VintageCV`` refuses such a table. Report it as a client error that says
    what to upload instead, before the folds are built.

    The pairs are counted with ``duplicated``, never ``groupby``. The columns
    come from an upload and are not checked to be datetimes yet; grouping two
    categorical columns on pandas 2 builds a group for every pair of levels,
    used or not, which a small Parquet file can turn into gigabytes.
    """
    if date_col not in data.columns or vintage_col not in data.columns:
        return
    keys = data[[date_col, vintage_col]].dropna()
    repeated = int(keys[keys.duplicated(keep=False)].drop_duplicates().shape[0])
    if repeated:
        raise HTTPException(
            status_code=422,
            detail=(
                f"The data has more than one row for the same '{date_col}' and "
                f"'{vintage_col}' ({repeated} such pairs), so it holds several series. "
                "A backtest runs on one series: upload a table that holds a single "
                "series and run the backtest on that file."
            ),
        )


class BacktestRunRequest(BaseModel):
    """Request to run backtesting.

    Supports two modes:
      1. Build-from-config: provide ``workflow_config`` with model_type/engine/params
         plus ``data_file_id`` pointing to an uploaded vintage dataset.
      2. From-workflow: provide ``workflow_id`` referencing a previously executed
         workflow job whose fitted pickle lives in RESULTS_DIR.
    """

    data_file_id: str
    workflow_config: Optional[Dict[str, Any]] = None
    workflow_id: Optional[str] = None  # Reference to a previously fitted workflow
    # With ``workflow_id``: which of that run's fitted workflows to backtest
    # (a key of the run's fitted models). Omitted, the run's first one is used.
    wflow_id: Optional[str] = None
    vintage_cv: VintageCVConfig
    name: Optional[str] = None
    as_of: Optional[Dict[str, Any]] = None


class VintageSplitInfo(BaseModel):
    """Information about a vintage split."""

    fold: int
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    train_vintage: str
    n_train: int
    n_test: int
    lead_time: Optional[str] = None
    test_window_span: Optional[str] = None
    forecast_horizon: Optional[str] = None


class BacktestResult(BaseModel):
    """Result from backtest operation."""

    backtest_id: str
    status: str
    name: Optional[str] = None
    n_folds: Optional[int] = None
    splits: Optional[List[VintageSplitInfo]] = None
    created_at: str
    completed_at: Optional[str] = None
    error: Optional[str] = None
    # The workflow that was backtested (None for a split preview).
    wflow_id: Optional[str] = None


class BacktestMetrics(BaseModel):
    """Metrics from backtest."""

    backtest_id: str
    # The one workflow these metrics belong to.
    wflow_id: Optional[str] = None
    fold_metrics: List[Dict[str, Any]]
    average_metrics: Dict[str, float]
    metric_stability: Dict[str, float]  # Std dev across folds
    # Coefficient of variation across folds (std / |mean|). None when it is not
    # defined: see fold_metric_cv.
    metric_cv: Dict[str, Optional[float]] = {}


# R-squared has no natural zero (its fold mean can be near zero or negative), so
# a ratio of its spread to its mean says nothing.
_CV_UNDEFINED_METRICS = frozenset(
    {"r_squared", "rsq", "rsq_trad", "r2", "adj_r_squared", "adjusted_r_squared", "rsq_adj"}
)
# A fold mean this close to zero makes the ratio meaningless (and unstable).
_CV_MIN_ABS_MEAN = 1e-8


def fold_metric_cv(metric: str, values: List[float]) -> Optional[float]:
    """Coefficient of variation of a metric's fold values: std / |mean|.

    None when the ratio is not defined: for R-squared, with fewer than two
    finite fold values, or when the fold mean is zero or near zero.
    """
    if metric.lower() in _CV_UNDEFINED_METRICS:
        return None
    finite = [float(v) for v in values if np.isfinite(v)]
    if len(finite) < 2:
        return None
    mean = float(np.mean(finite))
    if abs(mean) < _CV_MIN_ABS_MEAN:
        return None
    cv = float(np.std(finite)) / abs(mean)
    return cv if np.isfinite(cv) else None


# Drift summary settings (the library defaults of detect_performance_degradation):
# a workflow is flagged when its mean RMSE over the last DRIFT_WINDOW vintages is more
# than DRIFT_THRESHOLD_PCT percent worse than its mean over the earlier ones.
DRIFT_THRESHOLD_PCT = 10.0
DRIFT_WINDOW = 3


class DriftAnalysis(BaseModel):
    """Drift analysis results."""

    backtest_id: str
    vintage_drift: List[Dict[str, Any]]  # Fold RMSE per vintage and its change from the first
    # BacktestResults.detect_performance_degradation(): recent window vs earlier vintages
    degradation: Optional[Dict[str, Any]] = None
    revision_impact: Optional[Dict[str, Any]] = None


class BacktestVisualization(BaseModel):
    """Visualization data for backtests."""

    backtest_id: str
    plot_type: str  # accuracy_over_time, horizon_comparison, vintage_drift, revision_impact
    data: List[Dict[str, Any]]


# ---------------------------------------------------------------------------
# Disk persistence helpers
# ---------------------------------------------------------------------------


def _backtest_meta_path(backtest_id: str) -> Path:
    """JSON file storing lightweight metadata for a backtest."""
    validate_safe_id(backtest_id, "backtest_id")
    path = _BACKTEST_DIR / f"{backtest_id}_meta.json"
    validate_path_within_directory(path, _BACKTEST_DIR)
    return path


def _backtest_results_path(backtest_id: str) -> Path:
    """Joblib file storing BacktestResults-compatible fold data."""
    validate_safe_id(backtest_id, "backtest_id")
    path = _BACKTEST_DIR / f"{backtest_id}_results.pkl"
    validate_path_within_directory(path, _BACKTEST_DIR)
    return path


def _backtest_vintage_data_path(backtest_id: str) -> Path:
    """Parquet file storing the original vintage data for revision analysis."""
    validate_safe_id(backtest_id, "backtest_id")
    path = _BACKTEST_DIR / f"{backtest_id}_vintage_data.parquet"
    validate_path_within_directory(path, _BACKTEST_DIR)
    return path


def _persist_backtest(backtest_id: str, backtest: Dict[str, Any]) -> None:
    """Persist backtest metadata and results to disk."""
    import joblib

    with _backtests_lock:
        # Each file is written beside its final name and moved into place, and
        # the metadata file (the one a load looks for) goes last.
        # 1. Save BacktestResults-compatible structure via joblib
        results_obj = backtest.get("backtest_results_obj")
        if results_obj:
            results_path = _backtest_results_path(backtest_id)
            partial = results_path.with_name(results_path.name + ".tmp")
            joblib.dump(results_obj, partial)
            partial.replace(results_path)

        # 2. Save lightweight metadata as JSON (everything except heavy objects)
        meta = {k: v for k, v in backtest.items() if k not in ("data", "backtest_results_obj")}
        meta_path = _backtest_meta_path(backtest_id)
        partial = meta_path.with_name(meta_path.name + ".tmp")
        with open(partial, "w") as f:
            json.dump(meta, f, default=str)
        partial.replace(meta_path)

    logger.debug(f"Persisted backtest {backtest_id} to {_BACKTEST_DIR}")


def _persist_vintage_data(backtest_id: str, data: pd.DataFrame) -> None:
    """Save vintage data as parquet so revision analysis survives restarts."""
    try:
        pq_path = _backtest_vintage_data_path(backtest_id)
        data.to_parquet(pq_path, index=False)
        logger.debug(f"Persisted vintage data ({len(data)} rows) for {backtest_id}")
    except Exception as e:
        logger.warning(f"Could not persist vintage data for {backtest_id}: {e}")


def _load_backtest(backtest_id: str) -> Optional[Dict[str, Any]]:
    """Load backtest from in-memory cache or disk."""
    with _backtests_lock:
        backtest = _backtests.get(backtest_id)
        if backtest is not None:
            return backtest

        meta_path = _backtest_meta_path(backtest_id)
        if not meta_path.exists():
            return None

        try:
            with open(meta_path) as f:
                backtest = json.load(f)

            # Restore BacktestResults-compatible object from joblib
            results_path = _backtest_results_path(backtest_id)
            if results_path.exists():
                import joblib

                backtest["backtest_results_obj"] = joblib.load(results_path)

            # Cache in memory
            _backtests[backtest_id] = backtest
            return backtest
        except Exception as e:
            logger.warning(f"Failed to load backtest {backtest_id} from disk: {e}")
            return None


def _load_vintage_data(backtest_id: str) -> Optional[pd.DataFrame]:
    """Load persisted vintage data for revision analysis."""
    pq_path = _backtest_vintage_data_path(backtest_id)
    if pq_path.exists():
        try:
            return pd.read_parquet(pq_path)
        except Exception as e:
            logger.warning(f"Failed to load vintage data for {backtest_id}: {e}")
    return None


# ---------------------------------------------------------------------------
# Model / Workflow creation helpers
# ---------------------------------------------------------------------------


def _create_model_from_config(workflow_config: Dict[str, Any]):
    """
    Create a model spec from workflow_config dict.

    Expects keys: model_type, engine, params (optional), mode (optional).
    """
    try:
        from services.workflow_executor import MODEL_FACTORIES
    except ImportError:
        raise HTTPException(status_code=501, detail="Workflow executor service not available")

    model_type = workflow_config.get("model_type", "linear_reg")
    engine = workflow_config.get("engine", "sklearn")
    mode = workflow_config.get("mode", "regression")
    params = workflow_config.get("params", {})

    if model_type not in MODEL_FACTORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model type: {model_type}. Available: {list(MODEL_FACTORIES.keys())}",
        )

    factory = MODEL_FACTORIES[model_type]

    # Extract fixed parameters (skip tune-style dicts)
    non_zero_params = {
        "mtry",
        "max_features",
        "min_n",
        "min_samples_split",
        "min_samples_leaf",
        "trees",
        "n_estimators",
        "tree_depth",
        "max_depth",
        "neighbors",
        "n_neighbors",
    }
    fixed_params = {}
    for name, value in params.items():
        if isinstance(value, dict):
            if value.get("type") == "fixed":
                val = value.get("value")
                if val is None or val == "" or (name in non_zero_params and val == 0):
                    continue
                fixed_params[name] = val
        else:
            if value is None or value == "" or (name in non_zero_params and value == 0):
                continue
            fixed_params[name] = value

    model = factory(engine=engine, **fixed_params)
    return model.set_mode(mode)


def _load_fitted_workflow(workflow_id: str):
    """
    Load a previously fitted workflow from its pickle in RESULTS_DIR.

    Returns the first WorkflowFit found in the pickled dictionary, or raises
    HTTPException if the pickle doesn't exist.
    """
    import joblib

    validate_safe_id(workflow_id, "workflow_id")
    pkl_path = settings.RESULTS_DIR / f"{workflow_id}_fitted.pkl"
    validate_path_within_directory(pkl_path, settings.RESULTS_DIR)
    if not pkl_path.exists():
        raise HTTPException(
            status_code=404, detail=f"No fitted workflow found for workflow_id '{workflow_id}'."
        )

    fitted_wfs = joblib.load(pkl_path)

    if not fitted_wfs:
        raise HTTPException(
            status_code=400, detail=f"Fitted workflow pickle for '{workflow_id}' is empty"
        )

    # Return the dict of fitted workflows
    return fitted_wfs


# Longest workflow id accepted from a request (ids are short labels such as
# ``formula_1_linear_reg``).
_MAX_WFLOW_ID_LENGTH = 200


def _select_fitted_workflow(fitted_workflows: Dict[str, Any], wflow_id: Optional[str]):
    """Return ``(key, fit)`` for the workflow a backtest should refit.

    ``wflow_id`` must be one of the run's fitted workflows, exactly as stored;
    it is only ever used as a dictionary key. When omitted the run's first
    workflow is used, as before the request could name one.
    """
    if wflow_id is None or wflow_id == "":
        key = next(iter(fitted_workflows))
        return key, fitted_workflows[key]
    if len(wflow_id) > _MAX_WFLOW_ID_LENGTH or wflow_id not in fitted_workflows:
        raise HTTPException(
            status_code=404,
            detail=(
                "The chosen model is not one of this run's fitted models. "
                "Choose a model from the list and run the backtest again."
            ),
        )
    return wflow_id, fitted_workflows[wflow_id]


def _backtested_wflow_id(backtest: Dict[str, Any]) -> Optional[str]:
    """The workflow a stored backtest scored, or None when it has none yet.

    Backtests stored before the id was recorded keep it only as the key of
    their results.
    """
    recorded = backtest.get("wflow_id")
    if isinstance(recorded, str) and recorded:
        return recorded
    results_obj = backtest.get("backtest_results_obj")
    if isinstance(results_obj, dict) and len(results_obj) == 1:
        return str(next(iter(results_obj)))
    return None


def _validate_backtest_formula(workflow_config: Dict[str, Any], data: pd.DataFrame) -> str:
    """Return the config's formula after the strict check, or raise a 400.

    The formula comes from the request body, and formulaic evaluates ``I(...)``
    terms as Python. The guard inside ``mold()`` allows arithmetic on
    constants, so a term such as ``I(x1 + 0*(9**9**9**9))`` would pass it and
    then never finish. ``validate_formula`` is the guard for input from a
    client: columns of the dataset, ``C()``/``Q()`` and formula operators
    only, the same check ``/api/workflow/run`` applies to its recipes.

    A config that sends no formula keeps the server's own default
    (``"y ~ ."``), which is not client input and is used as before.
    """
    from py_hardhat.formula_safety import validate_formula

    if "formula" not in workflow_config:
        return "y ~ ."
    formula = workflow_config["formula"]
    if not isinstance(formula, str):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid formula: expected text, got {type(formula).__name__}.",
        )
    try:
        validate_formula(formula, [str(c) for c in data.columns])
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid formula: {exc}")
    return formula


def _build_workflow_from_config(workflow_config: Dict[str, Any]):
    """Build an unfitted Workflow from a config dict.

    The route checks the formula with ``_validate_backtest_formula`` before
    this is reached.
    """
    from py_workflows import Workflow

    formula = workflow_config.get("formula", "y ~ .")
    model = _create_model_from_config(workflow_config)
    return Workflow().add_formula(formula).add_model(model), formula


# ---------------------------------------------------------------------------
# Core backtest execution
# ---------------------------------------------------------------------------


def _run_backtest_sync(
    data: pd.DataFrame,
    vintage_cv,
    backtest_id: str,
    vintage_cv_config: Dict[str, Any],
    workflow_config: Optional[Dict[str, Any]] = None,
    fitted_workflows: Optional[Dict] = None,
    future_predictors: Optional[str] = None,
    selected_wflow_id: Optional[str] = None,
):
    """
    Execute backtest synchronously: fit workflow on each fold, compute metrics.

    Supports two modes:
      - workflow_config: builds a fresh Workflow and fits it per fold
      - fitted_workflows: refits one of a run's workflows from scratch each
        fold, using its spec. ``selected_wflow_id`` names which one; when
        omitted the run's first workflow is used.

    Populates _backtests[backtest_id] with real results and fold metrics.
    Raises ValueError when no fold fits and predicts, naming the first fold
    error (and, under ``future_predictors="unavailable"``, why blank test
    predictors leave nothing to predict from).
    """
    from py_workflows import Workflow
    from py_yardstick import rmse, mae, r_squared

    # Determine the workflow to refit per fold and its outcome column
    if workflow_config:
        wf, formula = _build_workflow_from_config(workflow_config)
        wflow_id = f"{workflow_config.get('model_type', 'model')}_{workflow_config.get('engine', 'engine')}"
        outcome_col = str(formula).split("~")[0].strip()
    elif fitted_workflows:
        from api.routes.whatif import _get_outcome_column

        # The chosen workflow's spec is refitted on each fold.
        first_key, first_fit = _select_fitted_workflow(fitted_workflows, selected_wflow_id)
        wflow_id = first_key

        # WorkflowFit keeps the unfitted Workflow it was fitted from in its
        # ``workflow`` field (``_workflow`` is read only for older pickles).
        wf = getattr(first_fit, "workflow", None) or getattr(first_fit, "_workflow", None)
        if wf is None:
            raise ValueError(
                "Cannot extract workflow spec from fitted object. "
                "Provide workflow_config instead."
            )
        outcome_col = _get_outcome_column(first_fit)
    else:
        raise ValueError("Either workflow_config or fitted_workflows must be provided")

    fold_metrics_list = []
    fold_details = []

    for i, split in enumerate(vintage_cv.splits):
        fold_num = i + 1
        try:
            train_data = split.training()
            test_data = split.testing()

            if len(train_data) == 0 or len(test_data) == 0:
                logger.warning(f"Fold {fold_num}: empty train or test data, skipping")
                continue

            # Fit on training data
            fitted = wf.fit(train_data)

            # Predict on test data
            preds = fitted.predict(test_data)

            if outcome_col not in test_data.columns:
                logger.warning(f"Fold {fold_num}: outcome '{outcome_col}' not in test data")
                continue

            truth = test_data[outcome_col].values
            estimate = preds[".pred"].values

            # Compute metrics
            truth_s = pd.Series(truth)
            estimate_s = pd.Series(estimate)

            fold_result = {"fold": fold_num}
            try:
                rmse_val = rmse(truth_s, estimate_s)
                fold_result["rmse"] = float(rmse_val["value"].iloc[0])
            except Exception:
                fold_result["rmse"] = float("nan")

            try:
                mae_val = mae(truth_s, estimate_s)
                fold_result["mae"] = float(mae_val["value"].iloc[0])
            except Exception:
                fold_result["mae"] = float("nan")

            try:
                r2_val = r_squared(truth_s, estimate_s)
                fold_result["r_squared"] = float(r2_val["value"].iloc[0])
            except Exception:
                fold_result["r_squared"] = float("nan")

            fold_metrics_list.append(fold_result)

            # Build vintage_info for BacktestResults format
            vintage_info = split.get_vintage_info()

            # Build metrics DataFrame in BacktestResults fold format
            metrics_rows = []
            for metric_name in ["rmse", "mae", "r_squared"]:
                if metric_name in fold_result and not np.isnan(fold_result[metric_name]):
                    metrics_rows.append(
                        {
                            "metric": metric_name,
                            "value": fold_result[metric_name],
                        }
                    )

            # Resolve date column for predictions
            date_col = vintage_cv_config.get("date_col", "date")
            if date_col in test_data.columns:
                pred_dates = test_data[date_col].values
            else:
                pred_dates = list(range(len(test_data)))

            fold_detail = {
                "metrics": pd.DataFrame(metrics_rows),
                "vintage_info": {
                    "vintage_date": vintage_info["vintage_date"],
                    "n_test_obs": vintage_info["n_test_obs"],
                    "forecast_horizon": vintage_info["forecast_horizon"],
                },
                "predictions": pd.DataFrame(
                    {
                        "date": pred_dates,
                        "actual": truth,
                        ".pred": estimate,
                        "residual": truth - estimate,
                    }
                ),
            }
            fold_details.append(fold_detail)

        except Exception as e:
            logger.error(f"Fold {fold_num} failed: {e}")
            fold_metrics_list.append(
                {
                    "fold": fold_num,
                    "rmse": float("nan"),
                    "mae": float("nan"),
                    "r_squared": float("nan"),
                    "error": str(e),
                }
            )

    if not fold_details:
        fold_errors = [f["error"] for f in fold_metrics_list if f.get("error")]
        parts = [
            (
                f"Every backtest fold failed ({len(fold_errors)} folds)."
                if fold_errors
                else f"No backtest fold could be scored ({len(vintage_cv.splits)} folds)."
            )
        ]
        if future_predictors == "unavailable":
            parts.append(
                "With future predictors left blank (strict), a test row's predictors stay"
                " blank until a revision is published by the forecast date, so a model that"
                " needs them has no rows to predict from. Choose 'Last known value' to fill"
                " them from each fold's training rows."
            )
        if fold_errors:
            parts.append(f"First error: {fold_errors[0]}")
        raise ValueError(" ".join(parts))

    with _backtests_lock:
        # One update: the results, the BacktestResults-compatible structure the
        # drift and plot routes read, and the status that says they are there.
        _backtests[backtest_id].update(
            {
                "results": {"fold_metrics": fold_metrics_list},
                "backtest_results_obj": {wflow_id: {"folds": fold_details, "metrics": None}},
                "wflow_id": wflow_id,
                "completed_at": datetime.utcnow().isoformat(),
                "status": "completed",
            }
        )

        # Persist to disk
        _persist_backtest(backtest_id, _backtests[backtest_id])

    logger.info(
        f"Backtest {backtest_id} completed: {len(fold_metrics_list)} folds, "
        f"{len(fold_details)} successful"
    )


def _get_backtest_results_obj(backtest_id: str):
    """Build a BacktestResults object from stored data."""
    from py_backtest.backtest_results import BacktestResults

    backtest = _load_backtest(backtest_id)
    if backtest is None:
        raise HTTPException(status_code=404, detail=f"Backtest not found: {backtest_id}")

    results_data = backtest.get("backtest_results_obj")

    if not results_data:
        raise HTTPException(
            status_code=400, detail="Backtest has no results yet. Run the backtest first."
        )

    return BacktestResults(results=results_data)


# ---------------------------------------------------------------------------
# Route: Create vintage CV splits (preview only, no execution)
# ---------------------------------------------------------------------------


@router.post("/vintage-cv", response_model=BacktestResult)
async def create_vintage_cv(
    request: VintageCVConfig,
    data_file_id: str,
    as_of_date: Optional[str] = None,
) -> BacktestResult:
    """
    Create vintage cross-validation splits.

    Parameters
    ----------
    request : VintageCVConfig
        Vintage CV configuration
    data_file_id : str
        Data file identifier with vintage information

    Returns
    -------
    BacktestResult
        Vintage CV splits information

    Examples
    --------
    ```json
    {
      "vintage_col": "as_of_date",
      "date_col": "date",
      "initial": "2 years",
      "assess": "3 months",
      "skip": "1 month",
      "lag": "1 week",
      "vintage_selection": "latest",
      "slice_limit": 5
    }
    ```
    """
    # The work below blocks (file reads, pandas, model fits), so it runs in a worker
    # thread and the event loop stays free to serve other requests.
    return await asyncio.to_thread(_create_vintage_cv_blocking, request, data_file_id, as_of_date)


def _create_vintage_cv_blocking(
    request: VintageCVConfig, data_file_id: str, as_of_date: Optional[str] = None
):
    """Blocking body of the route above; runs in a worker thread."""
    try:
        # Load data
        from api.routes.data import _get_data

        data = _get_data(data_file_id)
        if as_of_date:
            # No series column here: say so before the snapshot refuses the
            # table with advice (set a group column) this route cannot follow.
            _refuse_several_series(data, request.date_col, request.vintage_col)
            data, _as_of_meta = apply_as_of(
                data,
                {
                    "vintage_column": request.vintage_col,
                    "as_of_date": as_of_date,
                    "selection": request.vintage_selection,
                },
                date_column=request.date_col,
            )

        # Validate required columns
        if request.vintage_col not in data.columns:
            raise HTTPException(
                status_code=400, detail=f"Vintage column '{request.vintage_col}' not found in data"
            )
        if request.date_col not in data.columns:
            raise HTTPException(
                status_code=400, detail=f"Date column '{request.date_col}' not found in data"
            )

        # Import vintage CV functionality
        try:
            from py_backtest.vintage_cv import VintageCV
        except ImportError:
            raise HTTPException(
                status_code=501,
                detail="py_backtest package not available. Install with: pip install py-tidymodels[backtest]",
            )

        # Create vintage CV splits
        vintage_cv = VintageCV(
            data=data,
            as_of_col=request.vintage_col,
            # LCA-04: use the library's preferred `date_column` keyword. `date_col`
            # is a deprecated alias that emits a DeprecationWarning per request.
            date_column=request.date_col,
            initial=request.initial,
            assess=request.assess,
            skip=_period_arg(request.skip),
            lag=_period_arg(request.lag),
            vintage_selection=request.vintage_selection,
            slice_limit=request.slice_limit,
        )

        # Extract split information
        splits = []
        for i, split in enumerate(vintage_cv.splits):
            train_data = split.training()
            test_data = split.testing()

            # Get date ranges
            train_dates = train_data[request.date_col]
            test_dates = test_data[request.date_col]
            train_vintages = (
                train_data[request.vintage_col]
                if request.vintage_col in train_data.columns
                else None
            )

            # Get vintage info for lead_time / test_window_span
            vintage_info = split.get_vintage_info()

            splits.append(
                VintageSplitInfo(
                    fold=i + 1,
                    train_start=str(train_dates.min()),
                    train_end=str(train_dates.max()),
                    test_start=str(test_dates.min()),
                    test_end=str(test_dates.max()),
                    train_vintage=(
                        str(train_vintages.max())
                        if train_vintages is not None
                        else str(vintage_info["vintage_date"])
                    ),
                    n_train=len(train_data),
                    n_test=len(test_data),
                    lead_time=str(vintage_info["lead_time"]),
                    test_window_span=str(vintage_info["test_window_span"]),
                    forecast_horizon=str(vintage_info["forecast_horizon"]),
                )
            )

        backtest_id = str(uuid.uuid4())

        # Store vintage CV
        created_at = datetime.utcnow().isoformat()
        with _backtests_lock:
            _backtests[backtest_id] = {
                "backtest_id": backtest_id,
                "type": "vintage_cv",
                "status": "created",
                "data_file_id": data_file_id,
                "config": request.model_dump(),
                "splits": [s.model_dump() for s in splits],
                "created_at": created_at,
                "completed_at": None,
                "results": None,
            }

        logger.info(f"Created vintage CV {backtest_id} with {len(splits)} folds")

        return BacktestResult(
            backtest_id=backtest_id,
            status="created",
            n_folds=len(splits),
            splits=splits,
            created_at=created_at,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to create vintage CV: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to create vintage CV: {str(e)}")


# ---------------------------------------------------------------------------
# Route: Run backtest
# ---------------------------------------------------------------------------


class _RunCall:
    """What one ``POST /run`` request and its worker thread tell each other.

    ``abandoned`` is set when the request stops waiting (the request timeout
    answered 504, or the client went away) while the thread carries on.
    ``refusal`` is the reason the thread refused the request before any fold
    ran. Both are read and written under ``_backtests_lock``.
    """

    def __init__(self, backtest_id: str):
        self.backtest_id = backtest_id
        self.abandoned = False
        self.refusal: Optional[str] = None


def _failed_fields(reason: str) -> Dict[str, Any]:
    return {
        "error": reason,
        "completed_at": datetime.utcnow().isoformat(),
        "status": "failed",
    }


def _record_refusal(call: _RunCall, reason: str) -> None:
    """A run was refused before any fold ran.

    A caller still waiting gets the refusal as its response, so the backtest
    leaves no trace. A caller that was answered 504 only has the id: the
    backtest stays, as failed, with the reason.
    """
    with _backtests_lock:
        call.refusal = reason
        entry = _backtests.get(call.backtest_id)
        if entry is None:
            return
        if call.abandoned:
            entry.update(_failed_fields(reason))
        else:
            _backtests.pop(call.backtest_id, None)


def _abandon(call: _RunCall, entry: Dict[str, Any]) -> str:
    """The request stopped waiting for its backtest; return where the backtest stands.

    The thread carries on. From here a refusal is kept as a failed backtest.
    """
    with _backtests_lock:
        call.abandoned = True
        if call.refusal is not None and call.backtest_id not in _backtests:
            # Refused in the instant before the timeout: keep the reason pollable.
            entry.update(_failed_fields(call.refusal))
            _backtests[call.backtest_id] = entry
        return entry["status"]


@router.post("/run", response_model=BacktestResult)
async def run_backtest(request: BacktestRunRequest, http_request: Request = None) -> BacktestResult:
    """
    Run backtesting on a workflow with vintage CV.

    Fits the workflow on each vintage fold and evaluates on
    test data to simulate production forecasting.

    The backtest is recorded as ``running`` before any work starts. The
    request waits for it, but only up to the server's request timeout: past
    it the answer is a 504 that carries ``backtest_id`` and ``status_url``,
    the backtest keeps running, and ``GET /status/{backtest_id}`` reports
    ``running``, then ``completed`` or ``failed`` (with the error).

    Supports two modes:
      1. **Build-from-config**: provide ``workflow_config`` dict with
         model_type / engine / params / formula.
      2. **From-workflow**: provide ``workflow_id`` referencing a previously
         executed workflow job.  The fitted workflow pickle is loaded from
         RESULTS_DIR and its spec is used to refit per vintage fold.

    Parameters
    ----------
    request : BacktestRunRequest
        Backtest configuration including workflow and vintage CV setup

    Returns
    -------
    BacktestResult
        Backtest execution status

    Examples
    --------
    Build-from-config:
    ```json
    {
      "data_file_id": "sales-data-123",
      "workflow_config": {
        "formula": "sales ~ temperature + promotion",
        "model_type": "linear_reg",
        "engine": "sklearn"
      },
      "vintage_cv": {
        "vintage_col": "as_of_date",
        "date_col": "date",
        "initial": "1 year",
        "assess": "3 months"
      },
      "name": "Q4 Sales Backtest"
    }
    ```

    From previously fitted workflow:
    ```json
    {
      "data_file_id": "sales-data-123",
      "workflow_id": "abc123-job-id",
      "vintage_cv": {
        "vintage_col": "as_of_date",
        "date_col": "date",
        "initial": "1 year",
        "assess": "3 months"
      },
      "name": "Q4 Sales Backtest (from fitted)"
    }
    ```
    """
    backtest_id = str(uuid.uuid4())
    call = _RunCall(backtest_id)
    entry = {
        "backtest_id": backtest_id,
        "type": "backtest_run",
        "status": "running",
        "name": request.name,
        "data_file_id": request.data_file_id,
        "workflow_config": request.workflow_config,
        "workflow_id": request.workflow_id,
        "wflow_id": None,
        "vintage_cv_config": request.vintage_cv.model_dump(),
        "n_folds": None,
        "created_at": datetime.utcnow().isoformat(),
        "completed_at": None,
        "results": None,
    }
    with _backtests_lock:
        _backtests[backtest_id] = entry
    status_url = f"{settings.API_PREFIX}/backtest/status/{backtest_id}"

    def on_timeout() -> Dict[str, Any]:
        """Called by TimeoutMiddleware when it answers 504 for this request."""
        status = _abandon(call, entry)
        return {
            "detail": (
                "The backtest was not finished when the request timed out and carries on "
                f"in the background: poll GET {status_url} until its status is 'completed' "
                "or 'failed'."
            ),
            "backtest_id": backtest_id,
            "status": status,
            "status_url": status_url,
        }

    # No request object when the function is called directly, not over HTTP.
    if http_request is not None:
        http_request.state.on_timeout = on_timeout

    # The work below blocks (file reads, pandas, model fits), so it runs in a worker
    # thread and the event loop stays free to serve other requests.
    try:
        return await asyncio.to_thread(_run_backtest_blocking, request, call)
    except asyncio.CancelledError:
        _abandon(call, entry)
        raise


def _run_backtest_blocking(request: BacktestRunRequest, call: _RunCall):
    """Blocking body of the route above; runs in a worker thread."""
    try:
        return _run_registered_backtest(request, call)
    except HTTPException as refused:
        _record_refusal(call, str(refused.detail))
        raise
    except Exception as e:
        logger.error(f"Failed to run backtest: {e}")
        _record_refusal(call, f"Failed to run backtest: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to run backtest: {str(e)}")


def _run_registered_backtest(request: BacktestRunRequest, call: _RunCall):
    """Run the backtest already recorded as ``running`` under ``call.backtest_id``."""
    backtest_id = call.backtest_id
    # Validate that at least one workflow source is provided
    if not request.workflow_config and not request.workflow_id:
        raise HTTPException(
            status_code=400, detail="Either workflow_config or workflow_id must be provided"
        )

    # Load data
    from api.routes.data import _get_data

    try:
        data = _get_data(request.data_file_id)
        revision_data = data
        if request.as_of:
            # A backtest has no series column, so a table of several series
            # gets this route's own refusal, not the snapshot's.
            _refuse_several_series(
                data, request.vintage_cv.date_col, request.vintage_cv.vintage_col
            )
            # The as-of spec and its columns are checked the way the Data
            # tab applies them; a bad spec is a 400 below.
            apply_as_of(
                data,
                request.as_of,
                date_column=request.vintage_cv.date_col,
                group_column=None,
            )
            # The folds and the revision analysis both read every vintage
            # published by the as-of date. The Data tab's snapshot keeps
            # one vintage per date (the latest), and that vintage is often
            # published after a fold's forecast date, so a fold built on
            # the snapshot loses observations it could already see. Each
            # fold selects its own vintage from these rows (VintageCV), so
            # nothing published after a fold's vintage date enters its
            # training rows, and nothing published after the as-of date
            # enters any fold.
            data = revision_data = _published_by_as_of(
                data, request.as_of, date_column=request.vintage_cv.date_col
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except HTTPException as data_exc:
        if data_exc.status_code == 404:
            logger.info(
                f"Backtest data file not found for id '{request.data_file_id}'. "
                "This is expected when the id refers to a workflow run rather than "
                "an uploaded vintage dataset."
            )
            not_available = (
                "Backtest not enabled for this run. "
                "To use vintage backtesting, upload a dataset that contains a "
                "vintage (as-of-date) column and run a dedicated backtest workflow."
            )
            _record_refusal(call, not_available)
            return BacktestResult(
                backtest_id=backtest_id,
                status="not_available",
                name=request.name,
                created_at=datetime.utcnow().isoformat(),
                error=not_available,
            )
        raise

    # Import backtesting functionality
    try:
        from py_backtest.vintage_cv import VintageCV
    except ImportError:
        raise HTTPException(status_code=501, detail="py_backtest package not available")

    # Resolve fitted workflows if workflow_id was provided, and the outcome
    # column, before the folds are built: the outcome lets VintageCV score
    # each fold against the realised target while predictors stay
    # point-in-time.
    fitted_workflows = None
    if request.workflow_config:
        # Refuse an unsafe formula before any fold is built or fitted.
        formula = _validate_backtest_formula(request.workflow_config, data)
        outcome = str(formula).split("~")[0].strip()
    else:
        from api.routes.whatif import _get_outcome_column

        fitted_workflows = _load_fitted_workflow(request.workflow_id)
        # Refuse an unknown model before any fold is built.
        chosen_key, chosen_fit = _select_fitted_workflow(fitted_workflows, request.wflow_id)
        outcome = _get_outcome_column(chosen_fit)
        with _backtests_lock:
            _backtests[backtest_id]["wflow_id"] = chosen_key
    outcome_col = outcome if outcome in data.columns else None

    future_predictors = request.vintage_cv.future_predictors
    if future_predictors is None:
        future_predictors = "persistence" if outcome_col else "unavailable"
    if future_predictors == "persistence" and outcome_col is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"future_predictors='persistence' needs the outcome column, and "
                f"'{outcome}' is not in the data. Use 'unavailable' or 'first_release'."
            ),
        )

    _refuse_several_series(data, request.vintage_cv.date_col, request.vintage_cv.vintage_col)

    # Create vintage CV
    vintage_cv = VintageCV(
        data=data,
        as_of_col=request.vintage_cv.vintage_col,
        # LCA-04: use the library's preferred `date_column` keyword (not the
        # deprecated `date_col` alias) to avoid a DeprecationWarning per request.
        date_column=request.vintage_cv.date_col,
        initial=request.vintage_cv.initial,
        assess=request.vintage_cv.assess,
        skip=_period_arg(request.vintage_cv.skip),
        lag=_period_arg(request.vintage_cv.lag),
        vintage_selection=request.vintage_cv.vintage_selection,
        slice_limit=request.vintage_cv.slice_limit,
        outcome_col=outcome_col,
        future_predictors=future_predictors,
    )

    # The folds are known now; the entry itself was stored when the request arrived.
    with _backtests_lock:
        entry = _backtests[backtest_id]
        entry["n_folds"] = len(vintage_cv.splits)
    created_at = entry["created_at"]

    # Persist the vintage data to disk for revision analysis
    _persist_vintage_data(backtest_id, revision_data)

    # Execute the backtest
    try:
        _run_backtest_sync(
            data=data,
            vintage_cv=vintage_cv,
            backtest_id=backtest_id,
            vintage_cv_config=request.vintage_cv.model_dump(),
            workflow_config=request.workflow_config,
            fitted_workflows=fitted_workflows,
            future_predictors=future_predictors,
            selected_wflow_id=request.wflow_id,
        )
    except Exception as e:
        with _backtests_lock:
            entry.update(_failed_fields(str(e)))
            _persist_backtest(backtest_id, entry)
        logger.error(f"Backtest {backtest_id} failed: {e}")
        return BacktestResult(
            backtest_id=backtest_id,
            status="failed",
            name=request.name,
            n_folds=len(vintage_cv.splits),
            created_at=created_at,
            completed_at=entry["completed_at"],
            error=str(e),
            wflow_id=_backtested_wflow_id(entry),
        )

    logger.info(f"Completed backtest {backtest_id}")

    return BacktestResult(
        backtest_id=backtest_id,
        status=entry["status"],
        name=request.name,
        n_folds=len(vintage_cv.splits),
        created_at=created_at,
        completed_at=entry.get("completed_at"),
        wflow_id=_backtested_wflow_id(entry),
    )


# ---------------------------------------------------------------------------
# Route: Backtest status
# ---------------------------------------------------------------------------


@router.get("/status/{backtest_id}", response_model=BacktestResult)
async def get_backtest_status(backtest_id: str) -> BacktestResult:
    """
    Where a backtest stands: ``running``, ``completed`` or ``failed`` (a
    preview made by ``/vintage-cv`` is ``created``).

    This is the route to poll after ``POST /run`` answered 504: the backtest
    was recorded before its work started and keeps running after the timeout.
    ``error`` is set once the status is ``failed``. 404 for an unknown id.
    """
    return await asyncio.to_thread(_get_backtest_status_blocking, backtest_id)


def _get_backtest_status_blocking(backtest_id: str):
    """Blocking body of the route above; runs in a worker thread."""
    validate_safe_id(backtest_id, "backtest_id")
    with _backtests_lock:
        backtest = _load_backtest(backtest_id)
        if backtest is None:
            raise HTTPException(status_code=404, detail=f"Backtest not found: {backtest_id}")
        return BacktestResult(
            backtest_id=backtest_id,
            status=backtest["status"],
            name=backtest.get("name"),
            n_folds=backtest.get("n_folds"),
            created_at=backtest["created_at"],
            completed_at=backtest.get("completed_at"),
            error=backtest.get("error"),
            wflow_id=_backtested_wflow_id(backtest),
        )


# ---------------------------------------------------------------------------
# Route: Get backtest results
# ---------------------------------------------------------------------------


@router.get("/results/{backtest_id}", response_model=BacktestMetrics)
async def get_backtest_results(backtest_id: str) -> BacktestMetrics:
    """
    Get backtest results and metrics.

    Parameters
    ----------
    backtest_id : str
        Backtest identifier

    Returns
    -------
    BacktestMetrics
        Fold-level and aggregate metrics

    Examples
    --------
    GET /backtest/results/550e8400-e29b-41d4-a716-446655440000
    """
    # The work below blocks (file reads, pandas, model fits), so it runs in a worker
    # thread and the event loop stays free to serve other requests.
    return await asyncio.to_thread(_get_backtest_results_blocking, backtest_id)


def _get_backtest_results_blocking(backtest_id: str):
    """Blocking body of the route above; runs in a worker thread."""
    validate_safe_id(backtest_id, "backtest_id")
    try:
        backtest = _load_backtest(backtest_id)
        if backtest is None:
            raise HTTPException(status_code=404, detail=f"Backtest not found: {backtest_id}")

        if backtest["status"] == "running":
            raise HTTPException(status_code=400, detail="Backtest is still running")

        if backtest["status"] == "failed":
            raise HTTPException(
                status_code=400, detail=f"Backtest failed: {backtest.get('error', 'unknown error')}"
            )

        if backtest["status"] != "completed":
            raise HTTPException(
                status_code=400,
                detail=f"Backtest has no results yet (status: {backtest['status']})",
            )

        # Extract results
        results = backtest.get("results", {})
        fold_metrics = results.get("fold_metrics", [])

        if not fold_metrics:
            raise HTTPException(
                status_code=400, detail="Backtest has no results. Run the backtest first."
            )

        # Calculate average metrics and stability
        metric_names = [k for k in fold_metrics[0].keys() if k not in ("fold", "error")]
        average_metrics = {}
        metric_stability = {}
        metric_cv: Dict[str, Optional[float]] = {}

        for metric in metric_names:
            values = [
                f.get(metric, 0) for f in fold_metrics if not np.isnan(f.get(metric, float("nan")))
            ]
            if values:
                average_metrics[metric] = float(np.mean(values))
                metric_stability[metric] = float(np.std(values))
                metric_cv[metric] = fold_metric_cv(metric, values)
            else:
                average_metrics[metric] = float("nan")
                metric_stability[metric] = float("nan")
                metric_cv[metric] = None

        logger.debug(f"Retrieved backtest results for {backtest_id}")

        return BacktestMetrics(
            backtest_id=backtest_id,
            wflow_id=_backtested_wflow_id(backtest),
            fold_metrics=fold_metrics,
            average_metrics=average_metrics,
            metric_stability=metric_stability,
            metric_cv=metric_cv,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get backtest results: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get results: {str(e)}")


# ---------------------------------------------------------------------------
# Route: Drift analysis
# ---------------------------------------------------------------------------


@router.get("/drift-analysis/{backtest_id}", response_model=DriftAnalysis)
async def get_drift_analysis(backtest_id: str) -> DriftAnalysis:
    """
    Get drift analysis for backtest.

    Analyzes data drift across vintages and impact of data revisions
    on model performance.

    Parameters
    ----------
    backtest_id : str
        Backtest identifier

    Returns
    -------
    DriftAnalysis
        Drift metrics and revision impact

    Examples
    --------
    GET /backtest/drift-analysis/550e8400-e29b-41d4-a716-446655440000
    """
    # The work below blocks (file reads, pandas, model fits), so it runs in a worker
    # thread and the event loop stays free to serve other requests.
    return await asyncio.to_thread(_get_drift_analysis_blocking, backtest_id)


def _get_drift_analysis_blocking(backtest_id: str):
    """Blocking body of the route above; runs in a worker thread."""
    validate_safe_id(backtest_id, "backtest_id")
    try:
        backtest = _load_backtest(backtest_id)
        if backtest is None:
            raise HTTPException(status_code=404, detail=f"Backtest not found: {backtest_id}")

        if backtest["status"] != "completed":
            raise HTTPException(
                status_code=400, detail="Drift analysis only available for completed backtests"
            )

        try:
            import py_backtest.backtest_results  # noqa: F401
        except ImportError:
            raise HTTPException(status_code=501, detail="py_backtest package not available")

        # Build BacktestResults object from stored data
        bt_results = _get_backtest_results_obj(backtest_id)

        def _finite(value) -> Optional[float]:
            """A finite float, or None for a missing or infinite value."""
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if np.isfinite(number) else None

        # Fold RMSE per vintage and its change from the first vintage
        vintage_drift = []
        try:
            drift_df = bt_results.analyze_vintage_drift(metric="rmse")
            for _, row in drift_df.iterrows():
                drift_pct = _finite(row["drift_pct"])
                vintage_drift.append(
                    {
                        "wflow_id": str(row["wflow_id"]),
                        "vintage": str(row["vintage_date"]),
                        "drift_score": drift_pct / 100.0 if drift_pct is not None else None,
                        "metric_value": _finite(row["metric_value"]),
                        "drift_from_start": _finite(row["drift_from_start"]),
                        "drift_pct": drift_pct,
                        "significant": (
                            abs(drift_pct) > DRIFT_THRESHOLD_PCT if drift_pct is not None else False
                        ),
                    }
                )
        except Exception as e:
            logger.warning(f"Could not compute vintage drift: {e}")

        # Recent window against the earlier vintages (library monitoring summary)
        degradation = None
        try:
            summary = bt_results.detect_performance_degradation(
                metric="rmse", threshold_pct=DRIFT_THRESHOLD_PCT, window=DRIFT_WINDOW
            )
            degradation = {
                "metric": "rmse",
                "threshold_pct": DRIFT_THRESHOLD_PCT,
                "window": DRIFT_WINDOW,
                "has_degradation": bool(summary["has_degradation"]),
                # The library reports 0 when no workflow could be compared; that is not a
                # measured change, so it is left missing.
                "degradation_pct": (
                    _finite(summary["degradation_pct"]) if summary["n_total"] else None
                ),
                "recent_avg": _finite(summary["recent_avg"]),
                "historical_avg": _finite(summary["historical_avg"]),
                "trend": str(summary["trend"]),
                "affected_workflows": [str(w) for w in summary["affected_workflows"]],
                # Workflows with at least window + 1 vintages; 0 means too few to compare.
                "n_workflows_compared": int(summary["n_total"]),
                "details": [
                    {
                        "wflow_id": str(d["wflow_id"]),
                        "historical_avg": _finite(d["historical_avg"]),
                        "recent_avg": _finite(d["recent_avg"]),
                        "degradation_pct": _finite(d["degradation_pct"]),
                        "is_degraded": bool(d["is_degraded"]),
                        "trend": str(d["trend"]),
                    }
                    for d in summary["details"]
                ],
            }
        except Exception as e:
            logger.warning(f"Could not compute performance degradation: {e}")

        # Compute revision impact from persisted vintage data
        revision_impact = None
        try:
            vintage_data = _load_vintage_data(backtest_id)
            cv_config = backtest.get("vintage_cv_config", {})
            if vintage_data is not None:
                as_of_col = cv_config.get("vintage_col", "as_of_date")
                date_col = cv_config.get("date_col", "date")
                rev_df = bt_results.analyze_revision_magnitude(
                    vintage_data=vintage_data,
                    as_of_col=as_of_col,
                    date_column=date_col,
                )
                if len(rev_df) > 0:
                    revision_impact = {
                        "avg_revision_magnitude": float(rev_df["revision"].abs().mean()),
                        "max_revision_magnitude": float(rev_df["revision"].abs().max()),
                        "avg_revision_pct": (
                            float(rev_df["revision_pct"].abs().mean())
                            if "revision_pct" in rev_df.columns
                            and rev_df["revision_pct"].notna().any()
                            else None
                        ),
                        "n_observations": len(rev_df),
                    }
        except Exception as e:
            logger.warning(f"Could not compute revision impact: {e}")

        logger.debug(f"Retrieved drift analysis for {backtest_id}")

        return DriftAnalysis(
            backtest_id=backtest_id,
            vintage_drift=vintage_drift,
            degradation=degradation,
            revision_impact=revision_impact,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get drift analysis: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get drift analysis: {str(e)}")


# ---------------------------------------------------------------------------
# Route: Visualization data
# ---------------------------------------------------------------------------


@router.get("/visualize/{backtest_id}/{plot_type}", response_model=BacktestVisualization)
async def get_backtest_visualization(backtest_id: str, plot_type: str) -> BacktestVisualization:
    """
    Get visualization data for backtest.

    Parameters
    ----------
    backtest_id : str
        Backtest identifier
    plot_type : str
        Type of visualization: accuracy_over_time, horizon_comparison,
        vintage_drift, revision_impact

    Returns
    -------
    BacktestVisualization
        Data formatted for plotting

    Examples
    --------
    GET /backtest/visualize/550e8400-e29b-41d4-a716-446655440000/accuracy_over_time
    """
    # The work below blocks (file reads, pandas, model fits), so it runs in a worker
    # thread and the event loop stays free to serve other requests.
    return await asyncio.to_thread(_get_backtest_visualization_blocking, backtest_id, plot_type)


def _get_backtest_visualization_blocking(backtest_id: str, plot_type: str):
    """Blocking body of the route above; runs in a worker thread."""
    validate_safe_id(backtest_id, "backtest_id")
    try:
        backtest = _load_backtest(backtest_id)
        if backtest is None:
            raise HTTPException(status_code=404, detail=f"Backtest not found: {backtest_id}")

        valid_plot_types = [
            "accuracy_over_time",
            "horizon_comparison",
            "vintage_drift",
            "revision_impact",
        ]

        if plot_type not in valid_plot_types:
            raise HTTPException(
                status_code=400, detail=f"Invalid plot type. Valid options: {valid_plot_types}"
            )

        if backtest["status"] != "completed":
            raise HTTPException(
                status_code=400, detail="Visualization only available for completed backtests"
            )

        try:
            import py_backtest.backtest_results  # noqa: F401
        except ImportError:
            raise HTTPException(status_code=501, detail="py_backtest package not available")

        bt_results = _get_backtest_results_obj(backtest_id)
        data = []

        if plot_type == "accuracy_over_time":
            try:
                metrics_df = bt_results.collect_metrics(by_vintage=True, summarize=False)
                # Pivot: one row per vintage_date with metric columns
                for vdate in metrics_df["vintage_date"].unique():
                    vdate_data = metrics_df[metrics_df["vintage_date"] == vdate]
                    row = {"date": str(vdate)}
                    for _, mrow in vdate_data.iterrows():
                        row[mrow["metric"]] = float(mrow["value"])
                    data.append(row)
            except Exception as e:
                logger.warning(f"accuracy_over_time failed: {e}")

        elif plot_type == "horizon_comparison":
            try:
                horizon_df = bt_results.compute_horizon_metrics()
                if len(horizon_df) > 0:
                    for _, row in horizon_df.iterrows():
                        data.append(
                            {
                                "horizon": str(row["relative_horizon"]),
                                "metric": row["metric"],
                                "value": float(row["value"]),
                                "wflow_id": row["wflow_id"],
                            }
                        )
                else:
                    # Fallback: use analyze_forecast_horizon
                    horizon_df = bt_results.analyze_forecast_horizon(metric="rmse")
                    for _, row in horizon_df.iterrows():
                        data.append(
                            {
                                "horizon": str(row["horizon"]),
                                "rmse": float(row["rmse"]),
                                "n_folds": int(row["n_folds"]),
                            }
                        )
            except Exception as e:
                logger.warning(f"horizon_comparison failed: {e}")

        elif plot_type == "vintage_drift":
            try:
                drift_df = bt_results.analyze_vintage_drift(metric="rmse")
                for _, row in drift_df.iterrows():
                    data.append(
                        {
                            "vintage": str(row["vintage_date"]),
                            "drift_score": (
                                float(row["drift_pct"]) / 100.0
                                if pd.notna(row["drift_pct"])
                                else 0.0
                            ),
                            "metric_value": (
                                float(row["metric_value"]) if pd.notna(row["metric_value"]) else 0.0
                            ),
                            "drift_pct": (
                                float(row["drift_pct"]) if pd.notna(row["drift_pct"]) else 0.0
                            ),
                        }
                    )
            except Exception as e:
                logger.warning(f"vintage_drift failed: {e}")

        else:  # revision_impact
            try:
                vintage_data = _load_vintage_data(backtest_id)
                cv_config = backtest.get("vintage_cv_config", {})
                if vintage_data is not None:
                    as_of_col = cv_config.get("vintage_col", "as_of_date")
                    date_col = cv_config.get("date_col", "date")
                    rev_df = bt_results.analyze_revision_magnitude(
                        vintage_data=vintage_data,
                        as_of_col=as_of_col,
                        date_column=date_col,
                    )
                    # Summarize by column
                    for col in rev_df["column"].unique():
                        col_data = rev_df[rev_df["column"] == col]
                        data.append(
                            {
                                "feature": col,
                                "revision_magnitude": float(col_data["revision"].abs().mean()),
                                "revision_std": float(col_data["revision_std"].mean()),
                                "n_observations": len(col_data),
                                "max_revision": float(col_data["revision"].abs().max()),
                            }
                        )
                else:
                    logger.info("No vintage data available for revision impact visualization")
            except Exception as e:
                logger.warning(f"revision_impact failed: {e}")

        logger.debug(f"Retrieved {plot_type} visualization for {backtest_id}")

        return BacktestVisualization(
            backtest_id=backtest_id,
            plot_type=plot_type,
            data=data,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get visualization: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get visualization: {str(e)}")


# ---------------------------------------------------------------------------
# Route: List backtests
# ---------------------------------------------------------------------------


@router.get("/list")
async def list_backtests(
    workflow_id: Optional[str] = None,
    limit: int = Query(default=_LIST_DEFAULT_LIMIT, ge=1, le=_LIST_MAX_LIMIT),
) -> List[Dict[str, Any]]:
    """
    List stored backtests, newest first.

    Returns both in-memory and disk-persisted backtests. ``workflow_id``
    keeps only the backtests that were run on that workflow run, so a page can
    reload the last one. Each row names the workflow that was backtested
    (``wflow_id``) and the vintage settings it used. At most ``limit`` rows.

    Returns
    -------
    list
        List of backtest metadata
    """
    if workflow_id is not None:
        validate_safe_id(workflow_id, "workflow_id")
    # The work below blocks (file reads, pandas, model fits), so it runs in a worker
    # thread and the event loop stays free to serve other requests.
    return await asyncio.to_thread(_list_backtests_blocking, workflow_id, limit)


def _list_backtests_blocking(workflow_id: Optional[str] = None, limit: int = _LIST_MAX_LIMIT):
    """Blocking body of the route above; runs in a worker thread."""
    try:
        # Load any persisted backtests not yet in memory
        if _BACKTEST_DIR.exists():
            for meta_file in _BACKTEST_DIR.glob("*_meta.json"):
                bt_id = meta_file.stem.replace("_meta", "")
                if bt_id not in _backtests:
                    _load_backtest(bt_id)

        backtest_list = []
        # A snapshot: another request's thread may add or remove a backtest.
        for backtest_id, backtest_data in list(_backtests.items()):
            if workflow_id is not None and backtest_data.get("workflow_id") != workflow_id:
                continue
            backtest_list.append(
                {
                    "backtest_id": backtest_id,
                    "name": backtest_data.get("name"),
                    "type": backtest_data.get("type"),
                    "status": backtest_data["status"],
                    "n_folds": backtest_data.get("n_folds"),
                    "created_at": backtest_data["created_at"],
                    "completed_at": backtest_data.get("completed_at"),
                    "workflow_id": backtest_data.get("workflow_id"),
                    "wflow_id": _backtested_wflow_id(backtest_data),
                    "vintage_cv_config": backtest_data.get("vintage_cv_config"),
                }
            )

        # Newest first: the timestamps are ISO text written by this module.
        backtest_list.sort(key=lambda row: str(row["created_at"]), reverse=True)
        return backtest_list[:limit]

    except Exception as e:
        logger.error(f"Failed to list backtests: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list backtests: {str(e)}")


# ---------------------------------------------------------------------------
# Route: Delete backtest
# ---------------------------------------------------------------------------


@router.delete("/delete/{backtest_id}")
async def delete_backtest(backtest_id: str) -> dict:
    """
    Delete a backtest and its persisted artifacts.

    Parameters
    ----------
    backtest_id : str
        Backtest identifier to delete

    Returns
    -------
    dict
        Deletion confirmation
    """
    # The work below blocks (file reads, pandas, model fits), so it runs in a worker
    # thread and the event loop stays free to serve other requests.
    return await asyncio.to_thread(_delete_backtest_blocking, backtest_id)


def _delete_backtest_blocking(backtest_id: str):
    """Blocking body of the route above; runs in a worker thread."""
    validate_safe_id(backtest_id, "backtest_id")
    try:
        # One step under the lock: no reader loads files that are being removed,
        # and a backtest cannot start or finish between the check and the removal.
        with _backtests_lock:
            backtest = _load_backtest(backtest_id)
            if backtest is None:
                raise HTTPException(status_code=404, detail=f"Backtest not found: {backtest_id}")

            if backtest.get("status") == "running":
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Backtest {backtest_id} is still running and cannot be deleted yet. "
                        f"Wait until GET {settings.API_PREFIX}/backtest/status/{backtest_id} "
                        "reports 'completed' or 'failed', then delete it."
                    ),
                )

            # Remove from memory
            _backtests.pop(backtest_id, None)

            # Remove from disk
            for path in [
                _backtest_meta_path(backtest_id),
                _backtest_results_path(backtest_id),
                _backtest_vintage_data_path(backtest_id),
            ]:
                if path.exists():
                    path.unlink()

        logger.info(f"Deleted backtest {backtest_id}")
        return {"status": "deleted", "backtest_id": backtest_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete backtest: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete backtest: {str(e)}")


class DieboldMarianoRequest(BaseModel):
    """Compare two backtest workflow IDs with the Diebold-Mariano test."""

    backtest_id: str
    model_a: str
    model_b: str
    metric: str = "rmse"
    alpha: float = 0.05


@router.post("/diebold-mariano")
async def diebold_mariano(request: DieboldMarianoRequest):
    """Run Diebold-Mariano significance on a persisted backtest result."""
    # The work below blocks (file reads, pandas, model fits), so it runs in a worker
    # thread and the event loop stays free to serve other requests.
    return await asyncio.to_thread(_diebold_mariano_blocking, request)


def _diebold_mariano_blocking(request: DieboldMarianoRequest):
    """Blocking body of the route above; runs in a worker thread."""
    try:
        obj = _backtests.get(request.backtest_id)
        if obj is None:
            raise KeyError(request.backtest_id)
        results_obj = obj.get("results")
        if results_obj is None:
            raise HTTPException(status_code=404, detail="No BacktestResults stored for this id")
        if not hasattr(results_obj, "diebold_mariano_test"):
            raise HTTPException(
                status_code=400,
                detail="Stored backtest does not support Diebold-Mariano (need BacktestResults)",
            )
        loss = "absolute" if request.metric in {"mae", "mape", "smape", "mase"} else "squared"
        return results_obj.diebold_mariano_test(
            model_a=request.model_a,
            model_b=request.model_b,
            loss=loss,
            alpha=request.alpha,
        )
    except HTTPException:
        raise
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Backtest {request.backtest_id} not found")
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
