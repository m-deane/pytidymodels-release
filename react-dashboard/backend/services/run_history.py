"""Run history: one small summary per stored result file.

The Experiments tab lists past runs from ``RESULTS_DIR``. A result file can be
tens of megabytes (every output row of every model), so a listing never parses
one it has already summarised: the first time a run is listed its summary is
written to ``RESULTS_DIR/_run_index/<job_id>.json`` together with the size and
modification time of the result file it was built from, and later listings
read that small file. A result file that changed since (a re-import under the
same id) is summarised again. A file that cannot be parsed, or that parses but
is not a run result (a report file, a cache, any other JSON the folder holds),
is remembered the same way, so it is not parsed again on every listing.
"""

from __future__ import annotations

import json
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from services.metric_registry import get_metric_info, normalize_metric_name

logger = logging.getLogger(__name__)

INDEX_DIR_NAME = "_run_index"
# Bumped when the stored entry changes meaning, so older entries are rebuilt.
# 2: a file that is not a run result is recorded as such and no longer listed.
# 3: the summary carries the data file name the run recorded (data_file_name).
SUMMARY_VERSION = 3

# The metric a run is summarised on when its file does not record one (runs
# saved before the primary metric was written to the result metadata).
DEFAULT_PRIMARY_METRIC = "rmse"

# Group labels of a fit that has no real panel groups.
_UNGROUPED_LABELS = frozenset({"", "global", "-", "all", "overall"})


def index_dir(results_dir: Path) -> Path:
    return results_dir / INDEX_DIR_NAME


def _is_ungrouped(group: Any) -> bool:
    return group is None or str(group).strip().lower() in _UNGROUPED_LABELS


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def model_scores(stats: List[Any], metric: str) -> Dict[str, Any]:
    """Every model's score on ``metric``, from long-format stats rows.

    Holdout (``split == "test"``) rows are used when the run has them, else
    cross-validation rows. A model fitted per group has one row per group and
    no row of its own, so its score is the mean of its groups; a model with an
    ungrouped row is scored on that row. ``scores`` maps a model id to
    ``(value, scope)``. A metric that cannot rank models (a diagnostic test, or
    a name the registry does not know) has no scores.
    """
    empty = {"metric": None, "minimize": None, "split": None, "scores": {}}
    info = get_metric_info(metric) if metric else None
    if info is None or not info.rankable:
        return empty
    canonical = info.canonical_name

    for split in ("test", "cv"):
        ungrouped: Dict[str, List[float]] = {}
        grouped: Dict[str, List[float]] = {}
        for row in stats:
            if not isinstance(row, dict) or row.get("split") != split:
                continue
            if normalize_metric_name(str(row.get("metric") or "")) != canonical:
                continue
            value = _finite(row.get("value"))
            if value is None:
                value = _finite(row.get("mean"))
            model = row.get("wflow_id") or row.get("model_id")
            if value is None or not model:
                continue
            bucket = ungrouped if _is_ungrouped(row.get("group")) else grouped
            bucket.setdefault(str(model), []).append(value)

        scores: Dict[str, tuple] = {}
        for model in set(ungrouped) | set(grouped):
            if model in ungrouped:
                values, scope = ungrouped[model], "model"
            else:
                values, scope = grouped[model], "mean_of_groups"
            scores[model] = (sum(values) / len(values), scope)
        if scores:
            return {
                "metric": canonical,
                "minimize": bool(info.minimize),
                "split": split,
                "scores": scores,
            }
    return empty


def best_primary_score(stats: List[Any], primary_metric: str) -> Dict[str, Any]:
    """The best model's score on ``primary_metric`` (see ``model_scores``).

    The direction comes from the metric registry; a metric that cannot rank
    models gets no value.
    """
    found = model_scores(stats, primary_metric)
    scores = found["scores"]
    if not scores:
        return {"value": None, "split": None, "model": None, "scope": None}
    pick = min if found["minimize"] else max
    model = pick(sorted(scores), key=lambda name: scores[name][0])
    value, scope = scores[model]
    return {"value": value, "split": found["split"], "model": model, "scope": scope}


def _text_or_none(value: Any) -> Optional[str]:
    """``value`` when it is non-empty text, else None: result files may hold anything."""
    return value if isinstance(value, str) and value else None


def is_run_result(results: Any) -> bool:
    """Whether a parsed JSON file has the shape of a stored run.

    Every writer of a run (the executor's ``save_results``, AutoML, the result
    importers) stores an object with an ``outputs`` list and a ``stats`` list;
    a file without them is some other JSON that happens to sit in the folder.
    """
    return (
        isinstance(results, dict)
        and isinstance(results.get("outputs"), list)
        and isinstance(results.get("stats"), list)
    )


def summarise_results(results: Dict[str, Any], primary_metric: Optional[str]) -> Dict[str, Any]:
    """The run-history fields of one parsed (and stats-normalised) result file."""
    metadata = results.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    stats = results.get("stats")
    stats = stats if isinstance(stats, list) else []

    model_types = sorted(
        {str(row["model"]) for row in stats if isinstance(row, dict) and row.get("model")}
    )
    model_ids = {
        str(row.get("wflow_id") or row.get("model_id"))
        for row in stats
        if isinstance(row, dict) and (row.get("wflow_id") or row.get("model_id"))
    }

    recorded = _text_or_none(metadata.get("primary_metric")) or _text_or_none(primary_metric)
    primary = recorded if recorded else DEFAULT_PRIMARY_METRIC
    best = best_primary_score(stats, primary)

    status = results.get("status")
    data_file = metadata.get("data_file")
    data_file_name = metadata.get("data_file_name")
    return {
        # A result file is written only once a run has produced results; files
        # saved before the status was recorded are therefore completed runs.
        "status": str(status) if isinstance(status, str) and status else "completed",
        "data_file": str(data_file) if isinstance(data_file, str) and data_file else None,
        "data_file_name": (
            data_file_name if isinstance(data_file_name, str) and data_file_name else None
        ),
        "models": model_types,
        "n_models": len(model_ids),
        "primary_metric": primary,
        "primary_metric_source": "run" if recorded else "default",
        "primary_value": best["value"],
        "primary_split": best["split"],
        "primary_scope": best["scope"],
        "best_model": best["model"],
        "fit_mode": _text_or_none(metadata.get("fit_mode")),
        "tuning_method": _text_or_none(metadata.get("tuning_method")),
        "outcome": run_outcome(metadata),
    }


def submitted_config(metadata: Any) -> Optional[Dict[str, Any]]:
    """The workflow configuration a run was submitted with, when the run stored it.

    Runs saved before the configuration was written to the result metadata
    have none.
    """
    if not isinstance(metadata, dict):
        return None
    config = metadata.get("workflow_config")
    return config if isinstance(config, dict) and config else None


def run_outcome(metadata: Any) -> Optional[str]:
    """The outcome column of a run, from its stored configuration."""
    config = submitted_config(metadata)
    roles = config.get("column_roles") if config else None
    if not isinstance(roles, dict):
        return None
    return _text_or_none(roles.get("target"))


# ---------------------------------------------------------------------------
# Run names
# ---------------------------------------------------------------------------

NAMES_DIR_NAME = "_run_names"
MAX_RUN_NAME = 80


def names_dir(results_dir: Path) -> Path:
    return results_dir / NAMES_DIR_NAME


def clean_run_name(raw: Any) -> str:
    """A run name as it is stored: one line, at most ``MAX_RUN_NAME`` characters.

    Raises ``ValueError`` with a sentence for the user when the text cannot be
    a name. An empty result means "no name".
    """
    if not isinstance(raw, str):
        raise ValueError("A run name must be text.")
    if any(ord(ch) < 32 and ch not in "\t\n\r" or ord(ch) == 127 for ch in raw):
        raise ValueError("A run name cannot contain control characters.")
    name = " ".join(raw.split())
    if len(name) > MAX_RUN_NAME:
        raise ValueError(f"A run name can be at most {MAX_RUN_NAME} characters.")
    return name


def read_run_name(results_dir: Path, job_id: str) -> Optional[str]:
    """The name the user gave a run, or None."""
    try:
        stored = json.loads((names_dir(results_dir) / f"{job_id}.json").read_text())
    except (OSError, ValueError):
        return None
    name = stored.get("name") if isinstance(stored, dict) else None
    return name if isinstance(name, str) and name else None


def write_run_name(results_dir: Path, job_id: str, name: str) -> Optional[str]:
    """Store (or, for an empty name, remove) a run's name. ``name`` is already clean."""
    path = names_dir(results_dir) / f"{job_id}.json"
    if not name:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"name": name}))
    tmp.replace(path)
    return name


# ---------------------------------------------------------------------------
# Search, filter and sort over run rows
# ---------------------------------------------------------------------------

SORT_KEYS = ("ran_at", "name", "data_file", "n_models", "primary_value", "status")


def run_matches(
    run: Dict[str, Any],
    *,
    q: Optional[str] = None,
    status: Optional[str] = None,
    fit_mode: Optional[str] = None,
) -> bool:
    """Whether a run row passes the search text and the two filters.

    ``q`` is matched, ignoring case, against the run's name, data file name
    and id, outcome, model types, best model and job id.
    """
    if status and run.get("status") != status:
        return False
    if fit_mode and run.get("fit_mode") != fit_mode:
        return False
    needle = (q or "").strip().lower()
    if not needle:
        return True
    fields: List[Any] = [
        run.get("name"),
        run.get("data_file_name"),
        run.get("data_file_id"),
        run.get("outcome"),
        run.get("best_model"),
        run.get("job_id"),
    ]
    fields.extend(run.get("models") or [])
    return any(isinstance(text, str) and needle in text.lower() for text in fields)


def _sort_value(run: Dict[str, Any], key: str) -> Any:
    if key == "data_file":
        value = run.get("data_file_name") or run.get("data_file_id")
    else:
        value = run.get(key)
    return value.lower() if isinstance(value, str) else value


def sort_runs(runs: List[Dict[str, Any]], key: str, descending: bool) -> List[Dict[str, Any]]:
    """Rows ordered by ``key``. A row with no value for it goes last either way.

    The input order (newest first) breaks ties.
    """
    if key not in SORT_KEYS:
        raise ValueError(f"Unknown sort key: {key}")
    have = [run for run in runs if _sort_value(run, key) is not None]
    missing = [run for run in runs if _sort_value(run, key) is None]
    have.sort(key=lambda run: _sort_value(run, key), reverse=descending)
    return have + missing


# ---------------------------------------------------------------------------
# Two runs side by side
# ---------------------------------------------------------------------------

# Compared whenever both runs have them, after each run's own primary metric.
COMPARE_METRICS = ("rmse", "mae", "r_squared")


def compare_metric(metric: str, stats_a: List[Any], stats_b: List[Any]) -> Optional[Dict[str, Any]]:
    """Both runs' best score on one metric, and which run is better.

    ``better`` is "a", "b" or "tie" only when both runs have a score computed
    on the same kind of rows (both holdout, or both cross-validation); a
    holdout score is never ranked against a cross-validation score. Returns
    None for a metric that cannot rank models.
    """
    info = get_metric_info(metric) if metric else None
    if info is None or not info.rankable:
        return None
    sides = {"a": best_primary_score(stats_a, metric), "b": best_primary_score(stats_b, metric)}
    a, b = sides["a"], sides["b"]
    better: Optional[str] = None
    reason: Optional[str] = None
    if a["value"] is None or b["value"] is None:
        reason = "missing"
    elif a["split"] != b["split"]:
        reason = "different_rows"
    elif a["value"] == b["value"]:
        better = "tie"
    else:
        a_wins = a["value"] < b["value"] if info.minimize else a["value"] > b["value"]
        better = "a" if a_wins else "b"
    return {
        "metric": info.canonical_name,
        "minimize": bool(info.minimize),
        "a": a,
        "b": b,
        "better": better,
        "not_ranked_reason": reason,
    }


def compare_metrics(
    primary_a: Optional[str], primary_b: Optional[str], stats_a: List[Any], stats_b: List[Any]
) -> List[Dict[str, Any]]:
    """One row per metric: each run's primary metric first, then the standard three."""
    rows: List[Dict[str, Any]] = []
    seen = set()
    for name in (primary_a, primary_b, *COMPARE_METRICS):
        canonical = normalize_metric_name(name) if name else None
        if not canonical or canonical in seen:
            continue
        seen.add(canonical)
        row = compare_metric(canonical, stats_a, stats_b)
        if row is not None and (row["a"]["value"] is not None or row["b"]["value"] is not None):
            rows.append(row)
    return rows


def _read_index_entry(path: Path, size: int, mtime_ns: int) -> Optional[Dict[str, Any]]:
    """The stored summary of a result file, if it was built from this exact file."""
    try:
        entry = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(entry, dict) or entry.get("version") != SUMMARY_VERSION:
        return None
    if entry.get("result_size") != size or entry.get("result_mtime_ns") != mtime_ns:
        return None
    return entry


def _write_index_entry(path: Path, entry: Dict[str, Any]) -> None:
    """Store a summary. A write failure only costs the next listing a re-parse."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry))
        tmp.replace(path)
    except OSError as exc:
        logger.warning("Could not store run summary %s: %s", path, exc)


def run_summary(
    job_id: str,
    result_path: Path,
    results_dir: Path,
    *,
    load: Callable[[Path], Dict[str, Any]],
    primary_metric: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Summary of one result file, or None when it cannot be read or is not a run.

    ``load`` parses and normalises the result file; it is called only when no
    stored summary matches the file's current size and modification time.
    """
    try:
        stat = result_path.stat()
    except OSError:
        return None
    entry_path = index_dir(results_dir) / f"{job_id}.json"
    entry = _read_index_entry(entry_path, stat.st_size, stat.st_mtime_ns)
    if entry is None:
        entry = {
            "version": SUMMARY_VERSION,
            "result_size": stat.st_size,
            "result_mtime_ns": stat.st_mtime_ns,
        }
        try:
            results = load(result_path)
            if not isinstance(results, dict):
                raise ValueError("result file is not a JSON object")
            if is_run_result(results):
                entry["summary"] = summarise_results(results, primary_metric)
            else:
                logger.info("%s is not a run result; not listed", result_path.name)
                entry["not_a_run"] = True
        except Exception as exc:  # corrupt, truncated or unreadable file
            logger.warning("Skipping unreadable result file %s: %s", result_path.name, exc)
            entry["unreadable"] = True
        _write_index_entry(entry_path, entry)
    if entry.get("unreadable") or not isinstance(entry.get("summary"), dict):
        return None
    summary = dict(entry["summary"])
    summary["job_id"] = job_id
    summary["ran_at"] = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
    return summary


def result_files(results_dir: Path) -> List[os.DirEntry]:
    """Every ``<name>.json`` file directly in ``results_dir``, newest first.

    Only the directory entries are read (name and modification time): no file
    is opened, so the list can hold files that are not runs; ``run_summary``
    tells them apart. Names starting with ``_`` are the dashboard's own
    bookkeeping (the job store), not runs.
    """
    try:
        entries = [
            entry
            for entry in os.scandir(results_dir)
            if entry.name.endswith(".json")
            and not entry.name.startswith("_")
            and entry.is_file(follow_symlinks=False)
        ]
    except OSError:
        return []
    entries.sort(key=lambda e: (e.stat(follow_symlinks=False).st_mtime_ns, e.name), reverse=True)
    return entries
