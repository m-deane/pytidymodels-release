"""Pure helpers for the results routes (kept out of ``api/routes/results.py``).

* ``training_value_range`` -- real feature range taken from the fitted
  workflow's own training data, used by the PDP linear fallback when the test
  data parquet was not persisted (it needs ``pyarrow``).  Never fabricates a
  grid: returns ``None`` when no real data is available.
* ``build_summary_rows`` -- the /summary leaderboard pivot.  Rows are keyed by
  ``(model_id, group)`` because ``model_id`` deliberately excludes the group
  (``"<wflow_id> | <model>"``): keying by ``model_id`` alone collapsed a nested
  job's groups into one row.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _training_frames(fitted_wfs: Optional[dict], model_id: str) -> List[pd.DataFrame]:
    """Raw training frames of the fits behind ``model_id``.

    ``model_id`` is ``"<wflow_id> | <model>"`` while the pickle is keyed by
    ``wflow_id`` (and ``wflow_id__<group>`` for nested fits), so the wflow_id
    part is matched: an exact key wins, else every ``wflow_id__<group>`` fit.
    """
    if not fitted_wfs:
        return []
    wflow_id = model_id.split(" | ")[0].strip()
    keys = [k for k in (model_id, wflow_id) if k in fitted_wfs][:1]
    if not keys:
        keys = [k for k in fitted_wfs if str(k).startswith(f"{wflow_id}__")]
    frames = []
    for k in keys:
        data = getattr(fitted_wfs[k], "_raw_training_data", None)
        if isinstance(data, pd.DataFrame):
            frames.append(data)
    return frames


def training_value_range(
    fitted_wfs: Optional[dict], model_id: str, variable: str
) -> Optional[Tuple[float, float]]:
    """2%-98% quantile range of ``variable`` in the fitted workflow's training data.

    Returns ``None`` when the workflow, its raw training data, the column, or
    any finite numeric value is unavailable.
    """
    parts = [f[variable] for f in _training_frames(fitted_wfs, model_id) if variable in f.columns]
    if not parts:
        return None
    vals = pd.to_numeric(pd.concat(parts), errors="coerce").dropna()
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return None
    lo, hi = float(vals.quantile(0.02)), float(vals.quantile(0.98))
    if lo == hi:
        lo, hi = float(vals.min()), float(vals.max())
    return lo, hi


def build_summary_rows(
    stats: List[Dict[str, Any]],
    coefficients: List[Dict[str, Any]],
    outputs: Optional[List[Dict[str, Any]]] = None,
    models: Optional[List[str]] = None,
    include_counts: bool = False,
) -> List[Dict[str, Any]]:
    """Pivot long-format stats into one wide row per ``(model_id, group)``."""
    summary: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    collected: Dict[Tuple[Any, Any], Dict[str, List[tuple]]] = {}

    def _is_cv_origin(row: Dict[str, Any]) -> bool:
        return row.get("source") == "cv" or row.get("split") == "cv"

    for s in stats:
        model_id = s["model_id"]
        if models and model_id not in models:
            continue
        key0 = (model_id, s.get("group"))
        if key0 not in summary:
            summary[key0] = {
                "model_id": model_id,
                "model": s.get("model"),
                "wflow_id": s.get("wflow_id"),
                "group": s.get("group"),
            }
            collected[key0] = {}

        metric = s.get("metric")
        split = s.get("split")
        value = s.get("value")
        if metric is None or split is None:
            continue
        if metric == "formula":
            summary[key0]["formula"] = value
            continue
        collected[key0].setdefault(f"{split}_{metric}", []).append((_is_cv_origin(s), value))

    for key0, key_map in collected.items():
        for key, entries in key_map.items():
            cv_vals = [v for is_cv, v in entries if is_cv]
            final_vals = [v for is_cv, v in entries if not is_cv]
            summary[key0][key] = final_vals[-1] if final_vals else cv_vals[-1]
            if cv_vals:
                summary[key0][f"cv_{key}"] = cv_vals[-1]

    coefficient_index: Dict[tuple, List[str]] = {}
    for c in coefficients:
        if not isinstance(c, dict):
            continue
        idx = (c.get("model_id"), c.get("wflow_id"), c.get("group"))
        term = c.get("variable") or c.get("term")
        if not term or str(term).lower() in ("intercept", "(intercept)", "const"):
            continue
        coefficient_index.setdefault(idx, []).append(str(term))

    for (model_id, _g), row in summary.items():
        terms = coefficient_index.get((model_id, row.get("wflow_id"), row.get("group")))
        if not terms:
            terms = coefficient_index.get((model_id, row.get("wflow_id"), None))
        if terms:
            deduped = list(dict.fromkeys(terms))
            existing = row.get("formula", "")
            outcome = ""
            if isinstance(existing, str) and "~" in existing:
                outcome = existing.split("~", 1)[0].strip()
            row["formula"] = f"{outcome or 'outcome'} ~ {' + '.join(deduped)}"

    if include_counts:
        # Counts per (model_id, group) and per model_id alone; a row with no group
        # (global / ungrouped fits) keeps the whole-model count as before.
        counts: Dict[tuple, List[int]] = {}
        for o in outputs or []:
            mid = o.get("model_id")
            if mid is None:
                continue
            sp = o.get("split")
            for k in ((mid, o.get("group")), (mid, "__all__")):
                c = counts.setdefault(k, [0, 0, 0])
                c[0] += 1
                if sp == "train":
                    c[1] += 1
                elif sp == "test":
                    c[2] += 1
        for (model_id, group), row in summary.items():
            c = counts.get((model_id, group if group is not None else "__all__"), [0, 0, 0])
            row["n_obs"], row["n_train"], row["n_test"] = c

    return list(summary.values())
