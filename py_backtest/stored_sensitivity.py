"""Sensitivity over the fits a backtest kept (``keep_fits=True``).

Shared by :meth:`BacktestResults.sensitivity` and
:meth:`BacktestResultsGrouped.sensitivity`. Each stored fold holds the
``WorkflowFit`` trained on that vintage and the point-in-time test frame it was
scored on, so the analysis uses the fits that were actually backtested and never
the rows they were trained on. ``py_sensitivity`` is imported lazily so
``py_backtest`` gains no import-time dependency on it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

# Score columns that identify or count rows rather than measure a variable.
_NON_METRIC_COLUMNS = frozenset({"rank", "n_samples_used"})


def no_fits_error(owner: str) -> ValueError:
    """The refusal for a result that holds no fold fits (default or old pickle)."""
    return ValueError(
        "%s holds no fitted models, so sensitivity() has nothing to score. Refit with "
        "fit_backtests(..., keep_fits=True) (or fit_backtests_grouped(..., keep_fits=True)). "
        "Results saved before keep_fits existed cannot be read this way." % owner
    )


def _metric_columns(scores: pd.DataFrame) -> List[str]:
    return [
        column
        for column in scores.columns
        if column not in _NON_METRIC_COLUMNS
        and pd.api.types.is_numeric_dtype(scores[column])
        and not pd.api.types.is_bool_dtype(scores[column])
        and scores[column].notna().any()
    ]


def _reraise_with_fold(exc: Exception, wflow_id: Any, fold_idx: Any) -> None:
    message = "wflow_id=%r fold_idx=%r: %s" % (wflow_id, fold_idx, exc)
    try:
        raise type(exc)(message) from exc
    except TypeError:  # exception class with a non-string constructor
        raise RuntimeError(message) from exc


def stored_fit_sensitivity(
    entries: Sequence[Tuple[Dict[str, Any], Dict[str, Any]]],
    lead_columns: Sequence[str],
    owner: str,
    method: str,
    variables: Optional[Sequence[str]],
    caveats: bool,
    method_kwargs: Dict[str, Any],
) -> pd.DataFrame:
    """Run ``py_sensitivity.sensitivity`` on every stored fold fit.

    Parameters
    ----------
    entries:
        ``(lead_values, fold)`` pairs. ``lead_values`` maps each name in
        ``lead_columns`` (for example ``wflow_id``) to its value; ``fold`` is a
        fold dict that may hold ``"fit"`` and ``"test"``.
    lead_columns:
        Names of the leading identifier columns, in order.
    owner:
        Class name used in the no-fits message.
    method, variables, caveats, method_kwargs:
        Forwarded to ``py_sensitivity.sensitivity``.

    Returns
    -------
    pandas.DataFrame
        ``[*lead_columns, fold_idx, vintage_date, feature, metric, value]``, one
        row per fold, feature and numeric score column. ``attrs['caveats']``
        lists every fold's caveats as ``{**lead_values, fold_idx, **caveat}``.

    Raises
    ------
    ValueError
        When no fold holds a fit.
    SensitivityError
        From the point-in-time guard (every analysed predictor constant or
        NaN in a fold's test frame) or from ``sensitivity`` itself, with the
        ``wflow_id`` and ``fold_idx`` added to the message.
    """
    from py_sensitivity import sensitivity
    from py_sensitivity.stability import (
        _analysed_predictors,
        _check_assessment_predictors,
        _infer_target,
    )

    stored = [(lead, fold) for lead, fold in entries if fold.get("fit") is not None]
    if not stored:
        raise no_fits_error(owner)

    frames: List[pd.DataFrame] = []
    caveat_rows: List[dict] = []
    head = list(lead_columns) + ["fold_idx", "vintage_date", "feature", "metric", "value"]
    for lead, fold in stored:
        fold_idx = fold.get("fold_idx")
        label = lead.get("wflow_id", next(iter(lead.values()), None))
        fit, test = fold["fit"], fold["test"]
        try:
            _guard_fold(
                fit,
                test,
                variables,
                fold,
                fold_idx,
                _analysed_predictors,
                _check_assessment_predictors,
                _infer_target,
            )
            result = sensitivity(
                fit, test, method=method, variables=variables, caveats=caveats, **method_kwargs
            )
        except Exception as exc:
            _reraise_with_fold(exc, label, fold_idx)
        scores = result.scores
        vintage_date = (fold.get("vintage_info") or {}).get("vintage_date")
        for column in _metric_columns(scores):
            frame = pd.DataFrame(
                {
                    "feature": scores["feature"].to_numpy(),
                    "metric": column,
                    "value": scores[column].to_numpy(dtype=float),
                }
            )
            frame["fold_idx"] = fold_idx
            frame["vintage_date"] = vintage_date
            for name, value in lead.items():
                frame[name] = value
            frames.append(frame[head])
        for caveat in result.metadata.get("caveats") or []:
            caveat_rows.append({**lead, "fold_idx": fold_idx, **caveat})

    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=head)
    out.attrs["caveats"] = caveat_rows
    return out


def _guard_fold(fit, test, variables, fold, fold_idx, analysed, check, infer_target) -> None:
    """Point-in-time guard on a stored fold's test frame (skipped when no target is readable)."""
    workflow = getattr(fit, "workflow", None)
    try:
        target = infer_target(workflow, test)
    except ValueError:
        return
    columns = analysed(workflow, test, target)
    if variables is not None:
        columns = [column for column in columns if column in set(variables)]
    check(test, columns, "fold %s" % (fold_idx,), fold.get("future_predictors") or "n/a")
