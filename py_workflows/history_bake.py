"""
Shared history-aware recipe baking helpers (ultrareview FEAT-HIST).

Recipes with history-dependent steps (lag, lead, diff, rolling, ewm, expanding,
pct_change, stationary, cumcount_sign, hampel, impute_locf, ...; see
``py_recipes.history_registry``) need training rows prepended before
``bake()`` so the first OOS rows get complete features. ``WorkflowFit`` methods (predict, evaluate,
conformal, update) delegate here so detection + concat logic stays in one place.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from py_recipes.history_registry import is_history_step


def recipe_needs_history(recipe: Any) -> bool:
    """Return True when a prepared recipe has history-dependent steps.

    The step list is the shared registry in ``py_recipes.history_registry``
    (also used by ``py_sensitivity``), so the lists cannot drift apart.
    """
    if recipe is None or not hasattr(recipe, "prepared_steps"):
        return False
    return any(is_history_step(step) for step in recipe.prepared_steps)


def _is_row_dropping_step(step: Any) -> bool:
    """True for steps whose bake() deletes rows (horizon hazard for forecast)."""
    name = step.__class__.__name__.lower().replace("_", "")
    return "naomit" in name or name in {"stepdropna", "dropna"}


def _history_index(frame: pd.DataFrame, src: int) -> pd.MultiIndex:
    """Tag rows so a later bake can tell test rows from history after row drops.

    The label level is the caller's index. A numeric marker column would be
    consumed by normalize or PCA, so the tag lives on the index instead.
    """
    n_rows = len(frame)
    return pd.MultiIndex.from_arrays(
        [
            [src] * n_rows,
            list(range(n_rows)),
            list(frame.index),
        ],
        names=["__src__", "__pos__", "__label__"],
    )


def _rows_from_history_bake(baked_combined: pd.DataFrame, n_new: int) -> pd.DataFrame:
    """Keep the test rows and their original labels when the tag survived."""
    index = baked_combined.index
    if isinstance(index, pd.MultiIndex) and "__src__" in index.names and "__label__" in index.names:
        src = index.get_level_values("__src__")
        labels = index.get_level_values("__label__")
        positions = [i for i, value in enumerate(src) if value == 1]
        baked = baked_combined.iloc[positions].copy()
        baked.index = pd.Index([labels[i] for i in positions])
        return baked
    if "__is_test__" in baked_combined.columns:
        baked = baked_combined[baked_combined["__is_test__"] == True].copy()  # noqa: E712
        return baked.reset_index(drop=True)
    return baked_combined.tail(n_new).reset_index(drop=True)


def _bake_skip_row_droppers(prepared_recipe: Any, data: pd.DataFrame) -> pd.DataFrame:
    """Bake while skipping StepNaOmit so a NaN-outcome horizon is not deleted."""
    result = data.copy()
    fold_context = getattr(prepared_recipe, "fold_context", None)
    result.attrs["_fold_context"] = fold_context
    recipe_obj = getattr(prepared_recipe, "recipe", None)
    for prepared_step in getattr(prepared_recipe, "prepared_steps", []):
        if _is_row_dropping_step(prepared_step):
            continue
        if recipe_obj is not None and hasattr(recipe_obj, "_attach_outcome_context"):
            recipe_obj._attach_outcome_context(result)
        result = prepared_step.bake(result)
    return result.copy()


def bake_with_history(
    prepared_recipe: Any,
    new_data: pd.DataFrame,
    history_df: Optional[pd.DataFrame],
    *,
    drop_columns: Optional[list] = None,
    preserve_new_rows: bool = False,
) -> pd.DataFrame:
    """
    Bake ``new_data`` with optional training history prepended.

    Args:
        prepared_recipe: Fitted recipe (``PreparedRecipe``) with ``.bake()``
        new_data: Rows to bake (prediction / test / calibration window)
        history_df: Raw training history used as lag/roll context; when None
            falls back to ``prepared_recipe.bake(new_data)`` (optionally with
            columns dropped)
        drop_columns: Columns to strip from both history and new_data before
            baking (e.g. outcome when ``recipe_prepped_without_outcome``)
        preserve_new_rows: If True, skip row-dropping steps (``StepNaOmit``)
            so a NaN-outcome forecast horizon is not deleted. History rows
            still provide lag context.

    Returns:
        Baked frame containing only the ``new_data`` rows (history trimmed)
    """
    drop_columns = [c for c in (drop_columns or []) if c]

    def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
        out = frame
        if drop_columns:
            out = out.drop(columns=[c for c in drop_columns if c in out.columns], errors="ignore")
        return out

    def _bake(frame: pd.DataFrame) -> pd.DataFrame:
        if preserve_new_rows:
            return _bake_skip_row_droppers(prepared_recipe, frame)
        return prepared_recipe.bake(frame)

    bake_new = _prepare(new_data)
    if history_df is None:
        return _bake(bake_new)

    train = _prepare(history_df).copy()
    test = bake_new.copy()

    # A column present in training history but genuinely absent from the OOS
    # frame (e.g. a future covariate that's simply unknown at inference time)
    # must NOT be silently resurrected by pd.concat's outer-join column union
    # below -- that would smuggle real historical values into the leading OOS
    # rows via shift()/rolling() (NaN only once the history tail is exhausted),
    # so every step's own `missing = [c for c in self.columns if c not in
    # data.columns]` check (F-021 / apply_at_inference §4.4) never sees the
    # column as missing and neither the strict ValueError nor the graceful
    # NaN-fill ever fires -- the caller instead gets a silently row-truncated
    # result once hardhat's forge() drops the NaN-derived feature rows.
    # Dropping it from the history slice too keeps it genuinely absent from
    # `combined`, matching what a plain `prepared_recipe.bake(new_data)` call
    # (no history) would see for that column.
    genuinely_missing = [c for c in train.columns if c not in test.columns]
    if genuinely_missing:
        train = train.drop(columns=genuinely_missing)

    train["__is_test__"] = False
    test["__is_test__"] = True
    train.index = _history_index(train, 0)
    test.index = _history_index(test, 1)
    combined = pd.concat([train, test])
    baked_combined = _bake(combined)
    baked = _rows_from_history_bake(baked_combined, len(bake_new))
    if "__is_test__" in baked.columns:
        baked = baked.drop(columns=["__is_test__"])
    return baked
