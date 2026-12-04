"""Pins for the 2026-10-14 restore of ``step_temporal_resample`` (#241 / #242).

#241 put the step back on ``Recipe`` and split multi-outcome names so bake
keeps every target. #242 listed it in the MCP timeseries catalog. The bake
behaviour itself is in ``test_step_temporal_resample.py`` (needs pandas).
These cases are stdlib-only: they exec the two helpers from source and read
the catalog / wrappers as text, so a revert is visible here without the
recipe stack.

Run with ``--noconftest`` in a checkout that has no pandas: the root
conftest imports it.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path
from typing import Optional

from py_mcp.tools._model_constants import STEP_CATEGORIES

REPO = Path(__file__).resolve().parents[2]
SELECTORS = REPO / "py_recipes" / "selectors.py"
ALIASES = REPO / "py_recipes" / "front_door" / "aliases.py"
FRONT_DOOR = REPO / "py_recipes" / "front_door"
RESAMPLE_STEP = REPO / "py_recipes" / "steps" / "timeseries_resample.py"


def _exec_function(path: Path, name: str, namespace: dict) -> object:
    """Compile one top-level function from ``path`` and return it."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            code = compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec")
            ns = dict(namespace)
            exec(code, ns)  # noqa: S102 — load the helper under test from source
            return ns[name]
    raise AssertionError(f"{path} has no function {name}")


def _outcome_name_set():
    return _exec_function(SELECTORS, "_outcome_name_set", {})


def _resolve_date_column_name():
    return _exec_function(
        ALIASES,
        "_resolve_date_column_name",
        {"Optional": Optional, "warnings": warnings},
    )


# --------------------------------------------------------------------------- MCP catalog (#242)


def test_step_temporal_resample_is_in_the_mcp_timeseries_catalog():
    """A missing catalog row hides the restored step from every MCP client."""
    names = [name for name, _desc in STEP_CATEGORIES["timeseries"]]
    assert names.count("step_temporal_resample") == 1
    assert names.index("step_temporal_resample") == names.index("step_lead") + 1


def test_catalog_description_says_it_aggregates_onto_a_pandas_offset():
    desc = dict(STEP_CATEGORIES["timeseries"])["step_temporal_resample"]
    assert "pandas offset" in desc
    assert "Aggregate" in desc


# --------------------------------------------------------------------------- _outcome_name_set (#241 leak)


def test_multi_outcome_formula_splits_on_plus():
    """``data._recipe_outcome`` is the left-hand side, not a column name.

    Treating ``"y1 + y2"`` as one name matches nothing, drops both targets,
    and the unsupervised bake path rejoins the first N daily labels onto
    weekly rows by RangeIndex.
    """
    assert _outcome_name_set()("y1 + y2") == {"y1", "y2"}


def test_outcome_names_are_stripped_and_empty_tokens_dropped():
    assert _outcome_name_set()(" y1 +  + y2 ") == {"y1", "y2"}
    assert _outcome_name_set()("") == set()
    assert _outcome_name_set()(" + ") == set()


def test_single_outcome_is_unchanged():
    assert _outcome_name_set()("sales") == {"sales"}
    assert _outcome_name_set()(" sales ") == {"sales"}


def test_resample_prep_calls_outcome_name_set():
    """The helper is load-bearing only if prep actually uses it."""
    src = RESAMPLE_STEP.read_text(encoding="utf-8")
    assert "from py_recipes.selectors import _outcome_name_set" in src
    assert "_outcome_name_set(outcome)" in src


# --------------------------------------------------------------------------- date-column aliases (#241)


def test_date_column_default_is_date():
    resolve = _resolve_date_column_name()
    assert resolve("step_temporal_resample") == "date"


def test_canonical_date_column_wins_without_a_warning():
    resolve = _resolve_date_column_name()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve("step_temporal_resample", date_column="timestamp") == "timestamp"
    assert caught == []


def test_date_col_alias_is_honored_and_warns():
    resolve = _resolve_date_column_name()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve("step_temporal_resample", date_col="ts") == "ts"
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert "date_col" in str(caught[0].message)
    assert "date_column" in str(caught[0].message)


def test_time_column_alias_is_honored_and_warns():
    resolve = _resolve_date_column_name()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert resolve("step_ragged_edge", time_column="obs_time") == "obs_time"
    assert len(caught) == 1
    assert issubclass(caught[0].category, DeprecationWarning)
    assert "time_column" in str(caught[0].message)


def test_matching_aliases_are_accepted():
    resolve = _resolve_date_column_name()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert (
            resolve(
                "step_temporal_resample",
                date_column="date",
                date_col="date",
                time_column="date",
            )
            == "date"
        )
    assert caught == []


def test_conflicting_aliases_raise():
    resolve = _resolve_date_column_name()
    try:
        resolve("step_temporal_resample", date_column="date", date_col="timestamp")
    except ValueError as exc:
        msg = str(exc)
        assert "step_temporal_resample" in msg
        assert "date" in msg and "timestamp" in msg
    else:
        raise AssertionError("conflicting names must not silently pick one column")


def test_recipe_wrappers_route_aliases_through_the_helper():
    """A wrapper that assigns ``date_column = date_col or "date"`` skips the
    conflict check and the deprecation warning."""
    src = "\n".join(path.read_text(encoding="utf-8") for path in sorted(FRONT_DOOR.glob("*.py")))
    for step_name in ("step_temporal_resample", "step_ragged_edge"):
        start = src.index(f"def {step_name}(")
        end = src.index("\n    def ", start + 1)
        body = src[start:end]
        assert "_resolve_date_column_name(" in body
        assert f'"{step_name}"' in body or f"'{step_name}'" in body
        assert "date_col=date_col" in body
        assert "time_column=time_column" in body
        assert 'default="date"' in body
