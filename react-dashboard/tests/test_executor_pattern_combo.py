"""Feature-2 regression tests for the dashboard executor's pattern_combo
column-selector branch.

The frontend sends a column-config dict of the shape:

    {"type": "pattern_combo",
     "include_contains": ["margin", "lag"], "include_starts_with": [],
     "include_ends_with": [], "exclude_contains": ["sin"],
     "exclude_starts_with": [], "exclude_ends_with": ["roll"],
     "include_combine": "any", "ignore_case": false}

WorkflowExecutor._parse_columns must, for type == "pattern_combo", drop empty /
absent include_*/exclude_* lists, forward include_combine + ignore_case, and
return a make_pattern_selector(**filtered) callable. A step's columns= already
accepts callables, so the executor returns the callable directly.

Existing behaviour (all_of, selector names, plain lists, {}) must be untouched.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from services.workflow_executor import WorkflowExecutor  # noqa: E402


def _write_csv(tmp_path):
    """Minimal CSV so WorkflowExecutor can be constructed."""
    df = pd.DataFrame(
        {
            "x1": np.arange(10, dtype=float),
            "x2": np.arange(10, dtype=float) + 1,
            "y": np.arange(10, dtype=float) + 3,
        }
    )
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


def _make_executor(tmp_path):
    path = _write_csv(tmp_path)
    return WorkflowExecutor(data_path=str(path), config={}, results_dir=tmp_path)


# A small frame exercising include/exclude substring, prefix and suffix rules.
_SAMPLE_DF = pd.DataFrame(
    {
        "x_margin": [1],
        "x_value": [1],
        "x_sin": [1],
        "feat_lag": [1],
        "feat_lag_roll": [1],
        "price_roll": [1],
    }
)


class TestPatternComboBranch:
    def test_include_contains_with_exclude_ends_with(self, tmp_path):
        """include_contains keeps x-containing cols; exclude_ends_with drops *_lag."""
        ex = _make_executor(tmp_path)
        config = {
            "type": "pattern_combo",
            "include_contains": ["x"],
            "exclude_ends_with": ["_lag"],
        }
        selector = ex._parse_columns(config)

        assert callable(selector)
        assert getattr(selector, "mode", None) == "pattern_combo"

        df = pd.DataFrame(
            {
                "x_a": [1],
                "x_lag": [1],  # contains 'x' but ends with '_lag' -> excluded
                "x_b": [1],
                "other": [1],  # no 'x' -> not included
            }
        )
        cols = selector(df)
        assert "x_a" in cols
        assert "x_b" in cols
        assert "x_lag" not in cols  # dropped by exclude_ends_with
        assert "other" not in cols  # never included

    def test_full_contract_shape(self, tmp_path):
        """The documented frontend payload with empty lists resolves correctly."""
        ex = _make_executor(tmp_path)
        config = {
            "type": "pattern_combo",
            "include_contains": ["margin", "lag"],
            "include_starts_with": [],
            "include_ends_with": [],
            "exclude_contains": ["sin"],
            "exclude_starts_with": [],
            "exclude_ends_with": ["roll"],
            "include_combine": "any",
            "ignore_case": False,
        }
        selector = ex._parse_columns(config)
        assert callable(selector)

        cols = selector(_SAMPLE_DF)
        # union of contains 'margin' or 'lag': x_margin, feat_lag, feat_lag_roll
        # minus exclude contains 'sin' (none here among matched) and ends_with 'roll'
        assert "x_margin" in cols
        assert "feat_lag" in cols
        assert "feat_lag_roll" not in cols  # ends with 'roll' -> excluded
        assert "price_roll" not in cols  # not matched by include anyway
        assert "x_value" not in cols
        assert "x_sin" not in cols

    def test_include_combine_all_intersects(self, tmp_path):
        """include_combine='all' intersects the include rule sets."""
        ex = _make_executor(tmp_path)
        config = {
            "type": "pattern_combo",
            "include_contains": ["feat"],
            "include_ends_with": ["lag"],
            "include_combine": "all",
        }
        selector = ex._parse_columns(config)
        cols = selector(_SAMPLE_DF)
        # Must contain 'feat' AND end with 'lag': only feat_lag
        assert cols == ["feat_lag"]

    def test_ignore_case_forwarded(self, tmp_path):
        """ignore_case is forwarded to make_pattern_selector."""
        ex = _make_executor(tmp_path)
        config = {
            "type": "pattern_combo",
            "include_contains": ["MARGIN"],
            "ignore_case": True,
        }
        selector = ex._parse_columns(config)
        cols = selector(_SAMPLE_DF)
        assert cols == ["x_margin"]

    def test_empty_and_absent_lists_omitted_behaves_sanely(self, tmp_path):
        """All include/exclude lists empty -> no rules -> selects every column.

        With no include rules the combined set is ALL columns, and with no
        exclude rules nothing is subtracted; original column order is preserved.
        """
        ex = _make_executor(tmp_path)
        config = {
            "type": "pattern_combo",
            "include_contains": [],
            "include_starts_with": [],
            "include_ends_with": [],
            "exclude_contains": [],
            "exclude_starts_with": [],
            "exclude_ends_with": [],
        }
        selector = ex._parse_columns(config)
        assert callable(selector)
        cols = selector(_SAMPLE_DF)
        assert cols == list(_SAMPLE_DF.columns)

    def test_only_exclude_rules(self, tmp_path):
        """No include rules + an exclude rule => all columns minus the excluded."""
        ex = _make_executor(tmp_path)
        config = {
            "type": "pattern_combo",
            "exclude_ends_with": ["roll"],
        }
        selector = ex._parse_columns(config)
        cols = selector(_SAMPLE_DF)
        assert "feat_lag_roll" not in cols
        assert "price_roll" not in cols
        assert "x_margin" in cols  # not excluded


class TestExistingBehaviourIntact:
    """The new branch must not perturb the pre-existing column formats."""

    def test_all_of_still_returns_list(self, tmp_path):
        ex = _make_executor(tmp_path)
        assert ex._parse_columns({"all_of": ["x1", "x2"]}) == ["x1", "x2"]

    def test_empty_config_returns_none(self, tmp_path):
        ex = _make_executor(tmp_path)
        assert ex._parse_columns({}) is None

    def test_plain_list_returns_list(self, tmp_path):
        ex = _make_executor(tmp_path)
        assert ex._parse_columns(["x1", "x2"]) == ["x1", "x2"]

    def test_selector_name_returns_callable(self, tmp_path):
        ex = _make_executor(tmp_path)
        resolved = ex._parse_columns({"selector": "all_numeric_predictors"})
        assert callable(resolved)
