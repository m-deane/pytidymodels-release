"""Regression tests for Bug X4 — StorySet Performance Comparison vs LONG-format stats.

The library ``stats`` DataFrame contract is LONG format (``metric``/``value``
columns), as produced by ``extract_outputs()``. The StorySet performance
comparison section previously read stats as WIDE (``stats['rsq']`` /
``stats['rmse']`` as columns), so against a real long-format frame both lookups
were always missing, ``model_stats`` stayed empty, and the Best/Weakest model
comparison block was silently omitted for every model set.

These tests construct stories whose ``extract_outputs()`` returns LONG-format
stats (with the canonical ``r_squared`` metric name, and a ``split`` column with
``train``/``test`` rows like the real sklearn engines) and assert that the
performance-comparison block RENDERS — i.e. the best/weakest models and their
metric values appear — rather than being silently dropped.

Mirrors ``tests/test_story/test_consensus_story_sections.py`` style: synthetic
importance tables and mock StorySet internals, no fitted model required.
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_importance_df(features_importances: dict) -> pd.DataFrame:
    """Build a minimal importance DataFrame from {feature: importance} dict."""
    features = list(features_importances.keys())
    importances = list(features_importances.values())
    total = sum(importances) or 1.0
    return pd.DataFrame(
        {
            "feature": features,
            "importance": [v / total for v in importances],
            "rank": list(range(1, len(features) + 1)),
            "importance_category": ["critical"] * len(features),
            "method": ["permutation"] * len(features),
        }
    )


def _make_long_stats_df(
    r2_test: float,
    rmse_test: float,
    r2_train: float = 0.99,
    rmse_train: float = 0.10,
) -> pd.DataFrame:
    """Build a LONG-format stats DataFrame like extract_outputs() produces.

    Uses the canonical metric name ``r_squared`` (not the old wide column
    ``rsq``) and a ``split`` column with both ``train`` and ``test`` rows, so a
    correct reader must (a) access via metric/value and (b) prefer the test
    split for model selection.
    """
    return pd.DataFrame(
        {
            "metric": [
                "rmse",
                "mae",
                "r_squared",  # train block
                "rmse",
                "mae",
                "r_squared",  # test block
                "model_type",  # metadata row
            ],
            "value": [
                rmse_train,
                rmse_train * 0.8,
                r2_train,
                rmse_test,
                rmse_test * 0.8,
                r2_test,
                "linear_reg",
            ],
            "split": [
                "train",
                "train",
                "train",
                "test",
                "test",
                "test",
                "",
            ],
        }
    )


def _make_story_mock(
    importance_dict: dict,
    r2_test: float,
    rmse_test: float,
    model_type: str = "linear_reg",
) -> MagicMock:
    """ModelStory-like mock returning LONG-format stats from extract_outputs()."""
    story = MagicMock()
    story._importance = _make_importance_df(importance_dict)
    story._causal_classification = None

    outputs = pd.DataFrame()
    coefs = pd.DataFrame()
    stats = _make_long_stats_df(r2_test, rmse_test)
    story.fit.extract_outputs.return_value = (outputs, coefs, stats)
    story.fit.spec.model_type = model_type
    return story


def _make_story_set(stories: dict) -> MagicMock:
    """Minimal StorySet-like mock delegating to the real generate_consensus_story."""
    from py_story.story import StorySet

    ss = MagicMock(spec=StorySet)
    ss.stories = stories

    all_feats = None
    for s in stories.values():
        if s._importance is None:
            continue
        feats = set(s._importance["feature"].tolist())
        all_feats = feats if all_feats is None else all_feats & feats
    if all_feats is None:
        all_feats = set()

    first = next((s for s in stories.values() if s._importance is not None), None)
    if first is not None and all_feats:
        stable_rows = first._importance[first._importance["feature"].isin(all_feats)].copy()
        stable_rows["stability_score"] = 1.0
        stable_rows["avg_importance"] = stable_rows["importance"]
        stable_rows["std_importance"] = 0.0
        stable_rows["n_models_important"] = len(stories)
        ss.identify_stable_features.return_value = stable_rows.reset_index(drop=True)
    else:
        ss.identify_stable_features.return_value = pd.DataFrame(
            columns=[
                "feature",
                "stability_score",
                "avg_importance",
                "std_importance",
                "n_models_important",
            ]
        )

    def _compare_importance(normalize=True):
        dfs = []
        for name, story in stories.items():
            tmp = story._importance[["feature", "importance"]].copy()
            tmp.rename(columns={"importance": name}, inplace=True)
            dfs.append(tmp.set_index("feature"))
        comparison = dfs[0].join(dfs[1:], how="outer")
        comparison["mean"] = comparison.mean(axis=1)
        comparison["std"] = comparison.std(axis=1)
        comparison["rank"] = comparison["mean"].rank(ascending=False)
        return comparison

    ss.compare_importance.side_effect = _compare_importance
    ss.generate_consensus_story = lambda max_features=5: StorySet.generate_consensus_story(
        ss, max_features=max_features
    )
    return ss


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def two_stories_long_stats():
    """Two stories sharing features, with LONG-format stats (XGBoost beats Linear)."""
    linear = _make_story_mock(
        {"temperature": 0.50, "promotion": 0.30, "price": 0.20},
        r2_test=0.70,
        rmse_test=2.0,
        model_type="linear_reg",
    )
    tree = _make_story_mock(
        {"temperature": 0.45, "promotion": 0.35, "price": 0.20},
        r2_test=0.85,
        rmse_test=1.2,
        model_type="boost_tree",
    )
    return {"Linear": linear, "XGBoost": tree}


@pytest.fixture
def story_set(two_stories_long_stats):
    return _make_story_set(two_stories_long_stats)


# ---------------------------------------------------------------------------
# Bug X4 — Performance Comparison must render against LONG-format stats
# ---------------------------------------------------------------------------


class TestPerformanceComparisonLongStats:
    """With long-format stats, the comparison block must render (not be omitted)."""

    def test_helper_reads_test_split_rsq(self):
        """_read_stat resolves 'rsq' -> 'r_squared' and prefers the test split."""
        from py_story.story import _read_stat

        stats = _make_long_stats_df(r2_test=0.85, rmse_test=1.2)
        assert _read_stat(stats, "rsq") == pytest.approx(0.85)
        assert _read_stat(stats, "rmse") == pytest.approx(1.2)

    def test_helper_returns_none_when_absent(self):
        """Missing metric resolves to None (not a crash)."""
        from py_story.story import _read_stat

        stats = pd.DataFrame({"metric": ["mae"], "value": [1.0], "split": ["test"]})
        assert _read_stat(stats, "rsq") is None

    def test_helper_handles_wide_format_fallback(self):
        """Wide-format stats (old test fixtures) still resolve via the fallback."""
        from py_story.story import _read_stat

        wide = pd.DataFrame({"rsq": [0.7], "rmse": [2.0]})
        assert _read_stat(wide, "rsq") == pytest.approx(0.7)
        assert _read_stat(wide, "rmse") == pytest.approx(2.0)

    def test_section_header_present(self, story_set):
        output = story_set.generate_consensus_story()
        assert "## Performance Comparison" in output

    def test_best_worst_block_renders_not_omitted(self, story_set):
        """The core regression: with long stats the Best/Weakest lines appear."""
        output = story_set.generate_consensus_story()
        assert "Best performing model:** XGBoost" in output
        assert "Weakest model:** Linear" in output

    def test_test_split_r2_values_rendered(self, story_set):
        """Test-split R² (0.85 / 0.70), NOT the inflated train R² (0.99)."""
        output = story_set.generate_consensus_story()
        assert "0.850" in output
        assert "0.700" in output
        assert "0.990" not in output  # train R² must not leak into the comparison

    def test_percentage_point_delta_shown(self, story_set):
        """Delta = 0.85 - 0.70 = 0.15 -> 15.0 percentage points."""
        output = story_set.generate_consensus_story()
        assert "15.0 percentage points" in output

    def test_metric_values_in_table(self, story_set):
        """The per-model table renders the test-split metric values."""
        output = story_set.generate_consensus_story()
        assert "| Linear |" in output
        assert "| XGBoost |" in output
        # RMSE test values appear in the table.
        assert "2.00" in output
        assert "1.20" in output
        # The N/A sentinel (used when r2/rmse are None) must NOT appear here,
        # which is exactly what the old wide-only code would have produced.
        table_start = output.find("| Model | R² | RMSE |")
        assert table_start != -1
        table_text = output[table_start:]
        assert "N/A" not in table_text
