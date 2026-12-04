"""Tests for group_vfold_cv."""

import pytest
import pandas as pd
import numpy as np

from py_rsample.vfold_cv import group_vfold_cv, VFoldCV
from py_rsample.split import RSplit


@pytest.fixture
def panel_data():
    """Create panel data with group structure."""
    np.random.seed(42)
    groups = []
    values = []
    targets = []
    for g in range(20):
        n_obs = np.random.randint(5, 15)
        groups.extend([f"group_{g}"] * n_obs)
        values.extend(np.random.randn(n_obs).tolist())
        targets.extend(np.random.randn(n_obs).tolist())

    return pd.DataFrame(
        {
            "group_id": groups,
            "x": values,
            "y": targets,
        }
    )


class TestGroupVFoldCV:
    def test_basic_creation(self, panel_data):
        folds = group_vfold_cv(panel_data, group_col="group_id", v=5)

        assert isinstance(folds, VFoldCV)
        assert len(folds) == 5

    def test_group_isolation(self, panel_data):
        """All observations from a group must be in the same fold."""
        folds = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)

        for fold in folds:
            train = fold.training()
            test = fold.testing()

            train_groups = set(train["group_id"].unique())
            test_groups = set(test["group_id"].unique())

            # No group should appear in both train and test
            assert train_groups.isdisjoint(
                test_groups
            ), f"Groups in both train and test: {train_groups & test_groups}"

    def test_all_data_used(self, panel_data):
        """Total test rows across all folds should equal total data rows."""
        folds = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)

        total_test_rows = sum(len(fold.testing()) for fold in folds)

        assert total_test_rows == len(panel_data)

    def test_all_groups_covered(self, panel_data):
        """All groups should appear in test sets across folds."""
        folds = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)

        all_test_groups = set()
        for fold in folds:
            test = fold.testing()
            all_test_groups.update(test["group_id"].unique())

        assert all_test_groups == set(panel_data["group_id"].unique())

    def test_fold_count_parameter(self, panel_data):
        for v in [2, 3, 5, 10]:
            folds = group_vfold_cv(panel_data, group_col="group_id", v=v, seed=42)
            assert len(folds) == v

    def test_seed_reproducibility(self, panel_data):
        folds1 = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)
        folds2 = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)

        for f1, f2 in zip(folds1, folds2):
            pd.testing.assert_frame_equal(f1.testing(), f2.testing())

    def test_different_seeds_produce_different_folds(self, panel_data):
        folds1 = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)
        folds2 = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=123)

        # At least one fold should differ
        any_different = False
        for f1, f2 in zip(folds1, folds2):
            if not f1.testing().equals(f2.testing()):
                any_different = True
                break

        assert any_different

    def test_v_exceeds_groups_raises(self, panel_data):
        n_groups = panel_data["group_id"].nunique()
        with pytest.raises(ValueError, match="exceeds number of unique groups"):
            group_vfold_cv(panel_data, group_col="group_id", v=n_groups + 1)

    def test_v_less_than_2_raises(self, panel_data):
        with pytest.raises(ValueError, match="v must be at least 2"):
            group_vfold_cv(panel_data, group_col="group_id", v=1)

    def test_missing_group_col_raises(self, panel_data):
        with pytest.raises(ValueError, match="not found in data"):
            group_vfold_cv(panel_data, group_col="nonexistent", v=5)

    def test_rsplit_methods(self, panel_data):
        """Test that RSplit training/testing/analysis/assessment all work."""
        folds = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)

        fold = folds[0]
        assert isinstance(fold, RSplit)

        train = fold.training()
        test = fold.testing()
        analysis = fold.analysis()
        assessment = fold.assessment()

        pd.testing.assert_frame_equal(train, analysis)
        pd.testing.assert_frame_equal(test, assessment)

    def test_split_ids(self, panel_data):
        folds = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)

        for i, fold in enumerate(folds):
            assert fold.split.id == f"Fold{i + 1:02d}"

    def test_iteration(self, panel_data):
        folds = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)

        count = 0
        for fold in folds:
            count += 1
            assert fold.training() is not None
            assert fold.testing() is not None

        assert count == 5

    def test_indexing(self, panel_data):
        folds = group_vfold_cv(panel_data, group_col="group_id", v=5, seed=42)

        first = folds[0]
        last = folds[-1]

        assert isinstance(first, RSplit)
        assert isinstance(last, RSplit)

    def test_drop_na_target(self):
        """NaN target rows should be dropped when target is specified."""
        data = pd.DataFrame(
            {
                "group_id": ["A"] * 10 + ["B"] * 10 + ["C"] * 10,
                "x": np.random.randn(30),
                "y": list(np.random.randn(28)) + [np.nan, np.nan],
            }
        )

        folds = group_vfold_cv(
            data, group_col="group_id", v=3, target="y", drop_na_target=True, seed=42
        )

        total_test = sum(len(f.testing()) for f in folds)
        assert total_test == 28  # 2 NaN rows dropped

    def test_import_from_package(self):
        """Verify group_vfold_cv is exported from py_rsample."""
        from py_rsample import group_vfold_cv as gvf

        assert callable(gvf)
