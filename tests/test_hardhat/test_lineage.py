"""
Tests for py_hardhat.lineage: snapshot_dataset() / load_snapshot() / list_snapshots()

Writes and reloads real snapshots from a temp directory (no mocking) and
verifies content/hash integrity.
"""

import json
import os
import time

import pandas as pd
import pytest

from py_hardhat.lineage import (
    SnapshotInfo,
    list_snapshots,
    load_snapshot,
    snapshot_dataset,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "sales": [100.0, 110.0, 95.0, 120.0, 130.0],
            "region": ["north", "south", "north", "south", "north"],
        }
    )


class TestSnapshotDataset:
    def test_returns_snapshot_info(self, tmp_path, sample_df):
        info = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))

        assert isinstance(info, SnapshotInfo)
        assert info.name == "sales_data"
        assert info.n_rows == 5
        assert info.n_cols == 3
        assert list(info.columns) == ["date", "sales", "region"]
        assert len(info.content_hash) == 64  # sha256 hex digest

    def test_writes_parquet_and_json_sidecar(self, tmp_path, sample_df):
        info = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))

        assert os.path.isfile(info.parquet_path)
        assert os.path.isfile(info.sidecar_path)
        assert info.parquet_path.endswith(".parquet")
        assert info.sidecar_path.endswith(".json")

    def test_sidecar_records_hash_timestamp_shape_and_name(self, tmp_path, sample_df):
        info = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))

        with open(info.sidecar_path) as f:
            meta = json.load(f)

        assert meta["name"] == "sales_data"
        assert meta["content_hash"] == info.content_hash
        assert meta["timestamp"] == info.timestamp
        assert meta["n_rows"] == 5
        assert meta["n_cols"] == 3
        assert meta["columns"] == ["date", "sales", "region"]

    def test_two_snapshots_of_identical_data_get_same_content_hash(self, tmp_path, sample_df):
        info1 = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))
        time.sleep(0.01)
        info2 = snapshot_dataset(sample_df.copy(), "sales_data", snapshot_dir=str(tmp_path))

        assert info1.content_hash == info2.content_hash
        assert info1.version != info2.version  # distinct timestamps -> distinct versions

    def test_snapshots_of_different_data_get_different_hashes(self, tmp_path, sample_df):
        info1 = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))
        mutated = sample_df.copy()
        mutated.loc[0, "sales"] = 999.0
        info2 = snapshot_dataset(mutated, "sales_data", snapshot_dir=str(tmp_path))

        assert info1.content_hash != info2.content_hash

    def test_rejects_non_dataframe(self, tmp_path):
        with pytest.raises(TypeError):
            snapshot_dataset([1, 2, 3], "bad", snapshot_dir=str(tmp_path))

    def test_rejects_empty_name(self, tmp_path, sample_df):
        with pytest.raises(ValueError):
            snapshot_dataset(sample_df, "", snapshot_dir=str(tmp_path))


class TestLoadSnapshot:
    def test_load_latest_returns_identical_content(self, tmp_path, sample_df):
        snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))

        reloaded = load_snapshot("sales_data", snapshot_dir=str(tmp_path))

        pd.testing.assert_frame_equal(
            reloaded.reset_index(drop=True), sample_df.reset_index(drop=True)
        )

    def test_load_latest_after_multiple_snapshots(self, tmp_path, sample_df):
        snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))
        time.sleep(0.01)
        updated = sample_df.copy()
        updated.loc[0, "sales"] = 500.0
        info2 = snapshot_dataset(updated, "sales_data", snapshot_dir=str(tmp_path))

        reloaded = load_snapshot("sales_data", snapshot_dir=str(tmp_path))

        assert reloaded.loc[0, "sales"] == 500.0
        assert (
            info2.version
            == list_snapshots("sales_data", snapshot_dir=str(tmp_path)).iloc[-1]["version"]
        )

    def test_load_specific_version(self, tmp_path, sample_df):
        info1 = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))
        time.sleep(0.01)
        updated = sample_df.copy()
        updated.loc[0, "sales"] = 500.0
        snapshot_dataset(updated, "sales_data", snapshot_dir=str(tmp_path))

        reloaded = load_snapshot("sales_data", version=info1.version, snapshot_dir=str(tmp_path))

        assert reloaded.loc[0, "sales"] == 100.0

    def test_missing_dataset_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_snapshot("never_snapshotted", snapshot_dir=str(tmp_path))

    def test_missing_version_raises(self, tmp_path, sample_df):
        snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))

        with pytest.raises(FileNotFoundError):
            load_snapshot("sales_data", version="does_not_exist", snapshot_dir=str(tmp_path))

    def test_corrupted_sidecar_hash_raises_on_load(self, tmp_path, sample_df):
        info = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))

        with open(info.sidecar_path) as f:
            meta = json.load(f)
        meta["content_hash"] = "0" * 64
        with open(info.sidecar_path, "w") as f:
            json.dump(meta, f)

        with pytest.raises(ValueError, match="content hash mismatch"):
            load_snapshot("sales_data", snapshot_dir=str(tmp_path))

    def test_tampered_index_with_unchanged_values_is_detected(self, tmp_path):
        # Regression test: the tamper-detection hash must cover the DataFrame index,
        # not just column values, since snapshot_dataset() persists the index
        # (to_parquet(index=True)) and load_snapshot() restores it verbatim.
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]}, index=[10, 11, 12])
        info = snapshot_dataset(df, "indexed_data", snapshot_dir=str(tmp_path))

        # Same column values, different (swapped) row labels -- values-only hashing
        # would miss this entirely.
        tampered = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]}, index=[999, 1000, 1001])
        tampered.to_parquet(info.parquet_path, index=True)

        with pytest.raises(ValueError, match="content hash mismatch"):
            load_snapshot("indexed_data", snapshot_dir=str(tmp_path))


class TestListSnapshots:
    def test_empty_when_no_snapshots(self, tmp_path):
        result = list_snapshots("nonexistent", snapshot_dir=str(tmp_path))

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_lists_all_versions_oldest_first(self, tmp_path, sample_df):
        info1 = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))
        time.sleep(0.01)
        info2 = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))
        time.sleep(0.01)
        info3 = snapshot_dataset(sample_df, "sales_data", snapshot_dir=str(tmp_path))

        result = list_snapshots("sales_data", snapshot_dir=str(tmp_path))

        assert len(result) == 3
        assert list(result["version"]) == [info1.version, info2.version, info3.version]

    def test_different_names_are_isolated(self, tmp_path, sample_df):
        snapshot_dataset(sample_df, "dataset_a", snapshot_dir=str(tmp_path))
        snapshot_dataset(sample_df, "dataset_b", snapshot_dir=str(tmp_path))
        snapshot_dataset(sample_df, "dataset_b", snapshot_dir=str(tmp_path))

        result_a = list_snapshots("dataset_a", snapshot_dir=str(tmp_path))
        result_b = list_snapshots("dataset_b", snapshot_dir=str(tmp_path))

        assert len(result_a) == 1
        assert len(result_b) == 2


class TestLineageVsVintageDistinction:
    def test_snapshot_is_independent_of_any_cv_split(self, tmp_path, sample_df):
        # Lineage snapshots don't require or produce any train/test split --
        # unlike py_backtest.VintageCV, which is a resampling mechanism.
        info = snapshot_dataset(sample_df, "raw_ingest", snapshot_dir=str(tmp_path))
        reloaded = load_snapshot("raw_ingest", snapshot_dir=str(tmp_path))

        assert len(reloaded) == len(sample_df)
        assert info.n_rows == len(sample_df)
