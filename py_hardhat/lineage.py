"""
py_hardhat.lineage: Immutable, content-hashed dataset snapshots for lineage.

``snapshot_dataset()`` writes a timestamped, content-hashed copy of a
DataFrame to disk (parquet + a JSON sidecar recording the hash, timestamp,
shape, and name) so a later run can prove exactly which data a fit used.
``load_snapshot()`` / ``list_snapshots()`` retrieve/list them.

This is distinct from py_backtest's "vintage" concept (VintageCV), which
selects point-in-time data for cross-validation folds. Lineage snapshots
are not a CV mechanism -- they are an immutable, on-disk audit record of a
dataset at a moment in time, independent of any resampling scheme.
"""

import hashlib
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd

_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%S%f"


@dataclass(frozen=True)
class SnapshotInfo:
    """Metadata returned by ``snapshot_dataset()`` describing the snapshot written."""

    name: str
    version: str
    content_hash: str
    timestamp: str
    n_rows: int
    n_cols: int
    columns: List[str]
    parquet_path: str
    sidecar_path: str


def _hash_dataframe(data: pd.DataFrame) -> str:
    hasher = hashlib.sha256()
    # index=True: the index is persisted verbatim by to_parquet(index=True)/read_parquet
    # (snapshot_dataset/load_snapshot below) and is frequently a DatetimeIndex carrying
    # real information (e.g. TSBlueprint's date_col='__index__'), so it must be covered
    # by the tamper-detection hash -- excluding it let a same-values-different-index
    # swap round-trip with a matching content_hash.
    values_hash = pd.util.hash_pandas_object(data, index=True)
    hasher.update(values_hash.values.tobytes())
    hasher.update("|".join(str(c) for c in data.columns).encode("utf-8"))
    return hasher.hexdigest()


def _dataset_dir(name: str, snapshot_dir: str) -> str:
    return os.path.join(snapshot_dir, name)


def snapshot_dataset(
    data: pd.DataFrame,
    name: str,
    snapshot_dir: str = ".snapshots",
) -> SnapshotInfo:
    """
    Write an immutable, timestamped, content-hashed copy of ``data`` to disk.

    Args:
        data: DataFrame to snapshot.
        name: Logical dataset name (snapshots of the same name are versioned
            together under ``snapshot_dir/name/``).
        snapshot_dir: Root directory for all snapshots (default ".snapshots").

    Returns:
        SnapshotInfo describing the written snapshot (version, content hash,
        timestamp, shape, and file paths).

    Raises:
        TypeError: If ``data`` is not a pandas DataFrame.
        ValueError: If ``name`` is empty.

    Example:
        >>> info = snapshot_dataset(df, "sales_train", snapshot_dir="/tmp/snaps")
        >>> info.version
        '20260810T142301123456_a1b2c3d4e5f6'
        >>> reloaded = load_snapshot("sales_train", snapshot_dir="/tmp/snaps")
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a pandas DataFrame, got {type(data).__name__}")
    if not name:
        raise ValueError("name must be a non-empty string")

    dataset_dir = _dataset_dir(name, snapshot_dir)
    os.makedirs(dataset_dir, exist_ok=True)

    content_hash = _hash_dataframe(data)
    timestamp = datetime.now(timezone.utc).strftime(_TIMESTAMP_FORMAT)
    version = f"{timestamp}_{content_hash[:12]}"

    parquet_filename = f"{version}.parquet"
    sidecar_filename = f"{version}.json"
    parquet_path = os.path.join(dataset_dir, parquet_filename)
    sidecar_path = os.path.join(dataset_dir, sidecar_filename)

    data.to_parquet(parquet_path, index=True)

    metadata: Dict[str, Any] = {
        "name": name,
        "version": version,
        "content_hash": content_hash,
        "timestamp": timestamp,
        "n_rows": int(len(data)),
        "n_cols": int(len(data.columns)),
        "columns": [str(c) for c in data.columns],
        "dtypes": {str(c): str(dt) for c, dt in data.dtypes.items()},
        "parquet_file": parquet_filename,
    }
    with open(sidecar_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return SnapshotInfo(
        name=name,
        version=version,
        content_hash=content_hash,
        timestamp=timestamp,
        n_rows=len(data),
        n_cols=len(data.columns),
        columns=[str(c) for c in data.columns],
        parquet_path=parquet_path,
        sidecar_path=sidecar_path,
    )


def list_snapshots(name: str, snapshot_dir: str = ".snapshots") -> pd.DataFrame:
    """
    List metadata for every snapshot of ``name``, oldest first.

    Args:
        name: Logical dataset name.
        snapshot_dir: Root directory for all snapshots (default ".snapshots").

    Returns:
        DataFrame with columns [name, version, content_hash, timestamp,
        n_rows, n_cols, columns, dtypes, parquet_file]. Empty (with those
        columns) if no snapshots exist for ``name``.
    """
    columns = [
        "name",
        "version",
        "content_hash",
        "timestamp",
        "n_rows",
        "n_cols",
        "columns",
        "dtypes",
        "parquet_file",
    ]
    dataset_dir = _dataset_dir(name, snapshot_dir)
    if not os.path.isdir(dataset_dir):
        return pd.DataFrame(columns=columns)

    records = []
    for fname in os.listdir(dataset_dir):
        if fname.endswith(".json"):
            with open(os.path.join(dataset_dir, fname)) as f:
                records.append(json.load(f))

    if not records:
        return pd.DataFrame(columns=columns)

    records.sort(key=lambda m: m["version"])
    return pd.DataFrame(records, columns=columns)


def load_snapshot(
    name: str,
    version: str = "latest",
    snapshot_dir: str = ".snapshots",
) -> pd.DataFrame:
    """
    Load a previously written snapshot back into a DataFrame.

    Verifies the reloaded content against the hash recorded at snapshot
    time and raises if they disagree (the parquet file was modified or
    corrupted since it was written).

    Args:
        name: Logical dataset name.
        version: A specific version string returned by ``snapshot_dataset()``,
            or "latest" (default) for the most recently written snapshot.
        snapshot_dir: Root directory for all snapshots (default ".snapshots").

    Returns:
        The reloaded pandas DataFrame.

    Raises:
        FileNotFoundError: No snapshots exist for ``name``, or ``version``
            does not match any recorded snapshot.
        ValueError: The reloaded content hash does not match the recorded
            hash (corruption/tampering).
    """
    versions_df = list_snapshots(name, snapshot_dir)
    if versions_df.empty:
        raise FileNotFoundError(f"No snapshots found for '{name}' under '{snapshot_dir}'")

    if version == "latest":
        row = versions_df.iloc[-1]
    else:
        matches = versions_df[versions_df["version"] == version]
        if matches.empty:
            raise FileNotFoundError(
                f"Snapshot version '{version}' not found for '{name}'. "
                f"Available versions: {list(versions_df['version'])}"
            )
        row = matches.iloc[0]

    dataset_dir = _dataset_dir(name, snapshot_dir)
    parquet_path = os.path.join(dataset_dir, row["parquet_file"])
    data = pd.read_parquet(parquet_path)

    recomputed_hash = _hash_dataframe(data)
    if recomputed_hash != row["content_hash"]:
        raise ValueError(
            f"Snapshot content hash mismatch for '{name}' version '{row['version']}': "
            f"expected {row['content_hash']}, got {recomputed_hash}. "
            f"The snapshot file may have been modified or corrupted."
        )

    return data
