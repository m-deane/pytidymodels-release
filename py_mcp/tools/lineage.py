"""MCP tools for reproducible dataset snapshots (py_hardhat.lineage)."""

import json
import logging
import re

from fastmcp import Context

from py_mcp.errors import MCPToolError, handle_tool_error
from py_mcp.server import mcp

logger = logging.getLogger("py_mcp.tools.lineage")

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def _snapshot_dir() -> str:
    from py_mcp import config

    return config.settings.snapshot_dir


def _check_name(name: str) -> None:
    if not _NAME_RE.match(name or ""):
        raise MCPToolError(
            f"Invalid snapshot name '{name}'",
            "Names are 1-64 characters: letters, digits, '_' or '-', starting with a letter or digit",
            "Use a short identifier such as 'sales_2026q3'",
        )


@mcp.tool(output_schema=None)
@handle_tool_error
def snapshot_registered_dataset(ctx: Context, dataset_id: str, name: str) -> str:
    """Freeze a registered dataset as an immutable, content-hashed snapshot on disk.

    Use to record exactly which data an experiment used. Snapshots of the same
    ``name`` are versioned together. Returns JSON with the ``version``,
    ``content_hash``, shape and columns. Reload later with ``load_dataset_snapshot``.
    """
    from py_hardhat.lineage import snapshot_dataset

    _check_name(name)
    df = ctx.lifespan_context.datasets.get(dataset_id)
    info = snapshot_dataset(df, name, snapshot_dir=_snapshot_dir())
    return json.dumps(
        {
            "name": info.name,
            "version": info.version,
            "content_hash": info.content_hash,
            "timestamp": info.timestamp,
            "n_rows": info.n_rows,
            "n_cols": info.n_cols,
            "columns": info.columns,
        },
        indent=2,
    )


@mcp.tool(output_schema=None)
@handle_tool_error
def list_dataset_snapshots(name: str) -> str:
    """List every snapshot of a dataset name, oldest first (JSON).

    Each entry has ``version``, ``content_hash``, ``timestamp``, ``n_rows``,
    ``n_cols`` and ``columns``. An unknown name returns an empty list.
    """
    from py_hardhat.lineage import list_snapshots

    _check_name(name)
    df = list_snapshots(name, snapshot_dir=_snapshot_dir())
    rows = df[["version", "content_hash", "timestamp", "n_rows", "n_cols", "columns"]]
    return json.dumps(
        {"name": name, "count": int(len(rows)), "snapshots": rows.to_dict("records")},
        indent=2,
        default=str,
    )


@mcp.tool(output_schema=None)
@handle_tool_error
def load_dataset_snapshot(ctx: Context, name: str, version: str = "latest") -> str:
    """Load a snapshot back into the dataset registry and return its new dataset ID.

    The reloaded content is verified against the hash recorded when the snapshot
    was written; a mismatch (modified or corrupted file) is an error.
    """
    from py_hardhat.lineage import load_snapshot

    _check_name(name)
    try:
        df = load_snapshot(name, version=version, snapshot_dir=_snapshot_dir())
    except FileNotFoundError as exc:
        raise MCPToolError(
            "Snapshot not found",
            str(exc),
            "Use list_dataset_snapshots to see available versions",
        ) from exc
    dataset_id = ctx.lifespan_context.datasets.register(df, name=f"{name}@{version}")
    return json.dumps(
        {
            "dataset_id": dataset_id,
            "name": name,
            "version": version,
            "n_rows": int(len(df)),
            "n_cols": int(df.shape[1]),
        },
        indent=2,
    )
