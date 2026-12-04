"""
MCP Server configuration via environment variables.
"""

import os
import tempfile
from dataclasses import dataclass, field


@dataclass(frozen=True)
class MCPSettings:
    """Immutable server configuration, populated from environment variables."""

    # Transport
    transport: str = field(default_factory=lambda: os.environ.get("MCP_TRANSPORT", "stdio"))
    host: str = field(default_factory=lambda: os.environ.get("MCP_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.environ.get("MCP_PORT", "8001")))

    # Filesystem root that ``load_dataset(file_path=...)`` may read from.
    # Defaults to the working directory at server start-up (resolved when this
    # settings object is created at import time). Override with MCP_DATA_ROOT.
    data_root: str = field(
        default_factory=lambda: os.path.realpath(os.environ.get("MCP_DATA_ROOT") or os.getcwd())
    )

    # Dataset registry
    max_datasets: int = field(default_factory=lambda: int(os.environ.get("MAX_DATASETS", "10")))
    max_dataset_memory_mb: int = field(
        default_factory=lambda: int(os.environ.get("MAX_DATASET_MEMORY_MB", "500"))
    )

    # Model registry
    max_models: int = field(default_factory=lambda: int(os.environ.get("MAX_MODELS", "20")))
    model_persist_dir: str = field(default_factory=lambda: os.environ.get("MODEL_PERSIST_DIR", ""))

    # Results registry
    max_results: int = field(default_factory=lambda: int(os.environ.get("MAX_RESULTS", "50")))

    # Computation
    computation_timeout_seconds: int = field(
        default_factory=lambda: int(os.environ.get("COMPUTATION_TIMEOUT_SECONDS", "600"))
    )

    # Where run_formula_search keeps its resumable JSON state (one file per
    # search_id). Clients never pass a path; only a validated search_id.
    search_state_dir: str = field(
        default_factory=lambda: os.environ.get("MCP_SEARCH_STATE_DIR")
        or os.path.join(tempfile.gettempdir(), "py_mcp_searches")
    )

    # Where dataset snapshots (content-hashed parquet + JSON sidecar) are written by
    # ``snapshot_registered_dataset``. Clients pass only a validated snapshot name.
    snapshot_dir: str = field(
        default_factory=lambda: os.environ.get("MCP_SNAPSHOT_DIR")
        or os.path.join(tempfile.gettempdir(), "py_mcp_snapshots")
    )

    # Logging
    log_level: str = field(default_factory=lambda: os.environ.get("LOG_LEVEL", "INFO"))

    # Rate limiting
    rate_limit_max_calls: int = field(
        default_factory=lambda: int(os.environ.get("RATE_LIMIT_MAX_CALLS", "120"))
    )
    rate_limit_window_seconds: int = field(
        default_factory=lambda: int(os.environ.get("RATE_LIMIT_WINDOW_SECONDS", "60"))
    )

    # CORS (comma-separated origins, empty string = no CORS; only applies to HTTP transport)
    cors_origins: str = field(default_factory=lambda: os.environ.get("CORS_ORIGINS", ""))

    # Security
    # Bearer token required from HTTP clients. Mandatory when binding the HTTP
    # transport to a non-loopback address (py_mcp.__main__ refuses to start
    # otherwise). Clients send ``Authorization: Bearer <token>``.
    auth_token: str = field(default_factory=lambda: os.environ.get("MCP_AUTH_TOKEN", ""))
    mask_error_details: bool = field(
        default_factory=lambda: os.environ.get("MASK_ERROR_DETAILS", "false").lower() == "true"
    )

    # Display
    max_dataframe_rows: int = field(
        default_factory=lambda: int(os.environ.get("MAX_DATAFRAME_ROWS", "200"))
    )


# Singleton settings instance
settings = MCPSettings()
