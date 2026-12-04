"""
Application configuration settings.
"""

from pydantic import ConfigDict
from pydantic_settings import BaseSettings
from pathlib import Path
from typing import List, Optional


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Settings
    API_TITLE: str = "py-tidymodels Dashboard API"
    API_VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    API_HOST: str = "127.0.0.1"  # Loopback only; set to 0.0.0.0 only when running inside Docker/behind a reverse proxy
    API_PORT: int = 8000
    DEBUG: bool = False  # Set to True via environment for development

    # CORS Settings
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:5175",
        "http://127.0.0.1:5175",
        "http://localhost:5180",
        "http://127.0.0.1:5180",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]
    # Explicit CORS methods/headers (M-S1). Defaults cover every verb the
    # dashboard uses today. Override via env vars (comma-separated strings
    # parsed as lists by pydantic_settings) — never use "*" in production
    # because it pairs badly with allow_credentials=True.
    CORS_METHODS: List[str] = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
    CORS_HEADERS: List[str] = [
        "Content-Type",
        "Authorization",
        "X-API-Key",
        "X-Requested-With",
        "Accept",
        "Origin",
    ]

    # Storage Settings
    UPLOAD_DIR: Path = Path("./uploads")
    RESULTS_DIR: Path = Path("./results")
    WORKFLOWS_DIR: Path = Path("./workflows")
    # Optional second directory POST /api/results/import-bundle may read
    # ``bundle_path`` from (RESULTS_DIR is always allowed). Unset: RESULTS_DIR only.
    RESULT_BUNDLE_DIR: Optional[Path] = None
    MAX_UPLOAD_SIZE: int = 100 * 1024 * 1024  # 100MB

    # Execution Settings
    MAX_WORKERS: int = 4
    JOB_TIMEOUT: int = 0  # 0 = no timeout (disabled). Set >0 (seconds) to mark long-running jobs failed.
    # Feature Selection runs have no deadline by default (users stop them with
    # Cancel). Set >0 (seconds) to stop any run that reaches this limit.
    FEATURE_SELECTION_MAX_RUN_SECONDS: float = 0
    # A per-group run starts methods x groups x (1 + folds) processes; one whose
    # count exceeds this is refused with a 422 before any task is built. 0 = no limit.
    FEATURE_SELECTION_MAX_PER_GROUP_TASKS: int = 2000

    # Request Timeout & Rate Limiting
    # Cells (rows x columns, summed over panels) one as-of-panels request may
    # return; above it the request is a 422. 0 = no limit. The Explore page sends
    # 2 to 4 columns and 6 panels by default, so 5M covers ~200k-row files.
    EXPLORE_AS_OF_MAX_CELLS: int = 5_000_000
    REQUEST_TIMEOUT: int = 300  # 300 seconds (5 minutes) for general (non-workflow) requests
    WORKFLOW_TIMEOUT: int = 0  # 0 = no timeout (disabled). Set >0 (seconds) to cap workflow execution.
    RATE_LIMIT_GENERAL: str = "100/minute"  # General API rate limit
    RATE_LIMIT_EXECUTE: str = "10/minute"  # Workflow execution rate limit

    # In-memory storage limits
    MAX_STORIES: int = 50  # Maximum stories stored in memory
    RESULTS_CACHE_TTL: int = 3600  # Results cache TTL in seconds (1 hour)

    # Auth — optional API-key protection for mutating endpoints.
    # Auto-activates when API_HOST is non-loopback (0.0.0.0, etc.).
    # Set via API_KEY env var or .env file.
    API_KEY: Optional[str] = None

    model_config = ConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )


settings = Settings()

# Create directories if they don't exist
settings.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
settings.WORKFLOWS_DIR.mkdir(parents=True, exist_ok=True)
