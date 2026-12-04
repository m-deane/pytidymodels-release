"""
Shared validation utilities for API route handlers.

Provides input validation, path traversal protection, and structured error responses.
"""

import re
import logging
from pathlib import Path
from fastapi import HTTPException

logger = logging.getLogger(__name__)

# Pattern for valid job/file IDs: UUID format or alphanumeric with hyphens/underscores
# This prevents path traversal via crafted IDs like "../../../etc/passwd"
_SAFE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,255}$")


def validate_safe_id(value: str, param_name: str = "id") -> str:
    """Validate that an ID parameter is safe (no path traversal, reasonable format).

    Args:
        value: The ID string to validate.
        param_name: Name of the parameter for error messages.

    Returns:
        The validated ID string.

    Raises:
        HTTPException: 400 if the ID is invalid.
    """
    if not value or not value.strip():
        raise HTTPException(
            status_code=400,
            detail=f"Parameter '{param_name}' must not be empty.",
        )

    value = value.strip()

    # Block path traversal attempts
    if ".." in value or "/" in value or "\\" in value:
        logger.warning(f"Blocked path traversal attempt in {param_name}: {value!r}")
        raise HTTPException(
            status_code=400,
            detail=f"Parameter '{param_name}' contains invalid characters.",
        )

    if not _SAFE_ID_PATTERN.match(value):
        raise HTTPException(
            status_code=400,
            detail=f"Parameter '{param_name}' has invalid format. "
            f"Use alphanumeric characters, hyphens, underscores, or dots.",
        )

    return value


def validate_path_within_directory(filepath: Path, allowed_dir: Path) -> Path:
    """Ensure a resolved file path stays within the allowed directory.

    Prevents path traversal even after symlink resolution.

    Args:
        filepath: The file path to validate.
        allowed_dir: The directory the file must reside in.

    Returns:
        The resolved file path.

    Raises:
        HTTPException: 400 if the path escapes the allowed directory.
    """
    resolved = filepath.resolve()
    allowed_resolved = allowed_dir.resolve()

    if not resolved.is_relative_to(allowed_resolved):
        logger.warning(
            f"Path traversal blocked: {filepath} resolves outside {allowed_dir}"
        )
        raise HTTPException(
            status_code=400,
            detail="Invalid file path.",
        )

    return resolved


def validate_export_format(fmt: str, valid_formats: list) -> str:
    """Validate an export format string.

    Args:
        fmt: The format string to validate.
        valid_formats: List of allowed format strings.

    Returns:
        The validated format string.

    Raises:
        HTTPException: 400 if the format is invalid.
    """
    if fmt not in valid_formats:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid format '{fmt}'. Valid options: {valid_formats}",
        )
    return fmt
