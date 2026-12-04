"""Optional API-key authentication middleware (F-068).

Auto-activates when the bind address is non-loopback AND an ``API_KEY``
environment variable / config value is set.  Protects mutating endpoints
(POST, PUT, PATCH, DELETE) by requiring an ``X-API-Key`` header whose
value matches ``settings.API_KEY``.

GET / HEAD / OPTIONS requests are always allowed so the health-check and
CORS preflight keep working without credentials.

When the middleware is inactive (loopback-only binding or no API_KEY
configured) all requests pass through untouched.
"""

import hmac
import os

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from config import settings

# Methods that are safe (read-only / preflight) and never require auth.
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

# Addresses considered loopback — anything else triggers auth.
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def check_bind_is_protected() -> None:
    """Fail closed at startup: a non-loopback bind with no ``API_KEY`` would
    expose every mutating route (model fits, uploads, deletes) unauthenticated.

    A deployment that deliberately serves a public, unauthenticated demo
    (e.g. a HuggingFace Space) must say so with ``ALLOW_UNAUTHENTICATED=1``.
    """
    if settings.API_HOST in _LOOPBACK_HOSTS or settings.API_KEY:
        return
    if os.environ.get("ALLOW_UNAUTHENTICATED", "").strip().lower() in {"1", "true", "yes"}:
        return
    raise RuntimeError(
        f"Refusing to start: API_HOST={settings.API_HOST!r} is not loopback and "
        "API_KEY is unset, so every mutating route would be unauthenticated. "
        "Set API_KEY, bind to 127.0.0.1, or set ALLOW_UNAUTHENTICATED=1 to "
        "serve a public demo on purpose."
    )


def _auth_required() -> bool:
    """Return True if API-key auth should be enforced."""
    if not settings.API_KEY:
        return False
    return settings.API_HOST not in _LOOPBACK_HOSTS


class APIKeyAuthMiddleware(BaseHTTPMiddleware):
    """Reject mutating requests that lack a valid ``X-API-Key`` header
    when the server is bound to a non-loopback address."""

    async def dispatch(self, request: Request, call_next):
        if not _auth_required():
            return await call_next(request)

        # Safe methods pass through without auth.
        if request.method in _SAFE_METHODS:
            return await call_next(request)

        # Check X-API-Key header (constant-time comparison).
        provided = request.headers.get("X-API-Key", "")
        if not provided or not hmac.compare_digest(provided, settings.API_KEY):
            return JSONResponse(
                status_code=401,
                content={
                    "detail": (
                        "Missing or invalid X-API-Key header. "
                        "Set the API_KEY env var and pass it via the "
                        "X-API-Key request header."
                    )
                },
            )

        return await call_next(request)
