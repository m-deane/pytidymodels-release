"""Baseline security response-header middleware (M-S2 / Enh 10).

Attaches the following headers to every outgoing response unless the
handler has already set them:

- ``X-Content-Type-Options: nosniff`` — prevents MIME-sniffing.
- ``Referrer-Policy: strict-origin-when-cross-origin`` — strips referrer
  details on cross-origin navigations.
- ``X-Frame-Options: DENY`` — blocks framing; the dashboard is never
  embedded in third-party pages **by default**. Set
  ``ALLOW_FRAME_EMBED=1`` (or supply ``ALLOW_FRAME_ANCESTORS``) when the
  app is intentionally embedded (e.g. a HuggingFace Space, where the HF
  UI iframes the app at ``https://huggingface.co``). In that mode we
  drop ``X-Frame-Options`` entirely (it's a single-value legacy header
  that can't express a whitelist) and let the CSP ``frame-ancestors``
  directive do the policy work.
- ``Content-Security-Policy`` — baseline CSP tuned to the dashboard's
  Plotly + inline-style usage. The policy allows ``'unsafe-inline'`` and
  ``'unsafe-eval'`` for scripts because Plotly relies on them; tighten
  further once the renderer is moved to a hashed bundle.

The middleware uses :py:meth:`dict.setdefault` so route handlers or
downstream middleware can override any of these headers if they need to
(e.g. to relax the CSP for a specific endpoint that embeds Plotly SVGs
served from a CDN).
"""

import os

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request


def _resolve_frame_ancestors() -> str:
    """Return the CSP ``frame-ancestors`` value for the current env.

    Precedence:
      1. ``ALLOW_FRAME_ANCESTORS`` — raw space-separated source list.
      2. ``ALLOW_FRAME_EMBED`` truthy — allow HuggingFace Spaces by
         default (``'self' https://huggingface.co``).
      3. Default → ``'none'`` (block all framing).
    """
    explicit = os.environ.get("ALLOW_FRAME_ANCESTORS", "").strip()
    if explicit:
        return explicit
    if os.environ.get("ALLOW_FRAME_EMBED", "").lower() in ("1", "true", "yes"):
        return "'self' https://huggingface.co"
    return "'none'"


def _build_csp() -> str:
    # Keep this policy in sync with the frontend bundle — Plotly currently
    # ships inline scripts/styles, so both ``'unsafe-inline'`` and
    # ``'unsafe-eval'`` are required for ``script-src``. ``connect-src
    # 'self'`` pins XHR/fetch to the same origin (the nginx reverse-proxy
    # in production will forward ``/api`` to the backend, so this is
    # always same-origin).
    return (
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "connect-src 'self' http://localhost:8001 ws://localhost:8001; "
        "font-src 'self' data:; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        f"frame-ancestors {_resolve_frame_ancestors()}"
    )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline security response headers to every response."""

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault(
            "Referrer-Policy", "strict-origin-when-cross-origin"
        )
        # X-Frame-Options is a legacy single-value header — skip it when
        # the deployment has opted into framing. frame-ancestors in the
        # CSP covers the same ground.
        allow_embed = os.environ.get("ALLOW_FRAME_EMBED", "").lower() in (
            "1", "true", "yes"
        ) or bool(os.environ.get("ALLOW_FRAME_ANCESTORS", "").strip())
        if not allow_embed:
            response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Content-Security-Policy", _build_csp())
        # Chrome Private Network Access: allow cross-port localhost fetches in dev
        if request.headers.get("access-control-request-private-network"):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response
