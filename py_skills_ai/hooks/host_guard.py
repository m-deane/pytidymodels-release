"""Refuse a host event that carries a callable, a secret, or an Ask Omega token."""

import json
import re

_SECRET_KEYS = frozenset(
    {
        "api_key",
        "secret",
        "token",
        "authorization",
        "ask_omega",
        "password",
        "passwd",
        "private_key",
        "access_token",
        "credential",
        "credentials",
    }
)
_CALLABLE_KEYS = frozenset({"callable", "function", "func", "fn", "code", "callback"})
_CALLABLE_VALUES = frozenset({"callable", "function", "code", "lambda"})
_ASK_OMEGA = re.compile(r"ask[\s_\-]*omega")
_MAX_LIMIT = 500


def _norm_key(key):
    return str(key).strip().lower().replace("-", "_")


def _walk(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key, value
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def check(event):
    """Allow a bounded catalog-style event. Refuse secrets, callables and Ask Omega."""
    if not isinstance(event, dict):
        return {"allow": False, "reason": "event must be a mapping"}
    blob = json.dumps(event, default=str).lower()
    if _ASK_OMEGA.search(blob):
        return {"allow": False, "reason": "Ask Omega is not a tool on this server"}
    for key, value in _walk(event):
        lowered = _norm_key(key)
        if lowered in _SECRET_KEYS or lowered in _CALLABLE_KEYS or callable(value):
            return {"allow": False, "reason": f"{key} is not accepted"}
        if str(value).lower() in _CALLABLE_VALUES:
            return {"allow": False, "reason": "callable values are not accepted"}
    tool = event.get("tool")
    if not isinstance(tool, str) or not tool.strip():
        return {"allow": False, "reason": "a catalog event names a tool"}
    limit = event.get("limit", 1)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= _MAX_LIMIT:
        return {"allow": False, "reason": f"limit must be an integer from 1 to {_MAX_LIMIT}"}
    return {"allow": True, "reason": "bounded catalog call"}
