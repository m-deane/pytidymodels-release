"""AC-M1-3. Fails on this baseline: no ui:// app resource is registered.

Falsify: import FastMCPApp or PrefabAppConfig, set app=True, point a script src at a CDN,
or change the fastmcp pin in pyproject.toml.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def main() -> int:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if 'fastmcp>=3.0.0,<4.1' not in pyproject:
        print("fastmcp pin changed")
        return 1
    mcp = "\n".join(
        path.read_text(encoding="utf-8", errors="replace") for path in (ROOT / "py_mcp").rglob("*.py")
    )
    if "ui://py-tidymodels/" not in mcp:
        print("missing ui://py-tidymodels/ resource")
        return 1
    if "from fastmcp.apps import AppConfig" not in mcp or "from fastmcp.server.apps import AppConfig" not in mcp:
        print("AppConfig import shim is incomplete")
        return 1
    for banned in ("FastMCPApp", "PrefabAppConfig", "app=True", "prefab_ui"):
        if banned in mcp:
            print(f"unsupported Apps API in use: {banned}")
            return 1
    lowered = mcp.lower()
    if "script src=" in lowered or "cdn." in lowered or "fetch(" in lowered or "websocket" in lowered:
        print("app HTML loads a remote script or opens a network call")
        return 1
    if "fastmcp.prompts.prompt" not in mcp:
        print("removed the fastmcp.prompts.prompt import the pin test protects")
        return 1
    print("AC-M1-3 pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
