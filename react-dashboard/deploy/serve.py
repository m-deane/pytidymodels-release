"""
HuggingFace Space entry point — serves FastAPI backend + React static frontend.
"""
import os
from pathlib import Path
from fastapi import Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse

# Import the existing FastAPI app
from main import app

STATIC_DIR = Path("/app/static")

if STATIC_DIR.exists() and (STATIC_DIR / "index.html").exists():
    # Remove the default root handler that returns JSON
    app.routes[:] = [r for r in app.routes if not (hasattr(r, 'path') and r.path == '/' and hasattr(r, 'methods') and 'GET' in r.methods and r.endpoint.__name__ == 'root')]

    # Read index.html once
    _index_html = (STATIC_DIR / "index.html").read_text()

    # Serve root
    @app.get("/", response_class=HTMLResponse)
    async def serve_index():
        return _index_html

    # Mount assets
    if (STATIC_DIR / "assets").exists():
        app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="static-assets")

    # Serve other static files (favicon, manifest, etc.)
    @app.get("/{filename:path}")
    async def serve_static_or_spa(filename: str, request: Request):
        # Don't intercept API routes
        if filename.startswith("api/") or filename.startswith("docs") or filename.startswith("redoc") or filename.startswith("openapi"):
            return None  # Let FastAPI handle it

        # Try to serve static file
        # Resolve and require containment: an absolute ``filename`` (e.g. a
        # request for ``//etc/passwd``) makes ``STATIC_DIR / filename`` discard
        # STATIC_DIR entirely, so a ``..`` substring check is not enough.
        static_root = STATIC_DIR.resolve()
        static_file = (STATIC_DIR / filename).resolve()
        if static_file.is_relative_to(static_root) and static_file.is_file():
            return FileResponse(str(static_file))

        # SPA fallback — serve index.html for client-side routing
        return HTMLResponse(_index_html)
