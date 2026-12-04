"""Static MCP App for the tidy reader.

The HTML names the tidy columns. The numbers stay in the tool's text result.
No remote script, no fetch, and no host permission is requested.
"""

try:
    from fastmcp.apps import AppConfig
except ImportError:
    from fastmcp.server.apps import AppConfig

from py_mcp.server import mcp

TIDY_APP_URI = "ui://py-tidymodels/tidy-model"
TIDY_MODEL_APP = AppConfig(resource_uri=TIDY_APP_URI)
TIDY_APP_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>tidy</title></head>
<body>
<p>tidy columns: term, estimate, std_error, statistic, p_value.</p>
<p>The numbers are in the tool text result.</p>
</body>
</html>
"""


@mcp.resource(
    TIDY_APP_URI,
    name="tidy_model_app",
    description="Column guide for tidy_model. The numbers are in the tool text result.",
    mime_type="text/html;profile=mcp-app",
)
def tidy_model_app() -> str:
    """Return the static tidy column guide."""
    return TIDY_APP_HTML
