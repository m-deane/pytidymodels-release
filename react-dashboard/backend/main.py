"""
py-tidymodels Dashboard API

Main FastAPI application entry point.
"""

import sys
import os
from typing import Tuple

# Use spawn so parallel workers (n_jobs > 1) don't share uvicorn's asyncio
# loop (avoids BrokenPipeError). JOBLIB_START_METHOD is read when joblib is
# imported. LOKY_START_METHOD is applied below because joblib 1.6 does not
# read that name itself; loky pools otherwise keep the built-in "loky" method.
os.environ.setdefault("LOKY_START_METHOD", "spawn")
os.environ.setdefault("JOBLIB_START_METHOD", "spawn")

from py_workflows.parallel_utils import apply_loky_start_method

apply_loky_start_method()

# Several request threads start joblib loky pools; two at once with different
# n_jobs deadlock joblib's shared executor and wedge every later loky call.
from services.loky_guard import install_loky_guard

install_loky_guard()

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from starlette.middleware.base import BaseHTTPMiddleware
import asyncio

from config import settings

# Dedicated thread pool for CPU-bound workflow execution.
# Using a module-level executor avoids the "cannot schedule new futures after
# shutdown" error that occurs when uvicorn --reload shuts down the default
# executor between reloads.
def _make_workflow_pool():
    return ThreadPoolExecutor(
        max_workers=int(os.environ.get("WORKFLOW_WORKERS", 4)),
        thread_name_prefix="workflow",
    )


_workflow_executor_pool = _make_workflow_pool()


def active_workflow_pool(app):
    """Return a live workflow pool.

    A previous lifespan (TestClient teardown, uvicorn --reload) shuts the
    pool down. Publishing the replacement on app.state is not enough when the
    next request reads the shut-down instance, which raises
    ``cannot schedule new futures after shutdown``.
    """
    global _workflow_executor_pool
    pool = getattr(app.state, "workflow_pool", None)
    if pool is None or getattr(pool, "_shutdown", False):
        pool = _make_workflow_pool()
        _workflow_executor_pool = pool
        app.state.workflow_pool = pool
    return pool

# Rate limiter
limiter = Limiter(key_func=get_remote_address)


class TimeoutMiddleware(BaseHTTPMiddleware):
    """Middleware that enforces a request timeout.

    Paths in ``exempt_paths`` run without the timeout: a synchronous route
    whose work is meant to finish however long it takes would otherwise be
    cut off with a 504 and lose its results.

    The 504 ends the wait, not necessarily the work: a route that hands its
    work to a thread keeps going. Such a route records what it started and
    sets ``request.state.on_timeout`` so the 504 names it.
    """

    def __init__(self, app, timeout: int = 300, exempt_paths: Tuple[str, ...] = ()):
        super().__init__(app)
        self.timeout = timeout
        self.exempt_paths = frozenset(exempt_paths)

    async def dispatch(self, request: Request, call_next):
        # Skip timeout for WebSocket upgrades — they are long-lived connections
        if request.headers.get("upgrade", "").lower() == "websocket":
            return await call_next(request)
        if request.url.path in self.exempt_paths:
            return await call_next(request)
        try:
            return await asyncio.wait_for(
                call_next(request),
                timeout=self.timeout,
            )
        except asyncio.TimeoutError:
            content = {"detail": f"Request timed out after {self.timeout} seconds"}
            # A route whose work carries on after the timeout registers
            # ``request.state.on_timeout``. It is told the wait is over and
            # returns what the 504 should add: what is still running and
            # where to poll for it. Its ``detail`` follows the timeout line.
            on_timeout = getattr(request.state, "on_timeout", None)
            if callable(on_timeout):
                extra = dict(on_timeout())
                more = extra.pop("detail", None)
                if more:
                    content["detail"] = f"{content['detail']}. {more}"
                content.update(extra)
            return JSONResponse(status_code=504, content=content)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup/shutdown events."""
    global _workflow_executor_pool
    # Startup
    from middleware.api_key_auth import check_bind_is_protected

    check_bind_is_protected()
    print(f"Starting {settings.API_TITLE} v{settings.API_VERSION}")
    print(f"Debug mode: {settings.DEBUG}")
    print(f"Upload directory: {settings.UPLOAD_DIR}")
    print(f"Results directory: {settings.RESULTS_DIR}")
    print(
        f"Rate limits: general={settings.RATE_LIMIT_GENERAL}, execute={settings.RATE_LIMIT_EXECUTE}"
    )
    print(f"Request timeout: {settings.REQUEST_TIMEOUT}s")
    from services.example_datasets import seed_example_datasets

    try:
        seeded = seed_example_datasets(settings.UPLOAD_DIR)
        print(f"Example datasets registered as saved datasets: {len(seeded)} written")
    except OSError as exc:
        print(f"Could not register the example datasets: {exc}")
    # Expose pool on app.state so route handlers can access it
    app.state.workflow_pool = _workflow_executor_pool
    yield
    # Shutdown
    print("Shutting down...")
    _workflow_executor_pool.shutdown(wait=False)
    # Fresh pool for the next lifespan cycle (uvicorn --reload). Publish it
    # on app.state so a caller that does not re-enter lifespan does not keep
    # the shut-down executor.
    _workflow_executor_pool = _make_workflow_pool()
    app.state.workflow_pool = _workflow_executor_pool


# Create FastAPI application — suppress /docs and /redoc in production so the
# full API schema is not served to anyone on the LAN when DEBUG=False.
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description="API for py-tidymodels Tidymodels Studio",
    lifespan=lifespan,
    debug=settings.DEBUG,
    docs_url="/docs" if settings.DEBUG else None,
    redoc_url="/redoc" if settings.DEBUG else None,
    openapi_url="/openapi.json" if settings.DEBUG else None,
)

# Add rate limiter to app state
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add timeout middleware. A Feature Selection run has no row cap and no
# per-method deadline, so it is exempt from the whole-request timeout too.
app.add_middleware(
    TimeoutMiddleware,
    timeout=settings.REQUEST_TIMEOUT,
    exempt_paths=(f"{settings.API_PREFIX}/feature-selection/run",),
)

# Configure CORS — explicit method/header lists (M-S1). Avoid the catch-all
# "*" because it pairs poorly with allow_credentials=True and widens the
# attack surface for CSRF-style abuse.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=settings.CORS_METHODS,
    allow_headers=settings.CORS_HEADERS + ["Access-Control-Request-Private-Network"],
)


class PrivateNetworkAccessMiddleware(BaseHTTPMiddleware):
    """Respond to Chrome Private Network Access preflight requests (OPTIONS).

    Chrome sends a preflight with ``Access-Control-Request-Private-Network: true``
    when a public page fetches a private-network resource (e.g. localhost:5175 →
    localhost:8001). The server must echo ``Access-Control-Allow-Private-Network: true``
    in the preflight response, otherwise Chrome blocks the request.
    """

    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)
        if request.headers.get("access-control-request-private-network"):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response


app.add_middleware(PrivateNetworkAccessMiddleware)

# F-068: optional API-key auth for mutating endpoints when bound to a
# non-loopback address. Safe methods (GET/HEAD/OPTIONS) pass through so
# health checks and CORS preflight keep working. Activate by setting
# API_KEY env var and binding to 0.0.0.0.
from middleware.api_key_auth import APIKeyAuthMiddleware

app.add_middleware(APIKeyAuthMiddleware)

# Baseline security headers (M-S2 / Enh 10). Adds X-Content-Type-Options,
# Referrer-Policy, X-Frame-Options, and a minimum-viable Content-Security-
# Policy to every outgoing response.
from middleware.security_headers import SecurityHeadersMiddleware

app.add_middleware(SecurityHeadersMiddleware)


# Health check endpoint
@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "version": settings.API_VERSION}


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    info: dict = {
        "name": settings.API_TITLE,
        "version": settings.API_VERSION,
    }
    if settings.DEBUG:
        info["docs"] = "/docs"
        info["redoc"] = "/redoc"
    return info


# Import and include routers
from api.routes import (
    data,
    recipes,
    models,
    workflow,
    results,
    export,
    interpret,
    conformal,
    stacks,
    backtest,
    story,
    forecast,
    formula,
    reconcile,
    metrics,
    whatif,
    optimize,
    diagnostics,
    automl,
    wizard,
    residuals,
    mlflow_tracking,
    templates,
    experiments,
    feature_selection,
)

app.include_router(data.router, prefix=f"{settings.API_PREFIX}/data", tags=["Data"])
app.include_router(recipes.router, prefix=f"{settings.API_PREFIX}/recipes", tags=["Recipes"])
app.include_router(models.router, prefix=f"{settings.API_PREFIX}/models", tags=["Models"])
app.include_router(workflow.router, prefix=f"{settings.API_PREFIX}/workflow", tags=["Workflow"])
app.include_router(results.router, prefix=f"{settings.API_PREFIX}/results", tags=["Results"])
app.include_router(export.router, prefix=f"{settings.API_PREFIX}/export", tags=["Export"])
app.include_router(
    interpret.router, prefix=f"{settings.API_PREFIX}/interpret", tags=["Interpretability"]
)
app.include_router(
    conformal.router, prefix=f"{settings.API_PREFIX}/conformal", tags=["Conformal Prediction"]
)
app.include_router(stacks.router, prefix=f"{settings.API_PREFIX}/stacks", tags=["Stacking"])
app.include_router(backtest.router, prefix=f"{settings.API_PREFIX}/backtest", tags=["Backtesting"])
app.include_router(story.router, prefix=f"{settings.API_PREFIX}/story", tags=["Model Story"])
app.include_router(forecast.router, prefix=f"{settings.API_PREFIX}/forecast", tags=["Forecasting"])
app.include_router(
    formula.router, prefix=f"{settings.API_PREFIX}/formula", tags=["Formula Generation"]
)
app.include_router(
    reconcile.router, prefix=f"{settings.API_PREFIX}/reconcile", tags=["Reconciliation"]
)
app.include_router(metrics.router, prefix=f"{settings.API_PREFIX}/metrics", tags=["Metrics"])
app.include_router(whatif.router, prefix=f"{settings.API_PREFIX}/whatif", tags=["What-If"])
app.include_router(optimize.router, prefix=f"{settings.API_PREFIX}/optimize", tags=["Optimise"])
app.include_router(
    diagnostics.router, prefix=f"{settings.API_PREFIX}/diagnostics", tags=["Diagnostics"]
)

if sys.version_info >= (3, 10):  # py_signals needs Python 3.10+; the rest of the API still serves on 3.9
    from api.routes import signals

    app.include_router(signals.router, prefix=f"{settings.API_PREFIX}/signals", tags=["Signals"])
app.include_router(automl.router, prefix=f"{settings.API_PREFIX}/automl", tags=["AutoML"])
app.include_router(wizard.router, prefix=f"{settings.API_PREFIX}", tags=["Wizard"])
app.include_router(
    residuals.router, prefix=f"{settings.API_PREFIX}/residuals", tags=["Residual Boosting"]
)
app.include_router(mlflow_tracking.router, prefix=f"{settings.API_PREFIX}/mlflow", tags=["MLflow"])
app.include_router(templates.router, prefix=f"{settings.API_PREFIX}/templates", tags=["Templates"])
app.include_router(
    experiments.router, prefix=f"{settings.API_PREFIX}/experiments", tags=["Experiments"]
)
app.include_router(
    feature_selection.router,
    prefix=f"{settings.API_PREFIX}/feature-selection",
    tags=["Feature Selection"],
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG,
    )
