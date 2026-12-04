# py-tidymodels Dashboard — Production Deployment Guide

This guide documents the operational surface area of the py-tidymodels
dashboard: every environment variable it honours, the Docker image
layout, CORS, the nginx reverse proxy, HTTPS, and health checks.

Copy `.env.production.example` to `.env.production` and edit it for your
environment. Never commit the real `.env.production` (it is ignored by
`.gitignore`).

## Environment Variables

The backend reads settings from environment variables (or a `.env` file
in the working directory). The canonical list lives in
`backend/config.py`; the common operational knobs are:

- `API_TITLE`, `API_VERSION` — metadata surfaced on `/docs` and `/health`.
- `API_PREFIX` (default `/api`) — mount point for every route. Set to
  `/api/v1` if you want versioned URLs; keep the frontend's
  `VITE_API_URL` in sync.
- `API_HOST` (default `0.0.0.0`), `API_PORT` (default `8000`).
- `DEBUG` (default `false`) — must remain `false` in production. Enables
  verbose tracebacks that leak paths and internals.
- `CORS_ORIGINS` — comma-separated list of allowed browser origins.
- `CORS_METHODS` — comma-separated HTTP methods (`GET,POST,...`). The
  default list covers the six verbs the dashboard uses today; tighten
  further if you deploy behind a WAF.
- `CORS_HEADERS` — comma-separated request headers the browser may send.
- `UPLOAD_DIR`, `RESULTS_DIR`, `WORKFLOWS_DIR` — persistent directories.
  Mount these as Docker volumes so they survive container restarts.
- `MAX_UPLOAD_SIZE` — upload size cap in bytes (default `104857600`,
  which is 100 MB).
- `REQUEST_TIMEOUT` (default `300` s), `WORKFLOW_TIMEOUT` (default `900` s).
- `RATE_LIMIT_GENERAL` (default `100/minute`) and `RATE_LIMIT_EXECUTE`
  (default `10/minute`) — slowapi rate limit strings.

Frontend env vars live in `frontend/.env.*` (Vite `import.meta.env`):

- `VITE_API_URL` (default `/api`) — absolute URL if the frontend and
  backend are served from different origins, relative if nginx proxies
  them together.

## Docker

A three-stage Dockerfile (`react-dashboard/Dockerfile`) ships the
frontend bundle and the backend in a single image:

1. **Frontend build** (`node:20-alpine`) — runs `npm ci && npm run build`
   against `frontend/` and emits `/dist`.
2. **Backend runtime** (`python:3.12-slim`) — installs the py-tidymodels
   package (with the `[timeseries]` extras) plus the backend's own
   `requirements.txt`. This stage runs uvicorn on `:8000`.
3. **nginx** (`nginx:1.27-alpine`) — serves the built frontend on
   `:8080` and proxies `/api` to the uvicorn container listening on the
   Docker bridge.

Build and run:

```bash
cd react-dashboard
docker build -t pytm-dashboard:latest .
docker run --rm -p 8080:8080 --env-file .env.production \
  -v $(pwd)/uploads:/app/uploads \
  -v $(pwd)/results:/app/results \
  pytm-dashboard:latest
```

The image listens on `:8080` by default so it can run unprivileged; map
it to `:80`/`:443` in your external reverse proxy or with
`-p 80:8080`/`-p 443:8080` when running directly.

## CORS Origins

Set `CORS_ORIGINS` to the exact origins your users browse from. Avoid
wildcards: the dashboard uses cookies (`allow_credentials=True`), which
is incompatible with `allow_origins=["*"]`.

Examples:

```
# Single-origin reverse-proxy deployment
CORS_ORIGINS=https://dashboard.example.com

# Split frontend/backend
CORS_ORIGINS=https://app.example.com,https://admin.example.com
```

`CORS_METHODS` and `CORS_HEADERS` default to tight allow-lists that
cover every call site the frontend makes; override them only if you
add new clients.

## Reverse Proxy

In production we terminate TLS at nginx and proxy `/api` to uvicorn.
Minimal nginx snippet:

```nginx
server {
  listen 443 ssl http2;
  server_name dashboard.example.com;

  ssl_certificate     /etc/letsencrypt/live/dashboard.example.com/fullchain.pem;
  ssl_certificate_key /etc/letsencrypt/live/dashboard.example.com/privkey.pem;

  # Static frontend bundle
  root /usr/share/nginx/html;
  index index.html;
  location / { try_files $uri /index.html; }

  # API proxy — preserves Content-Length so the 100 MB cap works.
  location /api/ {
    proxy_pass         http://backend:8000;
    proxy_http_version 1.1;
    proxy_set_header   Host              $host;
    proxy_set_header   X-Real-IP         $remote_addr;
    proxy_set_header   X-Forwarded-For   $proxy_add_x_forwarded_for;
    proxy_set_header   X-Forwarded-Proto $scheme;
    proxy_read_timeout 300s;
    client_max_body_size 110M;  # slack above the 100 MB upload cap
  }
}
```

Do not set `proxy_buffering off` for the API: uvicorn emits chunked
responses when workflows exceed a few MB of telemetry.

## HTTPS

Always terminate HTTPS. Two common recipes:

- **Let's Encrypt + nginx** — use `certbot --nginx` on the host or a
  sidecar container (`certbot/certbot`). Renew with a cron job.
- **Cloud load balancer** — put AWS ALB / GCP L7 LB / Cloudflare in
  front of the container and disable HTTP on port 80. The backend sees
  HTTPS via `X-Forwarded-Proto: https`, which FastAPI respects.

When HTTPS is terminated upstream, keep the CSP's `connect-src 'self'`
(set by `SecurityHeadersMiddleware`) and ensure session cookies carry
`Secure; HttpOnly; SameSite=Lax`.

## Health Checks

The backend exposes `GET /health` (no auth). It returns:

```json
{"status": "healthy", "version": "1.0.0"}
```

Wire this into:

- Docker healthcheck: `HEALTHCHECK --interval=30s --timeout=3s CMD \
  curl -f http://localhost:8000/health || exit 1`.
- Kubernetes readiness / liveness probes pointing at `/health` on the
  backend container.
- Your external monitoring (Datadog, Grafana, Pingdom). The response
  body is stable enough to match on `"status":"healthy"`.

For deeper introspection, `GET /` returns the API title, version, and
links to `/docs` and `/redoc` — useful as a smoke test after deploys.

## Browser E2E (Playwright)

Chromium journeys live under `frontend/e2e/` and are run in CI by
`.github/workflows/dashboard-e2e.yml` (hard-fail; traces uploaded on
failure). Locally, from `react-dashboard/frontend`:

```bash
npm run test:e2e:install   # once — installs Chromium + OS deps
npm run test:e2e           # boots API (8010) + Vite (5174) then runs specs
```

Override ports with `E2E_BACKEND_PORT` / `E2E_FRONTEND_PORT` if needed.
Firefox/WebKit matrix axes are intentionally deferred.
