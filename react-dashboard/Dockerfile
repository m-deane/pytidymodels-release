# syntax=docker/dockerfile:1.7
#
# py-tidymodels Dashboard — multi-stage production image (Enh 12).
#
# Stage 1 (frontend-builder): compile the Vite/TypeScript bundle.
# Stage 2 (backend-runtime):  install the Python package + backend deps.
# Stage 3 (final):            nginx + the pinned python/uvicorn process.
#
# The resulting image listens on :8080 (unprivileged) so it can run as a
# non-root user. Map to :80/:443 externally via `-p` or an upstream LB.
#
# Build:
#   docker build -t pytm-dashboard:latest react-dashboard
#
# Run:
#   docker run --rm -p 8080:8080 --env-file react-dashboard/.env.production \
#     -v $(pwd)/uploads:/app/uploads -v $(pwd)/results:/app/results \
#     pytm-dashboard:latest

########################
# 1. Frontend builder  #
########################
FROM node:20-alpine AS frontend-builder
WORKDIR /frontend

# Copy manifests first for better layer caching
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci --no-audit --no-fund

# Copy the rest of the frontend source and build
COPY frontend/ ./
RUN npm run build

########################
# 2. Backend runtime   #
########################
FROM python:3.12-slim AS backend-runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# System packages required for scientific Python wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy the py-tidymodels package source so `pip install .[timeseries]` works.
# The repo root lives at the build context's parent, so we copy the whole
# thing and target the subdirectory. When building from the
# react-dashboard/ directory, pass --build-arg PROJECT_ROOT=.. or run
# `docker build -f react-dashboard/Dockerfile .` from the repo root.
COPY pyproject.toml /tmp/pytm-src/pyproject.toml
COPY py_hardhat /tmp/pytm-src/py_hardhat
COPY py_parsnip /tmp/pytm-src/py_parsnip
COPY py_rsample /tmp/pytm-src/py_rsample
COPY py_workflows /tmp/pytm-src/py_workflows
COPY py_recipes /tmp/pytm-src/py_recipes
COPY py_yardstick /tmp/pytm-src/py_yardstick
COPY py_tune /tmp/pytm-src/py_tune
COPY py_workflowsets /tmp/pytm-src/py_workflowsets
COPY py_visualize /tmp/pytm-src/py_visualize
COPY py_interpret /tmp/pytm-src/py_interpret
COPY py_backtest /tmp/pytm-src/py_backtest
COPY py_stacks /tmp/pytm-src/py_stacks
COPY py_story /tmp/pytm-src/py_story
COPY py_reconcile /tmp/pytm-src/py_reconcile
COPY py_causal /tmp/pytm-src/py_causal
COPY py_mcp /tmp/pytm-src/py_mcp
COPY py_mlflow /tmp/pytm-src/py_mlflow
COPY py_bayes /tmp/pytm-src/py_bayes
COPY py_core /tmp/pytm-src/py_core
COPY py_sensitivity /tmp/pytm-src/py_sensitivity
COPY py_optimize /tmp/pytm-src/py_optimize
COPY py_signals /tmp/pytm-src/py_signals
COPY README.md /tmp/pytm-src/README.md

# Install py-tidymodels with the [timeseries] extras (prophet +
# neuralprophet) and [gam] (pygam; scipy<1.17). Keep the editable install
# pattern aligned with the local requirements file.
RUN pip install --upgrade pip \
    && pip install "/tmp/pytm-src/[timeseries,gam]"

# Backend's own requirements. The -e ../../ line in requirements.txt
# targets the local dev checkout, so strip it here and rely on the
# installed package above.
COPY backend/requirements.txt /app/backend/requirements.txt
RUN sed -i '/^-e \.\.\/\.\.\/$/d' /app/backend/requirements.txt \
    && pip install -r /app/backend/requirements.txt

# Copy backend source.
COPY backend/ /app/backend/

########################
# 3. Final (nginx)     #
########################
FROM python:3.12-slim AS final
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install nginx on top of the slim python base so we can run both the
# reverse proxy and uvicorn inside a single container (convenient for
# single-node deploys; for multi-node, split into two images).
RUN apt-get update \
    && apt-get install -y --no-install-recommends nginx curl \
    && rm -rf /var/lib/apt/lists/*

# Pull the installed site-packages + backend source from the runtime stage.
COPY --from=backend-runtime /usr/local/lib/python3.12/site-packages \
     /usr/local/lib/python3.12/site-packages
COPY --from=backend-runtime /usr/local/bin /usr/local/bin
COPY --from=backend-runtime /app /app

# Built frontend bundle.
COPY --from=frontend-builder /frontend/dist /usr/share/nginx/html

# nginx config: serve the bundle on :8080, proxy /api to uvicorn :8000.
COPY <<'NGINX' /etc/nginx/conf.d/default.conf
server {
    listen 8080;
    server_name _;
    root /usr/share/nginx/html;
    index index.html;

    client_max_body_size 110M;

    location /api/ {
        proxy_pass         http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header   Host              $host;
        proxy_set_header   X-Real-IP         $remote_addr;
        proxy_set_header   X-Forwarded-For   $proxy_add_x_forwarded_for;
        proxy_set_header   X-Forwarded-Proto $scheme;
        proxy_read_timeout 300s;
    }

    location / {
        try_files $uri /index.html;
    }
}
NGINX

# Write a complete nginx.conf that works for non-root users.
# All temp/pid/log paths are under /tmp or /var/log/nginx (owned by app).
COPY <<'NGINXCONF' /etc/nginx/nginx.conf
worker_processes auto;
pid /tmp/nginx.pid;
error_log /var/log/nginx/error.log warn;

events {
    worker_connections 1024;
}

http {
    include /etc/nginx/mime.types;
    default_type application/octet-stream;

    client_body_temp_path /tmp/nginx_client_temp;
    proxy_temp_path        /tmp/nginx_proxy_temp;
    fastcgi_temp_path      /tmp/nginx_fastcgi_temp;
    uwsgi_temp_path        /tmp/nginx_uwsgi_temp;
    scgi_temp_path         /tmp/nginx_scgi_temp;

    access_log /var/log/nginx/access.log;
    sendfile on;
    keepalive_timeout 65;

    include /etc/nginx/conf.d/*.conf;
}
NGINXCONF

RUN rm -f /etc/nginx/sites-enabled/default \
    && mkdir -p /tmp/nginx_client_temp /tmp/nginx_proxy_temp \
                /tmp/nginx_fastcgi_temp /tmp/nginx_uwsgi_temp /tmp/nginx_scgi_temp

# Non-root runtime user.
RUN groupadd --system app && useradd --system --gid app --home /app app \
    && chown -R app:app /app /var/log/nginx /var/lib/nginx /etc/nginx \
    && mkdir -p /tmp/nginx_client_temp /tmp/nginx_proxy_temp \
                /tmp/nginx_fastcgi_temp /tmp/nginx_uwsgi_temp /tmp/nginx_scgi_temp \
    && chown -R app:app /tmp/nginx_client_temp /tmp/nginx_proxy_temp \
                        /tmp/nginx_fastcgi_temp /tmp/nginx_uwsgi_temp /tmp/nginx_scgi_temp

USER app
WORKDIR /app/backend
EXPOSE 8080

# Health check: nginx frontend is sufficient (uvicorn may still be loading).
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD curl -sf http://localhost:8080/ >/dev/null 2>&1 || exit 1

# Start uvicorn in the background, nginx in the foreground.
CMD ["sh", "-c", "uvicorn main:app --host 127.0.0.1 --port 8000 & exec nginx -g 'daemon off;'"]
