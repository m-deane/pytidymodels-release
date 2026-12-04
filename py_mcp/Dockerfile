# Build context: the repository root (see py_mcp/docker-compose.yml), e.g.
#   docker build -f py_mcp/Dockerfile .
# py_mcp/Dockerfile.dockerignore keeps the virtualenv, .git and .claude* out.
FROM python:3.11-slim
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential && \
    rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project
COPY . .
RUN pip install --no-cache-dir -e ".[mcp]"

# Security: run as non-root user
RUN useradd -m -r mcpuser
USER mcpuser

# Default to HTTP transport for containerized deployment. The server listens on
# 0.0.0.0 inside the container, so it refuses to start unless MCP_AUTH_TOKEN is
# set (clients send "Authorization: Bearer <token>"). Publish the port on the
# host's loopback (127.0.0.1:8001:8001) unless it must be reachable remotely.
ENV MCP_TRANSPORT=http
ENV MCP_HOST=0.0.0.0
ENV MCP_PORT=8001
ENV LOG_LEVEL=INFO

EXPOSE 8001

CMD ["python", "-m", "py_mcp", "--transport", "http", "--host", "0.0.0.0", "--port", "8001"]
