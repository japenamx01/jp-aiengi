# =============================================================================
# Stage 1 — Builder
# =============================================================================
# We use a multi-stage build so that build tools (uv, compilers, headers) stay
# out of the final image, keeping it small and reducing the attack surface.
FROM python:3.11-slim AS builder

# Install uv — a fast Python package manager written in Rust.
# Copying the static binary from the official image is the fastest method.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency manifests first. Docker caches each layer, so dependencies
# are only reinstalled when pyproject.toml or uv.lock actually change.
COPY pyproject.toml uv.lock* ./

# Install production dependencies only (no dev tools like pytest/ruff).
# --no-install-project skips installing our own package (we just need deps).
# uv will generate the lockfile if it doesn't exist yet.
RUN uv sync --no-install-project --no-dev


# =============================================================================
# Stage 2 — Runtime
# =============================================================================
# Start from a clean slim image — no build tools, no uv, no cached layers
# from the builder stage. Only the virtual environment is carried over.
FROM python:3.11-slim AS runtime

# Never run containers as root. Create a dedicated user and group so the
# process has minimal filesystem and OS-level privileges.
RUN groupadd --system appgroup && \
    useradd --system --gid appgroup --create-home appuser

WORKDIR /app

# Bring in the pre-built virtual environment from the builder stage.
# --chown sets ownership AS the files are copied. A separate `RUN chown -R`
# would rewrite every file into a NEW layer, duplicating the whole venv
# (~3.5 GB once torch is in) inside the image.
COPY --from=builder --chown=appuser:appgroup /app/.venv /app/.venv

# Copy application source code.
COPY --chown=appuser:appgroup app/ /app/app/

# The WORKDIR itself was created by root; hand it over (non-recursive, cheap).
# The Hugging Face cache dir is pre-created as appuser so the named volume that
# compose mounts there (reranker weights) inherits appuser ownership instead of
# root's — otherwise the first model download fails with a permission error.
RUN chown appuser:appgroup /app && \
    mkdir -p /home/appuser/.cache/huggingface && \
    chown -R appuser:appgroup /home/appuser/.cache

# Put the virtual environment's bin directory first on PATH so `python` and
# `uvicorn` resolve to the versions installed inside the venv.
ENV PATH="/app/.venv/bin:$PATH"
# Print logs immediately instead of buffering — critical for container logging.
ENV PYTHONUNBUFFERED=1
# Don't generate .pyc files at runtime; they add no value inside a container.
ENV PYTHONDONTWRITEBYTECODE=1

# Switch to the non-root user for all subsequent commands and at runtime.
USER appuser

EXPOSE 8000

# Docker-native health check. The orchestrator (Compose, Swarm, K8s) will
# mark the container as unhealthy if this probe fails consecutively.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
