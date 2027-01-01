# One image for the room agent and (optionally) the shim that serves its LLM endpoint. Build context: the repo root
#   docker build -f deploy/livekit/Dockerfile -t onmysayso-livekit .
# Pin PYTHON_IMAGE by digest in your site record once resolved.
ARG PYTHON_IMAGE=python:3.12.8-slim-bookworm
FROM ${PYTHON_IMAGE} AS build
# Mirrors scripts/uv-pin.env (UV_PIN=0.14.0), enforced by scripts/uv-pin-check; not an independent tool choice.
ARG UV_VERSION=0.14.0
RUN pip install --no-cache-dir "uv==${UV_VERSION}"
WORKDIR /src
COPY pyproject.toml uv.lock ./
COPY libs ./libs
COPY apps/livekit-agent ./apps/livekit-agent
COPY apps/ha-voice-shim ./apps/ha-voice-shim
# Only the two apps and their libs; the other workspace members are not needed (nor present) in this build.
RUN UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --frozen --no-dev --no-editable \
      --package livekit-agent --package ha-voice-shim

# Hosts whose virtual CPU lacks x86-64-v2 (a QEMU default CPU type) cannot run numpy 2.x wheels. On such a host build with
#   --build-arg NUMPY_SPEC="numpy==1.26.4"
# (or give the VM a host CPU type). Empty by default: the locked numpy is used.
ARG NUMPY_SPEC=""
RUN if [ -n "$NUMPY_SPEC" ]; then uv pip install --python /opt/venv/bin/python "$NUMPY_SPEC"; fi

FROM ${PYTHON_IMAGE}
RUN useradd --system --create-home --uid 10001 onmysayso && mkdir /data && chown onmysayso /data
COPY --from=build /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
USER onmysayso
WORKDIR /home/onmysayso
CMD ["python", "-m", "livekit_agent", "start"]
