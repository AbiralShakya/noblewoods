# syntax=docker/dockerfile:1.7
#
# VLSR container images.
#
#   docker build --target hosted -t vlsr:hosted .   # web workbench, power-density thermal screen, offline model catalog
#   docker build --target full   -t vlsr:full   .   # adds the pinned HotSpot 7.0 build for junction temperatures
#
#   docker run --rm -p 127.0.0.1:8000:8000 vlsr:full                      # workbench on http://localhost:8000
#   docker run --rm -p 127.0.0.1:8000:8000 vlsr:full ui                   # the same, explicitly
#   docker run --rm -v "$PWD:/work" -w /work vlsr:full design my_chip.yaml
#   docker run --rm -i vlsr:full mcp                            # MCP server on stdio
#
# Both targets use Ubuntu 24.04 and its Python 3.12, the platform HotSpot's pinned build is checked on, so the
# `full` image runs the same Python stack as `hosted` with one extra binary.

ARG BASE_IMAGE=ubuntu:24.04

# ---------------------------------------------------------------------------------------------------------------
FROM ${BASE_IMAGE} AS base
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3.12 python3.12-venv ca-certificates tini \
 && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------------------------------------------
# Build the package into a self-contained venv. Runs use the analytic mapper; for the hosted target,
# --build-arg EXTRAS=ui,mapping also installs AccelForge, which builds from source.
FROM base AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential git \
 && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/vlsr/venv && /opt/vlsr/venv/bin/pip install "pip>=25.3"
ENV PATH=/opt/vlsr/venv/bin:$PATH
WORKDIR /src
COPY . .
ARG EXTRAS=ui
RUN pip install --build-constraint constraints-accelforge-build.txt ".[${EXTRAS}]"
# Cache every bundled model's Hub config at its pinned commit, so that with HF_HUB_OFFLINE=1 Hub ids such as
# Qwen/Qwen3-8B resolve with no network access. A repository the Hub does not serve is cached from the bundled copy, and
# the build stops if any model still does not resolve offline.
RUN python tools/seed_model_cache.py /opt/vlsr/hf-cache

FROM build AS build-full
RUN pip install --build-constraint constraints-accelforge-build.txt ".[ui,mcp]"

# ---------------------------------------------------------------------------------------------------------------
# HotSpot 7.0 at the pinned commit with the repository's patches (third_party/hotspot/install.sh).
FROM ${BASE_IMAGE} AS hotspot-build
ARG HOTSPOT_ALLOW_UNPINNED=0
ENV HOTSPOT_ALLOW_UNPINNED=${HOTSPOT_ALLOW_UNPINNED}
COPY third_party/hotspot /src/third_party/hotspot
RUN /src/third_party/hotspot/install.sh /opt/hotspot && rm -rf /opt/hotspot/src

# ---------------------------------------------------------------------------------------------------------------
# Hosted workbench: no HotSpot (designs fall back to the power-density screen and say so), local preset saving
# disabled, Hub access off (the bundled catalog serves every listed model).
FROM base AS hosted
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin vlsr \
 && install -d -o vlsr -g vlsr /home/vlsr/.vlsr
COPY --from=build /opt/vlsr/venv /opt/vlsr/venv
COPY --from=build --chown=vlsr:vlsr /opt/vlsr/hf-cache /opt/vlsr/hf-cache
COPY --chmod=0755 deploy/docker-entrypoint.sh /usr/local/bin/vlsr-entrypoint
ENV PATH=/opt/vlsr/venv/bin:$PATH \
    VLSR_HOSTED=1 \
    HF_HUB_OFFLINE=1 \
    VLSR_HF_CACHE=/opt/vlsr/hf-cache \
    NUMBA_CACHE_DIR=/tmp/numba-cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOST=0.0.0.0 \
    PORT=8000
USER vlsr
WORKDIR /home/vlsr
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import json, os, sys, urllib.request; r = urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '8000')}/api/health\", timeout=4); sys.exit(0 if json.load(r).get('ok') else 1)"]
ENTRYPOINT ["tini", "--", "vlsr-entrypoint"]
CMD ["ui"]

# ---------------------------------------------------------------------------------------------------------------
# Full local install: the `hosted` runtime plus HotSpot for junction temperatures, the MCP server, Hub access,
# and local preset saving.
FROM base AS full
RUN apt-get update \
 && apt-get install -y --no-install-recommends libsuperlu6 libblas3 \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 --shell /usr/sbin/nologin vlsr \
 && install -d -o vlsr -g vlsr /home/vlsr/.vlsr
COPY --from=hotspot-build /opt/hotspot /opt/hotspot
RUN if ldd /opt/hotspot/bin/hotspot | grep -q "not found"; then ldd /opt/hotspot/bin/hotspot; exit 1; fi
COPY --from=build-full /opt/vlsr/venv /opt/vlsr/venv
COPY --from=build --chown=vlsr:vlsr /opt/vlsr/hf-cache /opt/vlsr/hf-cache
COPY --chmod=0755 deploy/docker-entrypoint.sh /usr/local/bin/vlsr-entrypoint
ENV PATH=/opt/vlsr/venv/bin:$PATH \
    VLSR_HOSTED=0 \
    VLSR_HOTSPOT=/opt/hotspot/bin/hotspot \
    VLSR_HF_CACHE=/opt/vlsr/hf-cache \
    NUMBA_CACHE_DIR=/tmp/numba-cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOST=0.0.0.0 \
    PORT=8000
USER vlsr
WORKDIR /home/vlsr
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import json, os, sys, urllib.request; r = urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '8000')}/api/health\", timeout=4); sys.exit(0 if json.load(r).get('ok') else 1)"]
ENTRYPOINT ["tini", "--", "vlsr-entrypoint"]
CMD ["ui"]
