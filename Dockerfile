# syntax=docker/dockerfile:1
#
# trustyfile: one image for production (Railway) and for CI.
#
# Production and the test suite used to be prepared separately: Railpack built
# production from service variables, while CI installed its own packages on an
# Ubuntu runner. This file is now the only recipe for both: CI runs pytest in
# the `test` stage and boots the `runtime` stage. Railway builds the `runtime`
# stage, because it is the last one and Railway builds without --target
# (railway.json selects this Dockerfile).
#
# Stages:
#   caddy    official Caddy image, only used to copy its binary from
#   app      Python, system libraries, runtime dependencies, the site
#   test     app + test dependencies + tests/ (CI: docker build --target test)
#   runtime  app as it is, built by Railway (keep it LAST)

# Python image of production. CI also builds the image on the next Python with
# --build-arg PYTHON_IMAGE=python:3.14.x-slim-trixie. Not named PYTHON_VERSION:
# Railway passes any service variable whose name matches an ARG to the build,
# and that name is common enough to exist already.
ARG PYTHON_IMAGE=python:3.13.18-slim-trixie

# Caddy, one exact release. Its binary is static (no libc dependency), so it
# runs as is on Debian. To upgrade: change this tag.
FROM caddy:2.11.9-alpine AS caddy


FROM ${PYTHON_IMAGE} AS app

# PYTHONUNBUFFERED: logs reach Railway as they are written.
# PORT: Railway sets its own; the default is for `docker run` and CI.
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080

# System libraries the Python wrappers bind to:
#   tesseract-ocr(-fra)  pytesseract calls the `tesseract` binary: MRZ of
#                        scanned IDs (eng), their issuance date (fra), rows
#                        with a total or an IBAN on any document (fra)
#   libdmtx0t64          pylibdmtx loads libdmtx.so.0 (2D-Doc DataMatrix).
#                        Debian 13 name; Debian 12 called it libdmtx0b.
# Not installed, on purpose: libzbar0 (QR codes are read with
# cv2.QRCodeDetector, pyzbar is not a dependency), libgl1 (we ship
# opencv-python-headless, which does not link libGL), curl (nothing calls it).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        tesseract-ocr-fra \
        libdmtx0t64 \
    && rm -rf /var/lib/apt/lists/*

# At a fixed path that start.sh calls directly: no other caddy can shadow it.
COPY --from=caddy /usr/bin/caddy /usr/local/bin/caddy

WORKDIR /app

# Dependencies before the code: a code-only change reuses this layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Only what the site needs at run time. tests/, scripts/, docs/ stay out of
# the production image; samples/ (real documents) never even reaches the
# build context, see .dockerignore.
COPY Caddyfile start.sh ./
COPY src/ src/
COPY public/ public/

# The MCP server (mcp_server/), as the one-click bundle of Claude Desktop: a
# .mcpb file is a zip with a manifest.json at its root. Built here, so the
# download is always the code of this image.
COPY mcp_server/ mcp_server/
RUN cp public/static/logo.png mcp_server/ \
    && cd mcp_server \
    && python -m zipfile -c ../public/trustyfile.mcpb manifest.json trustyfile-mcp.mjs logo.png

# Compile the bytecode now rather than on the first request: the service
# sleeps when idle, so every wake-up is a cold start.
RUN python -m compileall -q src

EXPOSE 8080
CMD ["bash", "start.sh"]


FROM app AS test

# Node runs the browser-side checksum code of the IBAN/SIRET tool pages
# against the Python reference (tests/test_checksum_vectors.py); without it
# those tests skip. Test stage only: the site itself never runs JavaScript.
RUN apt-get update \
    && apt-get install -y --no-install-recommends nodejs \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt

# The whole build context (minus .dockerignore): tests import scripts/ and
# read files at the repository root.
COPY . .

# -rs: print why each skipped test was skipped. Some tests skip when a
# system library is missing, so a skip can hide a broken image.
# -n auto: one process per CPU; worksteal evens out the slow corpus documents.
CMD ["python", "-m", "pytest", "tests/", "-q", "-rs", "-n", "auto", "--dist", "worksteal"]


# What Railway builds and runs. Must stay the last stage.
FROM app AS runtime
