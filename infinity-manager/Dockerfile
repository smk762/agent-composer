# Pinned (tag + digest): a moving tag could change the Python, venv layout or packages
# under the entrypoint. Bump deliberately.
FROM michaelf34/infinity:0.0.80@sha256:65bb78e332654e02b35997d1a044dd11a164965228801e4ec6809693e23e9426

# Every orjson release up to 3.13.0 has unpatched vulnerabilities
# (https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/).
# Infinity imports it through FastAPI's ORJSONResponse, so swap in Trail of Bits' patched
# fork; meteorjson-orjson redirects `import orjson` to it. Fails the build if it doesn't.
RUN /app/.venv/bin/pip uninstall -y orjson && \
    /app/.venv/bin/pip install --no-cache-dir --no-deps meteorjson==3.13.0 meteorjson-orjson==0.1.0 && \
    /app/.venv/bin/python -c "import orjson, meteorjson; assert orjson is meteorjson"

# The suite's admin bearer check. --no-deps keeps Infinity's own pydantic and starlette; the import proves they do.
# Keep the version the other services pin.
RUN /app/.venv/bin/pip install --no-cache-dir --no-deps argus-cortex==0.20.0 && \
    /app/.venv/bin/python -c "import argus_cortex.auth"

COPY manager.py /app/infinity_manager.py

# Run as an unprivileged user (UID 10001). /data is created here owned by it, so a
# fresh named volume inherits that owner; compose's volume-perms one-shot chowns
# volumes made by the older root images.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app && \
    mkdir -p /data/hf && chown app:app /data /data/hf
USER app

ENTRYPOINT ["/app/.venv/bin/python", "/app/infinity_manager.py"]
