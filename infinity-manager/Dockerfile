# Pinned (tag + digest): a moving tag could change the Python, venv layout or packages
# under the entrypoint. Bump deliberately.
FROM michaelf34/infinity:0.0.80@sha256:65bb78e332654e02b35997d1a044dd11a164965228801e4ec6809693e23e9426

COPY manager.py /app/infinity_manager.py

# Run as an unprivileged user (UID 10001). /data is created here owned by it, so a
# fresh named volume inherits that owner; compose's volume-perms one-shot chowns
# volumes made by the older root images.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app && \
    mkdir -p /data/hf && chown app:app /data /data/hf
USER app

ENTRYPOINT ["/app/.venv/bin/python", "/app/infinity_manager.py"]
