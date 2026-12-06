FROM michaelf34/infinity:latest

COPY manager.py /app/infinity_manager.py

# Run as an unprivileged user (UID 10001). /data is created here owned by it, so a
# fresh named volume inherits that owner; compose's volume-perms one-shot chowns
# volumes made by the older root images.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app && \
    mkdir -p /data/hf && chown app:app /data/hf
USER app

ENTRYPOINT ["/app/.venv/bin/python", "/app/infinity_manager.py"]
