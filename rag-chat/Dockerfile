FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_PORT=9150

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY alembic.ini /app/alembic.ini
COPY alembic /app/alembic
COPY app /app/app
COPY init.sh /app/init.sh
RUN chmod +x /app/init.sh

# Run as an unprivileged user (UID 10001). /data is created here owned by it, so a
# fresh named volume inherits that owner; compose's volume-perms one-shot chowns
# volumes made by the older root images.
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin app && \
    mkdir -p /data /data/media && chown app:app /data /data/media
USER app

CMD ["/app/init.sh"]
