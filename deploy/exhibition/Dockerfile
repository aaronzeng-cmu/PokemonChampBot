FROM node:22.18.0-bookworm-slim AS node
FROM python:3.11-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY --from=node /usr/local/bin/node /usr/local/bin/node
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 libstdc++6 libgomp1 \
    && rm -rf /var/lib/apt/lists/* && node --version \
    && pip install --no-cache-dir numpy==2.4.6 \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.12.1 \
    && useradd --uid 10001 --create-home exhibition \
    && install -d -o exhibition -g exhibition /data

COPY config/ config/
COPY src/ src/
COPY scripts/ scripts/
COPY data/ data/
COPY vendor/ vendor/
COPY model/ model/
COPY web/ web/
COPY deploy/exhibition/backup_sqlite.py deploy/exhibition/smoke.py deploy/exhibition/
USER exhibition
EXPOSE 8787
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import json, urllib.request; assert json.load(urllib.request.urlopen('http://127.0.0.1:8787/api/health', timeout=3))['ok']"
CMD ["python", "scripts/run_exhibition_server.py", "--host", "0.0.0.0", "--port", "8787", "--db", "/data/exhibition.sqlite", "--checkpoint", "/app/model/final.pt", "--device", "cpu", "--trust-proxy"]
