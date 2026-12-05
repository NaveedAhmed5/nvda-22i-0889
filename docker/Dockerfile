# App image: FastAPI + replay agent. Also used by the mlflow and (dev-only) mock services.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    MODELS_DIR=/models \
    MODELS_PATH=/models

# make: `docker compose exec app make test|train`
RUN apt-get update \
    && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 10001 app \
    && mkdir -p /evidence /models /state /data /mlflow \
    && chown app:app /app /evidence /models /state /mlflow

COPY --chown=app:app . .
# Training snapshot data/train.csv is DVC-tracked (not in Git). Restore it from the
# committed DVC cache (dvc-storage/) and verify its md5, so no `dvc pull` at runtime.
# (tr strips CR: a Windows checkout of the .dvc file has CRLF line endings)
RUN md5=$(sed -n 's/.*md5: *//p' data/train.csv.dvc | tr -d '\r ') \
    && if [ ! -f data/train.csv ]; then \
         cp "dvc-storage/files/md5/$(echo "$md5" | cut -c1-2)/$(echo "$md5" | cut -c3-)" data/train.csv; \
       fi \
    && echo "$md5  data/train.csv" | md5sum -c - \
    && chown app:app data/train.csv
# Seed the models volume: an empty named volume is initialised from this directory.
COPY --chown=app:app models/ /models/

USER app
EXPOSE 8000
ENTRYPOINT ["/bin/sh", "/app/docker/entrypoint.sh"]
# "serve": train if no model exists, then uvicorn on ${PORT:-8000} (Railway injects PORT).
CMD ["serve"]
