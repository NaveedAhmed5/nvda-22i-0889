#!/bin/sh
# "serve" (default CMD): if MODELS_DIR holds no current model, train one, then start
# uvicorn on ${PORT:-8000} (Railway injects PORT; compose uses 8000).
# Other commands (mlflow, mock, make ...) run unchanged.
set -e
if [ "$1" = "serve" ]; then
    MODELS_DIR="${MODELS_DIR:-/models}"
    mkdir -p "$MODELS_DIR"
    if [ ! -f "$MODELS_DIR/current.json" ]; then
        data="${DATASET_PATH:-/data/nvda.csv}"
        [ -f "$data" ] || data=/app/data/train.csv   # snapshot baked into the image
        echo "entrypoint: no model in $MODELS_DIR; training from $data"
        python -m nvda.ml.train --data "$data" --models-dir "$MODELS_DIR" \
            || echo "entrypoint: training failed; /ready stays 503 until a model exists"
    fi
    exec uvicorn nvda.api.app:create_app --factory --host 0.0.0.0 --port "${PORT:-8000}"
fi
exec "$@"
