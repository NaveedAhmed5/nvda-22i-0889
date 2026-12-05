"""Export MLflow runs of the training experiment to evidence/mlflow_runs.json.

    python -m nvda.ml.mlflow_export
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from nvda.ml.train import EXPERIMENT


def main() -> int:
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        print(f"no experiment {EXPERIMENT!r} at {uri}", file=sys.stderr)
        return 1
    runs = client.search_runs([exp.experiment_id], order_by=["attributes.start_time ASC"])
    out = {
        "tracking_uri": uri,
        "experiment": {"name": exp.name, "id": exp.experiment_id},
        "runs": [
            {
                "run_id": r.info.run_id,
                "run_name": r.info.run_name,
                "status": r.info.status,
                "start_time_ms": r.info.start_time,
                "end_time_ms": r.info.end_time,
                "params": dict(sorted(r.data.params.items())),
                "metrics": dict(sorted(r.data.metrics.items())),
                "tags": {k: v for k, v in sorted(r.data.tags.items())
                         if not k.startswith("mlflow.")},
                "artifacts": [a.path for a in client.list_artifacts(r.info.run_id)]
                + [f"model/{a.path.split('/')[-1]}"
                   for a in client.list_artifacts(r.info.run_id, "model")],
            }
            for r in runs
        ],
    }
    path = Path("evidence/mlflow_runs.json")
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"exported {len(out['runs'])} runs -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
