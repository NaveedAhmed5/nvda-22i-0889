# Run from repo root. Works on Linux/CI and inside the app container.
PYTHON ?= python
# Make the src/ layout importable without requiring `pip install -e .`.
export PYTHONPATH := src

.PHONY: test train lint data data-pull

test:
	$(PYTHON) -m pytest -q

train:
	$(PYTHON) -m nvda.ml.train

lint:
	$(PYTHON) -m ruff check src tests

# Rebuild DVC snapshots v1/v2 + evidence/data_manifest.json from DATASET (raw CSV),
# then track and push them to the packaged local remote (dvc-storage/).
DATASET ?= data/nvda.csv
data:
	$(PYTHON) -m nvda.data.snapshots --source $(DATASET)
	$(PYTHON) -m dvc add data/snapshots/v1.csv data/snapshots/v2.csv
	$(PYTHON) -m dvc push

# Restore the versioned snapshots from dvc-storage/ (no raw CSV needed).
data-pull:
	$(PYTHON) -m dvc pull
