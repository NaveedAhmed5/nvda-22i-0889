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

# Write data/train.csv for VERSION (v1 = NVDA minus last 250 rows, v2 = all NVDA rows)
# from DATASET, update evidence/data_manifest.json, then dvc add + push.
# Commit data/train.csv.dvc, data/.gitignore, dvc-storage/ and the manifest; tag data-$(VERSION).
DATASET ?= data/nvda.csv
VERSION ?= v2
data:
	$(PYTHON) -m nvda.data.snapshots --version $(VERSION) --source $(DATASET)
	$(PYTHON) -m dvc add data/train.csv
	$(PYTHON) -m dvc push

# Restore data/train.csv for the checked-out commit from the packaged cache (offline).
data-pull:
	$(PYTHON) -m dvc checkout
