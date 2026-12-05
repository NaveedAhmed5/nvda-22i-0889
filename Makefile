# Run from repo root. Works on Linux/CI and inside the app container.
PYTHON ?= python
# Make the src/ layout importable without requiring `pip install -e .`.
export PYTHONPATH := src

.PHONY: test train lint

test:
	$(PYTHON) -m pytest -q

train:
	$(PYTHON) -m nvda.ml.train

lint:
	$(PYTHON) -m ruff check src tests
