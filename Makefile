.PHONY: seed train api test lint fmt precommit install

VENV=.venv
PY=python

install:
	python -m venv $(VENV) && . $(VENV)/bin/activate && pip install -e .[dev]

seed:
	$(PY) scripts/seed_data.py

train:
	$(PY) scripts/train_all.py

api:
	uvicorn app.api:app --reload --host 0.0.0.0 --port 8000

lint:
	ruff check .

fmt:
	ruff format .

precommit:
	pre-commit run --all-files

test:
	pytest -q
