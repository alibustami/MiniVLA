SHELL := /bin/bash
PYTHON ?= ~/isaacsim/python.sh

.ONE_SHELL:
.PHONY: quality quality-install
quality-install:
	$(PYTHON) -m pip install -r requirements.txt

quality:
	$(PYTHON) -m isort --check-only --diff .
	$(PYTHON) -m black --check .
	$(PYTHON) -m flake8 .
