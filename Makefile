# Pinned wheels (numpy 1.26.4, scipy 1.13.1, scikit-learn 1.5.2) exist for
# CPython 3.10-3.12, so pick the first interpreter in that range.
# Override with: make run PY=/path/to/python3.x   (or use `make docker-run`)
PY ?= $(shell for p in python3.10 python3.11 python3.12 python3 python; do \
	command -v $$p >/dev/null 2>&1 && \
	$$p -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' 2>/dev/null && \
	{ echo $$p; break; }; done)
VENV := .venv
VPY := $(VENV)/bin/python
export PYTHONPATH := src

.PHONY: run test bench simulate docker docker-run clean check-python

check-python:
	@test -n "$(PY)" || { echo "ERROR: need CPython 3.10-3.12 (found none). Use 'make docker-run' instead."; exit 1; }
	@echo "Using $(PY): $$($(PY) --version)"

$(VPY): requirements.lock
	@$(MAKE) --no-print-directory check-python
	$(PY) -m venv $(VENV)
	$(VPY) -m pip install --disable-pip-version-check --no-deps -r requirements.lock
	@touch $(VPY)

# One command: build pinned env + full end-to-end run on generated sample data (< 3 min)
run: $(VPY)
	$(VPY) -m voiceguard run

test: $(VPY)
	$(VPY) -m pytest

bench: $(VPY)
	$(VPY) -m voiceguard bench --calls 100000

# Simulated live feed (needs `make run` first for data + model)
simulate: $(VPY)
	$(VPY) -m voiceguard simulate

docker:
	docker build -t voiceguard .

docker-run: docker
	docker run --rm -v "$(CURDIR)/reports:/app/reports" voiceguard

clean:
	rm -rf $(VENV) data/generated data/bench artifacts reports
