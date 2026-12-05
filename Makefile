PY ?= python3
VENV := .venv
VPY := $(VENV)/bin/python
export PYTHONPATH := src

.PHONY: run test bench docker docker-run clean

$(VPY): requirements.lock
	$(PY) -m venv $(VENV)
	$(VPY) -m pip install --no-deps -r requirements.lock
	@touch $(VPY)

# One command: build pinned env + full end-to-end run on generated sample data (< 3 min)
run: $(VPY)
	$(VPY) -m voiceguard run

test: $(VPY)
	$(VPY) -m pytest

bench: $(VPY)
	$(VPY) -m voiceguard bench --calls 100000

docker:
	docker build -t voiceguard .

docker-run: docker
	docker run --rm -v "$(CURDIR)/reports:/app/reports" voiceguard

clean:
	rm -rf $(VENV) data/generated data/bench artifacts reports
