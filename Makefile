.PHONY: run test test-deep bench docker-run

SEED ?= 42
SCENARIO ?= regime_switch
CLIENTS ?= 50
DAYS ?= 504
WORKERS ?= 4

run:
	OMP_NUM_THREADS=1 uv run --frozen pms --seed $(SEED) --scenario $(SCENARIO) --clients $(CLIENTS) --days $(DAYS) --workers $(WORKERS)

test:
	OMP_NUM_THREADS=1 uv run --frozen pytest -v

test-deep:
	OMP_NUM_THREADS=1 PMS_HYP_MAX_EXAMPLES=2000 uv run --frozen pytest -v tests/test_property_state_machine.py

bench:
	OMP_NUM_THREADS=1 uv run --frozen python -m pms.bench

docker-run:
	docker build -t pms-yubi:latest .
	docker run --rm pms-yubi:latest --seed $(SEED) --scenario $(SCENARIO) --clients $(CLIENTS) --days $(DAYS) --workers $(WORKERS)
