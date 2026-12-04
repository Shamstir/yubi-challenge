.PHONY: run demo test test-deep bench bench-scale mutation docker-run

SEED ?= 42
SCENARIO ?= regime_switch
CLIENTS ?= 50
DAYS ?= 504
WORKERS ?= 4
FILE ?= src/pms/compliance/gate.py

run:
	OMP_NUM_THREADS=1 uv run --frozen pms --seed $(SEED) --scenario $(SCENARIO) --clients $(CLIENTS) --days $(DAYS) --workers $(WORKERS)

demo:
	OMP_NUM_THREADS=1 uv run --frozen pms --seed $(SEED) --scenario shock --clients $(CLIENTS) --days $(DAYS) --workers $(WORKERS)

test:
	OMP_NUM_THREADS=1 uv run --frozen pytest -v

test-deep:
	OMP_NUM_THREADS=1 PMS_HYP_MAX_EXAMPLES=2000 uv run --frozen pytest -v tests/test_property_state_machine.py

bench:
	OMP_NUM_THREADS=1 uv run --frozen python -m pms.bench

bench-scale:
	OMP_NUM_THREADS=1 uv run --frozen python -m pms.bench --scale

mutation:
	OMP_NUM_THREADS=1 uv run --frozen python scripts/mutation_check.py --files $(FILE)

docker-run:
	docker build -t pms-yubi:latest .
	docker run --rm pms-yubi:latest --seed $(SEED) --scenario $(SCENARIO) --clients $(CLIENTS) --days $(DAYS) --workers $(WORKERS)
