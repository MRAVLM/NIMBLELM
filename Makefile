PYTHON ?= python3
PYTHONPATH ?= packages/llm-bench/src:packages/evals/src:services/gateway/src

.PHONY: test lint gateway

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

gateway:
	cd services/gateway && uv run llm-gateway -c ../../configs/gateway.yaml
