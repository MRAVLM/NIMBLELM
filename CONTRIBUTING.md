# Contributing

NimbleLM is a small-model ecosystem for low-resource hardware (Persian + English).

## Development setup

1. Install Python 3.12+ and uv.
2. `uv sync --dev`
3. Run tests: `PYTHONPATH=packages/llm-bench/src:packages/evals/src:services/gateway/src uv run pytest`
4. Lint: `uv run ruff check .`

## Pull requests

- Keep changes focused.
- Add tests for new behavior.
- Update docs when changing user-facing behavior.
