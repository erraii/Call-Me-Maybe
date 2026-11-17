UV ?= uv
ARGS ?=

.PHONY: install run debug clean lint lint-strict test

install:
	$(UV) sync --locked

run:
	$(UV) run python -m src $(ARGS)

debug:
	$(UV) run python -m pdb -m src $(ARGS)

clean:
	find src experiments tests llm_sdk -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache

lint:
	$(UV) run --with flake8 flake8 .
	$(UV) run --with mypy mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	$(UV) run --with flake8 flake8 .
	$(UV) run --with mypy mypy . --strict

test:
	$(UV) run python -m unittest discover -s tests -v