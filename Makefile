UV ?= uv
ARGS ?=
TEST_DIR ?=

.PHONY: install run debug clean lint lint-strict test

install:
	$(UV) sync --locked

run:
	$(UV) run python -m src $(ARGS)

debug:
	$(UV) run python -m pdb -m src $(ARGS)

clean:
	find src llm_sdk -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache

lint:
	$(UV) run --with flake8 flake8 .
	$(UV) run --with mypy mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	$(UV) run --with flake8 flake8 .
	$(UV) run --with mypy mypy . --strict

# Optional local tests are kept outside the submitted repository.
test:
	@test -n "$(TEST_DIR)" || { echo 'Usage: make test TEST_DIR="/absolute/path/to/local_checks/tests"'; exit 1; }
	@test -f "$(TEST_DIR)/test_constraints.py" || { echo 'External tests not found'; exit 1; }
	$(UV) run python -m unittest discover -s "$(TEST_DIR)" -v
