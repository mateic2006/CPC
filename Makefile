# DMPC-UAV project Makefile
# Uses uv for environment management.

PYTHON := python
UV := uv

.PHONY: help install test test-slow lint format typecheck \
        run-single run-centralized run-dmpc run-comparison \
        figures clean

help:
	@echo "Available targets:"
	@echo "  install         - create venv and install runtime + dev deps"
	@echo "  test            - run pytest (skips slow integration tests)"
	@echo "  test-slow       - run slow integration tests (centralized + dmpc e2e)"
	@echo "  lint            - run ruff check + mypy"
	@echo "  format          - run ruff format"
	@echo "  typecheck       - run mypy only"
	@echo "  run-single      - run single-agent script"
	@echo "  run-centralized - run centralized MPC script"
	@echo "  run-dmpc        - run distributed MPC script"
	@echo "  run-comparison  - run comparison script"
	@echo "  figures         - regenerate the report figures in outputs/figures/"
	@echo "  clean           - remove caches and build artifacts"

install:
	$(UV) sync --extra dev

test:
	$(UV) run pytest

test-slow:
	$(UV) run pytest -m slow

lint:
	$(UV) run ruff check src tests scripts
	$(UV) run mypy src scripts

format:
	$(UV) run ruff format src tests scripts
	$(UV) run ruff check --fix src tests scripts

typecheck:
	$(UV) run mypy src scripts

run-single:
	$(UV) run python scripts/run_single_agent.py

run-centralized:
	$(UV) run python scripts/run_centralized.py

run-dmpc:
	$(UV) run python scripts/run_dmpc.py

run-comparison:
	$(UV) run python scripts/run_comparison.py

figures:
	$(UV) run python scripts/figures/plot_tube_radius_profile.py
	$(UV) run python scripts/figures/plot_admm_convergence.py
	$(UV) run python scripts/figures/plot_solve_time_histograms.py
	$(UV) run python scripts/figures/plot_deviation_per_strangulation.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
