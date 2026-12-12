.PHONY: install install-all install-baselines lint test test-network data data-offline coverage fit backtest baselines physics-informed
install:      ; uv sync --extra dev
install-all:  ; uv sync --extra dev --extra torch
install-baselines: ; uv sync --extra dev --extra torch --extra baselines
lint:         ; uv run ruff check . && uv run ruff format --check . && uv run mypy src
test:         ; uv run pytest
test-network: ; uv run pytest -m network
data:         ; uv run epiforecast build-data
data-offline: ; uv run epiforecast build-data --offline
coverage:     ; uv run epiforecast coverage --out reports/coverage.md
fit:          ; uv run epiforecast fit --workers 8
backtest:     ; uv run epiforecast backtest --workers 8
# Step 4: run only the new baselines and keep the saved naive / seasonal naive / physics rows.
# lightgbm wheels on macOS look for libomp in Homebrew paths; point the loader at the copy
# that ships with torch. `uv run` and the venv's `epiforecast` script (a /bin/sh trampoline when
# the path has spaces) drop DYLD_* variables, so call the venv's python directly.
BASELINES = lightgbm lstm patchtst chronos timesfm
TORCH_LIB = $(shell .venv/bin/python -c "import torch, pathlib; print(pathlib.Path(torch.__file__).parent / 'lib')" 2>/dev/null)
baselines:    ; DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.cli backtest --workers 8 --models $(BASELINES)
# Step 5: the neural ODE (main model) and the PINN reference, keeping every other saved row.
STEP5 = neural_ode pinn pinn_extrap
physics-informed: ; uv run epiforecast backtest --workers 8 --models $(STEP5)
