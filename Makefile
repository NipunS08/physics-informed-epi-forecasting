.PHONY: install install-all install-baselines lint test test-network data data-offline coverage fit backtest baselines physics-informed step6-dev step6 beta-figure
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
# Step 6. Tuning runs see only origins before each disease's dev_end and write to their own
# folder; `step6` runs the Step 6 models on every origin and keeps every other saved row
# (ensembles are recomputed from the saved forecasts each time).
STEP6_DEV = naive neural_ode neural_ode_seed1 neural_ode_seed2 neural_ode_variant neural_ode_humidity neural_ode_embed neural_ode_local
step6-dev:    ; uv run epiforecast backtest --workers 8 --dev-only --no-figures --out reports/step6_dev --models $(STEP6_DEV) $(EXTRA)
STEP6 = neural_ode_variant neural_ode_humidity neural_ode_embed neural_ode_local neural_ode_tuned
step6:        ; uv run epiforecast backtest --workers 8 --models $(STEP6)
beta-figure:  ; uv run python -m epiforecast.physics_informed.beta_figure
