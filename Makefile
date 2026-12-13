.PHONY: install install-all install-baselines lint test test-network data data-offline coverage fit backtest baselines physics-informed step6-dev step6 beta-figure step7-dev step7 step7-results step8 step8-beta step8-results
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
# Step 7: cross-disease models into their own folders (own common sets; Step 3-6 untouched).
# Pretrained nets are cached in data/cache/step7, so the leave-one-out run comes first and the
# few-shot models reuse its nets. `step7-results` writes reports/step7/RESULTS.md.
STEP7 = naive xd_single xd_lodo xd_joint xd_single_direct xd_lodo_direct
STEP7_FEW = xd_few8_zero xd_few8_tune xd_few8_scratch xd_few8_chronos xd_few26_zero xd_few26_tune xd_few26_scratch xd_few26_chronos
STEP7_DEV_FEW = xd_cv8_zero xd_cv8_t30 xd_cv8_t100 xd_cv8_t300 xd_cv8_scratch
step7-dev:    ; uv run epiforecast backtest --workers 8 --dev-only --no-figures --out reports/step7_dev --models $(STEP7) $(EXTRA)
step7:        ; uv run epiforecast backtest --workers 8 --no-figures --out reports/step7 --models $(STEP7) && uv run epiforecast backtest --workers 8 --no-figures --out reports/step7 --diseases dengue --models $(STEP7_FEW) && $(MAKE) step7-results
step7-results: ; uv run python -m epiforecast.evaluation.step7
# Step 8 ablations: every ablation's single-seed models into reports/step8 (own common sets).
# Each trained job is saved to data/cache/step8_jobs as it finishes, so rerunning `make step8`
# after a stop or a sleep resumes (delete the cache after changing model code).
step8:        ; caffeinate -i uv run epiforecast backtest --workers 8 --no-figures --out reports/step8 --job-cache data/cache/step8_jobs --models naive --ablations && $(MAKE) step8-results
step8-beta:   ; caffeinate -i uv run python -m epiforecast.physics_informed.step8_beta --workers 8
step8-results: ; uv run python -m epiforecast.evaluation.step8
