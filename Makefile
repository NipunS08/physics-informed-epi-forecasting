.PHONY: gen-dev gen-test gen-results lockdown realtime-beta early-warning lag lag-main lag-xd lag-all rigour step7-dev-clean install install-all install-baselines lint test test-network data data-offline coverage fit backtest baselines physics-informed step6-dev step6 beta-figure step7-dev step7 step7-results step8 step8-beta step8-results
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
# Rigour fixes (docs/decisions.md "Rigour fixes"). step7-dev-clean: the Step 7 dev choices
# re-made from a dev run that reads no disease's weeks after its own dev_end. lag: the headline
# models at a simulated reporting lag of LAG weeks, test origins only, with the full run's
# training origins; resumable through a job cache. rigour: reports/rigour/RESULTS.md.
STEP7_DEV_CLEAN = naive xd_single xd_lodo xd_single_weather xd_lodo_weather xd_single_c26 xd_lodo_c26 $(STEP7_DEV_FEW)
step7-dev-clean: ; caffeinate -i uv run epiforecast backtest --workers 8 --dev-only --no-figures --out reports/step7_dev_clean --models $(STEP7_DEV_CLEAN)
LAG ?= 1
LAG_MAIN = naive lightgbm chronos timesfm neural_ode
# Step 8 physics-off seeds: 5 at lag 1 (as Step 8), 3 at lag 2 (seeds 0-2 also rebuild the
# 3-seed tuned model); Step 7: the transfer comparison physics vs no physics on unseen diseases
LAG_SEEDS ?= $(if $(filter 1,$(LAG)),0 1 2 3 4,0 1 2)
LAG_AB = $(foreach k,$(LAG_SEEDS),neural_ode_ab_full_s$(k) neural_ode_ab_direct_s$(k))
LAG_XD = naive xd_lodo xd_lodo_direct
LAG_RUN = caffeinate -i env DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.cli backtest --workers 8 --no-figures --test-only --reporting-lag $(LAG) --job-cache data/cache/lag_jobs
lag-main:     ; $(LAG_RUN) --out reports/lag/lag$(LAG) --models $(LAG_MAIN) $(LAG_AB)
lag-xd:       ; $(LAG_RUN) --out reports/lag/lag$(LAG)_step7 --models $(LAG_XD)
lag:          ; $(MAKE) lag-main && $(MAKE) lag-xd
# every lag run in order (Steps 6 and 8 first, then Step 7); ~17 h on 8 workers, resumable
lag-all:      ; $(MAKE) lag-main LAG=1 && $(MAKE) lag-main LAG=2 && $(MAKE) lag-xd LAG=1 && $(MAKE) lag-xd LAG=2 && $(MAKE) rigour
rigour:       ; uv run python -m epiforecast.evaluation.rigour
# Rigour item 3: real-time beta(t) from the backtest's own per-block nets (3 seeds), then the
# early-warning tables (reports/early_warning/RESULTS.md)
realtime-beta: ; caffeinate -i uv run python -m epiforecast.physics_informed.realtime_beta --workers $(or $(WORKERS),8)
early-warning: ; uv run python -m epiforecast.evaluation.early_warning
# Rigour item 5: lockdown confounding (lagged policy, event study, IV-style, learned effect)
lockdown:     ; env DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.evaluation.lockdown
# Rigour item 4: generation-time-aware transfer. Dev run of both sources (choose), then the
# test run of the chosen source GT (model or literature) only, zero-shot and few-shot
GT ?= model
GEN_RUN = caffeinate -i env DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.cli backtest --workers 8 --no-figures --job-cache data/cache/gen_jobs
gen-dev:      ; $(GEN_RUN) --dev-only --out reports/generation_dev --models naive xd_single xd_lodo xd_lodo_direct xd_single_gtm xd_lodo_gtm xd_single_gtl xd_lodo_gtl
gen-test:     ; $(GEN_RUN) --test-only --out reports/generation --models naive xd_single xd_lodo xd_lodo_direct xd_single_gt$(if $(filter model,$(GT)),m,l) xd_lodo_gt$(if $(filter model,$(GT)),m,l) xd_few8_zero xd_few26_zero xd_few8_zero_gt$(if $(filter model,$(GT)),m,l) xd_few26_zero_gt$(if $(filter model,$(GT)),m,l)
gen-results:  ; env DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.evaluation.generation_results
