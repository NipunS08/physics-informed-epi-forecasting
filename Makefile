.PHONY: demo paper-figures paper gen-dev gen-test gen-results lockdown realtime-beta early-warning lag lag-main lag-xd lag-all rigour cross-disease-dev-clean install install-all install-baselines lint test test-network data data-offline coverage fit backtest baselines physics-informed tune-dev tune beta-figure cross-disease-dev cross-disease cross-disease-results ablations ablation-beta ablation-results
install:      ; uv sync --extra dev
install-all:  ; uv sync --extra dev --extra torch
install-baselines: ; uv sync --extra dev --extra torch --extra baselines
lint:         ; uv run ruff check . && uv run ruff format --check . && uv run mypy src
test:         ; uv run pytest
test-network: ; uv run pytest -m network
# Streamlit demo from the committed reports (no training): disease, country, forecast, beta(t)
demo:         ; uv run --extra demo streamlit run app/streamlit_app.py
# Paper (docs/paper): figures from the committed reports; the PDF needs a TeX install (CI builds it)
paper-figures: ; uv run python -m epiforecast.evaluation.paper_figures
paper:        ; cd docs/paper && latexmk -pdf -interaction=nonstopmode main.tex && cp main.pdf "../../Does Epidemic Physics Help a Neural Forecaster.pdf"
data:         ; uv run epiforecast build-data
data-offline: ; uv run epiforecast build-data --offline
coverage:     ; uv run epiforecast coverage --out reports/coverage.md
fit:          ; uv run epiforecast fit --workers 8
backtest:     ; uv run epiforecast backtest --workers 8
# Learned baselines: run only these models and keep the saved naive / seasonal naive / physics rows.
# lightgbm wheels on macOS look for libomp in Homebrew paths; point the loader at the copy
# that ships with torch. `uv run` and the venv's `epiforecast` script (a /bin/sh trampoline when
# the path has spaces) drop DYLD_* variables, so call the venv's python directly.
BASELINES = lightgbm lstm patchtst chronos timesfm
TORCH_LIB = $(shell .venv/bin/python -c "import torch, pathlib; print(pathlib.Path(torch.__file__).parent / 'lib')" 2>/dev/null)
baselines:    ; DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.cli backtest --workers 8 --models $(BASELINES)
# Physics-informed models: the neural ODE (main model) and the PINN reference, keeping every other saved row.
NODE_MODELS = neural_ode pinn pinn_extrap
physics-informed: ; uv run epiforecast backtest --workers 8 --models $(NODE_MODELS)
# Neural ODE tuning. Tuning runs see only origins before each disease's dev_end and write to their own
# folder; `tune` runs the tuning variants on every origin and keeps every other saved row
# (ensembles are recomputed from the saved forecasts each time).
TUNE_DEV_MODELS = naive neural_ode neural_ode_seed1 neural_ode_seed2 neural_ode_variant neural_ode_humidity neural_ode_embed neural_ode_local
tune-dev:     ; uv run epiforecast backtest --workers 8 --dev-only --no-figures --out reports/tuning_dev --models $(TUNE_DEV_MODELS) $(EXTRA)
TUNE_MODELS = neural_ode_variant neural_ode_humidity neural_ode_embed neural_ode_local neural_ode_tuned
tune:         ; uv run epiforecast backtest --workers 8 --models $(TUNE_MODELS)
beta-figure:  ; uv run python -m epiforecast.physics_informed.beta_figure
# Cross-disease transfer: models into their own folders (own common sets; the main backtest is
# untouched).
# Pretrained nets are cached in data/cache/cross_disease, so the leave-one-out run comes first and the
# few-shot models reuse its nets. `cross-disease-results` writes reports/cross_disease/RESULTS.md.
XD_MODELS = naive xd_single xd_lodo xd_joint xd_single_direct xd_lodo_direct
XD_FEW = xd_few8_zero xd_few8_tune xd_few8_scratch xd_few8_chronos xd_few26_zero xd_few26_tune xd_few26_scratch xd_few26_chronos
XD_DEV_FEW = xd_cv8_zero xd_cv8_t30 xd_cv8_t100 xd_cv8_t300 xd_cv8_scratch
cross-disease-dev: ; uv run epiforecast backtest --workers 8 --dev-only --no-figures --out reports/cross_disease_dev --models $(XD_MODELS) $(EXTRA)
cross-disease: ; uv run epiforecast backtest --workers 8 --no-figures --out reports/cross_disease --models $(XD_MODELS) && uv run epiforecast backtest --workers 8 --no-figures --out reports/cross_disease --diseases dengue --models $(XD_FEW) && $(MAKE) cross-disease-results
cross-disease-results: ; uv run python -m epiforecast.evaluation.cross_disease_results
# Ablations: every ablation's single-seed models into reports/ablations (own common sets).
# Each trained job is saved to data/cache/ablation_jobs as it finishes, so rerunning `make ablations`
# after a stop or a sleep resumes (delete the cache after changing model code).
ablations:    ; caffeinate -i uv run epiforecast backtest --workers 8 --no-figures --out reports/ablations --job-cache data/cache/ablation_jobs --models naive --ablations && $(MAKE) ablation-results
ablation-beta: ; caffeinate -i uv run python -m epiforecast.physics_informed.ablation_beta --workers 8
ablation-results: ; uv run python -m epiforecast.evaluation.ablation_results
# Rigour fixes (docs/decisions.md "Rigour fixes"). cross-disease-dev-clean: the cross-disease dev choices
# re-made from a dev run that reads no disease's weeks after its own dev_end. lag: the headline
# models at a simulated reporting lag of LAG weeks, test origins only, with the full run's
# training origins; resumable through a job cache. rigour: reports/rigour/RESULTS.md.
XD_DEV_CLEAN = naive xd_single xd_lodo xd_single_weather xd_lodo_weather xd_single_c26 xd_lodo_c26 $(XD_DEV_FEW)
cross-disease-dev-clean: ; caffeinate -i uv run epiforecast backtest --workers 8 --dev-only --no-figures --out reports/cross_disease_dev_clean --models $(XD_DEV_CLEAN)
LAG ?= 1
LAG_MAIN = naive lightgbm chronos timesfm neural_ode
# Ablation physics-off seeds: 5 at lag 1 (as in the ablations), 3 at lag 2 (seeds 0-2 also rebuild the
# 3-seed tuned model); cross-disease: the transfer comparison physics vs no physics on unseen diseases
LAG_SEEDS ?= $(if $(filter 1,$(LAG)),0 1 2 3 4,0 1 2)
LAG_AB = $(foreach k,$(LAG_SEEDS),neural_ode_ab_full_s$(k) neural_ode_ab_direct_s$(k))
LAG_XD = naive xd_lodo xd_lodo_direct
LAG_RUN = caffeinate -i env DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.cli backtest --workers 8 --no-figures --test-only --reporting-lag $(LAG) --job-cache data/cache/lag_jobs
lag-main:     ; $(LAG_RUN) --out reports/lag/lag$(LAG) --models $(LAG_MAIN) $(LAG_AB)
lag-xd:       ; $(LAG_RUN) --out reports/lag/lag$(LAG)_cross_disease --models $(LAG_XD)
lag:          ; $(MAKE) lag-main && $(MAKE) lag-xd
# every lag run in order (tuned model and ablations first, then cross-disease); ~17 h on 8 workers, resumable
lag-all:      ; $(MAKE) lag-main LAG=1 && $(MAKE) lag-main LAG=2 && $(MAKE) lag-xd LAG=1 && $(MAKE) lag-xd LAG=2 && $(MAKE) rigour
rigour:       ; uv run python -m epiforecast.evaluation.rigour
# Early warning: real-time beta(t) from the backtest's own per-block nets (3 seeds), then the
# early-warning tables (reports/early_warning/RESULTS.md)
realtime-beta: ; caffeinate -i uv run python -m epiforecast.physics_informed.realtime_beta --workers $(or $(WORKERS),8)
early-warning: ; uv run python -m epiforecast.evaluation.early_warning
# Lockdown confounding (lagged policy, event study, IV-style, learned effect)
lockdown:     ; env DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.evaluation.lockdown
# Generation-time-aware transfer. Dev run of both sources (choose), then the
# test run of the chosen source GT (model or literature) only, zero-shot and few-shot
GT ?= model
GEN_RUN = caffeinate -i env DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.cli backtest --workers 8 --no-figures --job-cache data/cache/gen_jobs
gen-dev:      ; $(GEN_RUN) --dev-only --out reports/generation_dev --models naive xd_single xd_lodo xd_lodo_direct xd_single_gtm xd_lodo_gtm xd_single_gtl xd_lodo_gtl
gen-test:     ; $(GEN_RUN) --test-only --out reports/generation --models naive xd_single xd_lodo xd_lodo_direct xd_single_gt$(if $(filter model,$(GT)),m,l) xd_lodo_gt$(if $(filter model,$(GT)),m,l) xd_few8_zero xd_few26_zero xd_few8_zero_gt$(if $(filter model,$(GT)),m,l) xd_few26_zero_gt$(if $(filter model,$(GT)),m,l)
gen-results:  ; env DYLD_FALLBACK_LIBRARY_PATH="$(TORCH_LIB)" .venv/bin/python -m epiforecast.evaluation.generation_results
