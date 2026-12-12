"""Step 3 evaluation: leakage-free rolling-origin backtest of point forecasts, with MAE,
MASE, interval coverage, and results by disease, horizon and wave phase."""

from epiforecast.evaluation.backtest import (
    BacktestJob,
    LeakageError,
    forecast_origin,
    plan_jobs,
    run_backtest,
)
from epiforecast.evaluation.config import BacktestConfig, load_backtest_config
from epiforecast.evaluation.intervals import add_intervals
from epiforecast.evaluation.metrics import common_set, mase_scales, score, summarize
from epiforecast.evaluation.phases import label_panel, label_series
from epiforecast.evaluation.report import evaluate, write_report

__all__ = [
    "BacktestConfig",
    "BacktestJob",
    "LeakageError",
    "add_intervals",
    "common_set",
    "evaluate",
    "forecast_origin",
    "label_panel",
    "label_series",
    "load_backtest_config",
    "mase_scales",
    "plan_jobs",
    "run_backtest",
    "score",
    "summarize",
    "write_report",
]
