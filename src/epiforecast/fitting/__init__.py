"""Step 2 physics baselines: fit each disease's compartment model to weekly data with
scipy's solve_ivp + least_squares, through a reporting-rate observation model."""

from epiforecast.fitting.config import FittingConfig, load_fitting_config
from epiforecast.fitting.fit import (
    FitResult,
    WindowData,
    expand_windows,
    fit_window,
    forecast,
    window_data,
)
from epiforecast.fitting.loss import LOSSES, get_loss
from epiforecast.fitting.problem import FitProblem, InitialStateSpec, SolverError

__all__ = [
    "LOSSES",
    "FitProblem",
    "FitResult",
    "FittingConfig",
    "InitialStateSpec",
    "SolverError",
    "WindowData",
    "expand_windows",
    "fit_window",
    "forecast",
    "get_loss",
    "load_fitting_config",
    "window_data",
]
