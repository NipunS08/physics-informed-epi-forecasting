"""Synthetic data for the physics-baseline fitting tests: simulate a disease model with known
parameters, add seeded Poisson noise, and wrap the result in the standard panel format."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from epiforecast.config.loader import load_disease_config
from epiforecast.data.schema import coerce_observations
from epiforecast.fitting.config import FittingConfig, load_fitting_config
from epiforecast.fitting.problem import FitProblem


def problem_for(disease: str, cfg: FittingConfig | None = None) -> FitProblem:
    cfg = cfg or load_fitting_config()
    return FitProblem.from_configs(
        load_disease_config(disease), cfg.diseases[disease], cfg.defaults.solver
    )


def synthetic_panel(
    problem: FitProblem,
    truth: Mapping[str, float],
    *,
    n_weeks: int,
    location: str = "AAA",
    population: float = 5.0e7,
    offset_weeks: int = 0,
    noise_seed: int | None = 0,
    missing: tuple[int, ...] = (),
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (panel, noiseless predicted counts). Week 0 is data.start + offset_weeks."""
    values: dict[str, Any] = {**problem.spec.defaults(), **truth}
    pred, _ = problem.simulate(
        values, t0=7.0 * offset_weeks, n_weeks=n_weeks, population=population
    )
    obs = (
        np.random.default_rng(noise_seed).poisson(pred).astype(float)
        if noise_seed is not None
        else pred.copy()
    )
    start = pd.Timestamp(problem.disease.data.start) + pd.Timedelta(weeks=offset_weeks)
    weeks = pd.date_range(start, periods=n_weeks, freq="7D")
    flags = np.array(["ok"] * n_weeks, dtype=object)
    target = obs.copy()
    for i in missing:
        flags[i] = "missing"
        target[i] = np.nan
    df = pd.DataFrame(
        {
            "disease": problem.disease.disease,
            "location": location,
            "week_start": weeks,
            "iso_year": weeks.isocalendar().year.to_numpy(),
            "iso_week": weeks.isocalendar().week.to_numpy(),
            "target": target,
            "target_name": problem.disease.observation.target_name,
            "denominator": np.nan,
            "population": population,
            "quality_flag": flags,
            "source": "synthetic",
            "source_version": "test",
        }
    )
    return coerce_observations(df), pred
