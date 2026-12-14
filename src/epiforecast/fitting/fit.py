"""Fit a disease model to one location's weekly series with solve_ivp + least_squares.

``fit_window`` is causal: it reads only the weeks inside the window it is given. A window's
data comes from ``window_data``, which slices the panel by ``week_start``; the backtest's rolling
backtest calls the same function on ``filter_as_of`` output.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import least_squares
from scipy.stats import qmc

from epiforecast.fitting.config import FitDefaults, FixedWindow, RollingWindows
from epiforecast.fitting.loss import get_loss
from epiforecast.fitting.problem import SEED_PREFIX, FitProblem, SolverError

FloatArray = NDArray[np.float64]
_WEEK = pd.Timedelta(days=7)
_FAIL_RESIDUAL = 1e4  # residual given to every week when the solver fails


@dataclass(frozen=True)
class WindowData:
    """One location's weekly series inside a fit window (gap-free weekly index)."""

    location: str
    name: str
    week_start: pd.DatetimeIndex
    observed: FloatArray  # NaN where not usable
    population: float
    t0: float  # days since disease data.start

    @property
    def n_weeks(self) -> int:
        return len(self.week_start)

    @property
    def mask(self) -> NDArray[np.bool_]:
        out: NDArray[np.bool_] = np.isfinite(self.observed)
        return out

    @property
    def n_ok(self) -> int:
        return int(self.mask.sum())


def window_data(
    panel: pd.DataFrame,
    problem: FitProblem,
    location: str,
    start: date | pd.Timestamp,
    end: date | pd.Timestamp,
    *,
    name: str = "",
) -> WindowData:
    """Slice `panel` (standard observation format) to one disease/location and the weeks
    start..end (inclusive). Weeks without an ``ok`` row become NaN. The input is not modified."""
    disease = problem.disease.disease
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    origin = pd.Timestamp(problem.disease.data.start)
    if (start_ts - origin).days % 7 != 0:
        raise ValueError(
            f"window start {start_ts.date()} is not a whole number of weeks "
            f"after data.start {origin.date()}"
        )
    rows = panel[
        (panel["disease"] == disease)
        & (panel["location"] == location)
        & (panel["week_start"] >= start_ts)
        & (panel["week_start"] <= end_ts)
    ]
    if rows.empty:
        raise ValueError(f"no {disease} rows for {location} in {start_ts.date()}..{end_ts.date()}")
    weeks = pd.date_range(start_ts, end_ts, freq="7D")
    ok = rows[rows["quality_flag"] == "ok"].set_index("week_start")["target"]
    observed = ok.reindex(weeks).to_numpy(dtype=np.float64)
    pops = rows["population"].dropna().unique()
    if len(pops) != 1:
        raise ValueError(f"expected one population for {location}, got {pops}")
    return WindowData(
        location=location,
        name=name,
        week_start=weeks,
        observed=observed,
        population=float(pops[0]),
        t0=float((start_ts - origin).days),
    )


def expand_windows(
    fixed: Iterable[FixedWindow], rolling: RollingWindows | None
) -> list[FixedWindow]:
    """Every fixed window, then every rolling window (named ``r<start date>``)."""
    out = list(fixed)
    if rolling is not None:
        start = pd.Timestamp(rolling.start)
        last = pd.Timestamp(rolling.end)
        while start + (rolling.weeks - 1) * _WEEK <= last:
            end = start + (rolling.weeks - 1) * _WEEK
            out.append(
                FixedWindow(name=f"r{start.date().isoformat()}", start=start.date(), end=end.date())
            )
            start += rolling.step * _WEEK
    return out


@dataclass
class FitResult:
    disease: str
    location: str
    window: str
    start: date
    end: date
    loss: str
    params: dict[str, float]  # all parameters (model + y0_*), natural scale
    free: tuple[str, ...]
    std_err: dict[str, float]  # approximate, natural scale, free parameters only
    cost: float
    success: bool
    message: str
    n_ok: int
    nfev: int
    n_starts: int
    start_costs: list[float]
    t0: float
    population: float
    fitted: pd.DataFrame  # week_start, observed, predicted
    metrics: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """JSON-friendly summary without the fitted series."""
        return {
            "disease": self.disease,
            "location": self.location,
            "window": self.window,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "loss": self.loss,
            "params": self.params,
            "free": list(self.free),
            "std_err": self.std_err,
            "cost": self.cost,
            "success": self.success,
            "message": self.message,
            "n_ok": self.n_ok,
            "nfev": self.nfev,
            "n_starts": self.n_starts,
            "start_costs": self.start_costs,
            "metrics": self.metrics,
        }


def fit_metrics(observed: FloatArray, predicted: FloatArray) -> dict[str, float]:
    """MAE, RMSE, relative MAE (MAE / mean observed) and R² of log1p counts, on finite weeks."""
    m = np.isfinite(observed)
    o, p = observed[m], predicted[m]
    if o.size == 0:
        return {}
    mae = float(np.mean(np.abs(p - o)))
    rmse = float(np.sqrt(np.mean((p - o) ** 2)))
    lo, lp = np.log1p(o), np.log1p(np.clip(p, 0, None))
    ss_tot = float(np.sum((lo - lo.mean()) ** 2))
    r2 = 1.0 - float(np.sum((lp - lo) ** 2)) / ss_tot if ss_tot > 0 else math.nan
    mean_o = float(o.mean())
    return {
        "mae": mae,
        "rmse": rmse,
        "rel_mae": mae / mean_o if mean_o > 0 else math.nan,
        "r2_log": r2,
    }


class _Objective:
    def __init__(self, problem: FitProblem, data: WindowData, loss: str) -> None:
        self.problem, self.data = problem, data
        self.res = get_loss(loss)
        self.mask = data.mask
        self.obs = data.observed[self.mask]

    def predict(self, values: Mapping[str, float]) -> FloatArray:
        pred, _ = self.problem.simulate(
            values, t0=self.data.t0, n_weeks=self.data.n_weeks, population=self.data.population
        )
        return pred

    def __call__(self, theta: FloatArray) -> FloatArray:
        values = self.problem.spec.unpack(theta)
        try:
            pred = self.predict(values)
        except (SolverError, ValueError):
            return np.full(self.obs.shape, _FAIL_RESIDUAL)
        r = self.res(pred[self.mask], self.obs)
        if not np.all(np.isfinite(r)):
            return np.full(self.obs.shape, _FAIL_RESIDUAL)
        return r

    def cost(self, theta: FloatArray) -> float:
        r = self(theta)
        return 0.5 * float(r @ r)


def _interior(x: FloatArray, lo: FloatArray, hi: FloatArray) -> FloatArray:
    span = hi - lo
    out: FloatArray = np.clip(x, lo + 1e-6 * span, hi - 1e-6 * span)
    return out


def _grid_starts(
    obj: _Objective,
    theta: FloatArray,
    lo: FloatArray,
    hi: FloatArray,
    grid: Mapping[str, int],
) -> FloatArray:
    """Choose starting values coordinate by coordinate on a grid, by the loss, other
    parameters held at `theta`: first the `grid` parameters (n points each, linear in
    optimizer space), then every ``data_scaled`` seed (15 points)."""
    spec = obj.problem.spec
    free = list(spec.free_names)
    plan = [(name, n) for name, n in grid.items() if name in free]
    for name, seed in obj.problem.initial.seeds.items():
        if seed.data_scaled and SEED_PREFIX + name in free:
            plan.append((SEED_PREFIX + name, 15))
    theta = theta.copy()
    for name, n in plan:
        j = free.index(name)
        points = np.linspace(lo[j], hi[j], n)
        costs = []
        for g in points:
            trial = theta.copy()
            trial[j] = g
            costs.append(obj.cost(trial))
        theta[j] = points[int(np.argmin(costs))]
    return theta


def _std_err(
    problem: FitProblem, jac: FloatArray, theta: FloatArray, cost: float
) -> dict[str, float]:
    n, p = jac.shape
    if n <= p:
        return {}
    s2 = 2.0 * cost / (n - p)
    try:
        cov = np.linalg.pinv(jac.T @ jac) * s2
    except np.linalg.LinAlgError:  # pragma: no cover - pinv rarely fails
        return {}
    se_opt = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    spec = problem.spec
    log = spec.log_mask[spec.free_mask]
    out = {}
    for name, x, se, is_log in zip(spec.free_names, theta, se_opt, log, strict=True):
        out[name] = float(math.exp(x) * se) if is_log else float(se)  # delta method
    return out


def fit_window(
    problem: FitProblem,
    data: WindowData,
    settings: FitDefaults | None = None,
    *,
    loss: str | None = None,
    n_starts: int | None = None,
    start_grid: Mapping[str, int] | None = None,
) -> FitResult:
    """Multi-start bounded least squares. Start 0 is the config init values; the other
    starts are a Latin hypercube over the bounds (optimizer space) seeded by
    ``settings.seed``. Every start first places the `start_grid` parameters and the
    ``data_scaled`` seeds by grid search (``_grid_starts``). Returns the lowest-cost fit."""
    settings = settings or FitDefaults()
    loss = loss or settings.loss
    n_starts = n_starts or settings.n_starts
    if data.n_ok < settings.min_ok_weeks:
        raise ValueError(
            f"{data.location} {data.name}: {data.n_ok} usable weeks < min_ok_weeks "
            f"({settings.min_ok_weeks})"
        )
    unknown = sorted(set(start_grid or {}) - set(problem.spec.names))
    if unknown:
        raise KeyError(f"start_grid: unknown parameters {unknown}")
    nonzero = int(np.sum(data.observed[data.mask] > 0))
    if nonzero < settings.min_nonzero_weeks:
        raise ValueError(
            f"{data.location} {data.name}: {nonzero} weeks with cases < min_nonzero_weeks "
            f"({settings.min_nonzero_weeks}); reporting has likely stopped"
        )
    obj = _Objective(problem, data, loss)
    spec = problem.spec
    lo, hi = spec.bounds()
    starts = (
        qmc.scale(qmc.LatinHypercube(d=len(lo), seed=settings.seed).random(n_starts - 1), lo, hi)
        if n_starts > 1
        else np.empty((0, len(lo)))
    )
    best = None
    start_costs: list[float] = []
    nfev = 0
    for k in range(n_starts):
        x0 = spec.pack() if k == 0 else starts[k - 1]
        x0 = _interior(_grid_starts(obj, _interior(x0, lo, hi), lo, hi, start_grid or {}), lo, hi)
        sol = least_squares(
            obj, x0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=settings.max_nfev
        )
        nfev += int(sol.nfev)
        start_costs.append(float(sol.cost))
        if best is None or sol.cost < best.cost:
            best = sol
    assert best is not None
    values = spec.unpack(best.x)
    pred = obj.predict(values)
    fitted = pd.DataFrame(
        {"week_start": data.week_start, "observed": data.observed, "predicted": pred}
    )
    return FitResult(
        disease=problem.disease.disease,
        location=data.location,
        window=data.name,
        start=data.week_start[0].date(),
        end=data.week_start[-1].date(),
        loss=loss,
        params=values,
        free=spec.free_names,
        std_err=_std_err(problem, best.jac, best.x, float(best.cost)),
        cost=float(best.cost),
        success=bool(best.success),
        message=str(best.message),
        n_ok=data.n_ok,
        nfev=nfev,
        n_starts=n_starts,
        start_costs=start_costs,
        t0=data.t0,
        population=data.population,
        fitted=fitted,
        metrics=fit_metrics(data.observed, pred),
    )


def forecast(problem: FitProblem, result: FitResult, horizon_weeks: int) -> pd.DataFrame:
    """Continue the fitted trajectory `horizon_weeks` past the window end.
    Returns week_start, horizon (1..h), predicted. Uses no data after the window."""
    n_fit = len(result.fitted)
    pred, _ = problem.simulate(
        result.params,
        t0=result.t0,
        n_weeks=n_fit + horizon_weeks,
        population=result.population,
    )
    last = pd.Timestamp(result.end)
    weeks = pd.date_range(last + _WEEK, periods=horizon_weeks, freq="7D")
    return pd.DataFrame(
        {
            "week_start": weeks,
            "horizon": np.arange(1, horizon_weeks + 1),
            "predicted": pred[n_fit:],
        }
    )


def basic_reproduction_number(problem: FitProblem, params: Mapping[str, float]) -> float | None:
    """beta / (exit rate of the infectious compartment) for models with one transmission
    channel and one infectious compartment that leaves by a single linear transition
    (the COVID and flu configs); None otherwise (e.g. host-vector dengue). Seasonal models
    use the mean beta (beta0)."""
    m = problem.disease.model
    channels = m.transmission
    if len(channels) == 1:
        ch = next(iter(channels.values()))
        beta = params[ch.params.get("beta", ch.params.get("beta0", ""))]
        exits = [t for t in m.transitions if t.rate == "linear" and t.source in _infectious(m)]
        if len(exits) != 1 or exits[0].args.get("param") is None:
            return None
        return float(beta / params[str(exits[0].args["param"])])
    return None


def _infectious(m: Any) -> set[str]:
    out: set[str] = set()
    for t in m.transitions:
        if t.rate == "force_of_infection":
            inf = t.args.get("infectious", [])
            out.update([inf] if isinstance(inf, str) else inf)
    return out
