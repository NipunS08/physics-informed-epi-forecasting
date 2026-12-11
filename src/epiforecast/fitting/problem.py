"""The fitting problem: model + observation model + fitted initial state (Step 2).

Observation model (replaces the legacy notebook's SIR arithmetic, audit L6/L7/L11):

    predicted[w] = rho * N * (C(t_{w+1}) - C(t_w)),     t_w = t0 + 7 w days

where C is the disease's cumulative-incidence counter (a population fraction of the
observation group), N the location's population and rho the reporting rate. The ODE is
integrated with ``scipy.integrate.solve_ivp`` (LSODA by default) on the builder's
``rhs_numpy`` closure. Time origin: t = 0 is ``data.start`` of the disease config, so a
window that starts k weeks later begins at t0 = 7 k days (keeps seasonal phases comparable
between windows, see ``CompartmentModel.describe``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp

from epiforecast.config.loader import ConfigError
from epiforecast.config.schema import DiseaseConfig, ParameterConfig
from epiforecast.fitting.config import DiseaseFitConfig, SeedConfig, SolverConfig
from epiforecast.models.builder import CompartmentModel, build_model
from epiforecast.models.parameters import ParameterSpec

FloatArray = NDArray[np.float64]
SEED_PREFIX = "y0_"


class SolverError(RuntimeError):
    """solve_ivp did not reach the end of the window."""


@dataclass(frozen=True)
class InitialStateSpec:
    """Maps seed parameters (``y0_<name>``) to an initial state vector."""

    model: CompartmentModel
    seeds: dict[str, SeedConfig]

    def __post_init__(self) -> None:
        upper_by_group: dict[str, float] = {}
        for name, seed in self.seeds.items():
            groups = set()
            for comp in seed.weights:
                if comp not in self.model.compartment_names:
                    raise ConfigError(
                        f"initial_state.{name}: '{comp}' is not a compartment of "
                        f"{self.model.name} ({list(self.model.compartment_names)})"
                    )
                idx = self.model.index(comp)
                for g, idxs in self.model.groups.items():
                    if idx in idxs:
                        groups.add(g)
                        if idx == idxs[0]:
                            raise ConfigError(
                                f"initial_state.{name}: '{comp}' is the fill compartment of "
                                f"group '{g}' (it receives the remainder) and cannot be seeded"
                            )
            if len(groups) != 1:
                raise ConfigError(f"initial_state.{name}: compartments span groups {groups}")
            g = groups.pop()
            upper_by_group[g] = upper_by_group.get(g, 0.0) + seed.upper
        for g, total in upper_by_group.items():
            if total >= 1.0:
                raise ConfigError(
                    f"initial_state: seed upper bounds in group '{g}' sum to {total} >= 1"
                )

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(SEED_PREFIX + n for n in self.seeds)

    def parameter_configs(self) -> dict[str, ParameterConfig]:
        return {
            SEED_PREFIX + n: ParameterConfig(
                init=s.init,
                lower=s.lower,
                upper=s.upper,
                fixed=s.fixed,
                log_scale=s.log_scale,
                description=f"initial share in {', '.join(s.weights)}",
            )
            for n, s in self.seeds.items()
        }

    def build(self, values: Mapping[str, float]) -> FloatArray:
        """y0 from seed values (keys ``y0_<name>``; others ignored)."""
        fractions: dict[str, float] = {}
        for name, seed in self.seeds.items():
            v = float(values[SEED_PREFIX + name])
            for comp, w in seed.weights.items():
                fractions[comp] = fractions.get(comp, 0.0) + w * v
        return self.model.initial_state(fractions)


@dataclass(frozen=True)
class FitProblem:
    """Everything needed to turn a parameter vector into weekly predicted counts."""

    disease: DiseaseConfig
    model: CompartmentModel
    spec: ParameterSpec  # model parameters + seed parameters (y0_*)
    initial: InitialStateSpec
    solver: SolverConfig

    @classmethod
    def from_configs(
        cls,
        disease: DiseaseConfig,
        fit_cfg: DiseaseFitConfig,
        solver: SolverConfig | None = None,
    ) -> FitProblem:
        model = build_model(disease.model)
        initial = InitialStateSpec(model, dict(fit_cfg.initial_state))
        clash = sorted(set(initial.parameter_names) & set(disease.model.parameters))
        if clash:
            raise ConfigError(f"seed parameter names clash with model parameters: {clash}")
        cfgs = dict(disease.model.parameters)
        unknown = sorted(set(fit_cfg.parameter_overrides) - set(cfgs))
        if unknown:
            raise ConfigError(f"parameter_overrides: unknown parameters {unknown}")
        merged = {**cfgs, **initial.parameter_configs()}
        spec = ParameterSpec.from_config(merged)
        if fit_cfg.parameter_overrides:
            spec = spec.with_overrides(**fit_cfg.parameter_overrides)
        return cls(disease, model, spec, initial, solver or SolverConfig())

    @property
    def model_parameter_names(self) -> tuple[str, ...]:
        return tuple(self.disease.model.parameters)

    @property
    def reporting_rate(self) -> str:
        return self.disease.observation.reporting_rate

    def simulate(
        self,
        values: Mapping[str, float],
        *,
        t0: float,
        n_weeks: int,
        population: float,
    ) -> tuple[FloatArray, FloatArray]:
        """Return (predicted weekly counts (n_weeks,), states at week boundaries
        (n_weeks + 1, n_states)). Raises SolverError if the solver fails."""
        if n_weeks < 1:
            raise ValueError("n_weeks must be >= 1")
        params = {n: float(values[n]) for n in self.model_parameter_names}
        y0 = self.initial.build(values)
        t_eval = t0 + 7.0 * np.arange(n_weeks + 1, dtype=np.float64)
        sol = solve_ivp(
            self.model.rhs_numpy(params),
            (float(t_eval[0]), float(t_eval[-1])),
            y0,
            method=self.solver.method,
            t_eval=t_eval,
            rtol=self.solver.rtol,
            atol=self.solver.atol,
        )
        if sol.status != 0 or sol.y.shape[1] != n_weeks + 1:
            raise SolverError(sol.message)
        states: FloatArray = np.asarray(sol.y.T, dtype=np.float64)
        counter = states[:, self.model.index(self.disease.observation.counter)]
        incidence = np.clip(np.diff(counter), 0.0, None)  # round-off can give -1e-16
        predicted: FloatArray = params[self.reporting_rate] * population * incidence
        return predicted, states
