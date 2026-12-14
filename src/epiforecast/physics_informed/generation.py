"""Generation-time scales for cross-disease transfer (generation-time check, docs/decisions.md
"Generation-time-aware transfer").

The plain shared network outputs g = log(beta / beta_flat), the same for every disease. The same
g means very different weekly growth for a disease with a 3-day generation time (flu) and one
with a 3-week cycle through the mosquito (dengue), which is the likely reason the ODE
transferred worse than a network that predicts weekly growth directly.

The fix gives the network a quantity that means the same thing everywhere, weekly growth r
(per week), and lets each disease's own ODE turn it into beta: g_d = T_d * r, where T_d is the
disease's generation time in weeks. For an epidemic growing at rate r with a fixed generation
interval of length T, R = exp(r T), so log R (and log beta, at a fixed state) moves by T per
unit of r; with a spread-out interval the relation is close to this near R = 1.

Two sources for T_d, both fixed before any run:

- ``model``: what each disease's own compartment model implies, measured at the flat start:
  the change in log beta that moves the 4-week log change of weekly incidence by one unit per
  week (finite difference). This is exactly the conversion the ODE itself will apply.
- ``literature``: published mean generation / serial intervals (``LITERATURE_DAYS``).
"""

from __future__ import annotations

import numpy as np

from epiforecast.config.loader import load_disease_config
from epiforecast.fitting.config import load_fitting_config
from epiforecast.physics_informed.spec import ODESpec, ode_spec, weekly_change

# mean generation / serial interval, days: SARS-CoV-2 generation time 5.0 d (Ferretti et al.
# 2020, pre-Omicron); influenza intrinsic generation time 3.2 d (US household study, 2024,
# PubMed 39864299); dengue serial interval 15-17 d (Aldstadt et al. 2012, Thailand), midpoint
LITERATURE_DAYS = {"covid": 5.0, "flu": 3.2, "dengue": 16.0}


def model_generation_weeks(spec: ODESpec, eps: float = 0.05) -> float:
    """Weeks of log beta per unit of weekly growth at the flat start (central difference over
    +-eps in log beta on every channel)."""
    y0 = np.zeros(spec.model.n_states)
    y0[: spec.n_compartments] = spec.prior_state

    def growth(log_m: float) -> float:
        p = dict(spec.params)
        for n, b in zip(spec.channels, spec.beta_init, strict=True):
            p[n] = b * float(np.exp(log_m))
        return weekly_change(spec.model, p, y0, spec.counter) / 4.0  # per week

    slope = (growth(eps) - growth(-eps)) / (2 * eps)  # weekly growth per unit log beta
    return float(1.0 / slope)


def generation_weeks(source: str) -> dict[str, float]:
    """T_d in weeks for every configured disease, from ``model`` or ``literature``."""
    if source == "literature":
        return {d: v / 7.0 for d, v in LITERATURE_DAYS.items()}
    if source != "model":
        raise ValueError(f"unknown generation-time source '{source}'")
    fit = load_fitting_config()
    out = {}
    for d in LITERATURE_DAYS:
        fc = fit.diseases.get(d)
        spec = ode_spec(load_disease_config(d), fc.initial_state if fc else None)
        out[d] = model_generation_weeks(spec)
    return out


if __name__ == "__main__":  # pragma: no cover
    for src in ("model", "literature"):
        t = generation_weeks(src)
        print(src, {d: f"{v * 7:.1f} days" for d, v in t.items()})
