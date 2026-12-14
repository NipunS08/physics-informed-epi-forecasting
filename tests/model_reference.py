"""Hand-written reference implementations of the three disease models (section 1.3).

Written independently of the builder so T-BLD-1 catches sign, index and normalization errors.
"""

from __future__ import annotations

import math

import numpy as np


def seasonal(b0: float, amp: float, phase: float, t: float, period: float = 365.25) -> float:
    return b0 * (1.0 + amp * math.cos(2.0 * math.pi * (t - phase) / period))


def covid_ref(t: float, y: np.ndarray, p: dict[str, float]) -> np.ndarray:
    s, e, i, r, _c = y
    n = s + e + i + r
    inf = p["beta"] * s * i / n
    return np.array(
        [
            -inf + p["omega"] * r,
            inf - p["sigma"] * e,
            p["sigma"] * e - p["gamma"] * i,
            p["gamma"] * i - p["omega"] * r,
            p["sigma"] * e,
        ]
    )


def flu_ref(t: float, y: np.ndarray, p: dict[str, float]) -> np.ndarray:
    s, i, r, _c = y
    n = s + i + r
    inf = seasonal(p["beta0"], p["beta1"], p["phi"], t) * s * i / n
    imp = p["iota"] * s  # importation (physics baselines); not counted in C
    return np.array(
        [
            -inf - imp + p["omega"] * r,
            inf + imp - p["gamma"] * i,
            p["gamma"] * i - p["omega"] * r,
            inf,
        ]
    )


def dengue_ref(t: float, y: np.ndarray, p: dict[str, float]) -> np.ndarray:
    sh, eh, ih, rh, sv, ev, iv, _c = y
    nh = sh + eh + ih + rh
    nv = sv + ev + iv
    b_hv = seasonal(p["beta_hv"], p["season_amp"], p["season_phase"], t)
    b_vh = seasonal(p["beta_vh"], p["season_amp"], p["season_phase"], t)
    mu = p["mu_v"]
    hum_inf = b_hv * sh * iv / nv
    vec_inf = b_vh * sv * ih / nh
    return np.array(
        [
            -hum_inf + p["omega"] * rh,
            hum_inf - p["sigma_h"] * eh,
            p["sigma_h"] * eh - p["gamma_h"] * ih,
            p["gamma_h"] * ih - p["omega"] * rh,
            mu * nv - vec_inf - mu * sv,
            vec_inf - (p["sigma_v"] + mu) * ev,
            p["sigma_v"] * ev - mu * iv,
            p["sigma_h"] * eh,
        ]
    )


REFERENCES = {"covid": covid_ref, "flu": flu_ref, "dengue": dengue_ref}
