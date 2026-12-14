"""Lockdown analysis (rigour item 5): estimators recover known effects; events are found."""

from __future__ import annotations

import numpy as np
import pandas as pd

from epiforecast.evaluation import lockdown as ld


def _panel(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    locs, weeks = [f"L{i}" for i in range(8)], pd.date_range("2020-03-02", periods=80, freq="7D")
    df = pd.DataFrame([(loc, w) for loc in locs for w in weeks], columns=["location", "week_start"])
    df["z"] = rng.normal(size=len(df))
    df["u"] = rng.normal(size=len(df))  # unobserved confounder
    df["S"] = df["z"] + df["u"] + df["location"].str[1:].astype(int) * 0.3
    df["y"] = -0.5 * df["S"] + 2.0 * df["u"] + rng.normal(scale=0.1, size=len(df))
    return df


def test_ols_with_fixed_effects_and_tsls() -> None:
    df = _panel()
    biased = ld.ols(df, "y", ["S"], ["location"])["S"]
    assert biased > 0  # confounded: the naive estimate has the wrong sign
    eff, f = ld.tsls(df, "y", "S", "z", [], ["location"])
    assert abs(eff - -0.5) < 0.15 and f > 100


def test_events_need_a_quiet_spell() -> None:
    s = np.r_[np.full(12, 2.0), np.full(12, 5.0), np.full(4, 2.0), np.full(12, 5.0)]
    df = pd.DataFrame(
        {
            "location": "A",
            "week_start": pd.date_range("2020-03-02", periods=len(s), freq="7D"),
            "S": s,
        }
    )
    df["dS"] = df["S"] - df["S"].shift(2)
    up = ld.events(df, +1)
    down = ld.events(df, -1)
    # the two weeks of each rise count once; rises 16 weeks apart are separate events
    assert list(up["week_start"]) == [df["week_start"][12], df["week_start"][28]]
    assert list(down["week_start"]) == [df["week_start"][24]]
