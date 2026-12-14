"""Streamlit demo: the data helpers on a small synthetic frame, the committed reports it reads,
and (when the demo extra is installed) one run of the app itself."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from epiforecast import demo, paths


def _fc() -> pd.DataFrame:
    rows = []
    origins = pd.date_range("2021-01-04", periods=3, freq="7D")
    obs = {pd.Timestamp("2021-01-04") + pd.Timedelta(weeks=k): 100.0 + 10 * k for k in range(8)}
    for o in origins:
        for h in range(1, 5):
            t = o + pd.Timedelta(weeks=h - 1)
            for m, p in (("naive", 100.0), ("neural_ode_tuned", obs[t] + 5)):
                rows.append(
                    {
                        "disease": "covid",
                        "location": "BRA",
                        "model": m,
                        "origin": o,
                        "horizon": h,
                        "target_week": t,
                        "point": p,
                        "observed": obs[t],
                        "lo_50": p - 1,
                        "hi_50": p + 1,
                        "lo_95": p - 3,
                        "hi_95": p + 3,
                    }
                )
    return pd.DataFrame(rows)


def test_observed_series_is_one_value_per_week() -> None:
    s = demo.observed_series(_fc(), "covid", "BRA")
    assert s.index.is_monotonic_increasing
    assert not s.index.duplicated().any()
    assert s.loc[pd.Timestamp("2021-01-11")] == 110.0


def test_forecast_at_returns_four_horizons_in_order() -> None:
    fc = _fc()
    o = demo.origins(fc, "covid", "BRA", "neural_ode_tuned")
    assert len(o) == 3
    one = demo.forecast_at(fc, "covid", "BRA", "neural_ode_tuned", o[-1])
    assert one["horizon"].tolist() == [1, 2, 3, 4]
    assert (one["target_week"].diff().dropna() == pd.Timedelta(weeks=1)).all()
    assert (one["lo_95"] <= one["point"]).all() and (one["point"] <= one["hi_95"]).all()


def test_relative_mae_against_naive() -> None:
    fc = _fc()
    rel = demo.relative_mae(fc, "covid", "BRA", "neural_ode_tuned")
    obs = fc[fc["model"] == "naive"]["observed"]
    expected = 5.0 / (obs - 100.0).abs().mean()
    assert rel == pytest.approx(expected)
    assert demo.relative_mae(fc, "covid", "BRA", "naive") == pytest.approx(1.0)


def test_beta_summaries() -> None:
    weeks = pd.date_range("2021-01-04", periods=2, freq="7D")
    hind = pd.DataFrame(
        [
            {
                "disease": "covid",
                "location": "BRA",
                "week_start": w,
                "channel": "beta",
                "beta": b,
                "seed": s,
            }
            for w in weeks
            for s, b in enumerate([0.2, 0.3, 0.4])
        ]
    )
    h = demo.beta_hindsight(hind, "covid", "BRA").frame
    assert h["median"].tolist() == pytest.approx([0.3, 0.3])
    assert h["low"].tolist() == pytest.approx([0.2, 0.2])
    assert h["n_seeds"].tolist() == [3, 3]
    rt = pd.DataFrame(
        [
            {
                "disease": "covid",
                "location": "BRA",
                "week_start": w,
                "log_beta_now": np.log(b),
                "seed": s,
            }
            for w in weeks
            for s, b in enumerate([0.1, 0.2, 0.4])
        ]
    )
    r = demo.beta_realtime(rt, "covid", "BRA").frame
    assert r["median"].tolist() == pytest.approx([0.2, 0.2])
    assert r["high"].tolist() == pytest.approx([0.4, 0.4])
    assert set(r["channel"]) == {"all"}


def test_committed_reports_have_what_the_demo_needs() -> None:
    if not demo.FORECASTS.exists():
        pytest.skip("reports not present")
    fc = demo.load_forecasts()
    assert set(fc["model"]) == set(demo.MODELS)
    have = demo.available(fc)
    assert list(have) == ["covid", "flu", "dengue"]
    assert have["dengue"] == ["BRA", "COL", "PER"]
    assert len(have["covid"]) == 9
    one = demo.forecast_at(
        fc, "flu", "USA", "neural_ode_tuned", demo.origins(fc, "flu", "USA", "neural_ode_tuned")[-1]
    )
    assert len(one) == 4 and one["lo_95"].notna().all()
    for d in have:
        assert not demo.beta_hindsight(demo.load_beta_hindsight(), d, have[d][0]).frame.empty
        assert not demo.beta_realtime(demo.load_beta_realtime(), d, have[d][0]).frame.empty


@pytest.mark.skipif(
    importlib.util.find_spec("streamlit") is None, reason="demo extra not installed"
)
def test_app_runs() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(paths.REPO_ROOT / "app/streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert at.title[0].value == "COVID-19 in Brazil"
    at.selectbox[0].set_value("dengue").run()
    assert not at.exception
    assert at.title[0].value.startswith("Dengue in ")
