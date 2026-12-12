"""Step 3 backtest: leakage, forecasters, intervals, MASE, phases, report (T-EVAL-*)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from fitting_helpers import problem_for, synthetic_panel

from epiforecast import cli, paths
from epiforecast.config.loader import ConfigError
from epiforecast.data.panel import write_parquet
from epiforecast.evaluation import backtest as bt
from epiforecast.evaluation.backtest import (
    LeakageError,
    forecast_origin,
    make_forecasters,
    ok_history,
    plan_jobs,
    run_backtest,
)
from epiforecast.evaluation.config import IntervalConfig, PhaseConfig, parse_backtest_config
from epiforecast.evaluation.forecasters import Forecast, Naive, SeasonalNaive
from epiforecast.evaluation.intervals import add_intervals
from epiforecast.evaluation.metrics import common_set, mase_scales, score, summarize
from epiforecast.evaluation.phases import label_series
from epiforecast.evaluation.report import evaluate, write_report
from epiforecast.fitting.config import parse_fitting_config

WEEK = pd.Timedelta(days=7)

FIT_CFG = {
    "schema_version": 1,
    "defaults": {"n_starts": 1, "max_nfev": 30, "min_ok_weeks": 6},
    "diseases": {
        "covid": {
            "countries": ["AAA"],
            "initial_state": {
                "infected": {
                    "weights": {"E": 0.45, "I": 0.55},
                    "init": 1e-4,
                    "lower": 1e-9,
                    "upper": 0.05,
                    "data_scaled": True,
                },
                "immune": {
                    "weights": {"R": 1.0},
                    "init": 0.1,
                    "lower": 0.0,
                    "upper": 0.9,
                    "log_scale": False,
                },
            },
            "parameter_overrides": {"omega": {"fixed": True}},
            "rolling": {"start": "2020-03-02", "end": "2020-07-20", "weeks": 8, "step": 8},
        }
    },
}
BT_CFG = {
    "schema_version": 1,
    "horizons": 3,
    "intervals": {"levels": [0.5, 0.9], "calibration_weeks": 52, "min_errors": 3},
    "diseases": {
        "covid": {
            "countries": ["AAA", "BBB"],
            "fit_weeks": 8,
            "origins": {"start": "2020-04-27", "end": "2020-07-06", "step": 2},
            "models": ["naive", "physics"],
        }
    },
}
TRUTH = {"beta": 0.3, "rho": 0.2, "y0_infected": 1e-4, "y0_immune": 0.05}


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    p = problem_for("covid")
    a, _ = synthetic_panel(p, TRUTH, n_weeks=24, location="AAA")
    b, _ = synthetic_panel(p, {**TRUTH, "beta": 0.25}, n_weeks=24, location="BBB", missing=(5,))
    return pd.concat([a, b], ignore_index=True)


def _history(values: list[float], start: str = "2020-03-02", loc: str = "AAA") -> pd.DataFrame:
    weeks = pd.date_range(start, periods=len(values), freq="7D")
    return pd.DataFrame(
        {
            "disease": "covid",
            "location": loc,
            "week_start": weeks,
            "target": values,
            "quality_flag": ["ok" if np.isfinite(v) else "missing" for v in values],
            "population": 1e6,
        }
    )


# ---------------------------------------------------------------- config


def test_config_validation() -> None:
    cfg = parse_backtest_config(BT_CFG)
    assert cfg.diseases["covid"].origins.cutoffs()[:2] == [
        pd.Timestamp("2020-04-27"),
        pd.Timestamp("2020-05-11"),
    ]
    bad = yaml.safe_load(yaml.safe_dump(BT_CFG))
    bad["diseases"]["covid"]["models"] = ["physics"]
    with pytest.raises(ConfigError, match="naive"):
        parse_backtest_config(bad)
    bad = yaml.safe_load(yaml.safe_dump(BT_CFG))
    bad["diseases"]["covid"]["origins"]["start"] = "2020-04-28"
    with pytest.raises(ConfigError, match="Monday"):
        parse_backtest_config(bad)
    with pytest.raises(ConfigError):
        parse_backtest_config({**BT_CFG, "intervals": {"levels": [1.2]}})


def test_repo_backtest_config_loads() -> None:
    from epiforecast.evaluation.config import load_backtest_config

    cfg = load_backtest_config()
    assert set(cfg.diseases) == {"covid", "flu", "dengue"}
    assert cfg.horizons == 4


def test_plan_jobs_chunks() -> None:
    cfg = parse_backtest_config(BT_CFG)
    jobs = plan_jobs(cfg, chunk=4)
    assert [len(j.origins) for j in jobs] == [4, 2, 4, 2]
    assert len(plan_jobs(cfg, countries=["BBB"])) == 1
    assert plan_jobs(cfg, diseases=["flu"]) == []


# ---------------------------------------------------------------- forecasters


def test_naive_and_staleness() -> None:
    h = _history([1.0, 2.0, 3.0, np.nan, np.nan])
    cutoff = pd.Timestamp("2020-04-06")  # weeks up to 2020-03-30 have ended
    targets = pd.date_range(cutoff, periods=2, freq="7D")
    assert Naive(4)(h, cutoff, targets).point.tolist() == [3.0, 3.0]
    stale = Naive(2)(h, cutoff, targets)
    assert np.isnan(stale.point).all() and "stale" in stale.note
    assert np.isnan(Naive()(h.iloc[0:0], cutoff, targets).point).all()


def test_seasonal_naive() -> None:
    vals = [float(i) for i in range(60)]
    h = _history(vals)
    cutoff = pd.Timestamp("2020-03-02") + 56 * WEEK
    targets = pd.date_range(cutoff, periods=3, freq="7D")
    assert SeasonalNaive()(h, cutoff, targets).point.tolist() == [4.0, 5.0, 6.0]


# ---------------------------------------------------------------- leakage


class _Spy:
    def __init__(self) -> None:
        self.seen: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def __call__(self, history: pd.DataFrame, cutoff: pd.Timestamp, targets: pd.DatetimeIndex):
        self.seen.append((cutoff, pd.to_datetime(history["week_start"]).max()))
        return Forecast(np.zeros(len(targets)))


def test_eval1_forecasters_see_only_ended_weeks(panel: pd.DataFrame) -> None:
    spy = _Spy()
    hist = panel[panel["location"] == "AAA"]
    for c in pd.date_range("2020-04-06", periods=6, freq="7D"):
        forecast_origin(hist, c, {"spy": spy}, horizons=2)
        forecast_origin(hist, c, {"spy": spy}, horizons=2, lag_weeks=2)
    for i, (cutoff, last) in enumerate(spy.seen):
        lag = 2 if i % 2 else 0
        assert last + WEEK <= cutoff - lag * WEEK
        assert last == cutoff - (1 + lag) * WEEK


def test_eval2_future_data_cannot_change_forecasts(panel: pd.DataFrame) -> None:
    """T-EVAL-2: corrupting every week from the origin on leaves all forecasts unchanged."""
    cfg = parse_backtest_config(BT_CFG)
    fit_cfg = parse_fitting_config(FIT_CFG)
    fcs = make_forecasters("covid", cfg, fit_cfg)
    hist = panel[panel["location"] == "AAA"].copy()
    cutoff = pd.Timestamp("2020-05-11")
    a = pd.DataFrame(forecast_origin(hist, cutoff, fcs, horizons=3))
    corrupt = hist.copy()
    future = corrupt["week_start"] >= cutoff
    corrupt.loc[future, "target"] = corrupt.loc[future, "target"] * 100 + 7
    b = pd.DataFrame(forecast_origin(corrupt, cutoff, fcs, horizons=3))
    pd.testing.assert_frame_equal(a, b)
    assert a["point"].notna().all()


def test_eval3_leak_guard_trips(panel: pd.DataFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bt, "filter_as_of", lambda df, cutoff, horizon_weeks=0: df)
    with pytest.raises(LeakageError):
        forecast_origin(
            panel[panel["location"] == "AAA"],
            pd.Timestamp("2020-04-06"),
            {"spy": _Spy()},
            horizons=1,
        )


# ---------------------------------------------------------------- intervals


def _fake_forecasts(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    origins = pd.date_range("2020-01-06", periods=n, freq="7D")
    point = np.full(n, 100.0)
    observed = np.expm1(np.log1p(point) + rng.normal(0, 0.3, n))
    return pd.DataFrame(
        {
            "disease": "covid",
            "location": "AAA",
            "model": "naive",
            "origin": origins,
            "horizon": 1,
            "target_week": origins,
            "point": point,
            "observed": observed,
        }
    )


def test_intervals_are_causal_and_calibrated() -> None:
    cfg = IntervalConfig(levels=[0.5, 0.9], calibration_weeks=104, min_errors=10)
    fc = _fake_forecasts(400)
    out = add_intervals(fc, cfg)
    assert out["lo_50"].iloc[:10].isna().all()  # too few past errors
    assert out["n_cal"].iloc[10] == 10  # weeks 0..9 have ended before origin 10
    assert out["n_cal"].max() == 104
    later = out.iloc[200:]
    cov90 = ((later["observed"] >= later["lo_90"]) & (later["observed"] <= later["hi_90"])).mean()
    cov50 = ((later["observed"] >= later["lo_50"]) & (later["observed"] <= later["hi_50"])).mean()
    assert 0.83 < cov90 < 0.96
    assert 0.40 < cov50 < 0.60
    # changing an observation at or after an origin does not change that origin's interval
    fc2 = fc.copy()
    fc2.loc[150:, "observed"] = 1e9
    out2 = add_intervals(fc2, cfg)
    pd.testing.assert_series_equal(out["lo_90"].iloc[:151], out2["lo_90"].iloc[:151])


def test_intervals_respect_lag() -> None:
    cfg = IntervalConfig(levels=[0.5], calibration_weeks=104, min_errors=2)
    out = add_intervals(_fake_forecasts(20), cfg, lag_weeks=3)
    assert out["n_cal"].iloc[10] == 7


# ---------------------------------------------------------------- MASE


def test_mase_scale_uses_only_past_and_skips_gaps() -> None:
    h = ok_history(_history([0.0, 2.0, 6.0, np.nan, 10.0, 11.0, 50.0]).assign())
    h = h.dropna()
    origins = pd.DataFrame(
        {
            "disease": "covid",
            "location": "AAA",
            "origin": pd.to_datetime(["2020-03-09", "2020-03-23", "2020-04-13", "2020-04-20"]),
        }
    )
    s = mase_scales(h, origins)
    # 03-09: no pair has ended; 03-23: |2-0|,|6-2| -> 3; 04-13: + |11-10| -> 7/3; the
    # 6 -> 10 jump spans a gap and is skipped; 04-20 adds |50-11| -> 46/4
    assert np.isnan(s.iloc[0])
    assert s.iloc[1] == pytest.approx(3.0)
    assert s.iloc[2] == pytest.approx(7 / 3)
    assert s.iloc[3] == pytest.approx(46 / 4)


# ---------------------------------------------------------------- phases


def test_phase_labels_on_a_single_wave() -> None:
    t = np.arange(80)
    y = 5 + 10_000 * np.exp(-0.5 * ((t - 40) / 6) ** 2)
    weeks = pd.date_range("2020-01-06", periods=80, freq="7D")
    lab = label_series(pd.Series(y, index=weeks), PhaseConfig())
    assert lab.iloc[40] == "peak"
    assert lab.iloc[39] == "peak" and lab.iloc[41] == "peak"
    assert (lab.iloc[28:38] == "growth").all()
    assert (lab.iloc[43:52] == "decline").all()
    assert lab.iloc[2] == "low" and lab.iloc[77] == "low"
    flat = label_series(pd.Series(np.zeros(10), index=weeks[:10]), PhaseConfig())
    assert (flat == "low").all()


# ---------------------------------------------------------------- scoring


def _scored_pair() -> pd.DataFrame:
    rows = []
    for loc, naive_err, model_err in [("AAA", 10.0, 5.0), ("BBB", 4.0, 8.0)]:
        for k in range(3):
            o = pd.Timestamp("2021-01-04") + k * WEEK
            for m, e in [("naive", naive_err), ("physics", model_err)]:
                rows.append(
                    {
                        "disease": "covid",
                        "location": loc,
                        "model": m,
                        "origin": o,
                        "horizon": 1,
                        "target_week": o,
                        "point": 100 + e,
                        "observed": 100.0,
                        "lo_50": 90.0,
                        "hi_50": 110.0 if m == "naive" else 99.0,
                    }
                )
    fc = pd.DataFrame(rows)
    hist = pd.concat(
        [
            ok_history(_history([float(v) for v in range(0, 104, 2)], loc=loc))
            for loc in ("AAA", "BBB")
        ]
    )
    return score(fc, hist, [0.5])


def test_summarize_relative_mae_and_beats() -> None:
    scored = _scored_pair()
    assert (scored["scale"] == 2.0).all()
    common = common_set(scored)
    s = summarize(common, ["disease"], [0.5]).set_index("model")
    assert s.loc["naive", "rel_mae"] == pytest.approx(1.0)
    assert s.loc["physics", "rel_mae"] == pytest.approx(1.0)  # gmean(0.5, 2)
    assert s.loc["physics", "beats_naive"] == pytest.approx(0.5)
    assert s.loc["naive", "mase"] == pytest.approx((5 + 2) / 2)
    assert s.loc["naive", "cov_50"] == pytest.approx(1.0)
    assert s.loc["physics", "cov_50"] == pytest.approx(0.0)


def test_common_set_drops_cells_missing_a_model() -> None:
    scored = _scored_pair()
    scored.loc[(scored["model"] == "physics") & (scored["location"] == "BBB"), "point"] = np.nan
    common = common_set(scored)
    assert set(common["location"]) == {"AAA"}
    assert len(common) == 6


# ---------------------------------------------------------------- end to end


def test_eval4_backtest_end_to_end(panel: pd.DataFrame, tmp_path: Path) -> None:
    cfg = parse_backtest_config(BT_CFG)
    fit_cfg = parse_fitting_config(FIT_CFG)
    fc = run_backtest(panel, cfg, fit_cfg, workers=1)
    n_origins = len(cfg.diseases["covid"].origins.cutoffs())
    assert len(fc) == 2 * n_origins * 2 * 3
    assert (fc["target_week"] == fc["origin"] + (fc["horizon"] - 1) * WEEK).all()
    phys = fc[fc["model"] == "physics"]
    assert phys["point"].notna().mean() > 0.9
    scored = evaluate(fc, panel, cfg)
    assert {"lo_50", "hi_90", "scaled_err", "phase", "covered_90"} <= set(scored.columns)
    md = write_report(scored, panel, cfg, tmp_path, figures=True)
    text = md.read_text()
    assert "## By wave phase" in text and "## By horizon" in text
    assert (tmp_path / "figures" / "mase_by_horizon.png").is_file()
    assert (tmp_path / "summary_by_phase.csv").is_file()
    # same answer in parallel
    lines: list[str] = []
    fc2 = run_backtest(panel, cfg, fit_cfg, workers=2, progress=lines.append)
    pd.testing.assert_frame_equal(fc, fc2)
    assert len(lines) == len(plan_jobs(cfg)) and "jobs done" in lines[-1]


def test_cli_backtest(panel: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc = tmp_path / "proc"
    proc.mkdir()
    write_parquet(panel, proc / "panel.parquet")
    monkeypatch.setattr(paths, "DATA_PROCESSED", proc)
    bt_path, fit_path = tmp_path / "bt.yaml", tmp_path / "fit.yaml"
    small = yaml.safe_load(yaml.safe_dump(BT_CFG, default_flow_style=False))
    small["diseases"]["covid"]["models"] = ["naive"]
    bt_path.write_text(yaml.safe_dump(small))
    fit_path.write_text(yaml.safe_dump(FIT_CFG))
    out = tmp_path / "out"
    args = [
        "backtest",
        "--config",
        str(bt_path),
        "--fit-config",
        str(fit_path),
        "--out",
        str(out),
        "--no-figures",
    ]
    assert cli.main(args) == cli.EXIT_OK
    assert (out / "README.md").is_file() and (out / "forecasts.csv.gz").is_file()
    assert cli.main([*args, "--rescore"]) == cli.EXIT_OK
    monkeypatch.setattr(paths, "DATA_PROCESSED", tmp_path / "missing")
    assert cli.main(args) == cli.EXIT_SCHEMA
