"""Learned baselines: input windows, global jobs, leakage (T-EVAL-1/2 for models that see every
location), zero-shot step alignment, and the trained models end to end (T-BASE-*)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from epiforecast import cli, paths
from epiforecast.config.loader import ConfigError
from epiforecast.data.panel import write_parquet
from epiforecast.data.schema import coerce_observations
from epiforecast.evaluation.backtest import (
    BacktestJob,
    GlobalJob,
    make_global_model,
    plan_jobs,
    run_backtest,
    run_global_job,
)
from epiforecast.evaluation.config import parse_backtest_config
from epiforecast.evaluation.forecasters import Forecast
from epiforecast.evaluation.learned import Request, ZeroShot
from epiforecast.evaluation.windows import forecast_context, log_series, training_windows
from epiforecast.fitting.config import parse_fitting_config

WEEK = pd.Timedelta(days=7)
START = pd.Timestamp("2018-01-01")  # a Monday
TINY_NET = {"epochs": 2, "batch_size": 32, "min_steps": 5, "max_steps": 20}
BT_CFG = {
    "schema_version": 1,
    "horizons": 3,
    "intervals": {"levels": [0.5], "calibration_weeks": 52, "min_errors": 3},
    "trained": {
        "min_train_samples": 5,
        "lightgbm": {"n_estimators": 20, "min_child_samples": 3},
        "lstm": {**TINY_NET, "hidden": 8},
        "patchtst": {**TINY_NET, "patch_len": 4, "stride": 2, "d_model": 8, "heads": 2, "ff": 16},
    },
    "diseases": {
        "flu": {
            "countries": ["AAA", "BBB", "CCC"],
            "fit_weeks": 52,
            "context_weeks": 12,
            "refit_weeks": 8,
            "origins": {"start": "2019-06-03", "end": "2019-09-23", "step": 2},
            "models": ["naive", "lightgbm", "lstm", "patchtst"],
        }
    },
}
FIT_CFG = {"schema_version": 1, "diseases": {}}


def _panel(n_weeks: int = 104, missing: Sequence[int] = (30, 31)) -> pd.DataFrame:
    rows = []
    weeks = pd.date_range(START, periods=n_weeks, freq="7D")
    for j, (loc, scale) in enumerate([("AAA", 1000.0), ("BBB", 50.0), ("CCC", 5000.0)]):
        t = np.arange(n_weeks)
        y = scale * (1.2 + np.sin(2 * np.pi * t / 52 + j))
        for i, (w, v) in enumerate(zip(weeks, y, strict=True)):
            ok = not (loc == "BBB" and i in missing)
            rows.append(
                {
                    "disease": "flu",
                    "location": loc,
                    "week_start": w,
                    "target": float(round(v)) if ok else np.nan,
                    "quality_flag": "ok" if ok else "missing",
                    "population": 1e6,
                    "iso_year": w.isocalendar().year,
                    "iso_week": w.isocalendar().week,
                    "target_name": "lab_positives",
                    "denominator": np.nan,
                    "source": "synthetic",
                    "source_version": "test",
                }
            )
    return coerce_observations(pd.DataFrame(rows))


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return _panel()


def _corrupt_from(panel: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = panel.copy()
    future = out["week_start"] + WEEK > cutoff
    out.loc[future, "target"] = out.loc[future, "target"] * 50 + 13
    return out


# ---------------------------------------------------------------- config and jobs


def test_config_defaults_and_patch_check() -> None:
    cfg = parse_backtest_config(BT_CFG)
    assert cfg.zero_shot.chronos_checkpoint.startswith("amazon/chronos")
    bad = yaml.safe_load(yaml.safe_dump(BT_CFG))
    bad["trained"]["patchtst"]["patch_len"] = 20
    with pytest.raises(ConfigError, match="patch_len"):
        parse_backtest_config(bad)


def test_repo_config_has_every_baseline() -> None:
    from epiforecast.evaluation.config import load_backtest_config

    cfg = load_backtest_config()
    for d, dc in cfg.diseases.items():
        assert {"lightgbm", "lstm", "patchtst", "chronos", "timesfm"} <= set(dc.models), d
    assert set(cfg.known_models("flu")) >= set(cfg.diseases["flu"].models)


def test_plan_jobs_blocks_and_model_filter() -> None:
    cfg = parse_backtest_config(BT_CFG)
    cut = cfg.diseases["flu"].origins.cutoffs()  # every 2 weeks; blocks of < 8 weeks
    jobs = plan_jobs(cfg, chunk=100)
    glob = [j for j in jobs if isinstance(j, GlobalJob)]
    assert {j.model for j in glob} == {"lightgbm", "lstm", "patchtst"}
    lgb = [j for j in glob if j.model == "lightgbm"]
    assert [len(j.origins) for j in lgb] == [4, 4, 1]
    assert [c for j in lgb for c in j.origins] == cut
    assert all(j.origins[-1] - j.origins[0] < 8 * WEEK for j in lgb)
    local = [j for j in jobs if isinstance(j, BacktestJob)]
    assert len(local) == 3 and all(j.models is None for j in local)
    only = plan_jobs(cfg, models=["lstm"])
    assert {j.model for j in only if isinstance(j, GlobalJob)} == {"lstm"}
    assert not [j for j in only if isinstance(j, BacktestJob)]
    zs = yaml.safe_load(yaml.safe_dump(BT_CFG))
    zs["diseases"]["flu"]["models"] = ["naive", "chronos"]
    zjobs = plan_jobs(parse_backtest_config(zs), models=["chronos"])
    assert len(zjobs) == 1 and len(zjobs[0].origins) == len(cut)


# ---------------------------------------------------------------- windows


def test_training_windows_stop_at_the_cutoff(panel: pd.DataFrame) -> None:
    last_week = START + 59 * WEEK
    asof = panel[panel["week_start"] <= last_week]
    w = training_windows(asof, last_week, 12, (1, 2, 3), min_obs=4)
    assert len(w) > 100 and w.x.shape == (len(w), 12)
    # a target is present only if its week is in the slice
    later = w.end_week.to_numpy()[:, None] + np.array([1, 2, 3]) * np.timedelta64(7, "D")
    assert np.isnan(w.y[later > np.datetime64(last_week)]).all()
    assert np.isfinite(w.y[later <= np.datetime64(last_week)]).mean() > 0.95
    assert np.allclose(w.x[:, -1], 0.0)  # every window is relative to its anchor
    # the anchor is log1p of the last observed value
    s = log_series(asof[asof["location"] == "AAA"], last_week)
    i = int(np.flatnonzero(w.end_week == s.index[20])[0])
    assert w.anchor[i] == pytest.approx(s.iloc[20])
    assert w.y[i, 0] == pytest.approx(s.iloc[21] - s.iloc[20])


def test_forecast_context_staleness_padding_and_lag(panel: pd.DataFrame) -> None:
    hist = panel[panel["location"] == "BBB"]
    cutoff = START + 33 * WEEK  # last visible week is 32; weeks 30 and 31 are missing
    targets = pd.date_range(cutoff, periods=3, freq="7D")
    c = forecast_context(hist, cutoff, targets, 12)
    assert c.offsets == (1, 2, 3) and not c.note
    assert c.end_week == START + 32 * WEEK
    lagged = forecast_context(hist, cutoff, targets, 12, lag_weeks=2)
    assert lagged.offsets == (3, 4, 5)
    assert lagged.anchor == pytest.approx(np.log1p(hist["target"].iloc[29]))  # ffilled
    stale = forecast_context(hist, cutoff, targets, 12, lag_weeks=1, max_staleness_weeks=1)
    assert "stale" in stale.note
    short = forecast_context(hist, START + 5 * WEEK, targets, 12)
    assert not short.note and np.allclose(short.x[:8], short.x[7])  # left-padded
    none = forecast_context(hist.iloc[0:0], cutoff, targets, 12)
    assert none.note == "no observations"


# ---------------------------------------------------------------- leakage


class _SpyModel:
    """Records the last week of everything it is given."""

    def __init__(self) -> None:
        self.trained_on: pd.Timestamp | None = None
        self.requests: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def train(self, asof: pd.DataFrame, cutoff: pd.Timestamp) -> _SpyModel:
        self.trained_on = pd.to_datetime(asof["week_start"]).max()
        return self

    def predict(self, requests: Sequence[Request]) -> list[Forecast]:
        for hist, cutoff, _ in requests:
            self.requests.append((cutoff, pd.to_datetime(hist["week_start"]).max()))
        return [Forecast(np.zeros(len(t))) for _, _, t in requests]


def test_eval1_global_models_see_only_ended_weeks(panel: pd.DataFrame) -> None:
    cfg = parse_backtest_config(BT_CFG)
    origins = tuple(pd.date_range("2018-09-03", periods=4, freq="14D"))
    spy = _SpyModel()
    job = GlobalJob("flu", "spy", origins, ("AAA", "BBB", "CCC"))
    fc = run_global_job(job, panel, cfg, model=spy)
    assert spy.trained_on == origins[0] - WEEK
    assert len(spy.requests) == 12
    for cutoff, last in spy.requests:
        assert last == cutoff - WEEK
    assert len(fc) == 4 * 3 * cfg.horizons


@pytest.mark.baselines
@pytest.mark.parametrize("model", ["lightgbm", "lstm", "patchtst"])
def test_eval2_future_data_cannot_change_trained_models(panel: pd.DataFrame, model: str) -> None:
    """T-EVAL-2 for trained models: corrupting every week after the FIRST origin of a block
    (the training cutoff) can change nothing; later origins only see their own as-of data."""
    cfg = parse_backtest_config(BT_CFG)
    origins = tuple(pd.date_range("2019-06-03", periods=3, freq="14D"))
    job = GlobalJob("flu", model, origins, ("AAA", "BBB", "CCC"))
    a = run_global_job(job, panel, cfg)
    first = a[a["origin"] == origins[0]]
    b = run_global_job(job, _corrupt_from(panel, origins[0]), cfg)
    pd.testing.assert_frame_equal(first, b[b["origin"] == origins[0]])
    assert first["point"].notna().all()
    # changing the panel after the LAST origin changes nothing at all
    c = run_global_job(job, _corrupt_from(panel, origins[-1]), cfg)
    pd.testing.assert_frame_equal(a, c)
    assert (a["point"] >= 0).all()


def _echo_backend(contexts: list[np.ndarray], steps: int) -> np.ndarray:
    """Forecast for step s = last context value + 1000 * s (shows which step is read)."""
    last = np.array([c[np.isfinite(c)][-1] for c in contexts])
    return last[:, None] + 1000.0 * np.arange(1, steps + 1)[None, :]


def test_zero_shot_step_alignment_and_staleness(panel: pd.DataFrame) -> None:
    cfg = parse_backtest_config(BT_CFG)
    zs = ZeroShot("chronos", cfg.zero_shot, backend=_echo_backend)
    hist = panel[panel["location"] == "BBB"]
    cutoff = START + 32 * WEEK  # last visible week 31; weeks 30, 31 missing
    targets = pd.date_range(cutoff, periods=3, freq="7D")
    (fc,) = zs.predict([(hist[hist["week_start"] < cutoff], cutoff, targets)])
    last_obs = hist["target"].iloc[29]
    # the last observation is week 29, so the targets are steps 3, 4, 5 after it
    assert fc.point.tolist() == [last_obs + 3000, last_obs + 4000, last_obs + 5000]
    strict = ZeroShot("chronos", cfg.zero_shot, max_staleness_weeks=2, backend=_echo_backend)
    (stale,) = strict.predict([(hist[hist["week_start"] < cutoff], cutoff, targets)])
    assert np.isnan(stale.point).all() and "stale" in stale.note


def test_eval2_zero_shot(panel: pd.DataFrame) -> None:
    cfg = parse_backtest_config(BT_CFG)
    origins = tuple(pd.date_range("2019-01-07", periods=5, freq="7D"))
    job = GlobalJob("flu", "chronos", origins, ("AAA", "BBB", "CCC"))

    def model() -> ZeroShot:
        return ZeroShot("chronos", cfg.zero_shot, backend=_echo_backend)

    a = run_global_job(job, panel, cfg, model=model())
    b = run_global_job(job, _corrupt_from(panel, origins[-1]), cfg, model=model())
    pd.testing.assert_frame_equal(a, b)
    assert a["point"].notna().all()


def test_make_global_model_kinds() -> None:
    cfg = parse_backtest_config(BT_CFG)
    assert isinstance(make_global_model("flu", "chronos", cfg), ZeroShot)
    with pytest.raises(KeyError):
        make_global_model("flu", "naive", cfg)


# ---------------------------------------------------------------- end to end


@pytest.mark.baselines
def test_backtest_with_baselines_is_deterministic(panel: pd.DataFrame) -> None:
    cfg = parse_backtest_config(BT_CFG)
    fit_cfg = parse_fitting_config(FIT_CFG)
    fc = run_backtest(panel, cfg, fit_cfg, workers=1)
    n_origins = len(cfg.diseases["flu"].origins.cutoffs())
    assert len(fc) == 4 * 3 * n_origins * cfg.horizons
    for m in ["lightgbm", "lstm", "patchtst"]:
        sub = fc[fc["model"] == m]
        assert sub["point"].notna().all(), m
        rel = (sub["point"] - sub["observed"]).abs() / sub["observed"]
        assert rel.median() < 1.0, m  # learns something about a smooth seasonal series
    fc2 = run_backtest(panel, cfg, fit_cfg, workers=2)
    pd.testing.assert_frame_equal(fc, fc2)


@pytest.mark.baselines
def test_cli_models_keeps_saved_rows(
    panel: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = tmp_path / "proc"
    proc.mkdir()
    write_parquet(panel, proc / "panel.parquet")
    monkeypatch.setattr(paths, "DATA_PROCESSED", proc)
    bt_path, fit_path = tmp_path / "bt.yaml", tmp_path / "fit.yaml"
    bt_path.write_text(yaml.safe_dump(yaml.safe_load(yaml.safe_dump(BT_CFG))))
    fit_path.write_text(yaml.safe_dump(FIT_CFG))
    out = tmp_path / "out"
    base = ["backtest", "--config", str(bt_path), "--fit-config", str(fit_path)]
    args = [*base, "--out", str(out), "--no-figures"]
    assert cli.main([*args, "--models", "naive"]) == cli.EXIT_OK
    first = pd.read_csv(out / "forecasts.csv.gz")
    assert set(first["model"]) == {"naive"}
    assert cli.main([*args, "--models", "lightgbm"]) == cli.EXIT_OK
    both = pd.read_csv(out / "forecasts.csv.gz")
    assert set(both["model"]) == {"naive", "lightgbm"}
    assert len(both) == 2 * len(first)
    text = (out / "README.md").read_text()
    assert "lightgbm" in text
    assert cli.main([*args, "--models", "nope"]) == cli.EXIT_CONFIG
