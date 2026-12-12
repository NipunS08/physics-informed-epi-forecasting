"""Step 6: new inputs (variant emergence, humidity) and their leakage rules, neural ODE variants
(per-location training, location embedding, overrides), dev-only runs and ensembles."""

from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from helpers import seed
from stubs import NoNetworkSession
from test_physics_informed import BT_CFG, LOCS, WEEK, _corrupt_from, _covariates, _panel

from epiforecast.cli import _dev_only
from epiforecast.config.loader import ConfigError
from epiforecast.data.cache import RawCache
from epiforecast.data.sources import covariants as cv
from epiforecast.data.sources.weather import HumidityLoader, point_id, specific_humidity
from epiforecast.evaluation.backtest import (
    GlobalJob,
    make_global_model,
    ode_inputs_of,
    plan_jobs,
    run_backtest,
    run_global_job,
    with_covariates,
)
from epiforecast.evaluation.config import EnsembleConfig, parse_backtest_config
from epiforecast.evaluation.ensembles import ensemble_rows, with_ensembles
from epiforecast.fitting.config import load_fitting_config

# ---------------------------------------------------------------- variant emergence input


def _counts(n_periods: int = 20, new_from: int = 10) -> dict[str, list[object]]:
    """Clade A everywhere; clade B takes over from period `new_from` (half, then all)."""
    weeks = pd.date_range("2021-01-04", periods=n_periods, freq="14D")
    total = [100] * n_periods
    b = [0.0] * new_from + [50.0] + [100.0] * (n_periods - new_from - 1)
    a = [100.0 - x for x in b]
    return {
        "week": [w.strftime("%Y-%m-%d") for w in weeks],
        "total_sequences": total,
        "A": a,
        "B": b,
    }


def test_novel_share_counts_recently_emerged_clades() -> None:
    shares = cv.clade_shares(_counts())
    novel = cv.novel_share(shares)
    assert novel.iloc[: cv.REFERENCE_PERIODS].isna().all()  # no reference period yet
    assert (novel.iloc[cv.REFERENCE_PERIODS : 10] == 0).all()
    assert novel.iloc[10] == pytest.approx(0.5)  # B was absent 12 weeks earlier
    assert novel.iloc[11] == pytest.approx(1.0)
    # 6 periods after B took over, B is no longer "new"
    assert novel.iloc[10 + cv.REFERENCE_PERIODS + 1] == pytest.approx(0.0)


def test_novel_share_skips_periods_with_few_sequences() -> None:
    c = _counts()
    c["total_sequences"][10] = cv.MIN_SEQUENCES - 1  # type: ignore[index]
    novel = cv.novel_share(cv.clade_shares(c))
    assert np.isnan(novel.iloc[10])  # no value; the model's windows carry the last one on
    assert np.isnan(novel.iloc[10 + cv.REFERENCE_PERIODS])  # nor where it is the reference


def test_variant_share_is_placed_after_the_upload_lag() -> None:
    """A period starting on W ends on W + 2 weeks and is public 6 weeks later: no origin
    before W + 8 weeks may see it."""
    novel = cv.novel_share(cv.clade_shares(_counts()))
    placed = cv.place_by_availability(novel)
    w = novel.index[10]  # B first seen in the period starting on w
    first_week = placed.index[10]
    assert first_week == w + (cv.PERIOD_WEEKS + cv.PUBLICATION_LAG_WEEKS - 1) * WEEK
    first_visible_cutoff = first_week + WEEK  # a row is visible once its week has ended
    assert first_visible_cutoff == w + (cv.PERIOD_WEEKS + cv.PUBLICATION_LAG_WEEKS) * WEEK


def _covariants_cache(tmp_path):  # type: ignore[no-untyped-def]
    payload = {"countries": {"Brazil": _counts()}, "plotting_dates": {}}
    seed(tmp_path, cv.KEY, json.dumps(payload).encode(), cv.FILENAME)
    cache = RawCache(tmp_path, offline=True, session=NoNetworkSession())
    loader = cv.CoVariantsLoader()
    return loader, loader.fetch(cache, ["BRA"], {})


def test_covariants_loader_weekly_rows(tmp_path) -> None:  # type: ignore[no-untyped-def]
    loader, paths = _covariants_cache(tmp_path)
    df, _ = loader.load_covariates(
        paths,
        countries=["BRA"],
        start=date(2020, 1, 6),
        end=None,
        fields=["novel_share"],
        options={"as_of": pd.Timestamp("2022-06-27")},
    )
    assert list(df.columns) == ["location", "week_start", "novel_share"]
    assert (df["location"] == "BRA").all()
    weeks = pd.to_datetime(df["week_start"])
    assert (weeks.diff().dropna() == 2 * WEEK).all()  # one row per two-week period
    w = pd.Timestamp("2021-01-04") + 10 * 2 * WEEK
    lagged = w + 7 * WEEK
    s = df.set_index("week_start")["novel_share"]
    assert s[lagged - 2 * WEEK] == 0.0 and s[lagged] == pytest.approx(0.5)
    with pytest.raises(ConfigError, match="unsupported"):
        loader.load_covariates(
            paths,
            countries=["BRA"],
            start=date(2020, 1, 6),
            end=None,
            fields=["share"],
            options={"as_of": pd.Timestamp("2022-06-27")},
        )
    with pytest.raises(ConfigError, match="no CoVariants country name"):
        loader.load_covariates(
            paths,
            countries=["XXX"],
            start=date(2020, 1, 6),
            end=None,
            fields=["novel_share"],
            options={"as_of": pd.Timestamp("2022-06-27")},
        )


# ---------------------------------------------------------------- humidity input


def test_specific_humidity_formula() -> None:
    q = specific_humidity(pd.Series([20.0, 0.0]), pd.Series([1013.25, 1013.25]))
    # standard values: about 14.5 g/kg at a 20 C dew point and 3.8 g/kg at 0 C
    np.testing.assert_allclose(q, [14.5, 3.77], rtol=0.01)
    lower_p = specific_humidity(pd.Series([20.0]), pd.Series([780.0]))
    assert lower_p.iloc[0] > q.iloc[0]  # same vapour pressure, thinner air


def test_humidity_loader_weekly_mean(tmp_path) -> None:  # type: ignore[no-untyped-def]
    days = pd.date_range("2024-01-01", periods=14, freq="D")
    payload = {
        "daily": {
            "time": [d.strftime("%Y-%m-%d") for d in days],
            "dew_point_2m_mean": [10.0] * 7 + [20.0] * 7,
            "surface_pressure_mean": [1013.25] * 14,
        }
    }
    pid = point_id(-23.55, -46.63)
    seed(tmp_path, f"weather_humidity/{pid}", json.dumps(payload).encode(), f"{pid}.json")
    cache = RawCache(tmp_path, offline=True, session=NoNetworkSession())
    loader = HumidityLoader()
    pts = {"BRA": [(-23.55, -46.63, 1.0)]}
    paths = loader.fetch(cache, ["BRA"], {"weather_points": pts, "today": date(2024, 1, 20)})
    df, _ = loader.load_covariates(
        paths,
        countries=["BRA"],
        start=date(2024, 1, 1),
        end=None,
        fields=["specific_humidity"],
        options={"weather_points": pts, "as_of": pd.Timestamp("2024-01-08")},
    )
    expect = specific_humidity(pd.Series([10.0, 20.0]), pd.Series([1013.25, 1013.25]))
    np.testing.assert_allclose(df["specific_humidity"], expect)


# ---------------------------------------------------------------- neural ODE variants

VARIANTS = {
    "neural_ode_new": {"inputs": ["stringency_index", "people_vaccinated_per_100", "novel"]},
    "neural_ode_embed": {"location_embedding": 3},
    "neural_ode_local": {"per_location": True, "per_location_min_samples": 4},
    "neural_ode_big": {"hidden": 12, "context_weeks": 6, "seed": 3, "lr": 0.01},
}


def _cfg(**disease: object) -> object:
    raw = json.loads(json.dumps(BT_CFG))
    raw["diseases"]["covid"]["ode_variants"] = VARIANTS
    raw["diseases"]["covid"].update(disease)
    return parse_backtest_config(raw)


def _cov_with_novel() -> pd.DataFrame:
    cov = _covariates()
    cov["novel"] = np.where(cov["week_start"] < pd.Timestamp("2020-06-01"), 0.0, 0.7)
    cov["novel"] = cov["novel"] + 0.01 * np.arange(len(cov)) % 0.3
    return cov


@pytest.fixture(scope="module")
def panel6() -> pd.DataFrame:
    return with_covariates(_panel(), _cov_with_novel())


def _corrupt6(panel: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = _corrupt_from(panel, cutoff)
    out.loc[out["week_start"] + WEEK > cutoff, "novel"] = 55.0
    return out


def test_variant_config_validation() -> None:
    raw = json.loads(json.dumps(BT_CFG))
    raw["diseases"]["covid"]["ode_variants"] = {"bad_name": {}}
    with pytest.raises(ConfigError, match="neural_ode_"):
        parse_backtest_config(raw)
    raw["diseases"]["covid"]["ode_variants"] = {}
    raw["diseases"]["covid"]["models"] = ["naive", "neural_ode_missing"]
    with pytest.raises(ConfigError, match="unknown models"):
        parse_backtest_config(raw)
    raw = json.loads(json.dumps(BT_CFG))
    raw["ensembles"] = {"mix": {"members": ["naive", "neural_ode"]}}
    with pytest.raises(ConfigError, match="ens_"):
        parse_backtest_config(raw)


def test_make_global_model_variants() -> None:
    from epiforecast.physics_informed.neural_ode import NeuralODEModel, PerLocationNeuralODE

    cfg = _cfg()
    fit = load_fitting_config()
    new = make_global_model("covid", "neural_ode_new", cfg, fit)
    assert isinstance(new, NeuralODEModel) and new.inputs[-1] == "novel"
    assert ode_inputs_of("covid", cfg, "neural_ode_new") == new.inputs
    assert ode_inputs_of("covid", cfg, "neural_ode_embed") == ode_inputs_of("covid", cfg)
    emb = make_global_model("covid", "neural_ode_embed", cfg, fit)
    assert isinstance(emb, NeuralODEModel) and emb.location_embedding == 3
    local = make_global_model("covid", "neural_ode_local", cfg, fit)
    assert isinstance(local, PerLocationNeuralODE) and local.min_samples == 4
    big = make_global_model("covid", "neural_ode_big", cfg, fit)
    assert isinstance(big, NeuralODEModel)
    assert big.context_weeks == 6 and big.settings.seed == 3
    assert big.settings.neural_ode.hidden == 12 and big.settings.neural_ode.lr == 0.01
    assert big.settings.neural_ode.epochs == cfg.trained.neural_ode.epochs  # not overridden


def test_variants_run_through_plan_jobs_only_when_asked() -> None:
    cfg = _cfg()
    assert not any(getattr(j, "model", "").startswith("neural_ode_") for j in plan_jobs(cfg))
    jobs = plan_jobs(cfg, models=["naive", "neural_ode_local"])
    assert {getattr(j, "model", None) for j in jobs} >= {"neural_ode_local"}


@pytest.mark.torch
@pytest.mark.parametrize("variant", ["neural_ode_new", "neural_ode_embed", "neural_ode_local"])
def test_eval2_future_data_cannot_change_step6_variants(panel6: pd.DataFrame, variant: str) -> None:
    """T-EVAL-2 for every Step 6 variant: corrupting targets and every covariate (the new
    variant input included) after the training cutoff leaves the forecasts bit-identical."""
    cfg = _cfg()
    fit_cfg = load_fitting_config()
    origins = tuple(pd.date_range("2020-09-07", periods=3, freq="14D"))
    job = GlobalJob("covid", variant, origins, tuple(loc for loc, _, _ in LOCS))
    a = run_global_job(job, panel6, cfg, fit_cfg=fit_cfg)
    assert a["point"].notna().all() and (a["point"] >= 0).all()
    first = a[a["origin"] == origins[0]]
    b = run_global_job(job, _corrupt6(panel6, origins[0]), cfg, fit_cfg=fit_cfg)
    pd.testing.assert_frame_equal(first, b[b["origin"] == origins[0]])
    c = run_global_job(job, _corrupt6(panel6, origins[-1]), cfg, fit_cfg=fit_cfg)
    pd.testing.assert_frame_equal(a, c)


@pytest.mark.torch
def test_new_input_is_used(panel6: pd.DataFrame) -> None:
    cfg = _cfg()
    fit_cfg = load_fitting_config()
    job = GlobalJob("covid", "neural_ode_new", (pd.Timestamp("2020-09-07"),), ("AAA", "BBB"))
    a = run_global_job(job, panel6, cfg, fit_cfg=fit_cfg)
    changed = panel6.copy()
    changed["novel"] = 1.0 - changed["novel"]
    b = run_global_job(job, changed, cfg, fit_cfg=fit_cfg)
    assert not np.allclose(a["point"], b["point"])


@pytest.mark.torch
def test_per_location_model_sees_only_its_location(panel6: pd.DataFrame) -> None:
    """Changing another location's data leaves a per-location forecast unchanged (but would
    change the global model's)."""
    cfg = _cfg()
    fit_cfg = load_fitting_config()
    origins = (pd.Timestamp("2020-09-07"),)
    locs = tuple(loc for loc, _, _ in LOCS)
    changed = panel6.copy()
    other = changed["location"].astype(str) == "BBB"
    changed.loc[other, "target"] = changed.loc[other, "target"] * 3 + 1
    for model, same in (("neural_ode_local", True), ("neural_ode", False)):
        job = GlobalJob("covid", model, origins, locs)
        a = run_global_job(job, panel6, cfg, fit_cfg=fit_cfg)
        b = run_global_job(job, changed, cfg, fit_cfg=fit_cfg)
        keep = a["location"] == "AAA"
        assert np.allclose(a.loc[keep, "point"], b.loc[keep, "point"]) == same, model


@pytest.mark.torch
def test_location_embedding_handles_unseen_locations(panel6: pd.DataFrame) -> None:
    cfg = _cfg()
    fit_cfg = load_fitting_config()
    model = make_global_model("covid", "neural_ode_embed", cfg, fit_cfg)
    cutoff = pd.Timestamp("2020-09-07")
    asof = panel6[panel6["week_start"] + WEEK <= cutoff]
    trained_on = asof[asof["location"].astype(str) != "CCC"]
    pred = model.train(trained_on, cutoff)
    targets = pd.date_range(cutoff, periods=3, freq="7D")
    out = pred.predict([(asof[asof["location"].astype(str) == "CCC"], cutoff, targets)])
    assert np.isfinite(out[0].point).all()  # unseen location: zero embedding, still forecasts


# ---------------------------------------------------------------- dev-only runs


def test_dev_only_cuts_origins_before_dev_end() -> None:
    raw = json.loads(json.dumps(BT_CFG))
    raw["diseases"]["covid"]["dev_end"] = "2020-10-01"
    cfg = _dev_only(parse_backtest_config(raw))
    cut = cfg.diseases["covid"].origins.cutoffs()
    assert cut and max(cut) < pd.Timestamp("2020-10-01")
    full = parse_backtest_config(raw).diseases["covid"].origins.cutoffs()
    assert cut == [c for c in full if c < pd.Timestamp("2020-10-01")]
    assert not _dev_only(parse_backtest_config(BT_CFG)).diseases  # no dev_end: dropped


# ---------------------------------------------------------------- ensembles


def _fc() -> pd.DataFrame:
    origins = pd.date_range("2021-01-04", periods=40, freq="7D")
    rows = []
    rng = np.random.default_rng(0)
    for o in origins:
        for loc in ("AAA", "BBB"):
            for h in (1, 2):
                obs = 100.0 + rng.normal(0, 5)
                for m, bias in (("a", 1.0), ("b", 1.5), ("c", 3.0)):
                    if m == "c" and o == origins[5] and loc == "AAA":
                        continue  # one missing member point
                    rows.append(
                        {
                            "disease": "covid",
                            "location": loc,
                            "model": m,
                            "origin": o,
                            "horizon": h,
                            "target_week": o + (h - 1) * WEEK,
                            "point": obs * bias,
                            "fit_r2": np.nan,
                            "note": "",
                            "observed": obs,
                        }
                    )
    return pd.DataFrame(rows)


def test_equal_weight_ensemble_is_the_mean_where_all_members_exist() -> None:
    fc = _fc()
    ens = ensemble_rows(fc, "ens_ab", EnsembleConfig(members=["a", "b"]))
    wide = fc.pivot_table(index=["location", "origin", "horizon"], columns="model", values="point")
    got = ens.set_index(["location", "origin", "horizon"])["point"]
    np.testing.assert_allclose(got, ((wide["a"] + wide["b"]) / 2).loc[got.index])
    abc = ensemble_rows(fc, "ens_abc", EnsembleConfig(members=["a", "b", "c"]))
    assert len(abc) == len(ens) - 2  # the cell without c (both horizons) is gone
    assert ens["observed"].notna().all() and (ens["model"] == "ens_ab").all()
    assert ensemble_rows(fc, "ens_x", EnsembleConfig(members=["a", "zzz"])).empty


def test_inverse_error_weights_favour_the_better_member_and_use_only_the_past() -> None:
    fc = _fc()
    cfg = EnsembleConfig(members=["a", "c"], weights="inverse_error", min_errors=4)
    ens = ensemble_rows(fc, "ens_w", cfg).set_index(["location", "origin", "horizon"])
    first = fc["origin"].min()
    early = ens.xs(first, level="origin")["point"]
    late = ens.xs(fc["origin"].max(), level="origin")["point"]
    obs_late = fc[(fc["origin"] == fc["origin"].max()) & (fc["model"] == "a")]
    # no past errors at the first origin -> equal weights: mean of 1x and 3x = 2x
    obs_first = fc[(fc["origin"] == first) & (fc["model"] == "a")].set_index(
        ["location", "horizon"]
    )["observed"]
    np.testing.assert_allclose(early, 2.0 * obs_first.loc[early.index])
    # later: member a (exact) gets most weight, so the ensemble is close to observed
    rel = late.to_numpy() / obs_late.set_index(["location", "horizon"])["observed"].to_numpy()
    assert (rel < 1.6).all()
    # corrupting observations from an origin on leaves that origin's weights unchanged
    o = fc["origin"].unique()[20]
    bad = fc.copy()
    future = bad["target_week"] + WEEK > o
    bad.loc[future, "observed"] = bad.loc[future, "observed"] * 9
    again = ensemble_rows(bad, "ens_w", cfg).set_index(["location", "origin", "horizon"])
    np.testing.assert_allclose(
        again.xs(o, level="origin")["point"], ens.xs(o, level="origin")["point"]
    )


def test_with_ensembles_replaces_saved_rows() -> None:
    fc = _fc()
    ens = {"ens_ab": EnsembleConfig(members=["a", "b"])}
    once = with_ensembles(fc, ens)
    twice = with_ensembles(once, ens)
    pd.testing.assert_frame_equal(once, twice)
    assert (once["model"] == "ens_ab").sum() == len(ensemble_rows(fc, "ens_ab", ens["ens_ab"]))


@pytest.mark.torch
def test_backtest_runs_variants_with_covariates() -> None:
    cfg = _cfg(models=["naive", "neural_ode", "neural_ode_new", "neural_ode_local"])
    fc = run_backtest(_panel(), cfg, load_fitting_config(), covariates=_cov_with_novel())
    for m in ("neural_ode_new", "neural_ode_local"):
        assert fc.loc[fc["model"] == m, "point"].notna().all(), m


@pytest.mark.torch
def test_seed_average_is_the_mean_log_change(panel6: pd.DataFrame) -> None:
    import dataclasses

    cfg = _cfg()
    model = make_global_model("covid", "neural_ode", cfg, load_fitting_config())
    two = dataclasses.replace(model, n_seeds=2)
    s1 = dataclasses.replace(model, settings=model.settings.model_copy(update={"seed": 1}))
    cutoff = pd.Timestamp("2020-09-07")
    asof = panel6[panel6["week_start"] + WEEK <= cutoff]
    w = model._windows(asof, cutoff)
    assert not isinstance(w, str)
    avg = two._fit(w)(w)
    np.testing.assert_allclose(avg, (model._fit(w)(w) + s1._fit(w)(w)) / 2, rtol=1e-6, atol=1e-8)
