"""Cross-disease transfer: the shared neural ODE (shared outputs, mixed-disease training),
leave-one- disease-out jobs, few-shot adaptation, and their leakage rules (no week after the origin
from ANY disease; a left-out disease never trains the model; few-shot sees only its short
history)."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest
from test_physics_informed import LOCS, START, WEEK

from epiforecast.config.loader import ConfigError, load_disease_config
from epiforecast.data.schema import coerce_observations
from epiforecast.evaluation.backtest import (
    GlobalJob,
    as_of,
    make_global_model,
    plan_jobs,
    run_backtest,
    run_global_job,
    train_diseases,
    with_covariates,
)
from epiforecast.evaluation.config import NeuralODEConfig, ZeroShotConfig, parse_backtest_config
from epiforecast.evaluation.learned import ZeroShot
from epiforecast.evaluation.windows import training_windows
from epiforecast.fitting.config import load_fitting_config
from epiforecast.physics_informed.cross_disease import (
    ROLES,
    TruncatedZeroShot,
    compartment_roles,
    make_xd_net,
    train_mixed,
    truncate_history,
)
from epiforecast.physics_informed.spec import ode_spec

DISEASES = ("covid", "flu", "dengue")
TINY = {"epochs": 2, "batch_size": 32, "min_steps": 6, "max_steps": 12, "hidden": 8}
INPUTS = ["temperature_c", "specific_humidity_gkg", "rainfall_mm"]
COUNTRIES = [loc for loc, _, _ in LOCS]


def _disease(name: str, origins: dict[str, object]) -> dict[str, object]:
    return {
        "countries": COUNTRIES,
        "fit_weeks": 12,
        "context_weeks": 8,
        "refit_weeks": 6,
        "origins": origins,
        "models": ["naive"],
    }


ORIGINS = {"start": "2020-09-07", "end": "2020-10-19", "step": 2}
XD_CFG = {
    "schema_version": 1,
    "horizons": 3,
    "intervals": {"levels": [0.5], "calibration_weeks": 52, "min_errors": 3},
    "trained": {"min_train_samples": 5, "neural_ode": TINY},
    "cross_disease": {
        "context_weeks": 8,
        "n_seeds": 1,
        "cache_dir": None,
        "models": {
            "xd_single": {"train": "self"},
            "xd_lodo": {"train": "others"},
            "xd_joint": {"train": "all", "disease_embedding": 2, "location_embedding": 2},
            "xd_lodo_direct": {"train": "others", "kind": "direct"},
            "xd_lodo_cases": {"train": "others", "inputs": []},
            "xd_few_tune": {
                "train": "others",
                "diseases": ["dengue"],
                "few_shot": {"history_weeks": 10, "finetune_steps": 5},
            },
            "xd_few_zero": {
                "train": "others",
                "diseases": ["dengue"],
                "few_shot": {"history_weeks": 10, "finetune_steps": 0},
            },
            "xd_few_scratch": {
                "train": "self",
                "diseases": ["dengue"],
                "few_shot": {"history_weeks": 10},
            },
        },
    },
    "diseases": {d: _disease(d, ORIGINS) for d in DISEASES},
}


def _panel(n_weeks: int = 60) -> pd.DataFrame:
    rows = []
    weeks = pd.date_range(START, periods=n_weeks, freq="7D")
    for k, d in enumerate(DISEASES):
        for j, (loc, scale, pop) in enumerate(LOCS):
            t = np.arange(n_weeks)
            y = scale * (k + 1) * np.exp(1.2 * np.sin(2 * np.pi * t / (20 + 6 * k) + j))
            for w, v in zip(weeks, y, strict=True):
                rows.append(
                    {
                        "disease": d,
                        "location": loc,
                        "week_start": w,
                        "target": float(round(v)),
                        "quality_flag": "ok",
                        "population": pop,
                        "iso_year": w.isocalendar().year,
                        "iso_week": w.isocalendar().week,
                        "target_name": "cases",
                        "denominator": np.nan,
                        "source": "synthetic",
                        "source_version": "test",
                    }
                )
    return coerce_observations(pd.DataFrame(rows))


def _covariates(n_weeks: int = 60) -> pd.DataFrame:
    weeks = pd.date_range(START, periods=n_weeks, freq="7D")
    t = np.arange(n_weeks)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "location": loc,
                    "week_start": weeks,
                    "temperature_c": 20 + 5 * np.sin(t / 8 + j),
                    "specific_humidity_gkg": 10 + 3 * np.cos(t / 8 + j),
                    "rainfall_mm": 3 + 2 * np.sin(t / 5 + j) ** 2,
                }
            )
            for j, (loc, _, _) in enumerate(LOCS)
        ],
        ignore_index=True,
    )


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    return with_covariates(_panel(), _covariates())


@pytest.fixture(scope="module")
def specs() -> dict[str, object]:
    fit = load_fitting_config()
    return {d: ode_spec(load_disease_config(d), fit.diseases[d].initial_state) for d in DISEASES}


def _corrupt_from(panel: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    out = panel.copy()
    future = out["week_start"] + WEEK > cutoff
    out.loc[future, "target"] = out.loc[future, "target"] * 50 + 13
    for c in INPUTS:
        out.loc[future, c] = -999.0
    return out


# ---------------------------------------------------------------- config and jobs


def test_cross_config_validation() -> None:
    cfg = parse_backtest_config(XD_CFG)
    assert "xd_lodo" in cfg.known_models("covid")
    assert "xd_few_tune" not in cfg.known_models("covid")  # dengue only
    assert train_diseases(cfg, "flu", "xd_lodo") == ("covid", "dengue")
    assert train_diseases(cfg, "flu", "xd_joint") == DISEASES
    assert train_diseases(cfg, "flu", "xd_single") == ("flu",)
    for bad in (
        {"bad_name": {"train": "self"}},
        {"xd_x": {"train": "all", "few_shot": {"history_weeks": 8}}},
        {"xd_x": {"kind": "chronos"}},
        {"xd_x": {"diseases": ["measles"]}},
    ):
        data = copy.deepcopy(XD_CFG)
        data["cross_disease"]["models"] = bad  # type: ignore[index]
        with pytest.raises(ConfigError):
            parse_backtest_config(data)


def test_plan_jobs_give_cross_models_their_source_diseases() -> None:
    cfg = parse_backtest_config(XD_CFG)
    jobs = plan_jobs(cfg, models=["xd_lodo", "xd_single", "xd_few_tune"])
    lodo = [j for j in jobs if isinstance(j, GlobalJob) and j.model == "xd_lodo"]
    assert {j.disease for j in lodo} == set(DISEASES)
    covid = next(j for j in lodo if j.disease == "covid")
    assert [d for d, _ in covid.sources] == ["flu", "dengue"]
    assert all(not j.sources for j in jobs if isinstance(j, GlobalJob) and j.model == "xd_single")
    assert {j.disease for j in jobs if isinstance(j, GlobalJob) and j.model == "xd_few_tune"} == {
        "dengue"
    }
    assert not plan_jobs(cfg, models=["naive"]) or all(
        not isinstance(j, GlobalJob) for j in plan_jobs(cfg, models=["naive"])
    )


# ---------------------------------------------------------------- the shared network


def test_compartment_roles(specs: dict[str, object]) -> None:
    covid = compartment_roles(specs["covid"])  # type: ignore[arg-type]
    assert covid.argmax(axis=1).tolist() == [0, 1, 2, 3]  # S E I R
    flu = compartment_roles(specs["flu"])  # type: ignore[arg-type]
    assert flu.sum(axis=0)[ROLES.index("E")] == 0  # SIRS: no exposed compartment
    dengue = compartment_roles(specs["dengue"])  # type: ignore[arg-type]
    names = specs["dengue"].model.compartment_names  # type: ignore[attr-defined]
    for i, n in enumerate(names):
        assert ROLES[int(dengue[i].argmax())] == n[0]
    assert (dengue.sum(axis=1) == 1).all()


def _x(n: int, length: int, n_seq: int, ode: list[int], seed: int = 0) -> object:
    import torch

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, length, n_seq + 3, generator=g, dtype=torch.float64) * 0.3
    x[:, :, -3:] = 0.0
    x[:, :, -1] = torch.as_tensor(ode, dtype=torch.float64)[:, None]
    return x


@pytest.mark.torch
def test_zero_outputs_keep_incidence_flat_for_every_disease(specs: dict[str, object]) -> None:
    """With g = 0 and no state offsets (what the net starts near), weekly incidence stays
    flat at EVERY horizon for every disease (no built-in transient, e.g. for dengue whose
    prior has no exposed or infectious hosts), so an untrained model forecasts like naive."""
    import torch

    by_index = {i + 1: specs[d] for i, d in enumerate(DISEASES)}
    net = make_xd_net(by_index, 4, (1, 2, 3, 4), 8)  # type: ignore[arg-type]
    with torch.no_grad():
        net.state_head.weight.zero_()
        net.beta_net[-1].weight.zero_()
        for k in by_index:
            out = net(_x(5, 6, 4, [k] * 5))
            assert torch.isfinite(out).all()
            assert out.abs().max() < 0.035


@pytest.mark.torch
def test_mixed_batch_equals_per_disease_batches(specs: dict[str, object]) -> None:
    import torch

    by_index = {i + 1: specs[d] for i, d in enumerate(DISEASES)}
    torch.manual_seed(0)
    net = make_xd_net(by_index, 4, (1, 2, 3), 8)  # type: ignore[arg-type]
    with torch.no_grad():  # move away from the flat start so outputs differ by disease
        for p in net.parameters():
            p.add_(0.3 * torch.randn_like(p))
    ode = [1, 3, 2, 3, 1, 2]
    x = _x(6, 5, 4, ode, seed=1)
    with torch.no_grad():
        mixed = net(x)
        for k in (1, 2, 3):
            rows = [i for i, v in enumerate(ode) if v == k]
            torch.testing.assert_close(mixed[rows], net(x[rows]))
    assert not torch.allclose(mixed[0], mixed[1])


@pytest.mark.torch
def test_train_mixed_gives_each_disease_the_same_steps() -> None:
    import torch

    seen: list[int] = []

    class Probe(torch.nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x: object) -> object:
            seen.append(int(x[0, -1, -1]))  # type: ignore[index]
            assert (x[:, -1, -1] == x[0, -1, -1]).all()  # type: ignore[index]  # one disease
            return self.w.expand(len(x), 2)  # type: ignore[arg-type]

    groups = np.array([1.0] * 200 + [2.0] * 20 + [3.0] * 50)
    x = np.zeros((len(groups), 3, 2))
    x[:, :, -1] = groups[:, None]
    cfg = NeuralODEConfig(epochs=1, batch_size=8, min_steps=30, max_steps=30)
    train_mixed(Probe(), x, np.zeros((len(groups), 2)), groups, cfg, seed=0, clip_grad=None)
    assert len(seen) == 30
    assert {k: seen.count(k) for k in (1, 2, 3)} == {1: 10, 2: 10, 3: 10}


# ---------------------------------------------------------------- leakage


@pytest.mark.torch
@pytest.mark.parametrize("model", ["xd_lodo", "xd_joint"])
def test_eval2_no_disease_leaks_future_data(panel: pd.DataFrame, model: str) -> None:
    """Corrupting targets and inputs of EVERY disease after the training origin leaves the
    first origin's forecasts bit-identical, and after the last origin, all of them."""
    cfg = parse_backtest_config(XD_CFG)
    fit_cfg = load_fitting_config()
    origins = tuple(pd.date_range("2020-09-07", periods=3, freq="14D"))
    job = next(
        j for j in plan_jobs(cfg, diseases=["covid"], models=[model]) if isinstance(j, GlobalJob)
    )
    job = GlobalJob("covid", model, origins, job.countries, job.sources)
    a = run_global_job(job, panel, cfg, fit_cfg=fit_cfg)
    first = a[a["origin"] == origins[0]]
    assert first["point"].notna().all() and (a["point"] >= 0).all()
    assert set(a["location"]) == set(COUNTRIES) and len(a) == 3 * 3 * len(COUNTRIES)
    b = run_global_job(job, _corrupt_from(panel, origins[0]), cfg, fit_cfg=fit_cfg)
    pd.testing.assert_frame_equal(first, b[b["origin"] == origins[0]])
    c = run_global_job(job, _corrupt_from(panel, origins[-1]), cfg, fit_cfg=fit_cfg)
    pd.testing.assert_frame_equal(a, c)


@pytest.mark.torch
def test_left_out_disease_never_trains_the_model(panel: pd.DataFrame) -> None:
    """The leave-one-out model is the same whether or not the target's history is in the
    training data; only its own forecast context is read."""
    cfg = parse_backtest_config(XD_CFG)
    fit_cfg = load_fitting_config()
    cutoff = pd.Timestamp("2020-09-07")
    model = make_global_model("covid", "xd_lodo", cfg, fit_cfg)
    asof = as_of(panel, cutoff)
    without = asof[asof["disease"] != "covid"]
    covid = panel[panel["disease"] == "covid"]
    reqs = [
        (as_of(g, cutoff), cutoff, pd.date_range(cutoff, periods=3, freq="7D"))
        for _, g in covid.groupby("location", observed=True)
    ]
    a = model.train(asof, cutoff).predict(reqs)
    b = model.train(without, cutoff).predict(reqs)
    for fa, fb in zip(a, b, strict=True):
        np.testing.assert_array_equal(fa.point, fb.point)
        assert np.isfinite(fa.point).all()
    # the single-disease model, by contrast, does learn from the target's history
    single = make_global_model("covid", "xd_single", cfg, fit_cfg)
    assert single.train(without, cutoff).predict(reqs)[0].note.startswith("only 0")


@pytest.mark.torch
@pytest.mark.parametrize("model", ["xd_few_tune", "xd_few_zero", "xd_few_scratch"])
def test_few_shot_sees_only_its_short_history(panel: pd.DataFrame, model: str) -> None:
    """Changing the target's weeks older than `history_weeks` before each origin changes
    nothing; the forecasts exist and are non-negative."""
    cfg = parse_backtest_config(XD_CFG)
    fit_cfg = load_fitting_config()
    origins = tuple(pd.date_range("2020-09-07", periods=2, freq="14D"))
    sources = (("covid", tuple(COUNTRIES)), ("flu", tuple(COUNTRIES)))
    job = GlobalJob(
        "dengue", model, origins, tuple(COUNTRIES), () if "scratch" in model else sources
    )
    a = run_global_job(job, panel, cfg, fit_cfg=fit_cfg)
    assert a["point"].notna().all() and (a["point"] >= 0).all()
    old = panel.copy()
    first_seen = origins[0] - WEEK * 10  # history_weeks = 10 before the first origin
    mask = (old["disease"] == "dengue") & (old["week_start"] < first_seen)
    old.loc[mask, "target"] = old.loc[mask, "target"] * 7 + 5
    b = run_global_job(job, old, cfg, fit_cfg=fit_cfg)
    pd.testing.assert_frame_equal(a, b)


def test_truncate_history_and_truncated_zero_shot(panel: pd.DataFrame) -> None:
    cutoff = pd.Timestamp("2020-09-07")
    g = as_of(panel[(panel["disease"] == "flu") & (panel["location"] == "AAA")], cutoff)
    short = truncate_history(g, cutoff, 6)
    assert len(short) == 6 and short["week_start"].max() == cutoff - WEEK
    lengths: list[int] = []

    def backend(contexts: list[np.ndarray], steps: int) -> np.ndarray:
        lengths.extend(len(c) for c in contexts)
        return np.ones((len(contexts), steps))

    zs = TruncatedZeroShot(ZeroShot("chronos", ZeroShotConfig(), backend=backend), 6)
    fc = zs.train(g, cutoff).predict([(g, cutoff, pd.date_range(cutoff, periods=3, freq="7D"))])
    assert lengths == [6] and np.allclose(fc[0].point, 1.0)


@pytest.mark.torch
def test_pretrained_nets_are_cached(panel: pd.DataFrame, tmp_path: object) -> None:
    data = copy.deepcopy(XD_CFG)
    data["cross_disease"]["cache_dir"] = str(tmp_path)  # type: ignore[index]
    cfg = parse_backtest_config(data)
    fit_cfg = load_fitting_config()
    origins = (pd.Timestamp("2020-09-07"),)
    sources = (("flu", tuple(COUNTRIES)), ("dengue", tuple(COUNTRIES)))
    job = GlobalJob("covid", "xd_lodo", origins, tuple(COUNTRIES), sources)
    a = run_global_job(job, panel, cfg, fit_cfg=fit_cfg)
    assert len(list(tmp_path.glob("*.pt"))) == 1  # type: ignore[attr-defined]
    b = run_global_job(job, panel, cfg, fit_cfg=fit_cfg)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.torch
def test_backtest_runs_the_cross_models(panel: pd.DataFrame) -> None:
    cfg = parse_backtest_config(XD_CFG)
    fit_cfg = load_fitting_config()
    fc = run_backtest(
        _panel(),
        cfg,
        fit_cfg,
        covariates=_covariates(),
        models=["naive", "xd_single", "xd_lodo", "xd_lodo_direct", "xd_lodo_cases"],
        diseases=["flu", "dengue"],
    )
    assert set(fc["model"]) == {"naive", "xd_single", "xd_lodo", "xd_lodo_direct", "xd_lodo_cases"}
    assert set(fc["disease"]) == {"flu", "dengue"}
    assert fc[fc["model"] != "naive"]["point"].notna().all()


def test_training_windows_of_one_disease(panel: pd.DataFrame) -> None:
    """A mixed as-of panel is split by disease before windows are cut (no series mixing)."""
    cutoff = pd.Timestamp("2020-09-07")
    asof = as_of(panel, cutoff)
    one = training_windows(
        asof[asof["disease"] == "flu"], cutoff - WEEK, 8, (1, 2), covariates=INPUTS
    )
    assert len(one) > 0 and one.z is not None and one.z.shape[-1] == 3


def test_cross_disease_tables_rel_mae_and_bootstrap() -> None:
    from epiforecast.evaluation import cross_disease_results

    rng = np.random.default_rng(0)
    rows = []
    origins = pd.date_range("2021-01-04", periods=40, freq="7D")
    for loc in ("AAA", "BBB"):
        for o in origins:
            for m, scale in (("naive", 1.0), ("a", 0.5), ("b", 0.5), ("c", 0.25)):
                rows.append(
                    {
                        "disease": "covid",
                        "location": loc,
                        "origin": o,
                        "horizon": 1,
                        "model": m,
                        "abs_err": scale * (1 + rng.random()),
                    }
                )
    fc = pd.DataFrame(rows)
    fc.loc[(fc["model"] == "c") & (fc["origin"] == origins[0]), "abs_err"] = np.nan
    c = cross_disease_results.common(fc.dropna(), "covid", ["a", "c"])
    assert c["origin"].min() == origins[1]  # the cell c lacks is dropped for every model
    w = cross_disease_results._wide(cross_disease_results.common(fc, "covid", ["a", "b"]))
    assert 0.3 < cross_disease_results.rel_mae(w, "a") < 0.7
    p, lo, hi = cross_disease_results.bootstrap_ratio(w, "a", "a", block=4, draws=50)
    assert p == pytest.approx(1.0) and lo == pytest.approx(1.0) and hi == pytest.approx(1.0)
    p, lo, hi = cross_disease_results.bootstrap_ratio(w, "a", "b", block=4, draws=200)
    assert lo < p < hi
