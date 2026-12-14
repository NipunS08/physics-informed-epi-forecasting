"""Physics-fit runner, report and CLI on a small synthetic panel (T-FIT-RUN-*)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml
from fitting_helpers import problem_for, synthetic_panel

from epiforecast import cli, paths
from epiforecast.data.panel import write_parquet
from epiforecast.fitting.config import parse_fitting_config
from epiforecast.fitting.report import summary_by_disease, write_report
from epiforecast.fitting.run import (
    outcomes_table,
    plan_jobs,
    run_fits,
    series_table,
    write_outputs,
)

CFG = {
    "schema_version": 1,
    "defaults": {"n_starts": 1, "max_nfev": 40, "min_ok_weeks": 6, "forecast_weeks": 2},
    "diseases": {
        "covid": {
            "countries": ["AAA", "BBB"],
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
            "windows": [{"name": "first", "start": "2020-03-02", "end": "2020-05-18"}],
            "rolling": {"start": "2020-03-02", "end": "2020-07-20", "weeks": 8, "step": 8},
        }
    },
}
TRUTH = {"beta": 0.3, "rho": 0.2, "y0_infected": 1e-4, "y0_immune": 0.05}


@pytest.fixture(scope="module")
def panel() -> pd.DataFrame:
    p = problem_for("covid")
    a, _ = synthetic_panel(p, TRUTH, n_weeks=24, location="AAA")
    b, _ = synthetic_panel(
        p,
        {**TRUTH, "beta": 0.25},
        n_weeks=24,
        location="BBB",
        missing=(*range(0, 24, 2), 1, 3, 5, 7),
    )
    return pd.concat([a, b], ignore_index=True)


def test_plan_jobs_filters() -> None:
    cfg = parse_fitting_config(CFG)
    jobs = plan_jobs(cfg, ["covid"])
    assert [(j.location, j.window.name) for j in jobs][:3] == [
        ("AAA", "first"),
        ("AAA", "r2020-03-02"),
        ("AAA", "r2020-04-27"),
    ]
    assert len(jobs) == 2 * 3
    assert len(plan_jobs(cfg, ["covid"], countries=["BBB"], windows=["first"])) == 1
    with pytest.raises(KeyError, match="no fitting settings"):
        plan_jobs(cfg, ["flu"])


def test_run_fits_table_series_and_report(panel: pd.DataFrame, tmp_path: Path) -> None:
    """T-FIT-RUN-1: run, tabulate, write CSVs and the markdown report with figures; a window
    with too few usable weeks is reported as skipped, not raised."""
    cfg = parse_fitting_config(CFG)
    jobs = plan_jobs(cfg, ["covid"])
    outcomes = run_fits(panel, jobs, cfg, workers=1)
    assert len(outcomes) == len(jobs)
    errors = [o for o in outcomes if o.error]
    assert errors and all(o.job.location == "BBB" for o in errors)
    table = outcomes_table(outcomes)
    ok = table[table["error"].isna()]
    assert {"p_beta", "p_rho", "r0", "r2_log", "fc_mae", "naive_mae"} <= set(table.columns)
    assert (ok["r0"] > 0).all()
    first = outcomes[0]
    assert first.forecast is not None and len(first.forecast) == 2
    assert first.forecast["observed"].notna().all()  # weeks after the window exist
    series = series_table(outcomes)
    assert set(series["kind"]) == {"fit", "forecast"}
    tpath, spath = write_outputs(outcomes, tmp_path)
    assert tpath.is_file() and spath.is_file()
    summ = summary_by_disease(table)
    assert set(summ["kind"]) == {"rolling", "multi-season"}
    md = write_report(table, pd.read_csv(spath, parse_dates=["week_start"]), tmp_path / "R.md")
    text = md.read_text()
    assert "## Skipped windows" in text and "## covid" in text
    assert (tmp_path / "figures" / "covid_rolling.png").is_file()
    assert (tmp_path / "figures" / "covid_multi-season.png").is_file()


def test_run_fits_parallel_matches_serial(panel: pd.DataFrame) -> None:
    cfg = parse_fitting_config(CFG)
    jobs = plan_jobs(cfg, ["covid"], countries=["AAA"], windows=["first"])
    serial = run_fits(panel, jobs, cfg, workers=1)
    parallel = run_fits(panel, jobs, cfg, workers=2)
    assert serial[0].result is not None and parallel[0].result is not None
    assert serial[0].result.params == parallel[0].result.params


def test_cli_fit(panel: pd.DataFrame, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """T-FIT-RUN-2: `epiforecast fit` reads the processed panel and writes the report."""
    proc = tmp_path / "processed"
    proc.mkdir()
    write_parquet(panel, proc / "panel.parquet")
    cfg_path = tmp_path / "fitting.yaml"
    cfg_path.write_text(yaml.safe_dump(CFG))
    monkeypatch.setattr(paths, "DATA_PROCESSED", proc)
    out = tmp_path / "fits"
    code = cli.main(
        [
            "fit",
            "--diseases",
            "covid",
            "--countries",
            "AAA",
            "--windows",
            "first",
            "--config",
            str(cfg_path),
            "--out",
            str(out),
        ]
    )
    assert code == cli.EXIT_OK
    assert (out / "README.md").is_file() and (out / "fits.csv").is_file()
    monkeypatch.setattr(paths, "DATA_PROCESSED", tmp_path / "missing")
    assert cli.main(["fit", "--config", str(cfg_path)]) == cli.EXIT_SCHEMA
