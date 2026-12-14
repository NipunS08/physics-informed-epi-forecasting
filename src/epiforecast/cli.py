"""Command-line entry points: build-data, coverage, show-model, fit, backtest (thin wrappers)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import requests

from epiforecast import paths
from epiforecast.config.loader import (
    ConfigError,
    config_hash,
    load_all_diseases,
    load_countries,
    load_disease_config,
)
from epiforecast.data.cache import CacheIntegrityError, DownloadError, RawCache

EXIT_OK, EXIT_CONFIG, EXIT_SCHEMA, EXIT_NETWORK = 0, 2, 3, 4


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="epiforecast", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build-data", help="build panel.parquet and covariates.parquet")
    b.add_argument("--diseases", nargs="+", default=["covid", "flu", "dengue"])
    b.add_argument("--offline", action="store_true", help="use the raw cache only")
    b.add_argument("--refresh", action="store_true", help="download a new raw snapshot")
    b.add_argument("--out", type=Path, default=None, help="output dir (default data/processed)")
    c = sub.add_parser("coverage", help="write the coverage report")
    c.add_argument("--out", type=Path, default=Path("reports/coverage.md"))
    c.add_argument("--discover", action="store_true", help="scan every country in each source")
    c.add_argument("--offline", action="store_true")
    c.add_argument("--min-weeks", type=int, default=104)
    c.add_argument("--max-missing-share", type=float, default=0.2)
    s = sub.add_parser("show-model", help="print a disease model's equations and parameters")
    s.add_argument("disease")
    f = sub.add_parser("fit", help="fit the physics-only models (Step 2) and write the report")
    f.add_argument("--diseases", nargs="+", default=["covid", "flu", "dengue"])
    f.add_argument("--countries", nargs="+", default=None, help="subset of fitting.yaml countries")
    f.add_argument("--windows", nargs="+", default=None, help="window names (e.g. pre_covid)")
    f.add_argument("--config", type=Path, default=None, help="fitting YAML (default configs/)")
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--out", type=Path, default=Path("reports/fits"))
    f.add_argument("--no-report", action="store_true", help="write the CSVs only")
    bt = sub.add_parser("backtest", help="rolling-origin backtest (Step 3) and its report")
    bt.add_argument("--diseases", nargs="+", default=None, help="subset of backtest.yaml diseases")
    bt.add_argument("--countries", nargs="+", default=None)
    bt.add_argument("--config", type=Path, default=None, help="backtest YAML (default configs/)")
    bt.add_argument("--fit-config", type=Path, default=None, help="fitting YAML for physics")
    bt.add_argument("--workers", type=int, default=1)
    bt.add_argument("--out", type=Path, default=Path("reports/backtest"))
    bt.add_argument(
        "--rescore", action="store_true", help="re-score <out>/forecasts.csv.gz without refitting"
    )
    bt.add_argument("--no-figures", action="store_true")
    bt.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="run only these models and keep every other row of <out>/forecasts.csv.gz",
    )
    bt.add_argument(
        "--dev-only",
        action="store_true",
        help="only origins before each disease's dev_end (Step 6 tuning; use another --out)",
    )
    bt.add_argument(
        "--test-only",
        action="store_true",
        help="only origins on or after each disease's dev_end (training origins as a full run)",
    )
    bt.add_argument(
        "--reporting-lag",
        type=int,
        default=None,
        help="override reporting_lag_weeks: withhold this many most recent weeks at every origin",
    )
    bt.add_argument(
        "--ablations",
        nargs="*",
        default=None,
        help="add the models of these Step 8 ablations (none listed = every ablation) to --models",
    )
    bt.add_argument(
        "--job-cache",
        type=Path,
        default=None,
        help="save each trained model's forecasts here as it finishes; a rerun resumes from them",
    )
    return p


def _build_data(args: argparse.Namespace) -> int:
    from epiforecast.data.panel import build_panel

    diseases = load_all_diseases(args.diseases)
    registry = load_countries()
    cache = RawCache(offline=args.offline)
    art = build_panel(
        diseases,
        registry,
        cache=cache,
        out_dir=args.out or paths.DATA_PROCESSED,
        refresh=args.refresh,
    )
    m = art.metadata
    print(f"as_of: {m['as_of']}")
    print(f"{'disease':<10} {'rows':>7}  {'locations':<40} week range")
    for d in sorted(m["row_counts"]):
        locs = ",".join(m["locations"][d])
        wr = " → ".join(m["week_range"][d])
        print(f"{d:<10} {m['row_counts'][d]:>7}  {locs:<40} {wr}")
    print("drops:")
    for src, counts in m["drops"].items():
        print(f"  {src}: " + (", ".join(f"{k}={v}" for k, v in counts.items()) or "none"))
    for w in m["warnings"]:
        print(f"warning: {w}")
    print(f"wrote {art.observations_path.parent}")
    return EXIT_OK


def _coverage(args: argparse.Namespace) -> int:
    from epiforecast.data.coverage import discover_observations, write_coverage_report
    from epiforecast.data.panel import read_observations

    cache = RawCache(offline=args.offline)
    kwargs = {"min_weeks": args.min_weeks, "max_missing_share": args.max_missing_share}
    if args.discover:
        obs = discover_observations(load_all_diseases(), cache=cache)
        out = (
            args.out
            if args.out.name != "coverage.md"
            else args.out.with_name("coverage_discovery.md")
        )
        snaps = [f"{e.key}: {e.relpath} sha256={e.sha256[:12]}" for e in cache.entries()]
        write_coverage_report(
            obs,
            out,
            snapshot_ids=snaps,
            title="Coverage discovery (all countries per source)",
            note="Generated by `epiforecast coverage --discover`. Every ISO3 code each source "
            "offers was loaded, not just the configured countries.",
            **kwargs,
        )
    else:
        panel_path = paths.DATA_PROCESSED / "panel.parquet"
        if not panel_path.is_file():
            print(f"error: {panel_path} not found; run `make data` first", file=sys.stderr)
            return EXIT_SCHEMA
        obs = read_observations(panel_path)
        snaps = [f"{e.key}: {e.relpath} sha256={e.sha256[:12]}" for e in cache.entries()]
        out = args.out
        write_coverage_report(
            obs,
            out,
            snapshot_ids=snaps,
            title="Data coverage report (configured countries)",
            note="Generated by `make coverage` from `data/processed/panel.parquet`.",
            **kwargs,
        )
    print(f"wrote {out}")
    return EXIT_OK


def _show_model(args: argparse.Namespace) -> int:
    from epiforecast.models import build_model

    cfg = load_disease_config(args.disease)
    model = build_model(cfg.model)
    print(f"disease: {cfg.disease}   config_hash: {config_hash(cfg)}")
    print(model.describe())
    print(
        f"\n{len(model.compartment_names)} compartments + {len(model.counter_names)} counter(s), "
        f"{model.n_transitions} transitions"
    )
    print("\nparameters:")
    print(f"  {'name':<14}{'init':>10}{'lower':>10}{'upper':>10}  {'free':<5} {'log':<5} unit")
    for name, p in cfg.model.parameters.items():
        print(
            f"  {name:<14}{p.init:>10.4g}{p.lower:>10.4g}{p.upper:>10.4g}  "
            f"{'no' if p.fixed else 'yes':<5} {'yes' if p.log_scale else 'no':<5} {p.unit}"
        )
    obs = cfg.observation
    print(
        f"\nobservation: {obs.target_name} = {obs.reporting_rate} · N[{obs.group}] · "
        f"weekly Δ{obs.counter}"
    )
    return EXIT_OK


def _fit(args: argparse.Namespace) -> int:
    from epiforecast.data.panel import read_observations
    from epiforecast.fitting.config import load_fitting_config
    from epiforecast.fitting.report import write_report
    from epiforecast.fitting.run import outcomes_table, plan_jobs, run_fits, write_outputs

    cfg = load_fitting_config(args.config)
    panel_path = paths.DATA_PROCESSED / "panel.parquet"
    if not panel_path.is_file():
        print(f"error: {panel_path} not found; run `make data` first", file=sys.stderr)
        return EXIT_SCHEMA
    panel = read_observations(panel_path)
    jobs = plan_jobs(cfg, args.diseases, args.countries, args.windows)
    print(f"{len(jobs)} fits on {args.workers} worker(s)")
    outcomes = run_fits(panel, jobs, cfg, workers=args.workers)
    tpath, spath = write_outputs(outcomes, args.out)
    print(f"wrote {tpath} and {spath}")
    for o in outcomes:
        if o.error:
            print(f"skipped {o.job.disease} {o.job.location} {o.job.window.name}: {o.error}")
    if not args.no_report:
        import pandas as pd

        meta = paths.DATA_PROCESSED / "panel_metadata.json"
        header = (
            "Generated by `epiforecast fit` from `data/processed/panel.parquet`"
            + (f" (metadata: `{meta.name}`)" if meta.is_file() else "")
            + " with `configs/fitting.yaml`. Fits are deterministic for a given config seed."
        )
        md = write_report(
            outcomes_table(outcomes),
            pd.read_csv(spath, parse_dates=["week_start"]),
            args.out / "README.md",
            header=header,
        )
        print(f"wrote {md}")
    return EXIT_OK


def _backtest(args: argparse.Namespace) -> int:
    import pandas as pd

    from epiforecast.data.panel import read_observations
    from epiforecast.evaluation.backtest import FORECAST_COLUMNS, print_progress, run_backtest
    from epiforecast.evaluation.config import load_backtest_config
    from epiforecast.evaluation.ensembles import with_ensembles
    from epiforecast.evaluation.report import evaluate, write_report
    from epiforecast.fitting.config import load_fitting_config

    cfg = load_backtest_config(args.config)
    if args.reporting_lag is not None:
        cfg = cfg.model_copy(update={"reporting_lag_weeks": args.reporting_lag})
    if args.dev_only and args.test_only:
        print("error: --dev-only and --test-only exclude each other", file=sys.stderr)
        return EXIT_CONFIG
    if args.dev_only:
        cfg = _dev_only(cfg)
    origins_from = None
    if args.test_only:
        from epiforecast.evaluation.periods import first_test_origin

        origins_from = {d: t for d in cfg.diseases if (t := first_test_origin(cfg, d)) is not None}
    fit_cfg = load_fitting_config(args.fit_config)
    panel_path = paths.DATA_PROCESSED / "panel.parquet"
    if not panel_path.is_file():
        print(f"error: {panel_path} not found; run `make data` first", file=sys.stderr)
        return EXIT_SCHEMA
    panel = read_observations(panel_path)
    if args.dev_only:  # no disease's weeks after its own dev_end, as inputs or as targets
        from epiforecast.evaluation.periods import dev_panel

        panel = dev_panel(panel, cfg)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "forecasts.csv.gz"

    def _saved() -> pd.DataFrame:
        fc = pd.read_csv(raw_path, parse_dates=["origin", "target_week"])
        fc = fc[[*FORECAST_COLUMNS, "observed"]]
        fc["note"] = fc["note"].astype(object).where(fc["note"].notna(), "")
        return fc

    def _covariates() -> pd.DataFrame | None:
        from epiforecast.data.panel import read_covariates

        path = paths.DATA_PROCESSED / "covariates.parquet"
        return read_covariates(path) if path.is_file() else None

    if args.ablations is not None:
        names = args.ablations or list(cfg.ablation.variants)
        bad = sorted(set(names) - set(cfg.ablation.variants))
        if bad:
            print(f"error: unknown ablations {bad}", file=sys.stderr)
            return EXIT_CONFIG
        ab = [m for n in names for m in cfg.ablation.names(n)]
        args.models = list(dict.fromkeys([*(args.models or []), *ab]))
    if args.rescore:
        fc = _saved()
    else:
        chosen = [d for d in cfg.diseases if not args.diseases or d in args.diseases]
        known = {m for d in chosen for m in cfg.known_models(d)}
        unknown = sorted(set(args.models or []) - known)
        if unknown:
            print(f"error: unknown models {unknown}; choose from {sorted(known)}", file=sys.stderr)
            return EXIT_CONFIG
        fc = run_backtest(
            panel,
            cfg,
            fit_cfg,
            diseases=args.diseases,
            countries=args.countries,
            workers=args.workers,
            progress=print_progress,
            models=args.models,
            covariates=_covariates(),
            job_cache=args.job_cache,
            origins_from=origins_from,
        )
        if args.models and raw_path.is_file():
            old = _saved()
            rerun = old["model"].isin(args.models)
            if args.diseases:
                rerun &= old["disease"].isin(args.diseases)
            if args.countries:
                rerun &= old["location"].isin(args.countries)
            kept = old[~rerun]
            print(f"kept {len(kept)} saved forecast rows of models not re-run")
            fc = pd.concat([kept, fc], ignore_index=True).sort_values(
                ["disease", "location", "model", "origin", "horizon"], ignore_index=True
            )
    if cfg.ensembles:
        fc = with_ensembles(fc, cfg.ensembles, lag_weeks=cfg.reporting_lag_weeks)
    scored = evaluate(fc, panel, cfg)
    scored.to_csv(raw_path, index=False, float_format="%.6g")
    print(f"wrote {raw_path} ({len(scored)} forecast rows)")
    meta = paths.DATA_PROCESSED / "panel_metadata.json"
    header = (
        "Generated by `epiforecast backtest` from `data/processed/panel.parquet`"
        + (f" (metadata: `{meta.name}`)" if meta.is_file() else "")
        + " with `configs/backtest.yaml` and `configs/fitting.yaml`. Every forecast row,"
        + " with intervals, scores and phase, is in `forecasts.csv.gz`."
        + " **Retrospective backtest**: each origin sees the latest revised snapshot of every"
        + f" source cut at the origin, with a reporting lag of {cfg.reporting_lag_weeks} week(s)"
        + ' (no data vintages; see docs/decisions.md "Rigour fixes").'
    )
    md = write_report(scored, panel, cfg, out, header=header, figures=not args.no_figures)
    print(f"wrote {md}")
    return EXIT_OK


def _dev_only(cfg: Any) -> Any:
    """`cfg` with every disease's origins cut to those before its dev_end (diseases without a
    dev_end are dropped). Training blocks start from the same first origin, so each forecast is
    the one the full backtest makes at that origin. The run also reads only weeks that ended by
    each disease's dev_end (``periods.dev_panel``), so boundary targets are not scored."""
    from datetime import timedelta

    diseases = {}
    for d, dc in cfg.diseases.items():
        if dc.dev_end is None:
            continue
        end = dc.dev_end - timedelta(days=1)
        diseases[d] = dc.model_copy(update={"origins": dc.origins.model_copy(update={"end": end})})
    return cfg.model_copy(update={"diseases": diseases})


def main(argv: Sequence[str] | None = None) -> int:
    from epiforecast.data.schema import SchemaError

    args = _parser().parse_args(argv)
    handlers = {
        "build-data": _build_data,
        "coverage": _coverage,
        "show-model": _show_model,
        "fit": _fit,
        "backtest": _backtest,
    }
    try:
        return handlers[args.command](args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    except SchemaError as exc:
        print(f"schema error: {exc}", file=sys.stderr)
        return EXIT_SCHEMA
    except (
        DownloadError,
        CacheIntegrityError,
        FileNotFoundError,
        requests.RequestException,
    ) as exc:
        print(f"network/cache error: {exc}", file=sys.stderr)
        return EXIT_NETWORK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
