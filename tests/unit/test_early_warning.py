"""Early-warning analysis (rigour item 3): events, AUC, and no look-ahead in signals or fits."""

from __future__ import annotations

import numpy as np
import pandas as pd

from epiforecast.evaluation import early_warning as ew

IDX = pd.date_range("2020-01-06", periods=60, freq="7D")


def _wave() -> pd.Series:
    t = np.arange(60)
    return pd.Series(10 + 2000 * np.exp(-0.5 * ((t - 30) / 4.0) ** 2), index=IDX)


def test_events_find_the_peaks_and_the_upturn_between_them() -> None:
    t = np.arange(60)
    two = _wave() + 2000 * np.exp(-0.5 * ((t - 50) / 4.0) ** 2)
    peaks, ups = ew.events(two)
    assert [abs((p - IDX[c]).days) <= 7 for p, c in zip(peaks, (30, 50), strict=True)] == [
        True,
        True,
    ]
    assert len(ups) == 1 and IDX[30] < ups[0] < IDX[50]


def test_auc() -> None:
    y = np.array([0, 0, 1, 1])
    assert ew.auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert ew.auc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert np.isnan(ew.auc(np.array([0.1, 0.2]), np.array([1, 1])))


def test_features_use_only_weeks_before_t() -> None:
    y = _wave()
    beta = pd.DataFrame({"log_beta_now": np.linspace(0, 1, 60), "log_beta_ahead": 0.5}, index=IDX)
    cov = pd.DataFrame(
        {c: np.arange(60.0) for c in ("woy_sin", "woy_cos", "temperature_c")}
        | {"specific_humidity_gkg": 1.0, "rainfall_mm": 2.0},
        index=IDX,
    )
    f = ew.features(y, beta, cov)
    y2 = y.copy()
    y2.iloc[40:] = 1e6  # week 40 onwards changes
    f2 = ew.features(y2, beta, cov)
    case = ["g1", "g2", "g4", "acc", "lvl"]
    pd.testing.assert_frame_equal(f.loc[: IDX[40], case], f2.loc[: IDX[40], case])
    assert not f.loc[IDX[41], case].equals(f2.loc[IDX[41], case])


def test_rolling_fit_reads_only_labels_known_at_the_time() -> None:
    rng = np.random.default_rng(0)
    n = 300
    rows = pd.DataFrame(
        {
            "week_start": np.repeat(pd.date_range("2015-01-05", periods=n // 3, freq="7D"), 3),
            "location": np.tile(["A", "B", "C"], n // 3),
            "x": rng.normal(size=n),
        }
    )
    rows["y"] = rows["x"] + rng.normal(size=n) > 0
    start = rows["week_start"].iloc[200]
    a = ew.predict_rolling(rows, ["x"], "y", start, horizon=4)
    flipped = rows.copy()
    late = flipped["week_start"] + ew.WEEK * (4 + ew.LABEL_DELAY) > start
    flipped.loc[late, "y"] = ~flipped.loc[late, "y"]  # labels not yet known at `start`
    b = ew.predict_rolling(flipped, ["x"], "y", start, horizon=4)
    first = a["week_start"] < start + ew.WEEK * ew.REFIT
    assert first.any()
    np.testing.assert_allclose(a.loc[first, "p"], b.loc[first, "p"])
