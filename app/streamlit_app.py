"""Streamlit demo: pick a disease and a country, see the 4-week forecast, its uncertainty band
and the learned transmission rate beta(t).

    make demo        # or: uv run --extra demo streamlit run app/streamlit_app.py

Reads only the committed reports (no training, no downloads); see ``epiforecast.demo``.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from epiforecast import demo

st.set_page_config(page_title="Physics-informed epidemic forecasts", layout="wide")


@st.cache_data(show_spinner="Loading saved forecasts")
def forecasts() -> pd.DataFrame:
    return demo.load_forecasts()


@st.cache_data(show_spinner=False)
def betas_hindsight() -> pd.DataFrame:
    return demo.load_beta_hindsight()


@st.cache_data(show_spinner=False)
def betas_realtime() -> pd.DataFrame:
    return demo.load_beta_realtime()


fc = forecasts()
have = demo.available(fc)

# ----------------------------------------------------------------------------- sidebar
st.sidebar.header("Choose a series")
disease = st.sidebar.selectbox(
    "Disease", list(have), format_func=lambda d: demo.DISEASES[d], index=0
)
location = st.sidebar.selectbox(
    "Country", have[disease], format_func=lambda c: f"{demo.COUNTRIES.get(c, c)} ({c})"
)
model = st.sidebar.selectbox(
    "Model", list(demo.MODELS), format_func=lambda m: demo.MODELS[m], index=0
)
dates = demo.origins(fc, disease, location, model)
if not dates:
    st.warning("This model has no forecasts for this series.")
    st.stop()
origin = st.sidebar.select_slider(
    "Forecast made on (Monday origin)",
    options=dates,
    value=dates[-1],
    format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"),
)
history_weeks = st.sidebar.slider("Weeks of history shown", 12, 156, 52, step=4)
log_scale = st.sidebar.checkbox("Log scale", value=False)
beta_kind = st.sidebar.radio(
    "beta(t) view",
    ["hindsight", "realtime"],
    format_func=lambda k: {
        "hindsight": "In hindsight (model trained on all data, 5 seeds)",
        "realtime": "As reported at the time (3 seeds)",
    }[k],
)

# ----------------------------------------------------------------------------- header
st.title(f"{demo.DISEASES[disease]} in {demo.COUNTRIES.get(location, location)}")
st.caption(
    "Retrospective backtest: at each Monday origin every model saw only weeks that had ended "
    "before it, from today's revised data (no reporting delay). Bands are split-conformal "
    "50% and 95% intervals from the model's own past errors."
)

obs = demo.observed_series(fc, disease, location)
one = demo.forecast_at(fc, disease, location, model, pd.Timestamp(origin))
origin_ts = pd.Timestamp(origin)
start = origin_ts - pd.Timedelta(weeks=history_weeks)
end = one["target_week"].max() + pd.Timedelta(weeks=1)
hist = obs[(obs.index >= start) & (obs.index < end)].reset_index()
hist.columns = ["week", "observed"]
hist["seen"] = hist["week"] < origin_ts

c1, c2, c3 = st.columns(3)
rel = demo.relative_mae(fc, disease, location, model)
c1.metric(
    "Error vs naive, whole backtest",
    "-" if pd.isna(rel) else f"{rel:.2f}",
    help="MAE of this model / MAE of the last-value forecast for this country, every origin "
    "and horizon both forecast (< 1 beats naive).",
)
c2.metric("Forecast origin", origin_ts.strftime("%Y-%m-%d"))
c3.metric("Unit", demo.UNITS[disease])

# ----------------------------------------------------------------------------- forecast chart
y_scale = alt.Scale(type="symlog") if log_scale else alt.Scale(zero=True)
base = alt.Chart(hist).encode(x=alt.X("week:T", title=None))
observed_line = base.mark_line(color="#4d4d4d").encode(
    y=alt.Y("observed:Q", title=demo.UNITS[disease], scale=y_scale)
)
observed_pts = base.mark_circle(size=28).encode(
    y="observed:Q",
    color=alt.Color(
        "seen:N",
        scale=alt.Scale(domain=[True, False], range=["#4d4d4d", "#d95f02"]),
        legend=alt.Legend(title=None, labelExpr="datum.value ? 'seen by the model' : 'after'"),
    ),
    tooltip=[alt.Tooltip("week:T"), alt.Tooltip("observed:Q", format=",.0f")],
)
fcd = one.rename(columns={"target_week": "week"})
band95 = (
    alt.Chart(fcd)
    .mark_area(opacity=0.18, color="#1b9e77")
    .encode(x="week:T", y=alt.Y("lo_95:Q", scale=y_scale), y2="hi_95:Q")
)
band50 = (
    alt.Chart(fcd)
    .mark_area(opacity=0.35, color="#1b9e77")
    .encode(x="week:T", y=alt.Y("lo_50:Q", scale=y_scale), y2="hi_50:Q")
)
point = (
    alt.Chart(fcd)
    .mark_line(color="#1b9e77", point=True, strokeWidth=2.5)
    .encode(
        x="week:T",
        y=alt.Y("point:Q", scale=y_scale),
        tooltip=[
            alt.Tooltip("horizon:Q", title="weeks ahead"),
            alt.Tooltip("week:T"),
            alt.Tooltip("point:Q", format=",.0f", title="forecast"),
            alt.Tooltip("lo_95:Q", format=",.0f", title="95% low"),
            alt.Tooltip("hi_95:Q", format=",.0f", title="95% high"),
            alt.Tooltip("observed:Q", format=",.0f"),
        ],
    )
)
rule = (
    alt.Chart(pd.DataFrame({"week": [origin_ts]})).mark_rule(strokeDash=[4, 4]).encode(x="week:T")
)
st.subheader(f"4-week forecast: {demo.MODELS[model]}")
st.altair_chart(
    (band95 + band50 + observed_line + observed_pts + point + rule).properties(height=360),
    use_container_width=True,
)
if one[["lo_95", "hi_95"]].isna().all().all():
    st.info(
        "No interval yet at this origin: the model had fewer than 20 past errors to calibrate on."
    )

table = one.assign(
    week=one["target_week"].dt.strftime("%Y-%m-%d"),
    forecast=one["point"].round(0),
    band_50=one["lo_50"].round(0).astype("Int64").astype(str)
    + " to "
    + one["hi_50"].round(0).astype("Int64").astype(str),
    band_95=one["lo_95"].round(0).astype("Int64").astype(str)
    + " to "
    + one["hi_95"].round(0).astype("Int64").astype(str),
)[["horizon", "week", "forecast", "band_50", "band_95", "observed"]]
st.dataframe(table, hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------- beta(t)
if beta_kind == "hindsight":
    bs = demo.beta_hindsight(betas_hindsight(), disease, location)
    note = (
        "The tuned neural ODE trained once at the last training origin, run over each week's "
        "window (in-sample). Line: median of 5 seeds; band: their range."
    )
else:
    bs = demo.beta_realtime(betas_realtime(), disease, location)
    note = (
        "What the backtest's own nets reported each Monday from the data available then "
        "(geometric mean over transmission channels). Line: median of 3 seeds; band: their range."
    )
b = bs.frame
st.subheader("Learned transmission rate beta(t)")
if b.empty:
    st.info("No beta(t) saved for this series.")
else:
    bchart = alt.Chart(b).encode(
        x=alt.X("week_start:T", title=None),
        color=alt.Color("channel:N", legend=alt.Legend(title="channel")),
    )
    st.altair_chart(
        (
            bchart.mark_area(opacity=0.25).encode(
                y=alt.Y("low:Q", title="beta (1/day)"), y2="high:Q"
            )
            + bchart.mark_line().encode(
                y="median:Q",
                tooltip=[
                    alt.Tooltip("week_start:T", title="week"),
                    alt.Tooltip("median:Q", format=".3f"),
                    alt.Tooltip("low:Q", format=".3f"),
                    alt.Tooltip("high:Q", format=".3f"),
                ],
            )
            + alt.Chart(pd.DataFrame({"w": [origin_ts]}))
            .mark_rule(strokeDash=[4, 4])
            .encode(x="w:T")
        ).properties(height=260),
        use_container_width=True,
    )
    st.caption(note)
    if disease == "dengue" and beta_kind == "hindsight":
        st.caption(
            "Dengue has two channels: beta_hv (mosquito to human) and beta_vh (human to mosquito)."
        )
st.caption(
    "How to read beta(t): a readable summary of how fast the model thinks the disease is "
    "spreading. In our tests it did not warn of peaks earlier than the season and the recent "
    "case trend, and for COVID its link to the stringency index reflects governments reacting "
    "to rising cases, not a measured lockdown effect (see the paper, docs/paper)."
)

# ----------------------------------------------------------------------------- track record
with st.expander("Track record over the whole backtest"):
    h = st.radio("Weeks ahead", [1, 2, 3, 4], horizontal=True, index=3)
    tr = demo.track_record(fc, disease, location, model, h)
    long = tr.melt(id_vars=["target_week"], value_vars=["point", "observed"])
    st.altair_chart(
        (
            alt.Chart(tr)
            .mark_area(opacity=0.2, color="#1b9e77")
            .encode(
                x=alt.X("target_week:T", title=None),
                y=alt.Y("lo_95:Q", scale=y_scale),
                y2="hi_95:Q",
            )
            + alt.Chart(long)
            .mark_line()
            .encode(
                x="target_week:T",
                y=alt.Y("value:Q", title=demo.UNITS[disease], scale=y_scale),
                color=alt.Color(
                    "variable:N",
                    scale=alt.Scale(domain=["point", "observed"], range=["#1b9e77", "#4d4d4d"]),
                    legend=alt.Legend(title=None),
                ),
            )
        ).properties(height=300),
        use_container_width=True,
    )
