"""Streamlit dashboard:  streamlit run app/dashboard.py"""
import os
import sys
import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

from build_dataset import RAW
from improve import WEATHER, daily_weather, forecast_weather, table
from model_utils import contributions, predict
from train import HORIZONS

# US EPA PM2.5 categories: (upper limit, name, badge bg, badge text, advice)
LEVELS = [
    (9.0, "Good", "#1b8a4b", "#ffffff", "Enjoy normal outdoor activity."),
    (35.4, "Moderate", "#d99b00", "#111111", "Very sensitive people should limit long outdoor exertion."),
    (55.4, "Unhealthy for Sensitive Groups", "#e06d1a", "#ffffff", "Children, elderly, and asthma patients: reduce outdoor exertion."),
    (125.4, "Unhealthy", "#c9302c", "#ffffff", "Wear a mask outdoors and limit outdoor sport."),
    (225.4, "Very Unhealthy", "#7a2e8a", "#ffffff", "Wear an N95 mask, keep windows closed, and avoid outdoor activity."),
    (np.inf, "Hazardous", "#6b1124", "#ffffff", "Stay indoors. Consider closing schools and cancelling outdoor events."),
]

PRETTY = {
    "pm25_today": "Today's PM2.5",
    "pm_last6h": "PM2.5 in the last 6 hours",
    "pm_morning": "PM2.5 this morning",
    "pm_daymax": "Today's worst hour",
    "pm_last_vs_day": "Evening vs. daily average PM2.5",
    "pm25_mean7": "PM2.5 over the past 7 days",
    "pm25_change": "PM2.5 change since yesterday",
    "pm25_lag1": "PM2.5 1 day ago",
    "pm25_lag2": "PM2.5 2 days ago",
    "pm25_lag3": "PM2.5 3 days ago",
    "pm25_lag6": "PM2.5 6 days ago",
    "season_cos": "Time of year",
    "season_sin": "Time of year",
    "weekday": "Day of week",
    "temperature_2m_mean": "Today's mean temperature",
    "temperature_2m_min": "Today's min temperature",
    "temperature_2m_max": "Today's max temperature",
    "temp_range": "Today's temperature range",
    "relative_humidity_2m_mean": "Today's humidity",
    "dew_point_2m_mean": "Today's dew point",
    "surface_pressure_mean": "Today's air pressure",
    "precipitation_sum": "Today's rainfall",
    "wind_speed_10m_mean": "Today's wind speed",
    "wind_speed_10m_max": "Today's peak wind speed",
    "wind_u_mean": "Today's wind direction",
    "wind_v_mean": "Today's wind direction",
    "cloud_cover_mean": "Today's cloud cover",
    "boundary_layer_height_mean": "Today's boundary layer height",
    "boundary_layer_height_min": "Today's lowest boundary layer",
    "fire_count": "Regional fires today",
    "fire_count_lag1": "Regional fires yesterday",
    "fire_count_3day": "Regional fires (3-day total)",
    "fire_frp": "Fire intensity today",
    "fire_frp_lag1": "Fire intensity yesterday",
    "fire_frp_3day": "Fire intensity (3-day total)",
    "fire_upwind": "Upwind fires today",
    "fire_upwind_lag1": "Upwind fires yesterday",
    "fire_upwind_3day": "Upwind fires (3-day total)",
    "fire_transport": "Wind-weighted fires today",
    "fire_transport_3day": "Wind-weighted fires (3-day)",
    "next_wind_speed_10m": "Forecast wind speed",
    "next_temperature_2m": "Forecast temperature",
    "next_precipitation": "Forecast rain",
    "next_surface_pressure": "Forecast air pressure",
    "next_relative_humidity_2m": "Forecast humidity",
    "next_cloud_cover": "Forecast cloud cover",
    "next_wind_u": "Forecast wind direction",
    "next_wind_v": "Forecast wind direction",
}


def level_info(value):
    for top, name, bg, fg, advice in LEVELS:
        if value <= top:
            return name, bg, fg, advice
    return LEVELS[-1][1:]


def render_card(col, label, date_str, value, bg, fg, cat_name, advice, delta_str=None, actual_note=None):
    delta_html = f'<div class="kpi-delta">{delta_str}</div>' if delta_str else ""
    actual_html = f'<div class="kpi-actual">{actual_note}</div>' if actual_note else ""
    col.markdown(
        f"""
        <div class="kpi-card" style="border-top: 4px solid {bg};">
            <div class="kpi-label">{label} &middot; {date_str}</div>
            <div class="kpi-value-row">
                <span class="kpi-value">{value:.0f}</span>
                <span class="kpi-unit">&micro;g/m&sup3;</span>
                {delta_html}
            </div>
            <span class="kpi-badge" style="background:{bg}; color:{fg};">{cat_name}</span>
            <p class="kpi-advice">{advice}</p>
            {actual_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def shap_chart(series):
    frame = series.rename("effect").rename_axis("input").reset_index()
    frame["direction"] = np.where(frame["effect"] >= 0, "Pushes forecast up", "Pushes forecast down")
    order = frame["input"].tolist()
    max_abs = max(float(frame["effect"].abs().max()), 0.05)

    bars = (
        alt.Chart(frame)
        .mark_bar(cornerRadiusEnd=3, size=18)
        .encode(
            x=alt.X(
                "effect:Q",
                title="SHAP contribution (log scale)",
                scale=alt.Scale(domain=[-max_abs * 1.1, max_abs * 1.1]),
                axis=alt.Axis(grid=True, gridOpacity=0.25),
            ),
            y=alt.Y("input:N", sort=order, title=None, axis=alt.Axis(labelLimit=240)),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Pushes forecast up", "Pushes forecast down"],
                    range=["#d9534f", "#2b8cbe"],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
            tooltip=[
                alt.Tooltip("input:N", title="Driver"),
                alt.Tooltip("direction:N", title="Effect"),
                alt.Tooltip("effect:Q", title="SHAP (log)", format="+.3f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#666666", strokeDash=[4, 3]).encode(x="x:Q")
    return (bars + zero_rule).properties(height=275).configure_view(strokeWidth=0)


def trend_chart(recent_series, day, today_val, forecasts, actual_targets):
    obs_df = recent_series.rename("pm25").rename_axis("date").reset_index()
    obs_df["series"] = "Observed"
    obs_df["category"] = obs_df["pm25"].apply(lambda v: level_info(v)[0])

    fc_rows = [{"date": day, "pm25": today_val, "series": "Forecast", "category": level_info(today_val)[0]}]
    for target_dt, pred_val in forecasts:
        fc_rows.append({
            "date": target_dt,
            "pm25": pred_val,
            "series": "Forecast",
            "category": level_info(pred_val)[0],
        })
    fc_df = pd.DataFrame(fc_rows)

    y_max = max(float(obs_df["pm25"].max()), float(fc_df["pm25"].max()), 60.0)
    if actual_targets:
        y_max = max(y_max, max(v for _, v in actual_targets))
    y_top = y_max * 1.12

    # Show only EPA thresholds that fall within the visible range
    thresholds = [
        (35.4, "Moderate (35.4)", "#d99b00"),
        (55.4, "Sensitive (55.4)", "#e06d1a"),
        (125.4, "Unhealthy (125.4)", "#c9302c"),
        (225.4, "Hazardous (225.4)", "#6b1124"),
    ]
    thresh_df = pd.DataFrame(
        [{"y": y, "label": lbl, "color": col} for y, lbl, col in thresholds if y <= y_top * 0.96]
    )

    layers = []
    if not thresh_df.empty:
        rules = (
            alt.Chart(thresh_df)
            .mark_rule(strokeDash=[4, 4], opacity=0.55)
            .encode(y="y:Q", color=alt.Color("color:N", scale=None))
        )
        labels = (
            alt.Chart(thresh_df)
            .mark_text(align="left", dx=4, dy=-6, fontSize=11, opacity=0.8)
            .encode(
                x=alt.value(4),
                y="y:Q",
                text="label:N",
                color=alt.Color("color:N", scale=None),
            )
        )
        layers.extend([rules, labels])

    obs_area = (
        alt.Chart(obs_df)
        .mark_area(opacity=0.12, color="#2b6cb0")
        .encode(x="date:T", y=alt.Y("pm25:Q", scale=alt.Scale(domain=[0, y_top])))
    )
    obs_line = (
        alt.Chart(obs_df)
        .mark_line(color="#2b6cb0", strokeWidth=2.2)
        .encode(
            x=alt.X("date:T", title=None, axis=alt.Axis(format="%d %b")),
            y=alt.Y("pm25:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(domain=[0, y_top])),
        )
    )
    obs_pts = (
        alt.Chart(obs_df)
        .mark_circle(size=32, color="#2b6cb0", opacity=0.85)
        .encode(
            x="date:T",
            y="pm25:Q",
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                alt.Tooltip("pm25:Q", title="Observed PM2.5 (µg/m³)", format=".1f"),
                alt.Tooltip("category:N", title="EPA Category"),
            ],
        )
    )
    layers.extend([obs_area, obs_line, obs_pts])

    fc_line = (
        alt.Chart(fc_df)
        .mark_line(color="#d9534f", strokeDash=[5, 4], strokeWidth=2.2)
        .encode(x="date:T", y="pm25:Q")
    )
    fc_pts = (
        alt.Chart(fc_df.iloc[1:])
        .mark_point(shape="diamond", size=110, color="#d9534f", filled=True)
        .encode(
            x="date:T",
            y="pm25:Q",
            tooltip=[
                alt.Tooltip("date:T", title="Forecast Date", format="%d %b %Y"),
                alt.Tooltip("pm25:Q", title="Forecast PM2.5 (µg/m³)", format=".1f"),
                alt.Tooltip("category:N", title="EPA Category"),
            ],
        )
    )
    layers.extend([fc_line, fc_pts])

    if actual_targets:
        act_df = pd.DataFrame([
            {"date": dt, "pm25": val, "category": level_info(val)[0]}
            for dt, val in actual_targets
        ])
        act_pts = (
            alt.Chart(act_df)
            .mark_circle(size=85, color="#1b8a4b", stroke="#ffffff", strokeWidth=1.5)
            .encode(
                x="date:T",
                y="pm25:Q",
                tooltip=[
                    alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                    alt.Tooltip("pm25:Q", title="Actual PM2.5 (µg/m³)", format=".1f"),
                    alt.Tooltip("category:N", title="EPA Category"),
                ],
            )
        )
        layers.append(act_pts)

    return alt.layer(*layers).properties(height=320).configure_view(strokeWidth=0)


@st.cache_data
def load_tables():
    return {h: table("live", h) for h in HORIZONS}


@st.cache_resource
def load_model(horizon):
    return joblib.load(f"{ROOT}/models/model_v2_{horizon}.joblib")


@st.cache_data
def load_latest_forecast():
    return daily_weather(pd.read_csv(f"{RAW}/forecast_latest.csv", parse_dates=["time"]).set_index("time"))


@st.cache_data
def load_past_forecast(ahead):
    return forecast_weather(ahead)


@st.cache_data
def load_eval_results():
    path = os.path.join(ROOT, "reports", "v2_results.csv")
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return df[df["model"].isin(["v2", "Persistence", "v1"])].copy()


st.set_page_config(page_title="Lahore Smog Forecast", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.6rem; padding-bottom: 2rem; }
    .kpi-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 10px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .kpi-label {
        font-size: 0.85rem;
        font-weight: 600;
        opacity: 0.78;
        margin-bottom: 0.35rem;
    }
    .kpi-value-row {
        display: flex;
        align-items: baseline;
        gap: 0.35rem;
        margin-bottom: 0.5rem;
        flex-wrap: wrap;
    }
    .kpi-value { font-size: 2.1rem; font-weight: 700; line-height: 1.1; }
    .kpi-unit { font-size: 0.9rem; opacity: 0.75; }
    .kpi-delta {
        font-size: 0.85rem;
        font-weight: 600;
        margin-left: auto;
        padding: 0.15rem 0.45rem;
        border-radius: 6px;
        background: rgba(128, 128, 128, 0.14);
    }
    .kpi-badge {
        display: inline-block;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .kpi-advice { font-size: 0.88rem; line-height: 1.38; margin: 0; opacity: 0.92; }
    .kpi-actual { font-size: 0.8rem; margin-top: 0.5rem; opacity: 0.75; font-weight: 500; }
    </style>
    """,
    unsafe_allow_html=True,
)

tables = load_tables()
data = tables["24h"]
known = data[data.pm25_today.notna()]

with st.sidebar:
    st.header("Forecast Controls")
    day = st.date_input(
        "Forecast from the end of",
        known.index.max(),
        min_value=known.index.min(),
        max_value=known.index.max(),
    )
    day = pd.Timestamp(day)
    st.caption(
        f"Available readings: {known.index.min():%d %b %Y} to {known.index.max():%d %b %Y} "
        f"({len(known)} days)"
    )

    st.divider()
    st.subheader("US EPA PM2.5 Scale")
    for top, name, bg, fg, _ in LEVELS:
        limit_txt = f"> 225.4" if np.isinf(top) else f"≤ {top:g}"
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;margin-bottom:5px;font-size:0.83rem;">'
            f'<span style="width:11px;height:11px;border-radius:3px;background:{bg};display:inline-block;flex-shrink:0;"></span>'
            f'<span style="font-weight:600;">{name}</span>'
            f'<span style="margin-left:auto;opacity:0.7;">{limit_txt}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

if day not in known.index:
    st.error("No PM2.5 reading for that date. Please pick another date in the sidebar.")
    st.stop()

st.title("Lahore Smog Forecast")
st.caption("Daily-average PM2.5 forecast (24h and 48h ahead) from the Version 2 ensemble.")

row = data.loc[[day]]
today_date = pd.Timestamp.now().normalize()

if (today_date - known.index.max()).days > 2:
    st.warning(f"Latest data is from {known.index.max():%d %b %Y}. Run `python src/refresh.py` to update.")
if row.fire_count.isna().all():
    st.info("Fire data is missing for this date, so the forecast is less certain.")

today = float(row.pm25_today.iloc[0])
cat_today, bg_today, fg_today, adv_today = level_info(today)

cols3 = st.columns(3, gap="medium")
render_card(cols3[0], "Measured", f"{day:%d %b %Y}", today, bg_today, fg_today, cat_today, adv_today)

drivers = {}
forecasts_for_plot = []
actuals_for_plot = []
missing_weather_horizons = []

for col, (h, ahead) in zip(cols3[1:], HORIZONS.items()):
    bundle = load_model(h)
    X = tables[h].loc[[day]].copy()
    target = day + pd.Timedelta(days=ahead)

    # Past days: the forecast made at the time. Today or later: the newest forecast.
    weather = load_past_forecast(ahead) if target < today_date else load_latest_forecast()
    if target in weather.index and weather.loc[target].notna().all():
        for c in WEATHER:
            X[f"next_{c}"] = weather.loc[target, c]
    else:
        X[[f"next_{c}" for c in WEATHER]] = np.nan
        missing_weather_horizons.append(h)

    pred = float(predict(bundle, X)[0])
    forecasts_for_plot.append((target, pred))

    diff = pred - today
    delta_str = f"{diff:+.0f} vs today"
    actual_note = None
    if target in known.index:
        act_val = float(known.loc[target, "pm25_today"])
        actuals_for_plot.append((target, act_val))
        actual_note = f"Actual measured: {act_val:.0f} µg/m³ (error {pred - act_val:+.0f})"

    cat_name, bg, fg, advice = level_info(pred)
    render_card(
        col,
        f"{h} Forecast",
        f"{target:%d %b %Y}",
        pred,
        bg,
        fg,
        cat_name,
        advice,
        delta_str=delta_str,
        actual_note=actual_note,
    )

    s = contributions(bundle, X).iloc[0].rename("effect")
    s = s.groupby([PRETTY.get(c, c.replace("_", " ").capitalize()) for c in s.index]).sum()
    drivers[h] = s.reindex(s.abs().sort_values(ascending=False).index).head(8)

if missing_weather_horizons:
    st.info(
        f"Weather forecast data is unavailable for {', '.join(missing_weather_horizons)} ahead on this date, "
        "so those predictions rely on median weather imputation and are less reliable."
    )

st.subheader("Last 60 Days & Forecast Trajectory")
recent = known.pm25_today.loc[day - pd.Timedelta(days=60):day]
st.altair_chart(trend_chart(recent, day, today, forecasts_for_plot, actuals_for_plot), width="stretch")
legend_note = "Blue line: observed daily PM2.5. Red dashed line & diamonds: 24h and 48h forecasts."
if actuals_for_plot:
    legend_note += " Green circles: actual measured PM2.5 on those target dates."
st.caption(legend_note)

st.subheader("Why This Forecast?")
st.caption(
    "Top 8 drivers per horizon (SHAP on log scale, averaged across Ridge, Random Forest, XGBoost, and LightGBM). "
    "These are learned associations, not proven causes."
)
for col, h in zip(st.columns(2, gap="medium"), drivers):
    col.markdown(f"**{h} ahead**")
    col.altair_chart(shap_chart(drivers[h]), width="stretch")

with st.expander("Model Performance & Benchmarks (Test 2024–25 & Winter 2025–26 Exam)"):
    eval_df = load_eval_results()
    if eval_df is not None and not eval_df.empty:
        display_df = eval_df[["horizon", "set", "model", "n", "MAE", "winter_MAE", "category_acc", "hazard_recall", "hazard_precision"]].copy()
        display_df["category_acc"] = (display_df["category_acc"] * 100).round(1).astype(str) + "%"
        display_df["hazard_recall"] = (display_df["hazard_recall"] * 100).round(1).astype(str) + "%"
        display_df["hazard_precision"] = (display_df["hazard_precision"] * 100).round(1).astype(str) + "%"
        display_df["MAE"] = display_df["MAE"].round(1)
        display_df["winter_MAE"] = display_df["winter_MAE"].round(1)
        display_df.columns = [
            "Horizon", "Evaluation Set", "Model", "Days", "MAE (µg/m³)",
            "Winter MAE", "Category Acc.", "Hazard Recall", "Hazard Precision"
        ]
        st.dataframe(display_df, hide_index=True, width="stretch")
    else:
        st.write("Evaluation summary (`reports/v2_results.csv`) not found.")

with st.expander("Limitations & Health Disclaimer"):
    st.markdown(
        """
        - **Extreme smog spikes:** The model tends to under-predict rare, severe pollution spikes; do not rely on it alone for health decisions.
        - **Live sensor accuracy:** The live view aggregates low-cost sensors (5+ stations median), whose accuracy relative to a reference monitor has not been formally measured.
        - **Weather inputs:** Version 2 was trained on observed weather and runs with forecast weather.
        - **No future leakage:** All features for day *t* use only data available by the end of day *t* (plus the weather forecast issued by then).
        """
    )
