"""Turn the raw downloads into one clean table: one row per day.

Rule that prevents cheating (leakage): every feature on the row for day t uses
only information known by the END of day t. The targets are the average PM2.5
of day t+1 ("24h ahead") and day t+2 ("48h ahead").
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data")
LAHORE = (31.55, 74.34)
MIN_HOURS = 18          # a day needs 18 of 24 hourly readings to count


def clean_hourly(df):
    """Remove sensor faults from one sensor's hourly readings."""
    df = df.sort_values("time").copy()
    df.loc[(df.pm25 <= 0) | (df.pm25 > 1000), "pm25"] = np.nan   # impossible values
    run = (df.pm25 != df.pm25.shift()).cumsum()                  # same value repeating
    stuck = df.groupby(run).pm25.transform("size") >= 6
    df.loc[stuck, "pm25"] = np.nan                               # frozen sensor
    return df


def daily_pm25(df):
    g = clean_hourly(df).set_index("time").pm25.resample("D")
    return g.mean().where(g.count() >= MIN_HOURS)


def embassy_daily():
    return daily_pm25(pd.read_csv(f"{RAW}/pm25_embassy.csv", parse_dates=["time"]))


def lowcost_daily(min_stations=5, file="pm25_lowcost.csv"):
    """City value = median across cheap sensors, so one broken sensor cannot dominate."""
    raw = pd.read_csv(f"{RAW}/{file}", parse_dates=["time"])
    table = pd.DataFrame({name: daily_pm25(g) for name, g in raw.groupby("station")})
    return table.median(axis=1).where(table.count(axis=1) >= min_stations).rename("pm25")


def daily_weather():
    w = pd.read_csv(f"{RAW}/weather.csv", parse_dates=["time"]).set_index("time")
    rad = np.deg2rad(w.wind_direction_10m)
    w["wind_u"] = w.wind_speed_10m * np.sin(rad)    # east-west part of the wind
    w["wind_v"] = w.wind_speed_10m * np.cos(rad)    # north-south part of the wind
    d = w.resample("D").agg({
        "temperature_2m": ["mean", "min", "max"], "relative_humidity_2m": "mean",
        "dew_point_2m": "mean", "surface_pressure": "mean", "precipitation": "sum",
        "wind_speed_10m": ["mean", "max"], "wind_u": "mean", "wind_v": "mean",
        "cloud_cover": "mean", "boundary_layer_height": ["mean", "min"]})
    d.columns = ["_".join(c) for c in d.columns]
    d["temp_range"] = d.temperature_2m_max - d.temperature_2m_min
    return d


def daily_fires(weather):
    """Count fires within 400 km, and the ones the wind is blowing toward Lahore."""
    f = pd.read_csv(f"{RAW}/fires.csv", parse_dates=["acq_date"])
    f = f[f.confidence.astype(str) != "l"]                     # drop low-confidence
    lat1, lon1 = np.deg2rad(LAHORE)
    lat2, lon2 = np.deg2rad(f.latitude.values), np.deg2rad(f.longitude.values)
    dlon = lon2 - lon1
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    f = f.assign(dist_km=2 * 6371 * np.arcsin(np.sqrt(a)))
    bearing = np.arctan2(np.sin(dlon) * np.cos(lat2),
                         np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon))
    f["bearing"] = np.rad2deg(bearing) % 360
    f = f[f.dist_km <= 400]

    # wind_direction is where the wind comes FROM, so a fire at that bearing is upwind
    wind_from = np.rad2deg(np.arctan2(weather.wind_u_mean, weather.wind_v_mean)) % 360
    diff = (f.bearing - f.acq_date.map(wind_from) + 180) % 360 - 180
    f["upwind"] = diff.abs() <= 45

    d = pd.DataFrame(index=weather.index)
    d["fire_count"] = f.groupby("acq_date").size()
    d["fire_frp"] = f.groupby("acq_date").frp.sum()            # total fire power
    d["fire_upwind"] = f[f.upwind].groupby("acq_date").size()
    d = d.fillna(0)
    d.loc[d.index > f.acq_date.max()] = np.nan                 # not downloaded is not zero
    return d


def build(pm):
    w = daily_weather()
    fires = daily_fires(w)
    pm = pm.reindex(pd.date_range(pm.index.min(), pm.index.max(), freq="D"))
    df = pd.DataFrame({"pm25_today": pm})
    for k in (1, 2, 3, 6):
        df[f"pm25_lag{k}"] = pm.shift(k)
    df["pm25_mean7"] = pm.rolling(7, min_periods=4).mean()
    df["pm25_change"] = pm - pm.shift(1)
    df = df.join(w).join(fires)
    for col in ("fire_count", "fire_frp", "fire_upwind"):
        df[f"{col}_lag1"] = fires[col].shift(1).reindex(df.index)
        df[f"{col}_3day"] = fires[col].rolling(3).sum().reindex(df.index)
    day = df.index.dayofyear
    df["season_sin"] = np.sin(2 * np.pi * day / 365.25)
    df["season_cos"] = np.cos(2 * np.pi * day / 365.25)
    df["weekday"] = df.index.dayofweek
    df["target_24h"] = pm.shift(-1)
    df["target_48h"] = pm.shift(-2)
    df.index.name = "date"
    return df


if __name__ == "__main__":
    for name, pm in (("embassy", embassy_daily()), ("lowcost", lowcost_daily())):
        table = build(pm)
        table.to_csv(f"{OUT}/dataset_{name}.csv")
        print(f"{name}: {len(table)} days, {table.pm25_today.notna().sum()} with PM2.5, "
              f"{table.index.min():%Y-%m-%d} to {table.index.max():%Y-%m-%d}")

    if os.path.exists(f"{RAW}/pm25_live.csv"):       # dashboard only, never used for scoring
        pm = lowcost_daily().combine_first(lowcost_daily(file="pm25_live.csv"))
        build(pm).to_csv(f"{OUT}/dataset_live.csv")
        print("live: newest day with PM2.5", pm.dropna().index.max().date())
