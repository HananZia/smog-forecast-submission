"""Download hourly weather for Lahore from Open-Meteo (free, no key)."""
import os, requests, pandas as pd

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
VARS = ("temperature_2m,relative_humidity_2m,dew_point_2m,surface_pressure,precipitation,"
        "wind_speed_10m,wind_direction_10m,cloud_cover,boundary_layer_height")

def fetch(url, **extra):
    r = requests.get(url, timeout=300, params=dict(
        latitude=31.55, longitude=74.34, hourly=VARS, timezone="Asia/Karachi", **extra))
    r.raise_for_status()
    d = pd.DataFrame(r.json()["hourly"])
    d["time"] = pd.to_datetime(d["time"])
    return d


now = pd.Timestamp.now()
old = fetch("https://archive-api.open-meteo.com/v1/archive", start_date="2019-01-01",
            end_date=f"{now - pd.Timedelta(days=7):%Y-%m-%d}")
recent = fetch("https://api.open-meteo.com/v1/forecast", past_days=14, forecast_days=1)
recent = recent[recent.time > old.time.max()]
df = pd.concat([old, recent])
df = df[df.time <= now]                         # never keep future hours
df.to_csv(f"{RAW}/weather.csv", index=False)
print(df.shape, df["time"].min(), df["time"].max())
