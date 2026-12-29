"""Archived weather forecasts: what was predicted 1 and 2 days before each hour.

Used to test honestly: in real life we only have the forecast, not the actual weather.
"""
import os, requests, pandas as pd

RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
BASE = ["temperature_2m", "relative_humidity_2m", "surface_pressure", "precipitation",
        "wind_speed_10m", "wind_direction_10m", "cloud_cover"]

if __name__ == "__main__":
    hourly = ",".join(f"{v}_previous_day{d}" for d in (1, 2) for v in BASE)
    parts, edges = [], list(pd.date_range("2024-01-01", pd.Timestamp.now(), freq="6MS")) + [pd.Timestamp.now()]
    for a, b in zip(edges[:-1], edges[1:]):
        r = requests.get("https://previous-runs-api.open-meteo.com/v1/forecast", timeout=300, params=dict(
            latitude=31.55, longitude=74.34, hourly=hourly, timezone="Asia/Karachi",
            start_date=f"{a:%Y-%m-%d}", end_date=f"{b:%Y-%m-%d}"))
        r.raise_for_status()
        parts.append(pd.DataFrame(r.json()["hourly"]))
    df = pd.concat(parts).drop_duplicates("time")
    df.to_csv(f"{RAW}/forecasts.csv", index=False)
    print(df.shape)

    # the newest forecast, for days that have not happened yet
    r = requests.get("https://api.open-meteo.com/v1/forecast", timeout=120, params=dict(
        latitude=31.55, longitude=74.34, hourly=",".join(BASE), timezone="Asia/Karachi",
        past_days=2, forecast_days=4))
    r.raise_for_status()
    pd.DataFrame(r.json()["hourly"]).to_csv(f"{RAW}/forecast_latest.csv", index=False)
