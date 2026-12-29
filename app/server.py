"""Serve a small local dashboard for the Lahore PM2.5 forecast."""

import json
import logging
import sys
from datetime import datetime
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
sys.path.insert(0, str(ROOT / "src"))

from build_dataset import RAW as SOURCE_RAW, clean_hourly
from improve import WEATHER, daily_weather, forecast_weather, table
from model_utils import predict
from train import HORIZONS

LEVELS = (
    (9.0, "Good", "Enjoy normal outdoor activity."),
    (35.4, "Moderate", "Very sensitive people should limit long outdoor exertion."),
    (55.4, "Unhealthy for Sensitive Groups", "Children, older adults, and people with asthma should reduce long outdoor exertion."),
    (125.4, "Unhealthy", "Limit outdoor exertion; consider wearing a well-fitting mask outdoors."),
    (225.4, "Very Unhealthy", "Avoid outdoor activity and keep windows closed."),
    (float("inf"), "Hazardous", "Stay indoors and follow local public-health guidance."),
)


def category_for(value):
    for upper, name, advice in LEVELS:
        if value <= upper:
            return name, advice
    return LEVELS[-1][1:]


def latest_date(path, column):
    values = pd.to_datetime(pd.read_csv(path, usecols=[column])[column], errors="coerce")
    if values.notna().any():
        return values.max().date().isoformat()
    return None


def load_station_readings(path):
    observations = pd.read_csv(path, parse_dates=["time"])
    now = pd.Timestamp.now()
    observations = observations[observations.time <= now]
    readings = []
    for station, frame in observations.groupby("station"):
        clean = clean_hourly(frame)
        valid = clean.loc[clean.pm25.notna()]
        if valid.empty:
            continue
        latest = valid.iloc[-1]
        age_minutes = max(0, int((now - latest.time).total_seconds() // 60))
        value = float(latest.pm25)
        category, _ = category_for(value)
        readings.append(
            {
                "area": str(station),
                "time": latest.time.isoformat(),
                "age_minutes": age_minutes,
                "value": value,
                "category": category,
            }
        )
    readings.sort(key=lambda item: item["value"], reverse=True)
    return readings


@lru_cache(maxsize=1)
def load_runtime():
    tables = {horizon: table("live", horizon) for horizon in HORIZONS}
    models = {
        horizon: joblib.load(ROOT / "models" / f"model_v2_{horizon}.joblib")
        for horizon in HORIZONS
    }
    latest_forecast = daily_weather(
        pd.read_csv(Path(SOURCE_RAW) / "forecast_latest.csv", parse_dates=["time"]).set_index("time")
    )
    past_forecasts = {
        ahead: forecast_weather(ahead)
        for ahead in set(HORIZONS.values())
    }
    known = tables["24h"].loc[lambda frame: frame.pm25_today.notna()]
    if known.empty:
        raise ValueError("No PM2.5 readings are available in the live dataset.")

    return {
        "tables": tables,
        "models": models,
        "known": known,
        "latest_forecast": latest_forecast,
        "past_forecasts": past_forecasts,
        "station_readings": load_station_readings(Path(SOURCE_RAW) / "pm25_live.csv"),
        "weather_date": latest_date(Path(SOURCE_RAW) / "weather.csv", "time"),
        "forecast_date": latest_forecast.index.max().date().isoformat(),
        "fire_date": latest_date(Path(SOURCE_RAW) / "fires.csv", "acq_date"),
    }


def parse_date(value):
    try:
        return pd.Timestamp(datetime.strptime(value, "%Y-%m-%d"))
    except (TypeError, ValueError) as error:
        raise ValueError("Date must use the YYYY-MM-DD format.") from error


def build_payload(date_value=None):
    runtime = load_runtime()
    known = runtime["known"]
    latest_day = known.index.max().normalize()
    day = latest_day if date_value is None else parse_date(date_value)
    if day not in known.index:
        raise ValueError(
            f"No complete PM2.5 reading for {day:%Y-%m-%d}. "
            f"Choose a date from {known.index.min():%Y-%m-%d} to {latest_day:%Y-%m-%d}."
        )

    current_day = pd.Timestamp.now().normalize()
    age_days = max(0, (current_day - latest_day).days)
    daily = runtime["tables"]["24h"]
    today_value = float(daily.loc[day, "pm25_today"])
    today_category, today_advice = category_for(today_value)
    predictions = []
    actual_targets = []
    missing_weather = []
    forecast_conditions = []

    for horizon, ahead in HORIZONS.items():
        target = day + pd.Timedelta(days=ahead)
        row = runtime["tables"][horizon].loc[[day]].copy()
        weather = (
            runtime["past_forecasts"][ahead]
            if target < current_day
            else runtime["latest_forecast"]
        )
        has_weather = target in weather.index and weather.loc[target].notna().all()
        if has_weather:
            for column in WEATHER:
                row[f"next_{column}"] = weather.loc[target, column]
            forecast_conditions.append(
                {
                    "horizon": horizon,
                    "date": target.date().isoformat(),
                    "available": True,
                    "temperature": float(weather.loc[target, "temperature_2m"]),
                    "humidity": float(weather.loc[target, "relative_humidity_2m"]),
                    "wind_speed": float(weather.loc[target, "wind_speed_10m"]),
                    "precipitation": float(weather.loc[target, "precipitation"]),
                }
            )
        else:
            row[[f"next_{column}" for column in WEATHER]] = float("nan")
            missing_weather.append(horizon)
            forecast_conditions.append(
                {"horizon": horizon, "date": target.date().isoformat(), "available": False}
            )

        value = float(predict(runtime["models"][horizon], row)[0])
        category, advice = category_for(value)
        actual = None
        if target in known.index:
            actual = float(known.loc[target, "pm25_today"])
            actual_targets.append({"date": target.date().isoformat(), "value": actual})

        predictions.append(
            {
                "horizon": horizon,
                "date": target.date().isoformat(),
                "value": value,
                "category": category,
                "advice": advice,
                "delta": value - today_value,
                "actual": actual,
                "weather_available": bool(has_weather),
            }
        )

    history_start = day - pd.Timedelta(days=60)
    history = known.loc[history_start:day, "pm25_today"]
    return {
        "selected_date": day.date().isoformat(),
        "date_min": known.index.min().date().isoformat(),
        "date_max": latest_day.date().isoformat(),
        "observation_age_days": age_days,
        "is_stale": age_days > 2,
        "measured": {
            "value": today_value,
            "category": today_category,
            "advice": today_advice,
        },
        "forecasts": predictions,
        "history": [
            {"date": index.date().isoformat(), "value": float(value)}
            for index, value in history.items()
            if pd.notna(value)
        ],
        "actuals": actual_targets,
        "missing_weather": missing_weather,
        "station_readings": runtime["station_readings"],
        "conditions": {
            "temperature": _finite_value(daily.loc[day, "temperature_2m_mean"]),
            "humidity": _finite_value(daily.loc[day, "relative_humidity_2m_mean"]),
            "wind_speed": _finite_value(daily.loc[day, "wind_speed_10m_mean"]),
            "boundary_layer": _finite_value(daily.loc[day, "boundary_layer_height_mean"]),
            "fire_count": _finite_value(daily.loc[day, "fire_count"]),
            "fire_frp": _finite_value(daily.loc[day, "fire_frp"]),
            "upwind_fires": _finite_value(daily.loc[day, "fire_upwind"]),
            "fire_data_available": pd.notna(daily.loc[day, "fire_count"]),
        },
        "forecast_conditions": forecast_conditions,
        "sources": {
            "pm25_through": latest_day.date().isoformat(),
            "weather_through": runtime["weather_date"],
            "weather_forecast_through": runtime["forecast_date"],
            "fire_through": runtime["fire_date"],
            "station_readings_through": max(
                (item["time"] for item in runtime["station_readings"]),
                default=None,
            ),
        },
    }


def _finite_value(value):
    return float(value) if pd.notna(value) else None


class DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "LahoreSmogDashboard/1.0"

    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == "/api/forecast":
            self.handle_forecast(parse_qs(request.query))
            return
        if request.path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        assets = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/index.html": ("index.html", "text/html; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        }
        asset = assets.get(request.path)
        if asset is None:
            self.send_error(404, "Not found")
            return

        filename, content_type = asset
        try:
            body = (APP / filename).read_bytes()
        except OSError:
            logging.exception("Could not read dashboard asset %s", filename)
            self.send_error(500, "Dashboard asset could not be read.")
            return
        self.send_body(200, content_type, body)

    def handle_forecast(self, query):
        date_values = query.get("date", [])
        if len(date_values) > 1:
            self.send_json(400, {"error": "Provide at most one date."})
            return
        try:
            payload = build_payload(date_values[0] if date_values else None)
        except ValueError as error:
            self.send_json(400, {"error": str(error)})
            return
        except Exception:
            logging.exception("Dashboard forecast request failed")
            self.send_json(500, {"error": "Forecast could not be generated. Check the server log."})
            return
        self.send_json(200, payload)

    def send_json(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_body(status, "application/json; charset=utf-8", body)

    def send_body(self, status, content_type, body):
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            logging.info("Browser disconnected before the response finished.")


def main():
    address = ("127.0.0.1", 8000)
    print("Loading dashboard data and models...", flush=True)
    load_runtime()
    with DashboardServer(address, DashboardHandler) as server:
        print(f"Lahore Smog Forecast is running at http://{address[0]}:{address[1]}")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nDashboard stopped.")


if __name__ == "__main__":
    main()
