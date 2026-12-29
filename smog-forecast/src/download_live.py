"""Recent readings from every sensor that is reporting NOW. Used only by the dashboard.

Old sensors drop out over time, so the live view cannot rely on the fixed set used
for the exam.
"""
import pandas as pd
import requests
from download_openaq import BASE, RAW, get, sensor_hours

now = pd.Timestamp.now(tz="UTC")
locations = get(f"{BASE}/locations", dict(coordinates="31.55,74.34", radius=25000, parameters_id=2, limit=200))["results"]
MAX_SENSORS = 25        # plenty for a city median, and stays under OpenAQ's rate limit
frames = []
for x in locations:
    last = (x.get("datetimeLast") or {}).get("utc", "")[:10]
    if x.get("isMonitor") or last < f"{now - pd.Timedelta(days=3):%Y-%m-%d}":
        continue
    sid = [s["id"] for s in x["sensors"] if s["parameter"]["name"] == "pm25"][0]
    try:
        d = sensor_hours(sid, f"{now - pd.Timedelta(days=40):%Y-%m-%dT00:00:00Z}", f"{now:%Y-%m-%dT%H:%M:%SZ}")
    except (RuntimeError, requests.exceptions.RequestException) as e:
        print("stopping early:", e); break
    if len(d):
        d["station"] = x["name"]; frames.append(d)
        print(len(frames), x["name"], flush=True)
        pd.concat(frames).to_csv(f"{RAW}/pm25_live.csv", index=False)   # save as we go
    if len(frames) == MAX_SENSORS:
        break
print(len(frames), "live sensors")
