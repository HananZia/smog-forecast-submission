"""Download hourly PM2.5 for Lahore from OpenAQ.

Two kinds of data:
  * the US Embassy reference monitor (long history, 2019 - Mar 2025)
  * a set of low-cost sensors that have run since mid 2025 (used as a final check)
"""
import os, sys, time, requests, pandas as pd
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
KEY = os.environ["OPENAQ_KEY"]
BASE = "https://api.openaq.org/v3"
RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


def get(url, params=None):
    for attempt in range(6):
        try:
            r = requests.get(url, headers={"X-API-Key": KEY}, params=params, timeout=120)
        except requests.exceptions.RequestException:
            time.sleep(10 * (attempt + 1)); continue
        if r.status_code in (408, 429, 500, 502, 503, 504):   # busy server: wait and retry
            time.sleep(20 * (attempt + 1)); continue
        r.raise_for_status()
        time.sleep(1.1)                    # stay under 60 requests/min
        return r.json()
    raise RuntimeError("OpenAQ kept rate limiting us")


def sensor_hours(sensor_id, start, end):
    """Fetch in yearly chunks so a failure only costs one chunk."""
    parts = []
    edges = list(pd.date_range(start, end, freq="YS", tz="UTC"))
    edges = [pd.Timestamp(start)] + [e for e in edges if e > pd.Timestamp(start)] + [pd.Timestamp(end)]
    for a, b in zip(edges[:-1], edges[1:]):
        parts.append(_hours(sensor_id, a.strftime("%Y-%m-%dT%H:%M:%SZ"), b.strftime("%Y-%m-%dT%H:%M:%SZ")))
    return pd.concat(parts).drop_duplicates("time").sort_values("time")


def _hours(sensor_id, start, end):
    rows, page = [], 1
    while True:
        j = get(f"{BASE}/sensors/{sensor_id}/hours",
                dict(datetime_from=start, datetime_to=end, limit=1000, page=page))
        res = j["results"]
        if not res: break
        for x in res:
            rows.append((x["period"]["datetimeFrom"]["local"], x["value"]))
        if len(res) < 1000: break
        page += 1
    df = pd.DataFrame(rows, columns=["time", "pm25"])
    df["time"] = pd.to_datetime(df["time"].str[:19])   # local Pakistan time
    return df.drop_duplicates("time").sort_values("time")


def lowcost_sensors():
    j = get(f"{BASE}/locations", dict(coordinates="31.55,74.34", radius=25000, parameters_id=2, limit=200))
    out = []
    for x in j["results"]:
        if x.get("isMonitor"): continue
        f = (x.get("datetimeFirst") or {}).get("utc", "")[:10]
        l = (x.get("datetimeLast") or {}).get("utc", "")[:10]
        if f and f <= "2025-06-15" and l >= "2026-11-15":    # long-running ones only
            sid = [s["id"] for s in x["sensors"] if s["parameter"]["name"] == "pm25"][0]
            out.append((x["id"], x["name"], sid))
    return out


if __name__ == "__main__":
    update = "--update" in sys.argv and os.path.exists(f"{RAW}/pm25_lowcost.csv")
    old = None
    if update:                      # only new hours; the Embassy history never changes
        old = pd.read_csv(f"{RAW}/pm25_lowcost.csv", parse_dates=["time"])
    else:
        print("US Embassy ...")
        emb = sensor_hours(25135, "2019-05-01T00:00:00Z", "2025-03-10T00:00:00Z")
        emb.to_csv(f"{RAW}/pm25_embassy.csv", index=False); print(len(emb), "hours")

    frames = []
    for loc, name, sid in lowcost_sensors():
        print("low-cost:", name)
        start = "2025-05-20T00:00:00Z"
        if update and (old.station == name).any():
            last = old.time[old.station == name].max() - pd.Timedelta(days=2)
            start = f"{last:%Y-%m-%dT%H:%M:%SZ}"
        d = sensor_hours(sid, start, f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%dT%H:%M:%SZ}")
        d["station"] = name; frames.append(d)
    new = pd.concat(([old] if update else []) + frames)
    new.drop_duplicates(["station", "time"], keep="last").to_csv(f"{RAW}/pm25_lowcost.csv", index=False)
