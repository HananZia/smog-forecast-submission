"""Add the newest fires after the archive ends.

Uses the NOAA-20 satellite (same VIIRS instrument) because the S-NPP live feed
stopped on 2026-11-02.
"""
import io, pandas as pd, requests
from download_fires import KEY, RAW, BBOX

df = pd.read_csv(f"{RAW}/fires.csv")
start = pd.to_datetime(df.acq_date).max() + pd.Timedelta(days=1)
new = []
for day in pd.date_range(start, pd.Timestamp.now().normalize(), freq="5D"):
    url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{KEY}/VIIRS_NOAA20_NRT/{BBOX}/5/{day:%Y-%m-%d}"
    r = requests.get(url, timeout=120)
    if r.status_code != 200 or not r.text.startswith("latitude"):
        raise SystemExit(f"FIRMS failed for {day:%Y-%m-%d}: HTTP {r.status_code}")
    new.append(pd.read_csv(io.StringIO(r.text), usecols=list(df.columns)))
if new:
    out = pd.concat([df, *new]).drop_duplicates()
    out.to_csv(f"{RAW}/fires.csv", index=False)
    print("added", len(out) - len(df), "hotspots; newest", out.acq_date.astype(str).max())
