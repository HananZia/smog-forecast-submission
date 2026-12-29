"""Download NASA FIRMS (VIIRS) fire hotspots for Punjab (Pakistan + India)."""
import os, io, time, requests, pandas as pd
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
KEY = os.environ["FIRMS_KEY"]
RAW = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
BBOX = "69,27,79,34"          # west,south,east,north: covers Punjab on both sides of the border

if __name__ == "__main__":
    frames = []
    for start in pd.date_range("2019-01-01", "2026-12-20", freq="5D"):
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{KEY}/VIIRS_SNPP_SP/{BBOX}/5/{start:%Y-%m-%d}"
        for attempt in range(5):
            r = requests.get(url, timeout=120)
            if r.status_code == 200 and r.text.startswith("latitude"):
                frames.append(pd.read_csv(io.StringIO(r.text), usecols=["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence"]))
                break
            time.sleep(5 * (attempt + 1))
        else:
            print("failed", start)
        if len(frames) % 50 == 0: print(start.date(), sum(len(f) for f in frames), "rows so far", flush=True)

    df = pd.concat(frames).drop_duplicates()
    df.to_csv(f"{RAW}/fires.csv", index=False)
    print(df.shape, df["acq_date"].min(), df["acq_date"].max())
