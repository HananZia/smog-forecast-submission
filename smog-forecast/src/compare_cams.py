"""Compare version 2 with CAMS, an existing global air-quality model, on the same test days."""
import joblib, numpy as np, pandas as pd, requests
from improve import TRAIN_END, table, with_forecast
from model_utils import predict
from train import ROOT, HORIZONS, usable, score

r = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=300, params=dict(
    latitude=31.55, longitude=74.34, start_date="2022-08-01", end_date="2025-03-04",
    hourly="pm2_5", timezone="Asia/Karachi"))
r.raise_for_status()
h = pd.DataFrame(r.json()["hourly"]); h["time"] = pd.to_datetime(h.time)
g = h.set_index("time").pm2_5.resample("D")
cams = g.mean().where(g.count() >= 18)
cams.to_csv(f"{ROOT}/data/raw/cams_daily.csv")

# CAMS may be consistently high or low here: one correction factor, learned before the test year
actual = table("embassy", "24h").pm25_today
past = pd.concat([actual, cams], axis=1).loc[:TRAIN_END].dropna()
factor = past.pm25_today.sum() / past.pm2_5.sum()

rows = []
for name, ahead in HORIZONS.items():
    emb = table("embassy", name)
    test = usable(emb, name)
    test = test[test.index + pd.Timedelta(days=ahead) > TRAIN_END]
    c = cams.reindex(test.index + pd.Timedelta(days=ahead)).values
    ok = ~np.isnan(c)
    y, dates = test[f"target_{name}"][ok], test.index[ok]
    ours = predict(joblib.load(f"{ROOT}/models/model_v2_{name}.joblib"), with_forecast(test, name))[ok]
    for label, p in (("CAMS raw", c[ok]), ("CAMS corrected", c[ok] * factor), ("Ours (v2)", ours),
                     ("Persistence", test.pm25_today.values[ok])):
        rows.append({"horizon": name, "model": label, **score(y, p, dates)})

out = pd.DataFrame(rows).round(3)
out.to_csv(f"{ROOT}/reports/cams_comparison.csv", index=False)
print("correction factor", round(factor, 2))
print(out[["horizon", "model", "n", "MAE", "winter_MAE", "category_acc", "hazard_recall", "hazard_precision"]].to_string(index=False))
