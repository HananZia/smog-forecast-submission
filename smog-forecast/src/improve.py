"""Version 2: test each improvement separately and keep only the ones that work.

RULES (fixed before looking at any result):
  * Judge on walk-forward validation over three past years, all before March 2024.
  * Keep a change only if winter (Nov-Jan) error goes down AND all-year error does not go up.
  * Pick the final model by the average of all-year and winter error on validation.
  * The test year is scored once, at the end, next to version 1.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from build_dataset import RAW, LAHORE, clean_hourly
from train import ROOT, HORIZONS, load, usable, score, block_ci

FOLDS = [("2021-03-01", "2022-02-28"), ("2022-03-01", "2023-02-28"), ("2023-03-01", "2024-02-29")]
TRAIN_END = pd.Timestamp("2024-02-29")          # same final training data as version 1
WEATHER = ["temperature_2m", "relative_humidity_2m", "surface_pressure", "precipitation",
           "wind_speed_10m", "wind_u", "wind_v", "cloud_cover"]


# ---------------- extra features ----------------
def daily_weather(frame):
    """Daily averages (rain is a total) from hourly weather."""
    f = frame.copy()
    rad = np.deg2rad(f.wind_direction_10m)
    f["wind_u"], f["wind_v"] = f.wind_speed_10m * np.sin(rad), f.wind_speed_10m * np.cos(rad)
    g = f[WEATHER].resample("D")
    d = g.mean()
    d["precipitation"] = g.precipitation.sum(min_count=18)
    return d.where(g.count() >= 18)


def observed_weather():
    return daily_weather(pd.read_csv(f"{RAW}/weather.csv", parse_dates=["time"]).set_index("time"))


def forecast_weather(ahead):
    f = pd.read_csv(f"{RAW}/forecasts.csv", parse_dates=["time"]).set_index("time")
    suffix = f"_previous_day{ahead}"
    return daily_weather(f[[c for c in f if c.endswith(suffix)]].rename(columns=lambda c: c[:-len(suffix)]))


def hourly_city(source):
    if source == "embassy":
        d = pd.read_csv(f"{RAW}/pm25_embassy.csv", parse_dates=["time"])
        return clean_hourly(d).set_index("time").pm25
    def median_of(file, min_stations=1):
        raw = pd.read_csv(f"{RAW}/{file}", parse_dates=["time"])
        t = pd.DataFrame({n: clean_hourly(g).set_index("time").pm25 for n, g in raw.groupby("station")})
        return t.median(axis=1).where(t.count(axis=1) >= min_stations)
    if source != "live":
        return median_of("pm25_lowcost.csv")
    # live view: an hour counts only if 5+ sensors reported, else one sensor would speak for the city
    city = median_of("pm25_lowcost.csv", min_stations=5)
    if os.path.exists(f"{RAW}/pm25_live.csv"):
        city = city.combine_first(median_of("pm25_live.csv", min_stations=5))
    return city


def recent_hours(source):
    """What the last hours of the day looked like (all known by midnight)."""
    s = hourly_city(source)
    day = s.index.normalize()
    out = pd.DataFrame({
        "pm_last6h": s[s.index.hour >= 18].groupby(day[s.index.hour >= 18]).mean(),
        "pm_morning": s[s.index.hour < 12].groupby(day[s.index.hour < 12]).mean(),
        "pm_daymax": s.groupby(day).max(),
    })
    out["pm_last_vs_day"] = out.pm_last6h - s.groupby(day).mean()
    return out


def fire_transport():
    """Fires weighted by strength, closeness, and how directly the wind carries them to us."""
    f = pd.read_csv(f"{RAW}/fires.csv", parse_dates=["acq_date"])
    f = f[f.confidence.astype(str) != "l"]
    w = observed_weather()
    lat1, lon1 = np.deg2rad(LAHORE)
    lat2, lon2 = np.deg2rad(f.latitude.values), np.deg2rad(f.longitude.values)
    dlon = lon2 - lon1
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    dist = 2 * 6371 * np.arcsin(np.sqrt(a))
    bearing = np.arctan2(np.sin(dlon) * np.cos(lat2),
                         np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon))
    wind_from = np.arctan2(f.acq_date.map(w.wind_u), f.acq_date.map(w.wind_v))
    weight = f.frp.values * np.exp(-dist / 250) * np.clip(np.cos(bearing - wind_from.values), 0, None)
    d = pd.Series(weight, index=f.acq_date).groupby(level=0).sum().reindex(w.index).fillna(0)
    d.loc[d.index > f.acq_date.max()] = np.nan
    return pd.DataFrame({"fire_transport": d, "fire_transport_3day": d.rolling(3).sum()})


def table(name, h):
    """Version-1 table plus all the new columns."""
    df = load(name)
    df = df.join(recent_hours(name)).join(fire_transport())
    nxt = observed_weather().shift(-HORIZONS[h])            # weather ON the day we predict
    return df.join(nxt.add_prefix("next_"))


def with_forecast(df, h):
    """Swap the actual target-day weather for the forecast that existed at the time."""
    ahead = HORIZONS[h]
    fc = forecast_weather(ahead).shift(-ahead).add_prefix("next_")
    out = df.copy()
    out[list(fc.columns)] = fc.reindex(out.index)
    return out


# ---------------- models ----------------
def make(kind):
    if kind == "Ridge":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=30))
    if kind == "RandomForest":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestRegressor(400, min_samples_leaf=5, max_features=0.5, random_state=0, n_jobs=-1))
    if kind == "XGBoost":
        return XGBRegressor(n_estimators=500, learning_rate=0.02, max_depth=3, subsample=0.8,
                            colsample_bytree=0.8, random_state=0)
    return LGBMRegressor(n_estimators=500, learning_rate=0.02, num_leaves=8, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)


def columns(steps):
    base = [c for c in load("embassy").columns if not c.startswith("target_")]
    if "weather_forecast" in steps:
        base += [f"next_{c}" for c in WEATHER]
    if "recent_hours" in steps:
        base += ["pm_last6h", "pm_morning", "pm_daymax", "pm_last_vs_day"]
    if "fire_transport" in steps:
        base += ["fire_transport", "fire_transport_3day"]
    return base


def fit_predict(kind, train, evaluate, h, steps):
    """'predict_change' learns how much tomorrow differs from today (in log scale)."""
    cols = columns(steps)
    y = np.log1p(train[f"target_{h}"])
    start_tr, start_ev = 0, 0
    if "predict_change" in steps:
        start_tr, start_ev = np.log1p(train.pm25_today), np.log1p(evaluate.pm25_today)
    weight = None
    if "weight_winter" in steps:
        weight = np.where(train.index.month.isin([11, 12, 1]), 2.0, 1.0)
    model = make(kind)
    key = {f"{model.steps[-1][0]}__sample_weight": weight} if hasattr(model, "steps") else {"sample_weight": weight}
    model.fit(train[cols], y - start_tr, **key)
    return np.expm1(model.predict(evaluate[cols]) + start_ev), model


def rows_before(df, h, date):
    d = usable(df, h)
    return d[d.index + pd.Timedelta(days=HORIZONS[h]) < date]


def cross_validate(df, h, kinds, steps):
    """Pool the predictions of all folds; a model never sees its own validation year."""
    ys, ps, dates = [], [], []
    for start, end in FOLDS:
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        d = usable(df, h)
        target = d.index + pd.Timedelta(days=HORIZONS[h])
        val = d[(target >= start) & (target <= end)]
        train = rows_before(df, h, start)
        ps.append(np.mean([fit_predict(k, train, val, h, steps)[0] for k in kinds], axis=0))
        ys.append(val[f"target_{h}"]); dates.append(val.index)
    y = pd.concat(ys)
    s = score(y, np.concatenate(ps), y.index)
    return s["MAE"], s["winter_MAE"]


def main():
    log, test_rows, final_info = [], [], {}
    v1 = pd.read_csv(f"{ROOT}/reports/test_predictions.csv", parse_dates=["date"])
    for h in HORIZONS:
        emb = table("embassy", h)
        low = table("lowcost", h)

        # 1. add one change at a time, using RandomForest + LightGBM together as the judge
        judge, kept = ["RandomForest", "LightGBM"], []
        mae, winter = cross_validate(emb, h, judge, kept)
        log.append({"horizon": h, "change": "version 1 features", "MAE": mae, "winter_MAE": winter, "kept": True})
        for step in ["weather_forecast", "recent_hours", "predict_change", "weight_winter", "fire_transport"]:
            m, w = cross_validate(emb, h, judge, kept + [step])
            keep = bool(w < winter and m <= mae)
            log.append({"horizon": h, "change": step, "MAE": m, "winter_MAE": w, "kept": keep})
            if keep:
                kept, mae, winter = kept + [step], m, w

        # 2. choose the model (or an average of models) on validation
        options = {k: [k] for k in ["Ridge", "RandomForest", "XGBoost", "LightGBM"]}
        options["Average of 4"] = ["Ridge", "RandomForest", "XGBoost", "LightGBM"]
        scores = {name: cross_validate(emb, h, kinds, kept) for name, kinds in options.items()}
        for name, (m, w) in scores.items():
            log.append({"horizon": h, "change": f"model: {name}", "MAE": m, "winter_MAE": w, "kept": None})
        best = min(scores, key=lambda n: sum(scores[n]))
        final_info[h] = (kept, best)

        # 3. the final exam, once
        train = rows_before(emb, h, TRAIN_END + pd.Timedelta(days=1))
        test = usable(emb, h)
        test = test[test.index + pd.Timedelta(days=HORIZONS[h]) > TRAIN_END]
        low_h = usable(low, h)
        exam = low_h[(low_h.index >= "2025-10-01") & (low_h.index <= "2026-02-28")]
        models = {}
        for set_name, data in (("test 2024-25", test), ("winter 2025-26", exam)):
            y = data[f"target_{h}"]
            for label, frame in (("v2", with_forecast(data, h)), ("v2 if forecast were perfect", data)):
                out = [fit_predict(k, train, frame, h, kept) for k in options[best]]
                pred = np.mean([p for p, _ in out], axis=0)
                models = {k: m for k, (_, m) in zip(options[best], out)}
                test_rows.append({"horizon": h, "set": set_name, "model": label, **score(y, pred, data.index)})
                if label == "v2" and set_name == "test 2024-25":
                    final_pred = pred
            test_rows.append({"horizon": h, "set": set_name, "model": "Persistence",
                              **score(y, data.pm25_today, data.index)})

        # 4. is v2 really better than v1 and than persistence? (same days, 95% range)
        old_name = joblib.load(f"{ROOT}/models/model_{h}.joblib")["name"]
        old = v1[(v1.horizon == h) & (v1.model == old_name)].set_index("date").predicted.reindex(test.index)
        y = test[f"target_{h}"]
        test_rows.append({"horizon": h, "set": "test 2024-25", "model": "v1", **score(y, old, test.index)})
        for against, other in (("v1", old.values), ("Persistence", test.pm25_today.values)):
            gain = np.abs(other - y.values) - np.abs(final_pred - y.values)
            for part, mask in (("all year", np.ones(len(y), bool)), ("winter", test.index.month.isin([11, 12, 1]))):
                ci = block_ci(gain[mask], test.index[mask])
                final_info.setdefault("ci", []).append({"horizon": h, "against": against, "part": part, **ci})
        joblib.dump({"models": models, "steps": kept, "cols": columns(kept), "name": best},
                    f"{ROOT}/models/model_v2_{h}.joblib")
        print(f"{h}: kept {kept}, model = {best}")

    for name, rows in (("v2_validation_log", log), ("v2_results", test_rows), ("v2_gain_ranges", final_info["ci"])):
        t = pd.DataFrame(rows).round(3)
        t.to_csv(f"{ROOT}/reports/{name}.csv", index=False)
        print(f"\n=== {name} ===\n{t.to_string(index=False)}")


if __name__ == "__main__":
    main()
