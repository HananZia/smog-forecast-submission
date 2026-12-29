"""Figures and error analysis for the version 2 model."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from improve import TRAIN_END, table, with_forecast
from model_utils import contributions, predict
from train import ROOT, HORIZONS, HAZARDOUS, usable

FIG = f"{ROOT}/reports/figures"

for h, ahead in HORIZONS.items():
    bundle = joblib.load(f"{ROOT}/models/model_v2_{h}.joblib")
    emb = table("embassy", h)
    test = usable(emb, h)
    test = test[test.index + pd.Timedelta(days=ahead) > TRAIN_END]
    X = with_forecast(test, h)
    values = contributions(bundle, X)

    winter = X.index.month.isin([11, 12, 1])
    shap.summary_plot(values.values[winter], X.loc[winter, bundle["cols"]], max_display=12, show=False)
    plt.title(f"What drives the {h} forecast (winter test days)")
    plt.tight_layout(); plt.savefig(f"{FIG}/v2_shap_{h}.png", dpi=150); plt.close()
    values.abs().mean().sort_values(ascending=False).round(4).to_csv(
        f"{ROOT}/reports/v2_shap_importance_{h}.csv", header=["mean_abs_shap"])

    d = pd.DataFrame({"date": test.index + pd.Timedelta(days=ahead), "actual": test[f"target_{h}"].values,
                      "predicted": predict(bundle, X)})
    s = d.set_index("date").reindex(pd.date_range(d.date.min(), d.date.max()))
    plt.figure(figsize=(12, 4))
    plt.plot(s.index, s.actual, label="actual"); plt.plot(s.index, s.predicted, label="predicted (version 2)")
    plt.axhline(HAZARDOUS, ls="--", c="grey", label="hazardous")
    plt.ylabel("PM2.5 (µg/m³)"); plt.title(f"Test year, {h} ahead"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{FIG}/v2_test_{h}.png", dpi=150); plt.close()

    d["error"] = d.predicted - d.actual
    worst = d.reindex(d.error.abs().sort_values(ascending=False).index).head(8)
    worst.round(1).to_csv(f"{ROOT}/reports/v2_worst_errors_{h}.csv", index=False)
    print(f"\n{h}: MAE {d.error.abs().mean():.3f}")
    print(values[winter].abs().mean().sort_values(ascending=False).head(8).round(3).to_string())
    print(worst.round(0).to_string(index=False))
