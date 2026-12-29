"""Train and compare all models, then explain the best one.

Time-based split of the Embassy data (never random):
    train       target date up to 2023-02-28
    validation  2023-03-01 to 2024-02-29   (used to pick settings and the best model)
    test        2024-03-01 to 2025-03-04   (looked at once, at the end)
Extra exam: winter 2025-26 from the low-cost sensors, which no model ever saw.
"""
import os
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT = os.path.join(os.path.dirname(__file__), "..")
TRAIN_END, VAL_END = pd.Timestamp("2023-02-28"), pd.Timestamp("2024-02-29")
HORIZONS = {"24h": 1, "48h": 2}
AQI_EDGES = [9, 35.4, 55.4, 125.4, 225.4]        # US EPA PM2.5 breakpoints
HAZARDOUS = 225.4
SEQ = 14                                          # days the GRU looks back


def load(name):
    return pd.read_csv(f"{ROOT}/data/dataset_{name}.csv", parse_dates=["date"]).set_index("date")


def features(df):
    return [c for c in df.columns if not c.startswith("target_")]


def usable(df, h):
    """Rows where we know today's PM2.5 and the answer."""
    return df[df.pm25_today.notna() & df[f"target_{h}"].notna()]


def split(df, h):
    d = usable(df, h)
    target_date = d.index + pd.Timedelta(days=HORIZONS[h])     # split on the day predicted
    return (d[target_date <= TRAIN_END],
            d[(target_date > TRAIN_END) & (target_date <= VAL_END)],
            d[target_date > VAL_END])


# ---------------- scoring ----------------
def score(y, pred, dates):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    winter = pd.DatetimeIndex(dates).month.isin([11, 12, 1])
    bad, flagged = y > HAZARDOUS, pred > HAZARDOUS
    return {
        "n": len(y),
        "MAE": np.abs(err).mean(),
        "RMSE": np.sqrt((err ** 2).mean()),
        "R2": 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "winter_MAE": np.abs(err[winter]).mean(),
        "category_acc": (np.digitize(y, AQI_EDGES, right=True) == np.digitize(pred, AQI_EDGES, right=True)).mean(),
        "hazard_recall": (bad & flagged).sum() / max(bad.sum(), 1),
        "hazard_precision": (bad & flagged).sum() / max(flagged.sum(), 1),
    }


# ---------------- models ----------------
def candidates():
    """Each model with a few settings; validation picks the winner."""
    for a in (1, 10, 100):
        yield "Ridge", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=a))
    for leaf in (2, 5, 10):
        yield "RandomForest", make_pipeline(SimpleImputer(strategy="median"),
            RandomForestRegressor(500, min_samples_leaf=leaf, max_features=0.5, random_state=0, n_jobs=-1))
    for depth in (2, 3, 4):
        yield "XGBoost", XGBRegressor(n_estimators=500, learning_rate=0.02, max_depth=depth,
                                      subsample=0.8, colsample_bytree=0.8, random_state=0)
    for leaves in (4, 8, 16):
        yield "LightGBM", LGBMRegressor(n_estimators=500, learning_rate=0.02, num_leaves=leaves,
                                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                        random_state=0, verbose=-1)


def fit(model, df, cols, h):
    model.fit(df[cols], np.log1p(df[f"target_{h}"]))   # log scale: smog spikes dominate less
    return model


def predict(model, df, cols):
    return np.expm1(model.predict(df[cols]))


class GRU(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.gru = nn.GRU(n, 32, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(32, 1))

    def forward(self, x):
        return self.out(self.gru(x)[0][:, -1]).squeeze(1)


class GRUModel:
    """Looks at the last 14 days in order. Averages 5 runs because small nets are noisy."""

    def __init__(self, full, cols, h):
        self.full, self.cols, self.h = full, cols, h

    def _windows(self, dates):
        x = self.full[self.cols].fillna(self.med)
        x = ((x - self.mean) / self.std).values.astype("float32")
        pos = self.full.index.get_indexer(dates)
        pad = np.zeros((SEQ - 1, x.shape[1]), "float32")
        x = np.vstack([pad, x])
        return torch.from_numpy(np.stack([x[p:p + SEQ] for p in pos]))

    def fit(self, train, val=None, epochs=None):
        past = self.full.loc[:train.index.max(), self.cols]      # scaling uses training days only
        self.med = past.median()
        self.mean, self.std = past.fillna(self.med).mean(), past.fillna(self.med).std() + 1e-6
        x = self._windows(train.index)
        y = torch.tensor(np.log1p(train[f"target_{self.h}"].values), dtype=torch.float32)
        self.y_mean = y.mean()
        self.nets, best_epochs = [], []
        for seed in range(5):
            torch.manual_seed(seed)
            net = GRU(x.shape[2])
            opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
            best, best_ep, best_state = np.inf, 1, None
            for ep in range(1, (epochs or 80) + 1):
                net.train()
                for idx in torch.randperm(len(x)).split(64):
                    opt.zero_grad()
                    nn.functional.smooth_l1_loss(net(x[idx]), y[idx] - self.y_mean).backward()
                    opt.step()
                if val is not None:                               # early stopping
                    net.eval()
                    with torch.no_grad():
                        p = np.expm1((net(self._windows(val.index)) + self.y_mean).numpy())
                    mae = np.abs(p - val[f"target_{self.h}"].values).mean()
                    if mae < best:
                        best, best_ep = mae, ep
                        best_state = {k: v.clone() for k, v in net.state_dict().items()}
            if best_state:
                net.load_state_dict(best_state)
            net.eval()
            self.nets.append(net)
            best_epochs.append(best_ep)
        self.best_epoch = int(np.median(best_epochs))
        return self

    def predict(self, df):
        with torch.no_grad():
            x = self._windows(df.index)
            return np.expm1(np.mean([(n(x) + self.y_mean).numpy() for n in self.nets], axis=0))


# ---------------- main ----------------
def main():
    emb, low = load("embassy"), load("lowcost")
    cols = features(emb)
    fire_cols = [c for c in cols if c.startswith("fire_")]
    os.makedirs(f"{ROOT}/models", exist_ok=True)
    val_rows, test_rows, exam_rows, preds, ablation = [], [], [], [], []

    for h in HORIZONS:
        train, val, test = split(emb, h)
        trval = pd.concat([train, val])
        low_h = usable(low, h)
        exam = low_h[(low_h.index >= "2025-10-01") & (low_h.index <= "2026-02-28")]
        print(f"\n[{h}] train {len(train)}  val {len(val)}  test {len(test)}  exam {len(exam)}")
        y_col = f"target_{h}"

        # pick the best setting of each model using validation only
        best = {}
        for name, model in candidates():
            mae = score(val[y_col], predict(fit(model, train, cols, h), val, cols), val.index)["MAE"]
            if name not in best or mae < best[name][0]:
                best[name] = (mae, model)
        gru = GRUModel(emb, cols, h).fit(train, val)

        month_avg = trval.groupby(trval.index.month)[y_col].mean()
        baselines = {
            "Persistence": lambda d: d.pm25_today.values,
            "MonthlyAverage": lambda d: d.index.month.map(month_avg).values,
        }

        # validation table
        for name, f in baselines.items():
            val_rows.append({"horizon": h, "model": name, **score(val[y_col], f(val), val.index)})
        for name, (_, model) in best.items():
            val_rows.append({"horizon": h, "model": name, **score(val[y_col], predict(model, val, cols), val.index)})
        val_rows.append({"horizon": h, "model": "GRU", **score(val[y_col], gru.predict(val), val.index)})

        # refit on train + validation, then score the untouched test set and the exam winter
        fitted = {n: (lambda m: (lambda d: predict(m, d, cols)))(fit(m, trval, cols, h))
                  for n, (_, m) in best.items()}
        gru_final = GRUModel(emb, cols, h).fit(trval, epochs=gru.best_epoch)
        fitted["GRU"] = gru_final.predict
        exam_gru = GRUModel(low, cols, h)
        exam_gru.__dict__.update({k: v for k, v in gru_final.__dict__.items() if k != "full"})

        for name, f in {**baselines, **fitted}.items():
            p = f(test)
            test_rows.append({"horizon": h, "model": name, **score(test[y_col], p, test.index)})
            preds.append(pd.DataFrame({"date": test.index, "horizon": h, "model": name,
                                       "actual": test[y_col].values, "predicted": p}))
            g = exam_gru.predict if name == "GRU" else f
            exam_rows.append({"horizon": h, "model": name, **score(exam[y_col], g(exam), exam.index)})

        # do the fire features help? same model, with and without them
        for name, (_, model) in best.items():
            for split_name, fit_on, eval_on in (("validation", train, val), ("test", trval, test),
                                                ("exam", trval, exam)):
                err = {}
                for label, c in (("with", cols), ("without", [c for c in cols if c not in fire_cols])):
                    fit(model, fit_on, c, h)
                    err[label] = np.abs(predict(model, eval_on, c) - eval_on[y_col].values)
                diff = err["without"] - err["with"]                 # positive = fires help
                ablation.append({"horizon": h, "model": name, "set": split_name,
                                 "MAE_with_fire": err["with"].mean(), "MAE_without_fire": err["without"].mean(),
                                 **block_ci(diff, eval_on.index)})

        # save the model that won on VALIDATION (not on test)
        winner = min(best, key=lambda n: best[n][0])
        final = fit(best[winner][1], trval, cols, h)
        joblib.dump({"model": final, "cols": cols, "name": winner}, f"{ROOT}/models/model_{h}.joblib")
        print(f"best tree/linear model on validation: {winner}")

    for fname, rows in (("results_validation", val_rows), ("results_test", test_rows),
                        ("results_exam_2025_26", exam_rows), ("ablation_fire", ablation)):
        table = pd.DataFrame(rows).round(3)
        table.to_csv(f"{ROOT}/reports/{fname}.csv", index=False)
        print(f"\n=== {fname} ===\n{table.to_string(index=False)}")
    pd.concat(preds).to_csv(f"{ROOT}/reports/test_predictions.csv", index=False)


def block_ci(diff, dates, n=2000):
    """95% range for the average gain. Resamples whole weeks because nearby days are alike."""
    weeks = dates.to_period("W").astype(str)
    groups = [diff[weeks == w] for w in np.unique(weeks)]
    sums, sizes = np.array([g.sum() for g in groups]), np.array([len(g) for g in groups])
    idx = np.random.default_rng(0).integers(0, len(groups), (n, len(groups)))
    means = sums[idx].sum(1) / sizes[idx].sum(1)
    return {"gain": diff.mean(), "gain_low": np.percentile(means, 2.5), "gain_high": np.percentile(means, 97.5)}


if __name__ == "__main__":
    main()
