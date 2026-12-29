"""Version 2, extra step: does the GRU improve the forecast?

Same rules as improve.py: walk-forward validation on three years before March 2024.
RESULT: not adopted. Against the average of 4, adding the GRU did not lower winter
validation error at 24h, and lowered it by only 0.002 at 48h, which is noise.
Test and exam numbers are recorded for information and were not used to decide.

Early stopping uses the last 12 months INSIDE the training data, never the year being scored.
"""
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from improve import (FOLDS, TRAIN_END, columns, fit_predict, rows_before, table, with_forecast)
from train import ROOT, HORIZONS, SEQ, GRU, usable, score, block_ci

FOUR = ["Ridge", "RandomForest", "XGBoost", "LightGBM"]
SEEDS = 5


def train_nets(full, cols, train, h, epochs, weighted, stop_on=None):
    """Train SEEDS networks. With stop_on, return the best epoch count instead of fixed epochs."""
    past = full.loc[:train.index.max(), cols]                    # statistics from training days only
    med = past.median()
    mean, std = past.fillna(med).mean(), past.fillna(med).std() + 1e-6

    def windows(frame, dates):
        x = ((frame[cols].fillna(med) - mean) / std).values.astype("float32")
        x = np.vstack([np.zeros((SEQ - 1, x.shape[1]), "float32"), x])
        return torch.from_numpy(np.stack([x[p:p + SEQ] for p in frame.index.get_indexer(dates)]))

    x = windows(full, train.index)
    y = torch.tensor(np.log1p(train[f"target_{h}"].values), dtype=torch.float32)
    w = torch.tensor(np.where(train.index.month.isin([11, 12, 1]), 2.0, 1.0) if weighted
                     else np.ones(len(train)), dtype=torch.float32)
    y_mean = y.mean()
    nets, best_epochs = [], []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        net = GRU(len(cols))
        opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-3)
        best, best_epoch = np.inf, 1
        for epoch in range(1, epochs + 1):
            net.train()
            for idx in torch.randperm(len(x)).split(64):
                opt.zero_grad()
                loss = nn.functional.smooth_l1_loss(net(x[idx]), y[idx] - y_mean, reduction="none")
                (loss * w[idx]).sum().div(w[idx].sum()).backward()
                opt.step()
            if stop_on is not None:
                net.eval()
                with torch.no_grad():
                    p = np.expm1((net(windows(full, stop_on.index)) + y_mean).numpy())
                mae = np.abs(p - stop_on[f"target_{h}"].values).mean()
                if mae < best:
                    best, best_epoch = mae, epoch
        net.eval()
        nets.append(net)
        best_epochs.append(best_epoch)

    def predict(frame, dates):
        with torch.no_grad():
            xx = windows(frame, dates)
            return np.expm1(np.mean([(n(xx) + y_mean).numpy() for n in nets], axis=0))

    state = dict(nets=[n.state_dict() for n in nets], med=med, mean=mean, std=std, y_mean=float(y_mean))
    return predict, int(np.median(best_epochs)), state


def gru_fit(full, cols, train, h, weighted):
    """1) find the number of epochs on an inner split  2) retrain on all of the training data."""
    cut = train.index.max() - pd.Timedelta(days=365)
    inner, stop = train[train.index <= cut], train[train.index > cut]
    _, epochs, _ = train_nets(full, cols, inner, h, 80, weighted, stop_on=stop)
    predict, _, state = train_nets(full, cols, train, h, epochs, weighted)
    return predict, epochs, state


def main():
    log, rows, gains = [], [], []
    for h, ahead in HORIZONS.items():
        bundle = joblib.load(f"{ROOT}/models/model_v2_{h}.joblib")
        steps, cols = bundle["steps"], bundle["cols"]
        weighted = "weight_winter" in steps
        emb = table("embassy", h)

        ys, dates, p4, pg = [], [], [], []
        for start, end in FOLDS:
            d = usable(emb, h)
            target = d.index + pd.Timedelta(days=ahead)
            val = d[(target >= start) & (target <= end)]
            train = rows_before(emb, h, pd.Timestamp(start))
            p4.append(np.mean([fit_predict(k, train, val, h, steps)[0] for k in FOUR], axis=0))
            predict, epochs, _ = gru_fit(emb, cols, train, h, weighted)
            pg.append(predict(emb, val.index))
            ys.append(val[f"target_{h}"]); dates.append(val.index)
            print(h, "fold", start[:4], "epochs", epochs, flush=True)
        y, p4, pg = pd.concat(ys), np.concatenate(p4), np.concatenate(pg)
        options = {"Average of 4": p4, "GRU alone": pg, "Average of 5": (4 * p4 + pg) / 5}
        val_scores = {n: score(y, p, y.index) for n, p in options.items()}
        chosen = min(val_scores, key=lambda n: val_scores[n]["MAE"] + val_scores[n]["winter_MAE"])
        for n, s in val_scores.items():
            log.append({"horizon": h, "model": n, "MAE": s["MAE"], "winter_MAE": s["winter_MAE"], "lowest_score": n == chosen})

        # now, and only now, look at the test year and the extra exam
        train = rows_before(emb, h, TRAIN_END + pd.Timedelta(days=1))
        test = usable(emb, h)
        test = test[test.index + pd.Timedelta(days=ahead) > TRAIN_END]
        low = table("lowcost", h)
        exam = usable(low, h)
        exam = exam[(exam.index >= "2025-10-01") & (exam.index <= "2026-02-28")]
        predict, epochs, state = gru_fit(emb, cols, train, h, weighted)
        for set_name, data, full in (("test 2024-25", test, emb), ("winter 2025-26", exam, low)):
            frame = with_forecast(full, h)
            four = np.mean([np.expm1(m.predict(frame.loc[data.index, cols]))
                            for m in bundle["models"].values()], axis=0)
            gru = predict(frame, data.index)
            preds = {"Average of 4": four, "GRU alone": gru, "Average of 5": (4 * four + gru) / 5}
            for n, p in preds.items():
                rows.append({"horizon": h, "set": set_name, "model": n, "lowest_score": n == chosen,
                             **score(data[f"target_{h}"], p, data.index)})
            if chosen != "Average of 4":
                actual = data[f"target_{h}"].values
                diff = np.abs(four - actual) - np.abs(preds[chosen] - actual)
                winter = data.index.month.isin([11, 12, 1])
                for part, mask in (("all", np.ones(len(data), bool)), ("winter", winter)):
                    gains.append({"horizon": h, "set": set_name, "part": part, **block_ci(diff[mask], data.index[mask])})

    for name, data in (("gru_validation", log), ("gru_results", rows), ("gru_gain_ranges", gains)):
        t = pd.DataFrame(data).round(3)
        t.to_csv(f"{ROOT}/reports/{name}.csv", index=False)
        print(f"\n=== {name} ===\n{t.to_string(index=False) if len(t) else '(none)'}")


if __name__ == "__main__":
    main()
