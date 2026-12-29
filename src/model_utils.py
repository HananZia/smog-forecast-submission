"""Shared by the dashboard and the figures: predict with the version 2 model and explain it."""
import numpy as np
import pandas as pd
import shap


def predict(bundle, X):
    """Average of the four models' predictions, in µg/m³."""
    return np.mean([np.expm1(m.predict(X[bundle["cols"]])) for m in bundle["models"].values()], axis=0)


def contributions(bundle, X):
    """SHAP value of each feature, averaged over the four models (log scale, so approximate)."""
    X = X[bundle["cols"]]
    total = 0
    for model in bundle["models"].values():
        if hasattr(model, "steps"):
            filled = model[:-1].transform(X)
            last = model[-1]
            if hasattr(last, "coef_"):              # Ridge: features are scaled to mean 0
                total = total + filled * last.coef_
            else:
                total = total + shap.TreeExplainer(last).shap_values(filled)
        else:
            total = total + shap.TreeExplainer(model).shap_values(X)
    return pd.DataFrame(total / len(bundle["models"]), columns=bundle["cols"], index=X.index)
