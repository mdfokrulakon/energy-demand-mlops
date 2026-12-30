import argparse
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from .data import DEFAULT_PATH, load_series
from .features import make_features

YEAR = 24 * 365


def scores(y, pred):
    err = np.abs(y - pred)
    return {"mae": float(err.mean()), "mape": float((err / np.abs(y)).mean() * 100)}


def main(path=DEFAULT_PATH):
    series = load_series(path)
    data = make_features(series).assign(y=series).dropna()
    # Time order: older years train, then one year validation, then one year test
    train, val, test = data[:-2 * YEAR], data[-2 * YEAR:-YEAR], data[-YEAR:]
    X = [c for c in data.columns if c != "y"]
    models = {
        "ridge": Ridge(),
        "hgb_small": HistGradientBoostingRegressor(max_iter=200, random_state=42),
        "hgb_large": HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05,
                                                   max_leaf_nodes=63, random_state=42),
    }
    results = {"naive_last_week": scores(val["y"], val["lag_168"])}
    for name, model in models.items():
        model.fit(train[X], train["y"])
        results[name] = scores(val["y"], model.predict(val[X]))

    # Experiment log: one row per model per run
    log = pd.DataFrame(results).T.rename_axis("model").reset_index()
    log.insert(0, "run", datetime.now().isoformat(timespec="seconds"))
    Path("reports").mkdir(exist_ok=True)
    log.to_csv("reports/runs.csv", mode="a", index=False,
               header=not Path("reports/runs.csv").exists())
    print(log.to_string(index=False))

    best = min(models, key=lambda n: results[n]["mape"])
    model = models[best].fit(data[:-YEAR][X], data[:-YEAR]["y"])
    report = {"model": best,
              "test": scores(test["y"], model.predict(test[X])),
              "test_naive_last_week": scores(test["y"], test["lag_168"])}
    Path("reports/metrics.json").write_text(json.dumps(report, indent=2))
    Path("models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "name": best}, "models/model.joblib")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_PATH)
    main(ap.parse_args().data)
