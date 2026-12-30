"""Drift check: the latest 30 days against the same months in earlier years."""
import argparse
import json

import joblib
import numpy as np

from .data import DEFAULT_PATH, load_series
from .features import make_features


def psi(reference, current, bins=10):
    """Population Stability Index. Above 0.2 is commonly treated as drift."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-4, None)
    c = np.clip(np.histogram(current, edges)[0] / len(current), 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def main(path=DEFAULT_PATH):
    series = load_series(path)
    recent = series[-24 * 30:]
    earlier = series[:-24 * 30]
    reference = earlier[earlier.index.month.isin(recent.index.month.unique())]
    X = make_features(series).loc[recent.index]
    pred = joblib.load("models/model.joblib")["model"].predict(X)
    mape = float(np.mean(np.abs(recent - pred) / recent) * 100)
    value = psi(reference, recent)
    # Note: these recent hours were part of the test year, not of model training
    print(json.dumps({"psi": value, "drift": value > 0.2, "recent_mape": mape}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_PATH)
    main(ap.parse_args().data)
