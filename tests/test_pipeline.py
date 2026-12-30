import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge

from api.main import app, get_model
from src.features import make_features
from src.monitor import psi


def sample(hours=400):
    idx = pd.date_range("2020-01-01", periods=hours, freq="h")
    return pd.Series(100 + 10 * np.sin(np.arange(hours) * 2 * np.pi / 24), index=idx)


def test_no_leakage():
    a = sample()
    b = a.copy()
    b.iloc[-24:] = 9999
    pd.testing.assert_frame_equal(make_features(a), make_features(b))


def test_api():
    s = sample()
    data = make_features(s).assign(y=s).dropna()
    model = Ridge().fit(data.drop(columns="y"), data["y"])
    app.dependency_overrides[get_model] = lambda: model
    client = TestClient(app)
    res = client.post("/forecast", json={"start": "2020-01-01T00:00:00", "values": s.tolist()})
    assert res.status_code == 200 and len(res.json()) == 24
    assert client.post("/forecast", json={"start": "2020-01-01", "values": [1]}).status_code == 422
    app.dependency_overrides.clear()


def test_psi():
    x = np.random.default_rng(0).normal(size=2000)
    assert psi(x, x) < 0.01 and psi(x, x + 2) > 0.2
