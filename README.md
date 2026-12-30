# Energy Demand Forecasting: End-to-End ML Pipeline

[![CI](https://github.com/mdfokrulakon/energy-demand-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/mdfokrulakon/energy-demand-mlops/actions/workflows/ci.yml)

Day-ahead (next 24 h) electricity demand forecasting with experiment logging,
a REST API, drift monitoring, tests, Docker and CI.

**Data:** [Hourly Energy Consumption (PJM)](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption), `PJME_hourly.csv`.

## Run (Windows)
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
kaggle datasets download -d robikscube/hourly-energy-consumption -p data --unzip
python -m src.train
python -m src.monitor
python -m uvicorn api.main:app
```
API docs: http://localhost:8000/docs. Tests: `pytest -q`.

## Demo
After training, start the API:
```bat
python -m uvicorn api.main:app
```
In a second terminal (with the virtual environment activated), forecast the 24 hours after the end of the dataset:
```bat
python scripts/demo.py
```

## Docker
Train the model first, because the image includes `models/model.joblib`.
```bat
docker build -t energy-demand .
docker run -p 8000:8000 energy-demand
```

## Project structure
```
api/       FastAPI service
src/       data loading, features, training, drift check
scripts/   demo client
tests/     pytest suite
data/      dataset (not committed)
models/    trained model (not committed)
reports/   metrics and run log
```

## Method
- Chronological split: final year test, the year before validation
- Calendar and lag features, all lags at least 24 h (tested for leakage)
- Baseline "same hour last week" against Ridge and gradient boosting
- Runs logged to `reports/runs.csv`
- PSI drift check against the same months in earlier years

## Results
See `reports/metrics.json` after training.

## Limitations
No weather or holiday features; the dataset is historical, so monitoring is simulated.

## License
[MIT](LICENSE)
