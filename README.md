# Energy Demand Forecasting: End-to-End ML Pipeline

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
