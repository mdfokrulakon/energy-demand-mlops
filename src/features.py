import numpy as np
import pandas as pd

HORIZON = 24
MIN_HISTORY = 168  # one week


def to_hourly(series: pd.Series) -> pd.Series:
    """Sort, merge duplicate hours and fill gaps (daylight saving changes)."""
    series = series.groupby(level=0).mean().sort_index()
    return series.asfreq("h").interpolate(limit_direction="both")


def make_features(series: pd.Series) -> pd.DataFrame:
    """Every demand feature is at least 24 h old, so a day-ahead forecast is valid."""
    idx = series.index
    return pd.DataFrame({
        "hour": idx.hour,
        "dayofweek": idx.day_of_week,
        "month": idx.month,
        "lag_24": series.shift(24),
        "lag_48": series.shift(48),
        "lag_168": series.shift(168),
        "mean_prev_day": series.shift(24).rolling(24).mean(),
    }, index=idx)


def forecast_next_day(model, history: pd.Series) -> pd.Series:
    history = to_hourly(history)
    if len(history) < MIN_HISTORY:
        raise ValueError(f"Need at least {MIN_HISTORY} hours of history")
    future = pd.date_range(history.index[-1] + pd.Timedelta(hours=1), periods=HORIZON, freq="h")
    extended = pd.concat([history, pd.Series(np.nan, index=future)])
    return pd.Series(model.predict(make_features(extended).loc[future]), index=future)
