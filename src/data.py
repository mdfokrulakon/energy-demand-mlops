import pandas as pd

from .features import to_hourly

DEFAULT_PATH = "data/PJME_hourly.csv"


def load_series(path=DEFAULT_PATH) -> pd.Series:
    df = pd.read_csv(path, parse_dates=[0])
    return to_hourly(df.set_index(df.columns[0]).iloc[:, 0].rename("demand"))
