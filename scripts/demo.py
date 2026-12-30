"""Send the last week of demand to the running API and print the next 24 hours."""
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import load_series  # noqa: E402

history = load_series()[-168:]
body = {"start": history.index[0].isoformat(), "values": history.tolist()}
request = Request("http://localhost:8000/forecast", json.dumps(body).encode(),
                  {"Content-Type": "application/json"})
with urlopen(request) as response:
    for row in json.load(response):
        print(f"{row['time']}  {row['mw']:>10.1f} MW")
