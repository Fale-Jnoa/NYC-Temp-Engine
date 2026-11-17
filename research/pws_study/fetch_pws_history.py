"""Backfill Weather Underground PWS history (one call per station per day) into
data/pws/stations/<ID>/YYYY-MM.csv. Resumable: days already saved are
skipped. The API key is read from .env (`wunderground`) and never printed.

    python research/pws_study/fetch_pws_history.py --stations KNYNEWYO1796,KNYNEWYO1686 --start 2023-11-01
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "pws" / "stations"
URL = "https://api.weather.com/v2/pws/history/all"
COLS = ["obsTimeUtc", "epoch", "qcStatus", "tempHigh", "tempLow", "tempAvg",
        "dewptAvg", "windspeedAvg", "solarRadiationHigh", "uvHigh", "lat", "lon"]


def api_key() -> str:
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and line.split("=", 1)[0].strip().lower() == "wunderground":
            return line.split("=", 1)[1].strip().strip('"\'')
    sys.exit("no `wunderground` key in .env")


def flatten(obs: list[dict]) -> pd.DataFrame:
    rows = []
    for o in obs:
        imp = o.get("imperial") or {}
        rows.append({"obsTimeUtc": o.get("obsTimeUtc"), "epoch": o.get("epoch"),
                     "qcStatus": o.get("qcStatus"), "tempHigh": imp.get("tempHigh"),
                     "tempLow": imp.get("tempLow"), "tempAvg": imp.get("tempAvg"),
                     "dewptAvg": imp.get("dewptAvg"), "windspeedAvg": imp.get("windspeedAvg"),
                     "solarRadiationHigh": o.get("solarRadiationHigh"), "uvHigh": o.get("uvHigh"),
                     "lat": o.get("lat"), "lon": o.get("lon")})
    return pd.DataFrame(rows, columns=COLS)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", required=True)
    ap.add_argument("--start", default="2023-11-01")
    ap.add_argument("--end", default=str((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)).date()))
    ap.add_argument("--pause", type=float, default=0.6)
    a = ap.parse_args()
    key, calls = api_key(), 0
    session = requests.Session()
    for sid in a.stations.split(","):
        sdir = OUT / sid
        sdir.mkdir(parents=True, exist_ok=True)
        done_file = sdir / "_days_done.txt"
        done = set(done_file.read_text().split()) if done_file.exists() else set()
        days = [d for d in pd.date_range(a.start, a.end, freq="D") if d.strftime("%Y%m%d") not in done]
        empty = 0
        for d in days:
            ds = d.strftime("%Y%m%d")
            for attempt in range(4):
                try:
                    r = session.get(URL, timeout=30, params={"stationId": sid, "date": ds, "format": "json",
                                                             "units": "e", "numericPrecision": "decimal",
                                                             "apiKey": key})
                    calls += 1
                    if r.status_code in (200, 204):
                        break
                    if r.status_code in (401, 403):
                        sys.exit(f"{sid} {ds}: HTTP {r.status_code} - key rejected")
                except requests.RequestException:
                    pass
                time.sleep(10 * (attempt + 1))
            else:
                print(f"{sid} {ds}: giving up for now", flush=True)
                continue
            obs = r.json().get("observations", []) if r.status_code == 200 and r.text.strip() else []
            if obs:
                df = flatten(obs)
                f = sdir / f"{d:%Y-%m}.csv"
                df.to_csv(f, mode="a", header=not f.exists(), index=False)
            else:
                empty += 1
            with open(done_file, "a") as fh:
                fh.write(ds + "\n")
            time.sleep(a.pause)
        print(f"{sid}: {len(days)} days requested, {empty} empty; calls so far {calls}", flush=True)


if __name__ == "__main__":
    main()
