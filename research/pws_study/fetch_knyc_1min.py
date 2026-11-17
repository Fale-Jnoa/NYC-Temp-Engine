"""Fetch KNYC one-minute ASOS temperatures from IEM, one month per request,
into data/pws/knyc_1min/YYYY-MM.csv. Resumable; single-threaded with pauses.

    python research/pws_study/fetch_knyc_1min.py --start 2023-11 --end 2026-11
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "pws" / "knyc_1min"
URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos1min.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-11")
    ap.add_argument("--end", default="2026-11")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(a.start, a.end, freq="M")
    for m in months:
        f = OUT / f"{m}.csv"
        current = m == pd.Timestamp.now().to_period("M")
        if f.exists() and not current:
            continue
        sts = m.start_time.tz_localize("UTC") - pd.Timedelta(hours=6)   # climate-day spill-over
        ets = min(m.end_time.tz_localize("UTC") + pd.Timedelta(hours=6), pd.Timestamp.now(tz="UTC"))
        params = {"station": "NYC", "vars": "tmpf", "sts": f"{sts:%Y-%m-%dT%H:%MZ}",
                  "ets": f"{ets:%Y-%m-%dT%H:%MZ}", "sample": "1min", "what": "download",
                  "delim": "comma", "tz": "UTC"}
        for attempt in range(5):
            r = requests.get(URL, params=params, headers={"User-Agent": "knyc-research/1.0"}, timeout=300)
            if r.status_code == 200 and not r.text.startswith("Too many"):
                break
            time.sleep(20 * (attempt + 1))
        else:
            sys.exit(f"{m}: failed ({r.status_code})")
        df = pd.read_csv(io.StringIO(r.text))
        df = df.rename(columns={"valid(UTC)": "valid"})[["valid", "tmpf"]]
        df.to_csv(f, index=False)
        print(f"{m}: {len(df):,} minutes", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
