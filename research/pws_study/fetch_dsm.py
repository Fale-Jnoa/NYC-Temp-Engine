"""Fetch DSMNYC (ASOS daily summary messages) with their issue times into
data/pws/dsm.csv: one row per message with the climate date, the hour it is
valid through (15/16 LST intraday, None for the final), the max so far, the
LST time of that max, and the UTC issue time from the WMO header.

    python research/pws_study/fetch_dsm.py --start 2023-11-01
"""
from __future__ import annotations

import argparse
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "pws" / "dsm.csv"
URL = "https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py"
LST = timezone(timedelta(hours=-5))

PRODUCT = re.compile(r"CXUS41 KOKX (\d{2})(\d{2})(\d{2})\s+DSMNYC\s+KNYC DS (?:COR )?(?:(\d{4}) )?"
                     r"(\d{2})/(\d{2}) (-?\d{1,3})(\d{4})/")


def parse(text: str, years: list[int]) -> list[dict]:
    out = []
    for m in PRODUCT.finditer(text):
        hd, hh, hm, valid_hhmm, dd, mm, mx, mt = m.groups()
        cdate = None
        for y in years:
            try:
                c = date(y, int(mm), int(dd))
            except ValueError:
                continue
            cdate = c if cdate is None or abs((c - date(y, 6, 1)).days) < 400 else cdate
        if cdate is None:
            continue
        # Issue: the header day-of-month on the climate date or the next two days.
        issue = None
        for k in range(0, 3):
            cand = cdate + timedelta(days=k)
            if cand.day == int(hd):
                issue = datetime(cand.year, cand.month, cand.day, int(hh), int(hm), tzinfo=timezone.utc)
                break
        if issue is None:
            continue
        t_lst = datetime(cdate.year, cdate.month, cdate.day, int(mt[:2]) % 24, int(mt[2:]), tzinfo=LST)
        out.append({"climate_date": cdate, "valid_through_lst": int(valid_hhmm[:2]) if valid_hhmm else None,
                    "max_f": float(mx), "max_time_utc": t_lst.astimezone(timezone.utc),
                    "issued_utc": issue})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-11-01")
    a = ap.parse_args()
    starts = pd.date_range(a.start, pd.Timestamp.now(), freq="MS")
    rows = []
    for s in starts:
        e = s + pd.offsets.MonthEnd(0) + pd.Timedelta(days=2)
        r = requests.get(URL, params={"pil": "DSMNYC", "sdate": f"{s:%Y-%m-%d}", "edate": f"{e:%Y-%m-%d}",
                                      "fmt": "text", "limit": "400"},
                         headers={"User-Agent": "knyc-research/1.0"}, timeout=120)
        r.raise_for_status()
        got = parse(r.text, [s.year, (s + pd.Timedelta(days=40)).year])
        rows += got
        print(f"{s:%Y-%m}: {len(got)} messages", flush=True)
        time.sleep(3)
    df = pd.DataFrame(rows).drop_duplicates(["climate_date", "issued_utc"]).sort_values("issued_utc")
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(df)} messages)")
    print("issue minute-of-hour:", df["issued_utc"].map(lambda t: t.strftime("%H:%M")).value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
