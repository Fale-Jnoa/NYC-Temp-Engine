"""Steps 1-2 of docs/PLAN_PWS_STUDY.md.

1. Is KNYC's one-minute climate-day max the CLI high?
2. How big is the hidden peak (CLI vs the hourly readings everyone sees), how
   often does it change the winning 2 F bracket, and how long before the public
   data (hourly :51 temps + 6-hour max groups) reveals it?

    python research/pws_study/opportunity.py
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from knyc.build_guidance_features import load_rows  # noqa: E402

START, END = "2023-11-01", "2026-11-15"
NY = "America/New_York"
MIN_COVERAGE = 0.95


def rhu(x):
    """Round half up (as the bot and the scorer do)."""
    return np.floor(np.asarray(x, float) + 0.5)


def load_1min() -> pd.DataFrame:
    files = sorted(glob.glob(str(ROOT / "data" / "pws" / "knyc_1min" / "*.csv")))
    m = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    m["valid"] = pd.to_datetime(m["valid"], utc=True)
    m["tmpf"] = pd.to_numeric(m["tmpf"], errors="coerce")
    return m.dropna().drop_duplicates("valid").sort_values("valid").reset_index(drop=True)


def answer_key(m: pd.DataFrame) -> pd.DataFrame:
    """Official-high proxy: despiked one-minute temps (drop minutes > 3 F from
    the 11-minute rolling median), then a 5-minute trailing mean, as ASOS
    derives its daily max. Reproduces the CLI high on 99% of well-covered days
    (the raw one-minute max is 1 F high on a third of days)."""
    full = m.set_index("valid")["tmpf"].resample("1min").asfreq()
    med = full.rolling(11, center=True, min_periods=5).median()
    clean = full.where((full - med).abs() <= 3)
    avg5 = clean.rolling(5, min_periods=5).mean()
    out = pd.DataFrame({"valid": full.index, "raw": full.to_numpy(), "avg5": avg5.to_numpy()})
    return out.dropna(subset=["raw"]).reset_index(drop=True)


def climate_day(valid: pd.Series) -> pd.Series:
    """Civil date D whose LST climate window [D 05Z, D+1 05Z) contains valid."""
    return (valid - pd.Timedelta(hours=5)).dt.date


def main() -> None:
    m = answer_key(load_1min())
    m["D"] = climate_day(m["valid"])
    rows = load_rows(["valid", "tmpf", "mxtmpf_6hr", "target_high"])
    rows["D_civil"] = rows["valid"].dt.tz_convert(NY).dt.date
    cli = rows.dropna(subset=["target_high"]).groupby("D_civil")["target_high"].first()
    days = [d for d in cli.index if pd.Timestamp(START).date() <= d <= pd.Timestamp(END).date()]

    # ── Step 1 ─────────────────────────────────────────────────────────────
    g = m.groupby("D").agg(raw=("raw", "max"), avg5=("avg5", "max"), size=("raw", "size"))
    g = g.reindex(days)
    g["cli"] = cli.reindex(days)
    g["cov"] = g["size"] / 1440
    good = g[g["cov"] >= MIN_COVERAGE].dropna()
    print(f"STEP 1  days {len(days)}, with >= {MIN_COVERAGE:.0%} one-minute coverage: {len(good)}")
    for col, label in (("raw", "raw one-minute max (pre-registered)"),
                       ("avg5", "despiked 5-minute average (ASOS definition)")):
        diff = rhu(good[col]) - good["cli"]
        print(f"  {label}: == CLI on {(diff == 0).mean():.1%}; +1 F {(diff == 1).mean():.1%}; "
              f"|diff| >= 2 {(diff.abs() >= 2).mean():.1%}")
    step1_ok = (rhu(good["avg5"]) == good["cli"]).mean() >= 0.90
    print(f"  decision rule (>= 90%) with the corrected definition: {'PASS' if step1_ok else 'FAIL'}\n")

    # ── Step 2 ─────────────────────────────────────────────────────────────
    w0 = {d: pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=5) for d in days}
    r = rows[rows["valid"].notna()].copy()
    r["D"] = climate_day(r["valid"])
    # ASOS daily summary messages: intraday max-so-far issued ~20:15Z and ~21:15Z
    # (valid through 15:00 / 16:00 LST), final ~05:15Z next day. Counted as public
    # 10 minutes after the WMO header time.
    dsm = pd.read_csv(ROOT / "data" / "pws" / "dsm.csv", parse_dates=["issued_utc"])
    dsm["climate_date"] = pd.to_datetime(dsm["climate_date"]).dt.date
    dsm["avail"] = pd.to_datetime(dsm["issued_utc"], utc=True) + pd.Timedelta(minutes=10)
    dsm["label"] = dsm["valid_through_lst"].map(lambda v: "final DSM" if pd.isna(v) else f"DSM thru {int(v)} LST")
    dsm_by_day = {d: list(zip(g["avail"], g["max_f"], g["label"])) for d, g in dsm.groupby("climate_date")}
    recs = []
    for d in good.index:
        a = float(good.at[d, "cli"])
        h = r[r["D"] == d]
        if len(h) < 20:
            continue
        hourly_max = h["tmpf"].max()
        # public events: hourly temps, plus 6-h max groups whose window lies inside the day
        ev_t = [(t, v, "hourly") for t, v in zip(h["valid"], h["tmpf"])]
        six = h[h["mxtmpf_6hr"].notna() & (h["valid"] - pd.Timedelta(hours=6) >= w0[d])]
        ev_6 = [(t, v, "6-hr group") for t, v in zip(six["valid"], six["mxtmpf_6hr"])]
        ev = sorted(ev_t + ev_6 + dsm_by_day.get(d, []), key=lambda x: x[0])
        hit = next(((t, lab) for t, v, lab in ev if rhu(v) >= a), (None, None))
        reveal, reveal_src = hit
        hit_old = next((t for t, v, lab in sorted(ev_t + ev_6, key=lambda x: x[0]) if rhu(v) >= a), None)
        mm = m[m["D"] == d]
        reach = mm.loc[rhu(mm["avg5"]) >= a, "valid"].min()
        gap = a - rhu(hourly_max)
        recs.append({"D": d, "cli": a, "hourly_max": hourly_max, "gap": gap,
                     "bracket_change": min(max(gap, 0), 2) / 2,
                     "reach": reach, "reveal": reveal, "reveal_src": reveal_src,
                     "lead_min_no_dsm": (hit_old - reach).total_seconds() / 60 if hit_old is not None and pd.notna(reach) else np.nan,
                     "lead_min": (reveal - reach).total_seconds() / 60 if reveal is not None and pd.notna(reach) else np.nan,
                     "reach_hour": reach.tz_convert(NY).hour if pd.notna(reach) else np.nan,
                     "reveal_hour": reveal.tz_convert(NY).hour if reveal is not None else np.nan})
    s = pd.DataFrame(recs)
    print(f"STEP 2  days analysed: {len(s)}")
    print(f"  hidden peak (CLI - rounded hourly max): {s['gap'].value_counts().sort_index().to_dict()}")
    print(f"  >= 1 F on {(s['gap'] >= 1).mean():.1%} of days, >= 2 F on {(s['gap'] >= 2).mean():.1%}")
    bc = s["bracket_change"].mean()
    print(f"  expected share of days the hidden peak changes the winning 2 F bracket: {bc:.1%}")
    hid = s[s["gap"] >= 1]
    print(f"  on hidden-peak days: true high reached at (NY hour) median {hid['reach_hour'].median():.0f}, "
          f"IQR {hid['reach_hour'].quantile(.25):.0f}-{hid['reach_hour'].quantile(.75):.0f}")
    print(f"  public data reveals it: {hid['reveal'].notna().mean():.0%} of those days during the climate day; "
          f"reveal hour median {hid['reveal_hour'].median():.0f}")
    print(f"  revealed first by: {hid['reveal_src'].value_counts(normalize=True).round(2).to_dict()}")
    print(f"  (without DSMs the median lead would be {hid['lead_min_no_dsm'].median():.0f} min)")
    lead = hid["lead_min"]
    print(f"  lead (reveal - reached): median {lead.median():.0f} min, IQR {lead.quantile(.25):.0f}-"
          f"{lead.quantile(.75):.0f}, share >= 60 min {(lead >= 60).mean():.0%}")
    print("  by month: share of days with a >= 1 F hidden peak")
    s["month"] = pd.to_datetime(s["D"].astype(str)).dt.month
    print("   " + "  ".join(f"{k}:{v:.0%}" for k, v in s.groupby("month")["gap"].apply(lambda x: (x >= 1).mean()).items()))
    afternoon = hid["reach_hour"].between(11, 19).mean()
    print(f"  hidden-peak days whose high is reached 11:00-19:59 local: {afternoon:.0%}")
    step2_ok = bc >= 0.15 and lead.median() >= 30
    print(f"  decision rule (bracket change >= 15% and median lead >= 30 min): {'PASS' if step2_ok else 'FAIL'}")
    out = ROOT / "data" / "pws" / "opportunity_days.csv"
    s.to_csv(out, index=False)
    print(f"\nper-day table: {out}")


if __name__ == "__main__":
    main()
