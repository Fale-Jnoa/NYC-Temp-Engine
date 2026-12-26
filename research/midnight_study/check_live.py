"""The bot's _midnight_floor must equal the studied estimate (minus the margin),
then replay the 2026-12-25 miss from the pulled logs.

    python research/midnight_study/check_live.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).parent)]
os.environ.setdefault("DISCORD_TOKEN", "x")
os.environ.setdefault("GUILD_ID", "1")
import knyc_discord_bot as bot  # noqa: E402
from run import midnight_estimate  # noqa: E402
from knyc.build_guidance_features import load_rows  # noqa: E402

df = load_rows(["valid", "tmpf"])
df["valid"] = df["valid"].astype("datetime64[ns, UTC]")
df = df.sort_values("valid").reset_index(drop=True)
df["est"] = midnight_estimate(df)
df["d"] = df["valid"].dt.tz_convert("America/New_York").dt.date
rows = df[df["valid"] >= "2025-01-01"].sample(1500, random_state=0)
bad = n_est = 0
for i, r in rows.iterrows():
    got = bot._midnight_floor(df.iloc[max(0, i - 71):i + 1], r["d"], None)
    want = r["est"] - bot.MIDNIGHT_MARGIN_F
    n_est += got is not None
    bad += (got is None) != np.isnan(want) or (got is not None and abs(got - want) > 1e-6)
print(f"parity: {len(rows)} rows, {n_est} with an estimate, {bad} mismatches")

n = pd.read_csv(ROOT / "data/server_pull/latest/nowcast_log.csv")
n["valid"] = pd.to_datetime(n["valid_t"], utc=True)
day = pd.Timestamp("2026-12-25").date()
for i, r in n[n["valid"].dt.tz_convert(bot.NY_TZ).dt.date == day].iterrows():
    dsm = {"max_f": 55.0} if r["obs_high"] == 55 else None     # as logged: DSM in from 15:51
    m = bot._midnight_floor(n.iloc[max(0, i - 71):i + 1], day, dsm)
    floor = r["obs_high"] if m is None else max(r["obs_high"], m)
    hour = r["valid"].tz_convert(bot.NY_TZ).hour
    print(f"{hour:02d}:51 posted {r['reassessed']:.1f} -> now {bot.reassess_high(r['pred_high'], floor, r['tmpf'], hour):.1f}")
sys.exit(bool(bad))
