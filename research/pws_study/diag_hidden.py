"""python research/pws_study/diag_hidden.py

Diagnostic (not a gate): when KNYC's official 5-min average has ALREADY
reached the target degree but the public view doesn't show it, do stations
raise the probability more than public-only?"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "research/pws_study"))
from opportunity import answer_key, load_1min, rhu, climate_day

P = pd.read_csv(ROOT / "data/pws/step5_test_preds.csv")
R = pd.read_csv(ROOT / "data/pws/decision_rows.csv", usecols=["day", "tau", "pub_r"])
P = P.merge(R, on=["day", "tau"], how="left")
k = answer_key(load_1min())
k = k[k["valid"] >= pd.Timestamp("2025-12-31", tz="UTC")].copy()
k["D"] = climate_day(k["valid"]).astype(str)
k["t"] = k["valid"].astype("datetime64[ns, UTC]").astype("int64")
k = k.sort_values("t")
k["runmax"] = k.groupby("D")["avg5"].cummax()
P = P.sort_values("tau")
m = pd.merge_asof(P, k[["t", "D", "runmax"]].rename(columns={"t": "tau", "D": "kd"}), on="tau", direction="backward")
m = m[m["kd"] == m["day"]]
m["reached"] = rhu(m["runmax"]) >= m["pub_r"] + m["offset"]
m["state"] = np.where(m["reached"], "A already reached (hidden)",
              np.where(m["y"] == 1, "B will reach later", "C never reaches"))
m["hour"] = pd.to_datetime(m["tau"], utc=True).dt.tz_convert("America/New_York").dt.hour
def brier(g, c): return float(((g[c] - g["y"]) ** 2).mean())
print(f"rows {len(m):,} (test 2026, offsets +1/+2)")
for s, g in m.groupby("state"):
    print(f"{s}: n={len(g):6,}  y-rate={g['y'].mean():.3f}  mean p_pub={g['p_pub'].mean():.3f}  p_st={g['p_st'].mean():.3f}  "
          f"Brier pub={brier(g,'p_pub'):.3f} st={brier(g,'p_st'):.3f}")
A = m[m["reached"]]
for thr in (0.5, 0.7, 0.9):
    print(f"  hidden-reached rows with p>={thr}: public {np.mean(A['p_pub']>=thr):.1%}  stations {np.mean(A['p_st']>=thr):.1%}")
print("hidden-reached rows by hour (n, mean p_pub -> p_st):")
for h, g in A.groupby("hour"):
    print(f"  {h:2d}h n={len(g):5,}  {g['p_pub'].mean():.3f} -> {g['p_st'].mean():.3f}")
# false alarms: among rows never reaching, how often p>=0.7
C = m[m["state"].str.startswith("C")]
print(f"never-reach rows with p>=0.7: public {np.mean(C['p_pub']>=0.7):.2%}  stations {np.mean(C['p_st']>=0.7):.2%}")
print(f"key/CLI agreement on reached rows (y==1): {A['y'].mean():.3f}")
