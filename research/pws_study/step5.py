"""Steps 3-5 of docs/PLAN_PWS_STUDY.md: clean stations, build decision-time
features, train public-only vs public+stations models, apply the gate.

Decision times: every 5 min, 12:00-20:00 NY local, climate days 2023-11-01 to
2026-11-15 (train through 2025-12-31, test 2026). At each time t the question
is P(official high >= E) for E = (rounded public max so far) + 1 and + 2. The
public view at t: hourly :51 METARs (public 2 min after valid), 6-hour max
groups, and DSMs (public 10 min after the WMO header). Stations: Weather
Underground history, readings public 2 min after their timestamp.

    python research/pws_study/step5.py
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from knyc.build_guidance_features import load_rows  # noqa: E402
from opportunity import answer_key, climate_day, load_1min, rhu  # noqa: E402

NY = "America/New_York"
OUT = ROOT / "data" / "pws"
START, END = "2023-11-01", "2026-11-15"
TEST_FROM = pd.Timestamp("2026-01-01").date()
VAL_FROM = pd.Timestamp("2025-10-01").date()        # early-stopping slice inside the train window
STATIONS = ["KNYNEWYO1796", "KNYNEWYO1596", "KNYNEWYO1686", "KNYNEWYO1421", "KNYNEWYO270",
            "KNYNEWYO2087", "KNYNEWYO2109", "KNYNEWYO758"]
PUB_LAG = pd.Timedelta(minutes=2)
DSM_LAG = pd.Timedelta(minutes=10)
ST_LAG = pd.Timedelta(minutes=2)
ST_TOL = pd.Timedelta(minutes=16)                    # a station reading older than this is "missing"
MIN = 60_000_000_000                                 # ns per minute


# ── Step 3: clean stations ──────────────────────────────────────────────────
def load_station(sid: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(str(OUT / "stations" / sid / "*.csv")))
    if not files:
        return None
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d["t"] = pd.to_datetime(d["obsTimeUtc"], utc=True)
    d = d.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    for c in ("tempAvg", "tempHigh", "solarRadiationHigh"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    ok = d["tempAvg"].between(-20, 115) & d["tempHigh"].between(-20, 120)
    med = d["tempAvg"].rolling(11, center=True, min_periods=5).median()
    ok &= (d["tempAvg"] - med).abs().fillna(0) <= 5
    d = d[ok].reset_index(drop=True)
    d["tempHigh"] = d[["tempHigh", "tempAvg"]].max(axis=1)
    return d[["t", "tempAvg", "tempHigh", "solarRadiationHigh"]]


class Series:
    """Fast as-of / window-max lookups on one station."""

    def __init__(self, d: pd.DataFrame):
        self.t = d["t"].astype("datetime64[ns, UTC]").to_numpy().astype("datetime64[ns]").astype(np.int64)
        self.avg = d["tempAvg"].to_numpy(float)
        self.high = d["tempHigh"].to_numpy(float)
        self.solar = d["solarRadiationHigh"].to_numpy(float)

    def asof(self, x: np.ndarray, arr: np.ndarray, tol=ST_TOL) -> np.ndarray:
        i = np.searchsorted(self.t, x, side="right") - 1
        ok = (i >= 0) & (x - self.t[np.maximum(i, 0)] <= tol.value)
        return np.where(ok, arr[np.maximum(i, 0)], np.nan)

    def window_max(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """max tempHigh over (a, b]."""
        i0 = np.searchsorted(self.t, a, side="right")
        i1 = np.searchsorted(self.t, b, side="right")
        out = np.full(len(a), np.nan)
        for k in range(len(a)):
            if i1[k] > i0[k]:
                out[k] = self.high[i0[k]:i1[k]].max()
        return out


# ── Step 4: decision-time rows ──────────────────────────────────────────────
def build_rows() -> pd.DataFrame:
    hourly = load_rows(["valid", "tmpf", "mxtmpf_6hr", "target_high"])
    hourly["D"] = climate_day(hourly["valid"])
    hourly["civil"] = hourly["valid"].dt.tz_convert(NY).dt.date
    cli = hourly.dropna(subset=["target_high"]).groupby("civil")["target_high"].first()
    dsm = pd.read_csv(OUT / "dsm.csv")
    dsm["climate_date"] = pd.to_datetime(dsm["climate_date"]).dt.date
    dsm["avail"] = pd.to_datetime(dsm["issued_utc"], utc=True) + DSM_LAG
    key = answer_key(load_1min()).set_index("valid")["avg5"]
    key_t = key.index.astype("datetime64[ns, UTC]").to_numpy().astype("datetime64[ns]").astype(np.int64)
    key_v = key.to_numpy(float)

    st = {}
    for sid in STATIONS:
        d = load_station(sid)
        if d is not None and len(d):
            st[sid] = Series(d)
    print(f"stations loaded: {', '.join(f'{k} ({len(v.t):,})' for k, v in st.items())}")

    days = [d for d in cli.index if pd.Timestamp(START).date() <= d <= pd.Timestamp(END).date()]
    hourly_t = hourly["valid"].astype("datetime64[ns, UTC]").to_numpy().astype("datetime64[ns]").astype(np.int64)
    hourly_tmp = hourly["tmpf"].to_numpy(float)
    by_day = {d: g for d, g in hourly.groupby("D")}
    dsm_day = {d: g for d, g in dsm.groupby("climate_date")}
    out = []
    for day in days:
        h = by_day.get(day)
        if h is None or len(h) < 12:
            continue
        w0 = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=5)
        taus = pd.date_range(pd.Timestamp(f"{day} 12:00", tz=NY), pd.Timestamp(f"{day} 20:00", tz=NY),
                             freq="5min").tz_convert("UTC")
        tau = taus.asi8
        hv = h["valid"].astype("datetime64[ns, UTC]").to_numpy().astype("datetime64[ns]").astype(np.int64)
        htmp = h["tmpf"].to_numpy(float)
        six_ok = (h["mxtmpf_6hr"].notna() & (h["valid"] - pd.Timedelta(hours=6) >= w0)).to_numpy()
        hmx = h["mxtmpf_6hr"].to_numpy(float)
        g = dsm_day.get(day)
        rec = {"day": np.repeat(day, len(tau)), "tau": tau}
        n_avail = np.searchsorted(hv + PUB_LAG.value, tau, side="right")
        pub_h = np.array([np.nanmax(htmp[:k]) if k else np.nan for k in n_avail])
        pub_h_idx = np.array([int(np.nanargmax(htmp[:k])) if k and not np.all(np.isnan(htmp[:k])) else -1
                              for k in n_avail])
        pub_6 = np.array([np.nanmax(np.where(six_ok[:k], hmx[:k], np.nan)) if k and six_ok[:k].any() else np.nan
                          for k in n_avail])
        if g is not None:
            ga = g["avail"].astype("datetime64[ns, UTC]").to_numpy().astype("datetime64[ns]").astype(np.int64)
            gm = g["max_f"].to_numpy(float)
            pub_d = np.array([gm[ga <= x].max() if (ga <= x).any() else np.nan for x in tau])
        else:
            pub_d = np.full(len(tau), np.nan)
        pub = np.fmax(np.fmax(pub_h, pub_6), pub_d)
        last_i = n_avail - 1
        last_v = np.where(last_i >= 0, hv[np.maximum(last_i, 0)], 0)
        last_t = np.where(last_i >= 0, htmp[np.maximum(last_i, 0)], np.nan)
        prev_t = np.where(last_i >= 1, htmp[np.maximum(last_i - 1, 0)], np.nan)
        rec.update({"pub_max": pub, "pub_hourly": pub_h, "dsm_seen": ~np.isnan(pub_d),
                    "dsm_minus_hourly": pub_d - pub_h, "last_t": last_t, "tend1": last_t - prev_t,
                    "mins_since_last": (tau - last_v) / MIN, "n_hourly": n_avail})
        pubmax_time = np.where(pub_h_idx >= 0, hv[np.maximum(pub_h_idx, 0)], 0)

        # Answer key at decision time (for the nowcast gate and diagnostics).
        ki = np.searchsorted(key_t, tau - ST_LAG.value, side="right") - 1
        kok = (ki >= 0) & (tau - ST_LAG.value - key_t[np.maximum(ki, 0)] <= 5 * MIN)
        rec["knyc_now"] = np.where(kok, key_v[np.maximum(ki, 0)], np.nan)
        # Old bot's method needs the last 4 :51 readings (any day).
        gi = np.searchsorted(hourly_t + PUB_LAG.value, tau, side="right") - 1
        last4_t = np.stack([hourly_t[np.maximum(gi - k, 0)] for k in range(4)], axis=1)
        last4_v = np.stack([hourly_tmp[np.maximum(gi - k, 0)] for k in range(4)], axis=1)

        x = tau - ST_LAG.value
        for sid, s in st.items():
            now = s.asof(x, s.avg)
            at51 = s.asof(last_v, s.avg, tol=pd.Timedelta(minutes=10))
            rec[f"{sid}_d_now"] = now - at51
            rec[f"{sid}_max_since51"] = s.window_max(last_v, x) - at51
            daymax = s.window_max(np.full(len(x), w0.value - 1), x)
            at_pub = s.asof(pubmax_time, s.avg, tol=pd.Timedelta(minutes=10))
            rec[f"{sid}_bump"] = np.where(pub_h_idx >= 0, daymax - at_pub, np.nan)
            bias = np.nanmedian(np.stack([s.asof(last4_t[:, k], s.avg, tol=pd.Timedelta(minutes=10)) - last4_v[:, k]
                                          for k in range(4)], axis=1), axis=1)
            rec[f"{sid}_oldest"] = now - bias           # old bot: station minus its 4-h level bias
            if sid == "KNYNEWYO1796":
                rec["solar"] = s.asof(x, s.solar)
        out.append(pd.DataFrame(rec))
    df = pd.concat(out, ignore_index=True)
    df["cli"] = df["day"].map(cli)
    loc = pd.to_datetime(df["tau"], utc=True).dt.tz_convert(NY)
    df["hour_frac"] = loc.dt.hour + loc.dt.minute / 60
    df["month"] = loc.dt.month
    df["pub_r"] = rhu(df["pub_max"])
    df["pub_frac"] = df["pub_max"] - df["pub_r"]
    df["last_minus_pub"] = df["last_t"] - df["pub_max"]
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    for f in ("d_now", "max_since51", "bump"):
        cols = [c for c in df if c.endswith(f"_{f}")]
        with np.errstate(all="ignore"):
            df[f"st_{f}_med"] = np.nanmedian(df[cols].to_numpy(float), axis=1)
            df[f"st_{f}_max"] = np.nanmax(df[cols].to_numpy(float), axis=1)
    df["st_n"] = df[[c for c in df if c.endswith("_d_now")]].notna().sum(axis=1)
    return df


PUBLIC = ["hour_frac", "month", "offset", "pub_frac", "last_minus_pub", "tend1", "mins_since_last",
          "dsm_seen", "dsm_minus_hourly", "n_hourly"]
STATION = PUBLIC + ["st_d_now_med", "st_d_now_max", "st_max_since51_med", "st_max_since51_max",
                    "st_bump_med", "st_bump_max", "st_n", "solar"]


def long_form(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for off in (1, 2):
        p = df.copy()
        p["offset"] = off
        p["y"] = (p["cli"] >= p["pub_r"] + off).astype(float)
        parts.append(p)
    return pd.concat(parts, ignore_index=True).dropna(subset=["pub_max", "cli"])


def fit_predict(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> np.ndarray:
    params = {"objective": "binary:logistic", "eval_metric": "logloss", "max_depth": 4, "eta": 0.05,
              "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 20, "seed": 42}
    dtr = xgb.DMatrix(train[cols].astype(float), label=train["y"])
    dva = xgb.DMatrix(val[cols].astype(float), label=val["y"])
    m = xgb.train(params, dtr, 2000, evals=[(dva, "val")], early_stopping_rounds=50, verbose_eval=False)
    return m.predict(xgb.DMatrix(test[cols].astype(float)), iteration_range=(0, m.best_iteration + 1))


def day_ci(df: pd.DataFrame, a: str, b: str, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    by = df.assign(d=df[a] - df[b]).groupby("day")["d"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(by), size=(n, len(by)))
    m = by["sum"].to_numpy()[idx].sum(1) / by["count"].to_numpy()[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    cache = OUT / "decision_rows.csv"
    if cache.exists() and "--rebuild" not in sys.argv:
        df = pd.read_csv(cache)
        df["day"] = pd.to_datetime(df["day"]).dt.date
    else:
        df = build_rows()
        df.to_csv(cache, index=False)
    df = aggregate(df)
    print(f"decision rows: {len(df):,} over {df['day'].nunique()} days")
    report, gate = [], {}

    def p(s=""):
        print(s)
        report.append(s)

    # ── Gate 1: current-temperature nowcast at 13-15h ─────────────────────
    t = df[(df["day"] >= TEST_FROM) & df["hour_frac"].between(13, 15.99) & df["knyc_now"].notna()].copy()
    old_cols = [c for c in df if c.endswith("_oldest")]
    t["old"] = np.nanmedian(t[old_cols].to_numpy(float), axis=1)
    t["new"] = t["last_t"] + t["st_d_now_med"]
    t["persist"] = t["last_t"]
    t = t.dropna(subset=["old", "new"])
    mae = {k: float((t[k] - t["knyc_now"]).abs().mean()) for k in ("persist", "old", "new")}
    g1 = mae["old"] - mae["new"] >= 0.2
    gate["G1"] = {"pass": bool(g1), "mae": mae, "n": len(t)}
    p("# PWS study, step 5 (test year 2026)")
    p()
    p(f"Gate 1, current-temperature nowcast at 13-15h vs KNYC's 5-minute average (n={len(t):,}):")
    p(f"  last hourly reading {mae['persist']:.2f} F | old bot method {mae['old']:.2f} F | "
      f"stations' change since :51 {mae['new']:.2f} F  -> {'PASS' if g1 else 'FAIL'} (needs >= 0.20 better than old)")

    # ── Gate 2/3: final-high probabilities ────────────────────────────────
    L = long_form(df)
    tr = L[L["day"] < VAL_FROM]
    va = L[(L["day"] >= VAL_FROM) & (L["day"] < TEST_FROM)]
    te = L[L["day"] >= TEST_FROM].copy()
    te["p_pub"] = fit_predict(tr, va, te, PUBLIC)
    te["p_st"] = fit_predict(tr, va, te, STATION)
    te["b_pub"] = (te["p_pub"] - te["y"]) ** 2
    te["b_st"] = (te["p_st"] - te["y"]) ** 2
    bp, bs = te["b_pub"].mean(), te["b_st"].mean()
    lo, hi = day_ci(te, "b_st", "b_pub")
    g2 = (bs <= 0.8 * bp) and hi < 0
    gate["G2"] = {"pass": bool(g2), "brier_public": bp, "brier_stations": bs, "ci_diff": [lo, hi],
                  "n_rows": len(te), "n_days": te["day"].nunique()}
    p()
    p(f"Gate 2, P(official high >= public max + 1 / + 2), 12:00-20:00, {te['day'].nunique()} test days:")
    p(f"  Brier public-only {bp:.4f} | with stations {bs:.4f} | change {(bs / bp - 1) * 100:+.1f}% "
      f"(CI of difference [{lo:+.4f}, {hi:+.4f}]) -> {'PASS' if g2 else 'FAIL'} (needs <= -20%, CI < 0)")
    te["hb"] = te["hour_frac"].astype(int)
    p("  by hour:   " + "  ".join(f"{h}h {g['b_pub'].mean():.3f}->{g['b_st'].mean():.3f}"
                                   for h, g in te.groupby("hb")))
    p("  base rate y: " + ", ".join(f"+{o}: {te.loc[te.offset == o, 'y'].mean():.1%}" for o in (1, 2)))

    dec = pd.qcut(te["p_st"], 10, duplicates="drop")
    cal = te.groupby(dec, observed=True).agg(pred=("p_st", "mean"), obs=("y", "mean"), n=("y", "size"))
    g3 = bool(((cal["obs"] - cal["pred"]).abs() <= 0.10).all())
    gate["G3"] = {"pass": g3, "worst": float((cal["obs"] - cal["pred"]).abs().max())}
    p()
    p(f"Gate 3, calibration of the station model by decile: worst gap {gate['G3']['worst']:.3f} -> "
      f"{'PASS' if g3 else 'FAIL'} (needs <= 0.10)")
    p("  " + "  ".join(f"{r.pred:.2f}/{r.obs:.2f}" for r in cal.itertuples()))

    gate["G4"] = {"pass": None, "note": "no minute-level Kalshi price history in hand; untested"}
    p()
    p("Gate 4, market check: untested (no minute-level Kalshi price history yet).")
    (OUT / "step5_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (OUT / "step5_gate.json").write_text(json.dumps(gate, indent=2, default=float))
    te[["day", "tau", "offset", "y", "p_pub", "p_st", "pub_max", "cli", "st_n"]].to_csv(OUT / "step5_test_preds.csv", index=False)


if __name__ == "__main__":
    main()
