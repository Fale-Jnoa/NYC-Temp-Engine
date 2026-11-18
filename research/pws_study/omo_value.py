"""Tests 1 and 2 of docs/PLAN_OMO_VALUE.md: does the market already trade on live
one-minute KNYC data, and what would that data have been worth to us?

Uses the Kalshi markets and candles cached by gate4_market.py (no new calls
unless the cache is missing).

    python research/pws_study/omo_value.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from knyc.build_guidance_features import load_rows  # noqa: E402
from knyc.kalshi_market import _interval  # noqa: E402
from gate4_market import NY, PWS, boot, candles_for, fee, markets_for  # noqa: E402
from opportunity import climate_day, load_1min, rhu  # noqa: E402

MIN = 60 * 10**9
PUB_LAG, DSM_LAG = 2 * MIN, 10 * MIN
LATENCIES, PRIMARY_L = (1, 3, 5, 15, 60), 3
NO_ASK_MAX, MIN_MID, REVEAL_GAP, PLACEBO_MID, PLACEBO_CLOCK = 0.97, 0.10, 30, 0.10, 60
SUBSCRIPTION_USD = 260.0


def causal_key(m: pd.DataFrame) -> pd.Series:
    """Trailing despike (11-min median, >3 F dropped) + 5-min trailing mean."""
    full = m.set_index("valid")["tmpf"].resample("1min").asfreq()
    med = full.rolling(11, min_periods=5).median()
    clean = full.where((full - med).abs() <= 3)
    return clean.rolling(5, min_periods=5).mean()


def running_max(a: np.ndarray) -> np.ndarray:
    return np.fmax.accumulate(np.where(np.isnan(a), -np.inf, a))


def step_series(avail: np.ndarray, vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Running max of values by availability time, sampled on grid (NaN before the first)."""
    ok = ~np.isnan(vals)
    avail, vals = avail[ok], vals[ok]
    if not len(avail):
        return np.full(len(grid), np.nan)
    o = np.argsort(avail, kind="stable")
    avail, cm = avail[o], np.maximum.accumulate(vals[o])
    i = np.searchsorted(avail, grid, side="right") - 1
    return np.where(i >= 0, cm[np.maximum(i, 0)], np.nan)


def first(mask: np.ndarray) -> int:
    """Index of the first True, or len(mask) if none."""
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else len(mask)


def main() -> None:
    days = sorted(pd.read_csv(PWS / "step5_test_preds.csv", usecols=["day"])["day"].unique())
    key = causal_key(load_1min())
    key_t = key.index.asi8 if key.index.tz is None else key.index.tz_convert("UTC").asi8
    key_v = key.to_numpy(float)

    hourly = load_rows(["valid", "tmpf", "mxtmpf_6hr"])
    hourly["D"] = climate_day(hourly["valid"]).astype(str)
    hourly["vt"] = hourly["valid"].astype("datetime64[ns, UTC]").astype("int64")
    by_day = {d: g for d, g in hourly.groupby("D")}
    dsm = pd.read_csv(PWS / "dsm.csv")
    dsm["avail"] = pd.to_datetime(dsm["issued_utc"], utc=True).astype("datetime64[ns, UTC]").astype("int64") + DSM_LAG
    dsm_day = {d: g for d, g in dsm.groupby("climate_date")}

    events, placebo, trades = [], [], {L: [] for L in LATENCIES}
    agree = []
    for d in days:
        w0 = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=5)
        end = pd.Timestamp(f"{d} 20:00", tz=NY).tz_convert("UTC")
        grid = np.arange(w0.value, end.value + 1, MIN, dtype=np.int64)
        n = len(grid)

        # Key: running max over the climate day, minute by minute.
        lo_i, hi_i = np.searchsorted(key_t, [w0.value, w0.value + 24 * 3600 * 10**9])
        kv_day = pd.Series(key_v[lo_i:hi_i], index=key_t[lo_i:hi_i])
        kv = kv_day.reindex(grid).to_numpy(float)
        rmax = running_max(kv)
        day_max = np.nanmax(kv_day.to_numpy()) if kv_day.notna().any() else np.nan

        # Public high.
        h = by_day.get(d)
        if h is None:
            continue
        av = [h["vt"].to_numpy() + PUB_LAG]
        vs = [h["tmpf"].to_numpy(float)]
        six = h[h["mxtmpf_6hr"].notna() & (h["valid"] - pd.Timedelta(hours=6) >= w0)]
        av.append(six["vt"].to_numpy() + PUB_LAG)
        vs.append(six["mxtmpf_6hr"].to_numpy(float))
        g = dsm_day.get(d)
        if g is not None:
            av.append(g["avail"].to_numpy())
            vs.append(g["max_f"].to_numpy(float))
        pub_r = rhu(step_series(np.concatenate(av), np.concatenate(vs), grid))

        ms, src = markets_for(pd.Timestamp(d).date())
        end_ts = int(pd.Timestamp(f"{d} 20:00", tz=NY).timestamp()) + 60
        grid_s = grid // 10**9
        clock = ((pd.DatetimeIndex(grid, tz="UTC").tz_convert(NY).hour * 60)
                 + pd.DatetimeIndex(grid, tz="UTC").tz_convert(NY).minute).to_numpy()
        brackets = []
        for m in ms:
            lo, hi = _interval(m.get("strike_type", ""), m.get("floor_strike"), m.get("cap_strike"))
            if math.isnan(lo) and math.isnan(hi):
                continue
            if m.get("result") not in ("yes", "no"):
                continue  # not settled yet: no outcome to score
            c = candles_for(m, src, end_ts)
            j = np.searchsorted(c["ts"].to_numpy(), grid_s, side="right") - 1
            ok = j >= 0
            bid = np.where(ok, c["yes_bid"].to_numpy(float)[np.maximum(j, 0)] if len(c) else np.nan, np.nan)
            ask = np.where(ok, c["yes_ask"].to_numpy(float)[np.maximum(j, 0)] if len(c) else np.nan, np.nan)
            brackets.append({"ticker": m["ticker"], "lo": lo, "hi": hi, "result": m.get("result"),
                             "bid": bid, "ask": ask, "mid": (bid + ask) / 2})
        if not brackets:
            continue
        won = [b for b in brackets if b["result"] == "yes"]
        if won and not np.isnan(day_max):
            agree.append(won[0]["lo"] <= rhu(day_max) <= won[0]["hi"])

        key0_r = rhu(np.where(np.isinf(rmax), np.nan, rmax))
        for b in brackets:
            if math.isinf(b["hi"]):
                continue
            mid = b["mid"]
            reveal = first(pub_r > b["hi"])
            # ---- Test 1: events
            t_dead = first(key0_r > b["hi"])
            if t_dead < n and t_dead >= 5 and (reveal >= n or reveal - t_dead >= REVEAL_GAP):
                m0 = mid[t_dead - 5]
                if not np.isnan(m0) and m0 >= MIN_MID:
                    ev = {"day": d, "ticker": b["ticker"], "t_dead": int(grid[t_dead]), "clock": int(clock[t_dead]),
                          "hour": int(clock[t_dead] // 60), "mid0": m0, "reveal_min": reveal - t_dead if reveal < n else None,
                          "result": b["result"]}
                    for k in (5, 15, 30):
                        tk = t_dead + k
                        ev[f"D{k}"] = (mid[tk] - m0) if (tk < reveal and tk < n and not np.isnan(mid[tk])) else np.nan
                    if reveal + 10 < n and not np.isnan(mid[reveal + 10]) and not np.isnan(ev["D15"]):
                        tot = mid[reveal + 10] - m0
                        ev["share15"] = ev["D15"] / tot if abs(tot) >= 0.02 else np.nan
                    else:
                        ev["share15"] = np.nan
                    events.append(ev)
            # ---- Test 1: placebo pool (bracket containing the public high, on a 5-min grid)
            for t in range(5, n - 30, 5):
                if not (b["lo"] <= pub_r[t] <= b["hi"]):
                    continue
                if key0_r[t + 30] > b["hi"] or pub_r[t + 30] > b["hi"]:
                    continue
                m0 = mid[t - 5]
                if np.isnan(m0):
                    continue
                placebo.append({"day": d, "clock": int(clock[t]), "mid0": m0,
                                **{f"D{k}": mid[t + k] - m0 for k in (5, 15, 30)}})
            # ---- Test 2: trades by latency
            for L in LATENCIES:
                rL = np.full(n, np.nan)
                rL[L:] = key0_r[:-L]
                s = first(rL > b["hi"])
                if s >= n or s >= reveal:
                    continue
                stop = min(reveal, n)
                no_ask = 1 - b["bid"][s:stop]
                f = first((no_ask <= NO_ASK_MAX) & ~np.isnan(no_ask))
                if f >= len(no_ask):
                    continue
                px = float(no_ask[f])
                trades[L].append({"day": d, "ticker": b["ticker"], "hour": int(clock[s] // 60),
                                  "t_signal": str(pd.Timestamp(int(grid[s]), tz="UTC").tz_convert(NY)),
                                  "reveal_after_min": (reveal - s) if reveal < n else None,
                                  "hi": b["hi"], "key_r": float(rL[s]), "pub_r": float(pub_r[s]),
                                  "no_ask_at_signal": float(1 - b["bid"][s]) if not np.isnan(b["bid"][s]) else np.nan,
                                  "wait_min": f, "price": px, "fee": fee(px), "result": b["result"],
                                  "pnl": float(b["result"] == "no") - px - fee(px)})

    ev, pl = pd.DataFrame(events), pd.DataFrame(placebo)
    out, lines = {}, ["# Live one-minute KNYC data vs Kalshi prices (test year 2026)", ""]
    lines.append(f"Key (trailing, live version): full-day max in the settled bracket on "
                 f"{np.mean(agree):.1%} of {len(agree)} days")

    # Test 1
    for k in (5, 15, 30):
        ev[f"P{k}"] = np.nan
    for i, r in ev.iterrows():
        pool = pl[(pl["day"] != r["day"]) & ((pl["clock"] - r["clock"]).abs() <= PLACEBO_CLOCK)
                  & ((pl["mid0"] - r["mid0"]).abs() <= PLACEBO_MID)]
        for k in (5, 15, 30):
            ev.at[i, f"P{k}"] = pool[f"D{k}"].mean() if len(pool) else np.nan
    ev.to_csv(PWS / "omo_events.csv", index=False)
    lines += ["", "## Test 1: does the market already trade on one-minute data?"]
    t1 = {}
    for k in (5, 15, 30):
        e = ev.dropna(subset=[f"D{k}", f"P{k}"]).copy()
        e["pnl"] = e[f"D{k}"] - e[f"P{k}"]
        if len(e) == 0:
            continue
        mean, lo, hi = boot(e)
        t1[k] = {"n": len(e), "days": int(e["day"].nunique()), "event_move": float(e[f"D{k}"].mean()),
                 "placebo_move": float(e[f"P{k}"].mean()), "d": mean, "ci": [lo, hi]}
        lines.append(f"+{k:2d} min: events n={len(e)} ({e['day'].nunique()} days) | event move "
                     f"{e[f'D{k}'].mean() * 100:+.1f}c vs placebo {e[f'P{k}'].mean() * 100:+.1f}c | "
                     f"difference {mean * 100:+.1f}c (CI {lo * 100:+.1f} to {hi * 100:+.1f})")
    r15 = t1.get(15)
    if r15 is None or r15["n"] < 20:
        v1 = "INCONCLUSIVE (<20 events)"
    else:
        v1 = ("MARKET TRADES ON IT" if r15["d"] <= -0.05 and r15["ci"][1] < 0 else "NO EVIDENCE IT DOES")
    lines.append(f"Verdict (+15 min, needs <= -5c and CI < 0): **{v1}**")
    lines.append(f"all events: {len(ev)}; median share of the full move done by +15 min: "
                 f"{ev['share15'].median():.0%} (n={ev['share15'].notna().sum()}); "
                 f"mid at t_dead-5 median {ev['mid0'].median():.2f}; by hour "
                 + ", ".join(f"{h}h {n}" for h, n in ev.groupby("hour").size().items()))
    out["test1"] = {"verdict": v1, "by_k": t1, "events": len(ev)}

    # Test 2
    lines += ["", "## Test 2: what would live one-minute data have been worth?"]
    out["test2"] = {}
    for L in LATENCIES:
        tr = pd.DataFrame(trades[L])
        tr.to_csv(PWS / f"omo_trades_L{L}.csv", index=False)
        if tr.empty:
            lines.append(f"L={L:2d} min: no trades")
            continue
        mean, lo, hi = boot(tr)
        per_year = len(tr) * 365 / len(days)
        tot_year = tr["pnl"].sum() * 365 / len(days)
        be = SUBSCRIPTION_USD / tot_year if tot_year > 0 else math.inf
        losses = tr[tr["result"] != "no"]
        verdict = None
        if L == PRIMARY_L:
            verdict = ("INCONCLUSIVE (<30 trades)" if len(tr) < 30
                       else "WORTH IT" if (mean > 0 and lo > 0) else "NOT WORTH IT AT THESE PRICES")
        out["test2"][L] = {"trades": len(tr), "days": int(tr["day"].nunique()), "mean_pnl": mean, "ci": [lo, hi],
                           "trades_per_year": per_year, "pnl_per_year_1_contract": tot_year,
                           "contracts_per_trade_to_cover_260": be, "losses": len(losses), "verdict": verdict}
        lines.append(f"L={L:2d} min: trades {len(tr)} on {tr['day'].nunique()} days (~{per_year:.0f}/yr) | "
                     f"mean {mean * 100:+.2f}c (CI {lo * 100:+.2f} to {hi * 100:+.2f}) | avg price "
                     f"{tr['price'].mean():.3f}, NO ask at signal median {tr['no_ask_at_signal'].median():.3f}, "
                     f"median wait {tr['wait_min'].median():.0f} min | ~${tot_year:+.2f}/yr per contract"
                     f" | losses {len(losses)}" + (f"  -> **{verdict}**" if verdict else ""))
        if L == PRIMARY_L:
            lines.append(f"   contracts per trade to cover ${SUBSCRIPTION_USD:.0f}/yr: "
                         f"{be:.0f}" if math.isfinite(be) else "   never covers the subscription")
            lines.append("   by hour: " + "; ".join(f"{h}h n={len(g)} {g['pnl'].mean() * 100:+.1f}c"
                                                    for h, g in tr.groupby("hour")))
            if len(losses):
                lines.append("   losing trades: " + "; ".join(f"{r.day} {r.ticker} @{r.price:.2f}"
                                                          for r in losses.itertuples()))
    (PWS / "omo_report.md").write_text("\n".join(lines), encoding="utf-8")
    (PWS / "omo_gate.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
