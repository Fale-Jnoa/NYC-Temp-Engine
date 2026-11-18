"""Gate 4 of docs/PLAN_PWS_STUDY.md: market check against Kalshi prices.

Applies the trading rule locked in the plan ("Gate 4 trading rule") to the
official step 5 test predictions, for the station model (p_st) and the
public-only model (p_pub). Raw Kalshi responses are cached under
data/pws/kalshi/ so reruns make no calls.

    python research/pws_study/gate4_market.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from knyc.kalshi_market import _interval, event_ticker  # noqa: E402

B = "https://external-api.kalshi.com/trade-api/v2"
PWS = ROOT / "data/pws"
CACHE = PWS / "kalshi"
EDGE, MIN_TRADES, DRAWS, SEED = 0.05, 30, 10_000, 0
NY = "America/New_York"


def get(path: str, params: dict, cache_name: str) -> dict:
    f = CACHE / cache_name
    if f.exists():
        return json.loads(f.read_text())
    for attempt in range(5):
        r = requests.get(B + path, params=params, timeout=30, headers={"User-Agent": "knyc-research/1.0"})
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 + 3 * attempt)
            continue
        if r.status_code == 404:
            js = {"_status": 404}
            break
        r.raise_for_status()
        js = r.json()
        break
    else:
        raise RuntimeError(f"{path}: gave up after retries")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(js))
    time.sleep(0.08)
    return js


def markets_for(day) -> tuple[list[dict], str]:
    ev = event_ticker(day)
    ms = get("/historical/markets", {"event_ticker": ev, "limit": 200}, f"markets/{ev}_hist.json").get("markets") or []
    if ms:
        return ms, "hist"
    ms = get("/markets", {"event_ticker": ev, "limit": 200}, f"markets/{ev}_live.json").get("markets") or []
    return ms, "live"


def candles_for(m: dict, src: str, end_ts: int) -> pd.DataFrame:
    t = m["ticker"]
    start = int(pd.Timestamp(m["open_time"]).timestamp())
    path = (f"/historical/markets/{t}/candlesticks" if src == "hist"
            else f"/series/KXHIGHNY/markets/{t}/candlesticks")
    out, s = [], start
    while s < end_ts:           # 12-hour chunks keep each response well under any per-call cap
        e = min(s + 12 * 3600, end_ts)
        js = get(path, {"start_ts": s, "end_ts": e, "period_interval": 1}, f"candles/{t}_{s}_{e}.json")
        out += js.get("candlesticks") or []
        s = e
    rows = [{"ts": c["end_period_ts"], "yes_ask": _close(c.get("yes_ask")), "yes_bid": _close(c.get("yes_bid"))}
            for c in out]
    return pd.DataFrame(rows, columns=["ts", "yes_ask", "yes_bid"]).drop_duplicates("ts").sort_values("ts")


def _close(side: dict | None) -> float:
    """Close price of a candle side. The historical archive names it `close`, the
    live API `close_dollars`; reading only one silently drops the other's days."""
    v = (side or {}).get("close", (side or {}).get("close_dollars"))
    return float(v) if v is not None else np.nan


def fee(price: float) -> float:
    return math.ceil(round(0.07 * price * (1 - price) * 100, 9)) / 100


def boot(tr: pd.DataFrame) -> tuple[float, float, float]:
    g = tr.groupby("day")["pnl"].agg(["sum", "count"])
    s, n = g["sum"].to_numpy(), g["count"].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(g), size=(DRAWS, len(g)))
    means = s[idx].sum(1) / n[idx].sum(1)
    return float(s.sum() / n.sum()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    P = pd.read_csv(PWS / "step5_test_preds.csv")
    R = pd.read_csv(PWS / "decision_rows.csv", usecols=["day", "tau", "pub_r"])
    P = P.merge(R, on=["day", "tau"], how="left")
    days = sorted(P["day"].unique())
    print(f"test days {len(days)}  ({days[0]} .. {days[-1]})")

    rows, src_n, miss = [], {"hist": 0, "live": 0}, []
    for i, d in enumerate(days):
        day = pd.Timestamp(d).date()
        ms, src = markets_for(day)
        if not ms:
            miss.append(d)
            continue
        src_n[src] += 1
        end_ts = int(pd.Timestamp(f"{d} 20:00", tz=NY).timestamp()) + 60
        for m in ms:
            lo, hi = _interval(m.get("strike_type", ""), m.get("floor_strike"), m.get("cap_strike"))
            if math.isnan(lo) and math.isnan(hi):
                continue
            if m.get("result") not in ("yes", "no"):
                continue  # not settled yet: no outcome to score
            c = candles_for(m, src, end_ts)
            rows.append({"day": d, "ticker": m["ticker"], "lo": lo, "hi": hi,
                         "result": m.get("result"), "candles": c})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(days)} days fetched")
    print(f"markets: {src_n['hist']} days historical, {src_n['live']} live, {len(miss)} with no markets {miss[:5]}")
    mk = pd.DataFrame(rows)
    print(f"contracts {len(mk)}, max candles in one contract {max(len(r) for r in mk['candles'])}")

    pw = P.pivot_table(index=["day", "tau", "pub_r"], columns="offset", values=["p_st", "p_pub"]).reset_index()
    pw.columns = [f"{a}_{b}" if b != "" else a for a, b in pw.columns]
    res = {}
    for model in ("p_st", "p_pub"):
        trades, skips = [], {"top": 0, "no_edge_pred": 0, "no_bracket": 0, "no_quote": 0, "bad_price": 0}
        for d, g in pw.groupby("day"):
            dm = mk[mk["day"] == d]
            if dm.empty:
                continue
            done = set()
            for _, r in g.sort_values("tau").iterrows():
                cur = dm[(dm["lo"] <= r["pub_r"]) & (r["pub_r"] <= dm["hi"])]
                if len(cur) != 1:
                    skips["no_bracket"] += 1
                    continue
                c = cur.iloc[0]
                if c["ticker"] in done:
                    continue
                if math.isinf(c["hi"]):
                    skips["top"] += 1
                    continue
                k = int(c["hi"] + 1 - r["pub_r"])
                p_ge = r.get(f"{model}_{k}", np.nan) if k in (1, 2) else np.nan
                if pd.isna(p_ge):
                    skips["no_edge_pred"] += 1
                    continue
                cd = c["candles"]
                j = np.searchsorted(cd["ts"].to_numpy(), r["tau"] / 1e9, side="right") - 1
                if j < 0:
                    skips["no_quote"] += 1
                    continue
                ya, yb = cd["yes_ask"].iloc[j], cd["yes_bid"].iloc[j]
                p_win = 1 - p_ge
                sig = None
                if not pd.isna(ya) and 0.01 < ya < 0.99 and p_win - ya - fee(ya) >= EDGE:
                    sig = ("YES", ya)
                elif not pd.isna(yb) and 0.01 < 1 - yb < 0.99 and (1 - p_win) - (1 - yb) - fee(1 - yb) >= EDGE:
                    sig = ("NO", 1 - yb)
                if sig is None:
                    if pd.isna(ya) and pd.isna(yb):
                        skips["bad_price"] += 1
                    continue
                side, px = sig
                won = (c["result"] == "yes") == (side == "YES")
                hour = pd.Timestamp(int(r["tau"]), tz="UTC").tz_convert(NY).hour
                trades.append({"day": d, "tau": r["tau"], "hour": hour, "ticker": c["ticker"], "side": side,
                               "price": px, "fee": fee(px), "p_win_model": p_win if side == "YES" else 1 - p_win,
                               "won": won, "pnl": float(won) - px - fee(px)})
                done.add(c["ticker"])
        tr = pd.DataFrame(trades)
        tr.to_csv(PWS / f"gate4_trades_{model}.csv", index=False)
        res[model] = (tr, skips)

    lines = ["# PWS study, gate 4: market check (test year 2026)", ""]
    out = {}
    for model, (tr, skips) in res.items():
        name = "stations (p_st)" if model == "p_st" else "public only (p_pub)"
        if len(tr) == 0:
            lines.append(f"{name}: no trades")
            continue
        mean, lo, hi = boot(tr)
        verdict = ("INCONCLUSIVE (<30 trades)" if len(tr) < MIN_TRADES
                   else "PASS" if (mean > 0 and lo > 0) else "FAIL")
        out[model] = {"trades": len(tr), "days": int(tr["day"].nunique()), "mean_pnl": mean, "ci": [lo, hi],
                      "hit_rate": float(tr["won"].mean()), "total_pnl": float(tr["pnl"].sum()),
                      "verdict": verdict if model == "p_st" else "reported only", "skips": skips}
        lines += [f"## {name}",
                  f"trades {len(tr)} on {tr['day'].nunique()} days | hit rate {tr['won'].mean():.1%} | "
                  f"mean P&L per contract {mean * 100:+.2f}c (95% CI {lo * 100:+.2f} to {hi * 100:+.2f}) | "
                  f"total {tr['pnl'].sum():+.2f} $" + (f"  -> **{verdict}**" if model == "p_st" else ""),
                  f"avg price paid {tr['price'].mean():.3f}, avg model P(win) {tr['p_win_model'].mean():.3f}, "
                  f"avg fee {tr['fee'].mean() * 100:.2f}c",
                  "by side: " + "; ".join(f"{s} n={len(g)} hit {g['won'].mean():.0%} mean {g['pnl'].mean() * 100:+.1f}c"
                                          for s, g in tr.groupby("side")),
                  "by hour: " + "; ".join(f"{h}h n={len(g)} {g['pnl'].mean() * 100:+.1f}c" for h, g in tr.groupby("hour")),
                  f"skipped decision times: {skips}", ""]
    (PWS / "gate4_report.md").write_text("\n".join(lines), encoding="utf-8")
    (PWS / "gate4_gate.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
