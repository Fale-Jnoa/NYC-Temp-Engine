# PWS / high-frequency study: plan and pre-registered decision rules

Written 2026-11-16, before any study data was fetched. Question: during the afternoon, can stations near
Central Park tell us that KNYC's official sensor has already peaked higher than its hourly readings show,
early enough to matter for Kalshi KXHIGHNY?

## Data

- **Answer key:** KNYC one-minute ASOS archive (IEM `asos1min.py`, station `NYC`, whole °F, ~1 day latency).
- **Public view (what everyone sees):** hourly :51 METARs and their 6-hour max groups (`data/knyc_training*.csv`),
  i.e. the bot's `obs_high_so_far`.
- **Truth:** the CLI daily high (`target_high`), LST climate day `[D 05:00Z, D+1 05:00Z)`.
- **Stations:** Weather Underground PWS history (`/v2/pws/history/all`, one call per station per day):
  KNYNEWYO1796, 1686, 1421 (east side), 270 (museum roof); later others with shorter history; the old bot's
  `pws_archive.jsonl`; optionally NYS Mesonet MANH (request form).
- **Baseline method:** the old trading bot's per-station 4-hour level bias (`Weather Trading Bot V2/Core/pws_bias.py`),
  which predicted the next :51 reading with MAE 1.17 F (persistence 1.45 F) over 262 live hours, and only
  0.98 vs 1.01 F at 13-15h.

## Steps

1. **Validate the answer key**: one-minute climate-day max vs the CLI high, 2023-11 onward.
2. **Measure the opportunity**: hidden-peak size (CLI minus public hourly max), how often it changes the winning
   2 F bracket, when the one-minute max is first reached, and when the public data first reveals the final high.
3. **Backfill station history** (2023-11 onward) and clean it.
4. **Calibrate stations on changes, not levels** (station change since KNYC's last :51 vs KNYC's one-minute change),
   by hour, sun and wind; train/test split by day.
5. **Estimator**: every 5 minutes from 12:00 to 20:00 local, P(KNYC's true running max >= each bracket edge).
   Train 2023-11 to 2025-12, test 2026. Compare with the public-data-only view and with the old bias method,
   then with Kalshi prices where available.

## Pre-registered decision rules

- **After step 1**: if the one-minute climate-day max (rounded) equals the CLI high on fewer than **90%** of days,
  the one-minute record cannot be the answer key; stop and report.
- **After step 2**: continue to steps 3-5 only if **both** hold over 2023-11 onward:
  - the hidden peak changes the winning bracket on at least **15%** of days (expected value over bracket
    alignments: a 1 F hidden peak changes the bracket half the time, 2 F or more always), and
  - on those days, the one-minute high is reached at least **30 minutes** before the public data reveals it
    (median).
- **Step 5 gate (test year 2026)**, all required to recommend live logging:
  1. Current-temperature nowcast at 13-15h beats the old bias method by at least 0.2 F MAE.
  2. Bracket-probability Brier for "final high >= edge" beats the public-data-only view by at least 20% over
     12:00-20:00, day-clustered 95% CI excluding 0.
  3. Calibration: in each probability decile, observed frequency within 10 points.
  4. Market check, if minute-level Kalshi prices can be obtained: positive expected return after fees on test days
     with day-clustered CI above 0. If they cannot, this is reported as untested and live price logging starts.

### Gate 4 trading rule (locked 2026-11-16, before any price analysis)

Kalshi minute prices turned out to be available (public API, no key): settled KXHIGHNY markets under
`/historical/markets`, minute candlesticks (`yes_bid` / `yes_ask` OHLC) under
`/historical/markets/{ticker}/candlesticks?period_interval=1`, fills under `/historical/trades`. Markets settled
after the archive cutoff (`/historical/cutoff`) use the live endpoints. While checking availability two candles of
one test-year market (2026-06-15 T85) were printed; no prices were analysed. Everything below is fixed now.

- **Days and times.** The step 5 test predictions (`data/pws/step5_test_preds.csv`, 2026-01-01 onward), every
  5 minutes 12:00-20:00 NY, with `p_st` (stations) and `p_pub` (public only) exactly as produced by the official
  step 5 run. No refitting.
- **Which contract.** Brackets are 2 F wide, so of the two edges (public max rounded + 1, + 2) exactly one is the
  lower edge of the next bracket up. For that edge E, "high >= E" is the same event as "the bracket containing
  the public max loses" (the high can't go below what is already public). So each decision time trades one
  contract, the **current bracket** (the one containing the rounded public max), using the model's P(high >= E)
  for that edge:
  - P(current bracket wins) = 1 - P(high >= E).
  - Skip if the current bracket is the open-ended top bracket (no next edge).
- **Price.** The last 1-minute candle whose `end_period_ts` is at or before the decision time, same market,
  carried forward (candles appear only when the book changes). YES ask = `yes_ask.close`; NO ask =
  1 - `yes_bid.close`. Skip if there is no candle yet that day or the ask needed is missing, <= 0.01 or >= 0.99.
- **Fee.** Kalshi taker fee per contract: ceil to the cent of 0.07 x price x (1 - price). If Kalshi's published
  schedule for this series differs at run time, use the published one and log it as a deviation.
- **Signal.** Buy YES on the current bracket if P(win) - YES ask - fee >= **0.05**; buy NO if
  (1 - P(win)) - NO ask - fee >= **0.05**.
- **Size and limits.** One contract per trade, at the ask (taker). At most **one trade per bracket per day**: the
  first decision time that signals; later signals on that bracket that day are ignored. Hold to settlement.
- **Settlement.** The market's own `result` field (yes/no). P&L per trade = payout (1 or 0) - ask - fee.
- **Pass.** Station model: mean P&L per trade > 0 **and** the lower end of the 95% CI > 0 (bootstrap resampling
  whole days, 10,000 draws, seed 0). Fewer than **30 trades** = inconclusive, not a pass.
- **Reported alongside (not part of pass/fail):** the identical rule with `p_pub`, so the stations' own
  contribution is visible; trade count, hit rate, P&L by hour and by YES/NO side.

## Deviation log

- **2026-11-16, step 1.** The pre-registered check (raw one-minute climate-day max, rounded, equals the CLI high on
  >= 90% of days) **failed: 55.9%** (490 days with >= 95% coverage); the raw max was exactly 1 F above the CLI on
  34.5% of days and a few days had 5-19 F single-minute spikes. ASOS derives its daily max from **5-minute
  averaged** temperatures, so the answer key was redefined as: drop minutes more than 3 F from the 11-minute
  rolling median, take a 5-minute trailing mean, round half up. That matches the CLI on **98.8%** of days
  (490 days; 0% at +1 F). This changes the measuring stick, not any study threshold; all later steps use it.
  Practical meaning: a station layer has to detect when KNYC's *5-minute average* reaches a bracket edge, not a
  single warm minute.
- **2026-11-16, step 2 (public data).** The ASOS daily summary messages (DSMNYC) were missing from the "public view".
  They carry the official max so far and its time, issued ~20:15Z (through 15:00 LST) and ~21:15Z (through
  16:00 LST), plus a final ~05:15Z. Added as public 10 minutes after the WMO header time
  (`research/pws_study/fetch_dsm.py`, 3,111 messages since 2023-11). Effect: median lead from true high to public
  reveal falls from 241 to **92 min** (IQR 51-146; 69% of hidden-peak days >= 60 min); first reveal is the 20:15Z
  DSM on 48% of hidden-peak days, a 6-hour max group on 43%. Step 2 still passes (threshold 30 min). Thresholds
  unchanged. Practical window for a station layer: from the true peak (median ~13h local) to the next DSM.

## Results

**Step 5, official run, 2026-11-16** (`research/pws_study/step5.py --rebuild`, code as committed in 1527b6d, all
eight stations: 1796, 1596, 1686, 1421, 270 from 2023-11; 2087, 2109, 758 from 2025-03). 106,894 decision rows over
1,102 days; test year 2026 = 319 days.

| Gate | Result | Needed | Verdict |
|---|---|---|---|
| 1. Nowcast MAE at 13-15h (n=8,790) | persistence 0.77, old bias method 0.77, stations' change since :51 **0.62 F** | 0.20 better than old | **FAIL** (0.15) |
| 2. Brier, P(high >= public +1/+2), 12-20h | public-only 0.1009, with stations **0.0955** (-5.4%, CI [-0.0080, -0.0029]) | -20%, CI < 0 | **FAIL** |
| 3. Calibration, worst decile gap | 0.094 | <= 0.10 | PASS |
| 4. Market check (431 trades, 276 days; corrected, see below) | **+0.08c** per contract after fees, CI -3.20c to +3.24c | mean > 0, CI > 0 | **FAIL** |

**Recommendation: no.** Do not build the live station layer. The stations help a little and the
improvement is real (the CI excludes 0), but it is about a quarter of the pre-registered bar. The preliminary
run with four stations gave the same answer (-5.4%), so the four added stations contributed nothing measurable.

**Diagnostic (not a gate, chosen after the gate results).** `research/pws_study/diag_hidden.py`, test 2026, rows by
the true state at the decision time:

| State at decision time | Rows | Mean P public -> stations | Brier public -> stations |
|---|---|---|---|
| A. Official 5-min average already reached the edge, public doesn't show it | 9,330 | 0.717 -> 0.732 | 0.152 -> 0.150 |
| B. Will reach the edge later | 10,898 | 0.653 -> 0.647 | 0.203 -> 0.212 |
| C. Never reaches the edge | 39,172 | 0.134 -> 0.115 | 0.060 -> 0.049 |

The idea behind the study was case A: spotting a hidden peak that has already happened. The stations barely move
that probability (+0.015 on average; rows above 0.9 go from 36% to 43%). Almost all of the Brier gain comes from case C:
ruling out a higher bracket that never comes (false alarms at p >= 0.7 drop from 4.2% to 2.9%). The likely reason:
a 5-minute average 0.5-1 F above the hourly reading is within the station-to-KNYC noise, so the stations can't
resolve it.

**Gate 4, market check, run 2026-11-16, corrected 2026-11-17** (`research/pws_study/gate4_market.py`, rule as locked
above, no changes; Kalshi series fee confirmed as `quadratic`, multiplier 1, i.e. the locked 0.07 x p x (1-p); 318
settled test days, 1,908 contracts, 258 days from the historical archive and 60 from the live API).

| | Trades | Hit rate | Avg price | Model's avg P(win) | Mean P&L / contract | 95% CI |
|---|---|---|---|---|---|---|
| Stations (`p_st`), gated | 431 on 276 days | 31.8% | 30.2c | 51.7% | **+0.08c** | -3.20c to +3.24c -> **FAIL** |
| Public only (`p_pub`), reported | 423 on 275 days | 30.3% | 29.6c | 51.2% | -0.86c | -4.25c to +2.52c |

**Correction.** The first run read only the archive's price field (`close`); the live API calls it `close_dollars`, so
every price after the mid-September archive cutoff was missing and those days could not trade. It reported 354 trades
at +0.17c (CI -3.48c to +3.84c) for the stations and 351 at -0.85c for public only. The rerun reads both names and
leaves out 2026-11-13, whose markets Kalshi had not settled. The trading rule and the verdict are unchanged.

- When either model disagreed with the price by 5+ points, the market was right: the models said ~52% and the
  contracts won 30-32%, about what the price implied. Break-even overall, before any slippage.
- The stations add about 1c per contract over public data, well inside the noise.
- NO side (betting the current bracket loses) did slightly better than YES (+1.3c vs -1.0c for stations), and 16h
  looked good (+14c) on only 17 trades; both are after-the-fact cuts and not evidence.
- Skipped decision times: 5,684 with the public max still in the open-ended bottom
  bracket (no single contract matches the next edge; the rule only covers 2 F brackets), 901 in the top bracket.
  Trades and per-model details: `data/pws/gate4_report.md`,
  `data/pws/gate4_trades_p_*.csv`.

**Final verdict: the station layer fails all three testable gates that matter (1, 2, 4).** Do not build it. The
Kalshi price archive itself is the useful by-product: the same gate4 script can test v2 and the DSM floor against
the market.
