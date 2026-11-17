# What live one-minute KNYC data is worth: pre-registered rules

Locked 2026-11-17, before any analysis code was written or run.

## Why

The PWS study (docs/PLAN_PWS_STUDY.md) found the market far ahead of every public-data model in the afternoon,
and nearby private stations added nothing. A trader up ~$65K this year reports paying Synoptic for live ASOS
one-minute observations ("OMO"); MADIS has no public 5-minute feed for KNYC (checked 2026-11-17), and the IEM
one-minute archive lags ~12 h. With live one-minute KNYC data a trader can compute the official 5-minute-averaged
high as it happens instead of waiting for the next METAR group or DSM (median 92 min later). Two questions:

1. **Does the market already trade on it?** If so, Kalshi prices move when the official high crosses a bracket
   edge, well before any public product shows it.
2. **What would it have been worth to us?** Simulated trades on that signal at the real prices we would have faced.

## Common definitions

- **Days.** The 319 test days of the PWS study, 2026-01-01 to 2026-11-15, using the Kalshi markets and 1-minute
  candles already cached in `data/pws/kalshi/` by `research/pws_study/gate4_market.py`. Climate day D is
  [D 05Z, D+1 05Z). Window: climate-day start to 20:00 NY (the end of the cached candles).
- **Official high, live version ("key").** IEM `asos1min` KNYC temperatures. Drop a minute if it is more than 3 F
  from the **trailing** 11-minute median (at least 5 values); 5-minute **trailing** mean (all 5 minutes present);
  running max over the climate day; round half up. Trailing, unlike the study's centred answer key, because a live
  trader cannot see future minutes. With latency L the key at minute t uses minutes up to t - L. Its agreement
  with the market's settled bracket is reported, not used to pick anything.
- **Public high.** As in step 5: hourly METAR temperatures (public 2 min after valid), 6-hour max groups whose
  window lies inside the climate day (2 min), DSM max (10 min after the WMO header); max of those, rounded half up.
- **Dead bracket.** A contract whose upper bound is below the key (the final high cannot fall). **Publicly dead**
  is the same test using the public high. **Reveal time** = first minute the bracket is publicly dead.
- **Prices.** Last 1-minute candle at or before the minute (carried forward). YES mid = (yes_bid + yes_ask) / 2
  when both exist. NO ask = 1 - yes_bid. Fee: ceil to the cent of 0.07 x price x (1 - price) (series fee type
  quadratic, multiplier 1).
- **Settlement.** The market's own `result`.
- **Uncertainty.** Bootstrap resampling whole days, 10,000 draws, seed 0, 95% percentile interval.

## Test 1: does the market already see the one-minute data?

- **Events.** Each (day, bracket) that becomes dead by the key with L = 0 at minute t_dead while not publicly
  dead, whose reveal time is at least 30 min later (or never within the window), with YES mid at t_dead - 5
  of at least 0.10.
- **Event move.** D_k = mid(t_dead + k) - mid(t_dead - 5), for k = 5, 15, 30 min; only where t_dead + k is before
  the reveal.
- **Placebo.** For each event: every 5-minute time t' on the other test days, within 1 hour of the event's NY
  clock time, where the bracket containing the public high (a) is not dead by the key through t' + 30, (b) is not
  publicly dead through t' + 30, and (c) has YES mid at t' - 5 within 0.10 of the event's mid at t_dead - 5.
  Its move is computed the same way; the event's placebo value is the mean over all its placebo times.
- **Statistic.** d = D_15(event) - D_15(placebo), mean over events, day-clustered CI.
- **Verdict.** "The market trades on one-minute data" if mean d <= **-5 cents** and the CI upper bound < 0.
  Otherwise "no evidence it does". Fewer than **20 events** = inconclusive.
- **Reported alongside.** d at k = 5 and 30; the share of each event's total move (t_dead - 5 to reveal + 10)
  already done by t_dead + 15; event count by hour.

## Test 2: what would live one-minute data have been worth?

- **Signal.** At minute t a bracket is dead by the key with latency L (data through t - L) and not publicly
  dead at t.
- **Trade.** Buy one NO on that bracket at the first minute from the signal up to (not including) its reveal
  time at which NO ask <= **0.97**, at that NO ask (taker). One contract per bracket per day. No YES trades.
- **P&L.** 1 if the result is "no", else 0; minus the ask, minus the fee.
- **Primary: L = 3 min.** Reported alongside: L = 1, 5, 15, 60.
- **Verdict.** "Worth it" if, at L = 3, mean P&L per contract > 0, the CI lower bound > 0 and there are at least
  **30 trades**. Otherwise "not worth it at these prices"; fewer than 30 trades = inconclusive.
- **Reported alongside.** Trades per year; total P&L per contract of size; the contracts per trade needed to cover
  ~$260 a year (one station at the price the trader quoted); the NO ask at signal time (how much the market had
  already priced in); every losing trade (key and settlement disagreeing).
- **Known limit.** Candles carry prices, not sizes: a fill at the ask assumes size was there.
