# Midnight-high fix: pre-registered test

Written 2026-12-25, before any analysis code was run. Known in advance: 2026-12-25 itself, where the high (55 F) came
at 00:00 LST, between readings of 57.9 F (23:51) and 51.1 F (00:51), and the bot showed ~52 F until the 15:51 update.

## Idea

`midnight_est` = temperature at 05:00Z (climate-day start), linearly interpolated between the last hourly METAR at or
before it and the first one after it (gap at most 2 h). Known from the first reading of the climate day onward.

## Variants

- **Base.** guidance_v2 as deployed, after the bot's reassessment (floor at the observed high, evening lock).
- **Floor.** Raise the observed high to `midnight_est - c`. c is picked on validation (2024) from 0 to 4 F in 0.25 F
  steps, or "off", by MAE on at-risk rows.
- **Feature.** guidance_v2 retrained with `midnight_est` added; same rows, splits, seed, masking and
  hyperparameters. Then the same reassessment.

## Test

- Test period 2025-01-01 to 2026-09-23 (v2 never trained on it). Truth: CLI high. Rows inside the climate day.
- **At-risk rows:** `midnight_est` >= observed high so far + 1 F.
- **Pass (each variant)**, all required on the test period:
  1. At-risk MAE lower than base, day-clustered 95% CI entirely below 0.
  2. MAE over all rows no more than 0.01 F worse than base.
- If both pass, the one with the lower all-row MAE is recommended; within 0.01 F, the simpler (Floor).
- Reported, not gating: bias, share of rows within 0.5 F after rounding, results by hour block, and the period after
  2026-09-23.

## Results (run 2026-12-25, `research/midnight_study/run.py`)

Validation picked c = 0.5 F.

| Test period | Base | Floor | Feature |
|---|---|---|---|
| At-risk MAE (642 rows, 82 days) | 1.617 | **1.444** (-0.173, CI -0.287 to -0.064) | 1.517 (-0.100, CI -0.186 to -0.014) |
| All-row MAE (11,601 rows, 622 days) | 1.024 | **1.014** (-0.011, CI -0.019 to -0.004) | 1.031 (+0.007, CI -0.010 to +0.024) |
| Verdict | | **PASS** | PASS |

**Recommended: Floor**, by the locked rule (all-row MAE lower by 0.017). After 2026-09-23 (9 at-risk days, few): Floor
2.372 -> 1.486 (CI -1.507 to 0.000); Feature got worse over all rows (+0.084, CI +0.029 to +0.141).

Not covered by the test: the rows have no daily summary messages (DSM). Live, the estimate must be dropped once a DSM
for the day is out. On 2026-12-25 it would have shown 56.4 F, against an official 55 F so far.

Implemented 2026-12-25 in `knyc_discord_bot._midnight_floor`, including the DSM rule. `check_live.py` compares it with
the studied estimate (1,500 rows, 0 mismatches). It also applies to the original models' reassessed high, which was
not tested separately.
