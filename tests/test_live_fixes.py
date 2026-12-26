"""
Offline regression tests for the fixes from the 2026-11 production review
(docs/REVIEW_2026-11.md). No network access needed.

    python -m pytest tests/        # or:  python tests/test_live_fixes.py

Importing knyc_discord_bot needs a .env with DISCORD_TOKEN / GUILD_ID (any
non-empty values work — the bot is never started) and the model .pkl files.
"""
from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DISCORD_TOKEN", "test-token")
os.environ.setdefault("GUILD_ID", "1")

import knyc_discord_bot as bot  # noqa: E402
from knyc import build_training_data as btd  # noqa: E402
from knyc import score_predictions as sp  # noqa: E402


def _times(unit: str) -> pd.Series:
    t = pd.Series(pd.to_datetime(
        ["2026-06-21 17:00", "2026-11-16 17:00", "2026-03-20 12:00", "2027-01-01 05:51"],
        utc=True))
    return t.astype(f"datetime64[{unit}, UTC]")


# ── P0-1: solar geometry must not depend on datetime resolution ─────────────
def test_solar_zenith_unit_independent():
    for fn in (bot.solar_zenith_deg,
               lambda t: btd.solar_zenith_deg(t, bot.KNYC_LAT, bot.KNYC_LON)):
        ref = np.asarray(fn(_times("ns")))
        for unit in ("us", "ms", "s"):
            np.testing.assert_allclose(np.asarray(fn(_times(unit))), ref, atol=1e-9)


def test_solar_altitude_sanity():
    alt = 90 - np.asarray(bot.solar_zenith_deg(_times("us")))
    # Summer-solstice noon-ish vs mid-November noon-ish at Central Park.
    assert abs(alt[0] - 72.7) < 0.3, alt[0]
    assert abs(alt[1] - 30.2) < 0.3, alt[1]


# ── P0-2: clear sky maps to 0 oktas ─────────────────────────────────────────
def test_clear_sky_oktas():
    assert bot.cloud_oktas({"skyc1": "CLR"}) == 0
    assert bot.cloud_oktas({"skyc1": "VV "}) == 8
    assert np.isnan(bot.cloud_oktas({"skyc1": np.nan}))


# ── P0-4: evening reassessed rule ───────────────────────────────────────────
def test_reassess_high():
    r = bot.reassess_high
    assert r(60.0, None, 55.0, 10) == 60.0                 # no obs yet
    assert r(60.0, 58.0, 57.0, 14) == 60.0                 # daytime: max(obs, pred)
    assert r(57.0, 58.0, 57.0, 14) == 58.0
    assert r(60.0, 58.0, 57.0, 19) == 58.0                 # evening, temp fell >=1F: obs
    assert r(60.0, 58.0, 57.5, 20) == 60.0                 # evening, still near the high
    assert r(57.0, 58.0, 55.0, 22) == 58.0


# ── P1-1: obs floor uses the LST climate day ────────────────────────────────
def _obs_frame(rows):
    df = pd.DataFrame(rows, columns=["valid", "tmpf", "mxtmpf_6hr"])
    df["valid"] = pd.to_datetime(df["valid"], utc=True)
    return df


def test_observed_high_lst_day_during_dst():
    # 2026-10-17 (EDT): the 00:51 EDT ob (04:51Z) belongs to the Oct 16 climate
    # day; the CLI high for Oct 17 was 62 while that ob was 63.
    df = _obs_frame([
        ("2026-10-17 03:51", 63.5, np.nan),   # 23:51 EDT Oct 16
        ("2026-10-17 04:51", 62.96, np.nan),  # 00:51 EDT Oct 17 -> climate day Oct 16
        ("2026-10-17 05:51", 61.0, np.nan),   # 01:51 EDT -> climate day Oct 17
        ("2026-10-17 06:51", 60.0, 63.0),     # 6-hr window starts in Oct 16: ignored
        ("2026-10-17 12:51", 59.0, 61.5),     # window 06:51Z-12:51Z inside Oct 17
    ])
    assert bot._observed_high(df, date(2026, 10, 17)) == 61.5


def test_observed_high_standard_time_unchanged():
    # In EST the climate day equals the civil day.
    df = _obs_frame([
        ("2026-11-16 04:51", 50.0, np.nan),   # 23:51 EST Nov 15
        ("2026-11-16 05:51", 48.0, np.nan),   # 00:51 EST Nov 16
        ("2026-11-16 17:51", 53.0, np.nan),
    ])
    assert bot._observed_high(df, date(2026, 11, 16)) == 53.0


def test_cli_time_is_lst():
    # "MAXIMUM 62 1208 AM" on a DST day is 01:08 EDT.
    t = pd.Timestamp(2026, 10, 17, 0, 8, tz=sp.CLIMATE_TZ).tz_convert(sp.NY_TZ)
    assert (t.hour, t.minute) == (1, 8)


# ── P0-3: wait for late upstream stations, then post + log exactly once ─────
def _run_post_scenario(results: list[dict], *, last_posted, wait_for_fresh=True):
    """Drive post_nowcast_to_channel with canned compute_nowcast results.
    Returns (embeds sent, rows logged, compute calls)."""
    import asyncio
    from datetime import timedelta
    from types import SimpleNamespace

    sent, logged, calls = [], [], []

    class FakeChannel:
        name = bot.CHANNEL_NAME

        async def send(self, *args, **kwargs):
            sent.append(kwargs.get("embed") or args)

    guild = SimpleNamespace(text_channels=[FakeChannel()], name="test")
    clock = {"t": pd.Timestamp("2026-11-16 18:55", tz="UTC").to_pydatetime()}

    class FakeDatetime(bot.datetime):
        @classmethod
        def now(cls, tz=None):
            return clock["t"] if tz is None else clock["t"].astimezone(tz)

    def fake_compute():
        calls.append(1)
        return results[min(len(calls) - 1, len(results) - 1)]

    async def fake_sleep(sec):
        clock["t"] += timedelta(seconds=sec)

    saved = (bot.compute_nowcast, bot.log_nowcast, bot.datetime, bot.asyncio.sleep,
             bot.bot.get_guild, bot.last_posted_valid, bot.last_logged_valid)
    try:
        bot.compute_nowcast = fake_compute
        bot.log_nowcast = lambda d: logged.append(d["valid_t"])
        bot.datetime = FakeDatetime
        bot.asyncio.sleep = fake_sleep
        bot.bot.get_guild = lambda gid: guild
        bot.last_posted_valid = bot.last_logged_valid = last_posted
        asyncio.run(bot.post_nowcast_to_channel(wait_for_fresh=wait_for_fresh))
    finally:
        (bot.compute_nowcast, bot.log_nowcast, bot.datetime, bot.asyncio.sleep,
         bot.bot.get_guild, bot.last_posted_valid, bot.last_logged_valid) = saved
    return sent, logged, len(calls)


def _fake_data(valid: str, stale: list[str]) -> dict:
    return {"valid_t": pd.Timestamp(valid, tz="UTC"), "today_local": date(2026, 11, 16),
            "cur_temp": 53.0, "cur_dwpf": 33.0, "cur_relh": 46.0, "cur_wind_kt": 4.0,
            "cur_drct": 270.0, "pred_t3h": 52.0, "pred_t6h": 49.0, "pred_high": 55.0,
            "obs_high": 53.0, "reassessed": 55.0, "degraded": [],
            "stale_upstream": stale, "features": {}, "model": "guidance_v2",
            "original": {"pred_high": 57.0, "reassessed": 57.0, "pred_t3h": 50.0, "pred_t6h": 47.0},
            "v2": None}


def test_post_waits_for_late_upstream_then_logs_once():
    prev = pd.Timestamp("2026-11-16 17:51", tz="UTC")
    results = [_fake_data("2026-11-16 18:51", ["KPHL", "KBWI", "KBOS"]),
               _fake_data("2026-11-16 18:51", ["KBOS"]),
               _fake_data("2026-11-16 18:51", [])]
    sent, logged, n = _run_post_scenario(results, last_posted=prev)
    assert n == 3 and len(sent) == 1 and len(logged) == 1


def test_post_gives_up_waiting_after_sync_window():
    prev = pd.Timestamp("2026-11-16 17:51", tz="UTC")
    results = [_fake_data("2026-11-16 18:51", ["KBOS"])]
    sent, logged, n = _run_post_scenario(results, last_posted=prev)
    assert len(sent) == 1 and len(logged) == 1
    assert n == bot.UPSTREAM_SYNC_WAIT.total_seconds() // 60 + 1
    assert "KBOS" in sent[0].footer.text


def test_restart_does_not_relog_hour():
    # on_ready path: posts the embed, but the hour is already in the log.
    hour = pd.Timestamp("2026-11-16 18:51", tz="UTC")
    sent, logged, _ = _run_post_scenario([_fake_data("2026-11-16 18:51", [])],
                                         last_posted=hour, wait_for_fresh=False)
    assert len(sent) == 1 and logged == []


# ── 2026-11-16 layout change: runtime files move from the root into logs/ ───
def test_migrate_legacy_runtime_files():
    import tempfile
    from knyc import paths

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        logs = root / "logs"
        files = tuple(logs / f.name for f in paths._RUNTIME_FILES)
        saved = (paths.ROOT, paths.LOGS_DIR, paths._RUNTIME_FILES)
        try:
            paths.ROOT, paths.LOGS_DIR, paths._RUNTIME_FILES = root, logs, files
            (root / "nowcast_log.csv").write_bytes(b"valid_t\n2026-11-16T20:51:00+00:00\n")
            (root / "market_log.csv").write_bytes(b"a\n")
            logs.mkdir()
            (logs / "market_log.csv").write_bytes(b"newer\n")   # already migrated: keep both
            moved = paths.migrate_legacy_runtime_files()
            assert moved == ["nowcast_log.csv"]
            assert (logs / "nowcast_log.csv").read_bytes().endswith(b"20:51:00+00:00\n")
            assert not (root / "nowcast_log.csv").exists()
            assert (root / "market_log.csv").exists()
            assert (logs / "market_log.csv").read_bytes() == b"newer\n"
            assert paths.migrate_legacy_runtime_files() == []    # idempotent
        finally:
            paths.ROOT, paths.LOGS_DIR, paths._RUNTIME_FILES = saved


# ── v2 is official, the original model is the fallback ──────────────────────
def _candidate_frame(cand) -> tuple[pd.DataFrame, pd.Timestamp]:
    """48 hourly rows carrying every production feature (values arbitrary)."""
    rng = np.random.default_rng(0)
    v = pd.date_range("2026-11-15 00:51", periods=48, freq="1h", tz="UTC")
    df = pd.DataFrame({c: rng.normal(50, 5, len(v)) for c in bot.FEATURE_COLS})
    df["valid"] = v
    df["tmpf"] = 50 + rng.normal(0, 3, len(v))
    df["mxtmpf_6hr"] = np.nan
    df["month"], df["hour"] = 11, v.tz_convert("America/New_York").hour
    return df, v[-1]


def test_candidate_falls_back_when_guidance_down():
    from knyc import candidate as cm
    from knyc import guidance as g
    cand = cm.load("guidance_v2")
    if cand is None:
        print("  (skipped: guidance_v2 artifacts not present)")
        return
    df, t = _candidate_frame(cand)
    prod = {"pred_high": 61.0, "pred_t3h": 50.0, "pred_t6h": 48.0}
    saved = g.fetch_runs
    try:
        def down(*a, **k):
            raise ConnectionError("IEM down")
        g.fetch_runs = down
        cm.FAIL_TTL_S = 0
        out = cand.predict(df, t, prod)
    finally:
        g.fetch_runs = saved
    assert out["fallback"] and out["pred_high"] == 61.0 and out["sources_ok"] == "-"
    assert "IEM down" in out["fetch_errors"]


def _v2(**kw) -> dict:
    return {"candidate": "guidance_v2", "pred_high": 55.0, "reassessed": 55.0,
            "pred_t3h": 52.0, "pred_t6h": 49.0, "fallback": False,
            "sources_ok": "GFS,LAV,NBS", "fetch_errors": "", "gfs_nx_today": 56.0, **kw}


def test_pick_official():
    orig = {"pred_high": 57.0}
    v2 = _v2()
    assert bot.pick_official(orig, v2) == ("guidance_v2", v2)
    assert bot.pick_official(orig, None) == ("original", orig)
    assert bot.pick_official(orig, _v2(fallback=True)) == ("original", orig)


def _compute(v2_model) -> dict:
    """The real compute_nowcast on canned observations, with a stand-in v2."""
    from types import SimpleNamespace
    now = pd.Timestamp.now(tz="UTC")
    last = (now - pd.Timedelta(minutes=51)).floor("1h") + pd.Timedelta(minutes=51)
    v = pd.date_range(end=last, periods=72, freq="1h")
    raw = pd.DataFrame({"valid": v, "tmpf": 50.0 + np.sin(np.arange(72) / 4), "dwpf": 40.0, "relh": 68.0,
                        "drct": 270.0, "sknt": 5.0, "mslp": 1015.0, "p01i": 0.0, "skyc1": "CLR",
                        "skyc2": np.nan, "skyc3": np.nan, "skyl1": np.nan, "metar": ""})
    saved = (bot.fetch_obs, bot._dsm_max, bot.V2, bot.time)
    try:
        bot.fetch_obs = lambda *a, **k: raw.copy()
        bot._dsm_max = lambda *a, **k: None
        bot.V2 = v2_model
        bot.time = SimpleNamespace(sleep=lambda s: None)
        return bot.compute_nowcast()
    finally:
        bot.fetch_obs, bot._dsm_max, bot.V2, bot.time = saved


def test_compute_nowcast_uses_v2_and_falls_back():
    from types import SimpleNamespace

    def broken(*a):
        raise RuntimeError("boom")
    good = _compute(SimpleNamespace(predict=lambda df, t, prod: _v2(pred_high=88.0, pred_t3h=81.0, pred_t6h=82.0)))
    assert good["model"] == "guidance_v2"
    assert (good["pred_high"], good["pred_t3h"], good["pred_t6h"]) == (88.0, 81.0, 82.0)
    assert good["original"]["pred_high"] != 88.0
    for model in (None, SimpleNamespace(predict=broken),
                  SimpleNamespace(predict=lambda df, t, prod: _v2(**prod, fallback=True))):
        out = _compute(model)
        assert out["model"] == "original"
        for k in ("pred_high", "pred_t3h", "pred_t6h", "reassessed"):
            assert out[k] == out["original"][k]


def test_embed_model_label():
    data = _fake_data("2026-11-16 18:51", [])
    e = bot.build_embed(data)
    assert "v2" in e.footer.text and "unavailable" not in e.footer.text
    assert not any("trial" in f.name for f in e.fields)
    data["model"] = "original"
    assert "using the original model" in bot.build_embed(data).footer.text


def test_shadow_row_logged_separately():
    import tempfile
    from knyc import kalshi_market as km
    from knyc import paths
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        saved = (bot.LOG_PATH, bot.MARKET_LOG_PATH, paths.SHADOW_LOG, km.fetch_brackets)
        try:
            bot.LOG_PATH, bot.MARKET_LOG_PATH = tmp / "nowcast_log.csv", tmp / "market_log.csv"
            paths.SHADOW_LOG = tmp / "shadow_log.csv"
            km.fetch_brackets = lambda d: pd.DataFrame()
            data = _fake_data("2026-11-16 18:51", [])
            data["v2"] = _v2()
            bot.log_nowcast(data)
            s = pd.read_csv(paths.SHADOW_LOG)
            n = pd.read_csv(bot.LOG_PATH)
        finally:
            bot.LOG_PATH, bot.MARKET_LOG_PATH, paths.SHADOW_LOG, km.fetch_brackets = saved
    assert len(s) == 1 and s["pred_high_cand"].iloc[0] == 55.0 and s["pred_high_prod"].iloc[0] == 57.0
    assert n["pred_high"].iloc[0] == 55.0             # official log carries v2
    assert "pred_high_cand" not in n.columns          # with its columns unchanged


# ── ASOS daily summary messages raise the observed-high floor ───────────────
DSM_SAMPLE = """
CXUS41 KOKX 162115
DSMNYC
KNYC DS 1600 16/11 551425/ 400656// 55/ 40//0260048/00/00/00/00/00/

CXUS41 KOKX 162015
DSMNYC
KNYC DS 1500 16/11 551425/ 400656// 55/ 40//0260048/00/00/00/00/00/

CXUS41 KOKX 160515
DSMNYC
KNYC DS 15/11 491535/ 412359// 49/ 41//9910007/00/00/00/00/00/00/00/

CXUS41 KOKX 150530
DSMNYC
KNYC DS COR 10/11 621651/ 480608// 62/ 48//9831606/00/00/00/00/00/00/
"""


def test_dsm_parse():
    from datetime import datetime, timezone
    from knyc import dsm
    now = datetime(2026, 11, 16, 23, 0, tzinfo=timezone.utc)
    msgs = dsm.parse(DSM_SAMPLE, now)
    by = {(m["climate_date"].day, m["valid_through_lst"]): m for m in msgs}
    m15 = by[(16, 15)]
    assert m15["max_f"] == 55 and m15["issued"] == datetime(2026, 11, 16, 20, 15, tzinfo=timezone.utc)
    assert m15["max_time"] == datetime(2026, 11, 16, 19, 25, tzinfo=timezone.utc)   # 14:25 LST
    final = by[(15, None)]
    assert final["max_f"] == 49 and final["issued"] == datetime(2026, 11, 16, 5, 15, tzinfo=timezone.utc)
    assert (10, None) not in by          # a 10 Nov correction issued on the 15th is ignored
    # Only messages already issued count.
    before = datetime(2026, 11, 16, 20, 10, tzinfo=timezone.utc)
    assert dsm.max_so_far(msgs, date(2026, 11, 16), before) is None
    assert dsm.max_so_far(msgs, date(2026, 11, 16), now)["max_f"] == 55


def test_combine_obs_high():
    assert bot.combine_obs_high(53.96, {"max_f": 55.0}) == 55.0
    assert bot.combine_obs_high(55.4, {"max_f": 55.0}) == 55.4
    assert bot.combine_obs_high(None, {"max_f": 55.0}) == 55.0
    assert bot.combine_obs_high(53.96, None) == 53.96
    assert bot.combine_obs_high(None, None) is None


def test_embed_shows_dsm_source():
    from datetime import datetime, timezone
    data = _fake_data("2026-11-16 20:51", [])
    data["obs_high"] = 56.0
    data["obs_dsm"] = {"max_f": 56.0, "max_time": datetime(2026, 11, 16, 19, 25, tzinfo=timezone.utc)}
    field = next(f for f in bot.build_embed(data).fields if f.name == "Obs High So Far")
    assert "56.0" in field.value and "NWS summary, 2:25 PM" in field.value


def test_dsm_fetch_failure_keeps_hourly_floor():
    from datetime import datetime, timezone
    from knyc import dsm
    saved = (dsm.fetch_latest, dict(bot._dsm_cache))
    try:
        def down(*a, **k):
            raise ConnectionError("IEM down")
        dsm.fetch_latest = down
        bot._dsm_cache.update({"at": None, "msgs": []})
        assert bot._dsm_max(date(2026, 11, 16), datetime(2026, 11, 16, 21, 0, tzinfo=timezone.utc)) is None
    finally:
        dsm.fetch_latest = saved[0]
        bot._dsm_cache.clear()
        bot._dsm_cache.update(saved[1])


# ── Midnight highs (docs/PLAN_MIDNIGHT.md) ──────────────────────────────────
def test_midnight_floor():
    # 2026-12-25: 57.92 at 23:51, 51.08 at 00:51 EST; the official high was 55 at 00:00.
    f = _obs_frame([("2026-12-25 04:51", 57.92, np.nan), ("2026-12-25 05:51", 51.08, np.nan),
                    ("2026-12-25 06:51", 50.0, np.nan)])
    d = date(2026, 12, 25)
    est = bot._midnight_floor(f, d, None)
    assert abs(est - (57.92 - 6.84 * 9 / 60 - 0.5)) < 1e-9, est
    assert bot._midnight_floor(f, d, {"max_f": 55.0}) is None          # official value is out
    assert bot._midnight_floor(f.iloc[:1], d, None) is None            # day not started
    assert bot._midnight_floor(f.iloc[1:], d, None) is None            # nothing before midnight
    assert bot._midnight_floor(f.iloc[[0, 2]].assign(
        valid=pd.to_datetime(["2026-12-25 04:51", "2026-12-25 07:51"], utc=True)), d, None) is None


def test_midnight_floor_uses_lst_during_dst():
    # In summer the climate day starts at 1 AM EDT (05Z), not at civil midnight.
    f = _obs_frame([("2026-07-10 03:51", 90.0, np.nan), ("2026-07-10 04:51", 80.0, np.nan),
                    ("2026-07-10 05:51", 74.0, np.nan)])
    assert abs(bot._midnight_floor(f, date(2026, 7, 10), None) - (80 - 6 * 9 / 60 - 0.5)) < 1e-9
    assert bot._midnight_floor(f.iloc[:2], date(2026, 7, 10), None) is None


def test_midnight_floor_raises_reassessed_only():
    from types import SimpleNamespace
    v2 = SimpleNamespace(predict=lambda df, t, prod: _v2(pred_high=52.0))
    saved = bot._midnight_floor
    try:
        bot._midnight_floor = lambda *a: 70.0
        hi = _compute(v2)
        bot._midnight_floor = lambda *a: 10.0
        lo = _compute(v2)
    finally:
        bot._midnight_floor = saved
    assert hi["reassessed"] == hi["midnight_floor"] == hi["original"]["reassessed"] == 70.0
    assert hi["pred_high"] == 52.0 and hi["obs_high"] == lo["obs_high"]   # logged as observed / predicted
    assert lo["midnight_floor"] is None and lo["reassessed"] < 60


def test_embed_shows_midnight_estimate():
    for est, shown in ((56.4, True), (None, False)):
        data = _fake_data("2026-12-25 14:51", []) | {"midnight_floor": est}
        field = next(x for x in bot.build_embed(data).fields if x.name == "Reassessed High")
        assert ("estimated midnight high" in field.value) is shown


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if fails else 0)
