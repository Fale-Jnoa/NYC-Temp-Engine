"""
KNYC Live Nowcaster — Discord Bot (v2)
======================================
Hourly KNYC temperature predictions posted to a #predictions channel.

Setup
-----
1. pip install "discord.py>=2.0" python-dotenv requests pandas numpy xgboost joblib
2. .env in the same folder:
       DISCORD_TOKEN=...
       GUILD_ID=...
3. Train models with knyc/build_training_data.py +
   notebooks/KNYC_Nowcaster.ipynb. They produce, in models/:
       knyc_model_daily_high.pkl
       knyc_model_t3h.pkl
       knyc_model_t6h.pkl
       feature_manifest.json
4. python knyc_discord_bot.py

Behavior
--------
- Posts one nowcast on startup, then every hour at xx:55 UTC (KNYC's METAR
  drops ~:51-:53 via aviationweather.gov's live feed). If the fresh ob hasn't
  landed yet, retries every 60s until it does (capped at 50 min so a dead
  feed can't stall past the next hourly tick).
- Each post: current temp, dewpoint, RH, wind, t+3h, t+6h, model daily high,
  observed high so far, floor-locked reassessed high.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
from datetime import datetime, time as dtime, timedelta, timezone
from io import StringIO
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

import discord
from discord.ext import tasks

from knyc import candidate as candidate_mod
from knyc import daily_chart, paths
from knyc import dsm as dsm_mod
from knyc import kalshi_market as km
from knyc import prediction_tape as tape
from knyc import score_predictions as scorer  # reuse the offline scorer's fetch + scoring

NY_TZ = ZoneInfo("America/New_York")
LOG_PATH = paths.NOWCAST_LOG
# Full Kalshi bracket ladder + prices, one row per contract per hour. Kept
# separate from nowcast_log.csv (one row per hour) so the two stay joinable on
# valid_t without either becoming ragged.
MARKET_LOG_PATH = paths.MARKET_LOG

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("knyc-nowcaster")


def _last_log_line(path=None) -> str | None:
    """The last data row already in the log, or None if the file is empty."""
    path = path or LOG_PATH
    try:
        with open(path, "r", newline="") as fh:
            last = None
            for last in fh:
                pass
        return last.strip() if last else None
    except OSError:
        return None


def _append_log_row(row: dict, path=None) -> None:
    """Append one row to `path` (default LOG_PATH), aligned to the file's
    existing header.

    feature_manifest.json can gain or lose upstream stations between runs; a
    plain mode="a" append would write the new column set under the stale
    header, leaving a ragged CSV that pd.read_csv refuses to parse. Columns
    the header has but this row lacks are written empty.

    Callers log once per posted hour (see _log_once), but this check stays as
    a second guard against an unchanged row being written twice. The duplicate check compares against the
    last line on disk rather than in-memory state, because systemd restarts
    (Restart=always) and deploys would otherwise reset the guard and write a
    duplicate on every boot. A retry that actually moved the prediction
    (upstream obs landed mid-wait) still differs, so it is still written.
    """
    path = path or LOG_PATH
    if not path.exists():
        pd.DataFrame([row]).to_csv(path, index=False)
        return

    header = pd.read_csv(path, nrows=0).columns.tolist()
    extra = [c for c in row if c not in header]
    if extra:
        log.warning("%s header lacks %d current column(s), dropping: %s",
                    path.name, len(extra), ", ".join(extra))

    line = (pd.DataFrame([row]).reindex(columns=header)
              .to_csv(header=False, index=False, lineterminator="\n").strip())
    if line == _last_log_line(path):
        log.debug("%s row unchanged — skipping duplicate write", path.name)
        return

    with open(path, "a", newline="") as fh:
        fh.write(line + "\n")


# ── Credentials ────────────────────────────────────────────────────────────
load_dotenv()
DISCORD_TOKEN = os.getenv("DISCORD_TOKEN")
GUILD_ID = int(os.getenv("GUILD_ID") or 0)
CHANNEL_NAME = "predictions"
SCORE_CHANNEL_NAME = "score"
# Discord lowercases channel names and turns spaces into hyphens, so the
# channel created as "daily performance" resolves as "daily-performance".
DAILY_PERF_CHANNEL_NAME = "daily-performance"

if not DISCORD_TOKEN:
    raise RuntimeError("DISCORD_TOKEN not set in .env")
if not GUILD_ID:
    raise RuntimeError("GUILD_ID not set in .env")

# ── Models & feature manifest ──────────────────────────────────────────────
log.info("Loading models...")
model_high = joblib.load(paths.MODEL_DAILY_HIGH)
model_t3h = joblib.load(paths.MODEL_T3H)
model_t6h = joblib.load(paths.MODEL_T6H)

manifest_path = paths.FEATURE_MANIFEST
if not manifest_path.exists():
    raise RuntimeError(
        "models/feature_manifest.json missing — re-run notebooks/KNYC_Nowcaster.ipynb to regenerate."
    )
manifest = json.loads(manifest_path.read_text())

# The official model: guidance_v2, which adds NWS forecast guidance to the
# original models' inputs (docs/PLAN_GUIDANCE_V2.md). The original models loaded
# above still run every hour: they are the fallback when v2 cannot run, and
# logs/shadow_log.csv keeps both for comparison. KNYC_MODEL=original in .env
# switches back to them.
OFFICIAL_MODEL = os.getenv("KNYC_MODEL", "guidance_v2")
V2 = candidate_mod.load(OFFICIAL_MODEL)
FEATURE_COLS: list[str] = manifest["feature_cols"]
UPSTREAM: list[str] = manifest["upstream_stations"]

# Features derived from KNYC's own observation. These are the ones a forecast
# cannot be made without — nothing can substitute for the station we predict.
# Upstream-station features are deliberately excluded: the models are XGBoost,
# which learns a branch direction for missing values and was trained with these
# columns already NaN on some rows, so a dead upstream station costs accuracy
# (~0.5F with three down) instead of blocking the post entirely.
REQUIRED_FEATURE_COLS: list[str] = [
    c for c in FEATURE_COLS
    if not c.startswith(tuple(f"{s}_" for s in UPSTREAM))
]

# ...but only up to a point. Replaying the daily-high model over the log with
# stations blanked shifts the prediction by a mean 1.1F with one station down,
# 1.7F with two, and 3.2F with three — past the model's own 1.98F test MAE,
# where the post stops being degraded and starts being misleading. Set to
# len(UPSTREAM) to always post, or 0 for the old all-or-nothing behaviour.
MAX_DEGRADED_UPSTREAM = 2

for name, m in [("high", model_high), ("t3h", model_t3h), ("t6h", model_t6h)]:
    n_expected = getattr(m, "n_features_in_", None)
    if n_expected is not None and n_expected != len(FEATURE_COLS):
        raise RuntimeError(
            f"Model {name} expects {n_expected} features but manifest has {len(FEATURE_COLS)}"
        )
log.info("✅ Models + manifest loaded (%d features)", len(FEATURE_COLS))

# ── Constants ──────────────────────────────────────────────────────────────
KNYC_LAT, KNYC_LON = 40.7794, -73.9692
PRIMARY = "KNYC"
SKY_TO_OKTAS = {"CLR": 0, "SKC": 0, "NSC": 0, "NCD": 0,
                "FEW": 2, "SCT": 4, "BKN": 6, "OVC": 8, "VV": 8}
SANITY = {"tmpf": (-30, 115), "dwpf": (-40, 90), "relh": (0, 100),
          "drct": (0, 360), "sknt": (0, 90), "mslp": (940, 1060),
          "p01i": (0, 10), "feel": (-60, 130)}
STALENESS_LIMIT = timedelta(minutes=90)
AVWX_URL = "https://aviationweather.gov/api/data/metar"
IEM_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
IEM_VARS = "tmpf,dwpf,relh,drct,sknt,mslp,p01i,skyc1,skyc2,skyc3,skyl1,metar"
# If aviationweather's newest ob is older than this, fall back to / merge IEM.
FALLBACK_STALE = timedelta(minutes=65)


# ── aviationweather.gov fetch ───────────────────────────────────────────────
def fetch_avwx(station: str, hours_back: float) -> pd.DataFrame:
    """Live METAR feed (FAA/NWS text data server) — a given hour's ob is
    queryable within ~2 min of being issued, unlike IEM's archive CGI which
    re-ingests on its own, inconsistent schedule.

    Normalizes every station onto the :51 grid the models were trained on,
    since a routine METAR can post a minute or two off nominal.
    """
    params = {"ids": station, "format": "json", "hours": hours_back}
    for attempt in range(4):
        try:
            resp = requests.get(AVWX_URL, params=params, timeout=30)
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            if attempt == 3:
                raise
            log.warning("aviationweather.gov fetch %s attempt %d failed: %s",
                        station, attempt + 1, exc)
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"aviationweather.gov fetch failed for {station} after retries")

    records = [r for r in resp.json() if r.get("metarType") == "METAR"]
    if not records:
        return pd.DataFrame()

    rows = []
    for r in records:
        clouds = r.get("clouds") or []
        # Clear sky arrives as "clouds": [] plus a top-level "cover": "CLR".
        # Reading only clouds[0] left skyc1 NaN, which engineer_features then
        # filled to 4 oktas — the model never saw a clear hour live.
        top_cover = r.get("cover") if isinstance(r.get("cover"), str) else np.nan
        wdir = r.get("wdir")
        temp_c, dewp_c = r.get("temp"), r.get("dewp")
        # aviationweather has no humidity field; derive relh (%) from temp/dewp
        # with the same Magnus coefficients engineer_features uses.
        if temp_c is not None and dewp_c is not None:
            a, b = 17.625, 243.04
            relh = (100 * math.exp(a * dewp_c / (b + dewp_c))
                    / math.exp(a * temp_c / (b + temp_c)))
        else:
            relh = np.nan
        rows.append({
            "valid": datetime.fromtimestamp(r["obsTime"], tz=timezone.utc),
            "tmpf": temp_c * 9 / 5 + 32 if temp_c is not None else np.nan,
            "dwpf": dewp_c * 9 / 5 + 32 if dewp_c is not None else np.nan,
            "relh": relh,
            "drct": wdir if isinstance(wdir, (int, float)) else np.nan,
            "sknt": r.get("wspd", np.nan),
            "mslp": r.get("slp", np.nan),
            "p01i": r.get("precip", np.nan),
            "skyc1": clouds[0]["cover"] if len(clouds) > 0 else top_cover,
            "skyc2": clouds[1]["cover"] if len(clouds) > 1 else np.nan,
            "skyc3": clouds[2]["cover"] if len(clouds) > 2 else np.nan,
            "skyl1": clouds[0]["base"] if len(clouds) > 0 else np.nan,
            "metar": r.get("rawOb"),
        })

    df = pd.DataFrame(rows)
    df["valid"] = df["valid"].dt.floor("1h") + pd.Timedelta(minutes=51)
    df = df.drop_duplicates("valid", keep="last")

    for col in ["tmpf", "dwpf", "relh", "drct", "sknt", "mslp", "p01i", "skyl1"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col, (lo, hi) in SANITY.items():
        if col in df.columns:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

    return df.sort_values("valid").reset_index(drop=True)


# ── IEM fallback fetch ──────────────────────────────────────────────────────
def fetch_iem(station: str, hours_back: float) -> pd.DataFrame:
    """IEM ASOS archive fallback, returning the same schema as fetch_avwx
    (normalized to the :51 grid). IEM supplies relh directly. Used only when
    the aviationweather feed is empty or hasn't ingested the latest ob yet."""
    now = datetime.now(timezone.utc)
    start = now - timedelta(hours=hours_back)
    end = now + timedelta(hours=1)
    params = {
        "station": station, "data": IEM_VARS,
        "year1": start.year, "month1": start.month, "day1": start.day, "hour1": start.hour,
        "year2": end.year, "month2": end.month, "day2": end.day, "hour2": end.hour,
        "tz": "UTC", "format": "comma", "latlon": "no", "elev": "no",
        "missing": "M", "trace": "T", "direct": "no", "report_type": "3",
        "_nocache": int(now.timestamp()),
    }
    for attempt in range(3):
        resp = requests.get(params=params, url=IEM_URL, timeout=30,
                            headers={"Cache-Control": "no-cache"})
        if resp.status_code == 429:
            time.sleep(5 * (attempt + 1))
            continue
        resp.raise_for_status()
        break
    else:
        raise RuntimeError(f"IEM fetch failed for {station} after retries")

    text = "\n".join(l for l in resp.text.splitlines()
                     if not l.startswith("#") and l.strip())
    if not text or "\n" not in text:
        return pd.DataFrame()

    df = pd.read_csv(StringIO(text))
    df.columns = df.columns.str.strip()
    if "valid" not in df.columns or df.empty:
        return pd.DataFrame()
    df["valid"] = pd.to_datetime(df["valid"]).dt.tz_localize("UTC")
    df["valid"] = df["valid"].dt.floor("1h") + pd.Timedelta(minutes=51)
    df = df.drop_duplicates("valid", keep="last")

    for col in ["skyc1", "skyc2", "skyc3", "metar"]:
        if col not in df.columns:
            df[col] = np.nan
    for col in ["tmpf", "dwpf", "relh", "drct", "sknt", "mslp", "p01i", "skyl1"]:
        df[col] = pd.to_numeric(df.get(col), errors="coerce")
    for col, (lo, hi) in SANITY.items():
        if col in df.columns:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

    keep = ["valid", "tmpf", "dwpf", "relh", "drct", "sknt", "mslp",
            "p01i", "skyc1", "skyc2", "skyc3", "skyl1", "metar"]
    return df[keep].sort_values("valid").reset_index(drop=True)


def fetch_obs(station: str, hours_back: float) -> pd.DataFrame:
    """aviationweather.gov primary; if it's empty or its newest ob is stale
    (feed hasn't posted the latest hour yet), merge in IEM so the freshest
    available ob wins. aviationweather values are preferred where both cover
    the same timestamp."""
    try:
        df = fetch_avwx(station, hours_back)
    except Exception as exc:
        log.warning("aviationweather %s failed (%s) — falling back to IEM", station, exc)
        df = pd.DataFrame()

    if not df.empty:
        age = datetime.now(timezone.utc) - df["valid"].iloc[-1].to_pydatetime()
        if age <= FALLBACK_STALE:
            return df
        log.info("aviationweather %s latest ob %s old — supplementing with IEM", station, age)
    else:
        log.info("aviationweather %s returned nothing — falling back to IEM", station)

    try:
        iem = fetch_iem(station, hours_back)
    except Exception as exc:
        log.warning("IEM fallback %s failed: %s", station, exc)
        iem = pd.DataFrame()

    if iem.empty:
        return df
    if df.empty:
        return iem
    # Union of both; keep aviationweather's row when the timestamp collides.
    merged = pd.concat([df, iem], ignore_index=True)
    merged = merged.sort_values("valid").drop_duplicates("valid", keep="first")
    return merged.reset_index(drop=True)


# ── Parsing helpers ────────────────────────────────────────────────────────
def parse_6hr_max(metar: str) -> float:
    if not isinstance(metar, str) or " RMK" not in metar:
        return np.nan
    rmk = metar.split(" RMK", 1)[1]
    m = re.search(r"(?:^| )1([01]\d{3})(?:$| )", rmk)
    if m is None:
        return np.nan
    raw = m.group(1)
    sign = -1 if raw[0] == "1" else 1
    temp_c = sign * int(raw[1:]) / 10.0
    if not (-50 <= temp_c <= 55):
        return np.nan
    return temp_c * 9 / 5 + 32


def cloud_oktas(row) -> float:
    vals = []
    for c in ("skyc1", "skyc2", "skyc3"):
        v = row.get(c)
        if isinstance(v, str):
            vals.append(SKY_TO_OKTAS.get(v.strip().upper(), np.nan))
    if not vals:
        return np.nan
    arr = np.array(vals, dtype=float)
    return float(np.nanmax(arr)) if not np.all(np.isnan(arr)) else np.nan


def solar_zenith_deg(valid_utc: pd.Series) -> np.ndarray:
    t = valid_utc.dt.tz_convert("UTC")
    # Unit-independent Julian day. Do NOT use t.astype("int64"): its scale
    # depends on the datetime resolution (ns on pandas 2, often us on pandas 3),
    # and dividing microseconds by a nanosecond day put every row in Jan 1970.
    jd = (t - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(days=1) + 2440587.5
    n = jd - 2451545.0
    L = (280.460 + 0.9856474 * n) % 360
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = np.radians(L + 1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    eps = np.radians(23.439 - 0.0000004 * n)
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    eqt = 4 * np.degrees(np.radians(L) - 0.0057183
                         - np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam)))
    utc_hours = t.dt.hour + t.dt.minute / 60 + t.dt.second / 3600
    solar_time = (utc_hours + KNYC_LON / 15 + eqt / 60) % 24
    ha = np.radians(15 * (solar_time - 12))
    lat_r = math.radians(KNYC_LAT)
    cos_z = (math.sin(lat_r) * np.sin(dec)
             + math.cos(lat_r) * np.cos(dec) * np.cos(ha))
    cos_z = np.clip(cos_z, -1, 1)
    return np.degrees(np.arccos(cos_z))


# ── Feature engineering — must match build_training_data.py exactly ────────
def engineer_features(raw: pd.DataFrame, upstream: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = raw.copy()

    df["valid_local"] = df["valid"].dt.tz_convert(NY_TZ)
    df["local_date"] = df["valid_local"].dt.date
    df["hour"] = df["valid_local"].dt.hour
    df["month"] = df["valid_local"].dt.month
    df["dayofyear"] = df["valid_local"].dt.dayofyear
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    if "feel" not in df.columns:
        df["feel"] = df["tmpf"]
    df["feel"] = df["feel"].fillna(df["tmpf"])
    df["feel_gap"] = df["tmpf"] - df["feel"]
    df["dew_depression"] = df["tmpf"] - df["dwpf"]
    df["dew_dep_tend_3h"] = df["dew_depression"].diff(3)

    df["drct"] = df.get("drct", pd.Series(np.nan, index=df.index))
    df["sknt"] = df["sknt"].fillna(0)
    drct_rad = np.radians(df["drct"])
    df["u_wind"] = (-df["sknt"] * np.sin(drct_rad)).fillna(0)
    df["v_wind"] = (-df["sknt"] * np.cos(drct_rad)).fillna(0)

    df["cloud_oktas"] = df.apply(cloud_oktas, axis=1)
    df["cloud_oktas"] = df["cloud_oktas"].ffill(limit=3).fillna(4)
    df["cloud_tend_3h"] = df["cloud_oktas"].diff(3)
    df["ceiling_ft"] = df.get("skyl1", pd.Series(np.nan, index=df.index)).fillna(25000)

    df["p01i"] = df.get("p01i", pd.Series(0.0, index=df.index)).fillna(0)
    df["precip_24h"] = df["p01i"].rolling(24, min_periods=1).sum()
    df["is_precip"] = (df["p01i"] > 0.005).astype(int)

    zen = solar_zenith_deg(df["valid"])
    df["solar_zenith"] = zen
    df["solar_alt"] = np.clip(90 - zen, 0, None)
    df["cos_zenith"] = np.clip(np.cos(np.radians(zen)), 0, None)

    df["mslp"] = df["mslp"].ffill()
    df["relh"] = df["relh"].astype(float)
    mask = df["relh"].isna()
    if mask.any():
        a, b = 17.625, 243.04
        T_C = (df.loc[mask, "tmpf"] - 32) * 5 / 9
        D_C = (df.loc[mask, "dwpf"] - 32) * 5 / 9
        df.loc[mask, "relh"] = (
            100 * np.exp(a * D_C / (b + D_C)) / np.exp(a * T_C / (b + T_C))
        )

    for c in ("mslp", "tmpf"):
        for h in (1, 3, 6):
            df[f"{c}_tend_{h}h"] = df[c].diff(h)
    for lag in (1, 2, 3, 6, 12, 24):
        df[f"tmpf_lag_{lag}h"] = df["tmpf"].shift(lag)
        df[f"dwpf_lag_{lag}h"] = df["dwpf"].shift(lag)
    df["tmpf_roll3_mean"] = df["tmpf"].shift(1).rolling(3).mean()
    df["tmpf_roll6_mean"] = df["tmpf"].shift(1).rolling(6).mean()
    df["tmpf_roll24_mean"] = df["tmpf"].shift(1).rolling(24).mean()
    df["tmpf_roll3_std"] = df["tmpf"].shift(1).rolling(3).std()
    df["mslp_roll3_mean"] = df["mslp"].shift(1).rolling(3).mean()

    # 6-hour max temp from METAR for floor-lock logic.
    df["mxtmpf_6hr"] = (
        df["metar"].apply(parse_6hr_max) if "metar" in df.columns else np.nan
    )

    # ~60 single-column inserts above leave the frame fragmented, and pandas
    # logged a PerformanceWarning per insert below (78 lines a day in the
    # journal). One copy consolidates it; the frame is only ~72 rows.
    df = df.copy()

    # Upstream-station features.
    for code in UPSTREAM:
        udf = upstream.get(code, pd.DataFrame())
        if udf.empty:
            df[f"{code}_tmpf"] = np.nan
            df[f"{code}_dwpf"] = np.nan
            df[f"{code}_sknt"] = np.nan
            df[f"{code}_drct"] = np.nan
        else:
            u = udf[["valid", "tmpf", "dwpf", "sknt", "drct"]].rename(
                columns={"tmpf": f"{code}_tmpf", "dwpf": f"{code}_dwpf",
                         "sknt": f"{code}_sknt", "drct": f"{code}_drct"})
            df = df.merge(u, on="valid", how="left")
        # Bridge brief upstream gaps, then resolve variable/calm winds: a VRB ob
        # carries a valid speed but no numeric direction, so {code}_drct is NaN.
        # Left as-is it drops the whole current row via dropna() and can stall
        # posting. ffill carries the last real value; drct then falls back to 0
        # (matching KNYC's own calm/VRB -> u/v = 0 handling). A fully-down
        # station still drops the row via its NaN temperature.
        for suffix in ("tmpf", "dwpf", "sknt", "drct"):
            df[f"{code}_{suffix}"] = df[f"{code}_{suffix}"].ffill(limit=3)
        # Only resolve VRB/calm to 0 where the station actually reported. A
        # fully-down station must stay NaN so XGBoost takes its learned missing
        # branch rather than a fabricated "calm wind from due north".
        reported = df[f"{code}_sknt"].notna()
        df.loc[reported, f"{code}_drct"] = df.loc[reported, f"{code}_drct"].fillna(0.0)
        df[f"{code}_tmpf_delta"] = df[f"{code}_tmpf"] - df["tmpf"]
        df[f"{code}_tmpf_tend_3h"] = df[f"{code}_tmpf"].diff(3)

    # Climatology baseline column expected by the model. The training notebook
    # writes per-(month,hour) means; at inference we approximate with a
    # 30-day window of the most recent obs at the same hour. If that fails,
    # fall back to current tmpf (anomaly = 0).
    if "tmpf_clim_global" not in df.columns:
        df["tmpf_clim_global"] = df["tmpf"]
    df["tmpf_anomaly"] = df["tmpf"] - df["tmpf_clim_global"]

    return df


# ── Climatology (loaded from training data if available) ───────────────────
clim_path = paths.CLIMATOLOGY
if clim_path.exists():
    _clim = pd.read_csv(clim_path)
    CLIM_MAP = {(int(r.month), int(r.hour)): float(r.tmpf_clim) for r in _clim.itertuples()}
    log.info("Loaded climatology with %d (month,hour) bins", len(CLIM_MAP))
else:
    CLIM_MAP = {}
    log.warning("tmpf_climatology.csv missing — anomaly feature will be zero")


def _apply_climatology(df: pd.DataFrame) -> pd.DataFrame:
    if not CLIM_MAP:
        return df
    df["tmpf_clim_global"] = [
        CLIM_MAP.get((int(m), int(h)), float(t))
        for m, h, t in zip(df["month"], df["hour"], df["tmpf"])
    ]
    df["tmpf_anomaly"] = df["tmpf"] - df["tmpf_clim_global"]
    return df


# ── Nowcast ────────────────────────────────────────────────────────────────
# The NWS climate day that CLINYC (and therefore Kalshi) settles on is local
# STANDARD time all year: 01:00-01:00 EDT during daylight saving. The obs floor
# must use the same day, or a warm 00:51 EDT ob from the previous climate day
# becomes a floor above the settlement (2026-10-17: floor 63, CLI 62).
CLIMATE_TZ = scorer.CLIMATE_TZ

# Evening lock: from this NY-local hour on, once the current temp has fallen at
# least EVENING_LOCK_MARGIN_F below the observed high, the high is in. Over the
# first 53 live days the rounded observed high matched the CLI in 92% of
# evening hours while max(obs, pred) matched only 49-64% (the model keeps
# calling ~0.5F above a high that already happened).
EVENING_LOCK_HOUR = 19
EVENING_LOCK_MARGIN_F = 1.0


def _observed_high(df: pd.DataFrame, climate_date) -> float | None:
    """Highest observation so far on `climate_date` (LST climate day): hourly
    tmpf plus METAR 6-hr max groups whose whole window lies inside that day.

    The 6-hr group (00/06/12/18Z) covers the trailing 6 hours; for the first
    group after midnight that window straddles into the previous climate day
    and can carry yesterday evening's warmth, so it is only trusted when the
    window start is on the same climate date.
    """
    valid_lst = df["valid"].dt.tz_convert(CLIMATE_TZ)
    day_mask = valid_lst.dt.date == climate_date
    day_tmpf = df.loc[day_mask, "tmpf"].dropna()
    max_tmpf = float(day_tmpf.max()) if not day_tmpf.empty else None

    window_start = valid_lst - pd.Timedelta(hours=6)
    mxt_mask = day_mask & (window_start.dt.date == climate_date)
    day_mxt = df.loc[mxt_mask, "mxtmpf_6hr"].dropna()
    max_mxt = float(day_mxt.max()) if not day_mxt.empty else None

    candidates = [v for v in (max_tmpf, max_mxt) if v is not None]
    return max(candidates) if candidates else None


# ASOS daily summary messages (~20:15Z and ~21:15Z): the official max so far,
# which the hourly METARs miss on most afternoons. Cached; any failure just
# leaves the hourly floor in place.
DSM_CACHE_TTL = timedelta(minutes=10)
_dsm_cache: dict = {"at": None, "msgs": []}


def _dsm_max(climate_date, now_utc: datetime | None = None) -> dict | None:
    now_utc = now_utc or datetime.now(timezone.utc)
    at = _dsm_cache["at"]
    if at is None or now_utc - at > DSM_CACHE_TTL:
        try:
            _dsm_cache["msgs"] = dsm_mod.fetch_latest(now_utc)
        except Exception as exc:  # noqa: BLE001 - never block a post
            log.warning("DSM fetch failed: %s", exc)
        _dsm_cache["at"] = now_utc
    return dsm_mod.max_so_far(_dsm_cache["msgs"], climate_date, now_utc)


def combine_obs_high(hourly: float | None, dsm: dict | None) -> float | None:
    """Observed-high floor: hourly METARs and 6-h groups, raised to the DSM max."""
    vals = [v for v in (hourly, dsm["max_f"] if dsm else None) if v is not None]
    return max(vals) if vals else None


# Midnight highs (docs/PLAN_MIDNIGHT.md): on days that open with a sharp drop the
# high can come at 00:00 LST, between two hourly METARs. Interpolate the
# temperature at that moment and use it, less a margin picked on 2024, as a floor.
MIDNIGHT_MARGIN_F = 0.5
MIDNIGHT_MAX_GAP = pd.Timedelta(hours=2)


def _midnight_floor(df: pd.DataFrame, climate_date, dsm: dict | None) -> float | None:
    """Estimated floor on the day's high from the readings either side of the
    climate day's start. None before the day's first reading, when those readings
    are more than MIDNIGHT_MAX_GAP apart, or once a DSM for the day is out (it
    carries the official max so far, midnight included)."""
    if dsm is not None:
        return None
    start = pd.Timestamp(climate_date).tz_localize(CLIMATE_TZ)
    obs = df[["valid", "tmpf"]].dropna().sort_values("valid")
    before, after = obs[obs["valid"] <= start], obs[obs["valid"] > start]
    if before.empty or after.empty:
        return None
    a, b = before.iloc[-1], after.iloc[0]
    gap = b["valid"] - a["valid"]
    if gap > MIDNIGHT_MAX_GAP:
        return None
    return float(a["tmpf"] + (b["tmpf"] - a["tmpf"]) * ((start - a["valid"]) / gap)) - MIDNIGHT_MARGIN_F


def reassess_high(pred_high: float, obs_high: float | None, cur_temp: float,
                  local_hour: int) -> float:
    """Best single estimate of the day's high.

    Normally max(observed, model) — the high cannot come in below what has been
    seen. In the evening, once the temperature has clearly turned down, the
    observed high is the answer and the model's residual optimism is dropped.
    """
    if obs_high is None:
        return pred_high
    if local_hour >= EVENING_LOCK_HOUR and cur_temp <= obs_high - EVENING_LOCK_MARGIN_F:
        return obs_high
    return max(obs_high, pred_high)


def pick_official(original: dict, v2: dict | None) -> tuple[str, dict]:
    """(model name, its predictions) for the post, the nowcast log, the Kalshi
    tape and the scorecard: v2, or the original models when v2 failed or had no
    forecast guidance at all."""
    if v2 is None or v2["fallback"]:
        return "original", original
    return v2["candidate"], v2


def compute_nowcast() -> dict:
    """Fetch obs, build features, predict. No side effects (no log writes), so
    it can be re-run every minute while waiting for late stations."""
    raw = fetch_obs(PRIMARY, hours_back=72)
    if raw.empty:
        raise RuntimeError("No KNYC obs from aviationweather.gov or IEM")

    upstream = {}
    for s in UPSTREAM:
        try:
            upstream[s] = fetch_obs(s, hours_back=72)
        except Exception as exc:
            log.warning("Upstream %s fetch failed: %s — proceeding with NaN", s, exc)
            upstream[s] = pd.DataFrame()
        time.sleep(0.3)

    df = engineer_features(raw, upstream)
    df = _apply_climatology(df)

    ready = df.dropna(subset=REQUIRED_FEATURE_COLS)
    if ready.empty:
        raise RuntimeError(
            "Insufficient recent KNYC obs to fill the required features. "
            f"Latest row has missing: {df.iloc[-1][REQUIRED_FEATURE_COLS].isna().sum()} cols."
        )

    latest = ready.iloc[[-1]]
    valid_t = latest["valid"].iloc[0]
    age = datetime.now(timezone.utc) - valid_t.to_pydatetime()
    if age > STALENESS_LIMIT:
        raise RuntimeError(
            f"Latest usable obs is {age} old (>{STALENESS_LIMIT}). Refusing to post stale forecast."
        )

    # Upstream stations are optional inputs; note which ones are absent so the
    # post and the log both record that this forecast ran on partial data.
    degraded = [s for s in UPSTREAM if pd.isna(latest[f"{s}_tmpf"].iloc[0])]
    if len(degraded) > MAX_DEGRADED_UPSTREAM:
        raise RuntimeError(
            f"{len(degraded)}/{len(UPSTREAM)} upstream stations unavailable "
            f"({', '.join(degraded)}) — more than MAX_DEGRADED_UPSTREAM="
            f"{MAX_DEGRADED_UPSTREAM}. The daily-high prediction would shift by "
            f"more than the model's own MAE. Refusing to post."
        )
    if degraded:
        log.warning("Forecasting without %d/%d upstream station(s): %s",
                    len(degraded), len(UPSTREAM), ", ".join(degraded))

    # Stations still reporting whose ob for THIS hour has not landed yet: their
    # columns are forward-filled from the previous hour, which is not what the
    # model was trained on. KPHL/KBWI/KBOS issue at :54 and were stale in ~98%
    # of hours at the :55 tick; post_nowcast_to_channel waits for them.
    stale_upstream = [
        s for s in UPSTREAM
        if s not in degraded and (upstream[s].empty or upstream[s]["valid"].max() < valid_t)
    ]

    cur_temp = float(latest["tmpf"].iloc[0])
    cur_dwpf = float(latest["dwpf"].iloc[0])
    cur_relh = float(latest["relh"].iloc[0])
    cur_wind_kt = float(latest["sknt"].iloc[0])
    cur_drct = float(latest["drct"].iloc[0]) if not pd.isna(latest["drct"].iloc[0]) else None

    X = latest[FEATURE_COLS]
    original = {"pred_high": float(model_high.predict(X)[0]),
                "pred_t3h": float(model_t3h.predict(X)[0]),
                "pred_t6h": float(model_t6h.predict(X)[0])}

    # today_local (NY civil date) names the Kalshi event; the floor itself is
    # taken over the LST climate day of that date (see CLIMATE_TZ).
    today_local = datetime.now(NY_TZ).date()
    obs_high_hourly = _observed_high(df, today_local)
    dsm = _dsm_max(today_local)
    obs_high = combine_obs_high(obs_high_hourly, dsm)
    obs_from_dsm = dsm is not None and (obs_high_hourly is None or dsm["max_f"] > obs_high_hourly)
    local_hour = valid_t.astimezone(NY_TZ).hour
    # An estimate, so it only feeds the reassessed high; obs_high stays observed.
    midnight = _midnight_floor(df, today_local, dsm)
    floor = max((v for v in (obs_high, midnight) if v is not None), default=None)
    original["reassessed"] = reassess_high(original["pred_high"], floor, cur_temp, local_hour)

    v2 = None
    if V2 is not None:
        try:
            v2 = V2.predict(df, valid_t, original)
            v2["reassessed"] = reassess_high(v2["pred_high"], floor, cur_temp, local_hour)
        except Exception as exc:  # noqa: BLE001 - fall back to the original models, never skip a post
            log.warning("%s prediction failed, using the original model: %s", OFFICIAL_MODEL, exc)
            v2 = None

    model, official = pick_official(original, v2)
    pred_high, pred_t3h, pred_t6h = official["pred_high"], official["pred_t3h"], official["pred_t6h"]
    reassessed = official["reassessed"]
    log.info("model=%s sources=%s original: high=%.1f reassessed=%.1f", model,
             v2["sources_ok"] if v2 else "-", original["pred_high"], original["reassessed"])

    log.info(
        "valid=%s temp=%.1f t3h=%.1f t6h=%.1f high=%.1f obs_high=%s reassessed=%.1f "
        "age=%s stale_upstream=%s dsm=%s midnight=%s",
        valid_t.isoformat(), cur_temp, pred_t3h, pred_t6h, pred_high,
        f"{obs_high:.1f}" if obs_high is not None else "-",
        reassessed, age, ",".join(stale_upstream) or "-",
        f"{dsm['max_f']:.0f}@{dsm['max_time'].astimezone(NY_TZ):%H:%M}" if dsm else "-",
        f"{midnight:.1f}" if midnight is not None else "-",
    )

    return {
        "valid_t": valid_t,
        "today_local": today_local,
        "cur_temp": cur_temp,
        "cur_dwpf": cur_dwpf,
        "cur_relh": cur_relh,
        "cur_wind_kt": cur_wind_kt,
        "cur_drct": cur_drct,
        "pred_t3h": pred_t3h,
        "pred_t6h": pred_t6h,
        "pred_high": pred_high,
        "obs_high": obs_high,
        "obs_high_hourly": obs_high_hourly,
        "obs_dsm": dsm if obs_from_dsm else None,
        "reassessed": reassessed,
        # Set only when the midnight estimate is what decided the reassessed high.
        "midnight_floor": midnight if midnight is not None and midnight == reassessed
        and (obs_high is None or midnight > obs_high) else None,
        "degraded": degraded,
        "stale_upstream": stale_upstream,
        "features": X.iloc[0].to_dict(),
        "model": model,
        "original": original,
        "v2": v2,
    }


def log_nowcast(data: dict) -> None:
    """Persist one posted nowcast: the nowcast-log row, the Kalshi ladder
    snapshot and the prediction-tape row. Called once per posted hour."""
    valid_t = data["valid_t"]
    try:
        row = {**data["features"],
               "valid_t": valid_t.isoformat(),
               "pred_high": data["pred_high"], "pred_t3h": data["pred_t3h"],
               "pred_t6h": data["pred_t6h"],
               "obs_high": data["obs_high"], "reassessed": data["reassessed"]}
        _append_log_row(row)
    except Exception as exc:
        log.warning("nowcast log write failed: %s", exc)

    # Both models side by side. *_prod = the original models and *_cand = v2, as
    # during the trial, so the file stays one continuous series.
    v2 = data.get("v2")
    if v2:
        try:
            orig = data["original"]
            srow = {"valid_t": valid_t.isoformat(),
                    "local_hour": valid_t.astimezone(NY_TZ).hour,
                    "cur_temp": data["cur_temp"], "obs_high": data["obs_high"],
                    "pred_high_prod": orig["pred_high"], "reassessed_prod": orig["reassessed"],
                    "pred_t3h_prod": orig["pred_t3h"], "pred_t6h_prod": orig["pred_t6h"],
                    "candidate": v2["candidate"],
                    "pred_high_cand": v2["pred_high"], "reassessed_cand": v2["reassessed"],
                    "pred_t3h_cand": v2["pred_t3h"], "pred_t6h_cand": v2["pred_t6h"],
                    **{k: v for k, v in v2.items()
                       if k not in ("candidate", "pred_high", "reassessed", "pred_t3h", "pred_t6h")}}
            _append_log_row(srow, path=paths.SHADOW_LOG)
        except Exception as exc:  # noqa: BLE001
            log.warning("shadow log write failed: %s", exc)

    # Kalshi bracket prices at this exact hour. Historical prices cannot be
    # recovered after the fact — the order book is gone once the event settles —
    # so this snapshot is the only chance to capture them. Everything here is
    # best-effort: a Kalshi outage must never stop a forecast from posting.
    try:
        brackets = km.fetch_brackets(data["today_local"])
        if brackets.empty:
            log.info("no open Kalshi contracts for %s — skipping market log",
                     data["today_local"])
        else:
            problems = km.check_ladder(brackets)
            if problems:
                log.warning("Kalshi ladder looks wrong: %s", "; ".join(problems))
            snap = brackets.copy()
            snap.insert(0, "valid_t", valid_t.isoformat())
            snap.to_csv(MARKET_LOG_PATH, mode="a",
                        header=not MARKET_LOG_PATH.exists(), index=False)
            tape.append_row(valid_t, data["pred_high"], data["obs_high"],
                            data["reassessed"], brackets)
    except Exception as exc:
        log.warning("market log write failed: %s", exc)


def _last_logged_valid() -> datetime | None:
    """valid_t of the newest row in nowcast_log.csv, so a restart neither
    re-logs the current hour nor forgets what it already posted."""
    last = _last_log_line()
    if not last:
        return None
    try:
        header = pd.read_csv(LOG_PATH, nrows=0).columns.tolist()
        row = pd.read_csv(StringIO(last), header=None, names=header)
        return pd.Timestamp(row["valid_t"].iloc[0]).to_pydatetime()
    except Exception as exc:
        log.warning("could not read last valid_t from %s: %s", LOG_PATH.name, exc)
        return None


# ── Discord embed ──────────────────────────────────────────────────────────
def _temp_color(t: float) -> int:
    if t < 32:  return 0x4169E1
    if t < 50:  return 0x00BFFF
    if t < 70:  return 0x00C851
    if t < 85:  return 0xFF8C00
    return 0xFF2400


def _wind_dir(deg: float | None) -> str:
    if deg is None or pd.isna(deg):
        return ""
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return dirs[int((deg + 11.25) // 22.5) % 16]


def build_embed(data: dict) -> discord.Embed:
    color = _temp_color(data["reassessed"])
    obs_ts = data["valid_t"].astimezone(NY_TZ).strftime("%H:%M %Z")
    obs_str = f"{data['obs_high']:.1f}°F" if data["obs_high"] is not None else "—"
    if data.get("obs_dsm"):
        t = data["obs_dsm"]["max_time"].astimezone(NY_TZ).strftime("%I:%M %p").lstrip("0")
        obs_str += f"\n*(NWS summary, {t})*"
    obs_note = (
        "\n*(obs exceeded model)*"
        if data["obs_high"] is not None and data["obs_high"] > data["pred_high"]
        else ""
    )
    if data.get("midnight_floor") is not None:
        obs_note = "\n*(estimated midnight high)*"
    wind_str = (
        f"{_wind_dir(data['cur_drct'])} {data['cur_wind_kt']:.0f} kt"
        if data["cur_wind_kt"] is not None
        else "calm"
    )

    embed = discord.Embed(
        title="🌡️ KNYC Nowcaster Update",
        description=f"Latest METAR: **{obs_ts}** · Central Park, NYC",
        color=color,
        timestamp=datetime.now(timezone.utc),
    )
    embed.add_field(name="Current Temp", value=f"**{data['cur_temp']:.1f}°F**", inline=True)
    embed.add_field(name="Dewpoint", value=f"{data['cur_dwpf']:.1f}°F", inline=True)
    embed.add_field(name="Rel. Humidity", value=f"{data['cur_relh']:.0f}%", inline=True)
    embed.add_field(name="Wind", value=wind_str, inline=True)
    embed.add_field(name="t+3h Forecast", value=f"{data['pred_t3h']:.1f}°F", inline=True)
    embed.add_field(name="t+6h Forecast", value=f"{data['pred_t6h']:.1f}°F", inline=True)
    embed.add_field(name="Model Daily High", value=f"{data['pred_high']:.1f}°F", inline=True)
    embed.add_field(name="Obs High So Far", value=obs_str, inline=True)
    embed.add_field(
        name="Reassessed High",
        value=f"**{data['reassessed']:.1f}°F**{obs_note}",
        inline=True,
    )
    footer = "XGBoost · KNYC ASOS + upstream · aviationweather.gov · NWS CLI"
    if data["model"] != "original":
        footer = "v2 · XGBoost · KNYC ASOS + upstream · NWS guidance (GFS MOS, LAMP, NBM) · NWS CLI"
    elif OFFICIAL_MODEL != "original":
        footer += "\n⚠️ NWS forecast guidance unavailable: using the original model this hour"
    degraded = data.get("degraded") or []
    if degraded:
        footer += f"\n⚠️ {len(degraded)} upstream station(s) unavailable: {', '.join(degraded)}"
    stale_up = data.get("stale_upstream") or []
    if stale_up:
        footer += f"\n⏱️ Using previous hour for: {', '.join(stale_up)}"
    embed.set_footer(text=footer)
    return embed


# ── Discord plumbing ───────────────────────────────────────────────────────
intents = discord.Intents.default()
bot = discord.Client(intents=intents)

# Seeded from the log so a restart (systemd, deploy, apt upgrade) neither
# re-logs the hour it already logged nor loses track of what it posted.
last_logged_valid: datetime | None = _last_logged_valid()
last_posted_valid: datetime | None = last_logged_valid
FRESH_RETRY_DEADLINE = timedelta(minutes=50)
FRESH_RETRY_INTERVAL = timedelta(seconds=60)
# How long the hourly tick waits for upstream stations whose ob for this hour
# has not landed yet (KPHL/KBWI/KBOS issue at :54, after the :55 tick starts
# fetching). After this the post goes out with their previous-hour values.
UPSTREAM_SYNC_WAIT = timedelta(minutes=8)


def _log_once(data: dict) -> None:
    """log_nowcast, but at most once per valid_t across polls and restarts."""
    global last_logged_valid
    if last_logged_valid is not None and data["valid_t"] <= last_logged_valid:
        log.info("valid %s already logged — not logging again",
                 data["valid_t"].isoformat())
        return
    log_nowcast(data)
    last_logged_valid = data["valid_t"]


async def post_nowcast_to_channel(*, wait_for_fresh: bool = False) -> None:
    """Fetch + post a nowcast embed, then log it once.

    wait_for_fresh=True (the hourly :55 tick): if the newest available METAR
    is the same one already posted last hour, retry every 60s until a newer
    ob shows up — KNYC's METAR usually lands ~:51-:53 but can run late.
    Capped at FRESH_RETRY_DEADLINE so a dead feed can't stall past the next
    scheduled tick. Once KNYC is fresh, also wait up to UPSTREAM_SYNC_WAIT for
    late upstream stations so the model sees this hour's inputs, not last
    hour's forward-filled ones.

    Only the attempt that is actually posted is logged: retries are pure
    recomputation, so the logs get one row per hour with the inputs and Kalshi
    prices as they stood when the forecast went out.
    """
    global last_posted_valid
    guild = bot.get_guild(GUILD_ID)
    if guild is None:
        log.error("Guild %s not found", GUILD_ID)
        return
    channel = discord.utils.get(guild.text_channels, name=CHANNEL_NAME)
    if channel is None:
        log.error("No #%s channel in %s", CHANNEL_NAME, guild.name)
        return

    tick_start = datetime.now(timezone.utc)
    deadline = tick_start + FRESH_RETRY_DEADLINE if wait_for_fresh else None
    last_exc: Exception | None = None
    attempt = 0

    while True:
        attempt += 1
        try:
            # In a worker thread: compute_nowcast() blocks for 10-40s (9 HTTP
            # fetches, their sleeps, and model inference). On the event loop it
            # starves the gateway heartbeat, which makes Discord drop the
            # connection and forces a RESUME every cycle.
            data = await asyncio.to_thread(compute_nowcast)
            stale = (
                wait_for_fresh
                and last_posted_valid is not None
                and data["valid_t"] <= last_posted_valid
            )
            waiting_upstream = (
                wait_for_fresh
                and not stale
                and data["stale_upstream"]
                and datetime.now(timezone.utc) - tick_start < UPSTREAM_SYNC_WAIT
            )
            if not stale and not waiting_upstream:
                embed = build_embed(data)
                await channel.send(embed=embed)
                last_posted_valid = data["valid_t"]
                log.info("Posted — reassessed high %.1f°F (valid %s)",
                          data["reassessed"], data["valid_t"].isoformat())
                if data["stale_upstream"] and wait_for_fresh:
                    log.warning("posted after %d min wait with previous-hour data for: %s",
                                UPSTREAM_SYNC_WAIT.total_seconds() // 60,
                                ", ".join(data["stale_upstream"]))
                # Logging hits Kalshi + disk; a failure here must not undo or
                # repeat the post, and it must not block the event loop.
                try:
                    await asyncio.to_thread(_log_once, data)
                except Exception as exc:
                    log.warning("logging nowcast failed: %s", exc)
                return
            if stale:
                log.info("METAR still %s (no newer ob yet) — retrying in 60s",
                          data["valid_t"].isoformat())
            else:
                log.info("waiting for this hour's ob from %s — retrying in 60s",
                          ", ".join(data["stale_upstream"]))
            last_exc = None
        except Exception as exc:
            last_exc = exc
            log.warning("Nowcast attempt %d failed: %s", attempt, exc)

        if deadline is not None:
            if datetime.now(timezone.utc) >= deadline:
                await channel.send(
                    f"⚠️ No fresh METAR after {int(FRESH_RETRY_DEADLINE.total_seconds() // 60)} "
                    f"min of retrying: `{last_exc or 'still on previous obs'}`"
                )
                return
            await asyncio.sleep(FRESH_RETRY_INTERVAL.total_seconds())
        else:
            if attempt >= 3:
                await channel.send(f"⚠️ Nowcaster error after 3 attempts: `{last_exc}`")
                return
            await asyncio.sleep(120 * attempt)


@bot.event
async def on_ready() -> None:
    log.info("✅ Logged in as %s (ID %s)", bot.user, bot.user.id)
    await post_nowcast_to_channel()
    if not nowcast_loop.is_running():
        nowcast_loop.start()
    if not scorecard_loop.is_running():
        scorecard_loop.start()
    await catch_up_scorecard()


@tasks.loop(hours=1)
async def nowcast_loop() -> None:
    await post_nowcast_to_channel(wait_for_fresh=True)


@nowcast_loop.before_loop
async def before_nowcast_loop() -> None:
    """Align to :55 UTC each hour — aviationweather.gov has the :51 METAR
    within ~2 min, so :55 gives a small buffer instead of IEM's old ~14 min
    ingest lag."""
    await bot.wait_until_ready()
    now = datetime.now(timezone.utc)
    next_run = now.replace(minute=55, second=0, microsecond=0)
    if next_run <= now:
        next_run += timedelta(hours=1)
    wait = (next_run - now).total_seconds()
    log.info("Hourly loop aligned — first tick at %s (%d min)",
             next_run.astimezone(NY_TZ).strftime("%H:%M %Z"), wait // 60)
    await asyncio.sleep(wait)


# ── End-of-day scorecard ───────────────────────────────────────────────────
# Posted next morning (not at midnight): the last few t+3h/t+6h targets of a
# day spill past midnight, and the official CLI high often finalizes overnight,
# so an early-morning run is the first moment the day is fully settled.
SCORE_POST_TIME = dtime(hour=6, minute=30, tzinfo=NY_TZ)

# Which day's scorecard last went out. Restarts cluster around 06:30 ET (likely
# unattended-upgrades), and a restart straddling 06:30:00 silently skipped that
# morning's scorecard. On startup the bot posts any scorecard it missed.
STATE_PATH = paths.BOT_STATE


def _read_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text())
    except (OSError, ValueError):
        return {}


def _record_scorecard(target_date) -> None:
    try:
        state = _read_state()
        state["last_scorecard_date"] = target_date.isoformat()
        STATE_PATH.write_text(json.dumps(state, indent=2))
    except OSError as exc:
        log.warning("could not write %s: %s", STATE_PATH.name, exc)


async def catch_up_scorecard() -> None:
    """Post yesterday's scorecard if 06:30 ET has passed and it never went out."""
    now = datetime.now(NY_TZ)
    if now.time() < dtime(SCORE_POST_TIME.hour, SCORE_POST_TIME.minute):
        return  # the scheduled loop will handle today's
    yesterday = now.date() - timedelta(days=1)
    last = _read_state().get("last_scorecard_date")
    if last is None:
        # First run with state tracking: assume this morning's already went out
        # rather than double-posting on deploy.
        _record_scorecard(yesterday)
        return
    if last >= yesterday.isoformat():
        return
    log.info("scorecard for %s was missed (last posted %s) — posting now", yesterday, last)
    await post_daily_scorecard()


def _compute_scorecard(target_date) -> dict:
    """Blocking: fetch settled ground truth and score one NY-local day. Runs in
    a worker thread so the multi-request fetch never blocks the heartbeat."""
    preds = scorer.load_predictions(LOG_PATH)
    preds = preds[preds["local_date"] == target_date]
    if preds.empty:
        return {"target_date": target_date, "empty": True}

    lo = preds["valid_utc"].min().to_pydatetime() - timedelta(hours=1)
    hi = preds["valid_utc"].max().to_pydatetime() + timedelta(hours=7)
    obs = scorer.fetch_hourly_obs(lo, hi)
    cli = scorer.fetch_cli(lo, hi)
    try:
        dsm = scorer.fetch_dsm(lo, hi)
    except Exception as exc:
        log.warning("DSM fetch failed for scorecard: %s", exc)
        dsm = pd.DataFrame()

    daily = scorer.build_daily_high(obs, cli, dsm)
    drow = daily[daily["local_date"] == target_date]
    return {
        "target_date": target_date, "empty": False, "n_preds": len(preds),
        "daily_row": drow.iloc[0].to_dict() if not drow.empty else None,
        "dh": scorer.score_daily_high(preds, daily),
        "s3": scorer.score_horizon(preds, obs, 3, "pred_t3h"),
        "s6": scorer.score_horizon(preds, obs, 6, "pred_t6h"),
        # Kept for the #daily-performance chart so it needs no second fetch.
        "preds": preds, "obs": obs,
    }


def _fmt_clock(dt) -> str:
    if dt is None:
        return "?"
    h = dt.hour % 12 or 12
    return f"{h}:{dt.minute:02d} {'PM' if dt.hour >= 12 else 'AM'}"


def build_scorecard_embed(data: dict) -> discord.Embed:
    d = data["target_date"]
    row, dh, s3, s6 = data["daily_row"], data["dh"], data["s3"], data["s6"]

    if row is not None and pd.notna(row.get("actual_high")):
        desc = (f"Actual high **{row['actual_high']:.0f}°F** "
                f"({row.get('high_source') or '?'}, {_fmt_clock(row.get('high_time'))})")
        color = _temp_color(float(row["actual_high"]))
    else:
        desc, color = "Actual high unavailable.", 0x2A9D8F

    embed = discord.Embed(
        title=f"📊 KNYC Scorecard — {d:%B} {d.day}, {d.year}",
        description=desc, color=color,
        timestamp=datetime.now(timezone.utc),
    )

    if dh.get("n_eligible", 0) > 0 and "per_day" in dh:
        pr = dh["per_day"].iloc[0]
        plural = "s" if dh["n_eligible"] != 1 else ""
        embed.add_field(
            name="🌡️ Daily High Model",
            # Labelled "±3°F skill", not bare "skill": it is a distance score
            # (1.0 at 0°F decaying to 0 at 3°F), blind to where the Kalshi
            # bracket boundaries fall. A correct contrarian bracket call can
            # score mediocre here — see market_scorer.py for the money view.
            value=(f"MAE **{dh['mae']:.1f}°F** · within ±1°F: {dh['within_1']:.0f}% · "
                   f"±3°F skill {dh['skill_pct']:.0f}/100\n"
                   f"Earliest call {pr['earliest_lead_h']:.1f}h out, "
                   f"off {pr['earliest_err']:.1f}°F\n"
                   f"*(scored on {dh['n_eligible']} pre-high forecast{plural})*"),
            inline=False,
        )
    else:
        embed.add_field(
            name="🌡️ Daily High Model",
            value=(f"*No pre-high forecasts to score ({dh.get('n_predictions', 0)} logged, "
                   f"all issued after the high).*"),
            inline=False,
        )

    def horizon_value(s: dict) -> str:
        if s.get("n_scored", 0) == 0:
            return "*no settled targets*"
        return (f"**{s['total_points']} / {s['total_available']}** within ±1°F "
                f"({s['hit_rate']:.0f}%)\nMAE {s['mae']:.1f}°F")

    embed.add_field(name="⏱️ t+3h", value=horizon_value(s3), inline=True)
    embed.add_field(name="⏱️ t+6h", value=horizon_value(s6), inline=True)
    embed.set_footer(text="Ground truth: IEM ASOS · NWS CLI/DSM")
    return embed


async def post_daily_scorecard() -> None:
    guild = bot.get_guild(GUILD_ID)
    if guild is None:
        log.error("Guild %s not found", GUILD_ID)
        return
    channel = discord.utils.get(guild.text_channels, name=SCORE_CHANNEL_NAME)
    if channel is None:
        log.error("No #%s channel in %s", SCORE_CHANNEL_NAME, guild.name)
        return

    target_date = datetime.now(NY_TZ).date() - timedelta(days=1)

    # Settle the prediction tape. 6:30 AM is the first moment yesterday's CLI
    # daily high is final, which is also what Kalshi settles on — so this is the
    # right hour to stamp actual_high onto every row the bot wrote yesterday.
    try:
        n = await asyncio.to_thread(tape.backfill, verbose=False)
        if n:
            log.info("prediction tape: settled %d rows", n)
    except Exception as exc:
        log.warning("prediction tape backfill failed: %s", exc)

    try:
        data = await asyncio.to_thread(_compute_scorecard, target_date)
    except Exception as exc:
        log.warning("Scorecard compute failed for %s: %s", target_date, exc)
        await channel.send(f"⚠️ Scorecard for {target_date} failed: `{exc}`")
        return

    if data.get("empty"):
        await channel.send(
            f"📊 No predictions were logged for {target_date} — bot may have been offline."
        )
        _record_scorecard(target_date)
        return
    await channel.send(embed=build_scorecard_embed(data))
    log.info("Posted scorecard for %s", target_date)
    _record_scorecard(target_date)

    await post_daily_performance(guild, target_date, data)


async def post_daily_performance(guild, target_date, data: dict) -> None:
    """Post the plain-language performance chart to #daily-performance.

    Best-effort and self-contained: a rendering failure must not affect the
    scorecard that has already gone out to #score.
    """
    channel = discord.utils.get(guild.text_channels, name=DAILY_PERF_CHANNEL_NAME)
    if channel is None:
        log.error("No #%s channel in %s — skipping performance chart",
                  DAILY_PERF_CHANNEL_NAME, guild.name)
        return

    drow = data.get("daily_row") or {}
    actual_high = drow.get("actual_high")
    try:
        png = await asyncio.to_thread(
            daily_chart.render, target_date, data["preds"], data["obs"], actual_high,
        )
        await channel.send(file=discord.File(png, filename="daily_performance.png"))
        log.info("Posted performance chart for %s", target_date)
    except Exception as exc:
        log.warning("Performance chart failed for %s: %s", target_date, exc)
        await channel.send(f"⚠️ Performance chart for {target_date} failed: `{exc}`")


@tasks.loop(time=SCORE_POST_TIME)
async def scorecard_loop() -> None:
    await post_daily_scorecard()


@scorecard_loop.before_loop
async def before_scorecard_loop() -> None:
    await bot.wait_until_ready()
    log.info("Scorecard loop armed — daily at %02d:%02d ET to #%s",
             SCORE_POST_TIME.hour, SCORE_POST_TIME.minute, SCORE_CHANNEL_NAME)


if __name__ == "__main__":
    # Hosts deployed before 2026-11-16 keep runtime files in the repo root.
    # Move them into logs/ here (not at import, so tests and tools never touch
    # a live host's files), then re-read the last logged hour from the new spot.
    _moved = paths.migrate_legacy_runtime_files()
    if _moved:
        log.info("Moved runtime files into logs/: %s", ", ".join(_moved))
        last_logged_valid = last_posted_valid = _last_logged_valid()
    bot.run(DISCORD_TOKEN)
