"""Midnight-high fix test (docs/PLAN_MIDNIGHT.md). Writes nothing in models/.

    python research/midnight_study/run.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from knyc import guidance as g, paths  # noqa: E402
from knyc.eval_guidance import day_bootstrap_diff, mae_table, reassess  # noqa: E402
from knyc.train_guidance import apply_climatology, climatology, fit, load_dataset, mae, production_manifest  # noqa: E402
from knyc.train_guidance_v2 import mask_v2  # noqa: E402

OUT = paths.DATA_DIR / "midnight"
MAX_GAP = pd.Timedelta(hours=2)


def midnight_estimate(obs: pd.DataFrame) -> pd.Series:
    """Interpolated temperature at the climate-day start, for each row whose
    valid time is after that start; NaN otherwise."""
    o = obs[["valid", "tmpf"]].dropna().sort_values("valid").drop_duplicates("valid")
    w0 = g.climate_window_start(obs["valid"])
    k = pd.DataFrame({"w0": w0.drop_duplicates()}).sort_values("w0")
    o = o.assign(valid=o["valid"].astype("datetime64[ns, UTC]"))
    k["w0"] = k["w0"].astype("datetime64[ns, UTC]")
    a = pd.merge_asof(k, o.rename(columns={"valid": "va", "tmpf": "ta"}), left_on="w0", right_on="va")
    b = pd.merge_asof(k, o.rename(columns={"valid": "vb", "tmpf": "tb"}), left_on="w0", right_on="vb",
                      direction="forward", allow_exact_matches=False)
    m = a.merge(b, on="w0")
    gap = m["vb"] - m["va"]
    est = m["ta"] + (m["tb"] - m["ta"]) * ((m["w0"] - m["va"]) / gap)
    table = pd.Series(est.where(gap <= MAX_GAP).to_numpy(), index=pd.DatetimeIndex(m["w0"]))
    out = pd.Series(w0.astype("datetime64[ns, UTC]").map(table).to_numpy(float), index=obs.index)
    return out.where(obs["valid"] > w0)


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    df["midnight_est"] = midnight_estimate(df)
    prod_cols = production_manifest()["feature_cols"]
    cols = prod_cols + g.OBS_DAY_COLS + g.GFS_COLS + g.LAV_COLS + g.NBS_COLS
    u = df.dropna(subset=prod_cols + ["target_high"]).copy()
    print(f"loaded {len(u):,} rows in {time.time()-t0:.0f}s", flush=True)

    train = u[u["split"] == "train"]
    clim = climatology(train)
    ev = apply_climatology(u[u["split"] != "train"], clim)
    base = joblib.load(paths.CANDIDATES_DIR / "guidance_v2" / "knyc_model_daily_high.pkl")
    ev["p_base"] = base.predict(ev[cols])
    va = ev[ev["split"] == "val"]
    print(f"base val MAE {mae(va.p_base, va.target_high):.4f} (v2 training recorded 1.2351)", flush=True)

    fcols = cols + ["midnight_est"]
    m = fit(apply_climatology(mask_v2(train), clim), va, fcols, "target_high")
    ev["p_feat"] = m.predict(ev[fcols])
    joblib.dump(m, OUT / "model_feature.pkl")
    print(f"feature model: iter {m.best_iteration}, val MAE {mae(ev.p_feat[va.index], va.target_high):.4f}, "
          f"{time.time()-t0:.0f}s", flush=True)

    ev = ev[ev["hours_into_climate_day"] > 0].copy()
    obs, cur, hr = ev["obs_high_so_far"], ev["tmpf"], ev["local_hour"]
    ev["re_base"] = reassess(ev["p_base"], obs, cur, hr)
    ev["re_feat"] = reassess(ev["p_feat"], obs, cur, hr)
    ev["risk"] = ev["midnight_est"] >= obs + 1.0

    def floor(c):
        return reassess(ev["p_base"], np.fmax(obs, ev["midnight_est"] - c), cur, hr)
    sel = ((ev["split"] == "val") & ev["risk"]).to_numpy()
    scores = {"off": mae(ev["re_base"][sel], ev["target_high"][sel])}
    scores |= {c: mae(floor(c)[sel], ev["target_high"][sel]) for c in np.arange(0, 4.01, 0.25)}
    best = min(scores, key=scores.get)
    print("floor c on validation:", {str(k): round(v, 3) for k, v in scores.items()}, "->", best)
    ev["re_floor"] = ev["re_base"] if best == "off" else floor(best)
    keep = ["valid", "local_date", "local_hour", "split", "tmpf", "midnight_est", "obs_high_so_far",
            "target_high", "risk", "p_base", "p_feat", "re_base", "re_floor", "re_feat"]
    ev[keep].to_csv(OUT / "eval_rows.csv", index=False)

    v = {"base": "re_base", "floor": "re_floor", "feat": "re_feat"}
    for split in ("test", "holdout"):
        s = ev[ev["split"] == split]
        for name, d in (("AT-RISK", s[s["risk"]]), ("ALL", s)):
            print(f"\n{split} {name}: {len(d):,} rows, {d.local_date.nunique()} days")
            for k, c in v.items():
                e = d[c] - d["target_high"]
                hit = (np.floor(d[c] + 0.5) == d["target_high"]).mean()
                line = f"  {k:5s} MAE {e.abs().mean():.3f} bias {e.mean():+.3f} exact {hit:.1%}"
                if k != "base" and len(d):
                    line += "  diff vs base {:+.3f} [{:+.3f}, {:+.3f}]".format(*day_bootstrap_diff(d, c, "re_base", "target_high"))
                print(line)
        if split == "test":
            print(mae_table(s[s["risk"]], v, "target_high").round(2).to_string())
    print(f"done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
