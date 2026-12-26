"""Rerun omo_value.py with one-minute temperatures degraded to whole Celsius,
the precision Synoptic documents for high-frequency ASOS. Exploratory: added
2026-12-25, after the locked omo_value.py results were known.

    python research/pws_study/omo_wholeC.py F|naive|low

F      whole F as in the locked run (check: must reproduce it)
naive  whole C converted straight back to F
low    the lowest whole F that rounds to that C (never overstates the reading)
Writes to data/pws/omo_wholeC/<mode>/; the locked outputs are untouched.
"""
from __future__ import annotations

import shutil
import sys

import numpy as np

import omo_value as o


def degrade(f: np.ndarray, mode: str) -> np.ndarray:
    if mode == "F":
        return f
    to_c = lambda x: np.floor((x - 32) * 5 / 9 + 0.5)  # noqa: E731
    c = to_c(f)
    if mode == "naive":
        return c * 9 / 5 + 32
    out = np.floor(c * 9 / 5 + 32) - 2
    for _ in range(4):
        out = np.where(to_c(out) < c, out + 1, out)
    assert (to_c(out) == c).all() and (out <= f).all()
    return out


def main() -> None:
    mode = sys.argv[1]
    src, dst = o.PWS, o.PWS / "omo_wholeC" / mode
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("step5_test_preds.csv", "dsm.csv"):
        shutil.copy(src / f, dst / f)
    load = o.load_1min

    def patched():
        m = load()
        m["tmpf"] = degrade(m["tmpf"].to_numpy(float), mode)
        return m
    o.load_1min, o.PWS = patched, dst
    o.main()


if __name__ == "__main__":
    main()
