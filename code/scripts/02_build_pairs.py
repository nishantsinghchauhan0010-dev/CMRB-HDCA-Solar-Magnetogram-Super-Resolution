#!/usr/bin/env python
"""Co-register MDI/HMI magnetogram pairs onto common Sun-centred grids.

For every matched T_REC the two full-disc maps are resampled (with the WCS of each
FITS header, via sunpy/astropy) onto a helioprojective grid that is
    * centred on the disc centre,
    * rotated so that solar north is up (removes CROTA2 / P-angle differences),
    * scaled so that the solar radius spans a fixed number of pixels
      (R_pix = rsun_frac * N / 2, default rsun_frac = 0.90),
with N = 128 for MDI (LR) and N = 512 for HMI (HR).  Each instrument is scaled by
its *own* RSUN_OBS, which removes the ~1 % difference in apparent solar radius
between SOHO (L1) and SDO (geosynchronous).  Before sampling, the native image is
low-pass filtered with a Gaussian of sigma = (f - 1)/2 native pixels, where f is the
down-sampling factor, to avoid aliasing; sampling is bilinear.  The time difference
between the paired records is zero (shared T_REC slot), so no differential rotation
correction is applied.  Off-disc pixels (r > 1) are set to NaN.

Quality control: pairs are discarded if more than 1 % of the on-disc pixels of either
map are missing (NaN) after resampling.

Outputs  <out>/lr/<id>.npy, <out>/hr/<id>.npy (float32 Gauss) and <out>/index.csv with the
exact disc geometry (cx_hr, cy_hr, rsun_hr) used by the position-dependent evaluation.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from cmrbhdca.coregister import file_table, resample, stamp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/pairs")
    ap.add_argument("--lr-size", type=int, default=128)
    ap.add_argument("--hr-size", type=int, default=512)
    ap.add_argument("--rsun-frac", type=float, default=0.90)
    ap.add_argument("--max-missing", type=float, default=0.01)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    (out / "lr").mkdir(parents=True, exist_ok=True)
    (out / "hr").mkdir(parents=True, exist_ok=True)
    with open(raw / "matched_records.csv") as f:
        t_recs = [r["t_rec"] for r in csv.DictReader(f)]
    tab_m, tab_h = file_table(raw / "mdi"), file_table(raw / "hmi")
    rows, n_bad = [], 0
    for t in t_recs:
        fm, fh = tab_m.get(stamp(t)), tab_h.get(stamp(t))
        if not fm or not fh:
            n_bad += 1
            continue
        lr, _, ok1 = resample(fm, a.lr_size, a.rsun_frac, a.max_missing)
        hr, (cx, cy, R), ok2 = resample(fh, a.hr_size, a.rsun_frac, a.max_missing)
        if not (ok1 and ok2):
            n_bad += 1
            continue
        sid = stamp(t)
        np.save(out / "lr" / f"{sid}.npy", lr)
        np.save(out / "hr" / f"{sid}.npy", hr)
        iso = f"{t[0:4]}-{t[5:7]}-{t[8:10]}T{t[11:19]}"
        rows.append(dict(sample_id=sid, t_obs=iso, lr_path=f"lr/{sid}.npy", hr_path=f"hr/{sid}.npy",
                         cx_hr=cx, cy_hr=cy, rsun_hr=R))
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"pairs written: {len(rows)}   discarded: {n_bad}")


if __name__ == "__main__":
    main()
