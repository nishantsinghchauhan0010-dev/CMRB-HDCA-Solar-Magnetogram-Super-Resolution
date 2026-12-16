#!/usr/bin/env python
"""Download + co-register full-disc MDI/HMI pairs directly from JSOC, without an account.

Unlike fetch_and_build.py (JSOC export, needs a registered e-mail), this script lists the
records with an anonymous DRMS query and downloads the stored segment files directly over
HTTP (http://jsoc.stanford.edu/SUM...).  Those files contain only the pixels, so the WCS and
observer keywords are taken from the same DRMS query and attached to each map.

    python scripts/fetch_jsoc_direct.py --out data/fulldisc --cadence-min 480

Series: mdi.fd_M_96m_lev182 (data) and hmi.M_720s (magnetogram), the series of Sec. 4.1.
Records are taken every --cadence-min minutes (a multiple of 96 min, so every slot is a
shared T_REC of both series: the two observations are simultaneous). Kept: MDI DATAVALS > 0
and HMI QUALITY == 0.  Each pair is co-registered with cmrbhdca.coregister.resample
(Sun-centred, solar north up, R_sun = 0.9 of the half-width, 128 px MDI / 512 px HMI; pairs
with > 1 % missing on-disc pixels are discarded) and the raw files are deleted.

Outputs (layout of cmrbhdca/data.py; Gauss, float32, NaN off disc):
    <out>/lr/<YYYYMMDD_HHMMSS>.npy, <out>/hr/<...>.npy, <out>/index.csv, <out>/preproc.json,
    <out>/matched_records.csv (all selected T_REC and the outcome of each)
Re-running skips pairs that are already written.
"""
import argparse
import csv
import json
import threading
import time
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from cmrbhdca.coregister import resample, stamp

warnings.filterwarnings("ignore")
JSOC = "http://jsoc.stanford.edu"
FIELDS = ["sample_id", "t_obs", "lr_path", "hr_path", "cx_hr", "cy_hr", "rsun_hr"]
WCS_KEYS = ["T_REC", "T_OBS", "DATE__OBS", "CTYPE1", "CTYPE2", "CUNIT1", "CUNIT2", "CRPIX1", "CRPIX2",
            "CRVAL1", "CRVAL2", "CDELT1", "CDELT2", "CROTA2", "RSUN_OBS", "DSUN_OBS", "CRLN_OBS", "CRLT_OBS",
            "TELESCOP"]
SERIES = {"mdi": ("mdi.fd_M_96m_lev182", "data", ["DATAVALS", "R_SUN"]),
          "hmi": ("hmi.M_720s", "magnetogram", ["QUALITY", "INSTRUME"])}


def months(start, end):
    d = datetime(start.year, start.month, 1)
    while d <= end:
        nxt = datetime(d.year + (d.month == 12), d.month % 12 + 1, 1)
        yield max(d, start), min(nxt - timedelta(seconds=1), end)
        d = nxt


def jtime(t):
    return t.strftime("%Y.%m.%d_%H:%M:%S_TAI")


def query(client, which, t0, t1, cadence_min):
    series, seg, extra = SERIES[which]
    ds = f"{series}[{jtime(t0)}-{jtime(t1)}@{cadence_min}m]"
    for k in range(4):
        try:
            keys, segs = client.query(ds, key=",".join(WCS_KEYS + extra), seg=seg)
            keys[seg] = segs[seg].values
            return keys
        except Exception as e:
            print(f"  query retry {k + 1}: {repr(e)[:120]}", flush=True)
            time.sleep(20)
    raise RuntimeError(f"query failed: {ds}")


def download(url, dest, tries=4):
    for k in range(tries):
        try:
            urllib.request.urlretrieve(url, dest)
            return
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(10 * (k + 1))


def make_map(path, row, instrument):
    import sunpy.map
    from astropy.io import fits

    with fits.open(path) as h:
        hdu = next(x for x in h if x.data is not None)
        data = hdu.data.astype(np.float32)
    hdr = {k: row[k] for k in WCS_KEYS if k in row and k not in ("T_REC", "T_OBS", "DATE__OBS")}
    hdr = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v)) for k, v in hdr.items()}
    hdr["DATE-OBS"] = str(row["DATE__OBS"]).rstrip("Z")
    hdr["INSTRUME"] = instrument
    hdr["NAXIS"], hdr["NAXIS1"], hdr["NAXIS2"] = 2, data.shape[1], data.shape[0]
    hdr["BUNIT"] = "Gauss"
    return sunpy.map.Map(data, hdr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fulldisc")
    ap.add_argument("--start", default="2010-05-01")
    ap.add_argument("--end", default="2011-04-11T23:59:59")
    ap.add_argument("--cadence-min", type=int, default=480, help="multiple of 96 (480 = 3 pairs per day)")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--max-missing", type=float, default=0.01)
    ap.add_argument("--min-corr", type=float, default=0.8, help="QC: minimum MDI/HMI correlation on the disc")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs (testing)")
    a = ap.parse_args()
    assert a.cadence_min % 96 == 0, "cadence must be a multiple of 96 min (shared MDI/HMI T_REC slots)"
    import drms

    client = drms.Client()
    out = Path(a.out)
    for d in ("lr", "hr", "_raw"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "preproc.json").write_text(json.dumps(
        {"input_units": "gauss", "has_times": True, "full_disc": True, "cadence_min": a.cadence_min,
         "source": "JSOC direct: mdi.fd_M_96m_lev182 (data) + hmi.M_720s (magnetogram), shared T_REC"}, indent=1))

    # ---- list both series month by month and match simultaneous records
    t0, t1 = datetime.fromisoformat(a.start), datetime.fromisoformat(a.end)
    pairs = []
    for m0, m1 in months(t0, t1):
        km, kh = query(client, "mdi", m0, m1, a.cadence_min), query(client, "hmi", m0, m1, a.cadence_min)
        km = km[km["DATAVALS"] > 0]
        kh = kh[kh["QUALITY"] == 0]
        hm = {r["T_REC"]: r for _, r in kh.iterrows()}
        n0 = len(pairs)
        pairs += [(r, hm[r["T_REC"]]) for _, r in km.iterrows() if r["T_REC"] in hm]
        print(f"{m0:%Y-%m}: MDI {len(km)}  HMI(QUALITY=0) {len(kh)}  simultaneous pairs {len(pairs) - n0}", flush=True)
    uniq = {}  # a record on a month boundary is returned by both monthly queries: keep it once
    for p in pairs:
        uniq.setdefault(p[0]["T_REC"], p)
    pairs = list(uniq.values())
    if a.limit:
        pairs = pairs[: a.limit]
    print(f"pairs to process: {len(pairs)}", flush=True)

    index = out / "index.csv"
    have = set()
    if index.exists():
        with open(index) as f:
            have = {r["sample_id"] for r in csv.DictReader(f)}
    else:
        with open(index, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    lock = threading.Lock()
    log = {}

    def work(p):
        rm, rh = p
        st = stamp(rm["T_REC"])
        if st in have:
            return st, "exists"
        fm, fh = out / "_raw" / f"{st}_mdi.fits", out / "_raw" / f"{st}_hmi.fits"
        try:
            download(JSOC + rm["data"], fm)
            download(JSOC + rh["magnetogram"], fh)
            lr, _, ok1 = resample(make_map(fm, rm, "MDI"), 128, 0.90, a.max_missing)
            hr, (cx, cy, R), ok2 = resample(make_map(fh, rh, "HMI"), 512, 0.90, a.max_missing)
        except Exception as e:
            return st, f"error: {repr(e)[:120]}"
        finally:
            fm.unlink(missing_ok=True)
            fh.unlink(missing_ok=True)
        if not (ok1 and ok2):
            return st, "discarded (>1% missing on disc)"
        # quality control: MDI vs 4x-binned HMI must be well correlated on the disc (rejects corrupted frames)
        h4 = np.nan_to_num(hr).reshape(128, 4, 128, 4).mean((1, 3))
        m = np.isfinite(lr) & (np.abs(h4) > 0)
        cc = float(np.corrcoef(lr[m], h4[m])[0, 1]) if m.sum() > 100 else 0.0
        if not cc >= a.min_corr:
            return st, f"discarded (MDI/HMI correlation {cc:.2f} < {a.min_corr})"
        np.save(out / "lr" / f"{st}.npy", lr)
        np.save(out / "hr" / f"{st}.npy", hr)
        t = rm["T_REC"]
        iso = f"{t[0:4]}-{t[5:7]}-{t[8:10]}T{t[11:19]}"
        with lock:
            with open(index, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(
                    dict(sample_id=st, t_obs=iso, lr_path=f"lr/{st}.npy", hr_path=f"hr/{st}.npy",
                         cx_hr=cx, cy_hr=cy, rsun_hr=R))
        return st, "ok"

    tstart, n_done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(work, p) for p in pairs]
        for f in as_completed(futs):
            st, status = f.result()
            log[st] = status
            n_done += 1
            if n_done % 25 == 0 or n_done == len(pairs):
                el = time.time() - tstart
                ok = sum(v in ("ok", "exists") for v in log.values())
                print(f"  {n_done}/{len(pairs)} processed, {ok} pairs written, "
                      f"{el / 60:.1f} min elapsed, ~{el / n_done * (len(pairs) - n_done) / 60:.0f} min left", flush=True)
            if status.startswith("error"):
                print(f"  {st}: {status}", flush=True)
    with open(out / "matched_records.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_rec_stamp", "status"])
        w.writerows(sorted(log.items()))
    n = sum(1 for _ in open(index)) - 1
    print(f"done: {n} co-registered pairs in {out}")


if __name__ == "__main__":
    main()
