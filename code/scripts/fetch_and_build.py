#!/usr/bin/env python
"""Download + co-register the MDI/HMI pairs month by month (disk-friendly, resumable).

Equivalent to scripts/01_fetch_data.py followed by scripts/02_build_pairs.py, but each
month is exported from JSOC, co-registered, written to <out>, and its raw FITS files
are deleted before the next month starts.  The raw HMI data of the full overlap are
~75 GB; this script needs only ~8 GB of temporary space.  Re-running it skips months
that are already finished (listed in <out>/months_done.txt), so an interrupted Colab
session can simply be restarted.

    JSOC_EMAIL=you@uni.edu python scripts/fetch_and_build.py --out data/pairs --tmp /content/raw_tmp
"""
import argparse
import csv
import os
import shutil
import time
from pathlib import Path

import numpy as np

import _path  # noqa: F401
from cmrbhdca.coregister import file_table, resample, stamp

FIELDS = ["sample_id", "t_obs", "lr_path", "hr_path", "cx_hr", "cy_hr", "rsun_hr"]


def query(client, rs, keys):
    try:
        return client.query(rs, key=keys)
    except Exception:  # some keywords may not exist in a series
        return client.query(rs, key="T_REC")


def export(client, rs, dest, email, tries=3):
    for k in range(tries):
        try:
            req = client.export(rs, method="url", protocol="fits", email=email)
            req.wait(sleep=10)
            req.download(str(dest))
            return
        except Exception as e:  # JSOC is occasionally busy
            print(f"  export failed ({e}); retry {k + 1}/{tries} in 60 s", flush=True)
            time.sleep(60)
    raise RuntimeError(f"export failed: {rs}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/pairs")
    ap.add_argument("--tmp", default="data/raw_tmp")
    ap.add_argument("--start", default="2010.05.01_00:00:00_TAI")
    ap.add_argument("--end", default="2011.04.11_23:59:59_TAI")
    ap.add_argument("--mdi-series", default="mdi.fd_M_96m_lev182")
    ap.add_argument("--hmi-series", default="hmi.M_720s")
    ap.add_argument("--cadence", default="96m")
    ap.add_argument("--lr-size", type=int, default=128)
    ap.add_argument("--hr-size", type=int, default=512)
    ap.add_argument("--rsun-frac", type=float, default=0.90)
    ap.add_argument("--max-missing", type=float, default=0.01)
    ap.add_argument("--max-months", type=int, default=None, help="process at most N months (testing)")
    a = ap.parse_args()

    import drms

    email = os.environ.get("JSOC_EMAIL")
    if not email:
        raise SystemExit("Set JSOC_EMAIL to an address registered at http://jsoc.stanford.edu/ajax/register_email.html")
    client = drms.Client(email=email)
    out, tmp = Path(a.out), Path(a.tmp)
    (out / "lr").mkdir(parents=True, exist_ok=True)
    (out / "hr").mkdir(parents=True, exist_ok=True)
    done_file = out / "months_done.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    index = out / "index.csv"
    if not index.exists():
        with open(index, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    rng = f"[{a.start}-{a.end}@{a.cadence}]"
    mdi = query(client, a.mdi_series + rng, "T_REC, QUALITY, DATAVALS")
    hmi = query(client, a.hmi_series + rng, "T_REC, QUALITY")
    if "QUALITY" in hmi:
        hmi = hmi[hmi.QUALITY == 0]
    if "DATAVALS" in mdi:
        mdi = mdi[mdi.DATAVALS > 0]
    common = sorted(set(mdi.T_REC) & set(hmi.T_REC))
    months = sorted({t[:7] for t in common})
    print(f"MDI {len(mdi)}  HMI(QUALITY=0) {len(hmi)}  matched slots {len(common)}  months {len(months)}", flush=True)
    with open(out / "matched_records.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_rec"])
        w.writerows([[t] for t in common])

    n_months = 0
    for m in months:
        if m in done:
            continue
        if a.max_months is not None and n_months >= a.max_months:
            break
        ts = [t for t in common if t.startswith(m)]
        print(f"== {m}: {len(ts)} slots", flush=True)
        shutil.rmtree(tmp, ignore_errors=True)
        (tmp / "mdi").mkdir(parents=True)
        (tmp / "hmi").mkdir(parents=True)
        export(client, f"{a.mdi_series}[{ts[0]}-{ts[-1]}@{a.cadence}]{{data}}", tmp / "mdi", email)
        export(client, f"{a.hmi_series}[{ts[0]}-{ts[-1]}@{a.cadence}]{{magnetogram}}", tmp / "hmi", email)
        tab_m, tab_h = file_table(tmp / "mdi"), file_table(tmp / "hmi")
        rows, bad = [], 0
        for t in ts:
            fm, fh = tab_m.get(stamp(t)), tab_h.get(stamp(t))
            if not fm or not fh:
                bad += 1
                continue
            try:
                lr, _, ok1 = resample(fm, a.lr_size, a.rsun_frac, a.max_missing)
                hr, (cx, cy, R), ok2 = resample(fh, a.hr_size, a.rsun_frac, a.max_missing)
            except Exception as e:
                print(f"  skip {t}: {e}")
                bad += 1
                continue
            if not (ok1 and ok2):
                bad += 1
                continue
            sid = stamp(t)
            np.save(out / "lr" / f"{sid}.npy", lr)
            np.save(out / "hr" / f"{sid}.npy", hr)
            iso = f"{t[0:4]}-{t[5:7]}-{t[8:10]}T{t[11:19]}"
            rows.append(dict(sample_id=sid, t_obs=iso, lr_path=f"lr/{sid}.npy", hr_path=f"hr/{sid}.npy",
                             cx_hr=cx, cy_hr=cy, rsun_hr=R))
        with open(index, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerows(rows)
        with open(done_file, "a") as f:
            f.write(m + "\n")
        shutil.rmtree(tmp, ignore_errors=True)
        n_months += 1
        print(f"   pairs kept {len(rows)}  discarded {bad}", flush=True)
    with open(index) as f:
        n = sum(1 for _ in f) - 1
    print(f"total pairs in {index}: {n}")


if __name__ == "__main__":
    main()
