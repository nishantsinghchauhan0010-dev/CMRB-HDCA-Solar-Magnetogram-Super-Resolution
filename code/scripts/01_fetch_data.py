#!/usr/bin/env python
"""Download time-matched SOHO/MDI and SDO/HMI line-of-sight magnetograms from JSOC.

Series (defaults):
    MDI : mdi.fd_M_96m_lev182   (level-1.8.2 full-disc, 96-min cadence)
    HMI : hmi.M_720s            (720-s full-disc LOS magnetograms)
Both series share T_REC slots every 96 min starting at 00:00 TAI, so HMI is
requested at the MDI slots ("@96m").  Only HMI records with QUALITY == 0 and MDI
records with a data file are kept; the matched list is written to
<out>/matched_records.csv and the FITS files to <out>/mdi and <out>/hmi.

The MDI/HMI overlap with science-grade data of both instruments is
2010-05-01 .. 2011-04-11 (MDI ceased observing on 2011-04-12).

JSOC requires a registered e-mail address for exports: set JSOC_EMAIL in the environment.

Example:
    JSOC_EMAIL=you@example.org python scripts/01_fetch_data.py --out data/raw
"""
import argparse
import csv
import os
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--start", default="2010.05.01_00:00:00_TAI")
    ap.add_argument("--end", default="2011.04.11_23:59:59_TAI")
    ap.add_argument("--mdi-series", default="mdi.fd_M_96m_lev182")
    ap.add_argument("--hmi-series", default="hmi.M_720s")
    ap.add_argument("--cadence", default="96m")
    ap.add_argument("--keys-only", action="store_true", help="only write the matched record list")
    a = ap.parse_args()

    import drms

    email = os.environ.get("JSOC_EMAIL")
    client = drms.Client(email=email) if email else drms.Client()
    out = Path(a.out)
    (out / "mdi").mkdir(parents=True, exist_ok=True)
    (out / "hmi").mkdir(parents=True, exist_ok=True)

    rng = f"[{a.start}-{a.end}@{a.cadence}]"
    mdi = client.query(a.mdi_series + rng, key="T_REC, QUALITY, DATAVALS, MISSVALS")
    hmi = client.query(a.hmi_series + rng, key="T_REC, QUALITY, DATAVALS, MISSVALS")
    print(f"MDI records: {len(mdi)}   HMI records: {len(hmi)}")
    hmi = hmi[hmi.QUALITY == 0]
    mdi = mdi[mdi.DATAVALS > 0]
    common = sorted(set(mdi.T_REC) & set(hmi.T_REC))
    print(f"matched T_REC slots (HMI QUALITY==0, MDI with data): {len(common)}")
    with open(out / "matched_records.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_rec"])
        w.writerows([[t] for t in common])
    if a.keys_only:
        return
    if not email:
        raise SystemExit("Set JSOC_EMAIL (a JSOC-registered address) to export data.")
    for series, sub, seg in ((a.mdi_series, "mdi", "data"), (a.hmi_series, "hmi", "magnetogram")):
        # export in monthly chunks to keep requests small
        months = sorted({t[:7] for t in common})
        for m in months:
            ts = [t for t in common if t.startswith(m)]
            rs = f"{series}[{ts[0]}-{ts[-1]}@{a.cadence}]{{{seg}}}"
            req = client.export(rs, method="url", protocol="fits")
            req.wait()
            req.download(str(out / sub))
            print(f"{sub} {m}: {len(ts)} slots requested")


if __name__ == "__main__":
    main()
