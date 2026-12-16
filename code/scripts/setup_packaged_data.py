#!/usr/bin/env python
"""Arrange the packaged dataset (../Dataset) in the layout read by cmrbhdca/data.py.

    python scripts/setup_packaged_data.py

Writes data/patches + data/splits_patches (PNG -> float16 .npy, grey level / 255) and
data/fulldisc + data/splits_fulldisc (links to the packaged gauss .npy files).
"""
import csv
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
PKG = CODE.parent / "Dataset"
OUT = CODE / "data"


def patches():
    src, out, spl = PKG / "A_patch_dataset", OUT / "patches", OUT / "splits_patches"
    for r in ("lr", "hr"):
        (out / r).mkdir(parents=True, exist_ok=True)
    spl.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in csv.DictReader(open(src / "index.csv")):
        sid = m["sample_id"]
        for r in ("lr", "hr"):
            dst = out / r / f"{sid}.npy"
            if not dst.exists():
                g = np.asarray(Image.open(src / m["subset"] / r / f"{sid}.png"), dtype=np.float32)
                np.save(dst, (g / 255.0).astype(np.float16))
        rows.append(dict(sample_id=sid, t_obs="", lr_path=f"lr/{sid}.npy", hr_path=f"hr/{sid}.npy",
                         cx_hr="", cy_hr="", rsun_hr="", obs_id=m["observation_id"], variant=m["variant"]))
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "preproc.json").write_text(json.dumps({"input_units": "normalized", "has_times": False, "full_disc": False}))
    shutil.copy(src / "split_random.json", spl / "random.json")
    print(f"patches: {len(rows)} pairs")


def fulldisc():
    src, out, spl = PKG / "B_fulldisc_dataset", OUT / "fulldisc", OUT / "splits_fulldisc"
    n = 0
    for r in ("lr", "hr"):
        (out / r).mkdir(parents=True, exist_ok=True)
        for p in sorted((src / "random_split").glob(f"*/{r}/*.npy")):
            dst = out / r / p.name
            if not dst.exists():
                try:
                    dst.symlink_to(p)
                except OSError:  # no symlink permission (Windows)
                    shutil.copy(p, dst)
            n += r == "lr"
    for f in ("index.csv", "preproc.json"):
        shutil.copy(src / f, out / f)
    shutil.copytree(src / "splits", spl, dirs_exist_ok=True)
    print(f"full disc: {n} pairs")


if __name__ == "__main__":
    patches()
    fulldisc()
