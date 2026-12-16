#!/usr/bin/env python
"""Build a leakage-free dataset from the ORIGINAL submission's JPG patch folders.

The original data come as

    <src>/{training,validation,testing}/{low_res,high_res}/<name>.jpg

with LR (MDI, 128x128) and HR (HMI, 512x512) paired by identical file name.  Every
observation <N> can appear up to three times, as  N.jpg,  flipped_N.jpg  (up-down flip)
and  inverted_N.jpg  (255 - x, i.e. polarity reversal), plus exact duplicates named
N(1).jpg.  In the original folders these copies are spread over training, validation
and testing, so validation/test images are mirrored copies of training images.

This script removes that leakage:
  1. it pairs LR/HR by file name, drops exact '(1)' duplicates and verifies that every
     flipped_/inverted_ file really is the flip/inversion of its original;
  2. it reconstructs ONE canonical (un-augmented) image pair per observation;
  3. it merges observations that are pixel-identical under different numbers
     (including identical up to flip/inversion);
  4. it splits OBSERVATIONS (not files) 75/15/10 at random with a fixed seed;
  5. training observations are written in three versions (original, flipped, inverted:
     the augmentation used in the original study); validation and test observations
     are written ONCE, un-augmented.

Outputs (the layout of cmrbhdca/data.py):
    <out>/lr/*.npy, <out>/hr/*.npy   float16 in [0, 1]   (8-bit grey level / 255)
    <out>/index.csv                  sample_id, t_obs (empty), paths, obs_id, variant
    <out>/preproc.json               input_units=normalized, has_times=false, full_disc=false
    <splits>/random.json             train / val / test sample ids (grouped by observation)

    python scripts/prepare_patch_dataset.py --src /path/to/drive-download-... --out data/pairs --splits data/splits
    python scripts/prepare_patch_dataset.py --src ... --dry-run      # report only, writes nothing
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PAT = re.compile(r"^(flipped_|inverted_)?(\d+)(\(1\))?\.jpe?g$", re.IGNORECASE)
SPLITS = ("training", "validation", "testing")
VARIANT = {None: "orig", "flipped_": "flipped", "inverted_": "inverted"}
TOL = 2.0 / 255  # mean absolute difference regarded as "identical" (JPEG re-compression noise)


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0


def to_orig(a: np.ndarray, variant: str) -> np.ndarray:
    """Undo the augmentation of a variant (both operations are their own inverse)."""
    if variant == "flipped":
        return a[::-1].copy()
    if variant == "inverted":
        return 1.0 - a
    return a


def mad(a, b):
    return float(np.abs(a - b).mean())


class UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb, key=int)] = min(ra, rb, key=int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder containing training/ validation/ testing/")
    ap.add_argument("--out", default="data/pairs")
    ap.add_argument("--splits", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.75, 0.15, 0.10))
    ap.add_argument("--no-augment", action="store_true", help="write training observations once (no flips)")
    ap.add_argument("--limit", type=int, default=None, help="use only N observations (pipeline tests)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    src = Path(a.src)
    if not all((src / s / r).is_dir() for s in SPLITS for r in ("low_res", "high_res")):
        sys.exit(f"{src} must contain {SPLITS} each with low_res/ and high_res/")

    # ------------------------------------------------------------ 1. pair files by name
    cand = defaultdict(list)  # (obs_id, variant) -> [(lr_path, hr_path, is_dup_name)]
    ignored, unpaired = [], 0
    for s in SPLITS:
        lr = {p.name: p for p in (src / s / "low_res").iterdir() if p.is_file() and not p.name.startswith(".")}
        hr = {p.name: p for p in (src / s / "high_res").iterdir() if p.is_file() and not p.name.startswith(".")}
        for n in sorted(set(lr) | set(hr)):
            m = PAT.match(n)
            if not m:
                ignored.append(f"{s}/{n}")
                continue
            if n not in lr or n not in hr:
                unpaired += 1
                continue
            cand[(m.group(2), VARIANT[m.group(1)])].append((lr[n], hr[n], bool(m.group(3))))
    print(f"paired files: {sum(len(v) for v in cand.values())}   unpaired (LR or HR missing): {unpaired}")
    if ignored:
        print(f"ignored (name does not follow the N / flipped_N / inverted_N pattern): {ignored}")

    # ------------------------------------------------------------ 2. canonical pair per observation
    ids = sorted({k[0] for k in cand}, key=int)
    if a.limit:
        ids = ids[: a.limit]
    canon, n_dup_identical, n_dup_diff, bad_variant = {}, 0, 0, []
    for k, obs in enumerate(ids):
        versions = {}
        for var in ("orig", "flipped", "inverted"):
            lst = cand.get((obs, var), [])
            if not lst:
                continue
            lst = sorted(lst, key=lambda t: t[2])  # prefer the name without '(1)'
            l0, h0 = load(lst[0][0]), load(lst[0][1])
            if l0.shape != (128, 128) or h0.shape != (512, 512):
                print(f"skip {obs}/{var}: shapes {l0.shape} {h0.shape}")
                continue
            for lp, hp, _ in lst[1:]:
                if mad(load(lp), l0) < TOL and mad(load(hp), h0) < TOL:
                    n_dup_identical += 1
                else:
                    n_dup_diff += 1
                    print(f"WARNING: duplicate files of {obs}/{var} differ: {lp} vs {lst[0][0]}")
            versions[var] = (to_orig(l0, var), to_orig(h0, var))
        if not versions:
            continue
        ref = "orig" if "orig" in versions else next(iter(versions))
        for var, (l, h) in versions.items():
            if var != ref and (mad(l, versions[ref][0]) > TOL or mad(h, versions[ref][1]) > TOL):
                bad_variant.append(f"{obs}/{var}")
        canon[obs] = versions[ref]
        if (k + 1) % 500 == 0:
            print(f"  read {k + 1}/{len(ids)} observations", flush=True)
    print(f"observations: {len(canon)}   exact '(1)' duplicates dropped: {n_dup_identical}")
    if n_dup_diff:
        print(f"WARNING: {n_dup_diff} duplicate-named files were NOT identical (first copy kept)")
    if bad_variant:
        print(f"WARNING: {len(bad_variant)} flipped_/inverted_ files are not the flip/inversion of their "
              f"original (the original is used): {bad_variant[:20]}")

    # ------------------------------------------------------------ 3. merge identical observations
    obs = list(canon)
    thumbs = {o: np.asarray(Image.fromarray((canon[o][0] * 255).astype(np.uint8)).resize((16, 16), Image.BILINEAR),
                            dtype=np.float32).ravel() / 255.0 for o in obs}
    T = np.stack([thumbs[o] for o in obs])
    T4 = {"orig": T, "flipped": np.stack([np.asarray(Image.fromarray((canon[o][0][::-1] * 255).astype(np.uint8))
                                                     .resize((16, 16), Image.BILINEAR), dtype=np.float32).ravel()
                                          / 255.0 for o in obs])}
    T4["inverted"] = 1.0 - T
    T4["flip+inv"] = 1.0 - T4["flipped"]
    uf = UF(obs)
    n_merged = 0
    for name, V in T4.items():
        for i0 in range(0, len(obs), 256):
            d = np.abs(T[i0:i0 + 256, None, :] - V[None]).mean(-1)
            for i, j in zip(*np.where(d < TOL)):
                oi, oj = obs[i0 + i], obs[j]
                if oi == oj:
                    continue
                li = canon[oi][0]
                lj = to_orig(canon[oj][0], "flipped") if name in ("flipped", "flip+inv") else canon[oj][0]
                lj = 1.0 - lj if name in ("inverted", "flip+inv") else lj
                if mad(li, lj) < TOL and uf.find(oi) != uf.find(oj):
                    uf.union(oi, oj)
                    n_merged += 1
    groups = defaultdict(list)
    for o in obs:
        groups[uf.find(o)].append(o)
    print(f"identical observations under different numbers merged: {n_merged}  -> unique observations: {len(groups)}")
    multi = [g for g in groups.values() if len(g) > 1]
    if multi:
        print(f"  examples of merged numbers: {multi[:10]}")

    # ------------------------------------------------------------ 4. split observations
    reps = sorted(groups, key=int)  # one representative (lowest number) per unique observation
    rng = np.random.default_rng(a.seed)
    perm = list(rng.permutation(reps))
    n = len(perm)
    n_tr, n_va = int(round(a.ratios[0] * n)), int(round(a.ratios[1] * n))
    part = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
    aug = ("orig",) if a.no_augment else ("orig", "flipped", "inverted")
    n_files = {k: len(v) * (len(aug) if k == "train" else 1) for k, v in part.items()}
    print(f"unique observations train/val/test: {len(part['train'])}/{len(part['val'])}/{len(part['test'])}")
    print(f"image pairs written   train/val/test: {n_files['train']}/{n_files['val']}/{n_files['test']}"
          f"  (training augmentation: {', '.join(aug)})")
    if a.dry_run:
        print("dry run: nothing written")
        return

    # ------------------------------------------------------------ 5. write
    out, spl = Path(a.out), Path(a.splits)
    (out / "lr").mkdir(parents=True, exist_ok=True)
    (out / "hr").mkdir(parents=True, exist_ok=True)
    spl.mkdir(parents=True, exist_ok=True)
    rows, split = [], {"train": [], "val": [], "test": []}
    for k, members in part.items():
        for o in sorted(members, key=int):
            l, h = canon[o]
            for var in (aug if k == "train" else ("orig",)):
                lv, hv = to_orig(l, var), to_orig(h, var)  # to_orig is its own inverse
                sid = f"o{int(o):05d}_{var}"
                np.save(out / "lr" / f"{sid}.npy", lv.astype(np.float16))
                np.save(out / "hr" / f"{sid}.npy", hv.astype(np.float16))
                rows.append(dict(sample_id=sid, t_obs="", lr_path=f"lr/{sid}.npy", hr_path=f"hr/{sid}.npy",
                                 cx_hr="", cy_hr="", rsun_hr="", obs_id=o, variant=var,
                                 merged_numbers=" ".join(sorted(groups[o], key=int))))
                split[k].append(sid)
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "preproc.json").write_text(json.dumps(
        {"input_units": "normalized", "has_times": False, "full_disc": False,
         "source": str(src), "note": "8-bit JPG patches of the original submission; grouped split by observation"},
        indent=1))
    # leakage check: no observation may appear in two subsets
    obs_of = {r["sample_id"]: r["obs_id"] for r in rows}
    sets = {k: {obs_of[s] for s in v} for k, v in split.items()}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    split["meta"] = {"kind": "random_grouped_by_observation", "seed": a.seed, "ratios": list(a.ratios),
                     "n_observations": {k: len(v) for k, v in sets.items()}, "train_augmentation": list(aug)}
    (spl / "random.json").write_text(json.dumps(split, indent=1))
    print(f"wrote {len(rows)} pairs to {out} and {spl / 'random.json'}; leakage check passed "
          "(no observation in more than one subset)")


if __name__ == "__main__":
    main()
