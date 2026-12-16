#!/usr/bin/env python
"""Create the data splits.

random.json        75/15/10 random split by image (original protocol of the manuscript;
                   fixed seed).  Used for the main comparison.
temporal_k<j>.json Blocked temporal cross-validation over the MDI/HMI overlap: the
                   time-ordered pairs are cut into K contiguous blocks.  For fold j,
                   block j is the TEST period, the preceding block (cyclically) is the
                   VALIDATION period and all remaining blocks are TRAINING data.  Every
                   training sample closer than --gap-days to a validation/test sample is
                   removed (buffer), so that no active region is seen on the disc in the
                   same passage in both training and evaluation data (a disc passage
                   lasts ~13.5 days).
"""
import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs")
    ap.add_argument("--out", default="data/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.75, 0.15, 0.10))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--gap-days", type=float, default=14.0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(Path(a.pairs) / "index.csv") as f:
        rows = list(csv.DictReader(f))
    ids = [r["sample_id"] for r in rows]
    has_times = all(r.get("t_obs") for r in rows)
    times = {r["sample_id"]: datetime.fromisoformat(r["t_obs"]) for r in rows} if has_times else {}

    # ---- random split (original protocol)
    rng = np.random.default_rng(a.seed)
    perm = list(rng.permutation(ids))
    n = len(perm)
    n_tr, n_va = int(round(a.ratios[0] * n)), int(round(a.ratios[1] * n))
    split = {"train": sorted(perm[:n_tr]), "val": sorted(perm[n_tr:n_tr + n_va]), "test": sorted(perm[n_tr + n_va:])}
    split["meta"] = {"kind": "random", "seed": a.seed, "ratios": list(a.ratios)}
    (out / "random.json").write_text(json.dumps(split, indent=1))
    print("random:", {k: len(v) for k, v in split.items() if k != "meta"})

    # ---- blocked temporal folds
    if not has_times:
        print("WARNING: some pairs have no observation time -> temporal folds NOT created (they need observation times).")
        return
    order = sorted(ids, key=lambda i: times[i])
    blocks = np.array_split(np.array(order), a.k)
    gap = timedelta(days=a.gap_days)
    for j in range(a.k):
        test = list(blocks[j])
        val = list(blocks[(j - 1) % a.k])
        held = test + val
        held_t = np.array(sorted(times[i].timestamp() for i in held))
        train = []
        for b, blk in enumerate(blocks):
            if b in (j, (j - 1) % a.k):
                continue
            for i in blk:
                ti = times[i].timestamp()
                k = np.searchsorted(held_t, ti)
                near = min(abs(ti - held_t[max(k - 1, 0)]), abs(ti - held_t[min(k, len(held_t) - 1)]))
                if near >= gap.total_seconds():
                    train.append(i)
        rng_ = lambda L: [min(times[i] for i in L).isoformat(), max(times[i] for i in L).isoformat()]
        sp = {"train": sorted(train), "val": sorted(val), "test": sorted(test),
              "meta": {"kind": "temporal", "fold": j, "k": a.k, "gap_days": a.gap_days,
                       "test_range": rng_(test), "val_range": rng_(val),
                       "n_removed_by_gap": int(sum(len(b) for b in blocks) - len(held) - len(train))}}
        (out / f"temporal_k{j}.json").write_text(json.dumps(sp, indent=1))
        print(f"temporal fold {j}:", {k: len(v) for k, v in sp.items() if k != "meta"}, sp["meta"]["test_range"])


if __name__ == "__main__":
    main()
