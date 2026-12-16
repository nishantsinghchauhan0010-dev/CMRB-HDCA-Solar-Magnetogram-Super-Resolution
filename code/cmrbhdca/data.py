"""Paired MDI/HMI dataset.

Dataset directory layout (produced by scripts/02_build_pairs.py):
    <root>/index.csv        one row per pair, columns:
        sample_id, t_obs (ISO, TAI), lr_path, hr_path, cx_hr, cy_hr, rsun_hr
        (geometry columns may be empty -> estimated from the HR data)
    <root>/lr/<id>.npy      MDI, co-registered, 128x128, Gauss, NaN off disc
    <root>/hr/<id>.npy      HMI, co-registered, 512x512, Gauss, NaN off disc
Splits (scripts/03_make_splits.py) are JSON files mapping split name -> list of sample_id.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import geometry
from .preprocessing import ChannelStats, PreprocConfig, build_channels, forward


def _load_array(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(np.float32)
    if path.suffix in (".fits", ".fts", ".fit"):
        from astropy.io import fits

        with fits.open(path) as h:
            hdu = h[1] if len(h) > 1 and h[1].data is not None else h[0]
            return hdu.data.astype(np.float32)
    raise ValueError(f"unsupported file type {path}")


def read_index(root) -> list[dict]:
    root = Path(root)
    with open(root / "index.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["lr_path"] = str(root / r["lr_path"])
        r["hr_path"] = str(root / r["hr_path"])
    return rows


def preproc_config(cfg: dict) -> PreprocConfig:
    """PreprocConfig from the run config, plus <data root>/preproc.json written by import_pairs.py."""
    kw = dict(cfg.get("preproc", {}))
    pj = Path(cfg["data"]["root"]) / "preproc.json"
    if pj.exists():
        kw["input_units"] = json.loads(pj.read_text()).get("input_units", "gauss")
    return PreprocConfig(**kw)


def dataset_meta(root) -> dict:
    """<data root>/preproc.json (written by import_pairs.py / prepare_patch_dataset.py), or {}.

    Keys used: input_units ('gauss' | 'normalized'), has_times (bool), full_disc (bool;
    False for cropped patches, which have no solar limb -> no disc-position analysis).
    """
    pj = Path(root) / "preproc.json"
    return json.loads(pj.read_text()) if pj.exists() else {}


def read_split(path) -> dict:
    return json.loads(Path(path).read_text())


class PairDataset(Dataset):
    def __init__(self, root, split_file, split, stats: ChannelStats | None = None,
                 cfg: PreprocConfig = PreprocConfig(), hr_crop: int | None = None, seed: int = 0):
        rows = {r["sample_id"]: r for r in read_index(root)}
        ids = read_split(split_file)[split]
        self.rows = [rows[i] for i in ids]
        self.stats = stats or ChannelStats()
        self.cfg = cfg
        self.hr_crop = hr_crop
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.rows)

    def geometry(self, i, b_hr=None):
        r = self.rows[i]
        try:
            return float(r["cx_hr"]), float(r["cy_hr"]), float(r["rsun_hr"])
        except (KeyError, TypeError, ValueError):
            b_hr = _load_array(Path(r["hr_path"])) if b_hr is None else b_hr
            return geometry.estimate_disc(b_hr)

    def __getitem__(self, i):
        r = self.rows[i]
        b_lr = _load_array(Path(r["lr_path"]))
        b_hr = _load_array(Path(r["hr_path"]))
        x = self.stats.apply(build_channels(b_lr, self.cfg))
        y = forward(b_hr, self.cfg)[None]
        if self.hr_crop:  # random aligned crop (diffusion training only)
            s = y.shape[-1] // x.shape[-1]
            lc = self.hr_crop // s
            oy = int(self.rng.integers(0, x.shape[-2] - lc + 1))
            ox = int(self.rng.integers(0, x.shape[-1] - lc + 1))
            x = x[:, oy : oy + lc, ox : ox + lc]
            y = y[:, oy * s : (oy + lc) * s, ox * s : (ox + lc) * s]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y)), i

    def raw(self, i):
        r = self.rows[i]
        return _load_array(Path(r["lr_path"])), _load_array(Path(r["hr_path"]))
