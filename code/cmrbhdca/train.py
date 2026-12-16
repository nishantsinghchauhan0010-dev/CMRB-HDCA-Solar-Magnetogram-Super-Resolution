"""Training loop (Algorithm 1).

Three regimes, selected by ``cfg['train']['regime']``:
    gan        alternating D/G updates, composite loss (CMRB-HDCA, SRGAN, ESRGAN, ablations)
    pixel      single pixel loss ('l1' or 'mse')  (SRCNN, RLFN, as in their papers)
    diffusion  epsilon-prediction loss on random HR crops (SR3)

Model selection uses ONLY the validation split (PSNR).  The test split is never
opened here; it is evaluated once, afterwards, by ``cmrbhdca.evaluate``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import PairDataset, _load_array, preproc_config, read_index, read_split
from .losses import CompositeLoss
from .metrics import psnr, ssim
from .models import Discriminator, build_model, count_params
from .preprocessing import PreprocConfig, fit_channel_stats
from .utils import device, dump_json, environment_info, seed_everything


def fit_stats_for_split(cfg, run_dir: Path, max_images=500):
    rows = {r["sample_id"]: r for r in read_index(cfg["data"]["root"])}
    train_ids = read_split(cfg["data"]["split_file"])["train"]
    rng = np.random.default_rng(cfg["seed"])
    ids = rng.choice(train_ids, size=min(max_images, len(train_ids)), replace=False)
    stats = fit_channel_stats((_load_array(Path(rows[i]["lr_path"])) for i in ids), preproc_config(cfg))
    stats.save(run_dir / "channel_stats.json")
    return stats


@torch.no_grad()
def validate(model, loader, dev, max_batches=None, **fwd_kw):
    model.eval()
    ps, ss = [], []
    for b, (x, y, _) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break
        sr = model(x.to(dev), **fwd_kw).clamp(0, 1).cpu().numpy()
        y = y.numpy()
        for k in range(sr.shape[0]):
            ps.append(psnr(sr[k, 0], y[k, 0]))
            ss.append(ssim(sr[k, 0], y[k, 0]))
    model.train()
    return float(np.mean(ps)), float(np.mean(ss))


def train(cfg: dict, run_dir: str | Path):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"], cfg.get("deterministic", False))
    dev = device()
    dump_json(cfg, run_dir / "config.json")
    dump_json(environment_info(), run_dir / "env.json")

    pcfg = preproc_config(cfg)
    cfg.setdefault("preproc", {})["input_units"] = pcfg.input_units
    dump_json(cfg, run_dir / "config.json")
    from .preprocessing import ChannelStats

    stats = (ChannelStats.load(run_dir / "channel_stats.json") if (run_dir / "channel_stats.json").exists()
             else fit_stats_for_split(cfg, run_dir))
    t = cfg["train"]
    regime = t["regime"]
    root, split_file = cfg["data"]["root"], cfg["data"]["split_file"]
    hr_crop = t.get("hr_crop") if regime == "diffusion" else None
    ds_tr = PairDataset(root, split_file, "train", stats, pcfg, hr_crop=hr_crop, seed=cfg["seed"])
    ds_va = PairDataset(root, split_file, "val", stats, pcfg)
    if t.get("val_subset"):
        ds_va = Subset(ds_va, list(range(min(t["val_subset"], len(ds_va)))))
    g = torch.Generator().manual_seed(cfg["seed"])
    dl_tr = DataLoader(ds_tr, batch_size=t["batch_size"], shuffle=True, num_workers=t.get("workers", 4),
                       drop_last=True, generator=g, pin_memory=dev.type == "cuda")
    dl_va = DataLoader(ds_va, batch_size=t.get("val_batch_size", 4), shuffle=False, num_workers=t.get("workers", 4))

    model = build_model(cfg["model"]["name"], **cfg["model"].get("kwargs", {})).to(dev)
    opt_g = torch.optim.Adam(model.parameters(), lr=t["lr"], betas=tuple(t.get("betas", (0.9, 0.999))))
    disc = opt_d = crit = None
    if regime == "gan":
        disc = Discriminator().to(dev)
        opt_d = torch.optim.Adam(disc.parameters(), lr=t["lr"], betas=tuple(t.get("betas", (0.9, 0.999))))
        crit = CompositeLoss(tuple(t["loss_weights"]), use_perceptual=t.get("perceptual", True)).to(dev)

    info = {"params": count_params(model), "n_train": len(ds_tr), "n_val": len(ds_va)}
    dump_json(info, run_dir / "model_info.json")
    best, best_epoch, bad, history = -np.inf, -1, 0, []
    start_epoch, elapsed_before = 1, 0.0
    resume = run_dir / "resume.pt"
    if resume.exists():  # continue an interrupted run (e.g. Colab disconnect)
        ck = torch.load(resume, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt_g.load_state_dict(ck["opt_g"])
        if disc is not None:
            disc.load_state_dict(ck["disc"])
            opt_d.load_state_dict(ck["opt_d"])
        best, best_epoch, bad, history = ck["best"], ck["best_epoch"], ck["bad"], ck["history"]
        start_epoch, elapsed_before = ck["epoch"] + 1, ck["elapsed"]
        torch.set_rng_state(ck["rng_cpu"].cpu())
        print(f"resuming from epoch {start_epoch}", flush=True)
    t0 = time.time() - elapsed_before
    val_kw = {"n_steps": t["val_steps"]} if regime == "diffusion" and t.get("val_steps") else {}
    epoch = start_epoch - 1
    stopped = bool(t.get("patience")) and bad >= t["patience"]
    for epoch in range(start_epoch, t["epochs"] + 1):
        if stopped:
            epoch -= 1
            break
        model.train()
        te = time.time()
        agg = {}
        for x, y, _ in dl_tr:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if regime == "gan":
                # (1) discriminator step on detached SR
                with torch.no_grad():
                    sr_d = model(x)
                rl, fl = disc(y), disc(sr_d)
                loss_d = 0.5 * (F.binary_cross_entropy_with_logits(rl, torch.ones_like(rl))
                                + F.binary_cross_entropy_with_logits(fl, torch.zeros_like(fl)))
                opt_d.zero_grad(set_to_none=True)
                loss_d.backward()
                opt_d.step()
                # (2) generator step
                sr = model(x)
                loss_g, parts = crit(sr, y, disc(sr))
                parts["d"] = loss_d.item()
            elif regime == "pixel":
                sr = model(x)
                loss_g = F.l1_loss(sr, y) if t.get("pixel_loss", "l1") == "l1" else F.mse_loss(sr, y)
                parts = {"pix": loss_g.item()}
            else:
                loss_g = model.loss(x, y)
                parts = {"eps_mse": loss_g.item()}
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            for k, v in parts.items():
                agg.setdefault(k, []).append(v)
        rec = {"epoch": epoch, "train_sec": time.time() - te, **{k: float(np.mean(v)) for k, v in agg.items()}}
        if epoch % t.get("val_every", 1) == 0 or epoch == t["epochs"]:
            vp, vs = validate(model, dl_va, dev, **val_kw)
            rec.update(val_psnr=vp, val_ssim=vs)
            if vp > best:
                best, best_epoch, bad = vp, epoch, 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_psnr": vp, "val_ssim": vs},
                           run_dir / "best.pt")
            else:
                bad += 1
        history.append(rec)
        with open(run_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
        torch.save({"model": model.state_dict(), "opt_g": opt_g.state_dict(),
                    "disc": disc.state_dict() if disc is not None else None,
                    "opt_d": opt_d.state_dict() if opt_d is not None else None,
                    "best": best, "best_epoch": best_epoch, "bad": bad, "history": history,
                    "epoch": epoch, "elapsed": time.time() - t0, "rng_cpu": torch.get_rng_state()}, resume)
        if t.get("patience") and bad >= t["patience"]:
            print(f"early stopping at epoch {epoch} (no val-PSNR gain for {bad} validations)")
            break
    torch.save({"model": model.state_dict(), "epoch": epoch}, run_dir / "last.pt")
    vals = [h for h in history if "val_psnr" in h]
    best_rec = next(h for h in vals if h["epoch"] == best_epoch)
    summary = {
        "best_epoch": best_epoch,
        "val_psnr": best_rec["val_psnr"],
        "val_ssim": best_rec["val_ssim"],
        "first_val_psnr": vals[0]["val_psnr"],
        "first_val_ssim": vals[0]["val_ssim"],
        "train_hours": (time.time() - t0) / 3600,
        "epochs_run": epoch,
        **info,
    }
    dump_json(summary, run_dir / "train_summary.json")
    resume.unlink(missing_ok=True)
    return summary
