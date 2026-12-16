"""Image-quality metrics on the normalised [0, 1] scale (data range = 1).

PSNR  : 10 log10(1 / MSE), computed per image, then averaged over images.
SSIM  : Wang et al. (2004), Gaussian window 11x11, sigma 1.5, K1 = 0.01, K2 = 0.03.
        The SSIM *map* is returned so that it can be averaged inside radial masks.
Masked metrics: MSE and the SSIM map are averaged over the pixels of the mask only.
Flux  : relative error of the total unsigned flux on the disc, after inverting
        the signed-log transform back to Gauss (pixel area is identical for all
        methods, so it cancels in the ratio).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _gauss_window(size=11, sigma=1.5, device="cpu", dtype=torch.float32):
    ax = torch.arange(size, dtype=dtype, device=device) - size // 2
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim_map(x: torch.Tensor, y: torch.Tensor, data_range=1.0, size=11, sigma=1.5):
    """x, y: (N, 1, H, W).  Returns (ssim_map, cs_map) of shape (N, 1, H-size+1, W-size+1) ('valid')."""
    w = _gauss_window(size, sigma, x.device, x.dtype)
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    mu_x = F.conv2d(x, w)
    mu_y = F.conv2d(y, w)
    sxx = F.conv2d(x * x, w) - mu_x**2
    syy = F.conv2d(y * y, w) - mu_y**2
    sxy = F.conv2d(x * y, w) - mu_x * mu_y
    cs = (2 * sxy + C2) / (sxx + syy + C2)
    s = ((2 * mu_x * mu_y + C1) / (mu_x**2 + mu_y**2 + C1)) * cs
    return s, cs


def psnr(x: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = (x.astype(np.float64) - y.astype(np.float64)) ** 2
    mse = d[mask].mean() if mask is not None else d.mean()
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(x: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> float:
    tx = torch.from_numpy(x.astype(np.float32))[None, None]
    ty = torch.from_numpy(y.astype(np.float32))[None, None]
    s, _ = ssim_map(tx, ty)
    s = s[0, 0].numpy()
    if mask is None:
        return float(s.mean())
    p = 5  # 'valid' SSIM map is cropped by size//2 on each side
    m = mask[p:-p, p:-p]
    return float(s[m].mean()) if m.any() else float("nan")


def unsigned_flux_rel_err(b_sr: np.ndarray, b_hr: np.ndarray, mask: np.ndarray) -> float:
    f_sr = np.abs(b_sr[mask]).sum()
    f_hr = np.abs(b_hr[mask]).sum()
    return float(abs(f_sr - f_hr) / max(f_hr, 1e-6))


def bootstrap_ci(values, n_boot=1000, alpha=0.05, seed=0):
    v = np.asarray([a for a in values if np.isfinite(a)])
    if len(v) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
