"""Exact, reproducible construction of the ten-channel input stack.

This module is the single source of truth for the conventions described in
Sec. 3.5 of the revised manuscript.

Conventions
-----------
1. Signed field handling.  The line-of-sight field B (Gauss) is signed.  A
   plain logarithm is never applied to it.  Instead we use a *signed*
   logarithmic compression that acts on the magnitude and keeps the sign:

       s(B) = sign(B) * log(1 + |B|/B0) / log(1 + B_SAT/B0),   |B| <= B_SAT

   with symmetric clipping at +/- B_SAT beforehand.  s is in [-1, 1], is odd,
   monotonic, continuous at B = 0 and exactly invertible (see ``inverse``).
2. Normalisation scope.  Min-max scaling uses *fixed, global* bounds
   (s_min = -1, s_max = +1, i.e. +/- B_SAT) that are identical for every image,
   every split and both instruments:  x = (s + 1) / 2 in [0, 1].
   No per-image statistics are used, so no information can leak from the
   validation/test images into the transform.
3. Off-disk / missing pixels (NaN in the FITS data) are set to B = 0 (x = 0.5)
   before filtering.
4. The nine derived channels are standardised with a per-channel mean/std
   fitted on the TRAINING split only (``fit_channel_stats``) and stored in the
   run directory; the same constants are applied to validation and test.
5. All filters use reflective padding (scipy ``mode='reflect'``) and operate on
   the 128x128 LR array; every channel has the input size.

Channel order (index: name):
    0 processed magnetogram x
    1 Laplacian-pyramid band 0  (x - up(down(x)))
    2 Laplacian-pyramid band 1  (next octave, upsampled back to 128x128)
    3 Laplacian (3x3 discrete, ndimage.laplace)
    4 Sobel gradient magnitude
    5 Difference of Gaussians  G(sigma=1) - G(sigma=2)
    6-9 Gabor (real part), orientations 0, 45, 90, 135 deg,
        wavelength 4 px, sigma 2 px, aspect 0.5, phase 0, 9x9 kernel
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
from scipy import ndimage

CHANNEL_NAMES = [
    "magnetogram_x",
    "lap_pyramid_b0",
    "lap_pyramid_b1",
    "laplacian",
    "sobel_mag",
    "dog_s1_s2",
    "gabor_0",
    "gabor_45",
    "gabor_90",
    "gabor_135",
]
N_CHANNELS = len(CHANNEL_NAMES)


@dataclass
class PreprocConfig:
    b_sat: float = 3000.0  # Gauss, symmetric clipping bound
    b0: float = 10.0  # Gauss, log-compression scale (~ magnetogram noise level)
    pyr_sigma: float = 1.0  # Gaussian sigma used in pyramid REDUCE
    dog_sigmas: tuple = (1.0, 2.0)
    gabor_wavelength: float = 4.0
    gabor_sigma: float = 2.0
    gabor_gamma: float = 0.5
    gabor_ksize: int = 9
    gabor_thetas_deg: tuple = (0.0, 45.0, 90.0, 135.0)
    input_units: str = "gauss"  # "gauss" (physical field) or "normalized" (images already in [0, 1])


# ----------------------------------------------------------------------------
# Signed log transform and its inverse
# ----------------------------------------------------------------------------

def forward(b: np.ndarray, cfg: PreprocConfig = PreprocConfig()) -> np.ndarray:
    """Gauss -> normalised x in [0, 1] (NaN -> 0 G -> 0.5)."""
    if cfg.input_units == "normalized":  # image data: already scaled to [0, 1] by import_pairs.py
        return np.clip(np.nan_to_num(np.asarray(b, dtype=np.float32), nan=0.0), 0.0, 1.0)
    b = np.nan_to_num(np.asarray(b, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    b = np.clip(b, -cfg.b_sat, cfg.b_sat)
    s = np.sign(b) * np.log1p(np.abs(b) / cfg.b0) / np.log1p(cfg.b_sat / cfg.b0)
    return ((s + 1.0) * 0.5).astype(np.float32)


def inverse(x: np.ndarray, cfg: PreprocConfig = PreprocConfig()) -> np.ndarray:
    """Normalised x in [0, 1] -> Gauss (exact inverse of ``forward`` on [-B_SAT, B_SAT])."""
    if cfg.input_units == "normalized":
        return np.asarray(x, dtype=np.float32)
    s = 2.0 * np.asarray(x, dtype=np.float64) - 1.0
    s = np.clip(s, -1.0, 1.0)
    mag = cfg.b0 * np.expm1(np.abs(s) * np.log1p(cfg.b_sat / cfg.b0))
    return (np.sign(s) * mag).astype(np.float32)


# ----------------------------------------------------------------------------
# Feature channels
# ----------------------------------------------------------------------------

def _pyr_reduce(x, sigma):
    return ndimage.gaussian_filter(x, sigma, mode="reflect")[::2, ::2]


def _pyr_expand(x, shape):
    zy = shape[0] / x.shape[0]
    zx = shape[1] / x.shape[1]
    return ndimage.zoom(x, (zy, zx), order=1, mode="reflect", grid_mode=True)


def gabor_kernel(theta_deg, cfg: PreprocConfig) -> np.ndarray:
    k = cfg.gabor_ksize // 2
    y, x = np.mgrid[-k : k + 1, -k : k + 1].astype(np.float64)
    th = np.deg2rad(theta_deg)
    xr = x * np.cos(th) + y * np.sin(th)
    yr = -x * np.sin(th) + y * np.cos(th)
    g = np.exp(-(xr**2 + (cfg.gabor_gamma**2) * yr**2) / (2 * cfg.gabor_sigma**2))
    g = g * np.cos(2 * np.pi * xr / cfg.gabor_wavelength)
    g -= g.mean()  # zero-DC so a flat field gives zero response
    return g


def build_channels(b_lr: np.ndarray, cfg: PreprocConfig = PreprocConfig()) -> np.ndarray:
    """Raw LR magnetogram (Gauss, HxW) -> (10, H, W) float32 un-standardised stack."""
    x = forward(b_lr, cfg).astype(np.float64)
    H, W = x.shape
    d1 = _pyr_reduce(x, cfg.pyr_sigma)
    band0 = x - _pyr_expand(d1, (H, W))
    d2 = _pyr_reduce(d1, cfg.pyr_sigma)
    band1 = _pyr_expand(d1 - _pyr_expand(d2, d1.shape), (H, W))
    lap = ndimage.laplace(x, mode="reflect")
    sx = ndimage.sobel(x, axis=1, mode="reflect")
    sy = ndimage.sobel(x, axis=0, mode="reflect")
    sob = np.hypot(sx, sy)
    dog = ndimage.gaussian_filter(x, cfg.dog_sigmas[0], mode="reflect") - ndimage.gaussian_filter(
        x, cfg.dog_sigmas[1], mode="reflect"
    )
    gab = [ndimage.convolve(x, gabor_kernel(t, cfg), mode="reflect") for t in cfg.gabor_thetas_deg]
    out = np.stack([x, band0, band1, lap, sob, dog, *gab], axis=0).astype(np.float32)
    assert out.shape[0] == N_CHANNELS
    return out


# ----------------------------------------------------------------------------
# Channel standardisation (fitted on the training split only)
# ----------------------------------------------------------------------------

@dataclass
class ChannelStats:
    mean: list = field(default_factory=lambda: [0.0] * N_CHANNELS)
    std: list = field(default_factory=lambda: [1.0] * N_CHANNELS)

    def apply(self, stack: np.ndarray) -> np.ndarray:
        m = np.asarray(self.mean, dtype=np.float32)[:, None, None]
        s = np.asarray(self.std, dtype=np.float32)[:, None, None]
        return (stack - m) / s

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def fit_channel_stats(lr_arrays, cfg: PreprocConfig = PreprocConfig()) -> ChannelStats:
    """Fit mean/std of channels 1..9 on TRAINING images.  Channel 0 is kept in [0, 1]."""
    s1 = np.zeros(N_CHANNELS)
    s2 = np.zeros(N_CHANNELS)
    n = 0
    for b in lr_arrays:
        st = build_channels(b, cfg).astype(np.float64)
        s1 += st.reshape(N_CHANNELS, -1).sum(1)
        s2 += (st.reshape(N_CHANNELS, -1) ** 2).sum(1)
        n += st[0].size
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean**2, 1e-12))
    mean[0], std[0] = 0.0, 1.0
    return ChannelStats(mean=mean.tolist(), std=std.tolist())


def channel_table_rows(cfg: PreprocConfig = PreprocConfig()):
    """Rows for the LaTeX channel-construction table (kept next to the code that implements it)."""
    th = ", ".join(f"{int(t)}" for t in cfg.gabor_thetas_deg)
    return [
        ("0", "Processed magnetogram $x$", f"signed log, $B_0={cfg.b0:g}$\\,G, $B_{{\\rm sat}}={cfg.b_sat:g}$\\,G"),
        ("1", "Laplacian pyramid, band 0", f"$x-\\mathrm{{up}}(\\mathrm{{down}}(x))$, $\\sigma={cfg.pyr_sigma:g}$"),
        ("2", "Laplacian pyramid, band 1", "next octave, bilinear up-sampling"),
        ("3", "Laplacian", "$3\\times3$ discrete kernel"),
        ("4", "Sobel magnitude", "$\\sqrt{S_x^2+S_y^2}$"),
        ("5", "Difference of Gaussians", f"$\\sigma={cfg.dog_sigmas[0]:g},{cfg.dog_sigmas[1]:g}$ px"),
        ("6--9", "Gabor (real part)", f"$\\theta={th}^\\circ$, $\\lambda={cfg.gabor_wavelength:g}$, "
         f"$\\sigma={cfg.gabor_sigma:g}$, $\\gamma={cfg.gabor_gamma:g}$, ${cfg.gabor_ksize}\\times{cfg.gabor_ksize}$"),
    ]
