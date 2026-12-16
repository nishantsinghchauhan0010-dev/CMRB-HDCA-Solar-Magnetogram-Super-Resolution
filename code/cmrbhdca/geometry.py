"""Solar-disc geometry: disc centre/radius and radial (heliocentric-angle) masks.

Radial bins used in the paper (fixed *before* evaluation):
    disc centre : r/R_sun <  0.70   (mu = cos(theta) > 0.71, theta < 45 deg)
    limb        : 0.70 <= r/R_sun < 0.95   (0.31 < mu <= 0.71)
Pixels with r/R_sun >= 0.95 are excluded from both bins because line-of-sight
projection and limb darkening make values there unreliable for both instruments.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

CENTER_MAX = 0.70
LIMB_MAX = 0.95
PROFILE_EDGES = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def estimate_disc(b_raw: np.ndarray):
    """Estimate (cx, cy, R) in pixels from a raw full-disc magnetogram.

    Off-disc pixels in MDI/HMI FITS are NaN; if the array has no NaNs (e.g. it was
    already zero-filled) the disc is taken as the largest connected non-zero region.
    Only used when the dataset index does not provide the geometry from the FITS header.
    """
    if np.isnan(b_raw).any():
        disc = np.isfinite(b_raw)
    else:
        disc = b_raw != 0
        disc = ndimage.binary_closing(disc, iterations=3)
        disc = ndimage.binary_fill_holes(disc)
        lab, n = ndimage.label(disc)
        if n > 1:
            sizes = ndimage.sum(disc, lab, range(1, n + 1))
            disc = lab == (1 + int(np.argmax(sizes)))
    cy, cx = ndimage.center_of_mass(disc)
    R = float(np.sqrt(disc.sum() / np.pi))
    return float(cx), float(cy), R


def radius_map(shape, cx, cy, R):
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float64)
    return np.hypot(xx - cx, yy - cy) / R


def mu_map(rmap):
    return np.sqrt(np.clip(1.0 - rmap**2, 0.0, 1.0))


def bin_masks(rmap):
    return {
        "disc": rmap < 1.0,
        "center": rmap < CENTER_MAX,
        "limb": (rmap >= CENTER_MAX) & (rmap < LIMB_MAX),
    }
