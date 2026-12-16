"""Co-registration of MDI/HMI full-disc magnetograms (shared by scripts 02 and fetch_and_build).

See scripts/02_build_pairs.py for the description of the procedure.
"""
import glob
import re
from pathlib import Path

import numpy as np
from scipy import ndimage


def file_table(folder):
    """Map 'YYYYMMDD_HHMMSS' -> path for JSOC export names such as
    mdi.fd_M_96m_lev182.20100501_000000_TAI.data.fits / hmi.m_720s.20100501_000000_TAI.1.magnetogram.fits"""
    tab = {}
    for f in glob.glob(str(Path(folder) / "*.fits")):
        m = re.search(r"(\d{8})_(\d{6})_TAI", Path(f).name)
        if m:
            tab[f"{m.group(1)}_{m.group(2)}"] = f
    return tab


def stamp(t_rec):
    # '2010.05.01_00:00:00_TAI' -> '20100501_000000'
    return t_rec.replace("_TAI", "").replace(".", "").replace(":", "")


def resample(path, N, rsun_frac, missing_frac):
    """path: a FITS file, or an already built sunpy Map (e.g. data + JSOC database keywords)."""
    import astropy.units as u
    import sunpy.map
    from astropy.coordinates import SkyCoord

    m = path if isinstance(path, sunpy.map.GenericMap) else sunpy.map.Map(path)
    data = m.data.astype(np.float64)
    hdr = m.meta
    if "rsun_obs" in hdr:
        rsun_as = float(hdr["rsun_obs"])
    elif "r_sun" in hdr:  # MDI: solar radius in pixels
        rsun_as = float(hdr["r_sun"]) * m.scale.axis1.to_value(u.arcsec / u.pix)
    else:  # computed by sunpy from the observer distance
        rsun_as = m.rsun_obs.to_value(u.arcsec)
    R_pix = rsun_frac * N / 2
    scale_out = rsun_as / R_pix  # arcsec per output pixel
    f = scale_out / m.scale.axis1.to_value(u.arcsec / u.pix)
    valid = np.isfinite(data)
    filled = np.where(valid, data, 0.0)
    if f > 1:
        sig = (f - 1) / 2
        num = ndimage.gaussian_filter(filled, sig)
        den = ndimage.gaussian_filter(valid.astype(np.float64), sig)
        filled = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)
    c = (N - 1) / 2
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    tx = (xx - c) * scale_out  # solar-north-up helioprojective grid (arcsec)
    ty = (yy - c) * scale_out
    coords = SkyCoord(tx * u.arcsec, ty * u.arcsec, frame=m.coordinate_frame)
    px, py = m.wcs.world_to_pixel(coords)
    out = ndimage.map_coordinates(filled, [py, px], order=1, mode="constant", cval=np.nan)
    vmask = ndimage.map_coordinates(valid.astype(np.float64), [py, px], order=1, mode="constant", cval=0.0)
    r = np.hypot(xx - c, yy - c) / R_pix
    disc = r < 1.0
    out[(vmask < 0.5)] = np.nan
    bad = np.isnan(out[disc]).mean()
    out[~disc] = np.nan
    return out.astype(np.float32), (c, c, R_pix), bad <= missing_frac
