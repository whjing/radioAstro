"""Shared synthetic sky and isolated output directories for the lessons."""
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS


def workspace(topic):
    path = Path(mkdtemp(prefix=f"radioastro-{topic}-"))
    print(f"输出目录 {path}", flush=True)
    return path


def image(nu=1e9, ra=180., size=64):
    """A Gaussian source with S ∝ ν⁻¹, 5 arcsec pixels and a 20 arcsec beam."""
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [ra, 30.]
    wcs.wcs.crpix = [size // 2 + 1] * 2
    wcs.wcs.cdelt = [-5/3600, 5/3600]
    header = wcs.to_header()
    header.update(BUNIT="Jy/beam", BMAJ=20/3600, BMIN=20/3600, BPA=0., RESTFRQ=nu)
    y, x = np.indices((size, size)) - size // 2
    data = np.exp(-(x*x + y*y) / 50.) * (1e9 / nu)
    return fits.PrimaryHDU(data, header)
