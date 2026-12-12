"""Extract cube frequencies and run RM-Tools 3D synthesis."""

from pathlib import Path
import numpy as np
from astropy.io import fits
from ._process import require_commands, run
from .cube_analysis import read_frequencies


def rmsynthesis(q_cube, u_cube, frequency_file, phi_max=None, phi_step=None, *, runner=None):
    frequency_file = Path(frequency_file)
    for name, value in (("phi_max", phi_max), ("phi_step", phi_step)):
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive or null")
    if runner is None:
        require_commands("rmsynth3d")
    if frequency_file.exists():
        raise FileExistsError(frequency_file)
    with fits.open(q_cube) as hdul, fits.open(u_cube) as uhdul:
        frequencies = np.asarray(read_frequencies(hdul), dtype=float).ravel()
        if (hdul[0].shape != uhdul[0].shape or len(frequencies) != hdul[0].shape[0]
                or not np.array_equal(frequencies, np.asarray(read_frequencies(uhdul)).ravel())):
            raise ValueError("Q and U cube dimensions or frequencies differ")
        from astropy.wcs import WCS
        if not WCS(hdul[0].header, hdul).celestial.wcs.compare(WCS(uhdul[0].header, uhdul).celestial.wcs):
            raise ValueError("Q and U celestial grids differ")
        if len(frequencies) < 2:
            raise ValueError('RM synthesis requires at least two valid frequency planes')
        if not np.isfinite(frequencies).all() or np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
            raise ValueError('RM frequencies must be positive and strictly increasing')
        for keyword in ('BMAJ', 'BMIN', 'BPA'):
            if keyword not in hdul[0].header or keyword not in uhdul[0].header or not np.isclose(hdul[0].header[keyword], uhdul[0].header[keyword]):
                raise ValueError('Q/U beam metadata differ or are missing')
    frequency_file.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(frequency_file, frequencies, fmt="%.17g")
    command = ["rmsynth3d", str(q_cube), str(u_cube), str(frequency_file), "-v"]
    for flag, value in (("-l", phi_max), ("-d", phi_step)):
        if value is not None:
            command.extend([flag, str(value)])
    (runner or run)(command)
