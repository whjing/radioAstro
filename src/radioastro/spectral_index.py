"""Spectral-index maps for radio FITS cubes."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from .cube_analysis import read_frequencies


def subtract_region_background(cube_file, output_file, region_file, *, background_file=None,
                               model='polynomial', degree=1, fit_mode='pixels', overwrite=False):
    """Fit a smooth per-channel background in DS9 regions and subtract it.

    Polynomial degrees 1 and 2 or a twist surface (1, x, y, x*y) are
    supported. Coordinates are normalized to the image centre. ``pixels``
    uses the region union; ``region_means`` weights each region equally.
    Frequency tables and other FITS extensions are preserved.
    """
    from regions import Regions, SkyRegion

    if model not in ('polynomial', 'twist') or degree not in (1, 2):
        raise ValueError('Use polynomial degree 1 or 2, or twist.')
    if fit_mode not in ('pixels', 'region_means'):
        raise ValueError('fit_mode must be pixels or region_means.')
    destinations = [Path(output_file)] + ([Path(background_file)] if background_file is not None else [])
    paths = [Path(cube_file).resolve(), *(path.resolve() for path in destinations)]
    if len(set(paths)) != len(paths):
        raise ValueError('Input, background and output files must be different.')
    for path in destinations:
        if path.exists() and not overwrite:
            raise FileExistsError(path)
    with fits.open(cube_file, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=float)
        if data.ndim != 3:
            raise ValueError('Expected a 3D cube with shape (frequency, y, x).')
        ny, nx = data.shape[-2:]
        y, x = np.indices((ny, nx), dtype=float)
        x = (x - (nx - 1) / 2) / max((nx - 1) / 2, 1)
        y = (y - (ny - 1) / 2) / max((ny - 1) / 2, 1)
        wcs = WCS(hdul[0].header, hdul).celestial
        masks = []
        for region in Regions.read(region_file, format='ds9'):
            pixel_region = region.to_pixel(wcs) if isinstance(region, SkyRegion) else region
            image = pixel_region.to_mask(mode='center').to_image((ny, nx))
            if image is not None and np.any(image > 0):
                masks.append(image > 0)
        if not masks:
            raise ValueError('Background regions contain no pixels within the cube.')
        union = np.logical_or.reduce(masks)
        def basis(xv, yv):
            terms = [np.ones_like(xv), xv, yv]
            if model == 'twist':
                terms.append(xv * yv)
            elif degree == 2:
                terms.extend((xv*xv, xv*yv, yv*yv))
            return np.column_stack(terms)
        backgrounds = np.empty_like(data)
        for channel, plane in enumerate(data):
            valid = np.isfinite(plane)
            if fit_mode == 'pixels':
                mask = union & valid
                xf, yf, zf = x[mask], y[mask], plane[mask]
            else:
                samples = [(np.mean(x[m & valid]), np.mean(y[m & valid]), np.mean(plane[m & valid]))
                           for m in masks if np.any(m & valid)]
                if not samples:
                    raise ValueError(f'Channel {channel + 1}: no finite background samples.')
                xf, yf, zf = np.asarray(samples).T
            design = basis(xf, yf)
            if len(zf) < design.shape[1]:
                raise ValueError(f'Channel {channel + 1}: need at least {design.shape[1]} independent samples; got {len(zf)}.')
            coefficients, _, rank, _ = np.linalg.lstsq(design, zf, rcond=None)
            if rank < design.shape[1]:
                raise ValueError(f'Channel {channel + 1}: background samples cannot constrain the selected model.')
            background = (basis(x.ravel(), y.ravel()) @ coefficients).reshape(ny, nx)
            background[~valid] = np.nan
            backgrounds[channel] = background
        if background_file is not None:
            bg_hdus = fits.HDUList([hdu.copy() for hdu in hdul])
            bg_hdus[0].data = backgrounds
            bg_hdus[0].header.add_history(f'Region background: {model}, degree={degree}, samples={fit_mode}')
            bg_hdus.writeto(background_file, overwrite=overwrite)
            bg_hdus.close()
        hdul[0].data = data - backgrounds
        hdul[0].header.add_history(f'Region background subtracted: {model}, degree={degree}, samples={fit_mode}')
        hdul.writeto(output_file, overwrite=overwrite)
    return Path(output_file)


def subtract_bane_background(cube_file, output_file, *, background_file=None, overwrite=False, cores=1):
    """Subtract BANE's independently estimated background from each cube plane.

    Preserve the original cube header and extensions, including any frequency
    table. BANE must be installed and available on PATH. Its default grid and
    box sizes are used. If background_file is supplied, save the estimated
    background cube there as well. The original cube is not modified.
    """
    bane = shutil.which('BANE')
    if bane is None:
        raise FileNotFoundError('BANE is required; install AegeanTools in the active environment.')
    if cores < 1:
        raise ValueError('cores must be positive')
    destinations = [Path(output_file)] + ([Path(background_file)] if background_file is not None else [])
    paths = [Path(cube_file).resolve(), *(path.resolve() for path in destinations)]
    if len(set(paths)) != len(paths):
        raise ValueError('Input, background and output files must be different.')
    for path in destinations:
        if path.exists() and not overwrite:
            raise FileExistsError(path)
    with fits.open(cube_file, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=float)
        if data.ndim != 3:
            raise ValueError('Expected a 3D cube with shape (frequency, y, x)')
        header = WCS(hdul[0].header, hdul).celestial.to_header()
        for key in ('BMAJ', 'BMIN', 'BPA', 'BUNIT'):
            if key in hdul[0].header:
                header[key] = hdul[0].header[key]
        flattened = np.empty_like(data)
        backgrounds = np.empty_like(data) if background_file is not None else None
        with tempfile.TemporaryDirectory(prefix='radioastro-bane-') as temp:
            root = Path(temp)
            for channel, plane in enumerate(data):
                source = root / f'channel_{channel:05d}.fits'
                base = root / f'channel_{channel:05d}'
                fits.writeto(source, plane, header)
                subprocess.run([bane, str(source), '--out', str(base), '--cores', str(cores)], check=True)
                background = fits.getdata(str(base) + '_bkg.fits')
                if background.shape != plane.shape:
                    raise ValueError(f'BANE background shape differs for channel {channel + 1}')
                if backgrounds is not None:
                    backgrounds[channel] = background
                flattened[channel] = plane - background
        if backgrounds is not None:
            background_hdus = fits.HDUList([hdu.copy() for hdu in hdul])
            background_hdus[0].data = backgrounds
            background_hdus[0].header.add_history('BANE background estimated independently for each frequency plane')
            background_hdus.writeto(background_file, overwrite=overwrite)
            background_hdus.close()
        hdul[0].data = flattened
        hdul[0].header.add_history('BANE background subtracted independently from each frequency plane')
        hdul.writeto(output_file, overwrite=overwrite)
    return Path(output_file)


def spectral_index_maps(cube_file, rms, *, snr=3, output_prefix=None, overwrite=False):
    """Weighted log-log power-law fit (S ∝ frequency**alpha), per pixel.

    rms is a positive scalar or per-channel 1-sigma noise in image units.
    Errors assume independent Gaussian channel noise and use propagated
    log-intensity errors; pixels require at least two valid frequencies.
    Returns (alpha HDU, alpha-error HDU).
    """
    with fits.open(cube_file) as hdul:
        data = np.squeeze(np.asarray(hdul[0].data, dtype=float))
        freq = read_frequencies(hdul)
        header = hdul[0].header.copy()
        out_header = WCS(header, hdul).celestial.to_header()
    if (data.ndim != 3 or len(freq) != data.shape[0] or not np.isfinite(freq).all()
            or np.any(freq <= 0) or len(np.unique(freq)) < 2):
        raise ValueError('Expected a 3D cube with one positive frequency per channel')
    noise = np.asarray(rms, dtype=float)
    if noise.ndim == 0:
        noise = np.full(len(freq), noise)
    if noise.shape != (len(freq),) or not np.all(np.isfinite(noise) & (noise > 0)) or not np.isfinite(snr) or snr < 0:
        raise ValueError('rms must be positive and scalar or one value per channel; snr must be nonnegative')
    sigma = noise[:, None, None]
    valid = np.isfinite(data) & (data > 0) & (data >= snr * sigma)
    x = np.log(freq / np.exp(np.mean(np.log(freq))))[:, None, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        y = np.where(valid, np.log(data), 0.)
        weight = np.where(valid, (data / sigma)**2, 0.)
        sw = weight.sum(axis=0)
        xbar = (weight*x).sum(axis=0) / sw
        ybar = (weight*y).sum(axis=0) / sw
        denom = (weight*(x-xbar)**2).sum(axis=0)
        alpha = (weight*(x-xbar)*(y-ybar)).sum(axis=0) / denom
        error = np.sqrt(1 / denom)
    good = (valid.sum(axis=0) >= 2) & (denom > 0)
    for key in ('BMAJ', 'BMIN', 'BPA', 'OBJECT'):
        if key in header: out_header[key] = header[key]
    out_header['BUNIT'] = ''
    result = (fits.PrimaryHDU(np.where(good, alpha, np.nan), out_header),
              fits.PrimaryHDU(np.where(good, error, np.nan), out_header))
    if output_prefix is not None:
        paths = [Path(str(output_prefix) + suffix) for suffix in ('_alpha.fits', '_alpha_err.fits')]
        for path in paths:
            if path.exists() and not overwrite:
                raise FileExistsError(path)
        for hdu, path in zip(result, paths):
            hdu.writeto(path, overwrite=overwrite)
    return result
