"""Region photometry for radio FITS images and cubes."""

import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from .cube_analysis import read_frequencies


def region_flux_table(fits_file, source_region, background_region, *, output_file=None,
                      overwrite=False, sys_err_frac=0.1):
    """Integrate Jy/beam within DS9 source regions, subtracting background.

    Background regions are combined. Values are computed independently for
    each channel. The legacy statistical error is background RMS times the
    square root of the number of source pixels. Calibration uncertainty is
    sys_err_frac times the absolute flux; total errors are added in quadrature.
    This legacy approximation does not account for correlated pixels or the
    uncertainty of the background mean. Returns an astropy Table.
    """
    from regions import Regions, SkyRegion
    if not np.isfinite(sys_err_frac) or sys_err_frac < 0:
        raise ValueError('sys_err_frac must be finite and nonnegative')
    with fits.open(fits_file) as hdul:
        data = np.squeeze(np.asarray(hdul[0].data, dtype=float))
        header = hdul[0].header.copy()
        freq = read_frequencies(hdul)
        wcs = WCS(header, hdul).celestial
    if data.ndim == 2: data = data[None, :, :]
    if data.ndim != 3 or len(freq) != len(data):
        raise ValueError('Expected a 2D image or cube with matching frequencies')
    if header.get('BUNIT', '').lower().replace(' ', '') not in ('jy/beam', 'jybeam-1', 'jybeam**-1'):
        raise ValueError('Region flux integration requires BUNIT=Jy/beam')
    if header.get('BMAJ', 0) <= 0 or header.get('BMIN', 0) <= 0:
        raise ValueError('A positive BMAJ and BMIN are required')
    factor = abs(np.linalg.det(wcs.pixel_scale_matrix)) / (np.pi / (4*np.log(2)) * header['BMAJ'] * header['BMIN'])
    def masks(path):
        result = []
        for reg in Regions.read(path, format='ds9'):
            pixel = reg.to_pixel(wcs) if isinstance(reg, SkyRegion) else reg
            mask = pixel.to_mask(mode='center').to_image(data.shape[-2:])
            result.append(np.zeros(data.shape[-2:], dtype=bool) if mask is None else mask > 0)
        if not result: raise ValueError(f'No regions in {path}')
        return result
    source_masks, background_masks = masks(source_region), masks(background_region)
    background = np.logical_or.reduce(background_masks)
    rows = []
    for index, source in enumerate(source_masks):
        for channel, plane in enumerate(data):
            src = plane[source & np.isfinite(plane)]
            bg = plane[background & np.isfinite(plane)]
            if not len(src) or not len(bg):
                raise ValueError(f'No finite source or background pixels in region {index + 1}, channel {channel + 1}')
            mean = np.mean(bg)
            rms = np.std(bg)
            raw = np.sum(src) * factor
            net = (np.sum(src) - len(src) * mean) * factor
            stat_error = rms * np.sqrt(len(src))
            raw_sys = abs(raw) * sys_err_frac
            net_sys = abs(net) * sys_err_frac
            rows.append((index + 1, channel + 1, freq[channel], len(src), mean,
                         raw, net, rms, stat_error, raw_sys, net_sys,
                         np.hypot(stat_error, raw_sys), np.hypot(stat_error, net_sys)))
    table = Table(rows=rows, names=('region', 'channel', 'frequency_hz', 'source_pixels',
                  'background_mean_jy_beam', 'raw_flux_jy', 'net_flux_jy',
                  'background_rms_jy_beam', 'stat_error_jy', 'raw_sys_error_jy',
                  'net_sys_error_jy', 'raw_flux_error_jy', 'net_flux_error_jy'))
    if output_file is not None: table.write(output_file, format='ascii.csv', overwrite=overwrite)
    return table
