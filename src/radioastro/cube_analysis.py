"""Shared frequency reader and compatibility imports for cube analysis."""

import numpy as np
from astropy import units as u
from astropy.wcs import WCS


def read_frequencies(hdul):
    """Read channel frequencies in Hz from a FITS frequency axis or table."""
    header = hdul[0].header
    if 'FREQUENCY' in hdul:
        col = hdul['FREQUENCY'].columns['FREQUENCY']
        values = np.asarray(hdul['FREQUENCY'].data['FREQUENCY'], dtype=float).ravel()
        return (values * u.Unit(col.unit or 'Hz')).to_value(u.Hz)
    if header.get('CTYPE3', '').upper().startswith('FREQ'):
        w = WCS(header).spectral
        n = header.get('NAXIS3', 1)
        return (w.pixel_to_world_values(np.arange(n)) * u.Unit(w.wcs.cunit[0] or 'Hz')).to_value(u.Hz)
    if 'RESTFRQ' in header:
        return np.array([header['RESTFRQ']], dtype=float)
    raise ValueError('FITS has no frequency axis or FREQUENCY table')



def __getattr__(name):
    if name == "spectral_index_maps":
        from .spectral_index import spectral_index_maps
        return spectral_index_maps
    if name == "region_flux_table":
        from .region_flux import region_flux_table
        return region_flux_table
    raise AttributeError(name)
