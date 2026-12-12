"""Build matched Q/U cubes from the successful imaging manifest."""
from pathlib import Path
import logging
import numpy as np
import yaml
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u
from astropy.wcs.utils import proj_plane_pixel_scales
from radio_beam import Beam
from radio_beam.utils import BeamError
from .image import smooth_and_regrid

LOG = logging.getLogger('radioastro')


def _plane(path):
    data, header = fits.getdata(path, header=True)
    data = np.squeeze(data)
    if data.ndim != 2:
        raise ValueError(f'Expected a single spatial plane: {path}')
    return data, header


def build_cubes(manifest, output, beam_arcsec, grid_arcsec, *, stokes="qu"):
    if not stokes or len(set(stokes)) != len(stokes) or any(c not in "iquv" for c in stokes):
        raise ValueError("stokes must contain distinct i/q/u/v components")
    manifest, output = Path(manifest), Path(output)
    if not np.isfinite([beam_arcsec, grid_arcsec]).all() or min(beam_arcsec, grid_arcsec) <= 0:
        raise ValueError('Cube beam/grid must be positive and finite')
    paths = [output/f'{component}.fits' for component in stokes]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    rows = yaml.safe_load(manifest.read_text())
    rows = [row for row in rows if row.get('status') == 'ok']
    rows.sort(key=lambda row: row['frequency_hz'])
    frequencies = np.array([row['frequency_hz'] for row in rows], dtype=float)
    if not len(rows) or not np.isfinite(frequencies).all() or np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
        raise ValueError('Manifest requires distinct positive successful frequencies')
    target_beam = Beam(beam_arcsec*u.arcsec)
    inputs = {}
    # Validate the complete paired inventory and beams before writing anything.
    for row in rows:
        stem = str(row['stem'])
        if Path(stem).name != stem or stem in {'.', '..'}:
            raise ValueError('Invalid band stem')
        for component in stokes:
            path = manifest.parent/f'{stem}.{component}.image.fits'
            data, header = _plane(path)
            source_beam = Beam.from_fits_header(header)
            if str(header.get('BUNIT', '')).upper().replace(' ', '') not in {'JY/BEAM', 'JYBEAM-1'}:
                raise ValueError(f'Expected Jy/beam units: {path}')
            if not np.allclose([target_beam.major.to_value(u.deg), target_beam.minor.to_value(u.deg)],
                               [source_beam.major.to_value(u.deg), source_beam.minor.to_value(u.deg)], rtol=1e-7, atol=0):
                try:
                    target_beam.deconvolve(source_beam)
                except BeamError as exc:
                    raise ValueError(f"Common beam is smaller than input beam: {path}") from exc
            inputs[(stem, component)] = (data, header, source_beam)
    first, first_header, _ = inputs[(rows[0]['stem'], stokes[0])]
    reference = WCS(first_header).celestial
    center = reference.pixel_to_world((first.shape[1]-1)/2, (first.shape[0]-1)/2)
    scales = proj_plane_pixel_scales(reference)*3600
    shape = (max(1, int(np.ceil(first.shape[0]*scales[1]/grid_arcsec - 1e-9))),
             max(1, int(np.ceil(first.shape[1]*scales[0]/grid_arcsec - 1e-9))))
    grid = WCS(naxis=2)
    grid.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    grid.wcs.crval = [center.ra.deg, center.dec.deg]
    grid.wcs.crpix = [(shape[1]+1)/2, (shape[0]+1)/2]
    grid.wcs.cdelt = [-grid_arcsec/3600, grid_arcsec/3600]
    cubes = {}
    for component in stokes:
        planes = []
        for row in rows:
            data, header, source_beam = inputs[(row['stem'], component)]
            scales = proj_plane_pixel_scales(WCS(header).celestial)
            if not np.isclose(scales[0], scales[1], rtol=1e-5):
                raise ValueError('Beam convolution requires square spatial pixels')
            spatial_header = WCS(header).celestial.to_header()
            for key in ('BMAJ','BMIN','BPA','BUNIT'):
                spatial_header[key] = header[key]
            template = fits.PrimaryHDU(np.zeros(shape), grid.to_header())
            result = smooth_and_regrid(fits.PrimaryHDU(data, spatial_header), target_beam,
                                       template_hdu=template, units='Jy/beam')
            plane = np.asarray(result.data)
            planes.append(plane)
        cubes[component] = np.stack(planes)
    # Use the same spatial support for both polarizations.
    common = np.logical_and.reduce([np.isfinite(cubes[c]) for c in stokes])
    if not np.any(common):
        raise ValueError('No common finite Q/U data')
    for component in stokes:
        cubes[component][~common] = np.nan
    header = grid.to_header()
    header['BUNIT'] = 'Jy/beam'
    header['BMAJ'] = header['BMIN'] = beam_arcsec/3600
    header['BPA'] = 0.
    header['CRPIX3'] = 1.
    header['CUNIT3'] = 'Hz'
    regular = len(frequencies) == 1 or np.allclose(np.diff(frequencies), np.diff(frequencies)[0], rtol=1e-10, atol=1e-3)
    if regular:
        header['CTYPE3'], header['CRVAL3'] = 'FREQ', frequencies[0]
        header['CDELT3'] = frequencies[1]-frequencies[0] if len(frequencies)>1 else 1.
    else:
        header['CTYPE3'], header['CRVAL3'], header['CDELT3'] = 'FREQ-TAB', 1., 1.
        header['PS3_0'], header['PS3_1'], header['PV3_1'] = 'FREQUENCY', 'FREQUENCY', 1
    output.mkdir(parents=True, exist_ok=True)
    for component, path in zip(stokes, paths):
        table = fits.BinTableHDU.from_columns([fits.Column(name='FREQUENCY', format=f'{len(frequencies)}D', array=[frequencies])], name='FREQUENCY')
        fits.HDUList([fits.PrimaryHDU(cubes[component], header), table]).writeto(path)
        LOG.info('Cube: %s', path)
    (output/'bands.yaml').write_text(yaml.safe_dump(rows, sort_keys=False))
    return paths
