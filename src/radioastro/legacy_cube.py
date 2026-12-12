"""Adapt legacy filename/frequency inputs to the shared manifest cube builder."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import yaml
from astropy.io import fits
from .cube_pipeline import build_cubes


def make_cube(prefix, stokes, output, beam, grid, start, end, step):
    prefix, output = Path(prefix).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not np.isfinite([start,end,step]).all() or step <= 0 or end < start:
        raise ValueError('Invalid frequency range')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.radioastro-legacy-', dir=output.parent) as temp:
        work = Path(temp)
        rows = []
        for number, frequency in enumerate(np.arange(start, end+step*0.001, step), 1):
            path = prefix.with_name(f'{prefix.name}.{frequency:.0f}.{stokes}.image.fits')
            if not path.is_file():
                raise FileNotFoundError(path)
            stem = f'band{number:03d}'
            (work/f'{stem}.{stokes}.image.fits').symlink_to(path)
            header = fits.getheader(path)
            rows.append(dict(stem=stem, status='ok', frequency_hz=float(header.get('CRVAL3',frequency*1e6))))
        manifest = work/'bands.yaml'
        manifest.write_text(yaml.safe_dump(rows))
        result = build_cubes(manifest, work/'cube', beam, grid, stokes=stokes)[0]
        result.replace(output)
