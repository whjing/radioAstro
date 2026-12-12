"""把两个相邻视场变到同一网格，检查覆盖范围与波束。"""
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from radio_beam import Beam
from _demo import image, workspace
from radioastro import image as im
from radioastro.utils import ensure_hdu
from radioastro.pol_tools import cutout_car_pro

work = workspace("image")
center = SkyCoord(180, 30, unit="deg")
first, second = image(), image(ra=180.02)
first.writeto(work/"a.fits")
second.writeto(work/"b.fits")
cut = im.crop_fits_2d(ensure_hdu(work/"a.fits"), center, 2*u.arcmin)
assert im.downsample_fits(cut, 2).data.shape == (12, 12)
wide = im.smooth_to_beam(first, Beam(30*u.arcsec))
matched = im.align_and_smooth_to_template(second, wide)
assert np.isclose(matched.header["BMAJ"] * 3600, 30)
_, coverage = im.reproject_to_template(second, first, return_footprint=True)
assert 0 < coverage.mean() < 1
im.make_mosaic([work/"a.fits", work/"b.fits"]).writeto(work/"mosaic.fits")
gal = center.galactic
car, header = cutout_car_pro(first.header, first.data, gal.l.deg, gal.b.deg,
                            0.04, 0.04, grid_arcmin=0.1)
assert header["CTYPE1"] == "GLON-CAR" and np.isfinite(car).any()

# 已对齐的等间隔图可以直接堆叠。切片结束索引不包含在内。
paths = []
for i, nu in enumerate([1e9, 2e9, 3e9, 4e9]):
    paths.append(work/f"band{i}.fits")
    image(nu).writeto(paths[-1])
cube = im.build_cube_from_list(paths, [1e9, 2e9, 3e9, 4e9])
assert im.crop_fits_3d_spectral(cube, 1, 3).data.shape == (2, 64, 64)
binned = im.downsample_cube_z(cube, bin_factor=2)
np.testing.assert_allclose(binned.data[:, 32, 32], [.75, (1/3 + .25)/2])
