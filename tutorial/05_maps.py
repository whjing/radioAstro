"""WCS 底图与偏振矢量、银河分布和低分辨率 HEALPix 转换。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from _demo import image, workspace
from radioastro.viz_tools import AstroPlotter
from radioastro.plot_mw_dist import plot_dist
from radioastro.healpx2car import healpix_to_cartesian

work = workspace("maps")
hdu = image()
fig, ax = plt.subplots(subplot_kw={"projection": WCS(hdu.header)})
plot = AstroPlotter(ax, hdu.header, hdu.data)
im = plot.show_background()
plot.add_contours(hdu.data, rms=.05)
plot.add_beam()
plot.add_pavectors_new(hdu.data, np.full(hdu.shape, 30.), sigma_clip=.1, step=5)
fig.colorbar(im, ax=ax, label="Jy/beam")
fig.savefig(work/"sky.png")
plt.close(fig)

# 五列依次给出银经、银纬、距离和两个距离误差。
catalog = work/"distances.txt"
catalog.write_text("30 0 3 0.2 0.3\n120 1 2 0.1 0.1\n")
plot_dist(catalog, work/"galaxy.png")
assert (work/"galaxy.png").stat().st_size > 0

# NSIDE=4 的全天常量图有 12 × 4² 个像素，插值后应保持常量。
column = fits.Column(name="I_STOKES", format="D", array=np.ones(12*4**2))
table = fits.BinTableHDU.from_columns([column])
table.header.update(NSIDE=4, ORDERING="RING", COORDSYS="G")
table.writeto(work/"hp.fits")
_, data = healpix_to_cartesian(str(work/"hp.fits"), grid_res=5.)
np.testing.assert_allclose(data, 1.)
