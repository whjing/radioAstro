"""从非等间隔三频图像恢复像素谱、积分谱和 T–T 斜率。"""
import numpy as np
from astropy import units as u
from _demo import image, workspace
from radioastro import read_frequencies, region_flux_table, spectral_index_maps
from radioastro.image import smooth_and_build_cube
from radioastro.spectral_index import subtract_region_background
from radioastro.flux_spectrum import fit_flux_spectrum
from radioastro.fluxdensity import compute_flux_density, compute_Tb2Jy
from radioastro.photometry import convert_K2Jy
from radioastro.specAnalysis import cal_alpha, cal_ratio_simple

work = workspace("spectrum")
freq = [1e9, 1.5e9, 2.5e9]
images = [image(nu) for nu in freq]
cube = work/"cube.fits"
with smooth_and_build_cube(images, freq, output_file=cube) as hdul:
    np.testing.assert_allclose(read_frequencies(hdul), freq)

# DS9 image 坐标从 1 开始。用图像四角约束平面背景。
src, bg = work/"src.reg", work/"bg.reg"
src.write_text("image\ncircle(33,33,10)\n")
bg.write_text("image\n" + "".join(f"circle({x},{y},3)\n" for x in (6,58) for y in (6,58)))
clean = subtract_region_background(cube, work/"clean.fits", bg)
alpha, err = spectral_index_maps(clean, rms=.001, output_prefix=work/"map")
csv = work/"flux.csv"
table = region_flux_table(cube, src, bg, output_file=csv)
fit = fit_flux_spectrum(csv, region=1, output_plot=work/"spectrum.png")
print(table["frequency_hz", "net_flux_jy"])
np.testing.assert_allclose([alpha.data[32,32], fit["alpha"]], -1, atol=1e-5)

# 旧测光入口用 pyregion，每个源区只配一个背景区。
old = compute_flux_density(str(cube), str(src), str(bg))
assert len(old) == 3
x, y = images[0].data, images[1].data
np.testing.assert_allclose(cal_ratio_simple(x, y)[0], 2/3)
np.testing.assert_allclose(cal_alpha(x, y, 1., 1.5, mode="subtract")[0], -1)

# 已知圆波束增益时，检验 K 到 Jy/beam 的往返。
gain = compute_Tb2Jy(1*u.GHz, 20*u.arcsec)
temperature = image()
temperature.data *= gain
temperature.header["BUNIT"] = "K"
temperature.writeto(work/"temperature.fits")
recovered, _ = convert_K2Jy(work/"temperature.fits", gain, work/"jy.fits")
np.testing.assert_allclose(recovered, x)
