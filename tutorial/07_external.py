"""可选工具。BANE 估计逐通道背景，MontagePy 对重叠图做背景匹配。"""
from importlib.util import find_spec
import shutil
import numpy as np
from astropy.io import fits
from _demo import image, workspace
from radioastro.image import build_cube_from_list
from radioastro.montage import run_mosaic
from radioastro.spectral_index import subtract_bane_background


def main():
    work = workspace("external")
    if shutil.which("BANE"):
        rng = np.random.default_rng(12)
        files = []
        for nu in [1e9, 2e9]:
            plane = image(nu, size=256)
            plane.data += .1 + rng.normal(0, .002, plane.shape)
            files.append(work/f"{nu}.fits")
            plane.writeto(files[-1])
        build_cube_from_list(files, [1e9, 2e9]).writeto(work/"cube.fits")
        subtract_bane_background(work/"cube.fits", work/"clean.fits", background_file=work/"bg.fits")
        np.testing.assert_allclose(np.nanmedian(fits.getdata(work/"bg.fits")), .1, atol=.01)
    else:
        print("跳过 BANE。请安装 AegeanTools。")

    if find_spec("MontagePy"):
        paths = [work/"left.fits", work/"right.fits"]
        for path, ra in zip(paths, [180., 180.03]):
            image(ra=ra).writeto(path)
        run_mosaic(paths, work/"field", workdir=work/"montage")
        assert np.isfinite(fits.getdata(work/"field_mosaic_corrected.fits")).any()
    else:
        print("跳过 MontagePy。请安装 mosaic 扩展。")


if __name__ == "__main__":
    main()
