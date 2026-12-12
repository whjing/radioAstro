"""生成配对 Q/U 文件，先建方，再运行外部 RM-Tools。"""
import shutil
import numpy as np
import yaml
from astropy.io import fits
from _demo import image, workspace
from radioastro.cli import main
from radioastro.legacy_cube import make_cube

work = workspace("rm")
bands = []
for i, mhz in enumerate([1000, 1200, 1500, 1800, 2000]):
    stem = f"band{i}"
    bands.append(dict(stem=stem, frequency_hz=mhz*1e6, status="ok"))
    for stokes in "qu":
        # Q=U=1 在所有频率保持不变，预期峰值在零法拉第深度。
        hdu = image(mhz*1e6)
        hdu.data[:] = 1.
        hdu.header.update(CTYPE3="FREQ", CRVAL3=mhz*1e6, CRPIX3=1., CDELT3=1., CUNIT3="Hz")
        hdu.header["WCSAXES"] = 3
        hdu.data = hdu.data[None, :, :]
        hdu.writeto(work/f"{stem}.{stokes}.image.fits")
        if stokes == "q" and i < 2:
            hdu.writeto(work/f"old.{mhz}.q.image.fits")

make_cube(work/"old", "q", work/"legacy.fits", 20, 5, 1000, 1200, 200)
(work/"bands.yaml").write_text(yaml.safe_dump(bands))
config = work/"config.yaml"
config.write_text(yaml.safe_dump({
    "log_dir": "logs",
    "cube": dict(manifest="bands.yaml", output="cubes", beam_arcsec=20, grid_arcsec=5),
    "rm": dict(phi_max=500, phi_step=10),
}))
main(["beam-report", "--pattern", str(work/"band*.q.image.fits"), "--output", str(work/"beams.png")])
args = ["rm3d-pipeline", "--config", str(config), "--action"]
main([*args, "cube"])
assert fits.getdata(work/"cubes/q.fits").shape == (5, 64, 64)
if shutil.which("rmsynth3d"):
    main([*args, "rmsynth"])
    np.testing.assert_allclose(fits.getdata(work/"cubes/FDF_peakRM.fits"), 0., atol=1e-5)
else:
    print("跳过 RM 合成。安装 rm 扩展后重新运行。")
