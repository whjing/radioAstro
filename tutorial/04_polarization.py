"""检查偏振角、去偏振比和双频旋转量度的单位。"""
import numpy as np
from astropy import units as u
from astropy.io import fits
from _demo import image, workspace
from radioastro import get_pi_pa
from radioastro.polarimetry import (
    compute_dp, get_rm, make_faraday_moment, model_depolarization,
    transPA_astropy, transPA_fits_ai,
)

work = workspace("polarization")
q, stokes_u = image(), image()
q.data *= 3
stokes_u.data *= 4
q.writeto(work/"q.fits")
stokes_u.writeto(work/"u.fits")
pi, pa = get_pi_pa(work/"q.fits", work/"u.fits", work/"pi.fits", work/"pa.fits")
np.testing.assert_allclose([pi[32,32], pa[32,32]], [5., 26.56505118])
print("中心位置与偏振角修正量", transPA_astropy(180., 30., mode="eq2gal"))
qr, ur = transPA_fits_ai(q.data, stokes_u.data, header_src=q.header, mode="eq2gal")
np.testing.assert_allclose(np.hypot(qr, ur), pi)

# 构造 PA = RM × λ²，选取小角差，避免跨过 180 度的歧义。
hi, lo = 2*u.GHz, 1*u.GHz
for name, nu in [("hi", hi), ("lo", lo)]:
    angle = np.rad2deg(10 * nu.to_value(u.m, equivalencies=u.spectral())**2)
    fits.writeto(work/f"{name}.fits", np.full((4, 4), angle))
rm, _ = get_rm(work/"hi.fits", work/"lo.fits", hi, lo, work/"rm.fits")
np.testing.assert_allclose(rm, 10)
np.testing.assert_allclose(compute_dp(1., 2., 2., 1., beta=-1), 1.)
print("平板模型去偏振比", model_depolarization(10., 1e9, 2e9))

# 两个等强峰位于 10 和 12 rad/m²，强度加权中心为 11。
header = image().header.copy()
header.update(CTYPE3="FDEP", CRPIX3=1., CRVAL3=10., CDELT3=2.)
profiles = np.broadcast_to(np.array([4., 4., 0.])[:, None, None], (3, 8, 8))
fits.writeto(work/"faraday.fits", profiles, header)
make_faraday_moment(work/"faraday.fits", work/"mom", sigma=1.)
np.testing.assert_allclose(fits.getdata(work/"mom_M1.fits"), 11.)
