import numpy as np
from astropy.io import fits as pf

from .pol_tools import update_beam

def convert_K2Jy(file_K, TB_S, file_Jy, bmaj=None, bmin=None, bpa=None):
    """将 TB 转换为 Jy/beam"""
    with pf.open(file_K) as h:
        data_k = np.squeeze(h[0].data).astype(float)
        hdr_o = h[0].header

    data_Jy = data_k / TB_S
    hdr_new = hdr_o.copy()
    if bmaj is not None or bmin is not None or bpa is not None:
        hdr_new = update_beam(hdr_new, bmaj, bmin, bpa, bunit='Jy/beam')
    pf.writeto(file_Jy, data_Jy, hdr_new, overwrite=True)
    return data_Jy, hdr_new


