from email import header
import matplotlib.pyplot as plt
from astropy.io import fits as pf
import numpy as np
from astropy.wcs import WCS
from reproject import reproject_interp
import sys
from copy import deepcopy
from astropy.io import fits
from astropy.convolution import convolve, convolve_fft, Gaussian2DKernel
from astropy import units as u
import os
import pyregion
from astropy.coordinates import SkyCoord
from reproject.mosaicking import find_optimal_celestial_wcs



def cutout_car_pro(
    hdr, data,
    l0, b0,          # 中心坐标 (deg)
    width, height,  # 角尺度 (deg)
    grid_arcmin=2.0,
    projection='galactic'
):
    """
    CAR 投影 cutout + 重投影（对标 makeMap 方式）
    """
    if grid_arcmin:
        cdelt = grid_arcmin / 60.
    else:
        cdelt = abs(hdr['CDELT1'])

    # image size (odd)
    nx = int(width  / cdelt + 1)
    ny = int(height / cdelt + 1)

    if nx % 2 == 0: nx += 1
    if ny % 2 == 0: ny += 1

    # center pixel
    xc = (nx + 1) / 2.
    yc = (ny + 1) / 2.

    # top-left sky coord
    l0_ul = l0 + cdelt * (nx//2)
    b0_ul = b0 - cdelt * (ny//2)

    # new header
    hdr_new = hdr.copy()
    # 删除第三维：显式移除与第三轴相关的关键字
    for key in ['NAXIS3', 'CTYPE3', 'CRVAL3', 'CRPIX3', 'CDELT3', 'CUNIT3', 'CROTA3']:
        if key in hdr_new:
            del hdr_new[key]
    # 同时删除 PC3_* / CD3_* 这类矩阵关键字
    for key in list(hdr_new.keys()):
        if key.startswith('PC3_') or key.startswith('CD3_'):
            del hdr_new[key]

    hdr_new['NAXIS']  = 2
    hdr_new['NAXIS1'] = nx
    hdr_new['NAXIS2'] = ny

    # lon axis

    hdr_new['CDELT1'] = -cdelt
    hdr_new['CRVAL1'] = l0
    hdr_new['CRPIX1'] = (l0 - l0_ul)/(-cdelt) + 1.
    

    # lat axis (anchor at b=0)
    hdr_new['CDELT2'] = cdelt
    hdr_new['CRVAL2'] = 0.0
    hdr_new['CRPIX2'] = (0.0 - b0_ul)/cdelt + 1.
    if projection.lower() == 'galactic':
        hdr_new['CTYPE1'] = 'GLON-CAR'
        hdr_new['CTYPE2'] = 'GLAT-CAR'

    # WCS
    wcs_in  = WCS(hdr).celestial
    wcs_out = WCS(hdr_new).celestial

    # reproject
    data_new, footprint = reproject_interp(
        (data, wcs_in),
        wcs_out,
        shape_out=(ny, nx),
    )

    return data_new, hdr_new

def update_beam(hdr, bmaj=None, bmin=None, bpa=None, bunit=None):
    hdr_new = {}
    hdr_new['BMAJ'] = bmaj
    hdr_new['BMIN'] = bmin
    hdr_new['BPA']  = bpa
    hdr_new['BUNIT'] = bunit
    hdr.update({key: value for key, value in hdr_new.items() if value is not None})
    return hdr


def update_hdr2car(inf, ouf, bmaj=None, bmin=None, bpa=None, hunit=None):
    """
    读取 FITS 文件，将投影方式从 ARC 修改为 CAR，
    并重置参考点到 GLAT=0 以符合 CAR 投影标准。
    """

    with pf.open(inf) as hdul:

        try:
            # 检查是否有第2个HDU且有数据
            if len(hdul) > 1 and hdul[1].data is not None:
                hdu = hdul[1]
            else:
                hdu = hdul[0]
        except IndexError:
            hdu = hdul[0]

        hdr = hdu.header
        data = np.squeeze(hdu.data).astype(float)

        wcs = WCS(hdr).celestial
        if wcs.wcs.ctype[0][:3] == 'RA-' or wcs.wcs.ctype[1][:3] == 'DEC-':
            print(f"Equatorial coordinates detected in {inf}, updating to CAR projection.")
            hdr['CTYPE1'] = 'RA---CAR'
            hdr['CTYPE2'] = 'DEC--CAR'
        elif wcs.wcs.ctype[0][:3] == 'GLON' or wcs.wcs.ctype[1][:3] == 'GLAT':
            print(f"Galactic coordinates detected in {inf}, updating to CAR projection.")
            hdr['CTYPE1'] = 'GLON-CAR'
            hdr['CTYPE2'] = 'GLAT-CAR'

        # 获取原始参考值
        crval2_o = hdr['CRVAL2']
        crpix2_o = hdr['CRPIX2']

        # 计算 GLAT=0 对应的新像素坐标 (CRPIX2)
        # 公式：New_Pix = (Target_Val - Old_Ref_Val) / Delta + Old_Ref_Pix
        if 'CDELT2' in hdr:
            delta = hdr['CDELT2']
        elif 'CD2_2' in hdr: # 兼容某些旧格式
            delta = hdr['CD2_2']
        else:
            raise ValueError(f"Header in {inf} missing CDELT2 or CD2_2")

        crpix2_n = (0. - crval2_o) / delta + crpix2_o

        # 更新 Header：参考点设为 0 度
        hdr['CRVAL2'] = 0.
        hdr['CRPIX2'] = crpix2_n
        if bmaj is not None or bmin is not None or bpa is not None or hunit is not None:
            hdr = update_beam(hdr, bmaj, bmin, bpa, hunit)


        if ouf is not None:
            pf.writeto(ouf, data, hdr, overwrite=True)
            print(f"Processed: {inf} -> {ouf}")
        return data, hdr






def get_beam_from_header(header):
    """
    从 Header 中读取 BMAJ, BMIN, BPA 并返回带单位的 Quantity
    """
    try:
        # FITS 标准中 BMAJ/BMIN 通常是度 (deg)
        if 'BMAJ' in header and 'BMIN' in header:
            bmaj = header['BMAJ'] * u.deg
            bmin = header['BMIN'] * u.deg
            bpa = header.get('BPA', 0.0) * u.deg
            return bmaj, bmin, bpa
        else:
            return None
    except Exception as e:
        print(f"Warning reading beam: {e}")
        return None


# --- 2. 核心处理函数 ---


