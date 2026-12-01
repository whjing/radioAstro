#!/usr/bin/env python
"""
Convert HEALPix FITS files to image FITS files in Cartesian projection.
"""

import sys
import numpy as np
from astropy.io import fits as pf
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy_healpix import HEALPix
from astropy.coordinates import Galactic

def healpix_to_cartesian(infile, outfile=None, column='I_STOKES', grid_res=0.05):
    """
    将 HEALPix 数据重投影为笛卡尔投影的 2D 图像。
    
    参数:
    infile   : str, 输入的 HEALPix FITS 文件路径
    outfile  : str, 输出的 FITS 文件路径 (默认自动生成)
    column   : str, 要提取的数据列名 (如 'I_STOKES', 'Q_STOKES')
    grid_res : float, 笛卡尔网格的像素分辨率 (度)
    """
    
    # 如果未指定输出文件名，则基于输入文件名和列名自动生成
    if outfile is None:
        if infile.endswith('.fits'):
            outfile = infile.replace('.fits', f'_{column}_car.fits')
        else:
            outfile = f"{infile}_{column}_car.fits"

    print(f"Reading file: {infile}")
    
    with pf.open(infile) as hdul:
        # HEALPix 数据通常在扩展 1 中
        hdr_in = hdul[1].header
        data_table = hdul[1].data
        
        # 检查指定的列名是否存在
        colnames = data_table.dtype.names
        if column not in colnames:
            raise ValueError(f"Column '{column}' not found. Available columns are: {colnames}")
        
        # ==========================================
        # 核心 BUG 修复区：使用 .ravel() 展平数据
        # 应对 TFORM='1024E' 这种被打包成 (N_rows, M_elements) 的数据
        # ==========================================
        data = data_table[column].ravel()
        
        # 动态获取 NSIDE 和 ORDERING 参数，而不是写死
        nside = hdr_in.get('NSIDE', 512)
        ordering = hdr_in.get('ORDERING', 'RING').strip()
        
    print(f"Loaded column '{column}' successfully.")
    print(f"Data shape flattened to {data.shape} (NSIDE={nside}, ORDERING={ordering})")

    # 根据传入的网格分辨率动态计算 M 和 N
    M = int(np.round(360.0 / grid_res)) + 1
    N = int(np.round(180.0 / grid_res)) + 1

    lon = np.linspace(180., -180., M) * u.deg
    lat = np.linspace(-90., 90., N) * u.deg

    print(f"Generating coordinate grid ({M} x {N} pixels)...")
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    coords = SkyCoord(lon_grid.ravel(), lat_grid.ravel(), frame='galactic')

    # 初始化 HEALPix 对象
    hp = HEALPix(nside=nside, order=ordering, frame=Galactic())

    print("Interpolating data. This might take a moment...")
    data_out_0 = hp.interpolate_bilinear_skycoord(coords, data)
    data_out = data_out_0.reshape((lat.size, lon.size))

    # 构建新的 FITS Header
    hdr_out = pf.Header({ 
        'SIMPLE': True,
        'BITPIX': -32,
        'NAXIS': 2,
        'NAXIS1': lon.size,
        'NAXIS2': lat.size,
        'CDELT1': -grid_res,
        'CRVAL1': 0.0,
        'CRPIX1': (1 + M) // 2,
        'CTYPE1': 'GLON-CAR',
        'CDELT2': grid_res,
        'CRPIX2': (1 + N) // 2,
        'CRVAL2': 0.0,
        'CTYPE2': 'GLAT-CAR',
        'EXTEND': True
    })
    if outfile is not None:

        print(f"Writing output to: {outfile}")
        pf.writeto(outfile, data_out, hdr_out, overwrite=True)
    print("Done!")

    return hdr_out, data_out

# ==========================================
# 作为脚本直接运行或导入使用的入口
# ==========================================
if __name__ == "__main__":
    if len(sys.argv) == 1:
        # 交互式输入
        inf = input("Input healpix fits file name: ")
        col = input("Column to extract (default I_STOKES): ") or "I_STOKES"
        healpix_to_cartesian(inf, column=col)
    
    elif len(sys.argv) >= 2:
        # 命令行传参
        inf = sys.argv[1]
        col = sys.argv[2] if len(sys.argv) > 2 else 'I_STOKES'
        healpix_to_cartesian(inf, column=col)