"""
RadioAstro - image.py
Spatial and structural manipulation of 2D/3D FITS files.
"""

import warnings
from typing import Union, List, Tuple
import numpy as np

from astropy.io import fits
from astropy.wcs import WCS
from astropy.nddata import Cutout2D, block_reduce
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.utils.exceptions import AstropyWarning
from astropy.convolution import convolve, convolve_fft, Gaussian2DKernel

from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs, reproject_and_coadd
from radio_beam import Beam, Beams

# 引入你的内部工具 (假设这两个模块已经按照我们之前的讨论建立)
from .log import logger
from .utils import ensure_hdu
from pathlib import Path
from tqdm import tqdm

import numpy as np
from typing import Union
from pathlib import Path
from astropy.io import fits



warnings.simplefilter('ignore', category=AstropyWarning)

def flux_scale(data: np.ndarray, beam_old: Beam, beam_new: Beam) -> np.ndarray:
    """
    调整 Jy/beam 流量以守恒面源亮度。
    New = Old * (Area_New / Area_Old)
    """
    area_old = beam_old.sr
    area_new = beam_new.sr
    factor = (area_new / area_old).decompose().value
    return data * factor

def get_beam_bintable(hdulist):
            # 1. 首先尝试 CASA 的标准命名
            if 'CASAMBS' in hdulist:
                return hdulist['CASAMBS']
            
            # 2. 如果没有叫 CASAMBS，遍历所有扩展，寻找包含 BMAJ, BMIN, BPA 列的 BinTableHDU
            for ext_hdu in hdulist:
                if isinstance(ext_hdu, fits.BinTableHDU):
                    col_names = [col.name.upper() for col in ext_hdu.columns]
                    if all(k in col_names for k in ['BMAJ', 'BMIN', 'BPA']):
                        return ext_hdu
                        
            raise ValueError("在 FITS 文件中没有找到包含多波束信息的扩展表 (如 'CASAMBS')。")

def calc_kernel_sigma(current_beam, target_beam, pixel_scale):
    """
    计算卷积所需的 Gaussian Kernel Sigma (像素单位)
    所有输入必须是 astropy Quantity
    """
    # 解包并确保单位统一 (统一转为 arcsec 计算)
    bmaj_curr, bmin_curr = current_beam[0].to(u.arcsec), current_beam[1].to(u.arcsec)
    bmaj_targ, bmin_targ = target_beam[0].to(u.arcsec), target_beam[1].to(u.arcsec)
    pix_scale = pixel_scale.to(u.arcsec)

    # 检查目标分辨率是否合法
    if bmaj_targ < bmaj_curr or bmin_targ < bmin_curr:
        print(f"Warning: Target ({bmaj_targ:.2f}) < Current ({bmaj_curr:.2f}). No Convolving applied.")
        return 0, 0

    # 转换因子：FWHM -> Sigma (FWHM = 2.355 * Sigma)
    # sigma_physical = sqrt(target^2 - current^2) / 2.355
    sigma_phys_x = np.sqrt(bmaj_targ**2 - bmaj_curr**2) / 2.355
    sigma_phys_y = np.sqrt(bmin_targ**2 - bmin_curr**2) / 2.355

    # 转换为像素单位 (无量纲)
    sigma_pix_x = (sigma_phys_x / pix_scale).value
    sigma_pix_y = (sigma_phys_y / pix_scale).value
    
    return sigma_pix_x, sigma_pix_y


def do_smooth(data, sigma_x, sigma_y, method='fft'):
    """执行平滑卷积"""
    if sigma_x <= 0 and sigma_y <= 0:
        return data

    kernel = Gaussian2DKernel(x_stddev=sigma_x, y_stddev=sigma_y)
    
    if method == 'fft':
        return convolve_fft(data, kernel, boundary='fill', fill_value=np.nan)
    elif method == 'direct':
        return convolve(data, kernel, boundary='extend')
    else:
        raise ValueError("Method must be 'fft' or 'direct'")

def do_regrid(data, header_in, header_template):
    wcs_t = WCS(header_template).celestial
    wcs_o = WCS(header_in).celestial

    data_n, footprint = reproject_interp(
        (data, wcs_o),
        wcs_t,
        shape_out=(header_template['NAXIS2'], header_template['NAXIS1']),
        return_footprint=True,
    )
    # pf.writeto("test.fits", data_n, hdr_n, overwrite = True)
    return data_n, header_template


def smooth_and_regrid(
    input_data: Union[str, Path, fits.PrimaryHDU, fits.HDUList], 
    target_beam: Beam, 
    template_hdu: Union[str, fits.PrimaryHDU] = None,
    units: str = 'Jy/beam',
    beam_mode: str = 'single',    # 可选: 'single', 'multi'
    output_file: str = None         
) -> fits.PrimaryHDU:
    """
    统一的 2D/3D 平滑与重投影工具。
    支持 3D Cube 逐通道平滑，并提供两种波束读取策略 beam_mode：
    - 'single': 使用 Primary Header 中的单一波束。
    - 'multi': 从 FITS 的 BINTABLE 扩展（如 CASAMBS）读取逐通道波束。
    """
    
    hdu_in = ensure_hdu(input_data)
    data = hdu_in.data.copy()
    header = hdu_in.header.copy()
    
    # 压平操作，确保空间处理时只有 2D/3D
    data = np.squeeze(data)
    n_dim = data.ndim
    
    # 获取像素尺度并进行单位兼容性处理
    pix_scales = WCS(header).proj_plane_pixel_scales()
    pix_scale = pix_scales[0]
    if not hasattr(pix_scale, 'unit'):
        pix_scale = pix_scale * u.deg  # 兼容 Astropy 原生返回 ndarray 的情况
        
    logger.info(f"Pixel Scale: {pix_scale.to(u.arcsec):.2f} per pixel") 
    logger.info(f"Target Beam: {target_beam.major.to(u.arcsec):.2f} x {target_beam.minor.to(u.arcsec):.2f}")

    # ==========================================
    # 步骤 1: 解析当前波束信息
    # ==========================================
    current_beams = []
    
    if beam_mode == 'single' or n_dim == 2:
        base_beam = Beam.from_fits_header(header)
        current_beams = [base_beam] * (data.shape[0] if n_dim == 3 else 1)
        logger.info(f"Mode: Single Beam -> {base_beam.major.to(u.arcsec):.2f} x {base_beam.minor.to(u.arcsec):.2f}")
        
    elif beam_mode == 'multi':
        if isinstance(input_data, fits.HDUList):
            beam_table = get_beam_bintable(input_data)
            current_beams = Beams.from_fits_bintable(beam_table)
        elif isinstance(input_data, (str, Path)):
            with fits.open(input_data) as hdul:
                beam_table = get_beam_bintable(hdul)
                current_beams = Beams.from_fits_bintable(beam_table)
        else:
            raise TypeError("For 'multi', input_data must be a file path or HDUList to access extensions.")
    else:
        raise ValueError(f"Unknown beam_mode: {beam_mode}")

    if n_dim == 3 and len(current_beams) != data.shape[0]:
        raise ValueError(f"Number of beams ({len(current_beams)}) does not match data channels ({data.shape[0]}).")

    # ==========================================
    # 步骤 2: 执行平滑操作 (Convolving & Flux Scaling)
    # ==========================================
    if n_dim == 2:
        logger.debug("Executing 2D Convolving...")
        current_beam = current_beams[0]
        try:
            convol_beam = target_beam.deconvolve(current_beam)
            kernel = convol_beam.as_kernel(pix_scale)
            smoothed_data = convolve_fft(data, kernel, preserve_nan=True)
            if units.lower() == 'jy/beam':
                smoothed_data = flux_scale(smoothed_data, current_beam, target_beam)
        except ValueError as e:
            logger.error(f"2D Convolving aborted: {e}")
            raise e

    elif n_dim == 3:
        n_channels = data.shape[0]
        logger.debug(f"Executing 3D Convolving across {n_channels} channels...")
        smoothed_data = np.zeros_like(data)
        
        # [性能优化]: 如果是 single 模式，提前在循环外计算因子和高斯核
        if beam_mode == 'single':
            current_beam = current_beams[0]
            convol_beam = target_beam.deconvolve(current_beam)
            kernel = convol_beam.as_kernel(pix_scale)
            flux_factor = (target_beam.sr / current_beam.sr).decompose().value if units.lower() == 'jy/beam' else 1.0

        for chan in tqdm(range(n_channels), desc="Convolving channels"):
            if np.isnan(data[chan]).all():
                smoothed_data[chan] = data[chan]
                continue
            
            if beam_mode == 'single':
                # 直接使用外部计算好的核与因子，避免重复调用开销
                smoothed_data[chan] = convolve_fft(data[chan], kernel, preserve_nan=True)
                if units.lower() == 'jy/beam':
                    smoothed_data[chan] *= flux_factor
            else:
                # multi 模式必须逐层计算
                current_beam = current_beams[chan]
                try:
                    convol_beam = target_beam.deconvolve(current_beam)
                    kernel = convol_beam.as_kernel(pix_scale)
                except ValueError as e:
                    logger.warning(f"Channel {chan} Convolving skipped: {e}")
                    smoothed_data[chan] = data[chan]
                    continue
                
                smoothed_data[chan] = convolve_fft(data[chan], kernel, preserve_nan=True)
                if units.lower() == 'jy/beam':
                    smoothed_data[chan] = flux_scale(smoothed_data[chan], current_beam, target_beam)

    # ==========================================
    # 步骤 3: 重投影 (Reprojection) - 必须在维度恢复之前进行
    # ==========================================
    if template_hdu is not None:
        logger.info("Reprojecting to template WCS...")
        hdu_temp = ensure_hdu(template_hdu)
        target_wcs = WCS(hdu_temp.header).celestial
        shape_out = (hdu_temp.header['NAXIS2'], hdu_temp.header['NAXIS1'])
        
        # 此时的 smoothed_data 依然是纯净的 2D/3D (没有烦人的 STOKES 等长度为 1 的轴)
        if smoothed_data.ndim == 3:
            regrid_data = np.zeros((smoothed_data.shape[0], shape_out[0], shape_out[1]))
            for chan in tqdm(range(smoothed_data.shape[0]), desc="Reprojecting channels"):
                regrid_data[chan], _ = reproject_interp((smoothed_data[chan], WCS(header).celestial), target_wcs, shape_out=shape_out)
        else:
            regrid_data, _ = reproject_interp((smoothed_data, WCS(header).celestial), target_wcs, shape_out=shape_out)
            
        smoothed_data = regrid_data
        header.update(target_wcs.to_header())
        # 更新 Header 中的物理像素尺寸
        header['NAXIS1'] = shape_out[1]
        header['NAXIS2'] = shape_out[0]

    # ==========================================
    # 步骤 4: Header 清理与原状维度恢复 (Reshape)
    # ==========================================
    # 统一写入目标波束，并清理废弃的多波束表指针
    header = target_beam.attach_to_header(header)
    for key in ['CASAMBS', 'BEAMS', 'CASAMBM']:
        if key in header:
            del header[key]

    # 提取原始 Header 定义的理想形状结构
    naxis = header.get('NAXIS')
    expected_shape = tuple(header[f'NAXIS{i}'] for i in range(naxis, 0, -1))
    
    if smoothed_data.shape != expected_shape:
        if smoothed_data.size == np.prod(expected_shape):
            logger.debug(f"Auto-padding dimensions based on header: {smoothed_data.shape} -> {expected_shape}")
            smoothed_data = smoothed_data.reshape(expected_shape)
        else:
            logger.warning(
                f"Cannot auto-reshape! Data size ({smoothed_data.size}) does not match "
                f"Header expected size ({np.prod(expected_shape)})."
            )

    hdu_out = fits.PrimaryHDU(data=smoothed_data, header=header)
    logger.info("Smooth and regrid completed successfully.")

    if output_file:
        hdu_out.writeto(output_file, overwrite=True)
        logger.info(f"Output saved to {output_file}")
        
    return hdu_out


def downsample_cube_z(
    input_data: Union[str, Path, fits.PrimaryHDU, fits.HDUList], 
    target_nchan: int = None, 
    bin_factor: int = None,
    output_file: str = None
) -> fits.PrimaryHDU:
    """
    沿物理 Z 轴 (频率/速度/法拉第深度) 对数据立方体进行均值降采样。
    支持自动识别 Z 轴的 WCS 关键字并精确更新，同时维持原始数据的维度结构 (如 4D 补全)。
    
    参数:
    - target_nchan: 目标通道数 (必须能被原始通道数整除)
    - bin_factor: 合并因子 (与 target_nchan 二选一传入)
    """
    hdu_in = ensure_hdu(input_data)
    data = hdu_in.data.copy()
    header = hdu_in.header.copy()
    
    # 1. 维度压平与校验
    data_sq = np.squeeze(data)
    if data_sq.ndim != 3:
        raise ValueError(f"预期数据包含 3 个有效物理维度，但 squeeze 后得到 {data_sq.ndim}D。")
        
    n_z, n_y, n_x = data_sq.shape
    logger.info(f"Original physical dimensions: {data_sq.shape} (Z, Y, X)")
    
    # 2. 计算并校验合并因子
    if target_nchan is not None:
        if n_z % target_nchan != 0:
            raise ValueError(f"原始通道数 ({n_z}) 无法被目标通道数 ({target_nchan}) 整除！")
        factor = n_z // target_nchan
    elif bin_factor is not None:
        if n_z % bin_factor != 0:
            raise ValueError(f"原始通道数 ({n_z}) 无法被合并因子 ({bin_factor}) 整除！")
        factor = bin_factor
        target_nchan = n_z // factor
    else:
        raise ValueError("必须提供 target_nchan 或 bin_factor 之一。")
        
    logger.info(f"Binning factor: {factor} (Reducing from {n_z} to {target_nchan} channels)")

    # 3. 执行降采样 (利用 Reshape 加速均值计算)
    reshaped_data = data_sq.reshape(target_nchan, factor, n_y, n_x)
    binned_data = np.nanmean(reshaped_data, axis=1)

    # ==========================================
    # 步骤 4: 动态识别 Z 轴并更新 WCS (最核心的物理逻辑)
    # ==========================================
    z_axis_idx = None
    naxis_total = header.get('NAXIS')
    
    # 通过匹配维度长度和排除空间轴，动态找到对应的 NAXISi
    for i in range(1, naxis_total + 1):
        if header.get(f'NAXIS{i}') == n_z:
            ctype = header.get(f'CTYPE{i}', '').upper()
            # 排除空间轴 RA/DEC，剩下的长度匹配的轴就是 Z 轴 (FREQ/VELO/FDEP)
            if 'RA' not in ctype and 'DEC' not in ctype:
                z_axis_idx = i
                break
                
    if z_axis_idx is None:
        logger.warning("无法在 Header 中精准定位 Z 轴索引，默认使用 NAXIS3。")
        z_axis_idx = 3
        
    z_ctype = header.get(f'CTYPE{z_axis_idx}', 'UNKNOWN')
    logger.info(f"Identified Z-axis at FITS NAXIS{z_axis_idx} (Type: {z_ctype})")

    # 精确更新 WCS 关键字
    header[f'NAXIS{z_axis_idx}'] = target_nchan
    
    # 更新通道宽度 (CDELT) -> 放大 factor 倍
    if f'CDELT{z_axis_idx}' in header:
        header[f'CDELT{z_axis_idx}'] *= factor
        
    # 【算法优化】：严格的 WCS 参考像素坐标变换公式
    # 相比于手动计算频率偏移修改 CRVAL，直接缩放 CRPIX 在数学上绝对不会产生舍入累积误差
    if f'CRPIX{z_axis_idx}' in header:
        old_crpix = header[f'CRPIX{z_axis_idx}']
        # 公式推导: 新网格的像素中心对应旧网格的几何中心
        header[f'CRPIX{z_axis_idx}'] = (old_crpix - 0.5) / factor + 0.5

    header.add_history(f"Downsampled Z-axis ({z_ctype}) from {n_z} to {target_nchan} (factor {factor})")

    # ==========================================
    # 步骤 5: Header 清理与原状维度恢复 (Reshape)
    # ==========================================
    expected_shape = tuple(header[f'NAXIS{i}'] for i in range(naxis_total, 0, -1))
    
    if binned_data.shape != expected_shape:
        if binned_data.size == np.prod(expected_shape):
            logger.debug(f"Auto-padding dimensions based on header: {binned_data.shape} -> {expected_shape}")
            binned_data = binned_data.reshape(expected_shape)
        else:
            logger.warning(
                f"Cannot auto-reshape! Data size ({binned_data.size}) does not match "
                f"Header expected size ({np.prod(expected_shape)})."
            )

    hdu_out = fits.PrimaryHDU(data=binned_data, header=header)
    logger.info("Downsampling completed successfully.")

    if output_file:
        hdu_out.writeto(output_file, overwrite=True)
        logger.info(f"Output saved to {output_file}")
        
    return hdu_out

# AI version

# =============================================================================
# 2. 图像裁剪 (Cropping 2D & 3D)
# =============================================================================

def crop_fits_2d(hdu: fits.PrimaryHDU, 
                 position: SkyCoord, 
                 size: Union[u.Quantity, Tuple[u.Quantity, u.Quantity]]) -> fits.PrimaryHDU:
    """
    根据天球坐标和视场大小裁剪 2D FITS，并自动更新 WCS。
    """
    wcs = WCS(hdu.header).celestial
    cutout = Cutout2D(hdu.data, position, size, wcs=wcs)
    
    new_header = hdu.header.copy()
    new_header.update(cutout.wcs.to_header())
    
    return fits.PrimaryHDU(data=cutout.data, header=new_header)

def crop_fits_3d_spectral(hdu: fits.PrimaryHDU, 
                          chan_start: int, 
                          chan_end: int) -> fits.PrimaryHDU:
    """
    对 3D Cube 进行频段裁剪 (基于通道索引)。
    注：同时对空间和频段裁剪时，建议先切频段，再遍历层切空间。
    """
    data = hdu.data[chan_start:chan_end, :, :]
    wcs = WCS(hdu.header)
    
    # 使用 WCS slicing 自动更新头文件
    new_wcs = wcs[chan_start:chan_end, :, :]
    new_header = hdu.header.copy()
    new_header.update(new_wcs.to_header())
    
    return fits.PrimaryHDU(data=data, header=new_header)

# =============================================================================
# 3. 降采样 (Downsampling)
# =============================================================================

def downsample_fits(hdu: fits.PrimaryHDU, factor: int) -> fits.PrimaryHDU:
    """
    对 2D 图像进行空间降采样，同时保持 WCS 准确。
    默认采用块平均 (mean)。
    """
    data = hdu.data
    # 仅降采样空间维度 (如果数据带有 stokes 或 freq 退化轴，这里需去除)
    if data.ndim > 2:
        data = np.squeeze(data)
        
    reduced_data = block_reduce(data, factor, func=np.nanmean)
    
    # 更新 WCS: 像素变大 factor 倍，参考点也要对应平移
    wcs = WCS(hdu.header).celestial
    new_wcs = wcs[::factor, ::factor]
    
    new_header = hdu.header.copy()
    new_header.update(new_wcs.to_header())
    
    return fits.PrimaryHDU(data=reduced_data, header=new_header)

# =============================================================================
# 4. 重投影与对齐 (Reprojection)
# =============================================================================

def reproject_to_template(hdu_in: fits.PrimaryHDU, 
                          hdu_template: fits.PrimaryHDU, 
                          shape_out: tuple = None, 
                          return_footprint: bool = False) -> fits.PrimaryHDU:
    """
    以模板 FITS 的 WCS 为基准，对输入文件进行重投影。
    适用于比较多波段数据（如 ASKAP vs MeerKAT）。
    """
    template_wcs = WCS(hdu_template.header)
    if shape_out is None:
        shape_out = hdu_template.data.shape
        
    # 执行插值重投影 (针对连续谱连续图像使用 interp，针对 mask 可使用 exact)
    array_reprojected, footprint = reproject_interp(hdu_in, template_wcs, shape_out=shape_out)
    
    new_header = hdu_template.header.copy()
    # 保留输入图像的物理单位和波束信息
    for key in ['BUNIT', 'BMAJ', 'BMIN', 'BPA']:
        if key in hdu_in.header:
            new_header[key] = hdu_in.header[key]
            
    new_hdu = fits.PrimaryHDU(data=array_reprojected, header=new_header)
    
    if return_footprint:
        return new_hdu, footprint
    return new_hdu

# =============================================================================
# 5. 波束平滑 (Convolving)
# =============================================================================

def smooth_to_beam(hdu: fits.PrimaryHDU, target_beam: Beam) -> fits.PrimaryHDU:
    """
    将 FITS 图像平滑到指定的目标分辨率（Target Beam）。
    自动计算反卷积核并执行 FFT 卷积。
    """
    current_beam = Beam.from_fits_header(hdu.header)
    
    try:
        # 计算需要额外平滑的高斯核
        convol_beam = target_beam.deconvolve(current_beam)
    except ValueError as e:
        raise ValueError(f"目标波束 ({target_beam}) 小于当前波束 ({current_beam})，无法平滑！") from e

    # 获取卷积核矩阵
    pix_scale = WCS(hdu.header).proj_plane_pixel_scales()[0]
    kernel = convol_beam.as_kernel(pix_scale)
    
    # 忽略边界效应导致的 NaN
    smoothed_data = convolve_fft(hdu.data, kernel, preserve_nan=True)
    
    new_header = hdu.header.copy()
    new_header = target_beam.attach_to_header(new_header)
    
    return fits.PrimaryHDU(data=smoothed_data, header=new_header)

def align_and_smooth_to_template(hdu_in: fits.PrimaryHDU, 
                                 hdu_template: fits.PrimaryHDU) -> fits.PrimaryHDU:
    """
    一步到位：先将目标图像重投影到模板，再将其平滑到与模板相同的分辨率。
    这是在做“谱指数计算”和“T-T plot”前必须的预处理步骤。
    """
    target_beam = Beam.from_fits_header(hdu_template.header)
    # 1. 统一分辨率 (先平滑再投影通常物理上更严谨，避免插值引入的别名效应)
    hdu_smoothed = smooth_to_beam(hdu_in, target_beam)
    # 2. 统一坐标网格
    hdu_aligned = reproject_to_template(hdu_smoothed, hdu_template)
    
    return hdu_aligned

# =============================================================================
# 6. Cube 拼接与 Mosaic (Combining)
# =============================================================================

def build_cube_from_list(fits_list: List[str], 
                         freq_list_hz: List[float]) -> fits.PrimaryHDU:
    """
    将一系列 2D FITS 文件（需具备相同的 WCS 和 shape）拼接成一个 3D Cube。
    适用于将多个 RM-synthesis 频段的单通道图像整合成数据块。
    """
    # 以第一个文件为基准
    base_hdu = fits.open(fits_list[0])[0]
    base_wcs = WCS(base_hdu.header).celestial
    ny, nx = base_hdu.data.shape
    nz = len(fits_list)
    
    cube_data = np.zeros((nz, ny, nx), dtype=np.float32)
    
    for i, file_path in enumerate(fits_list):
        with fits.open(file_path) as hdul:
            cube_data[i, :, :] = np.squeeze(hdul[0].data)
            
    # 构建新的 3D Header
    new_header = base_wcs.to_header()
    new_header['CTYPE3'] = 'FREQ'
    new_header['CRPIX3'] = 1.0
    new_header['CRVAL3'] = freq_list_hz[0]
    
    if nz > 1:
        new_header['CDELT3'] = freq_list_hz[1] - freq_list_hz[0]
    else:
        new_header['CDELT3'] = 1.0
        
    new_header['CUNIT3'] = 'Hz'
    
    # 继承波束等关键信息
    for key in ['BUNIT', 'BMAJ', 'BMIN', 'BPA']:
        if key in base_hdu.header:
            new_header[key] = base_hdu.header[key]
            
    return fits.PrimaryHDU(data=cube_data, header=new_header)

def make_mosaic(fits_list: List[str]) -> fits.PrimaryHDU:
    """
    将包含不同天区、存在重叠区域的 FITS 列表拼接成一张无缝全景图 (Mosaic)。
    此函数能自动寻找最优的投影中心和边界。
    """
    # 读取所有 HDU
    hdus = [fits.open(f)[0] for f in fits_list]
    
    # 寻找最佳参考 WCS 和 Shape
    wcs_out, shape_out = find_optimal_celestial_wcs(hdus)
    
    # 执行重投影与合并 (自动处理 NaN 和重叠像素的权重加和)
    array, footprint = reproject_and_coadd(hdus, wcs_out, shape_out=shape_out, 
                                           reproject_function=reproject_interp)
                                           
    header_out = wcs_out.to_header()
    # 尝试从第一个文件继承波束参数，前提是假设所有图的 Beam 相同
    base_header = hdus[0].header
    for key in ['BUNIT', 'BMAJ', 'BMIN', 'BPA']:
        if key in base_header:
            header_out[key] = base_header[key]
            
    return fits.PrimaryHDU(data=array, header=header_out)
