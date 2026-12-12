#%%
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy import units as u
import pyregion
import os
import csv
from os.path import basename



def compute_Tb2Jy(freq, theta_unit):
    '''
    计算增益 G (K/Jy) 的函数
    :param freq: 频率，astropy Quantity，use astropy units (e.g., u.GHz)
    :param theta_unit: 角分辨率，astropy Quantity, use astropy units (e.g., u.arcmin)
    :return: 增益，单位为 K/Jy
    '''
    lamb = freq.to(u.cm, equivalencies=u.spectral())  # 将频率转换为波长
    theta = theta_unit.to(u.arcmin).value  # 将角分辨率转换为弧度
    G = lamb**2 / (2.65 *theta**2)  # 计算增益，单位为K/Jy
    return G.value

def compute_flux_density(fits_path, region_path, bkg_region_path=None, output_file=None, append=False,
                         beam_maj=None, beam_min=None, sys_err_frac=0.1, bkg_mean=None, bkg_rms=None):
    """
    兼容接口。输入为每波束流量密度，输出沿用输入的流量单位，保留两位小数。
    """
    print(f"[INFO] Processing: {basename(fits_path)}")

    from .cube_analysis import read_frequencies

    with fits.open(fits_path) as hdul:
        header = hdul[0].header
        data = np.squeeze(hdul[0].data).astype(np.float64)
        wcs_celestial = WCS(header, hdul).celestial
        if data.ndim not in (2, 3):
            raise ValueError("Expected a 2D image or a frequency cube")
        is_cube = data.ndim == 3
        if 'FREQUENCY' in hdul or header.get('CTYPE3', '').upper().startswith('FREQ'):
            freq_axis = read_frequencies(hdul)
        elif is_cube:
            raise ValueError("Cube requires a frequency axis or FREQUENCY table")
        else:
            freq_axis = [header.get('RESTFRQ', header.get('CRVAL3', 'N/A'))]
        if len(freq_axis) != (len(data) if is_cube else 1):
            raise ValueError("Frequency count does not match the data")
    if bkg_region_path and not os.path.isfile(bkg_region_path):
        raise FileNotFoundError(bkg_region_path)

    # 3. Beam 信息与单位转换
    bmaj = header.get('BMAJ', beam_maj)
    bmin = header.get('BMIN', beam_min)
    if not (bmaj and bmin):
        raise ValueError("[ERROR] FITS header无BMAJ/BMIN，且未手动提供 beam_maj/beam_min。")
        
    beam_area_sr = np.pi / (4 * np.log(2)) * bmaj * bmin
    pixel_area_sr = np.abs(np.linalg.det(wcs_celestial.pixel_scale_matrix)) # in deg
    print(f"[INFO] Beam area: {beam_area_sr}, Pixel area: {pixel_area_sr}")

    pixel_per_beam = pixel_area_sr / beam_area_sr

    # 4. 读取 Region 文件
    src_regions = pyregion.open(region_path)

    # 5. 构建 2D 遮罩环境
    header_2d = wcs_celestial.to_header()
    header_2d['NAXIS1'] = header['NAXIS1']
    header_2d['NAXIS2'] = header['NAXIS2']
    mask_shape = (header['NAXIS2'], header['NAXIS1'])

    results = []

    # 6. 遍历区域与频率提取通量
    for i, reg in enumerate(src_regions):
        # 提取区域名称
        name = reg.attr[1].get('text')
        region_label = name if name else f"region_{i}"
        print(f'{reg.coord_list} {reg.name} {region_label}')
        
        # 逐区域构建像素掩膜。

        # 获取空间 Mask
        src_mask = pyregion.ShapeList([reg]).get_mask(header=header_2d, shape=mask_shape)
        
        bkg_mask = None
        if bkg_region_path and os.path.isfile(bkg_region_path):
            bkg_regions = pyregion.open(bkg_region_path)
            bkg_idx = i if i < len(bkg_regions) else 0
            bkg_mask = pyregion.ShapeList([bkg_regions[bkg_idx]]).get_mask(header=header_2d, shape=mask_shape)

        # 处理维度 (遍历通道)
        channels = range(data.shape[0]) if is_cube else [0]
        for k in channels:
            data_slice = data[k, :, :] if is_cube else data
            freq_val = freq_axis[k] if is_cube else freq_axis[0]
            
            # 源区统计
            src_values = data_slice[src_mask & np.isfinite(data_slice)]
            src_npix = len(src_values)
            if not src_npix:
                continue
            src_sum = np.sum(src_values)
            mean, rms = bkg_mean, bkg_rms
            if bkg_mask is not None and (mean is None or rms is None):
                background = data_slice[bkg_mask & np.isfinite(data_slice)]
                if not len(background):
                    raise ValueError(f"No valid background in region {i}, channel {k}")
                if mean is None:
                    mean = np.mean(background)
                if rms is None:
                    rms = np.std(background)
            src_sum_bgsub = src_sum - src_npix * (0.0 if mean is None else mean)
            int_flux = src_sum * pixel_per_beam
            int_flux_bgsub = src_sum_bgsub * pixel_per_beam
            
            stat_error = (0.0 if rms is None else rms) * np.sqrt(src_npix)
            # 校准误差
            sys_error = abs(int_flux_bgsub) * sys_err_frac
            
            # 3. 总误差 (独立误差的平方和开根号)
            flux_error = np.sqrt(stat_error**2 + sys_error**2)
            # --------------------------

            results.append({
                'File': basename(fits_path),
                'Region': region_label,
                'Frequency_Hz': freq_val if isinstance(freq_val, str) else round(float(freq_val), 2),
                'IntFlux_raw': round(int_flux, 2),
                'IntFlux_bgsub': round(int_flux_bgsub, 2),
                'Flux_Error': round(flux_error, 2),
                'stat_error': round(stat_error, 2),
                'sys_error': round(sys_error, 2),
                'Npix': src_npix,
                # 'Size_arcsec': size_str,
                # 'Area_deg2': round(area_deg2, 2)
            })
            
        print(f"[INFO] 区域 {region_label} 处理完成.")

    # 7. 写入 CSV
    if not results:
        print("[WARN] 未提取到任何有效数据。")
        return

    if output_file:
        file_mode = 'a' if append and os.path.exists(output_file) else 'w'
        with open(output_file, file_mode, newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            if file_mode == 'w':
                writer.writeheader()
            writer.writerows(results)
        print(f"[DONE] 结果已保存至 {output_file}\n")

    return results

    
# %%
