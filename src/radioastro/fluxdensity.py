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
    最全功能的通量提取函数：支持 2D/3D FITS，计算面积、背景扣除、支持不同单位，并输出每个频率通道的结果。
    """
    print(f"[INFO] Processing: {basename(fits_path)}")

    hdu = fits.open(fits_path)[0]
    header = hdu.header
    data = np.squeeze(hdu.data).astype(np.float64) 
    
    # 2. 解析 WCS 和维度
    w = WCS(header)
    wcs_celestial = w.celestial
    is_cube = (data.ndim == 3)
    
    # 解析频率轴
    freq_axis = []
    if is_cube:
        # 寻找频率维度的索引 (通常是第3维，即 WCS 的第3个轴)
        try:
            n_freq = header['NAXIS3']
            crval3 = header['CRVAL3']
            cdelt3 = header.get('CDELT3', header.get('CD3_3', 1.0))
            crpix3 = header['CRPIX3']
            freq_axis = crval3 + (np.arange(n_freq) - (crpix3 - 1)) * cdelt3
            print(f"[INFO] 识别为 3D 数据立方体，共 {n_freq} 个频率通道。")
        except KeyError:
            print("[WARN] 无法从 header 提取频率轴(NAXIS3/CRVAL3)，将退化为索引。")
            freq_axis = np.arange(data.shape[0])
    else:
        # 对于 2D 图像，尝试在 header 中寻找中心频率
        single_freq = header.get('RESTFRQ', header.get('CRVAL3', "N/A"))
        freq_axis = [single_freq]
        print(f"[INFO] 识别为 2D 图像，频率: {single_freq}")

    # 3. Beam 信息与单位转换
    bmaj = header.get('BMAJ', beam_maj)
    bmin = header.get('BMIN', beam_min)
    if not (bmaj and bmin):
        raise ValueError("[ERROR] FITS header无BMAJ/BMIN，且未手动提供 beam_maj/beam_min。")
        
    beam_area_sr = 1.1331 * bmaj * bmin # in deg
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
        name = next((attr[1].strip("{}").strip() for attr in reg.attr[1] if attr[0] == 'text'), None)
        region_label = name if name else f"region_{i}"
        print(f'{reg.coord_list} {reg.name} {region_label}')
        
        # 解析区域几何尺寸
        size_str, area_deg2 = "N/A", 0.0
        if reg.name == 'circle':
            area_deg2 = np.pi * reg.coord_list[2]**2
            size_str = f"{reg.coord_list[2]*3600:.1f}\""
        elif reg.name == 'ellipse':
            area_deg2 = np.pi * reg.coord_list[2] * reg.coord_list[3]
            size_str = f"{reg.coord_list[2]*3600:.1f}\"x{reg.coord_list[3]*3600:.1f}\""
        elif reg.name == 'box':
            area_deg2 = reg.coord_list[2] * reg.coord_list[3]
            size_str = f"{reg.coord_list[2]*3600:.1f}\"x{reg.coord_list[3]*3600:.1f}\""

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
            src_values = np.nan_to_num(src_values, nan=np.nanmean(src_values))
            src_npix = len(src_values)
            if src_npix == 0: continue
            
            if area_deg2 == 0.0: # Fallback 给非标准形状
                area_deg2 = src_npix * ((u.sr.to(u.deg**2, pixel_area_sr)) if isinstance(pixel_area_sr, float) else pixel_area_sr.value)
                size_str = "pixel-based"

            src_sum = np.sum(src_values)

            # 背景统计

            if bkg_mask is not None:
                bkg_values = data_slice[bkg_mask & np.isfinite(data_slice)]
                if len(bkg_values) > 0:
                    if bkg_mean is None:
                        bkg_mean = np.mean(bkg_values)
                        print(f"[INFO] 区域 {region_label} 频率 {freq_val}: 背景均值 = {bkg_mean:.4e}")
                    else:
                        print(f"[INFO] 区域 {region_label} 频率 {freq_val}: 使用预设背景均值 = {bkg_mean:.4e}")
                    if bkg_rms is None:
                        bkg_rms = np.std(bkg_values)
                        print(f"[INFO] 区域 {region_label} 频率 {freq_val}: 背景 RMS = {bkg_rms:.4e}")
                    else:
                        print(f"[INFO] 区域 {region_label} 频率 {freq_val}: 使用预设背景 RMS = {bkg_rms:.4e}")
                else:
                    print(f"[WARN] 区域 {region_label} 频率 {freq_val}: 背景区域无有效像素，跳过背景扣除。")
                    bkg_mean = 0.0
                    bkg_rms = 0.0


            src_sum_bgsub = np.sum(src_values - bkg_mean)
            int_flux = src_sum * pixel_per_beam
            int_flux_bgsub = src_sum_bgsub * pixel_per_beam
            
            # 误差计算
            # 统计误差
            print(f"[INFO] 区域 {region_label} 频率 {freq_val}: 统计误差 = {bkg_rms:.4e} * sqrt({src_npix})")
            stat_error = bkg_rms * np.sqrt(src_npix) #* pixel_per_beam
            print(stat_error)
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
