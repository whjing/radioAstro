import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from astropy.io import fits as pf


def compute_pi_pa(data_q, data_u, sigma=None, bias_factor=1.2, nan2zero=False):
    """计算 PI 和 PA"""
    with np.errstate(divide='ignore', invalid='ignore'):
        pi = np.sqrt(data_q**2 + data_u**2 - (bias_factor*sigma**2 if sigma else 0))
        pa = np.rad2deg(0.5 * np.arctan2(data_u, data_q))
    if nan2zero:
        pi = np.nan_to_num(pi, nan=0.0)
    return pi, pa     

def get_pi_pa(file_q, file_u, out_pi=None, out_pa=None, sigma=None, bias_factor=1.2):
    """计算 PI 和 PA"""
    with pf.open(file_q) as hq, pf.open(file_u) as hu:
        dq, du, hdr = hq[0].data, hu[0].data, hq[0].header
    pi, pa = compute_pi_pa(dq, du, sigma=sigma, bias_factor=bias_factor)
    if out_pa is not None:
        pf.writeto(out_pa, pa, hdr, overwrite=True)
    if out_pi is not None:  
        pf.writeto(out_pi, pi, hdr, overwrite=True)
    return pi, pa




def get_rm(f_pa_h, f_pa_l, freq_h, freq_l, out_rm):
    """计算最小绝对值 RM"""
    with pf.open(f_pa_h) as h_h, pf.open(f_pa_l) as h_l:
        pa_h, pa_l, hdr = np.squeeze(h_h[0].data), np.squeeze(h_l[0].data), h_l[0].header

    d_l2 = freq_h**2 - freq_l**2
    r_diff = np.pi / np.abs(d_l2)
    rm_0 = (np.deg2rad(pa_h) - np.deg2rad(pa_l)) / d_l2
    
    # 矢量化选取最小绝对值
    stack = np.stack([rm_0, rm_0 + r_diff, rm_0 - r_diff])
        # 在第0轴（三个候选值）上找到绝对值最小的索引
    idx = np.argmin(np.abs(stack), axis=0)

    # 使用高级索引直接提取结果
    rows, cols = np.indices(rm_0.shape)
    data_minabs = stack[idx, rows, cols]
    pf.writeto(out_rm, data_minabs, hdr, overwrite=True)
    return data_minabs, hdr

def compute_dp(pi_high, pi_low, freq_high, freq_low, beta):
    """
    计算去极化率 (DP)
    公式依据用户提供: DP = (PI_low / PI_high) * (freq_high / freq_low)^beta
    """
    factor = (freq_high / freq_low) ** beta
    with np.errstate(divide='ignore', invalid='ignore'):
        dp = (pi_low / pi_high) * factor
    return dp

def model_depolarization(RM, nu_target, nu_ref):
    """
    Burn's law (Slab model) 理论 DP 值计算
    """
    c = 3e8
    lam = c / float(nu_target)
    lam0 = c / float(nu_ref)

    numerator = np.sin(RM * lam**2)
    denominator = np.sin(RM * lam0**2)
    
    # 避免除以0
    if abs(denominator) < 1e-9: return 1e5
    
    with np.errstate(divide='ignore', invalid='ignore'):
        # 公式: DP = [sin(RM lam^2) / (RM lam^2)] / [sin(RM lam0^2) / (RM lam0^2)]
        # 化简后与用户公式一致
        term1 = numerator / denominator
        term2 = (lam0**2) / (lam**2)
        DP_theoretical = term1 * term2
        
    return DP_theoretical




def make_faraday_moment(
    file_faradaycube, 
    file_moment_prefix, 
    file_rm = None,
    sigma=None,
    **kwargs
):
    """
    计算 Faraday 立方体的矩（Moment）图像
    """
    with pf.open(file_faradaycube) as h:
        data = np.squeeze(h[0].data).astype(float)
        hdr = h[0].header

    # 计算 PI 和 PA
    phi_axis = np.arange(1, hdr['NAXIS3'] + 1) * hdr['CDELT3'] + (hdr['CRVAL3'] - hdr['CRPIX3'] * hdr['CDELT3'])
    print(f"Phi axis is from {phi_axis[0]:.2f} to {phi_axis[-1]:.2f} with step {hdr['CDELT3']:.2f}")
    
    # 设置噪声阈值（可调整）
    noise_threshold = 3 * np.std(data, axis=0)  # 3σ 作为噪声水平
    signal_mask = (np.abs(data) > noise_threshold)  # 仅计算信号区域

    data_M0 = np.sum(data * signal_mask, axis=0) * hdr['CDELT3']
    data_M1 = np.sum(data * phi_axis[:, None, None] * signal_mask, axis=0) / (data_M0 + 1e-6)  # 避免除零
    data_M2 = np.sqrt(np.sum(data * (phi_axis[:, None, None] - data_M1) ** 2 * signal_mask, axis=0) / (data_M0 + 1e-6))

    def save_fits(data, header, filename, bunit):
        new_header = header.copy()
        new_header['NAXIS'] = 2  # 2D 数据
        new_header['BUNIT'] = bunit
            # 删除频率轴相关关键字
        for key in ['CTYPE3', 'CRVAL3', 'CRPIX3', 'CDELT3', 'CUNIT3', 'CROTA3',
                    'NAXIS3']:
            if key in new_header:
                del new_header[key]

        print(repr(new_header['*3*']))  # 调试用，检查是否成功删除了第三轴相关关键字
        fits.writeto(filename, data.astype(np.float32), new_header, overwrite=True, **kwargs)
        print(f"Saved: {filename}")


    file_m0 = f"{file_moment_prefix}_M0.fits"
    file_m1 = f"{file_moment_prefix}_M1.fits"
    file_m2 = f"{file_moment_prefix}_M2.fits"

    save_fits(data_M0, hdr, file_m0, 'K rad/m^2')
    save_fits(data_M1, hdr, file_m1, 'rad/m^2')
    save_fits(data_M2, hdr, file_m2, '(rad/m^2)^2')
    if file_rm:
        data_dif = data_M1 - np.squeeze(fits.getdata(file_rm))  
        save_fits(data_dif, hdr, f"{file_moment_prefix}_RM-M1_diff.fits", 'rad/m^2')




def transPA_astropy(lon, lat, mode="gal2eq"):
    """
    用 Astropy + 球三角计算 PA 旋转量 (保持原逻辑不变)
    """
    if mode == "eq2gal":
        c_in = SkyCoord(ra=lon*u.deg, dec=lat*u.deg, frame="icrs")
        c_out = c_in.transform_to("galactic")
        lon1, lat1 = c_out.l.deg, c_out.b.deg
        pole = SkyCoord(ra=0*u.deg, dec=90*u.deg, frame="icrs").transform_to("galactic")
        lonP, latP = pole.l.deg, pole.b.deg
    elif mode == "gal2eq":
        c_in = SkyCoord(l=lon*u.deg, b=lat*u.deg, frame="galactic")
        c_out = c_in.transform_to("icrs")
        lon1, lat1 = c_out.ra.deg, c_out.dec.deg
        pole = SkyCoord(l=0*u.deg, b=90*u.deg, frame="galactic").transform_to("icrs")
        lonP, latP = pole.ra.deg, pole.dec.deg
    else:
        raise ValueError("mode must be 'eq2gal' or 'gal2eq'")

    # 球三角计算 dPA
    A = np.deg2rad(lonP - lon1)
    a = np.pi/2 - np.deg2rad(lat)
    b = np.pi/2 - np.deg2rad(latP)
    c = np.pi/2 - np.deg2rad(lat1)

    if a == 0. or c == 0. or a == np.pi or c == np.pi:
        dPA = 0.0
    else:
        cosB = (np.cos(b) - np.cos(a)*np.cos(c)) / (np.sin(a)*np.sin(c))
        sinB = np.sin(A)*np.sin(b) / np.sin(a)
        dPA = np.rad2deg(np.arctan2(sinB, cosB))

    return lon1, lat1, dPA


def transPA_fits(data_Q = None, data_U = None, data_PI = None, data_PA = None, header_src = None, hdr_ref=None, mode="gal2eq"):
    wcs_src = WCS(header_src).celestial  # 确保只取天球坐标部分的WCS
    # 处理数据维度 (去除多余的维度，如 Stokes 或 Freq)
    data_PI, data_PA = compute_pi_pa(data_Q, data_U) if data_PI is None else (data_PI, data_PA)
    data_pa = np.squeeze(data_PA).astype(float)
    ny, nx = data_pa.shape

    # ================= 3. 计算坐标旋转 (PA Twist) =================
    # 获取每个像素的坐标
    y_inds, x_inds = np.indices((ny, nx))
    lon_map, lat_map = wcs_src.pixel_to_world_values(x_inds, y_inds)
    
    print(f"Calculating PA Twist ({mode})... this might take a moment.")
    
    # 这里的循环如果太慢，可以考虑并行或矢量化，目前保持你的逻辑
    dPA_map = np.zeros_like(data_pa)
    
    # 为了加速，简单过滤掉 NaN 值不计算
    valid_mask = np.isfinite(data_pa)

    count = 0
    total = np.sum(valid_mask)
    
    for j in range(ny):
        for i in range(nx):
            if not valid_mask[j, i]:
                continue
            
            _, _, dpa = transPA_astropy(lon_map[j,i], lat_map[j,i], mode=mode)
            dPA_map[j, i] = dpa
            
            # 简单的进度打印
            count += 1
            if count % 5000 == 0:
                print(f"Processed {count}/{total} pixels...", end='\r')

    print("\nTwist calculation done.")

    # 修正 PA
    pa_corrected = data_pa + dPA_map
    
    # 规范化到 [-90, 90]
    pa_corrected = (pa_corrected + 90) % 180 - 90


    # ================= 4. 反推源 Q 和 U =================
    print("Decomposing into Q and U...")
    # PA 需要转为弧度计算三角函数，公式中 PA 前有系数 2
    pa_rad = np.deg2rad(pa_corrected)
    
    # Stokes Q = PI * cos(2 * PA)
    # Stokes U = PI * sin(2 * PA)
    if data_PI is not None:
        data_Q_tran = data_PI * np.cos(2 * pa_rad)
        data_U_tran = data_PI * np.sin(2 * pa_rad)
    else:
        data_PI = np.sqrt(data_Q**2 + data_U**2)
        data_Q_tran = data_PI * np.cos(2 * pa_rad) 
        data_U_tran = data_PI * np.sin(2 * pa_rad) 

    return data_Q_tran, data_U_tran
def transPA_fits_ai(data_Q=None, data_U=None, data_PI=None, data_PA=None, 
                 header_src=None, hdr_ref=None, mode="gal2eq"):
    """
    计算偏振角在不同坐标系下的旋转量，并转换 Q/U。
    优化：使用 astropy 矢量化计算，移除 for 循环。
    """
    
    # 1. 准备数据
    if data_PI is None or data_PA is None:
        data_PI, data_PA = compute_pi_pa(data_Q, data_U)
    
    ny, nx = data_PA.shape
    wcs_src = WCS(header_src).celestial
    
    print(f"Calculating PA Twist ({mode}) using vectorized Astropy...")

    # 2. 生成全图坐标网格 (矢量化)
    y_inds, x_inds = np.indices((ny, nx))
    coords_src = wcs_src.pixel_to_world(x_inds, y_inds)
    
    # 3. 定义目标坐标系的“北极”点
    if mode == 'eq2gal':
        target_pole = SkyCoord(l=0*u.deg, b=90*u.deg, frame='galactic').transform_to('icrs')
        coords_process = coords_src.transform_to('icrs')
        
    elif mode == 'gal2eq':
        target_pole = SkyCoord(ra=0*u.deg, dec=90*u.deg, frame='icrs').transform_to('galactic')
        coords_process = coords_src.transform_to('galactic')
    else:
        raise ValueError("mode must be 'eq2gal' or 'gal2eq'")

    # 4. 计算旋转角 (Frame Rotation Angle)
    rotation_angle_rad = coords_process.position_angle(target_pole).to(u.rad).value
    
    # 5. 修正 PA
    pa_rad_old = np.deg2rad(data_PA)
    pa_rad_new = pa_rad_old - rotation_angle_rad # 注意这里是减号

    # 6. 反推新的 Q 和 U
    print("Decomposing into rotated Q and U...")
    
    data_Q_trans = data_PI * np.cos(2 * pa_rad_new)
    data_U_trans = data_PI * np.sin(2 * pa_rad_new)
    
    # 处理 NaN
    mask_nan = np.isnan(data_PI) | np.isnan(data_PA)
    data_Q_trans[mask_nan] = np.nan
    data_U_trans[mask_nan] = np.nan
    print("PA transformation complete.")

    return data_Q_trans, data_U_trans
