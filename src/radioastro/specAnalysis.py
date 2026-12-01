import os
import numpy as np
import matplotlib.pyplot as plt
import emcee
from astropy.io import fits as pf
from astropy.wcs import WCS
from astropy.modeling import models, fitting
from regions import Regions, PolygonPixelRegion
from reproject import reproject_interp

from scipy.stats import linregress
# from pol_tools import 
from radioastro.pol_tools import *



# ==========================================
# 1. 工具函数：读取 Region 并生成 Mask
# ==========================================
def load_region_mask(region_file, hdr, shape):
    """ 读取 DS9 region 文件，并转换为像素级 mask """

    regions_ds9 = Regions.read(region_file, format='ds9')

    masks = []
    # 确保 WCS 是 celestial (去掉 Stokes 等多余轴)
    wcs = WCS(hdr).celestial

    for idx, reg in enumerate(regions_ds9):
        # 将天球坐标 region 转换为像素坐标 region
        pixel_region = reg.to_pixel(wcs)

        
    
        # to_mask 生成的是 bounding box
        mask_data = pixel_region.to_mask(mode='subpixels', subpixels=3)
        # to_image 将其放入全图尺寸
        if mask_data is not None:
            mask = mask_data.to_image(shape)
            if mask is not None:  # Check if mask is not None
                # to_image 返回 float/int，需转为 bool
                mask_bool = (mask > 0)
                masks.append((mask_bool, reg, idx))


    print(f"[INFO] Loaded {len(masks)} valid regions from {region_file}")
    return masks, regions_ds9


def format_data(file1, file2, file_temp, hpbw1, hpbw2, target_pix = None, units=None):
    # 1. 确定统一的模板 Header 和 Grid
    # 通常我们以 file_temp 为准，或者以分辨率较低的那个文件为准
    hdr_temp = pf.getheader(file_temp)
    # 获取模板的形状，用于后续 Mask 生成 (注意：fits shape 是 (y, x), naxis2, naxis1)
    # 为了安全，最好直接读取一次模板数据获取 shape，或者解析 header
    temp_data_dummy = pf.getdata(file_temp)
    target_shape = np.squeeze(temp_data_dummy).shape 
    
    # 2. 读取原始数据
    # 使用 with 确保文件正确关闭
    with pf.open(file1) as hdu1, pf.open(file2) as hdu2:
        h1 = hdu1[0]
        h2 = hdu2[0]
        d1_raw = np.squeeze(h1.data)
        d2_raw = np.squeeze(h2.data)
        header1 = h1.header
        header2 = h2.header

    d1_final = None
    d2_final = None

    # 3. 处理分辨率 (HPBW) 和 网格 (Regrid)
    # 逻辑：即使 HPBW 相同，也需要确保两个图都 Regrid 到同一个模板网格上
    
    if hpbw1 is not None and hpbw2 is not None and hpbw1 > hpbw2:
        # File 1 比较糊（波束大）。
        # 动作：File 2 需要平滑到 HPBW1，并且 Regrid 到模板。
        # File 1 只需要 Regrid 到模板（如果它本身不是模板）。
        print(f"Smoothing File 2 ({hpbw2}) to match File 1 ({hpbw1})...")
        
        # 处理 d2: 平滑 + Regrid
        d2_final, _ = smooth_and_regrid_fits(
            file2, 
            target_res=hpbw1,       # 目标分辨率是较大的那个
            current_res_manual=hpbw2, 
            template_file=file_temp, 
            units=units , plot=False
        )
        
        # 处理 d1: 仅 Regrid (如果需要)
        # 如果 file1 就是 file_temp，且不需要平滑，直接用原数据
        if file1 == file_temp and d1_raw.shape == target_shape:
            print(f"{file1} is already on the template grid. No regridding needed.")
            d1_final = d1_raw
        else:
            d1_final, _ = do_regrid(d1_raw, header1, hdr_temp)

    elif hpbw2 is not None and hpbw1 is not None and hpbw2 > hpbw1:
        # File 2 比较糊。
        # 动作：File 1 需要平滑到 HPBW2，并且 Regrid 到模板。
        print(f"Smoothing File 1 ({hpbw1}) to match File 2 ({hpbw2})...")
        
        # 处理 d1: 平滑 + Regrid
        d1_final, _ = smooth_and_regrid_fits(
            file1, 
            target_res=hpbw2,       # 目标分辨率是较大的那个
            current_res_manual=hpbw1, 
            template_file=file_temp, 
            units=units, plot=False
        )
        
        # 处理 d2: 仅 Regrid
        if file2 == file_temp and d2_raw.shape == target_shape:
            d2_final = d2_raw
        else:
            d2_final, _ = do_regrid(d2_raw, header2, hdr_temp)

    else:
        # HPBW 相同
        print("HPBW are the same. Checking grids...")
        
        # 即使 HPBW 相同，如果形状不一致，或者都与模板不一致，都需要 Regrid
        # 简单起见，强制两者都对齐到 temp
        
        if file1 == file_temp and d1_raw.shape == target_shape:
            d1_final = d1_raw
        else:
            d1_final, _ = do_regrid(d1_raw, header1, hdr_temp)
            
        if file2 == file_temp and d2_raw.shape == target_shape:
            d2_final = d2_raw
        else:
            d2_final, _ = do_regrid(d2_raw, header2, hdr_temp)

    # 4. 最终形状检查
    if d1_final.shape != d2_final.shape:
        print(f"Critical Error: Shape mismatch after processing: {d1_final.shape} vs {d2_final.shape}")
        return []
    
    if target_pix:
        wcs_temp = WCS(hdr_temp).celestial
        ctype_str = wcs_temp.wcs.ctype[0][-3:] # 获取坐标类型的后缀，例如 'RA---TAN' -> 'TAN'
        print(f"原始 WCS 轴类型: {ctype_str}")
        wcs_new, shape_new = find_optimal_celestial_wcs(
            [(d1_final, wcs_temp), (d2_final, wcs_temp)],
            resolution=target_pix,
            projection=ctype_str,
        )
        hdr_temp = wcs_new.to_header()

        hdr_temp['NAXIS'] = 2

        hdr_temp['NAXIS1'] = shape_new[1]
        hdr_temp['NAXIS2'] = shape_new[0]
        d1_final, _ = reproject_interp((d1_final, wcs_temp), wcs_new, shape_out=shape_new)
        d2_final, _ = reproject_interp((d2_final, wcs_temp), wcs_new, shape_out=shape_new)
        target_shape = shape_new
    return d1_final, d2_final, hdr_temp, target_shape


# ==========================================
# 2. 核心计算：计算 Alpha (谱指数)
# ==========================================
def cal_alpha(data1, data2, freq1, freq2, rms_1=1.9e-5, rms_2=1.9e-5, mode='mcmc'):
    """
    计算 T-T 图的线性拟合参数
    
    参数:
    data1, data2: 展平后的数据数组
    rms_1, rms_2: data1 和 data2 的噪声水平 (1-sigma)
    mode: 'mcmc' (推荐), 'bootstrap', 'subtract'

    返回:
    alpha_final, d_alpha_final (误差), a1 (截距), b1 (斜率), a2, b2, pixel_alpha, alpha1, alpha2
    """
    # 初始化所有返回变量为 NaN
    alpha_final, d_alpha_final = np.nan, np.nan
    a1, b1, a2, b2 = np.nan, np.nan, np.nan, np.nan
    alpha1, alpha2 = np.nan, np.nan
    pixel_alpha = np.array([])
    print(f"rms 1: {rms_1}, rms 2: {rms_2}")

    # 数据清洗：去除 NaN 和 Inf
    valid = np.isfinite(data1) & np.isfinite(data2)
    # if np.sum(valid) < 10:
    #     return alpha_final, d_alpha_final, a1, b1, a2, b2, pixel_alpha, alpha1, alpha2

    x, y = data1[valid], data2[valid]
    
    # 简单的逐像素 Alpha (仅供参考)
    with np.errstate(invalid='ignore', divide='ignore'):
        pixel_alpha = np.log10(y / x) / np.log10(freq2 / freq1)
        pixel_alpha = pixel_alpha[np.isfinite(pixel_alpha)]

    log_freq_ratio = np.log10(freq2 / freq1)
    
    # ------------------ Mode: MCMC (Hogg 2010, Eq. 32) ------------------
    if mode == 'mcmc':
        # 定义似然函数：考虑 X 和 Y 的误差以及固有散布 (intrinsic scatter)
        # 模型: y = m*x + b
        # 总方差 Sigma^2 = sigma_y^2 + m^2 * sigma_x^2 + sigma_int^2
        
        def log_likelihood(theta, x, y, sx, sy):
            m, b, log_s_int = theta
            s_int2 = np.exp(2 * log_s_int) # 固有散布方差
            
            # 正交(或总)方差
            S2 = sy**2 + (m * sx)**2 + s_int2
            
            # log-likelihood
            # -0.5 * sum( (Delta)^2 / S2 + ln(S2) )
            delta = y - m * x - b
            return -0.5 * np.sum(delta**2 / S2 + np.log(S2))

        def log_prior(theta):
            m, b, log_s_int = theta
            # 限制斜率范围 (对应合理的谱指数范围)
            # 例如 alpha 在 -4 到 +2 之间 => m 在 (f2/f1)^-4 到 (f2/f1)^2
            if -100 < m < 100 and -100 < b < 100 and -10 < log_s_int < 2:
                return 0.0
            return -np.inf

        def log_probability(theta, x, y, sx, sy):
            lp = log_prior(theta)
            if not np.isfinite(lp):
                return -np.inf
            return lp + log_likelihood(theta, x, y, sx, sy)

        # MCMC 初始化
        # 先用简单的最小二乘法给个初值
        A = np.vstack([x, np.ones_like(x)]).T
        ls_m, ls_b = np.linalg.lstsq(A, y, rcond=None)[0]
        
        # 参数: [slope, intercept, log_intrinsic_scatter]
        init_pos = [ls_m, ls_b, np.log(rms_2)] 
        ndim = len(init_pos)
        nwalkers = 32
        
        # 在初值附近撒点
        pos = init_pos + 1e-4 * np.random.randn(nwalkers, ndim)
        
        # 运行 Sampler
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_probability, args=(x, y, rms_1, rms_2))
        
        # Burn-in and Run
        sampler.run_mcmc(pos, 6000, progress=False)
        
        # 获取结果 (丢弃前 500 步作为 burn-in)
        flat_samples = sampler.get_chain(discard=1000, thin=15, flat=True)
        
        m_mcmc = np.percentile(flat_samples[:, 0], [16, 50, 84])
        b_mcmc = np.percentile(flat_samples[:, 1], [16, 50, 84])
        
        b1 = m_mcmc[1] # 斜率 (注意变量名对应: b1在这里指 slope)
        a1 = b_mcmc[1] # 截距
        
        # 误差计算
        slope_err = (m_mcmc[2] - m_mcmc[0]) / 2.0
        
        if b1 > 0:
            alpha_final = np.log10(b1) / log_freq_ratio
            # 误差传播: d_alpha = d_slope / (slope * ln(10) * log_freq_ratio)
            d_alpha_final = slope_err / (b1 * np.log(10) * abs(log_freq_ratio))
        else:
            alpha_final = np.nan
            d_alpha_final = np.nan
            
        # 这种 MCMC 方法不需要 "fit 2" (反向拟合)，因为似然函数已经包含了双向误差
        a2, b2 = np.nan, np.nan

    # ------------------ Mode: Bootstrap / Subtract (Legacy) ------------------
    else: 
        # 保留旧的 bootstrap/subtract 逻辑以备不时之需
        line_init = models.Polynomial1D(1)
        fitter = fitting.LinearLSQFitter()
        
        if mode == 'subtract':
            p1 = fitter(line_init, x, y)
            p2 = fitter(line_init, y, x)
            a1, b1 = p1.c0.value, p1.c1.value
            a2, b2 = p2.c0.value, p2.c1.value # x = b2*y + a2
            
            if b1 > 0 and b2 > 0:
                alpha1 = np.log10(b1) / log_freq_ratio
                alpha2 = np.log10(1/b2) / log_freq_ratio
                alpha_final = (alpha1 + alpha2) / 2.
                d_alpha_final = abs(alpha1 - alpha2) / 2.

    return alpha_final, d_alpha_final, a1, b1, a2, b2, pixel_alpha, alpha1, alpha2

# ==========================================
# 3. 绘图与分析：TT Plot
# ==========================================
def ttplot(ax, mask, d1, d2, freq1, freq2, region_label, rms_1=1e-4, rms_2=1e-4, mode='mcmc'):
    print(f"rms 1: {rms_1}, rms 2: {rms_2}")
    """ 绘制单个子图的 T-T 图 """


    data1 = d1[mask]
    data2 = d2[mask]

    alpha, alpha_err, a1, b1, a2, b2, pixel_alpha, _, _ = cal_alpha(
        data1, data2, freq1, freq2, rms_1=rms_1, rms_2=rms_2, mode=mode
    )

    
    # 打印结果
    print(f"  > {region_label} ({freq1}-{freq2} GHz): alpha = {alpha:.2f} +/- {alpha_err:.2f}")

    # 散点图
    ax.errorbar(data1, data2, xerr=rms_1, yerr=rms_2, fmt='o', markersize=3, alpha=0.4, label="Data")
    
    # 拟合线
    x_range = np.linspace(np.min(data1), np.max(data1), 10)
    line_fromalpha = (freq2 / freq1) ** alpha
    ax.plot(x_range, line_fromalpha * x_range +a1, 'g-', lw=5, label="From Alpha", alpha=0.7) # 理论线
    if not np.isnan(a1) and not np.isnan(b1):
        ax.plot(x_range, a1 + b1 * x_range, 'r-', lw=2, label="Fit") # MCMC/Fit1
    
    if not np.isnan(a2) and not np.isnan(b2):
        ax.plot(x_range, (x_range - a2) / b2, 'b--', lw=1.5, label="Fit 2")

    # 标注
    if not np.isnan(alpha):
        label_text = rf'$\alpha$ = {alpha:.2f} $\pm$ {alpha_err:.2f}'
    else:
        label_text = r'Fit Failed'
        
    ax.text(0.05, 0.85, label_text, transform=ax.transAxes, fontsize=11, fontweight='bold', 
            bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
    
    ax.set_title(f"{region_label}", fontsize=10)
    
    # 坐标轴标签 (仅在边缘显示)

    ax.set_xlabel(f'Tb @ {freq1} GHz (K)')

    ax.set_ylabel(f'Tb @ {freq2} GHz (K)')

    return pixel_alpha, alpha, alpha_err

def plot_histogram(ax, all_alphas, region_label, colors, labels):
    """ 绘制谱指数分布直方图 """
    valid_data_exists = False
    for i, alpha_data in enumerate(all_alphas):
        if len(alpha_data) > 0:
            ax.hist(alpha_data, bins=30, color=colors[i % len(colors)], 
                    alpha=0.4, density=True, label=labels[i], histtype='stepfilled')
            valid_data_exists = True
    
    ax.set_xlabel(r'Pixel Spectral Index $\alpha$')
    if valid_data_exists:
        ax.legend(loc='upper right', fontsize=8, frameon=False)
    ax.set_title(f"Hist: {region_label}", fontsize=10)



def TTplot_all(region_file,
               file_list,
               file_temp,
               rms_list=None,
               hpbw_list=None,
               target_pix=None,
               mode='mcmc',
               plot_combined=False, units=None, data_scale_1 = 1, data_scale_2 = 1):
    """
    Run T-T plots for multiple regions and frequency pairs.
    """

    # ------------------------------------------------
    # 1. Basic check
    # ------------------------------------------------
    if not file_list:
        print("Empty file_list.")
        return

    # ------------------------------------------------
    # 2. Load reference grid & region masks
    # ------------------------------------------------
    file1, file2, _, _ = file_list[0]
    if file_temp is None:
        file_temp = file1

    d1_ref, d2_ref, hdr_ref, target_shape = format_data(
        file1, file2,
        file_temp=file_temp,
        hpbw1=hpbw_list[0][0],
        hpbw2=hpbw_list[0][1],
        target_pix=target_pix,
        units=units
    )


    masks, regions_obj = load_region_mask(
        region_file, hdr_ref, shape=target_shape
    )

    if not masks:
        print("No valid regions found.")
        return


    # ------------------------------------------------
    # 3. Prepare figure layout
    # ------------------------------------------------
    n_regions = len(masks)
    n_pairs   = len(file_list)

    rows = n_regions + int(plot_combined)
    cols = n_pairs + 1      # last column: histogram

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(3.5 * cols, 3.5 * rows),
        constrained_layout=True
    )

    axes = np.atleast_2d(axes)

    colors = ['red', 'blue', 'green', 'orange']
    # ------------------------------------------------
    # 4. Loop over regions
    # ------------------------------------------------
    for i, (mask, _, reg_idx) in enumerate(masks):

        reg_name = f"Reg {reg_idx + 1}"

        alphas_pix = []
        labels     = []


        # -------- loop over frequency pairs --------
        for j, (file1, file2, freq1, freq2) in enumerate(file_list):

            d1, d2, _, _ = format_data(
                file1, file2,
                file_temp=file_temp,
                hpbw1=hpbw_list[j][0],
                hpbw2=hpbw_list[j][1],
                target_pix=target_pix,
                units=units
            )
            
            d1 *= data_scale_1
            d2 *= data_scale_2
            
            print(f"shape {d1.shape, d2.shape}")


            ax = axes[i, j]

            # RMS
            rms1, rms2 = (None, None)
            if rms_list is not None:
                rms1, rms2 = rms_list[j]


            pix_a, val_a, err_a = ttplot(
                ax,
                mask,
                d1, d2,
                freq1, freq2,
                reg_name,
                rms_1=rms1,
                rms_2=rms2,
                mode=mode
            )

            alphas_pix.append(pix_a)
            labels.append(f'{freq1}-{freq2}')


        # -------- histogram --------
        ax_hist = axes[i, -1]

        plot_histogram(
            ax_hist,
            alphas_pix,
            reg_name,
            colors,
            labels
        )


    # ------------------------------------------------
    # 5. Combined region (optional)
    # ------------------------------------------------
    if plot_combined:

        print("\nProcessing combined region...")

        combined_mask = np.zeros(target_shape, dtype=bool)

        for m, _, _ in masks:
            combined_mask |= m

        row = rows - 1

        comb_alphas = []
        comb_labels = []


        for j, (file1, file2, freq1, freq2) in enumerate(file_list):

            d1, d2, _, _ = format_data(
                file1, file2,
                file_temp=file_temp,
                hpbw1=hpbw_list[j][0],
                hpbw2=hpbw_list[j][1],
                target_pix=target_pix,
                units=units
            )

            d1 *= data_scale_1
            d2 *= data_scale_2

            ax = axes[row, j]

            rms1, rms2 = (None, None)
            if rms_list is not None:
                rms1, rms2 = rms_list[j]


            pix_a, _, _ = ttplot(
                ax,
                combined_mask,
                d1, d2,
                freq1, freq2,
                "Combined",
                rms_1=rms1,
                rms_2=rms2,
                mode=mode
            )

            comb_alphas.append(pix_a)
            comb_labels.append(f'{freq1}-{freq2}')


        ax_hist = axes[row, -1]

        plot_histogram(
            ax_hist,
            comb_alphas,
            "ALL Regions",
            colors,
            comb_labels
        )


    # ------------------------------------------------
    # 6. Save
    # ------------------------------------------------
    out_name = f"TTplot_results_{mode}.pdf"

    plt.savefig(out_name, bbox_inches='tight')
    # plt.close(fig)
    plt.show()
    plt.close()

    print(f"\nSaved: {out_name}")

# 必须确保 load_region_mask 已经定义 (复用你之前的代码或确保已导入)
# from your_module import load_region_mask 

# --------------------------
# 核心计算：只做一次简单线性拟合
# --------------------------
def cal_ratio_simple(data1, data2):
    """
    使用 scipy.stats.linregress 进行单次线性拟合 (y = slope * x + intercept)
    返回: 斜率(Ratio), 斜率误差, 截距
    """
    # 1. 数据清洗：去除 NaN, Inf 和 0
    mask = np.isfinite(data1) & np.isfinite(data2) & (data1 != 0)
    x = data1[mask]
    y = data2[mask]
    
    # 点数太少则跳过
    if len(x) < 10:
        return np.nan, np.nan, np.nan

    # 2. 执行线性回归
    # res 包含: slope, intercept, rvalue, pvalue, stderr
    res = linregress(x, y)
    
    return res.slope, res.stderr, res.intercept

# --------------------------
# 主函数
# --------------------------
def fluxRatio(file1, file2, region_file,file_temp = None, freq1=None, freq2=None, plot=True, figName=None, alpha_assumed = -0.5, hpbw1=None, hpbw2=None,  target_pix = None, units=None, xlabel=None, ylabel=None, figtitle=None):
    print(f"Loading files...\n  X: {file1}\n  Y: {file2}")
    results = []
    try:
        d1_final, d2_final, hdr_temp, target_shape = format_data(file1, file2, file_temp, hpbw1, hpbw2, target_pix=target_pix, units=units)
            
    except Exception as e:
        print(f"Error: {e}")
        return []



    masks, _ = load_region_mask(region_file, hdr_temp, target_shape)

    for mask, reg, region_id in masks:
        # 提取区域数据
        # 加上 nan 检查通常比较好
        x_data = d1_final[mask]
        y_data = d2_final[mask]


        
        # --- 频率校正逻辑 (保留你原有的逻辑) ---
        # 如果频率不同，将 file1 推算到 file2 的频率 (假设 alpha=0.5)
        if freq1 != freq2:
            # 注意：这里修改了 x_data，意味着拟合的斜率将是 "校正后的残差比"
            x_data = x_data * (freq2 / freq1) ** alpha_assumed

        # 计算拟合
        slope, err, intercept = cal_ratio_simple(x_data, y_data)
        
        print(f"Region {region_id + 1}: Ratio = {slope:.3f} ± {err:.3f}")
        
        results.append({
            'region_id': region_id + 1,
            'ratio': slope,
            'error': err,
            'intercept': intercept
        })

        # --- 绘图 ---
        if plot and not np.isnan(slope):
            plt.figure(figsize=(6, 5))
            
            # 1. 画散点
            plt.plot(x_data, y_data, 'o', color='k', alpha=0.3, markersize=5)
            
            # 2. 画拟合线
            xx = np.linspace(np.min(x_data), np.max(x_data), 100)
            yy = slope * xx + intercept
            plt.plot(xx, yy, 'r-', lw=2, label=f'y={slope:.2f}x + {intercept:.2f}')
            
            # 装饰图片
            if figtitle:
                plt.title(figtitle)
            elif freq1 != freq2:
                plt.title(f"Region {region_id + 1}: scaled @{freq2} GHz (alpha={alpha_assumed})")
            else:
                plt.title(f"Region {region_id + 1}")

            plt.xlabel(xlabel if xlabel is not None else f"{os.path.basename(file1)}({freq1} GHz)")
            plt.ylabel(ylabel if ylabel is not None else f"{os.path.basename(file2)}({freq2} GHz)")
            
            plt.legend()
            plt.tight_layout()
            
            if figName:
                # 如果有多个 region，自动加上后缀避免覆盖
                save_path = figName.replace('.pdf', f'_region{region_id + 1}.pdf')
                plt.savefig(save_path, dpi=150)
                print(f"Saved: {save_path}")
            
            plt.show()

    return results