import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
from astropy.wcs import WCS
import numpy as np
from reproject import reproject_interp
from astropy.io import fits as pf
from astropy.coordinates import SkyCoord
from astropy import units as u
from matplotlib.collections import LineCollection
import os
import pyregion
from astropy.convolution import Gaussian2DKernel
from astropy.convolution import convolve


import matplotlib.patheffects as pe

class AstroPlotter:
    def __init__(self, ax, header, data=None, **kwargs):
        """
        初始化绘图器
        :param ax: matplotlib 的 axes 对象 (必须带有 projection=WCS(header))
        :param header: FITS header
        :param data: FITS data (可选，用于画底图或计算)
        """
        self.ax = ax
        self.header = header
        self.wcs = WCS(header).celestial
        self.data = data
        self.default_style = {
            'num_ticks': kwargs.get('num_ticks', 5),
            'minpad': kwargs.get('minpad', 1),
            'fontsize': kwargs.get('fontsize', 12),
            'color': kwargs.get('color', 'black'), # 刻度颜色
            'cbar_pos': kwargs.get('cbar_pos', 'top'),
            'beamcolor': kwargs.get('beamcolor', 'gray'),
        }
        # 自动获取像素比例 (用来画 Beam)
        if 'CDELT2' in header:
            self.pix_scale = abs(header['CDELT2'])
        elif 'CD2_2' in header:
            self.pix_scale = abs(header['CD2_2'])
        else:
            self.pix_scale = 1.0 # Fallback
        
        

        

    @staticmethod
    def smooth(data_in, hpbw=2.):
        """Smooths the data with a Gaussian kernel."""
        g = Gaussian2DKernel(hpbw)
        data_out = convolve(data_in, g, boundary='extend')
        return data_out

    def show_background(self, data=None, cmap='inferno', vmin=None, vmax=None):
        """画底图 (imshow)"""
        if data is None: data = self.data
        if data is None: raise ValueError("No data provided for background.")
        
        im = self.ax.imshow(np.squeeze(data), origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
        return im

    def add_contours(self, data_orig, rms, levels=None, num=5, hpbw=None, color='white', linewidths=1.5, **kwargs):
        """画等高线"""
        # 自动生成 levels
        if levels is None or len(levels) == 0:
            levels = [rms * 3 + i * rms * 2 for i in range(num)] # 简单示例：3sigma, 5sigma...
        
        data_ctr = data_orig
        
        # 处理平滑 (如果指定了 hpbw 且提供了 smooth 函数)
        if hpbw is not None:
            # 注意：这里需要你保证能调用到之前写的 smooth 逻辑
            # 这里简化处理，假设 hpbw 是 pixel sigma 或者你有转换逻辑
            # data_ctr = do_smooth(data_orig, hpbw, hpbw) 
            pass 

        # 如果 contour 数据的 header 和底图不一致，建议在外部 regrid 好再传进来
        # 或者在这里做 reproject (需要 contour 的 header)
        
        self.ax.contour(np.squeeze(data_ctr), levels=levels, colors=color, linewidths=linewidths, **kwargs)
        return self

    def add_colorbar(self, im, label=r'Flux Density (Jy/beam)', tick_step=4, scale_factor=1, pad=0,location='top', tick_label = None, **kwargs):
        """添加色标"""
        cb = plt.colorbar(im, ax=self.ax, fraction=0.03, pad=pad, location=location, **kwargs)  
        cb.set_label(label)
        # cb.ax.tick_params(labelsize=12)
        # get vmin and vmax from im
        vmin, vmax = im.get_clim()
        # 调整label的pad
        cb.ax.yaxis.labelpad = 10
        
        # 处理刻度显示 (例如转为 mJy)
        # 这里用一种更通用的 FuncFormatter 方法，而不是手动改 tick labels
        if scale_factor != 1:
            ticks = cb.get_ticks()

            if not tick_label:
                color_range = np.linspace(vmin, vmax, tick_step)
                cb.set_ticks(color_range)
                new_tick_labels = [f"{t:.1f}" for t in color_range]
            else:
                cb.set_ticks(tick_label)
                new_tick_labels = [f"{t:.1f}" for t in tick_label]
            cb.set_ticklabels(new_tick_labels)
            
        return cb

    def set_axes_format(self, set_ylabel=True, xlim = None, ylim = None, **kwargs):
        """设置坐标轴格式"""
        num_ticks = kwargs.pop('num_ticks', self.default_style['num_ticks'])
        minpad    = kwargs.pop('minpad', self.default_style['minpad'])
        xax = self.ax.coords[0]
        yax = self.ax.coords[1]
        ctype_x = self.wcs.wcs.ctype[0].lower()

        if 'glon' in ctype_x:
            xlabel = "Galactic Longitude"
            ylabel = "Galactic Latitude"
            xax.set_major_formatter('d.d')
            yax.set_major_formatter('d.d')
        elif 'ra' in ctype_x:
            xlabel = "Right Ascension (J2000)"
            ylabel = "Declination (J2000)"
            xax.set_major_formatter('hh:mm:ss')
            yax.set_major_formatter('dd:mm')
        
        xax.set_axislabel(xlabel, minpad=minpad)
        yax.set_axislabel(ylabel, minpad=minpad)

        xax.set_ticks(number=num_ticks)
        yax.set_ticks(number=3)
        
        # 美化刻度
        xax.display_minor_ticks(True)
        yax.display_minor_ticks(True)
        # --- Combined Tick and Label Settings ---
        # Apply settings to both axes simultaneously for major and minor ticks
        self.ax.tick_params(axis='both', which='minor',   length=2,)
        self.ax.tick_params(axis='both', which='major', direction='in', colors='black', length=6, width=1)
        if xlim is not None:
            self.ax.set_xlim(xlim)
        else:
            self.ax.set_xlim(0, self.data.shape[-1])
        if ylim is not None:
            self.ax.set_ylim(ylim)
        else:
            self.ax.set_ylim(0, self.data.shape[-2])
        yax.set_ticklabel(rotation='vertical', va='center', pad=5)
        if set_ylabel == False:
            yax.set_ticklabel_visible(False)

        return self

    def add_beam(self, major=None, minor=None, pa=None, 
                    pos_xy=None, loc='lower left', pad=0.1, 
                    color=None, facecolor=None, edgecolor=None, 
                    linewidth=2, alpha=1.0, zorder=200, **kwargs):
        """
        在图上添加 Beam (椭圆)。支持自动读取 Header 或手动指定大小。
        
        参数:
        - major, minor: 手动指定长短轴 (单位: 度)。如果不填，默认从 Header 读取 BMAJ/BMIN。
        - pa: 手动指定位置角 (单位: 度)。如果不填，默认从 Header 读取 BPA。
        - pos_xy: (x, y) 像素坐标元组。如果指定，则忽略 loc 参数。
        - loc: 相对位置描述，仅在 pos_xy 为 None 时生效。
               可选: 'lower left', 'lower right', 'upper left', 'upper right'。
        - pad: 相对位置的边距比例 (默认 0.1，即 10%)。
        - color: 统一设置边框和填充颜色 (如果 facecolor/edgecolor 未指定)。
        - facecolor: 填充颜色。设为 'none' 则为空心。
        - edgecolor: 边框颜色。
        - linewidth: 线宽。
        - alpha: 透明度。
        - zorder: 图层层级 (默认 200，保证在最上层)。
        """
        
        # --- 1. 确定 Beam 的大小和角度 ---
        # 逻辑：优先用传入的参数，如果没有则读 Header
        
        # 获取像素尺度 (deg/pix)
        if not hasattr(self, 'pix_scale'):
            # 防止初始化时没计算
            if 'CDELT2' in self.header: self.pix_scale = abs(self.header['CDELT2'])
            elif 'CD2_2' in self.header: self.pix_scale = abs(self.header['CD2_2'])
            else: self.pix_scale = 1.0

        try:
            # 如果传入了 major (单位度)，则除以 pix_scale 转为像素
            # 如果没传，则从 header 读 (header 里通常也是度)
            b_maj_deg = major if major is not None else self.header['BMAJ']
            b_min_deg = minor if minor is not None else self.header['BMIN']
            b_pa_deg  = pa    if pa    is not None else self.header.get('BPA', 0.0)

            # 转换为像素尺寸
            width_pix  = b_min_deg / self.pix_scale  # 椭圆的 width 对应短轴
            height_pix = b_maj_deg / self.pix_scale  # 椭圆的 height 对应长轴
            
        except KeyError:
            print("Warning: No Beam info found in header and no manual args provided.")
            return self

        # --- 2. 确定 Beam 的位置 ---
        if pos_xy is None:
            # 获取当前视图范围
            xlim = self.ax.get_xlim()
            ylim = self.ax.get_ylim()
            
            # 计算宽高跨度
            x_span = abs(xlim[1] - xlim[0])
            y_span = abs(ylim[1] - ylim[0])
            
            # 确定左/右/上/下的基准值
            # 注意：xlim[0] 不一定小于 xlim[1] (RA 轴通常反向)，所以用 min/max
            x_min, x_max = min(xlim), max(xlim)
            y_min, y_max = min(ylim), max(ylim)

            if 'left' in loc:
                x_c = x_min + x_span * pad
            else: # right
                x_c = x_max - x_span * pad
            
            if 'lower' in loc:
                y_c = y_min + y_span * pad
            else: # upper
                y_c = y_max - y_span * pad
                
            pos_xy = (x_c, y_c)

        # --- 3. 处理颜色逻辑 ---
        # 默认逻辑：如果只传了 color，则默认为填充色；如果想空心，需显式设 facecolor='none'
        if color is None: color = 'gray' # 默认灰色
        if edgecolor is None: edgecolor = color
        if facecolor is None: facecolor = color 

        # --- 4. 绘制 ---
        beam = Ellipse(xy=pos_xy, 
                       width=width_pix, 
                       height=height_pix, 
                       angle=b_pa_deg,
                       edgecolor=edgecolor,
                       facecolor=facecolor,
                       linewidth=linewidth,
                       alpha=alpha,
                       zorder=zorder,
                       **kwargs)
        
        self.ax.add_patch(beam)
        square = Rectangle(
            (pos_xy[0] - 0.9*width_pix, pos_xy[1] - 0.9*height_pix), 1.8*width_pix, 1.8*height_pix, fill=True, color='black', alpha=0.5, zorder=199)
        self.ax.add_patch(square)
        return self
    
    # =========================================================
    #  新增功能 1: Region 文件叠加
    # =========================================================
    def add_regions(self, file_reg, select_region=None):
        """
        叠加 ds9 region 文件
        :param file_reg: .reg 文件路径
        :param select_region: list of int, 仅绘制指定索引的 region (e.g. [0, 2])
        """
        if pyregion is None:
            print("Warning: pyregion not installed.")
            return self
            
        if file_reg and os.path.exists(file_reg):
            try:
                # 1. 读取并转换为图像坐标
                regions = pyregion.open(file_reg).as_imagecoord(self.header)
                patches, _ = regions.get_mpl_patches_texts()

                # 2. 筛选并添加
                for i, patch in enumerate(patches):
                    if select_region is not None and i not in select_region:
                        continue
                    self.ax.add_patch(patch)
                print(f"Loaded regions from {file_reg}")
            except Exception as e:
                print(f"Warning: Failed to load regions. {e}")
        else:
            print(f"Region file not found: {file_reg}")
        return self

    # =========================================================
    #  新增功能 2: 偏振矢量 (性能优化版)
    # =========================================================
    def add_pavectors_new(self, data_pi, data_pa, sigma_clip, step=15, 
                    target_length=10, scale_factor=3e-3, color='white', linewidth=1):
        """
        绘制偏振矢量 (B-field: PA + 90 deg)
        :param data_pi: PI 数据矩阵
        :param data_pa: PA 数据矩阵 (Degrees)
        :param sigma_clip: PI 的截断阈值
        :param step: 采样步长 (Nx, Ny)
        :param target_length: 基准长度 (像素)
        :param scale_factor: 用于将像素长度转换为物理坐标增量的系数 (deg/pix 估算)
        """
        # 1. 筛选有效像素
        # 注意: 这里的 squeeze 很重要，防止 (1,1,Y,X) 导致索引报错
        pi = np.squeeze(data_pi)
        pa = np.squeeze(data_pa)
        
        significant_mask = (pi > sigma_clip) & (~np.isnan(pi))
        if not np.any(significant_mask):
            print("No significant vectors to plot.")
            return self

        median_pi = np.nanmedian(pi[significant_mask])
        if median_pi <= 0: return self

        lines = [] # 存储所有线段 [(x1,y1), (x2,y2)]
        
        # 2. 循环计算 (带有步长 step)
        # 使用 numpy 的 range 避免全图循环，提升速度
        height, width = pi.shape
        y_indices = range(0, height, step)
        x_indices = range(0, width, step)

        for i in y_indices:
            for j in x_indices:
                val_pi = pi[i, j]
                
                # 再次检查当前像素是否有效
                if val_pi < sigma_clip or np.isnan(val_pi):
                    continue
                
                # 计算矢量长度
                vec_len_deg = target_length * scale_factor * np.sqrt(val_pi / median_pi)
                
                # B-field 方向: PA + 90度
                pa_rad = np.deg2rad(pa[i, j]) + np.pi/2
                
                # --- 坐标转换逻辑 (保留了你的核心算法) ---
                # Pixel -> World
                c = self.wcs.pixel_to_world(j, i)
                
                # 判断坐标系类型并计算偏移
                # 这种写法兼容 Galactic 和 Equatorial
                if hasattr(c, 'l'): # Galactic
                    lon, lat = c.l.deg, c.b.deg
                    frame = 'galactic'
                else: # ICRS / FK5
                    lon, lat = c.ra.deg, c.dec.deg
                    frame = 'icrs'

                # 计算端点偏移 (球面几何近似)
                cos_lat = np.cos(np.deg2rad(lat))
                dx = vec_len_deg * np.sin(pa_rad) / cos_lat
                dy = vec_len_deg * np.cos(pa_rad)
                
                # 生成起止点 (SkyCoord)
                # 注意：这里我们直接计算正负偏移，生成一根以(i,j)为中心的线
                try:
                    if frame == 'galactic':
                        c1 = SkyCoord(l=(lon+dx)*u.deg, b=(lat+dy)*u.deg, frame=frame)
                        c2 = SkyCoord(l=(lon-dx)*u.deg, b=(lat-dy)*u.deg, frame=frame)
                    else:
                        c1 = SkyCoord(ra=(lon+dx)*u.deg, dec=(lat+dy)*u.deg, frame=frame)
                        c2 = SkyCoord(ra=(lon-dx)*u.deg, dec=(lat-dy)*u.deg, frame=frame)
                    
                    # World -> Pixel
                    px1, py1 = self.wcs.world_to_pixel(c1)
                    px2, py2 = self.wcs.world_to_pixel(c2)
                    
                    lines.append([(px1, py1), (px2, py2)])
                    
                except Exception:
                    continue # 忽略坐标转换失败的点（比如极点附近溢出）

        # 3. 批量绘制 (LineCollection 性能极高)
        if lines:
            lc = LineCollection(lines, colors=color, linewidths=linewidth)
            self.ax.add_collection(lc)
            print(f"Plotted {len(lines)} vectors.")
        
        return self


    def add_pavectors(self, data_pi, data_pa, sigma_clip, step=15, 
                    target_length=10, scale_factor=3e-3, color='cyan', linewidth=3, alpha = 0.8):
        """
        绘制偏振矢量 (B-field: PA + 90 deg)
        :param data_pi: PI 数据矩阵
        :param data_pa: PA 数据矩阵 (Degrees)
        :param sigma_clip: PI 的截断阈值
        :param step: 采样步长 (Nx, Ny)
        :param target_length: 基准长度 (像素)
        :param scale_factor: 用于将像素长度转换为物理坐标增量的系数 (deg/pix 估算)
        """
        # 1. 筛选有效像素
        # 注意: 这里的 squeeze 很重要，防止 (1,1,Y,X) 导致索引报错
        pi = np.squeeze(data_pi)
        pa = np.squeeze(data_pa)
        
        significant_mask = (pi > sigma_clip) & (~np.isnan(pi))
        if not np.any(significant_mask):
            print("No significant vectors to plot.")
            return self

        median_pi = np.nanmedian(pi[significant_mask])
        if median_pi <= 0: return self

        lines = [] # 存储所有线段 [(x1,y1), (x2,y2)]
        
        # 2. 循环计算 (带有步长 step)
        # 使用 numpy 的 range 避免全图循环，提升速度
        height, width = pi.shape
        y_indices = range(0, height, step)
        x_indices = range(0, width, step)

        for i in y_indices:
            for j in x_indices:
                val_pi = pi[i, j]
                
                # 再次检查当前像素是否有效
                if val_pi < sigma_clip or np.isnan(val_pi):
                    continue

                # Calculate desired vector length in pixels, scaled by sqrt(PI/PI_median)
                vector_length = target_length * 3e-3 *  np.sqrt(val_pi / median_pi)
                
                # Angle for B-field orientation
                pa0 = np.radians(data_pa[i, j]) + np.pi / 2.
                
                try:
                    c = self.wcs.pixel_to_world(j, i)
                    try:
                        l = c.l.deg
                        b = c.b.deg
                        y1 = b + vector_length * np.cos(pa0)
                        x1 = l + vector_length * np.sin(pa0) / np.cos(np.radians(b))
                        y2 = b - vector_length * np.cos(pa0)
                        x2 = l - vector_length * np.sin(pa0) / np.cos(np.radians(b))
                        c1 = SkyCoord(x1*u.deg, y1*u.deg, frame='galactic')
                        c2 = SkyCoord(x2*u.deg, y2*u.deg, frame='galactic')
                    except:
                        l = c.ra.deg
                        b = c.dec.deg
                        y1 = b + vector_length * np.cos(pa0)
                        x1 = l + vector_length * np.sin(pa0) / np.cos(np.radians(b))
                        y2 = b - vector_length * np.cos(pa0)
                        x2 = l - vector_length * np.sin(pa0) / np.cos(np.radians(b))
                        c1 = SkyCoord(ra=x1*u.deg, dec=y1*u.deg, frame='icrs')
                        c2 = SkyCoord(ra=x2*u.deg, dec=y2*u.deg, frame='icrs')
                    
                    px1, py1 = self.wcs.world_to_pixel(c1)
                    px2, py2 = self.wcs.world_to_pixel(c2)
                    self.ax.plot([px1, px2], [py1, py2], color, linewidth=linewidth, alpha=alpha,path_effects=[pe.Stroke(linewidth=linewidth*1.75, foreground='white'), pe.Normal()])
                    
                except Exception:
                    continue # 忽略坐标转换失败的点（比如极点附近溢出）

        return self