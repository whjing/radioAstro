# RadioAstro 使用指南

RadioAstro 可以从命令行处理单个目标，也可以作为 Python 库用于批量分析。初次使用时，可以先算一个已知答案的谱指数，再用一组 Stokes Q、U 数据计算偏振强度和偏振角。这两个例子均可离线运行。

按任务跳转：[安装](#二安装与验证) · [坐标与偏振](#三日常调用) · [三频示例](#四从三张图到两种谱指数) · [RM 合成](#五偏振与三维-rm-合成) · [模块与验证范围](#六模块与验证范围)

## 一、科学背景与数据基础

### 图像上的同一个像素，对应天空中的同一处吗？

FITS 图像将像素值保存在数据数组里，将观测信息保存在文件头（header）里。世界坐标系（WCS）描述像素位置如何映射到天空坐标。即使两幅图的数组形状相同，它们的参考位置、像素尺度或投影也可能不同。比较同一天区在两个频率上的亮度时，先核对 WCS。需要对齐时，可用 `radioastro.image.reproject_to_template` 把一幅图投影到另一幅图的网格上。[Astropy WCS 指南](https://docs.astropy.org/en/stable/wcs/index.html)

### 怎样从 Jy/beam 得到一个源的总流量密度？

射电图像常用 Jy/beam 表示亮度。beam 是恢复波束，描述图像的角分辨率；一个波束通常覆盖多个像素。对波束和像素面积在源区内近似恒定的图像，区域积分流量密度（Jy）约等于**背景扣除后的像素值之和 × 像素面积 / 波束面积**。文件头中的 `BUNIT` 给出亮度单位，`BMAJ`、`BMIN` 给出波束长短轴。比较两幅图的局部结构时，还要将它们平滑到共同的角分辨率。[NRAO 波束面积与亮度单位说明](https://science.nrao.edu/facilities/vla/proposing/TBconv)

### 两个频率能告诉我们什么？

本包采用流量密度谱指数约定 $S_\nu \propto \nu^\alpha$。若同一源在 1 GHz 的积分流量密度为 4 Jy，在 2 GHz 为 2 Jy，则频率加倍、流量密度减半，对应 $\alpha=-1$。比较真实观测时，两次测量应覆盖同一源区，使用一致的背景扣除方法。若两幅图对大尺度辐射的灵敏度差异很大，测出的谱指数也会受影响。

### 如何理解线偏振强度和偏振角？

Stokes Q 和 U 共同描述线偏振。在相同坐标基底、网格、波束和亮度单位下，逐像素计算 $PI=\sqrt{Q^2+U^2}$、$PA=\tfrac12\operatorname{atan2}(U,Q)$。PI 沿用输入的亮度单位，`compute_pi_pa` 返回的 PA 以度为单位，相差 180° 的角表示同一偏振方向。低信噪比处，即使真实信号为零，噪声也会产生正的 PI；解释偏振图时应同时看噪声水平。

## 二、安装与验证

需要 Python 3.10 或更新版本。以下命令适用于 macOS 或 Linux。采用 GitHub 安装方式时还需要 Git。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analysis]'
```

以上命令在含 `pyproject.toml` 的仓库根目录执行。可编辑安装会让后续源码修改直接反映在该环境中。仅安装已发布版本时，使用[首页的 GitHub 命令](../README.md#安装)。若 `radioastro --help` 缺少下文的命令，请确认安装的是包含 `cli.py` 的源码版本。

| 用途 | 本地安装命令 |
| --- | --- |
| 坐标、谱通量、基础偏振计算和 SkyView 下载 | `python -m pip install -e .` |
| 另需图像重投影、区域通量积分和 T–T 谱分析 | `python -m pip install -e '.[analysis]'` |
| 同时需要 MontagePy 图像拼接 | `python -m pip install -e '.[analysis,mosaic]'` |
| 多频 Q/U 建方和 RM-Tools 合成 | `python -m pip install -e '.[analysis,rm]'` |

安装后运行下例。五个位置参数依次为频率 1、频率 2、流量密度 1、流量密度 2、谱指数。两项频率使用相同单位，两项流量密度也使用相同单位，`nan` 标出待求量。

```bash
spec_flux 1 2 4 2 nan
# Calculated Result: -1.0
```

## 三、日常调用

### 用命令行转换坐标

下例将 ICRS 赤经、赤纬转换为银经、银纬。赤经 `12:30:00` 表示 12 时 30 分，赤纬 `+41:30:00` 表示 +41.5°，输出的两个数均以度为单位。

```bash
trans_coord single 12:30:00 +41:30:00 icrs --out_fmt gal_deg
# 138.582284 +74.970325
```

批量处理时，第一条命令生成含示例行的 CSV。将自己的位置填入 `coord1,coord2,frame` 三列，再运行第二条命令。输出保留输入列，并在 `converted` 列写入结果。

```bash
trans_coord init --filename coords.csv
trans_coord batch coords.csv --out_fmt gal_deg --output converted.csv
```

### 在 Python 或 Notebook 中计算偏振

```python
import numpy as np
from radioastro import compute_pi_pa

q = np.array([3.0, 0.0])
u = np.array([4.0, 2.0])
pi, pa_deg = compute_pi_pa(q, u)
print(pi)                  # [5. 2.]
print(np.round(pa_deg, 2))  # [26.57 45.  ]
```

第二个像素只有正 U 分量，偏振角因此为 45°。上例使用默认的未去偏估计。若给出标量噪声 `sigma`，当前实现会在开方前减去 `bias_factor * sigma**2`，其中 `bias_factor` 默认为 1.2；根号内为负时 PI 默认为 NaN。

### 处理自己的 FITS 文件

| 观测任务 | 输入与调用入口 | 结果 |
| --- | --- | --- |
| 比较两个频率的图像 | 向 `radioastro.image.smooth_and_regrid` 提供 FITS、目标 `Beam`，并用 `template_hdu` 指定共同网格 | 返回处理后的 HDU，可用 `output_file` 写盘 |
| 测量扩展源的流量密度 | 向 `radioastro.fluxdensity.compute_flux_density` 提供 FITS、DS9 源区文件及可选的背景区文件 | 返回测量结果，可用 `output_file` 写入 CSV |
| 从 Q/U 图生成 PI/PA 图 | 向 `radioastro.get_pi_pa` 提供已对齐的 Q、U FITS，用 `out_pi`、`out_pa` 指定输出 | 返回两个数组。PI 沿用亮度单位，PA 文件以 `deg` 标记，输出沿用 Q 的扩展表 |

前两项需要 `analysis` 扩展。查参数时可在 Python 中运行 `from radioastro.image import smooth_and_regrid`，然后运行 `help(smooth_and_regrid)`。命令行入口则使用 `--help`，例如 `load_skyview --help` 或 `montage --help`。

## 四、从三张图到两种谱指数

下面在一个新目录中创建三幅模拟连续谱图。源区随频率按幂律变暗，图外背景为零。逐像素谱指数回答“源内各处的谱有多陡”，区域拟合回答“整个源的积分流量密度如何随频率变化”。模拟源的每个像素都有相同的谱，因此两种方法都应给出 −1。

```python
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from radioastro import read_frequencies, region_flux_table, spectral_index_maps
from radioastro.image import smooth_and_build_cube
from radioastro.flux_spectrum import fit_flux_spectrum

work = Path("radioastro-demo")
work.mkdir()  # 再次运行时换一个目录名
w = WCS(naxis=2)
w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
w.wcs.crval = [180, 30]
w.wcs.crpix = [16, 16]
w.wcs.cdelt = [-5 / 3600, 5 / 3600]
header = w.to_header()
header.update(BUNIT="Jy/beam", BMAJ=20/3600, BMIN=20/3600, BPA=0.)
freq = np.array([1.0, 1.5, 2.5]) * 1e9
images = []
for nu in freq:
    data = np.zeros((32, 32))
    data[11:21, 11:21] = 1e9 / nu
    images.append(fits.PrimaryHDU(data, header.copy()))

cube = work / "cube.fits"
with smooth_and_build_cube(images, freq, output_file=cube) as hdul:
    np.testing.assert_allclose(read_frequencies(hdul), freq)
alpha, error = spectral_index_maps(cube, rms=0.01, output_prefix=work/"source")
src, bg = work/"source.reg", work/"background.reg"
src.write_text("image\ncircle(16,16,3)\n")
bg.write_text("image\ncircle(5,5,2)\n")
table = region_flux_table(cube, src, bg, output_file=work/"flux.csv")
fit = fit_flux_spectrum(work/"flux.csv", region=1, output_plot=work/"spectrum.png")
print(table["frequency_hz", "net_flux_jy"])
np.testing.assert_allclose([alpha.data[15, 15], fit["alpha"]], -1, atol=1e-6)
```

**换成观测数据时**，将 `images` 替换为一一对应的二维 FITS 路径，按同一顺序填写以 Hz 为单位的 `freq`。默认采用第一幅图的空间网格和最大长轴对应的圆波束。旋转椭圆波束或临界反卷积失败时，显式传入略大的 `target_beam`。像素应近似正方形。不同数据集需要预先确认流量标度、单位和可恢复角尺度。

| 输出 | 怎样读取 |
| --- | --- |
| `cube.fits` | 数组顺序为通道、y、x。等间隔频率用 `FREQ` 轴，非等间隔用 `CHANNEL` 加 `FREQUENCY` 表，并另存 `cube.frequencies.txt`。读取真实频率时传入完整 HDUList。 |
| `source_alpha.fits`、`source_alpha_err.fits` | 仅拟合正值且达到 `snr × rms` 的点。默认阈值为 3，至少要有两个有效的不同频率。无解的像素为 NaN。示例的 RMS 是指定的模拟值。 |
| `flux.csv` | 每行对应一个源区和通道，编号从 1 开始。所有背景区取并集，逐通道扣除均值。输入需为 Jy/beam，原始与净流量列为 `raw_flux_jy`、`net_flux_jy`。 |
| `spectrum.png` | 默认对正的净流量做对数空间直线拟合。返回值含 `alpha`、`alpha_error`、`reference_frequency_hz`、`reference_flux_jy`。无权拟合只剩两点时斜率误差为 NaN。 |

真实背景有梯度时，可先用 `spectral_index.subtract_region_background(cube, output, bg)` 逐通道拟合平面，也支持二次曲面和 `model="twist"`。另一种方法是安装 AegeanTools 后调用 `subtract_bane_background`。检查背景模型是否吸收了扩展源辐射。区域测光可直接在原 cube 上扣背景，避免重复扣除。

如需重新拟合 CSV，可在创建示例目录的位置执行下列命令。

```bash
python -m radioastro.flux_spectrum radioastro-demo/flux.csv --region 1 --error-column net_flux_error_jy --plot weighted.png
```

误差列沿用旧估算。统计项取背景 RMS 乘源区像素数的平方根，标定项默认取流量绝对值的 10%。该统计项未按波束面积归一化，也未处理像素相关性和背景估计误差。用于正式加权分析前，应按观测的噪声模型复核或替换误差列；拟合还假设通道误差独立。

## 五、偏振与三维 RM 合成

两个频段的偏振角差可估算旋转量度。用 `get_rm("hi.fits", "lo.fits", 2*u.GHz, 1*u.GHz, "rm.fits")` 时，从 `radioastro.polarimetry` 导入函数，从 `astropy` 导入 `units as u`。输入角为度，函数以波长平方差为分母，返回绝对值最小的解，单位为 rad/m²。**裸数字沿用旧接口的波长约定，单位为米**。两频结果仍有 180° 歧义。

多频数据可利用 Q、U 随波长平方的变化合成法拉第深度谱。先在图像目录创建 `bands.yaml`。每个成功的频段需要一对文件，例如 `b01.q.image.fits` 和 `b01.u.image.fits`，带天球 WCS、Jy/beam 单位及 BMAJ、BMIN、BPA。下列频率仅用于示意，应用时列出全部有效频段。

```yaml
- {stem: b01, frequency_hz: 1000000000, status: ok}
- {stem: b02, frequency_hz: 1200000000, status: ok}
- {stem: b03, frequency_hz: 1500000000, status: ok}
```

同目录的 `config.yaml` 可写成下例。路径相对配置文件解析，角尺度使用角秒。选择比输入波束更宽的共同波束，按观测频率覆盖调整法拉第深度范围及步长。

```yaml
log_dir: logs
cube:
  manifest: bands.yaml
  output: cubes
  beam_arcsec: 40
  grid_arcsec: 5
rm:
  frequency_file: cubes/frequency.txt
  phi_max: 500
  phi_step: 10
```

```bash
radioastro rm3d-pipeline --config config.yaml --action cube
radioastro rm3d-pipeline --config config.yaml --action rmsynth
```

第一步按频率升序处理 `status: ok` 的记录，为每个通道保留 Q/U 共同有效像素，生成 `q.fits`、`u.fits` 和 `bands.yaml`。非等间隔频率采用 FITS `FREQ-TAB`。第二步校验两份 cube 的频率、波束和网格，再调用 `rmsynth3d`。检查 `FDF_peakRM.fits`、`FDF_maxPI.fits` 和 RMSF；部分版本的峰值图保留长度为 1 的轴。全新输出目录可一次运行 `--action all`。已有 cube 或频率文本会触发文件冲突，重跑时应选用新的输出路径。流程使用 POSIX 文件锁，适用于 macOS 和 Linux。

## 六、模块与验证范围

模块位于 [src/radioastro](../src/radioastro/)。顶层公开 `compute_pi_pa`、`get_pi_pa`、`read_frequencies`、`region_flux_table` 和 `spectral_index_maps`。其余函数按模块导入，安装扩展见第二节。

| 功能与模块 | 主要入口 | 验证范围与限制 |
| --- | --- | --- |
| 坐标、下载和谱关系 · `trans_coord`、`load_skyview`、`spec_flux` | `parse_coord_str`、`batch_convert_coords`、`load_from_Skyview`、`calculate_missing_value` | 单点转换和谱指数有已知答案示例。输入 fk5、j2000 会按 ICRS 解析。SkyView 用 `load_skyview --init` 创建列表，在线下载依赖远端服务。 |
| 图像 · `image`、`pol_tools`、`healpx2car` | 裁剪、降采样、共同波束、重投影、拼图、CAR 投影 | 已检验同波束和 Jy/beam 面积缩放。旧 `build_cube_from_list` 仅适合网格相同且频率等间隔的图。HEALPix 转换假设银道坐标。 |
| 测光 · `region_flux`、`fluxdensity`、`photometry` | `region_flux_table`、`compute_flux_density`、`convert_K2Jy` | 已验证逐通道背景。前者用 regions，兼容接口用 pyregion 并保留两位小数。边界像素可能不同，复现时核对像素数。K 转 Jy/beam 需要自行提供 K/Jy 增益。 |
| 谱分析 · `spectral_index`、`flux_spectrum`、`specAnalysis` | 像素拟合、积分谱、`format_data`、`TTplot_all` | 已验证已知幂律与 T–T 预处理。手动 HPBW 数值按角秒解释。T–T 输入为亮温时斜率对应亮温谱指数，MCMC 后验需独立检查。 |
| 偏振 · `polarimetry` | PI/PA、两频 RM、`compute_dp`、`transPA_fits`、`make_faraday_moment` | 已检验角度单位、两频 RM 和非单位步长的矩。矩计算输入为正的法拉第谱振幅，使用 3σ 掩膜，M2 返回加权标准差。偏振坐标旋转和去偏振模型仍需参考数据验证。 |
| 工作流 · `cube_pipeline`、`legacy_cube`、`rm3d_pipeline`、`rm_synthesis` | `build_cubes`、旧 `make_cube`、`run_pipeline`、`rmsynthesis` | 测试覆盖缺失配对、过小波束、频率表和旧命名。模拟恒定 Q/U 的五频合成应在 0 rad/m² 达峰。 |
| 绘图与拼接 · `viz_tools`、`plot_mw_dist`、`montage` | `AstroPlotter` 叠加等高线、波束、区域、偏振矢量；银河分布图与 MontagePy 拼接 | 绘图需人工核对坐标方向和色标。Montage 需全新工作目录。尚缺拼接图像质量的自动验证。 |

### 代码架构与维护

`cli.py` 解析统一命令并管理日志。建方由 `cube_pipeline` 调用 `image.smooth_and_regrid`，旧文件名通过 `legacy_cube` 适配。`cube_analysis.read_frequencies` 为谱图、测光和 RM 提供 Hz 数组。保留完整 HDUList 可让 Astropy 解析频率表。`utils.ensure_hdu` 适用于只取单幅图像的接口。`log` 管理日志，`_process` 检查外部命令并转发输出。跨项目调用见 [ATCAflow 集成](atcaflow_integration.md)。

在仓库根目录执行 `python -m unittest discover -s tests -v` 运行模拟数据测试。测试中的 RM 外部调用使用替身，实际合成还要检查当前环境的 `rmsynth3d`。生成波束报告可运行 `radioastro beam-report --pattern '*.q.image.fits' --output beams.png`，该命令按 Hz 读取各输入头中的 `CRVAL3`。遇到模块找不到时，用 `python -c "import radioastro; print(radioastro.__file__)"` 查看当前解释器实际加载的位置。
