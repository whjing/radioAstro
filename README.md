# RadioAstro

用于射电天文数据分析的 Python 工具包，支持坐标转换、FITS 图像处理、区域通量测量、谱分析和偏振计算。需要 Python 3.10 或更新版本。

初次使用可阅读[中文使用指南](docs/readme.md)。其中的[三频模拟观测](docs/readme.md#四从三张图到两种谱指数)可以离线运行。[模块与验证范围](docs/readme.md#六模块与验证范围)列出了各入口及适用条件。

## 安装

已有源码时，在仓库根目录执行 `python -m pip install -e '.[analysis]'`。从 GitHub 直接安装分析版可用以下命令。

```bash
python -m pip install "radioastro[analysis] @ git+https://github.com/whjing/radioAstro.git@codex/package-release"
```

基础版用 `python -m pip install -e .`。要运行包含 RM-Tools、MontagePy 和 BANE 的全部示例，参见[教程环境和运行方法](tutorial/README.md)。

## 功能索引

下表按观测任务列出模块名。模块名均省略 `radioastro.` 前缀。点击最后一列可查看独立运行的示例，每篇都会生成自己的输入数据并检查结果。

| 任务 | 模块和入口 | 示例 |
| --- | --- | --- |
| 单点、批量坐标转换，巡天下载，两频谱关系求解 | `trans_coord`、`load_skyview`、`spec_flux` | [01 坐标与巡天](tutorial/01_coordinates.py) |
| FITS 读入、空间裁剪、波束平滑、模板重投影、空间降采样和拼接 | `utils.ensure_hdu`、`image.crop_fits_2d`、`smooth_to_beam`、`align_and_smooth_to_template`、`reproject_to_template`、`downsample_fits`、`make_mosaic` | [02 图像](tutorial/02_images.py) |
| 频率轴裁剪、合并通道、构建等间隔或非等间隔数据立方体 | `image.crop_fits_3d_spectral`、`downsample_cube_z`、`build_cube_from_list`、`smooth_and_build_cube`、`cube_analysis.read_frequencies` | [02 通道](tutorial/02_images.py) · [03 多频](tutorial/03_spectrum.py) |
| K 与 Jy/beam 换算、DS9 区域测光和逐通道背景扣除 | `photometry.convert_K2Jy`、`fluxdensity.compute_Tb2Jy`、`compute_flux_density`、`region_flux.region_flux_table` | [03 测光](tutorial/03_spectrum.py) |
| 背景曲面、谱指数图、积分谱、T–T 拟合、流量比 | `spectral_index`、`flux_spectrum`、`specAnalysis.cal_alpha`、`TTplot_all`、`fluxRatio` | [03 谱分析](tutorial/03_spectrum.py) |
| 线偏振、坐标基底旋转、去偏振、双频 RM 与法拉第矩 | `polarimetry` 的 `compute_pi_pa`、`get_pi_pa`、`transPA_astropy`、`transPA_fits_ai`、`compute_dp`、`model_depolarization`、`get_rm`、`make_faraday_moment` | [04 偏振](tutorial/04_polarization.py) |
| CAR 切图、波束头信息、HEALPix 转换、银河分布图、WCS 标注与偏振矢量 | `pol_tools`、`healpx2car`、`plot_mw_dist`、`viz_tools.AstroPlotter` | [02 CAR](tutorial/02_images.py) · [05 绘图](tutorial/05_maps.py) |
| 波束报告、旧文件名导入、配对 Q/U 建方、三维 RM 合成 | `image.beam_report`、`legacy_cube.make_cube`、`cube_pipeline.build_cubes`、`rm3d_pipeline.run_pipeline`、`rm_synthesis.rmsynthesis` | [06 RM 工作流](tutorial/06_rm_pipeline.py) |
| BANE 背景估计与 MontagePy 背景匹配拼接 | `spectral_index.subtract_bane_background`、`montage.run_mosaic` | [07 外部工具](tutorial/07_external.py) |

## Python 调用

```python
import numpy as np
from radioastro import compute_pi_pa
from radioastro.trans_coord import parse_coord_str

position = parse_coord_str("12:30:00", "+41:30:00", "icrs")
print(position.galactic)
pi, pa_deg = compute_pi_pa(np.array([3.0]), np.array([4.0]))
print(pi, pa_deg)  # [5.] [26.565...]
```

安装 `analysis` 后，可从 `radioastro.image` 导入 `smooth_and_regrid`，或从 `radioastro.fluxdensity` 导入 `compute_flux_density`。多个频段的 2D 图像可用 `smooth_and_build_cube(inputs, frequencies_hz, output_file="cube.fits")` 先统一波束和 WCS，再合成 cube：等间隔频率写入第三个 WCS 轴；不等间隔频率写入 HDU 1 的 `FREQUENCY` 表，同时生成 `cube.frequencies.txt`。交互环境中可用 `help(函数名)` 查看参数。

只生成模板图像中心 10×10 角分的 cube 时，可向 `smooth_and_build_cube` 传入 `size_arcmin=(10, 10)`；默认使用完整模板。空间平滑仍先在完整输入图像上执行，再重投影到裁剪后的网格。

谱指数图和积分流量表可以这样计算：

```python
from radioastro.spectral_index import spectral_index_maps
from radioastro.region_flux import region_flux_table

# rms 是每个通道的 1-sigma 噪声，单位与 cube 一致；也可传入单个数值
alpha, alpha_error = spectral_index_maps("cube.fits", rms=[0.001, 0.001, 0.001],
                                         output_prefix="result")
table = region_flux_table("cube.fits", "source.reg", "background.reg",
                          output_file="flux.csv")
```

频率从 FITS 的频率轴或 `FREQUENCY` 扩展读取。谱指数拟合采用 `S ∝ ν^α`，误差假设各通道噪声独立；积分流量要求图像单位为 Jy/beam，并使用所有背景区域的像素均值逐通道扣除背景。

流量表同时给出逐通道背景 RMS、统计误差、标定误差及原始和扣背景流量的总误差。沿用旧公式：统计误差为背景 RMS 乘以源区像素数的平方根，标定误差默认为对应流量的 10%（可用 `sys_err_frac` 修改），两者平方相加后开方。该近似未计入像素间相关性或背景均值的不确定度。

对积分流量表拟合谱指数并绘图：

```bash
python -m radioastro.flux_spectrum flux.csv --region 1 --plot spectrum.png
```

默认拟合背景扣除后的 `net_flux_jy`。拟合未扣除背景的流量时，增加 `--flux-column raw_flux_jy`；Python 接口使用 `flux_column="raw_flux_jy"`。默认无权拟合；如果表中另有以 Jy 为单位、对应所选流量的误差列，可通过 `--error-column 列名` 使用加权拟合。Python 中也可调用 `radioastro.flux_spectrum.fit_flux_spectrum`，获得谱指数、误差和参考频率等结果。无权拟合需要至少三个数据点才能根据残差估计误差。

对于新生成的流量表，可用 `--error-column raw_flux_error_jy` 或 `--error-column net_flux_error_jy` 分别对原始或扣背景流量进行加权拟合并绘制误差棒。拟合假设各通道误差独立；通道间相关的标定误差不满足这一假设。

空间谱指数图可先用 AegeanTools 的 BANE 逐通道扣除背景：`subtract_bane_background("cube.fits", "cube_bkgsub.fits", background_file="cube_bkg.fits")`，再将输出传给 `spectral_index_maps`。可选的 `background_file` 保存背景 cube。需要在当前环境安装 AegeanTools 并确保 `BANE` 命令可用；BANE 的背景估计可能包含大尺度源辐射，应检查结果是否适合目标。

## 命令行

| 命令 | 用途 |
| --- | --- |
| `trans_coord single 12:30:00 +41:30:00 icrs --out_fmt gal_deg` | 单点坐标转换 |
| `trans_coord init --filename coords.csv`，随后 `trans_coord batch coords.csv` | 生成模板并批量转换 |
| `spec_flux 1 2 4 2 nan` | 由两频通量求谱指数，此例为 −1 |
| `load_skyview --init` | 在当前目录创建巡天列表，下载参数见 `load_skyview --help` |
| `plot_mw_dist INPUT OUTPUT.png` | 利用随包提供的银河背景图绘制分布 |
| `montage 'maps/*.fits' -o combined` | 使用 MontagePy 拼图，需要 `mosaic` 扩展和全新的临时工作目录 |
| `python -m radioastro.flux_spectrum flux.csv --region 1 --plot spectrum.png` | 拟合测光表中的单个源区 |
| `radioastro beam-report --pattern '*.q.image.fits' --output beams.png` | 绘制波束长短轴随频率的变化 |
| `radioastro rm3d-pipeline --config config.yaml --action all` | 按 YAML 清单建方并合成，分步运行可选 `cube` 或 `rmsynth` |

## 仓库导航

`src/radioastro/` 存放可安装模块与运行资源。原工作机的 `archive/` 集中保存历史实现、研究笔记、示例和观测数据。发布分支提供 [本地归档索引](archive/README.md)。


## RM 3D pipeline 与 ATCAflow

安装 RM 支持用 `python -m pip install -e '.[analysis,rm]'`。先运行 `radioastro --help` 查看建方、RM 合成和波束报告入口。配置文件样例见[中文指南](docs/readme.md#五偏振与三维-rm-合成)，跨项目接口见 [ATCAflow 集成](docs/atcaflow_integration.md)。
