# RadioAstro 实操教程

从[功能索引](../README.md#功能索引)找入口，从[科学背景](../docs/readme.md)查公式和单位。本目录用模拟观测演示如何选择参数、检查输出，并替换成自己的数据。各篇可以单独运行。

## 环境与运行

在仓库根目录、已激活的 Python 3.10+ 环境中运行以下命令。前五篇只需 `analysis`。下面的完整组合已在 macOS ARM、Python 3.11 下验证。

```bash
python -m pip install -e '.[analysis,rm,mosaic]' AegeanTools
python tutorial/03_spectrum.py
```

在 macOS 或 Linux 下批量运行全部编号脚本，可用下列循环。每篇开头打印一个全新的系统临时目录。要长期保存 FITS、CSV 或 PNG，请将所需结果复制出来。`_demo.py` 提供模拟图像和输出目录，由各篇自动导入。

```bash
for lesson in tutorial/[0-9]*.py; do
    python "$lesson" || break
done
```

第六篇找不到 `rmsynth3d` 时会停在建方结果。第七篇按安装情况跳过 BANE 或 MontagePy，终端会列出跳过的步骤。Apple Silicon 上的 Python 3.11 使用 MontagePy 2.2.0，以避开测试时遇到的 2.3.0 二进制架构冲突。

## 01 · 确认坐标、巡天和频率单位

[运行坐标示例](01_coordinates.py)。先看赤经 12 时 30 分能否转换到 187.5°，再检查 `converted.csv` 的两行结果。`spec_flux` 用 `nan` 表示唯一的未知量，Python 的 `calculate_missing_value` 用 `None`。示例中频率加倍、通量减半，谱指数为 −1。

脚本离线生成 `SkyviewFullSurvey.txt`。实际下载时，在该目录中将所需的一个巡天名称单独写进 `selected.txt`，每行一个名称。下面的命令会访问 SkyView，检索半径为 0.2°；Python 对应入口是 `load_from_Skyview`。检查日志中的失败项和 `maps/` 中的 FITS。

```bash
load_skyview 12:30:00 +41:30:00 J2000 0.2 selected.txt -o maps
```

## 02 · 在同一张天图上比较图像

[运行图像示例](02_images.py)。用 `ensure_hdu` 统一文件输入，裁出 2 角分视场，再将 5 角秒像素按 2×2 平均，应得到 12×12 像素。第二个视场中心偏移了 0.02°，先平滑到 30 角秒，再对齐坐标。检查 `coverage` 可区分有效重叠区和图外空白。`make_mosaic` 输出 `mosaic.fits`，`cutout_car_pro` 用银经、银纬和角宽裁出 CAR 网格。

真实图像若有不同恢复波束，先用 `smooth_and_regrid`，逐通道波束表可传 `beam_mode="multi"`。只在各图网格一致、频率等间隔时使用 `build_cube_from_list`。检查 `crop_fits_3d_spectral` 的结束索引和 `downsample_cube_z` 的合并因子，后者适用于线性轴且通道数须能整除。

## 03 · 比较三种谱指数估计

[运行谱分析示例](03_spectrum.py)。三幅模拟图的频率是 1、1.5 和 2.5 GHz。先用 `read_frequencies` 核对频率表，再看以下结果。

1. `clean.fits` 来自四角区域的背景平面拟合。`map_alpha.fits` 的中心值应接近 −1，`map_alpha_err.fits` 给出误差。低信噪比像素会被屏蔽。
2. `flux.csv` 和 `spectrum.png` 给出源区积分谱。新接口合并所有背景区。旧 `compute_flux_density` 按区域配对并四舍五入，两个库对圆周像素的选取可能不同。换算亮温时，先用 `compute_Tb2Jy` 求圆波束增益，再给 `convert_K2Jy` 传入 K/Jy。
3. `cal_ratio_simple` 的斜率应为 2/3。`cal_alpha(mode="subtract")` 分别做正、反向拟合。在有噪声的真实图上可用 `mode="mcmc"` 并提供两幅图的 RMS。批量绘图入口为 `specAnalysis.TTplot_all`，流量比用 `fluxRatio`，二者经 `format_data` 对齐。手动 HPBW 数字以角秒为单位，输入亮温图时得到的是亮温谱指数。

## 04 · 验证偏振角、RM 和法拉第矩

[运行偏振示例](04_polarization.py)。检查 `pi.fits` 中心为 5、`pa.fits` 中心约 26.57°。基底旋转后 PI 应守恒。单点用 `transPA_astropy`，图像可用逐像素 `transPA_fits` 或向量化 `transPA_fits_ai`。旋转偏振方向后，若要改变像素网格，还需另行重投影。

`get_rm` 接收带单位的频率，裸数字按米解释。模拟结果为 10 rad/m²。`compute_dp` 计算谱修正后的去偏振比，`model_depolarization` 的两个频率按 Hz 输入。`make_faraday_moment` 使用振幅谱和 3σ 掩膜，两个同强度峰应给出中心 11 rad/m²、宽度 1 rad/m²。

## 05 · 绘制天图与全天图

[运行绘图示例](05_maps.py)。打开 `sky.png` 检查底图、等高线、波束和偏振矢量。`AstroPlotter` 还提供 `set_axes_format`、`add_colorbar`、`add_regions` 和 `add_pavectors`。调用 `add_pavectors_new` 时会将 PA 旋转 90°。用 `pol_tools.get_beam_from_header` 检查原始波束，`update_beam` 只修改头信息，实际卷积见第 02 篇。旧 CAR 头转换入口为 `update_hdr2car`。

`galaxy.png` 使用无表头五列文本，依次为银经、银纬、距离和两个距离误差。HEALPix 示例采用银道全天 RING 数据，常量图转成 `hp_I_STOKES_car.fits` 后各像素应仍为 1。

## 06 · 从清单到 RM 合成

[运行工作流示例](06_rm_pipeline.py)。先对照 `bands.yaml`、`config.yaml` 和 `beams.png`。旧式文件名可经 `legacy_cube.make_cube` 导入。统一命令入口调用 `rm3d_pipeline.run_pipeline`，由 `cube_pipeline.build_cubes` 生成共同网格上的 Q/U，再由 `rm_synthesis.rmsynthesis` 调用 RM-Tools。检查 `cubes/FDF_peakRM.fits`，恒定 Q/U 应在 0 rad/m² 达峰。峰值图可能保留长度为 1 的轴。参数和重跑规则见[配置说明](../docs/readme.md#五偏振与三维-rm-合成)。

## 07 · 检验背景和拼图

[运行外部工具示例](07_external.py)。`subtract_bane_background` 逐通道估计背景，`bg.fits` 的中位数应接近注入的 0.1 Jy/beam。测量扩展源之前应查看背景图中有无源结构。`montage.run_mosaic` 输出 `field_mosaic.fits` 与 `field_mosaic_corrected.fits`。换用自己的图时选择全新的工作目录，并比较背景校正前后重叠区域的接缝和流量。
