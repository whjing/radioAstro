# RadioAstro

用于射电天文数据分析的 Python 工具包，支持坐标转换、FITS 图像处理、区域通量测量、谱分析和偏振计算。需要 Python 3.10 或更新版本。

## 安装

在虚拟环境中，从 GitHub 安装此发布分支：

```bash
python -m pip install "radioastro @ git+https://github.com/whjing/radioAstro.git@codex/package-release"
```

已有本地源码时，在包含 `pyproject.toml` 的目录执行 `python -m pip install -e .`。图像处理、通量积分、谱拟合和绘图辅助模块使用 `python -m pip install -e '.[analysis]'`。Montage 拼图再加 `mosaic`，例如 `python -m pip install -e '.[analysis,mosaic]'`。远程安装时也可将命令中的 `radioastro @` 换成 `radioastro[analysis] @`。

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

安装 `analysis` 后，可从 `radioastro.image` 导入 `smooth_and_regrid`，或从 `radioastro.fluxdensity` 导入 `compute_flux_density`。交互环境中可用 `help(函数名)` 查看参数。

## 命令行

| 命令 | 用途 |
| --- | --- |
| `trans_coord single 12:30:00 +41:30:00 icrs --out_fmt gal_deg` | 单点坐标转换 |
| `trans_coord init --filename coords.csv`，随后 `trans_coord batch coords.csv` | 生成模板并批量转换 |
| `spec_flux 1 2 4 2 nan` | 由两频通量求谱指数，此例为 −1 |
| `load_skyview --init` | 在当前目录创建巡天列表，下载参数见 `load_skyview --help` |
| `plot_mw_dist INPUT OUTPUT.png` | 利用随包提供的银河背景图绘制分布 |
| `montage 'maps/*.fits' -o combined` | 使用 MontagePy 拼图，需要 `mosaic` 扩展和全新的临时工作目录 |

## 仓库导航

`src/radioastro/` 存放可安装模块与运行资源。原工作机的 `archive/` 集中保存历史实现、研究笔记、示例和观测数据。发布分支提供 [本地归档索引](archive/README.md)。
