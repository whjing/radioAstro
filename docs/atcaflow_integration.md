# ATCAflow 与 radioastro 的功能归属

通用 FITS 数值处理只在 radioastro 中维护；ATCAflow 保留 MIRIAD 导入、拆源、flag、校准和成像。迁移对应关系：

| 原 ATCAflow | radioastro 中唯一实现 | ATCAflow 当前职责 |
|---|---|---|
| cubeflow.build_cubes | cube_pipeline.build_cubes | 导入适配 |
| cube.make_cube | legacy_cube.make_cube → cube_pipeline.build_cubes | 导入适配 |
| cube 卷积与重投影 | image.smooth_and_regrid | 无独立实现 |
| rmsynthesis.rmsynthesis | rm_synthesis.rmsynthesis | 外部命令日志适配 |
| FREQUENCY 扩展读取 | cube_analysis.read_frequencies | 不再单独解析 RM 频率 |
| quality.beam_report | image.beam_report | 转发调用 |

ATCAflow 中用于最终图像检查的裁剪/显示、用于 MIRIAD UV 的通道频率读取，与通用 FITS cube 处理用途不同，未机械替换。MIRIAD impol 与 polarimetry.compute_pi_pa 的去偏定义不完全相同，保留 MIRIAD 原行为。

命令名称为 radioastro（不是 radioasttro）：

```bash
radioastro rm3d-pipeline --config ../configs/combined.yaml --action cube
radioastro rm3d-pipeline --config ../configs/combined.yaml --action rmsynth
# 两步连续运行：
radioastro rm3d-pipeline --config ../configs/combined.yaml --action all
```

仍读取现有 YAML 的 cube、rm、log_dir，小节与相对路径语义不变。cube 使用 status:ok 频段、共同 Q/U 有效范围、共同波束与网格；FREQ-TAB 及真实频率表均保留。rm3d-pipeline 各次运行独立写日志。旧 make_cube API 改为将旧频率文件名适配到同一个清单构建器，不再维护另一套卷积；缺失输入会明确停止，不再填造频率平面。

在 atcaflow 环境中开发安装两个本地包：

```bash
python -m pip install -e '/Users/jing/academic/radioAstro[analysis,rm]'
python -m pip install -e /Users/jing/gits_repo/atcaflow
```

已有 radioastro 命令仍保留，新增统一入口不替换 trans_coord、spec_flux 等命令。
