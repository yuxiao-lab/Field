# Current Human embryo benchmark examples

Field使用从头训练原版：FM50 / decoder97 / endpoint50，启用CA。原图与旧预测保留。

- [合并图](figures/Human_embryo_current_Field_benchmark_examples_combined.svg)
- [细胞数量与轮廓](figures/Human_embryo_CS18_cell_number_outline.svg)：CS14–15 E2S5 → CS18 E1S6。
- [空间结构与弦线](figures/Human_embryo_CS18_spatial_structure_chords.svg)：同一配对。
- [MYL4](figures/Human_embryo_MYL4_expression.svg) · [ITIH2](figures/Human_embryo_ITIH2_expression.svg)：CS12–13 E2S6 → CS17 E1S5。

所有观测与预测点均参与绘制。空间图仅做各点云中心平移，保留原始尺度；四工具按原冻结评估的源切片坐标框架恢复，无目标拟合。

数量偏差以图中108,689个QC后观测细胞为分母。弦线为示意；空间W1读取当前冻结评估的`raw.d2_shape`，不根据示意弦线计算。

表达沿用保存的log1p(CP10K)，每个基因共享色标，99.5%分位以上饱和显示。表达W1使用全部细胞。S_spatial沿用原64×64表达质量网格、每点云除以细胞数、Gaussian σ=1；共用网格按当前六组点云范围重建，比较工具的表达值虽未改变，其S_spatial可能轻微变化。

STODE未导出ITIH2，按照用户约定补零显示与计算；不视为实际零表达预测。`S_spatial`、`W1`及其数值均为连续、可编辑SVG文字。

重绘保存数据：

```bash
python build_examples.py
```

从原始预测重建数据：

```bash
python build_examples.py --prepare
```

`source_data/`保存全部绘图点、数量与表达指标和来源清单。`DATA_VALIDATION.json`记录逐点坐标核验，`FIGURE_QA.json`记录模型、指标定义及图件检查。
