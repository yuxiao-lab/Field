# 肝脏表达预测示例

保留输入、处理、预测与评分的过程图；表达图使用下列精选示例。

CS14–15 E2S10 → CS17 E1S6，保留 **ALB、AFP** 的观测/预测对照；采用小鼠预训练迁移、内部验证选出的 FM50/decoder25，以及固定50轮端点表达微调。

从两例 test 中按 ALB、AFP 的平均 `W1 / observed Q95` 事后选择表达分布更接近的一例。全部候选见 [marker_selection.csv](source_data/marker_selection.csv)；训练参数见 [experiment_parameters.json](source_data/experiment_parameters.json)。

```bash
python plot_steps.py --output-dir my_figures
```

全部细胞均显示，保留整片坐标框架及保存的 log1p(CP10K) 表达；每个基因共用观测与预测的 99% 分位色标上限。两例完整数据与评分仍保留在 `source_data/`。
