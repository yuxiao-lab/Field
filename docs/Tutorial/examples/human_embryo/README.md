# Human embryo 原版模型

默认 `scratch`（从头原版）；另一个选项为 `transfer`（小鼠预训练迁移原版）。

- `workflow.py`：选择原版配置和评分；推理与评估仍直接调用 Field。
- `plot_steps.py`：从随附精简表重绘过程与结果，全部图均为从头原版。
- `summary/`、`process/`、`prediction/`：绘图代码、真实来源数据与 SVG/PNG/PDF。

[逐步重绘 Notebook](../../Human_embryo_visual_walkthrough.ipynb) · [完整流程](../../HUMAN_EMBRYO_PREDICTION.md)
