# Mouse embryo development

E11.5 E1S4 → E12.5 E1S2。先运行[小鼠教程](../../TUTORIAL.md)，再用[绘图 Notebook](../../Mouse_visual_walkthrough.ipynb)重绘本次结果。

原始切片和冻结模型位于 `resources/`；QC、编码、预测、指标和中间时间点数据写入 `docs/Tutorial/outputs/mouse_E11p5_to_E12p5_20261207_full/`。

`replay_current.py` 读取该目录，调用相同绘图函数，图件保存至 `docs/Tutorial/visual_outputs/mouse_E11p5_to_E12p5_20261207_full/`。页面和 Notebook 使用半宽显示，SVG文字保持可编辑。

[绘图清单](steps.json) · [发布快照](publication/manifest.json)

发布快照保留现有真实执行结果的显示视图、执行次数及原始执行文件哈希；原始运行日志另行归档，发布版本不包含原始输出目录。
