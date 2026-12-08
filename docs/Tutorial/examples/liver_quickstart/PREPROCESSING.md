# 从原始切片运行前处理

前处理已合并到[肝脏全流程教程](../../LIVER_QUICKSTART.md)：读取原始切片，应用方向参数，提取肝脏ROI，运行QC、ICPC与空间QC，再审核label1/label2并构建unit。

原始数据和默认配置使用 `resources/liver/` 与共享的 `resources/data/human_embryo/`。审核决定写入本次输出的 `icpc/label_decisions.csv`；编码、OT和训练资源均由后续步骤生成。
