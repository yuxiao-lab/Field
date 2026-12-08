# 当前Field复测（2026-12-05）

已在H100上完成真实肝脏数据复测，结果写入独立目录。

| 步骤 | 结果 |
|---|---|
| 当前Field unit | 69个：8 whole、43 single、18 grid；13个grid实际含label2 |
| U-FGW / UOT | 69个全部有效；0个数值失败 |
| FM / decoder / endpoint | 各1轮，实际前向、反向、验证和检查点保存通过 |
| 独立T1编码 | 全部1,506个细胞重新编码、身份核对通过 |
| 新检查点→推理→九指标→绘图 | 直接执行快速入门最后两个单元，通过 |
| 完整模型额外复测 | FM50 / decoder25 / endpoint50，两例test完成 |

1轮模型仅用于工程验证。两例完整模型总分分别为71.903、75.116；与本次快速训练结果分开保存。

[逐阶段报告](LIVER_VALIDATION.json) · [Notebook衔接报告](QUICKSTART_TAIL.json) · [Grid label2成员核对](grid_label2_audit.csv)

## 完整模型两例test

| 指标 | E2S10 → E1S6 | E2S3 → E1S3 |
|---|---:|---:|
| DES | 0.932 | 0.930 |
| DCS | 0.882 | 0.941 |
| MMDS | 0.517 | 0.681 |
| CSS | 0.666 | 0.527 |
| SDDS | 0.631 | 0.726 |
| ODS | 0.668 | 0.668 |
| TSRS | 0.854 | 0.768 |
| NFS | 0.541 | 0.746 |
| CNS | 0.749 | 0.762 |
| Overall | 71.903 | 75.116 |

平均总分73.509。[九指标源数据](complete_model_test_scores.csv) · [Case 1表达](figures/complete_model_case1_markers.svg) · [Case 2表达](figures/complete_model_case2_markers.svg)
