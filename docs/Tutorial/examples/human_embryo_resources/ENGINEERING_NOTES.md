# Human embryo 资源与核验记录

当前教程：[输入](../../HUMAN_EMBRYO_PREPROCESSING.md) · [训练](../../HUMAN_EMBRYO_TRAINING.md) · [预测](../../HUMAN_EMBRYO_PREDICTION.md)。下列路径相对配置中的 `run_root`。

| 记录 | 文件 |
|---|---|
| 配对与原unit成员 | `02_manifests/pair_manifest.csv`、`unit_manifest.csv` |
| Prepared counts、编码和mmap | `03_prepared/<group>/`、`04_mmap/` |
| Encoder数值复核 | `05_tests/encoder_parity/report.json` |
| 有效OT与自动排除清单 | `10_ot_auto_filter/groups/<group>/flow/` |
| OT完整性核验 | `10_ot_auto_filter/FULL_FILTER_REPORT.json` |
| 训练参数与完成记录 | `11_training_inner2/groups/<group>/` |
| 固定训练源码 | `11_training_inner2/field_source/` |
| 12对独立预测与评分 | `17_independent_test_completed_20261204/` |

两个当前模型均保留3,468个有效unit；test始终保持12对。Encoder抽样复算与冻结缓存数值接近，最大绝对差1.91×10⁻⁶；并非逐位相同。

新数据的缓存、成员、坐标frame及归一化契约见[数据要求](../../../data.md)。冻结成员的历史比对脚本见[资源审计](README.md)。
