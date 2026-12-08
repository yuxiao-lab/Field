# Human embryo：共有 test 的 benchmark 对比

Field 采用 original_scratch_inner42，FM 50 / decoder 97 / endpoint 50。

共有全部12对test，分为9项外推和8项插值比较；5对同时出现于两种任务。四工具的每组双输入均包含Field所用T1，并预测同一T2。Field只用单T1。

| 方法 | 外推：9对 | 插值：8对 |
|---|---:|---:|
| stVCR | 53.962 ± 5.434 | 67.552 ± 4.723 |
| STODE | 43.774 ± 6.942 | 49.880 ± 5.944 |
| Moscot | 52.595 ± 6.840 | 60.227 ± 6.562 |
| Spateo | 47.818 ± 8.178 | 54.191 ± 8.419 |
| Field（从头原版） | 70.289 ± 3.008 | 71.726 ± 3.287 |

总分为0–100，表中为配对均值±样本标准差。图中仅Overall除以100以共享0–1坐标，其他分数不变。两任务分别汇总，不将17条映射混称12对等权结果；Field全部12对等权均值仍为70.977。

全部68份benchmark评分的协议、冻结truth/NFS参考哈希、采样seed、目标数量及评估基因数与当前Field逐例一致。共有64份不同工具预测：外推映射3和4复用相同预测，但对应不同T1及冻结参考，保留各自评分。切片和预测存在复用，不作独立重复的显著性检验。

- `source_data/common_test_pairs.csv`：12对共有test及所属任务。
- `source_data/common_mappings.csv`：17项输入→目标配置。
- `source_data/matched_per_mapping_scores.csv`：5方法逐例九指标与原始总分。
- `source_data/task_mean_sd.csv`：各任务的均值、标准差与中位数。
- `source_data/score_provenance.csv`：每条评分的来源及SHA256。
- `source_data/protocol_audit.csv`：68项逐例协议核对。

图件与历史结果另存，未重新训练或推理。
