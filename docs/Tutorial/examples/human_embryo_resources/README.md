# Human embryo 冻结输入审计脚本

本目录保留冻结实验的成员比对工具；当前 Field 输入及训练入口见[输入教程](../../HUMAN_EMBRYO_PREPROCESSING.md)和[训练教程](../../HUMAN_EMBRYO_TRAINING.md)。

- `source_data/`：冻结成员比对的汇总，不代表当前有效 OT unit 数。
- `audit_inputs.py`：核对63对冻结成员与重建结果。
- `probe_resources.py`：检查被审计实验的模型资源读取情况。

```bash
python audit_inputs.py --root /path/to/human_embryo --output /path/to/new_audit
python probe_resources.py --root /path/to/human_embryo --output /path/to/new_probe
```

审计只读输入、另存报告；当前训练使用 `eligible_unit_manifest.csv`，每组有效unit为3,468个。资源位置见[工程记录](ENGINEERING_NOTES.md)。
