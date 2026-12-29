# semantic_v1 权重目录

本目录在**本地完整提交材料**中已经包含最终语义模型权重；GitHub 仓库仍按 `.gitignore` 排除权重，权重通过北航云盘发布。云盘入口见上级 [`WEIGHTS.md`](../../WEIGHTS.md)。

```text
semantic_v1/models/
├── lora_g_full16k_semantic_v1.pt      语义掩码最终 LoRA（报告主结果 / Kaggle 使用）
├── lora_g_full16k_semantic_v1_meta.json
└── e_mean_semantic_v1.pt              语义训练产出的非身份均值
```

课程报告中最终语义模型使用 `semantic_v1/models/lora_g_full16k_semantic_v1.pt`，LoRA scale=0.6；语义评估脚本默认使用的非身份均值是 `models/e_mean_full16k_v7.pt`。训练脚本会根据 `--out` 和 `--e_mean_out` 参数写入同名文件。
