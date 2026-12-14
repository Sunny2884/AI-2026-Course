# semantic_v1 权重目录

训练脚本会在此目录写入：

```text
lora_g_full16k_semantic_v1.pt
e_mean_semantic_v1.pt
```

这些文件不随代码包提供。复现前请从原 `face_anon` 工程或实验服务器复制最终语义模型到本目录；训练脚本会根据 `--out` 和 `--e_mean_out` 参数重新生成同名文件。
