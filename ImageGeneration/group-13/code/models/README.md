# 权重目录

本目录不包含任何权重文件。复现前请从原 `face_anon` 工程复制以下文件：

```text
models/
├── w600k_r50.onnx
├── genderage.onnx
├── lora_g_arc1000_v7.pt
├── lora_g_full16k_v7.pt
└── e_mean_full16k_v7.pt
semantic_v1/models/
├── lora_g_full16k_semantic_v1.pt
└── e_mean_semantic_v1.pt
```

其中：

- `w600k_r50.onnx` 可由 `python scripts/download_models.py` 获取；
- `lora_g_arc1000_v7.pt` 是几何/语义训练共用的初始化 LoRA；
- `lora_g_full16k_v7.pt` 是几何最终模型；
- `semantic_v1/lora_g_full16k_semantic_v1.pt` 是语义最终模型；
- Stable Diffusion Inpainting 的权重不在本目录，由 `runwayml/stable-diffusion-inpainting` 通过 Hugging Face cache 加载；
- FaceNet、性别年龄模型等由对应库/原工程提供。

权重文件体积较大，且属于既有实验资产，本代码包只保留路径约定，不重复打包。
