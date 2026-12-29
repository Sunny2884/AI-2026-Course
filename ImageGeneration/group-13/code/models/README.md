# 权重目录

本目录在**本地完整提交材料**中已经包含复现主要结果所需的模型文件（GitHub 仓库仍按 `.gitignore` 排除权重；权重通过北航云盘发布）。

完整说明见上级目录的 [`WEIGHTS.md`](../WEIGHTS.md)。云盘入口：

**北航云盘：** [13组图像生成权重包](https://bhpan.buaa.edu.cn/link/AA7404FBD340D7407DB43EE37599BA9458)（文件夹名 `13组图像生成权重包`，永久有效）

## 本目录必须包含的项目权重

```text
models/
├── lora_g_arc1000_v7.pt              初始化 LoRA（几何/语义训练共用）
├── lora_g_arc1000_v7_meta.json
├── lora_g_full16k_v7.pt              几何掩码最终 LoRA
├── lora_g_full16k_v7_meta.json
├── e_mean_full16k_v7.pt              非身份特征均值（评估使用）
├── w600k_r50.onnx                    ArcFace 身份编码器
└── genderage.onnx                    性别/年龄属性评估
semantic_v1/models/
├── lora_g_full16k_semantic_v1.pt     语义掩码最终 LoRA（报告主结果 / Kaggle 使用）
├── lora_g_full16k_semantic_v1_meta.json
└── e_mean_semantic_v1.pt
third_party/Face-Anonymization/assets/face_parsing/38_G.pth
```

其中 `semantic_v1/models/lora_g_full16k_semantic_v1.pt` 是课程报告中最终语义模型使用的权重；语义评估脚本默认读取该文件。非身份均值默认读取 `models/e_mean_full16k_v7.pt`。

## 公开预训练模型

- Stable Diffusion Inpainting：`runwayml/stable-diffusion-inpainting`，由 diffusers 从 Hugging Face cache 加载；
- ArcFace `w600k_r50.onnx`、`genderage.onnx`、FaceNet、LPIPS、ResNet18、InsightFace buffalo_l、FaceParseNet50 `38_G.pth`：公开预训练模型，来源和放置路径见 `WEIGHTS.md`；本地完整材料的 `weights/public/` 已补齐缓存。
