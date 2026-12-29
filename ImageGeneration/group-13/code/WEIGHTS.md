# 权重与模型获取说明

本说明对应助教复核意见：复现主要结果所需的初始化 LoRA、几何/语义最终 LoRA 和非身份均值已整理到**北航云盘**；公开预训练模型保留原始来源说明，不重复上传。

**北航云盘链接：** [13组图像生成权重包](https://bhpan.buaa.edu.cn/link/AA7404FBD340D7407DB43EE37599BA9458)  
**文件夹名：** `13组图像生成权重包`  
**有效期限：** 永久有效

本地完整提交材料的上传包：`13组_图像生成_完整提交材料/buaa_cloud_upload/`

## 1. 必须先下载的项目权重

下载后按下列相对路径放置（相对于 `code/`，或被部署后的 `/home/chy/face_anon`）：

| 云盘内文件 / 原文件名 | 放置路径 | 作用 |
|---|---|---|
| `models/lora_g_arc1000_v7.pt` | `models/lora_g_arc1000_v7.pt` | 几何/语义训练共用的初始化 LoRA |
| `models/lora_g_full16k_v7.pt` | `models/lora_g_full16k_v7.pt` | 几何掩码最终 LoRA |
| `models/e_mean_full16k_v7.pt` | `models/e_mean_full16k_v7.pt` | 非身份特征均值；几何和语义评估脚本都使用 |
| `semantic_v1/models/lora_g_full16k_semantic_v1.pt` | `semantic_v1/models/lora_g_full16k_semantic_v1.pt` | 语义掩码最终 LoRA |
| `semantic_v1/models/e_mean_semantic_v1.pt` | `semantic_v1/models/e_mean_semantic_v1.pt` | 语义训练产出的非身份均值 |

同目录的 `*_meta.json` 为对应 LoRA 的元数据，建议一并保留。

**课程报告中最终语义模型使用的权重：**

```text
semantic_v1/models/lora_g_full16k_semantic_v1.pt
```

报告和 Kaggle 提交使用该权重、LoRA scale=0.6，在 2,000 张测试图上的结果为 id 0.1555、nonid 0.9091、LPIPS 0.1332、SSIM 0.8110、Score 0.5716、Kaggle 38.0271。评估时使用的非身份均值是 `models/e_mean_full16k_v7.pt`。

## 2. 公开预训练模型：按来源准备，不重复上传

以下模型属于公开预训练模型，已有来源说明；本地上传包不重复包含，复现时按原来源获取或使用原工程已有缓存：

| 文件 | 放置路径 | 来源 |
|---|---|---|
| `w600k_r50.onnx` | `models/w600k_r50.onnx` | InsightFace `buffalo_l` / `python scripts/download_models.py` |
| `genderage.onnx` | `models/genderage.onnx` | InsightFace `buffalo_l` |
| `38_G.pth` | `third_party/Face-Anonymization/assets/face_parsing/38_G.pth` | Face-Anonymization / `python scripts/download_parser.py` |
| Stable Diffusion Inpainting | Hugging Face cache 中 `runwayml/stable-diffusion-inpainting` | `runwayml/stable-diffusion-inpainting` |
| FaceNet vggface2 | `$TORCH_HOME/checkpoints/20180402-114759-vggface2.pt` | facenet-pytorch 自动下载 |
| LPIPS alex | `$TORCH_HOME/hub/checkpoints/alexnet-owt-7be5be79.pth` | lpips / torchvision 自动下载 |
| ResNet18 | `$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth` | torchvision 自动下载 |
| InsightFace buffalo_l | `%USERPROFILE%\.insightface\models\buffalo_l` 或 `~/.insightface/models/buffalo_l` | InsightFace 自动下载 / 原工程缓存 |

`download_models.py`、`download_parser.py` 和 `scripts/download_parser.py` 的原行为见对应脚本；公开模型的版权与使用条款归各自发布方。

## 3. 校验与清单

本地完整材料中已给出全部模型的大小和 SHA256：

- `weights_manifest.csv`（位于本地完整材料根目录）
- `checksums/SHA256SUMS.txt`（位于本地完整材料根目录）

下载云盘文件后，可先核对 SHA256，再放入上表路径。若只复现几何结果，至少需要初始化 LoRA、几何最终 LoRA、`e_mean_full16k_v7.pt`；若复现语义主结果，使用语义最终 LoRA。

## 4. 复现主要结果的入口

```bash
# 语义最终模型（报告主结果）
bash scripts/run_semantic_v1_eval_s06.sh

# 几何最终模型 + LoRA=0
bash scripts/eval_lora06_remote.sh

# 合并指标
python scripts/merge_shard_summaries.py \
  --root outputs/semantic_v1_eval_4000_s06 --method semantic_lora06
python scripts/merge_eval_shards.py outputs/eval_full16k_v7_lora06
```

完整数据、模型目录和命令见 `README.md` 与 `DATASET.md`。
