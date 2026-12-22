# DPSeg 权重与推理

[返回第 21 组说明](../../README.md) - [Hugging Face 模型卡](https://huggingface.co/Lemma456/DPSeg) - [固定版本 weights-v2](https://huggingface.co/Lemma456/DPSeg/tree/weights-v2/swin-large)

## 模型文件

从上方模型库或下表镜像下载对应文件。将文件保留原名，放在 `code/pretrained/dpseg_weights/swin-large/` 下。完整配置 S4 仅需要前两个文件。S0 使用单独的 RGB 基线。

| 文件（镜像下载） | 适用配置 | 用途 |
| --- | --- | --- |
| [dpseg_rgbd_swin_l_depth_e15.safetensors](https://hf-mirror.com/Lemma456/DPSeg/resolve/weights-v2/swin-large/dpseg_rgbd_swin_l_depth_e15.safetensors) | S1–S4 | RGB-D 基座，第 15 轮 |
| [dpseg_points_swin_l_e06.safetensors](https://hf-mirror.com/Lemma456/DPSeg/resolve/weights-v2/swin-large/dpseg_points_swin_l_e06.safetensors) | S2–S4 | 点头，第 6 轮 |
| [dpseg_rgb_swin_l_e15.safetensors](https://hf-mirror.com/Lemma456/DPSeg/resolve/weights-v2/swin-large/dpseg_rgb_swin_l_e15.safetensors) | S0 | RGB 基线，第 15 轮 |

在 `code/` 中运行以下命令。第一行仅校验源码与环境，第二行还会校验 S4 的权重字节数和 SHA-256。复现其他配置时更换 `--stage`。

```bash
python tools/predict_dpseg.py check-manifest
python tools/predict_dpseg.py check-manifest --stage S4 --verify-weights
```

模型结构、预处理与权重哈希均在 [dpseg_large.json](../artifacts/protocols/dpseg_large.json) 中。源码由 [dpseg_current.json](../configs/dpseg_current.json) 校验。权重已存放在其他目录时可用 `--base-weights` 和 `--head-weights` 显式指定文件。推理可离线运行，不需要额外下载 COCO 初始化权重。

## 单张输入

准备配准的 1024 × 1024 RGB 图和单通道 uint16 深度 PNG。深度为沿相机光轴的距离。示例中深度码值 1 对应 0.0001 米，0 表示无效值。请按实际数据调整换算系数和无效值。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py pair \
  --stage S4 --rgb /path/to/rgb.png --depth /path/to/depth.png \
  --depth-scale-m 0.0001 --depth-invalid 0 --image-id 1 \
  --output outputs/pair
```

输出 `outputs/pair/submission.csv` 包含 `image_id` 和 `PredictionString` 两列。预测列表中每项包含类别、置信度和原图尺寸的 COCO 压缩 RLE，无预测时为 `[]`。S0 只用 RGB，可省略所有深度参数。

## 批量评测

[组内说明](../../README.md) 给出两张图的复现命令和全量评测命令。完整评测依赖课程提供的带标注归档，压缩包内包括 `rgb/test/`、`depth/test/` 和按场景分片的 `annotations/test/*.json.gz`。改用验证集时传入 `--split val --all --evaluate` 并更换输出目录。只有 RGB 和深度的图像对可使用单张入口。
