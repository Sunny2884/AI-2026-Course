# RGB-D 小目标实例分割

> `code/` 为项目代码，`case_study_results/` 为对照实验报告和结果图。下列安装与运行命令均在 `code/` 目录内执行。

这是第 18 组的课程项目。输入 1024×1024 的 RGB 图像、配准深度图和相机内参，输出每个零件的实例掩码与置信度。评估指标为 Mask APₛ@[0.50:0.95]。

项目以 MaskDINO 为基础，将深度几何特征与 RGB 特征融合。推理时合并全图和四个局部视野的预测，在原图尺度修正掩码边界，再按掩码质量调整置信度。

## 结果展示

![验证集图像 201961007 的实例掩码示例](code/maskdino/demo/val_201961007_masks.png)

图中展示验证集图像 `201961007` 的置信度最高的 30 个预测掩码。颜色用来区分实例，背景为示意底色。可直接[打开结果图](code/maskdino/demo/val_201961007_masks.png)或查看[运行核验记录](code/maskdino/CHECKS.md)。

128 张验证图的固定权重对照实验及案例分析见[实验报告](case_study_results/REPORT.md)，图件见[案例总览](case_study_results/figures/contact_sheet.jpg)。该子集结果不代表完整验证集或测试集成绩。

当前结果包包含案例 1–6 的独立 PNG/PDF；报告中的案例 7、8 保留文字记录，对应独立图件尚未包含。

## 环境与输入

使用 Linux、Python 3.10、PyTorch 2.6.0（CUDA 12.4）和 TorchVision 0.21.0。全分辨率推理建议使用约 24 GB 显存的 NVIDIA GPU。先从课程仓库根目录进入本组的 `code/` 目录，编译前将 `CUDA_HOME` 指向 CUDA Toolkit。

```bash
cd ImageSegmentation/group-18/code

git clone https://github.com/IDEA-Research/MaskDINO.git ../MaskDINO
git -C ../MaskDINO checkout 3831d8514a3728535ace8d4ecc7d28044c42dd14
python -m pip install setuptools wheel
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r maskdino/requirements.txt -r ../MaskDINO/requirements.txt
python -m pip install 'git+https://github.com/facebookresearch/detectron2.git@247691a1c292654867deb35cabb27f18d75a1363' --no-build-isolation

python maskdino/apply_torch_compat.py ../MaskDINO
(cd ../MaskDINO/maskdino/modeling/pixel_decoder/ops && sh make.sh)
```

编译说明见 [MaskDINO](https://github.com/IDEA-Research/MaskDINO/blob/3831d8514a3728535ace8d4ecc7d28044c42dd14/INSTALL.md) 和 [Detectron2](https://github.com/facebookresearch/detectron2/blob/247691a1c292654867deb35cabb27f18d75a1363/INSTALL.md)。

从课程数据包获取数据和模板，并向组内获取主模型、初始化断点和几何统计。主模型及初始化断点的校验值见 [MaskDINO 详细说明](code/maskdino/README.md#环境和权重)。

| 输入 | 内容 |
| --- | --- |
| 课程 RGB-D 数据 | RGB 图、深度图及相机信息。验证集标注位于数据根目录的 `annotations/val/*.json.gz` |
| 外部权重目录 | `crop.pth`（交付的 `step_1500.pth`）、`official_instance_r50.pth`、`rgb_init.pth` |
| 几何归一化统计 | 训练集生成的 `geometry_stats.json` |
| 测试输入 | 图像与相机元数据 JSON（不含 `annotations`）及课程提交模板 CSV |

仓库内的 [artifacts](code/maskdino/artifacts/) 包含 3 个小型后处理权重，合计约 72 KiB。最终提交 CSV 随结果包提供。

## 运行

确认当前位于 `ImageSegmentation/group-18/code/` 目录；若新开终端，请先从课程仓库根目录执行 `cd ImageSegmentation/group-18/code`。在该目录设置路径，替换以下示例中的绝对路径。

```bash
export CCC_MASKDINO_SRC="$(cd ../MaskDINO && pwd)"
export CCC_DATA_ROOT=/path/to/course/blender
export CCC_WEIGHTS=/path/to/external_weights
export CCC_GEOMETRY_STATS=/path/to/geometry_stats.json
export CCC_IMAGE_METADATA=/path/to/test_images_only.json

# 两张验证图，检查环境和推理流程
CUDA_VISIBLE_DEVICES=0 python maskdino/infer.py --split val --limit 2 --output maskdino/outputs/check

# 完整验证
CUDA_VISIBLE_DEVICES=0 python maskdino/infer.py --split val --output maskdino/outputs/validation

# 测试集推理并导出提交文件
CUDA_VISIBLE_DEVICES=0 python maskdino/infer.py --split test \
  --template /path/to/submission_template.csv --output maskdino/outputs/submission
```

完整验证的结果在 `maskdino/outputs/validation/validation.json`，其中 `segm.APs` 采用 0–100 量纲。测试集预测在 `maskdino/outputs/submission/submission.csv`，按模板顺序输出 `image_id` 和 `PredictionString` 两列。以上输出路径均相对 `code/` 目录。每张图最多 100 个实例，掩码采用 1024×1024 的 COCO 压缩 RLE，空预测写作 `[]`。导出核验见 [release.json](code/maskdino/release.json)。

## 代码入口

| 路径 | 用途 |
| --- | --- |
| [code/maskdino/infer.py](code/maskdino/infer.py) | 从原始 RGB-D 图像运行推理、评估验证集或导出 CSV |
| [code/maskdino/train_focused.py](code/maskdino/train_focused.py) | 小目标裁剪训练 |
| [code/maskdino/README.md](code/maskdino/README.md) | 推理细节、输入格式、权重校验值和评分接口 |

仓库同时保留 [Matterport Mask R-CNN](https://github.com/matterport/Mask_RCNN) 基线及其 [示例](code/samples/)，许可证见 [LICENSE](code/LICENSE)。
