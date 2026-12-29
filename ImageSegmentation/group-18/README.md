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

### 下载模型和几何统计

[北航云盘下载 MaskDINO-soft_quality](https://bhpan.buaa.edu.cn/link/AA799266A7AA1243168DD4CED988C1AB12)（有效期至 2027 年 1 月 28 日 18:13，北京时间）。将文件夹保存在仓库外，保留以下文件名。示例命令假设四个文件直接位于 `/path/to/MaskDINO-soft_quality/` 下。

| 文件名 | 用途 |
| --- | --- |
| `crop.pth` | 最终模型（训练时的 `step_1500.pth`），全图和四个裁剪视野共用 |
| `official_instance_r50.pth` | 初始化 MaskDINO |
| `rgb_init.pth` | 加载 RGB 参数，随后接入几何分支 |
| `geometry_stats.json` | 使用训练集统计量归一化深度几何特征 |

`CCC_WEIGHTS` 指向上述目录，`CCC_GEOMETRY_STATS` 指向其中的 JSON 文件。下载后可按 [SHA-256 校验步骤](code/maskdino/README.md#环境和权重) 核对。三个后处理权重已随代码放在 [artifacts/](code/maskdino/artifacts/)，无需另行下载。

### 两图检查和完整验证

两种运行都要加载云盘中的四个文件和仓库中的三个后处理权重。请从课程数据包准备验证集，将 `CCC_DATA_ROOT` 指向含有 `annotations/`、`rgb/` 和 `depth/` 的 `blender/` 目录。

| 运行方式 | 验证集输入 | 用途 |
| --- | --- | --- |
| 两图检查（`--split val --limit 2`） | `annotations/val/*.json.gz` 中的标注和相机内参，以及索引前两张图对应的 RGB 图和深度图 | 检查环境、模型加载和推理流程 |
| 完整验证（`--split val`） | 同一套标注和相机内参，以及全部 2,584 对 RGB 图和深度图 | 计算完整验证集指标 |

程序先扫描标注分片，再按 `--limit` 截取图像。建议两种运行都保留完整的 `annotations/val/`。验证无需测试集元数据或 CSV 模板。

## 运行

确认当前位于 `ImageSegmentation/group-18/code/` 目录；若新开终端，请先从课程仓库根目录执行 `cd ImageSegmentation/group-18/code`。在该目录设置路径，替换以下示例中的绝对路径。

```bash
export CCC_MASKDINO_SRC="$(cd ../MaskDINO && pwd)"
export CCC_DATA_ROOT=/path/to/course/blender
export CCC_WEIGHTS=/path/to/MaskDINO-soft_quality
export CCC_GEOMETRY_STATS="$CCC_WEIGHTS/geometry_stats.json"
```

先运行两图检查。确认 `maskdino/outputs/check/result.json` 中的 `status` 为 `completed`、`images` 为 `2`。

```bash
CUDA_VISIBLE_DEVICES=0 python maskdino/infer.py --split val --limit 2 --output maskdino/outputs/check
```

完整验证使用同一组环境变量和独立的输出目录。

```bash
CUDA_VISIBLE_DEVICES=0 python maskdino/infer.py --split val --output maskdino/outputs/validation
```

如需导出测试集预测，请另行准备不含 `annotations` 的测试图像与相机元数据 JSON，以及课程提交模板 CSV。最终提交 CSV 随结果包提供。

```bash
export CCC_IMAGE_METADATA=/path/to/test_images_only.json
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
