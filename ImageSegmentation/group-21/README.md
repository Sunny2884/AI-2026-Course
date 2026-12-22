# 图像分割 - 第 21 组 - DPSeg

**面向小目标实例分割的深度引导点渲染框架**

[交互演示](https://yurylee.github.io/DPSeg/#cases) - [53 秒短片](https://yurylee.github.io/DPSeg/#video) - [技术报告](https://yurylee.github.io/DPSeg/assets/dpseg-report.pdf) - [原项目](https://github.com/YuryLee/DPSeg/tree/4bc8c4d213fea3e8a1462a02d957045b69460cc7) - [权重与配置](code/docs/model_weights.md)

当堆叠的电子元器件只露出一小段外壳时，整图模型容易漏掉它。DPSeg 用双分支 Swin Transformer 融合对齐的 RGB 和深度图，再用整图与四个重叠切片补充候选。模型先合并跨视图的重复实例，再利用局部深度细化不确定点和掩码概率图。输入为 1024 × 1024 的图像对，无需相机内参。输出为单类 `component` 的实例掩码和置信度。

## 三个小目标的对照

以下局部图均取自课程本地测试集。青绿色为真实标注（GT），蓝色为预测。图下数值是完整实例掩码的 IoU。在置信度至少为 0.50 的候选中取最大 IoU，低于 0.50 时标为未匹配。

| 目标 | RGB | GT | Mask2Former - S0 | RGB-D 基线 - S1 | DPSeg - S4 |
| --- | --- | --- | --- | --- | --- |
| [遮挡细边](https://yurylee.github.io/DPSeg/#target-20253200700049)<br>341 像素 | ![细边原图](results/images/sliver-rgb.webp) | ![细边标注](results/images/sliver-gt.webp) | 未匹配<br>0.3097 | 未匹配<br>0.0035 | ![DPSeg 检出细边](results/images/sliver-S4.webp)<br>**0.9680** |
| [外壳边界](https://yurylee.github.io/DPSeg/#target-20253200700025)<br>952 像素 | ![外壳原图](results/images/boundary-rgb.webp) | ![外壳标注](results/images/boundary-gt.webp) | ![S0 外壳](results/images/boundary-S0.webp)<br>0.8223 | ![S1 外壳](results/images/boundary-S1.webp)<br>0.8229 | ![S4 外壳](results/images/boundary-S4.webp)<br>**0.9958** |
| [退化案例](https://yurylee.github.io/DPSeg/#target-20255300600036)<br>738 像素 | ![退化案例原图](results/images/miss-rgb.webp) | ![退化案例标注](results/images/miss-gt.webp) | 未匹配<br>0.3412 | ![S1 成功匹配](results/images/miss-S1.webp)<br>**0.6068** | 未匹配<br>0.0010 |

第一例中，切片提供了整图模型遗漏的候选。第二例中，三种方法均检出了目标，差别主要在轮廓。第三例中，完整方法丢失了基线能够匹配的实例。这里的三个样例用于解释模型行为，整体表现由下方全量指标衡量。

## 快速运行

### 1. 准备环境

从课程仓库根目录开始。已在 Linux 和 Python 3.13.5 下验证。进入 `code/` 后，请在同一虚拟环境中执行后续命令。复核已有结果请继续第 2 步，使用 GPU 重新推理可跳到第 3 步。

```bash
cd ImageSegmentation/group-21/code
python3.13 -m venv .venv
source .venv/bin/activate
```

### 2. CPU 快速复核

```bash
python -m pip install -r requirements-demo.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python demo.py
```

[demo.py](code/demo.py) 读取随仓库提供的[预测 CSV](results/predictions/) 和[真实掩码](results/cases.json)，重算三个小目标在 S0、S1、S4 下的 9 个 IoU，无需模型权重或课程数据包。`*` 表示未匹配。S4 三行应依次为 `0.9680`、`0.9958`、`0.0010*`。

### 3. GPU 环境与权重

完整方法为 S4。安装包含 PyTorch 2.7.1 和 Transformers 4.53.2 的依赖，选择空闲显卡。示例使用第 0 张卡，单卡推理已在 A100 和 A800 上验证。

```bash
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
export CUDA_VISIBLE_DEVICES=0
python -c "import torch; print(torch.cuda.get_device_name(0))"
mkdir -p pretrained/dpseg_weights/swin-large
```

从 [weights-v2](https://huggingface.co/Lemma456/DPSeg/tree/weights-v2/swin-large) 或[镜像下载页](code/docs/model_weights.md)下载以下两个文件，保留原名放入刚创建的目录。

- `dpseg_rgbd_swin_l_depth_e15.safetensors` 为 RGB-D 基座。
- `dpseg_points_swin_l_e06.safetensors` 为深度感知点头。

运行校验，确认输出中的 `weights_verified` 为 `true`。下面两种推理方式任选其一。每次运行请为 `--output` 指定尚不存在的目录。

```bash
python tools/predict_dpseg.py check-manifest --stage S4 --verify-weights
```

### 4. GPU 推理

**方式 A - 使用自己的 RGB-D 图像**

将路径替换成已配准的 1024 × 1024 RGB 图和单通道 uint16 深度 PNG。深度应为沿相机光轴的距离，`--depth-scale-m` 表示每个深度单位对应的米数。示例为 0.0001 米，若原始单位为毫米则改为 0.001。默认深度值 0 无效，其他无效值可通过 `--depth-invalid` 指定。

```bash
python tools/predict_dpseg.py pair --stage S4 \
  --rgb /path/to/rgb.png --depth /path/to/depth.png \
  --depth-scale-m 0.0001 --output outputs/pair
```

**方式 B - 从课程归档复现三个展示目标**

将 `COURSE_ZIP` 设为课程提供的带标注归档路径，无需解压。索引从 0 开始，1638 和 1749 对应图像 202532007 和 202553006。

```bash
export COURSE_ZIP=/path/to/blender.zip
python tools/predict_dpseg.py dataset --stage S4 \
  --archive "$COURSE_ZIP" --split test --indices 1638,1749 \
  --output outputs/s4-demo
python demo.py --submission outputs/s4-demo/submission.csv
```

在输出表中对照 `New` 和 `S4` 两列，分别查看本次推理和归档预测的 IoU。

两种方式都会在各自输出目录生成 `submission.csv` 和 `predictions.jsonl`。其中 CSV 的两列为 `image_id` 和 `PredictionString`。后者保存类别、置信度与 COCO 压缩 RLE 掩码组成的 JSON 列表。单张输入默认使用图像编号 1，可通过 `--image-id` 指定编号。单图和两张样例的 CSV 只包含所选图像，不能用作完整测试集提交。

### 5. 全量评测（可选）

使用方式 B 的 `COURSE_ZIP` 评测全部 2,112 张本地测试图。只有带标注的完整划分可使用 `--evaluate`。

```bash
python tools/predict_dpseg.py dataset --stage S4 \
  --archive "$COURSE_ZIP" --split test --all --evaluate \
  --output outputs/s4-test
```

在 `outputs/s4-test/evaluation.json` 的 `metrics` 中查看 `mask_ap_small`、`mask_ar_small` 和 `mask_ap`。验证集评测请改用 `--split val` 并更换输出目录。

复现下表其他配置时，更改 `--stage` 和 `--output`，按[权重对照表](code/docs/model_weights.md)选择对应文件。安装完整依赖后可用 `python -m unittest discover -s tests` 运行单元测试。

## 全量结果与消融

在 2,112 张本地带标注测试图上，DPSeg 相比 RGB-D 基线的 Mask APₛ 从 **0.4088 提高到 0.5287**。采用 COCO 掩码评测，IoU 阈值从 0.50 到 0.95，步长 0.05。小目标的原图标注掩码面积不超过 1,024 像素，每图最多 100 个实例。上方示例的置信度筛选只用于展示。

| 配置 | 累计加入的模块 | Mask APₛ ↑ | ARₛ ↑ | Mask AP ↑ | 毫秒/图 ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| S0 | Mask2Former 微调，RGB | 0.2058 | 0.2932 | 0.7346 | 418.5 |
| S1 | 多尺度 RGB-D 融合，DA-Fusion 课程适配 | 0.4088 | 0.4813 | 0.8456 | 850.9 |
| S2 | 深度感知点细化 | 0.4038 | 0.4810 | 0.8629 | 998.4 |
| S3 | 深度感知概率图细化 | 0.4764 | 0.5696 | 0.8861 | 1185.7 |
| S4 | 切片增强推理，完整 DPSeg | **0.5287** | **0.6746** | **0.8875** | 4691.1 |

单加点细化时整体 AP 上升，小目标 AP 略降。加入四个 640 × 640、相邻重叠 40% 的切片后，APₛ 较 S3 提高 0.0523，单图耗时从 1.19 秒增至 4.69 秒。耗时是在单张 A100 40 GB 上用 32 张验证图重复三轮的均值，采用 FP32 和 batch size 1。

[完整精度与耗时 CSV](results/metrics.csv) - [评测协议](https://github.com/YuryLee/DPSeg/blob/4bc8c4d213fea3e8a1462a02d957045b69460cc7/docs/results/course_ablation_swinl_current.md) - [测速记录](https://github.com/YuryLee/DPSeg/blob/4bc8c4d213fea3e8a1462a02d957045b69460cc7/docs/results/course_efficiency_swinl_current.md)

本地测试结果参与了候选合并策略的选择。以上数据仅代表该课程归档上的评测，Kaggle 隐藏测试集另行计分。

## 代码导航

- [推理入口](code/tools/predict_dpseg.py) - [模型构建](code/rgbd_seg/dpseg_inference.py) - [完整推理流程](code/rgbd_seg/course_dpseg.py)
- [RGB-D 融合](code/rgbd_seg/course_dafusion.py) - [切片候选合并](code/rgbd_seg/course_guarded_merge.py) - [点细化](code/rgbd_seg/course_point_refinement.py) - [概率图细化](code/rgbd_seg/course_tiled_probability.py)
- [课程数据读取](code/rgbd_seg/course_archive.py) - [CSV 校验](code/rgbd_seg/course_submission.py) - [测试](code/tests/)

本目录保留复核结果和运行 S0–S4 所需的代码。历史训练协议与完整实验记录见[原项目复现说明](https://github.com/YuryLee/DPSeg/blob/4bc8c4d213fea3e8a1462a02d957045b69460cc7/docs/reproduction.md)。融合模块沿用 [DA-Fusion](https://github.com/teamROBI/DA-Fusion/tree/c5bf9e0395c11ed1c2fbb2b88e7d0589a90df570) 的部分实现，保留[原始 MIT 许可](code/third_party/DA-Fusion/LICENSE)。
