# 图像分割 · 第 21 组 · DPSeg

**面向小目标实例分割的深度引导点渲染框架**

[交互演示](https://yurylee.github.io/DPSeg/#cases) · [53 秒短片](https://yurylee.github.io/DPSeg/#video) · [技术报告](https://yurylee.github.io/DPSeg/assets/dpseg-report.pdf) · [原项目](https://github.com/YuryLee/DPSeg/tree/4bc8c4d213fea3e8a1462a02d957045b69460cc7) · [权重与配置](code/docs/model_weights.md)

当堆叠的电子元器件只露出一小段外壳时，整图模型容易漏掉它。DPSeg 用双分支 Swin Transformer 融合对齐的 RGB 和深度图，再用整图与四个重叠切片补充候选。模型先合并跨视图的重复实例，再利用局部深度细化不确定点和掩码概率图。输入为 1024 × 1024 的图像对，无需相机内参。输出为单类 `component` 的实例掩码和置信度。

## 三个小目标的对照

以下局部图均取自课程本地测试集。青绿色为真实标注（GT），蓝色为预测。图下数值是完整实例掩码的 IoU。在置信度至少为 0.50 的候选中取最大 IoU，低于 0.50 时标为未匹配。

| 目标 | RGB | GT | Mask2Former · S0 | RGB-D 基线 · S1 | DPSeg · S4 |
| --- | --- | --- | --- | --- | --- |
| [遮挡细边](https://yurylee.github.io/DPSeg/#target-20253200700049)<br>341 像素 | ![细边原图](results/images/sliver-rgb.webp) | ![细边标注](results/images/sliver-gt.webp) | 未匹配<br>0.3097 | 未匹配<br>0.0035 | ![DPSeg 检出细边](results/images/sliver-S4.webp)<br>**0.9680** |
| [外壳边界](https://yurylee.github.io/DPSeg/#target-20253200700025)<br>952 像素 | ![外壳原图](results/images/boundary-rgb.webp) | ![外壳标注](results/images/boundary-gt.webp) | ![S0 外壳](results/images/boundary-S0.webp)<br>0.8223 | ![S1 外壳](results/images/boundary-S1.webp)<br>0.8229 | ![S4 外壳](results/images/boundary-S4.webp)<br>**0.9958** |
| [退化案例](https://yurylee.github.io/DPSeg/#target-20255300600036)<br>738 像素 | ![退化案例原图](results/images/miss-rgb.webp) | ![退化案例标注](results/images/miss-gt.webp) | 未匹配<br>0.3412 | ![S1 成功匹配](results/images/miss-S1.webp)<br>**0.6068** | 未匹配<br>0.0010 |

第一例中，切片提供了整图模型遗漏的候选。第二例中，三种方法均检出了目标，差别主要在轮廓。第三例中，完整方法丢失了基线能够匹配的实例。这里的三个样例用于解释模型行为，整体表现由下方全量指标衡量。

## 快速运行

### 在 CPU 上复核上表

从课程仓库根目录执行。已验证 Linux、Python 3.13.5。此路径只需 NumPy 和 pycocotools，无需显卡、课程数据包或模型权重。

```bash
cd ImageSegmentation/group-21/code
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python demo.py
```

[demo.py](code/demo.py) 读取两张图的 [三份样例预测 CSV](results/predictions/) 和 [三个目标的压缩 RLE 标注](results/cases.json)，校验提交格式并重新计算 9 个 IoU。输出中 `*` 表示未匹配。这里使用已保存的模型输出。

### 使用 GPU 重新推理

以下命令沿用上面的 `code/` 目录和虚拟环境。安装完整依赖（PyTorch 2.7.1、Transformers 4.53.2 等），按 [权重说明](code/docs/model_weights.md) 放好 S4 的两个文件。推荐使用具有充足显存的 NVIDIA GPU，原实验使用单张 A100 40 GB。

```bash
python -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python tools/predict_dpseg.py check-manifest --stage S4 --verify-weights
python -m unittest discover -s tests
```

使用带标注的课程 `blender.zip` 复现上表。将路径替换为本机归档，保持压缩包原样。索引从 0 开始，1638 和 1749 对应图像 202532007 和 202553006。

```bash
export COURSE_ZIP=/path/to/blender.zip
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py dataset \
  --archive "$COURSE_ZIP" --split test --indices 1638,1749 \
  --stage S4 --output outputs/s4-demo
python demo.py --submission outputs/s4-demo/submission.csv
```

`New` 列显示本次模型输出与 GT 的 IoU。运行全量评测时使用新目录。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/predict_dpseg.py dataset \
  --archive "$COURSE_ZIP" --split test --all --evaluate \
  --stage S4 --output outputs/s4-test
```

预测写入 `submission.csv` 和 `predictions.jsonl`，全量评测额外生成 `evaluation.json`。每次运行请使用尚不存在的输出目录。无课程归档时可按 [单张 RGB-D 推理说明](code/docs/model_weights.md#单张输入) 处理自己的图像。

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

[完整精度与耗时 CSV](results/metrics.csv) · [评测协议](https://github.com/YuryLee/DPSeg/blob/4bc8c4d213fea3e8a1462a02d957045b69460cc7/docs/results/course_ablation_swinl_current.md) · [测速记录](https://github.com/YuryLee/DPSeg/blob/4bc8c4d213fea3e8a1462a02d957045b69460cc7/docs/results/course_efficiency_swinl_current.md)

本地测试结果参与了候选合并策略的选择。以上数据仅代表该课程归档上的评测，Kaggle 隐藏测试集另行计分。

## 代码导航

- [推理入口](code/tools/predict_dpseg.py) · [模型构建](code/rgbd_seg/dpseg_inference.py) · [完整推理流程](code/rgbd_seg/course_dpseg.py)
- [RGB-D 融合](code/rgbd_seg/course_dafusion.py) · [切片候选合并](code/rgbd_seg/course_guarded_merge.py) · [点细化](code/rgbd_seg/course_point_refinement.py) · [概率图细化](code/rgbd_seg/course_tiled_probability.py)
- [课程数据读取](code/rgbd_seg/course_archive.py) · [CSV 校验](code/rgbd_seg/course_submission.py) · [测试](code/tests/)

本目录保留复核结果和运行 S0–S4 所需的代码。历史训练协议与完整实验记录见[原项目复现说明](https://github.com/YuryLee/DPSeg/blob/4bc8c4d213fea3e8a1462a02d957045b69460cc7/docs/reproduction.md)。融合模块沿用 [DA-Fusion](https://github.com/teamROBI/DA-Fusion/tree/c5bf9e0395c11ed1c2fbb2b88e7d0589a90df570) 的部分实现，保留[原始 MIT 许可](code/third_party/DA-Fusion/LICENSE)。
