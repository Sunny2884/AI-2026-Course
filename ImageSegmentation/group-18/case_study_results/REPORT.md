# 128 张验证图：固定权重对照与案例

共 128 张验证图、3743 个有效实例，来自 128 个不同场景；抽样种子 20261110。

所有组加载同一份 `train_full_2048/latest.pth`（1500 更新），没有重新训练。这里的 T0–T4 是本次固定权重实验的显示别名，与原计划中需要重训的同名组不同；没有将任何一组当作原版 RGB 训练基线。

| 别名 | 设置 | mAP@[.50:.95] | AP50 | AP75 | APs |
| --- | --- | ---: | ---: | ---: | ---: |
| T0 | 完整流程 | 73.45% | 91.96% | 77.00% | 53.29% |
| T1 | 关闭几何残差 | 56.42% | 82.53% | 59.57% | 29.87% |
| T2 | 门控固定为 1 | 72.21% | 90.37% | 76.41% | 52.58% |
| T3 | 仅全图推理 | 67.24% | 85.38% | 71.02% | 34.17% |
| T4 | 关闭 NMS | 53.79% | 64.37% | 57.01% | 20.35% |

![指标对比](figures/metrics.png)

上述 AP 使用全部预测分数，COCO 标准、原生 1024×1024、maxDets=100；仅有一个 component 类，AP=mAP。128 图子集分数不代表完整验证集或测试集成绩。

T1 直接跳过几何残差；T2 保留几何分支并将四层 gate 固定为 1；T3 只保留完整模型的全图输出；T4 对完整模型五视野候选按原始分数取前 100，跳过 NMS。T0/T3/T4 来自同一次前向预测。训练时 dropout、定向裁剪及未启用的质量头不在本次干预范围内。

案例采用显示分数≥0.25、IoU≥0.50 的按分数顺序一对一匹配；每个预测/GT 最多匹配一次。FN 面板显示分数门槛以上的最佳重叠候选，它可能有非零 IoU，但不满足当前匹配条件。IoU 不等于单实例 AP。

| 组别 | TP50 | FP50 | FN50 |
| --- | ---: | ---: | ---: |
| T0 | 3460 | 820 | 283 |
| T1 | 3118 | 1135 | 625 |
| T2 | 3402 | 918 | 341 |
| T3 | 3131 | 781 | 612 |
| T4 | 3151 | 2890 | 592 |

[全部案例总览](figures/contact_sheet.jpg)；[重复候选逐项放大](figures/duplicate_candidates.png)。

## 具体案例

### case_01：小目标：几何残差的作用

image_id=202108001，GT=2414，原生面积=73 px。T0：IoU=0.986，TP；T1：IoU=0.000，FN。

![小目标：几何残差的作用](figures/case_01_202108001.png)

[PDF](figures/case_01_202108001.pdf)

### case_02：空间门控的作用

image_id=201997003，GT=919，原生面积=4616 px。T0：IoU=0.977，TP；T2：IoU=0.000，FN。

![空间门控的作用](figures/case_02_201997003.png)

[PDF](figures/case_02_201997003.pdf)

### case_03：小目标：四角裁剪视野的作用

image_id=201968002，GT=237，原生面积=966 px。T0：IoU=0.992，TP；T3：IoU=0.003，FN。

![小目标：四角裁剪视野的作用](figures/case_03_201968002.png)

[PDF](figures/case_03_201968002.pdf)

### case_04：NMS 去重与候选保留

image_id=201963006，GT=91，原生面积=902 px。T0：IoU=0.984，TP；T4：IoU=0.000，FN。

![NMS 去重与候选保留](figures/case_04_201963006.png)

[PDF](figures/case_04_201963006.pdf)

### case_05：同一目标的跨视野重复预测

image_id=202116004，GT=2451，原生面积=91 px。T0：IoU=0.854，TP；T4：IoU=0.854，TP。

![同一目标的跨视野重复预测](figures/case_05_202116004.png)

[PDF](figures/case_05_202116004.pdf)

### case_06：几何残差改善掩码贴合

image_id=202123007，GT=2491，原生面积=18177 px。T0：IoU=0.979，TP；T1：IoU=0.509，TP。

![几何残差改善掩码贴合](figures/case_06_202123007.png)

[PDF](figures/case_06_202123007.pdf)

### case_07：失败案例：完整模型不如关闭几何

image_id=201996001，GT=886，原生面积=2628 px。T0：IoU=0.000，FN；T1：IoU=0.976，TP。

![失败案例：完整模型不如关闭几何](figures/case_07_201996001.png)

[PDF](figures/case_07_201996001.pdf)

### case_08：失败案例：完整模型不如固定门控

image_id=202144007，GT=2647，原生面积=4983 px。T0：IoU=0.003，FN；T2：IoU=0.956，TP。

![失败案例：完整模型不如固定门控](figures/case_08_202144007.png)

[PDF](figures/case_08_202144007.pdf)

## 复现与文件

- `manifest.json`：权重、代码、统计文件和标注的哈希以及固定设置。
- `selection.json` / `images.json`：固定 128 图 ID 与仅图片元数据。
- `metrics.csv` / `metrics.json`：五组 COCO 掩码指标。
- `cases.json` / `cases.csv`：已选案例及所有组的对应实例信息。
- `instance_comparisons.csv` / `.json`：全部 GT 的逐组 IoU、分数、来源视野及匹配结果。
- `image_comparisons.csv` / `matching_summary.json`：按固定显示分数统计的 TP/FP/FN。
- `raw/` 与 `T*/images/`：各干预的五视野候选和最终预测，保留候选 ID。
- `worker_00/reference_check.json`：完整模型与之前评估入口的预测一致性检查。

从项目根目录重新评分与生成图件：

```bash
bash maskdino/run_corex.sh python maskdino/case_study_fixed.py score --output maskdino/outputs/case_study_val128_fixed
bash maskdino/run_corex.sh python maskdino/case_study_report.py --output maskdino/outputs/case_study_val128_fixed
```
