# 固定 T4 权重的 128 图对照

本次采用用户同意的简化方案，共用 `outputs/train_full_2048/latest.pth`，不重新训练。它是固定权重的组件关闭/敏感性实验。

为沿用用户本轮提出的 T0–T4 显示编号，将上一轮 A–E 对应为：

| 本次别名 | 配置 |
| --- | --- |
| T0 | 完整 T4 权重，五视野 + mask NMS |
| T1 | 同一权重，跳过几何残差，直接使用已训练的 RGB backbone 特征 |
| T2 | 同一权重，保留几何分支，将四层融合 gate 固定为 1 |
| T3 | 同一权重，仅完整图视野的原始输出，不做跨视野合并 |
| T4 | 同一权重，五视野候选按原始分数取前 100，不做 mask NMS |

这些编号与 `CASE_STUDY_PLAN.md` 中需要分别训练的 T0–T4 不同。本次 T0 表示完整模型参照，不是原版 RGB MaskDINO；T1 仍包含与几何分支共同微调过的 RGB 参数。

样本使用随机种子 20261110，从 323 个验证标注分片中随机选取 128 个不同场景，每场景再随机选一张图。选择不依赖实例标签或模型表现。选出的 128 张图共 3743 个有效实例，ID 清单保存在输出目录。

输入复用先前验证过的十通道原生 RGB-D 预处理及 TRAIN 归一化。每视野输入 2048×2048，输出在原生 1024×1024 上比较。模型严格加载固定权重快照，FP32、300 queries、每图至多 100 个最终预测。

T0/T3/T4 共享同一次完整模型的原始五视野候选。T1 关闭的是几何残差贡献，而非简单将深度通道置零。T2 固定 gate=1 会改变几何残差幅度，这个结果表示已训练模型对该干预的响应，不等于重新训练无门控模型的结果。

COCO AP 使用全部最终预测，不受绘图显示阈值影响。案例采用统一 score≥0.25、IoU≥0.50 的按分数一对一匹配；保留 IoU≥0.75 的辅助状态。局部图片的 FN 面板会展示门槛以上最佳重叠候选，标题明确标注 FN。新增检测案例需同时核对 GT 匹配状态和掩码 IoU。

## 复现

使用新输出目录，避免混用缓存；原有结果已经保存在 `outputs/case_study_val128_fixed`。

```bash
cd /private/rgzndzy/MaskRCNN-course-ccc-dev

bash maskdino/run_corex.sh python maskdino/case_study_fixed.py prepare \
  --checkpoint maskdino/outputs/train_full_2048/latest.pth \
  --output maskdino/outputs/case_study_val128_fixed \
  --limit 128 --seed 20261110

for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i bash maskdino/run_corex.sh python maskdino/case_study_fixed.py infer \
    --output maskdino/outputs/case_study_val128_fixed \
    --shard "$i" --shards 4 --workers 2 --check-reference \
    >"maskdino/outputs/case_study_val128_fixed/console_$i.log" 2>&1 &
done
wait

bash maskdino/run_corex.sh python maskdino/case_study_fixed.py score \
  --output maskdino/outputs/case_study_val128_fixed

bash maskdino/run_corex.sh python maskdino/case_study_report.py \
  --output maskdino/outputs/case_study_val128_fixed
```

`prepare` 冻结权重、归一化、推理源码哈希和数据清单。`infer` 支持按相同分片续跑；源码或配置改变时使用新目录。`score` 要求五组全部 128 张预测存在。

## 输出

优先打开结果目录的 `REPORT.md` 或 `index.html`。`figures/` 提供指标图和逐例 PNG/PDF；`cases.csv` 提供案例 ID 与各组 IoU/分数；`instance_comparisons.csv` 保存全部 GT 实例的比较结果，便于继续筛选。

推理日志、四个完成标记和与旧评估入口的完整模型一致性检查一并保留。此前的训练权重、测试评估结果、原版源码和 GPU 环境不作修改。
