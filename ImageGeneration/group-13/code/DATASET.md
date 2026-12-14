# 数据集说明

本文件说明复现实验使用的 FFHQ 子集、测试映射、几何/语义掩码以及 X′ 强监督样本的目录与字段格式。**本仓库不包含任何真实人脸图片、生成结果或图像压缩包**；请从原始数据源获取数据，并遵守其许可与使用条款。

## 1. 原始人脸数据

### 1.1 来源与规模

- 原始数据：FFHQ 人脸数据集的 20,000 张图像子集。
- 引用：Karras T, Laine S, Aila T. A style-based generator architecture for generative adversarial networks[C]//CVPR 2019: 4401-4410.
- 本实验使用 20,000 张，不包含额外的人脸属性标注；身份、性别、年龄等属性由冻结评估模型在推理时计算。
- FFHQ 的图像来自公开图片社区，使用时应遵守 FFHQ 原始发布说明和各图像的许可/使用条款。**不要把本实验数据或生成图直接重新发布为新的公开人脸数据集。**

### 1.2 划分

| 子集 | 数量 | 用途 |
|---|---:|---|
| train | 16,000 | 几何/语义 X′ 构建与 LoRA 训练 |
| val | 2,000 | 验证与 checkpoint 观察 |
| test | 2,000 | 最终指标与 Kaggle 提交流程 |

训练、验证、测试互不重叠。用于 Kaggle 的 2,000 个测试 ID 与 `face_dataset_test.csv` 一一对应。

### 1.3 原始目录

原始课程数据目录的典型结构：

```text
face_dataset/
├── images/              FFHQ 子集图像，文件名为数字（如 62694.png）
├── test.csv             id,image_path
└── sample_submission.csv
```

`test.csv` 的 `image_path` 指向 `face_dataset/` 下的图像，例如：

```csv
id,image_path
face_00001,images/62694.png
face_00002,images/62700.png
```

本仓库根目录的 `face_dataset_test.csv` 与 `scripts/test.csv` 保留这份 2,000 行映射，供提交脚本按 ID 查找图片；图片本身不随仓库分发。

## 2. 实验目录

训练/评估脚本按以下目录布局工作（均相对于项目根目录）：

```text
face_data/
├── train/               16,000 张原始训练图
├── val/                  2,000 张验证图
└── test/                 2,000 张测试图

face_dataset_test.csv    测试 ID → image_path 映射
```

测试集最终生成图片的命名：

```text
<test id>.png
```

例如 `face_00001.png`。提交脚本 `scripts/make_submission.py` 会校验 2,000 个 ID 是否完整、是否有重复、图片是否可读，并统一写入 `id,image_b64`。

## 3. 几何掩码 X′ 数据集

### 3.1 生成方式

运行：

```bash
bash scripts/build_full16_remote.sh
```

脚本先建立 8 个训练分片，再为每个 shard 运行 `scripts/build_dataset.py`。几何版本使用：

- 人脸关键点/轮廓凸包或 5 点椭圆；
- 掩码膨胀（`dilate=40`，最终 16k 构建）；
- 每张图 8 个候选、30 步 DDIM、`init_from=0.3`、候选选择后 40 步匿名精修；
- 候选 0 与 baseline 相同，不作为 X′；
- 筛选条件与标记见 `scripts/build_dataset.py` 的 `manifest.csv`。

输出：

```text
data/dataset_16k/
├── shard0/
│   ├── train/
│   ├── val/
│   ├── preview/
│   ├── manifest.csv
│   └── build_log.txt
├── shard1/
...
```

### 3.2 文件命名

每个样本由三个核心文件组成：

```text
<stem>_00_orig512.png    对齐后的 512×512 原图 X0
<stem>_01_mask.png       二值重绘掩码 M
<stem>_04_xprime.png     强监督目标 X′
```

`preview/` 中的图片只用于人工检查，不参与训练。`manifest.csv` 记录候选选择过程，字段为：

```text
stem, split, seed, src, xprime_k, init_used, sim_nonid, sim_id,
quality, score, diff_vs_c0, refined, sim_id_after, status, note
```

其中：

- `xprime_k`：最终选中的候选编号（排除候选 0）；
- `sim_id`：候选与原图/目标相关的身份余弦；
- `sim_nonid`、`quality`、`score`、`diff_vs_c0`：候选评分与差异；
- `sim_id_after`：匿名精修后的身份余弦；
- `status`：`ok` 或 `relaxed`；`relaxed` 表示未达到身份阈值；
- `note`：失败/筛选备注。

几何版本最终用于训练的 X′ 来自 16,000 张训练图；受构建/筛选过程影响，最终有效训练对约为 15,840 组（几何训练步数与之对应）。

## 4. 语义掩码 X′ 数据集

运行：

```bash
bash semantic_v1/run_pipeline.sh
```

语义版本使用 `semantic_v1/build_semantic_dataset.py`：

- 语义解析器：FaceParseNet50（`third_party/Face-Anonymization/FaceParsing`）；
- 解析类别 19 类；
- 可编辑类别：`[1,2,3,4,5,6,7,10,11,12]`；
- 排除类别 3（眼镜），并对排除区域做 7×7 膨胀；
- 每张图 8 个候选、30 步 DDIM、`init_from=0.45`、`init_jitter=0.08`、40 步精修；
- 训练/验证划分与几何版本一致。

输出：

```text
semantic_v1/data/
├── shard0/
│   ├── train/
│   ├── val/
│   ├── preview/
│   ├── manifest.csv
│   └── build_log.txt
...
```

文件命名、`manifest.csv` 字段与几何版本相同，只是 `_01_mask.png` 为语义掩码。最终语义训练使用约 15,997 组 X′。

## 5. 数据集不随仓库分发的原因

1. 真实人脸图片有独立的隐私与许可限制；
2. FFHQ 图像数量大（20,000 张）；
3. 模型权重和 X′ 中间结果体积大，不适合放入普通 Git 仓库；
4. 本仓库只保留代码、配置、说明和 2,000 行 ID 映射，便于公开审查与复现。

本仓库的 `.gitignore` 已排除 `face_data/`、`data/`、`semantic_v1/data/`、权重、输出和日志。请不要强制把数据集/权重提交到公开仓库。

## 6. 需要准备的文件清单

复现前至少需要：

```text
face_data/train/               16,000 张图
face_data/val/                  2,000 张图
face_data/test/                 2,000 张图
face_dataset_test.csv           2,000 行 ID 映射（已随仓库提供）
models/w600k_r50.onnx           ArcFace 权重
models/genderage.onnx           性别/年龄权重
models/lora_g_arc1000_v7.pt     LoRA 初始化
models/lora_g_full16k_v7.pt     几何最终模型
models/e_mean_full16k_v7.pt     非身份特征均值
semantic_v1/models/lora_g_full16k_semantic_v1.pt  语义最终模型
third_party/Face-Anonymization/assets/face_parsing/38_G.pth  FaceParseNet50 权重
```

对应的下载/获取说明见根目录 `README.md` 和 `models/README.md`。

## 7. 使用边界

- 本数据仅用于课程实验和学术复现；
- 不要将原始人脸、匿名化结果或生成图用于身份冒用、规避人脸识别或其他违法用途；
- 本仓库的语义掩码和几何掩码参数只针对 512×512 对齐人脸；对严重遮挡、侧脸、低分辨率和透明眼镜，解析可能失败；
- 评估指标中的身份余弦越低，匿名化越强；nonid/LPIPS/SSIM 等仅作为效用和质量的代理，不能替代人工评价与下游任务验证。
