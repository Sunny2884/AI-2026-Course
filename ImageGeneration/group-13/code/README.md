# 身份感知扩散人脸匿名化：复现代码包

本目录是课程实验“基于身份感知的扩散人脸匿名化：LoRA适配与几何/语义掩码权衡”的**最终复现代码**。每个流程只保留最终使用的一版脚本；GitHub 仓库不包含旧版本、备份、PPT、报告、日志、模型权重、数据集和中间生成结果。权重获取与最终语义模型说明见 **[WEIGHTS.md](WEIGHTS.md)**；项目权重已上传北航云盘：[13组图像生成权重包](https://bhpan.buaa.edu.cn/link/AA7404FBD340D7407DB43EE37599BA9458)（文件夹名 `13组图像生成权重包`，永久有效）。本地完整提交材料中已保留全部模型缓存。

> 数据集、目录、字段格式和重新生成步骤详见 **[DATASET.md](DATASET.md)**；权重、原文件名、放置路径与北航云盘入口见 **[WEIGHTS.md](WEIGHTS.md)**；第三方源码与资产的许可说明见 **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**。

- 最终语义模型：全量语义掩码 + LoRA 0.6，8 卡 DDP 训练 4,000 步。
- 最终几何模型：几何掩码 + LoRA 0.6，单卡训练 15,840 步。
- 两版 LoRA 均为 rank=16、alpha=16，仅训练 U-Net 注意力层适配器；VAE、Text Encoder、ArcFace、非身份编码器和 LPIPS 冻结。
- 实验报告中的 Kaggle 提交使用最终语义模型（LoRA scale=0.6）。

## 1. 目录结构

```text
face_anon_repro/
├── README.md                      本文件
├── WEIGHTS.md                     权重获取、原文件名、放置路径与最终语义模型
├── DATASET.md                     数据集、X′ 格式与字段说明
├── THIRD_PARTY_NOTICES.md         第三方代码/资产的来源与许可提示
├── .gitignore                     不提交数据集、权重、输出和日志
├── .gitattributes                 统一文本换行
├── requirements.txt               关键 Python 依赖
├── environment.yml                Conda 环境定义
├── activate_faceanon.sh           原服务器的环境激活脚本
├── check_env.py                   环境检查
├── face_dataset_test.csv          2,000 个测试 ID 与图片路径
├── configs/
│   ├── default.yaml               几何 X′ 构建配置
│   ├── full16k_v7.yaml            几何模型推理/训练配置
│   └── localized_simple.yaml      Localized-simple 基线配置
├── src/                           主代码（模型、损失、管线、评估、掩码）
├── scripts/
│   ├── build_dataset.py           几何掩码 X′ 构建
│   ├── build_full16_remote.sh     16k 训练集分片 + 几何 X′ 构建
│   ├── train_g.py                 几何版本 LoRA 训练
│   ├── train_full16k_v7.sh        几何版本最终训练（15,840 步）
│   ├── eval_lora.py               几何/LoRA=0 评估
│   ├── eval_lora06_remote.sh      几何版本 2,000 张测试评估
│   ├── localized_simple_baseline.py      Localized-simple 图像生成
│   ├── run_localized_simple_remote.sh    8 分片生成 Localized-simple
│   ├── eval_localized_full.py     Localized-simple 全指标（CPU）
│   ├── eval_semantic_mask.py      语义模型 2,000 张测试评估
│   ├── run_semantic_v1_eval_s06.sh      语义模型 8 分片评估
│   ├── merge_eval_shards.py       合并几何/LoRA 分片（per_image.csv）
│   ├── merge_shard_summaries.py   合并语义/Localized 分片 summary.csv
│   ├── stage_*_submission.py      按 test ID 整理生成图
│   ├── make_submission.py         打包 Kaggle submission.csv
│   ├── download_models.py         下载 ArcFace w600k_r50.onnx
│   ├── download_parser.py         下载 FaceParsing 的 38_G.pth
│   └── test.csv                   与 face_dataset_test.csv 相同的 ID 映射
├── semantic_v1/
│   ├── build_semantic_dataset.py  语义掩码 X′ 构建
│   ├── train_g_ddp.py             语义版本 8 卡 DDP LoRA 训练
│   ├── train_semantic_v1.sh       语义版本最终训练（4,000 步）
│   └── run_pipeline.sh            语义 X′ 构建 + 8 卡训练的便捷脚本
├── third_party/
│   ├── Face-Anonymization/FaceParsing/    FaceParseNet50 源码
│   └── Face-Anonymization/assets/face_parsing/README.md
└── third_party_patch/
    └── FaceParsing_networks_init.py        懒加载 parser 网络的补丁
```

## 2. 最终结果（用于核对复现是否一致）

2,000 张测试图像，LoRA scale=0.6，推理 30 步 DDIM、512×512：

| 方法 | id↓ | id_F↓ | nonid↑ | LPIPS↓ | SSIM↑ | Score↑ | Kaggle |
|---|---:|---:|---:|---:|---:|---:|---:|
| Localized-simple | 0.1721 | 0.3394 | 0.8187 | 0.2488 | 0.6544 | 0.4247 | 26.2887 |
| LoRA=0 | 0.1861 | 0.4156 | 0.7002 | 0.2334 | 0.7104 | 0.2813 | / |
| Geometric mask + LoRA0.6 | 0.1005 | 0.2408 | 0.7233 | 0.2308 | 0.6996 | 0.4761 | 35.41989 |
| Full semantic mask + LoRA0.6 | 0.1555 | 0.3281 | 0.9091 | 0.1332 | 0.8110 | 0.5716 | 38.0271 |

说明：Localized-simple 是简化基线，不是官方 Localized 权重；LoRA=0 未提交 Kaggle。几何版与语义版的训练步数/卡数不同，不能当作严格的控制变量实验。

## 3. 运行前准备

### 3.1 代码放置位置

本包中的服务器脚本按原实验路径编写：

```text
/home/chy/face_anon
```

复现时请把本目录内容放到该路径（或同步修改脚本中的 `cd`、`ROOT` 和模型路径）。Windows 本地不建议直接运行训练脚本；本地只适合查看代码和打包。

### 3.2 环境

原服务器环境为 Python 3.10 + PyTorch 2.2.2 + CUDA 12.1，推荐使用：

```bash
source activate_faceanon.sh
# 或者使用 environment.yml 创建环境
```

`requirements.txt` 是本实验使用的主要依赖；`environment.yml` 是原始的 Conda 环境定义。若脱离原服务器，请按 CUDA 版本先安装 `torch`/`torchvision`，再安装其余依赖。`activate_faceanon.sh` 中的 `/home/chy/anaconda3/...` 是原服务器路径，需要按实际环境修改。

### 3.3 必需权重（GitHub 仓库不附带；本地完整材料已包含）

项目专用权重通过北航云盘发布（入口、原文件名、放置路径和 SHA256 见 [`WEIGHTS.md`](WEIGHTS.md)）；公开预训练模型按原来源准备。本地完整提交材料 `13组_图像生成_完整提交材料` 中已按以下路径放好全部模型缓存，不需要手工复制。

| 文件 | 用途 |
|---|---|
| `models/w600k_r50.onnx` | ArcFace 身份编码器 |
| `models/genderage.onnx` | 性别/年龄属性评估 |
| `models/lora_g_arc1000_v7.pt` | 几何/语义训练的初始化 LoRA |
| `models/lora_g_full16k_v7.pt` | 最终几何模型 |
| `models/e_mean_full16k_v7.pt` | 几何/语义评估使用的非身份特征均值 |
| `semantic_v1/models/lora_g_full16k_semantic_v1.pt` | **最终语义模型（课程报告 / Kaggle 使用）** |
| `semantic_v1/models/e_mean_semantic_v1.pt` | 语义训练产出的非身份均值 |
| `third_party/Face-Anonymization/assets/face_parsing/38_G.pth` | FaceParseNet50 权重 |

另外需要：

- Stable Diffusion Inpainting 权重：`runwayml/stable-diffusion-inpainting`，由 `diffusers` 通过 Hugging Face cache 加载；
- FaceNet 权重：由 `facenet-pytorch` 首次运行时自动下载；
- `w600k_r50.onnx` 可由 `python scripts/download_models.py` 下载；
- `38_G.pth` 可由 `python scripts/download_parser.py` 下载（脚本中的 Google Drive 文件 ID 为原实验使用的权重）。

GitHub 仓库不包含权重和数据集，避免把大文件混入代码仓库；本项目发布的权重包和本地完整提交材料中已包含复现所需的项目权重，公开预训练模型缓存也已保留在本地完整材料中。

### 3.4 数据目录

训练/测试数据按原实验布局放回项目根目录：

```text
face_data/
├── train/    16,000 张 FFHQ 训练图像
├── val/       2,000 张验证图像
└── test/      2,000 张测试图像
face_dataset_test.csv   测试集 id → image_path 映射
```

`scripts/test.csv` 与 `face_dataset_test.csv` 为同一份 2,000 行映射。FFHQ 原数据共 20,000 张，按 16,000/2,000/2,000 划分；`face_data/test` 的 2,000 张是最终测试集。

## 4. 复现步骤

以下命令均在 `/home/chy/face_anon` 下执行。

### 4.1 构建几何掩码 X′

```bash
bash scripts/build_full16_remote.sh
```

该脚本会把 `face_data/train` 的 16,000 张图像分到 8 个 shard，并为每个 shard 启动 `build_dataset.py`。脚本本身只负责启动后台任务，不等待结束；请等待所有 `scripts/build_dataset.py` 进程结束（或查看 `logs/build16_shard*.log`）后，确认：

```text
data/dataset_16k/shard0..7/{train,val}/
```

再进入训练。几何掩码 X′ 构建使用 8 个候选、30 步 DDIM、`init_from=0.3`、40 步精修。

### 4.2 训练几何版本（最终 15,840 步）

```bash
bash scripts/train_full16k_v7.sh
```

该脚本使用单张 GPU、`configs/default.yaml` 的初始化 LoRA、`train_g.py` 训练；输出：

```text
models/lora_g_full16k_v7.pt
models/e_mean_full16k_v7.pt
```

### 4.3 构建语义掩码 X′ 并训练语义版本（最终 4,000 步）

```bash
bash semantic_v1/run_pipeline.sh
```

流程为：

1. 8 个 GPU 并行运行 `semantic_v1/build_semantic_dataset.py`，生成 `semantic_v1/data/shard0..7`（最终 15,997 组 X′）；
2. 调用 `semantic_v1/train_semantic_v1.sh`，用 `torchrun --nproc_per_node=8` 运行 `train_g_ddp.py` 4,000 步；
3. 输出 `semantic_v1/models/lora_g_full16k_semantic_v1.pt` 和 `semantic_v1/models/e_mean_semantic_v1.pt`。

注意：语义 pipeline 中的 `run_pipeline.sh` 使用 `limit 2000`/shard；如果数据量或路径不同，请调整命令行参数后再运行。

### 4.4 评估几何模型与 LoRA=0

```bash
bash scripts/eval_lora06_remote.sh
```

该脚本把 2,000 张测试图分成 8 个 shard，使用 `eval_lora.py` 对同一模型同时生成/评估：

- `pretrained`：不加载 LoRA 的预训练生成器（即 LoRA=0 对照）；
- `lora`：几何 LoRA，LoRA scale=0.6。

结果在 `outputs/eval_full16k_v7_lora06/`。合并规则：

```bash
python scripts/merge_eval_shards.py outputs/eval_full16k_v7_lora06
```

### 4.5 评估语义模型

```bash
bash scripts/run_semantic_v1_eval_s06.sh
python scripts/merge_shard_summaries.py \
  --root outputs/semantic_v1_eval_4000_s06 \
  --method semantic_lora06
```

`eval_semantic_mask.py` 会写入每个 shard 的 `summary.csv`；合并后得到 2,000 张图像的语义模型指标。

### 4.6 Localized-simple 基线

生成：

```bash
bash scripts/run_localized_simple_remote.sh
```

该脚本使用预训练生成器 + 目标图梯度引导，不使用 LoRA、不使用 X′、不使用候选筛选；目标图为 `face_data/val/55846.png`。

生成后计算全指标（CPU 即可，不加载生成器）：

```bash
for i in 0 1 2 3 4 5 6 7; do
  OMP_NUM_THREADS=1 python scripts/eval_localized_full.py \
    --shard $i --num_shards 8 \
    --pred_dir outputs/localized_simple \
    --out_dir outputs/localized_simple_metrics_full
done
python scripts/merge_shard_summaries.py \
  --root outputs/localized_simple_metrics_full \
  --method localized_simple
```

### 4.7 指标口径

- `id` / `id_F`：ArcFace/FaceNet 身份余弦，越低匿名化越强；
- `nonid` / `nonid_raw`：冻结 ResNet18-layer3 非身份特征余弦，越高非身份信息保留越好；
- `LPIPS`、`SSIM`、`face LPIPS`、`face SSIM`、`bg SSIM`：感知/结构/局部/背景质量；
- `crease`：眼睑褶皱能量比，越接近 1 越好；
- `NME`：五官关键点偏移，越低越好；
- `gender`：性别保持率；`age`：年龄误差；
- 内部 `Score = nonid − 2×id − 0.2×LPIPS`；
- Kaggle 分数与内部 Score 不是同一评价体系。

### 4.8 生成 Kaggle 提交

语义模型：

```bash
python scripts/stage_semantic_v1_s06_submission.py
python scripts/make_submission.py \
  outputs/semantic_v1_submission_images_s06 \
  --test face_dataset_test.csv \
  --output submission.csv
```

几何模型 / Localized 基线分别使用 `stage_geometric_submission.py`、`stage_localized_submission.py`，再调用同一个 `make_submission.py`。`make_submission.py` 会检查 2,000 个 ID 完整、图片可读，并统一为 256×256 JPEG 后写入 `id,image_b64`。

## 5. 关键实现说明

### 5.1 模型与掩码

- 生成器：Stable Diffusion Inpainting，9 通道 U-Net（带噪 latent、掩码、masked latent）；
- 几何掩码：106 点轮廓凸包/5 点椭圆 + 膨胀，`dilate=40`（训练 X′ 构建）或配置值；
- 语义掩码：FaceParseNet50 19 类，取 `[1,2,3,4,5,6,7,10,11,12]`，从可编辑区域中排除类别 3（眼镜）并做 7×7 膨胀；
- X′：每张图 8 个候选 ×30 步 DDIM，排除候选 0，按身份、非身份、质量和与 baseline 的差异选优；部分样本标记为 `relaxed`；
- LoRA：只训练 U-Net attention 的 `to_q/to_k/to_v/to_out.0`，rank/alpha=16/16，约 3.19M 参数；
- 语义版本训练：8 卡 DDP、4,000 步、batch/accum 配置见 `semantic_v1/train_semantic_v1.sh`；
- 几何版本训练：单卡、15,840 步、512 分辨率，见 `scripts/train_full16k_v7.sh`。

### 5.2 需要保留的限制

1. Localized-simple 不是官方 Localized；没有官方 SD2 权重和自适应属性引导，因此不能把本包数值当成官方复现；
2. 几何版与语义版的训练卡数、步数、X′ 构建配置不同，不是严格的控制变量实验；
3. 验证集只有 20 张，checkpoint 选择存在不确定性；
4. 语义掩码对透明眼镜、遮挡、侧脸和低分辨率人脸可能失败；关键点不足时回退到几何掩码；
5. GitHub 仓库不包含训练数据、项目和公开模型权重以及生成结果；项目权重通过北航云盘发布，本地完整提交材料中已保留全部模型缓存。

## 6. 结果文件位置（复现后生成）

```text
outputs/eval_full16k_v7_lora06/summary.csv       几何 + LoRA=0
outputs/semantic_v1_eval_4000_s06/summary.csv    语义模型
outputs/localized_simple_metrics_full/summary.csv Localized-simple
outputs/eval_full16k_v7_lora06/per_image.csv     几何逐图结果
outputs/semantic_v1_eval_4000_s06/per_image.csv  语义逐图结果
```

最终报告使用的关键对照表与结果说明见根目录报告（不在本代码包内）。

## 7. 上传到 GitHub

本目录已包含 `.gitignore`，会排除 `face_data/`、`data/`、`semantic_v1/data/`、权重、输出、日志和缓存。上传前建议先检查：

```bash
cd face_anon_repro
git init
git add .
git status --short
```

`git status` 中不应出现图片、`.pt`/`.pth`/`.onnx` 权重、`outputs/`、`logs/`。确认后再提交：

```bash
git commit -m "Add final reproduction code and dataset description"
git branch -M main
git remote add origin https://github.com/<your-account>/<your-repo>.git
git push -u origin main
```

如果仓库计划公开，请自行选择项目许可证，并先阅读 `THIRD_PARTY_NOTICES.md`；FaceParsing 源码和所有模型/数据集资产的许可需要分别确认。

