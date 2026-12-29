# 图像生成作业 — 第13组（group-13）

**题目：** 基于身份感知的扩散人脸匿名化：LoRA 适配与几何/语义掩码权衡

本组提交包含最终复现代码、详细运行说明、数据集说明、最终报告 PDF 和 Kaggle 提交结果展示。GitHub 仓库不提交真实人脸数据、模型权重和生成结果；复现主要结果所需的项目权重通过北航云盘发布，公开预训练模型按来源准备。

## 目录结构

```text
ImageGeneration/group-13/
├── README.md                         本文件
├── .gitignore                        本组忽略规则
├── code/                             项目源代码与配置
│   ├── README.md                     详细复现说明
│   ├── WEIGHTS.md                    权重获取、原文件名、放置路径与最终语义模型说明
│   ├── DATASET.md                    数据集、X′ 格式与字段说明
│   ├── THIRD_PARTY_NOTICES.md        第三方源码与资产说明
│   ├── src/                          模型、掩码、损失、评估、管线
│   ├── scripts/                      数据构建、训练、评估、提交脚本
│   ├── semantic_v1/                  语义掩码 X′ 构建与 8 卡训练
│   ├── configs/                      配置
│   ├── requirements.txt
│   └── environment.yml
└── report/
    └── 13组_图像生成_实验报告.pdf     最终实验报告
```

## 项目简介

本项目使用 Stable Diffusion Inpainting 作为生成器，只训练 U-Net 注意力层中的 LoRA 适配器，冻结 VAE、Text Encoder、ArcFace、非身份特征编码器和 LPIPS。训练前使用预训练生成器离线生成 8 个候选，按身份、非身份、质量和差异筛选强监督目标 X′，再进行 LoRA 适配。

实验比较了四组方法：

1. Localized-simple：目标图 + 局部掩码 + 扩散 inpainting 的简化基线；
2. LoRA=0：未加载匿名化 LoRA 的预训练生成器；
3. Geometric mask：几何凸包/椭圆掩码 + LoRA scale=0.6；
4. Full semantic mask：FaceParseNet50 语义掩码 + LoRA scale=0.6。

主要结论：几何掩码身份改变更强，语义掩码在非身份保持、LPIPS/SSIM 和综合得分上更好。

## 结果展示

2,000 张测试图，LoRA scale=0.6，512×512、30 步 DDIM：

| 方法 | id↓ | id_F↓ | nonid↑ | LPIPS↓ | SSIM↑ | Score↑ | Kaggle↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Localized-simple | 0.1721 | 0.3394 | 0.8187 | 0.2488 | 0.6544 | 0.4247 | 26.2887 |
| LoRA=0 | 0.1861 | 0.4156 | 0.7002 | 0.2334 | 0.7104 | 0.2813 | / |
| Geometric mask + LoRA0.6 | 0.1005 | 0.2408 | 0.7233 | 0.2308 | 0.6996 | 0.4761 | 35.41989 |
| Full semantic mask + LoRA0.6 | 0.1555 | 0.3281 | 0.9091 | 0.1332 | 0.8110 | 0.5716 | 38.0271 |

- 完整实验结果、训练曲线、定性对比和失败案例分析见 **[最终报告 PDF](report/13组_图像生成_实验报告.pdf)**。
- 详细指标定义与报告表格见 `code/README.md` 和最终报告。
- Kaggle 提交由最终语义模型（LoRA scale=0.6）生成；LoRA=0 未提交 Kaggle。

### 结果样例

![人脸匿名化结果样例：原图、Localized-simple、LoRA=0、Final semantic LoRA0.6](report/result_samples.png)

三行样例从左到右依次为：原图、Localized-simple、LoRA=0、最终语义模型（LoRA scale=0.6）。更多结果与失败案例见最终报告。

## 数据集说明

- FFHQ 的 20,000 张图像子集，按 16,000/2,000/2,000 划分为训练/验证/测试集。
- 测试集 2,000 个 ID 及路径映射见 `code/face_dataset_test.csv`。
- 几何掩码：面部轮廓凸包/5 点椭圆 + 膨胀；语义掩码：FaceParseNet50 的 19 类结果，可编辑类别为 `[1,2,3,4,5,6,7,10,11,12]`，排除类别 3（眼镜）并做 7×7 膨胀。
- X′：8 候选 × 30 步 DDIM，排除候选 0，筛选后做 40 次像素级匿名精修；文件命名和 `manifest.csv` 字段见 `code/DATASET.md`。
- **数据不随仓库提交**；请从原课程数据源获取数据。项目权重通过北航云盘发布，公开预训练模型已有来源说明。

## 权重获取

复现主要结果所需的初始化 LoRA、几何最终 LoRA、语义最终 LoRA、非身份均值及 `*_meta.json` 已整理为北航云盘权重包，可直接下载：

**北航云盘链接：** [13组图像生成权重包](https://bhpan.buaa.edu.cn/link/AA7404FBD340D7407DB43EE37599BA9458)  
**文件夹名：** `13组图像生成权重包`  
**有效期限：** 永久有效

权重包内保留原始文件名，下载后按 `code/WEIGHTS.md` 的放置路径放入 `code/`（原实验部署目录 `/home/chy/face_anon`）。关键文件：

| 原文件名 | 放置路径（相对 `code/`） | 作用 |
|---|---|---|
| `lora_g_arc1000_v7.pt` | `models/lora_g_arc1000_v7.pt` | 几何/语义训练共用的初始化 LoRA |
| `lora_g_full16k_v7.pt` | `models/lora_g_full16k_v7.pt` | 几何掩码最终 LoRA |
| `e_mean_full16k_v7.pt` | `models/e_mean_full16k_v7.pt` | 几何/语义评估使用的非身份均值 |
| `lora_g_full16k_semantic_v1.pt` | `semantic_v1/models/lora_g_full16k_semantic_v1.pt` | **课程报告与 Kaggle 提交使用的最终语义模型** |
| `e_mean_semantic_v1.pt` | `semantic_v1/models/e_mean_semantic_v1.pt` | 语义训练产出的非身份均值 |

**最终语义模型权重明确为：** `semantic_v1/models/lora_g_full16k_semantic_v1.pt`（LoRA scale=0.6）；语义评估默认使用 `models/e_mean_full16k_v7.pt`。

完整的原文件名、放置路径、大小、SHA256 和公开预训练模型来源见 `code/WEIGHTS.md`；本地完整提交材料中已保留全部模型缓存，不依赖手工从旧工程复制。

## 环境要求

- Python 3.10
- PyTorch 2.2.2、CUDA 12.1（原实验环境）
- diffusers 0.27.2、transformers 4.40.2、accelerate 0.30.1
- ONNX Runtime、OpenCV、Pillow、scikit-image、scikit-learn、LPIPS、facenet-pytorch 等
- 依赖清单：`code/requirements.txt`、`code/environment.yml`

## 安装与运行命令

> 原实验脚本按服务器路径 `/home/chy/face_anon` 编写。复现时请把 `code/` 内容放到该路径，或修改脚本中的项目根路径。权重和数据的放置约定见 `code/WEIGHTS.md` 与 `code/README.md`。以下命令在 `group-13/code/`（部署后为 `/home/chy/face_anon`）中执行。

```bash
# 1) 环境
source activate_faceanon.sh
# 或：conda env create -f environment.yml && conda activate faceanon

# 2) 准备 face_data/{train,val,test}、模型权重、FaceParsing 权重
#    具体清单见 code/README.md 和 code/models/README.md

# 3) 几何掩码 X′ 构建 + 几何 LoRA 训练
bash scripts/build_full16_remote.sh
bash scripts/train_full16k_v7.sh

# 4) 语义掩码 X′ 构建 + 8 卡 DDP 训练
bash semantic_v1/run_pipeline.sh

# 5) 评估与结果合并
bash scripts/eval_lora06_remote.sh
bash scripts/run_semantic_v1_eval_s06.sh
python scripts/merge_eval_shards.py outputs/eval_full16k_v7_lora06
python scripts/merge_shard_summaries.py \
  --root outputs/semantic_v1_eval_4000_s06 --method semantic_lora06

# 6) Localized-simple 基线与评估
bash scripts/run_localized_simple_remote.sh
for i in 0 1 2 3 4 5 6 7; do
  OMP_NUM_THREADS=1 python scripts/eval_localized_full.py \
    --shard $i --num_shards 8 \
    --pred_dir outputs/localized_simple \
    --out_dir outputs/localized_simple_metrics_full
done

# 7) Kaggle 提交打包
python scripts/stage_semantic_v1_s06_submission.py
python scripts/make_submission.py \
  outputs/semantic_v1_submission_images_s06 \
  --test face_dataset_test.csv --output submission.csv
```

更完整的参数、权重下载、分片说明、指标口径和上传前检查见 `code/README.md`。

## 结果文件位置

- 最终报告：`report/13组_图像生成_实验报告.pdf`
- 详细复现 README：`code/README.md`
- 数据集说明：`code/DATASET.md`
- 原始代码仓库：https://github.com/Chy-7788/face-anonymization-repro
- 本课程提交分支：`group-13`（个人 fork：`Chy-7788/AI-2026-Course`）

## 限制说明

- Localized-simple 是简化基线，不等同于官方 Localized 权重与自适应属性引导实现。
- 几何版本与语义版本的训练卡数、步数和 X′ 构建配置不同，不是严格的控制变量实验。
- 验证集仅 20 张，checkpoint 选择存在不确定性。
- GitHub 仓库不包含数据、模型权重和生成结果；权重通过北航云盘发布，本地完整提交材料中已保留全部模型缓存。
