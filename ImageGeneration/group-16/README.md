# 图像生成作业：基于联合监督扩散引导的人脸匿名化（V3）

## 一、项目简介

本项目基于 ICASSP 2026 论文 *Controllable Localized Face Anonymization via Diffusion Inpainting*（Face-Anonymization）的上游代码，完成人脸匿名化图像生成任务。

- **任务**：对输入人脸图像的人脸区域进行匿名化重绘，在隐藏身份的同时尽量保持非身份属性（表情、性别、年龄感等），背景区域保持不变。
- **基础方法**：使用冻结的 Stable Diffusion 2 Inpainting 模型（`512-inpainting-ema.ckpt`）重绘人脸区域；模型权重不训练，仅在反向去噪过程中对潜变量施加梯度引导。
- **V3 改进**：在去噪采样中引入显式联合监督损失，对潜变量做带裁剪的梯度引导：

  `L = 1.0·L_attr + 2.0·L_id + 10.0·L_bg + 0.75·L_perc + 0.05·L_texture + 0.75·L_expression`

  | 损失项 | 含义 | 监督网络 |
  |---|---|---|
  | `L_attr` | 非身份属性保持（CLS / patch token 平均余弦距离） | FaRL |
  | `L_id` | 身份匿名化（相似度超过 0.30 才惩罚） | FaceNet（VGGFace2） |
  | `L_bg` | 掩码外背景 L1 保持 | — |
  | `L_perc` | 人脸区域相对匿名监督图 X' 的 LPIPS | LPIPS |
  | `L_texture` | 抑制超过监督图的高频变化 | — |
  | `L_expression` | 表情保持（**V3 新增**，68 点关键点归一化表情几何） | 2D-FAN |

- **引导调度**：前 30% 去噪步关闭引导，随后 10% 步线性爬升到强度 75，单样本梯度 RMS 裁剪上限 0.01；45 步 DDIM、512×512、seed 0。
- **最终提交**：官方 `test.csv` 全部 2000 个测试 ID 的生成结果，格式为 `id,image_b64`（256×256 JPEG quality 75 的 Base64）。

### 目录结构

| 路径 | 内容 |
|---|---|
| `code/` | 可运行的 V3 修改后完整源码：`main.py`、`optimization.py`、`criteria/joint_loss.py`、`criteria/expression_loss.py`、`ldm/`、`configs/`、`scripts/`、`tests/`、`clip/`、`FaceParsing/`、`requirements.txt` 等；V3 最终配置为 `code/configs/joint_loss/v3.json` |
| `tools/` | 打包与评测脚本：`export_image_csv.py`、`make_submission.py`、`test.csv`、`val.csv`、`evaluation/`（评测与审计脚本）、`server_env/`（原服务器环境记录） |
| `results/` | 少量结果示例：V3 表情保持对比图与三张验证图、上一版 2000 张对比图与汇总指标、4 张正式提交图示例（256×256 JPEG） |
| `README.md` | 本说明 |

> 完整测试结果（`submission.csv`、2000 张预览图、逐图指标与损失日志，约 50 MB）因体积原因未提交到仓库，仅保留上述示例，完整文件在本地备份中。

---

## 二、环境要求

原实验服务器环境（记录见 `tools/server_env/`）：

| 项目 | 要求 / 实际版本 |
|---|---|
| 操作系统 | Linux（原环境 Ubuntu 20.04.6 LTS） |
| GPU | NVIDIA GPU，显存 ≥ 24 GB（原环境 RTX 3090 24 GB）；推理需要 CUDA |
| Python | 3.10.11 |
| PyTorch | 2.0.1（CUDA 11.7） |
| 磁盘 | 权重与输出占用较大；可用空间低于 4 GiB 时脚本会停止 |

主要 Python 依赖：`torch`、`torchvision`、`numpy==1.26.4`、`pillow==10.2.0`、`scipy`、`omegaconf`、`einops`、`opencv-python`、`regex`、`ftfy`、`facenet-pytorch`、`transformers`、`open-clip-torch==2.16.0`、`lpips`；评测脚本另需 `piq`、`pandas`、`scikit-image`、`matplotlib`、`reportlab`。完整列表见 `code/requirements.txt` 与 `tools/server_env/pip_freeze.txt`。

> Windows 本地仅适合阅读代码和查看结果，生成需要 Linux + CUDA。

---

## 三、安装与使用方法

### 3.1 安装依赖

```bash
cd code
python -m venv ../venv && source ../venv/bin/activate   # 或使用 conda，Python 3.10

pip install torch==2.0.1 torchvision --index-url https://download.pytorch.org/whl/cu117
pip install -r requirements.txt
pip install lpips piq pandas scikit-image matplotlib reportlab
```

说明：`requirements.txt` 中的 torch 安装行为上游推荐版本（2.2.2 + cu121），请按本机 CUDA 环境选择。

### 3.2 准备权重与数据

本仓库不包含模型权重和原始图像，运行前需另行准备：

1. **权重**放到 `code/assets/` 或配置指定路径：
   - `assets/ldm/512-inpainting-ema.ckpt`（Stable Diffusion 2 Inpainting 主干）
   - `assets/farl/FaRL-Base-Patch16-LAIONFace20M-ep64.pth`
   - CLIP `ViT-B-16.pt`、FaceNet VGGFace2、SqueezeNet、2D-FAN `fan.zip`
   - 不使用 `--simple_mask` 时还需 `assets/face_parsing/38_G.pth`
2. **测试数据**：`tools/test.csv` 对应的测试原图目录，以及筛选出的匿名监督图 X' 目录（与原图同名；`target_path` 也支持单张图片）。
3. **修改配置路径**：`code/configs/joint_loss/v3.json` 中 `clip_checkpoint`、`facenet_checkpoint`、`squeezenet_checkpoint`、`expression_checkpoint` 为原服务器绝对路径，`farl_checkpoint` 为相对 `code/` 的路径，需改为本机实际路径。

### 3.3 V3 配置（`code/configs/joint_loss/v3.json`）

| 参数 | 取值 | 参数 | 取值 |
|---|---|---|---|
| `attr_weight` | 1.0 | `expression_weight` | 0.75 |
| `identity_weight` | 2.0 | `identity_margin` | 0.3 |
| `background_weight` | 10.0 | `guidance_strength` | 75.0 |
| `perceptual_weight` | 0.75 | `max_grad_rms` | 0.01 |
| `texture_weight` | 0.05 | `start_fraction` / `ramp_fraction` | 0.3 / 0.1 |

`code/configs/joint_loss/` 下另保留 `selected_joint.json`（上一版配置）和 `attr_only`、`attr_identity`、`attr_quality`、`joint_v1` 等消融配置。

---

## 四、运行命令

以下命令均假设已进入 `code/` 并完成权重与数据准备，`/path/to/...` 需替换为实际路径。

### 4.1 单元测试与 CPU 预检（无需 GPU）

```bash
cd code
python -m unittest discover -s tests -p 'test_joint*.py' -v
python scripts/preflight_joint.py --real-models
```

### 4.2 V3 生成（Linux + CUDA）

```bash
cd code

CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 \
FULL_SHARED_STATE=results/shared_state FULL_SAVE_LATENTS=0 \
python main.py \
  --source_dir  /path/to/test_images \
  --target_path /path/to/supervision_xprime/images \
  --anonymized_image_dir results/test2000 \
  --joint_loss_config configs/joint_loss/v3.json \
  --diffusion_steps 45 --image_size 512 \
  --optim_weight 0 --simple_mask --skip_reid --seed 0 --resume
```

- 输出目录必须是 `code/results/` 下的新目录；同一目录只允许相同配置/代码续跑（由 `run_manifest.json` 校验）。
- `FULL_SHARED_STATE` 必须设置；`--resume` 按图像断点续跑，已完成样本跳过、未完成样本整张重算。
- 输出：`results/test2000/images/`（512×512 PNG）、`masks/`、`completed/`、`run_manifest.json`、`loss_logs/` 等。

### 4.3 打包提交 CSV

```bash
# 图片名需与 test.csv 的 ID 一致（如 face_00001.png）
python ../tools/make_submission.py /path/to/generated_images \
  --test ../tools/test.csv --output submission.csv
```

也可调用 `tools/export_image_csv.py` 中的 `write_csv(records, images, output, expected)`，导出后逐行解码校验并生成 `.check.json`。

### 4.4 评测

```bash
python ../tools/evaluation/evaluate_results.py --help        # 隐私/属性/质量评价
python ../tools/evaluation/evaluate_joint_results.py --help  # 联合损失配对评价
python ../tools/evaluation/audit_final_joint.py --help       # 图像、完成标记与日志审计
```

评测脚本默认路径以原服务器目录结构为参考，使用时按实际路径传参。

---

## 五、结果展示

### 5.1 V3 正式测试（2000 张）

- 完成时间：2026-11-04 21:02:10（北京时间），2000/2000 全部完成，中位速度约 18.5 秒/张。
- 提交文件 `submission.csv`：25,156,106 字节，SHA-256 `e7ac0aab1a2128302d554ddae2b2d28745d384c17f8cfa2aa4700d8e465bd1d3`；`id,image_b64` 两列，表头 + 2000 行，与 `tools/test.csv` 逐行对应；256×256 JPEG q75 Base64，无占位图。
- 提交图示例（从 `submission.csv` 提取，`results/提交图_JPEG256/`）：

  | face_00001 | face_00500 | face_01000 | face_02000 |
  |---|---|---|---|
  | ![face_00001](results/提交图_JPEG256/face_00001.jpg) | ![face_00500](results/提交图_JPEG256/face_00500.jpg) | ![face_01000](results/提交图_JPEG256/face_01000.jpg) | ![face_02000](results/提交图_JPEG256/face_02000.jpg) |

### 5.2 V2 与 V3 表情保持对比（三张验证图）

验证图 `val_00001` / `val_01001` / `val_02000` 上的配对指标：

| 指标 | V2 | V3 |
|---|---:|---:|
| identity_similarity（越低越匿名） | 0.1631 | 0.1643 |
| identity_crop_similarity | 0.1286 | 0.1102 |
| attribute_similarity（越高越保持） | 0.8429 | 0.8501 |
| **表情 blendshape 平均绝对差（越低越好）** | 0.0658 | **0.0546** |
| supervision_face_lpips | 0.0250 | 0.0265 |
| background_l1 | 0.01163 | 0.01163 |
| SSIM | 0.7712 | 0.7721 |

V3 表情保持项使表情差异由 0.0658 降至 0.0546，属性保持略有提升，身份相似度与画质基本持平。

对比图（每行一张验证图，从左到右为 Original / V2 / V3）：

![V3 对比图](results/v3_trial/preview/comparison.png)

V3 三张验证图：

| val_00001 | val_01001 | val_02000 |
|---|---|---|
| ![val_00001_v3](results/v3_trial/preview/val_00001_v3.png) | ![val_01001_v3](results/v3_trial/preview/val_01001_v3.png) | ![val_02000_v3](results/v3_trial/preview/val_02000_v3.png) |

### 5.3 上一版联合损失与基线 2000 张对比

以下为**上一版**联合损失与基线的对比结果（非 V3 得分）：

| 指标 | Baseline | 上一版 Joint |
|---|---:|---:|
| identity_similarity | 0.3868 | 0.2932 |
| identity_crop_similarity | 0.3232 | 0.1917 |
| attribute_similarity | 0.8390 | 0.8385 |
| background_l1 | 0.01764 | 0.01736 |
| supervision_face_lpips | 0.0685 | 0.0638 |
| ssim | 0.7225 | 0.7219 |
| brisque | 8.158 | 8.363 |

对比预览图（前 8 张测试图，来自 `results/baseline_comparison_2000/comparison_test_first8.png`）：

![上一版联合损失对比](results/baseline_comparison_2000/comparison_test_first8.png)

### 5.4 说明

- 三张图的 V2/V3 对比为固定样本的小规模验证试验，不代表 2000 张全量统计。
- 本仓库不含模型权重、原始人脸数据、512×512 PNG 原件和全量运行日志；复跑需按第三节准备资源。
- `code/scripts/run_joint.sh`、`run_selected_suite.sh` 为原服务器脚本，含 `/root/rivermind-data/...` 绝对路径，迁移时需修改。
- 仓库中 `results/` 仅保留少量示例（对比图、验证图、提交图示例、汇总指标）；完整结果文件（`submission.csv`、2000 张预览图、逐图指标、损失日志）保留在本地备份中。
