# 图像生成作业：基于联合监督扩散引导的人脸匿名化（V3）—— 可运行代码与测试结果

本文件夹是 V3 最终版本的整理交付包：`code/` 为可运行的修改后源码，`results/` 为正式测试结果与对比指标，`tools/` 为打包与评测脚本。原 `01`～`09` 备份目录中的最终代码与测试结果已合并整理到本文件夹，本文件夹即唯一交付版本。

**更新记录**

| 日期 | 更新内容 |
|---|---|
| 2026-12-23 | 整理为 `code/` + `results/` + `tools/` 单一交付文件夹；补入 V3 最终配置 `code/configs/joint_loss/v3.json`；重写 README（项目简介、环境要求、安装与使用方法、运行命令、结果展示）；核对 `submission.csv` 与关键源码哈希与原包一致 |

---

## 一、项目简介

本项目基于 ICASSP 2026 论文 *Controllable Localized Face Anonymization via Diffusion Inpainting*（Face-Anonymization，`https://github.com/parham1998/Face-Anonymization`）完成人脸匿名化图像生成，并在此基础上实现 V3 版本改进。

- **任务**：对输入人脸图像的人脸区域进行匿名化重绘，在隐藏身份的同时尽量保持非身份属性（表情、性别、年龄感等）与原图一致，背景区域保持不变。
- **基础方法**：使用预训练的 Stable Diffusion 2 Inpainting 模型（`512-inpainting-ema.ckpt`）对原图人脸区域重绘；扩散主干与所有特征网络全程冻结，**不重新训练模型权重**，只在反向去噪过程中对潜变量施加梯度引导。
- **V3 改进（最终版本）**：在去噪采样中引入显式联合监督损失，对潜变量做带裁剪的梯度引导：

  `L = 1.0·L_attr + 2.0·L_id + 10.0·L_bg + 0.75·L_perc + 0.05·L_texture + 0.75·L_expression`

  | 损失项 | 含义 | 监督网络 |
  |---|---|---|
  | `L_attr` 非身份属性保持 | FaRL CLS / patch token 平均余弦距离 | FaRL |
  | `L_id` 身份匿名化 | 人脸相似度 hinge，超过 0.30 才惩罚 | FaceNet（VGGFace2） |
  | `L_bg` 背景保持 | 掩码外区域 L1 | — |
  | `L_perc` 感知一致性 | 人脸区域相对匿名监督图 X' 的 LPIPS | LPIPS |
  | `L_texture` 纹理正则 | 抑制超过监督图的高频变化 | — |
  | `L_expression` 表情保持（**V3 新增**） | 2D-FAN 68 点关键点归一化表情几何差异 | 2D-FAN |

- **引导调度**：前 30% 去噪步关闭引导，随后 10% 步线性爬升到强度 75，单样本梯度 RMS 裁剪上限 0.01；采样使用 45 步 DDIM、512×512 分辨率、seed 0。
- **最终提交**：`results/submission.csv`，包含官方 `test.csv` 全部 2000 个测试 ID 的生成结果。

### 目录结构

| 路径 | 内容 |
|---|---|
| `code/` | **可运行的 V3 修改后源码**（完整工程）：`main.py`、`optimization.py`、`criteria/joint_loss.py`、`criteria/expression_loss.py`、`ldm/`、`configs/`、`scripts/`、`tests/`、`clip/`、`FaceParsing/`、`requirements.txt` 等；`code/configs/joint_loss/v3.json` 为 V3 最终配置；`code/README.md`、`JOINT_LOSS_README.md`、`VALIDATION_STATUS.md` 为上游说明与联合损失设计记录 |
| `results/submission.csv` | V3 正式测试提交文件（2000 行，`id,image_b64`） |
| `results/submission.check.json`、`latest_status.json` | 提交文件校验记录与完成状态（2000/2000，2026-11-04 21:02:10 完成） |
| `results/提交图_JPEG256/` | 从提交 CSV 原样提取的 2000 张 256×256 JPEG（按测试 ID 命名 `face_00001.jpg` ～ `face_02000.jpg`） |
| `results/v3_trial/` | V3 表情保持三图验证试验：`metrics/`（`summary.json`、`expression.json`、`per_image_metrics.csv`）、`preview/`（对比图与三张生成图）、`loss_logs/`（每步损失日志）、`run_manifest.json`、`trial_manifest.json`、`status.json` |
| `results/v2_trial/` | V2 配置下同三张验证图的对比试验（`metrics/`、`preview/`、`v2.json` 等），用于与 V3 配对比较 |
| `results/baseline_comparison_2000/` | 上一版联合损失与基线的 2000 张对比指标（`summary_2000.csv`、`TEST_RESULTS.md`、`per_image_metrics_2000.csv`、对比图），**非 V3 结果** |
| `tools/export_image_csv.py` | 严格图片打包脚本（导出后逐行解码校验并生成 `.check.json`） |
| `tools/make_submission.py` | 按 `test.csv` 把生成图打包为提交 CSV |
| `tools/test.csv`、`val.csv` | 官方测试集/验证集索引 |
| `tools/evaluation/` | 评测与审计脚本（隐私/属性/质量指标、候选筛选、报告生成等） |
| `tools/server_env/` | 原服务器环境记录（Ubuntu、Python、torch、显卡、pip freeze） |

---

## 二、环境要求

原实验服务器环境（记录见 `tools/server_env/`）：

| 项目 | 要求 / 实际版本 |
|---|---|
| 操作系统 | Linux（原环境 Ubuntu 20.04.6 LTS） |
| GPU | NVIDIA GPU，显存 ≥ 24 GB（原环境 RTX 3090 24 GB）；**推理需要 CUDA** |
| Python | 3.10.11 |
| PyTorch | 2.0.1（CUDA 11.7 编译版本） |
| 磁盘 | 权重与输出需要较大空间；脚本会在可用空间低于 4 GiB 时停止 |

主要 Python 依赖（完整列表见 `code/requirements.txt` 与 `tools/server_env/pip_freeze.txt`）：

- `torch`、`torchvision`、`numpy==1.26.4`、`pillow==10.2.0`、`scipy`
- `omegaconf`、`einops`、`opencv-python`、`regex`、`ftfy`
- `facenet-pytorch`、`transformers`、`open-clip-torch==2.16.0`
- `lpips`（`criteria/joint_loss.py` 直接导入，**不在** `requirements.txt` 中，需单独安装）
- `pytorch_lightning`、`inplace_abn`、`flash-attention`（上游要求，可按环境调整）
- 评测脚本另需 `piq`、`pandas`、`scikit-image`、`matplotlib`、`reportlab`

> Windows 本地环境仅适合阅读代码、查看结果和上传 CSV；生成需要 Linux/CUDA。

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

### 3.2 准备模型权重与测试数据

本文件夹不包含权重与原始图像，需要另行准备：

1. **权重**（本地备份 `服务器备份_20261103/04_model_weights.zip`），放到 `code/assets/` 或配置中指定的路径：

   ```text
   code/assets/
   ├─ ldm/512-inpainting-ema.ckpt                 # Stable Diffusion 2 Inpainting 主干
   ├─ farl/FaRL-Base-Patch16-LAIONFace20M-ep64.pth
   └─ ...（CLIP ViT-B/16、FaceNet VGGFace2、SqueezeNet、2D-FAN fan.zip 放在配置指定路径）
   ```

   人脸解析模型 `assets/face_parsing/38_G.pth` 仅在不使用 `--simple_mask` 时需要；本项目命令使用 `--simple_mask`。

2. **测试数据**：`tools/test.csv` 对应的 2000 张测试原图（放入一个目录）；以及筛选出的匿名监督图 X'（与原图同名，放入另一个目录；`target_path` 也支持单张图片路径）。

3. **修改权重路径**：`code/configs/joint_loss/v3.json` 中 `clip_checkpoint`、`facenet_checkpoint`、`squeezenet_checkpoint`、`expression_checkpoint` 为原服务器绝对路径，`farl_checkpoint` 为相对 `code/` 的路径，运行前改为本机实际路径。

### 3.3 V3 配置说明（`code/configs/joint_loss/v3.json`）

| 参数 | 取值 | 说明 |
|---|---|---|
| `attr_weight` | 1.0 | 非身份属性保持 |
| `identity_weight` | 2.0 | 身份匿名化 |
| `background_weight` | 10.0 | 背景保持 |
| `perceptual_weight` | 0.75 | 感知一致性 |
| `texture_weight` | 0.05 | 纹理正则 |
| `expression_weight` | 0.75 | 表情保持（V3 新增） |
| `identity_margin` | 0.3 | 身份相似度边界 |
| `guidance_strength` | 75.0 | 引导强度 |
| `max_grad_rms` | 0.01 | 梯度的 RMS 上限 |
| `start_fraction` / `ramp_fraction` | 0.3 / 0.1 | 引导关闭阶段与爬升阶段占比 |

`code/configs/joint_loss/` 下另保留 `selected_joint.json`（上一版联合损失配置）和四组消融配置（`attr_only`、`attr_identity`、`attr_quality`、`joint_v1` 等），供对照使用。

### 3.4 直接提交（无需运行模型）

`results/submission.csv` 即为最终提交文件：

- 大小 25,156,106 字节，SHA-256 `e7ac0aab1a2128302d554ddae2b2d28745d384c17f8cfa2aa4700d8e465bd1d3`
- 两列 `id,image_b64`，表头 + 2000 行，与 `tools/test.csv` 逐行对应
- 每张为 256×256 JPEG（quality 75）的 Base64 编码，无占位图

在 Kaggle 比赛页面 **Submit Predictions** 上传该文件即可。本地校验：

```powershell
Get-FileHash -Algorithm SHA256 ".\results\submission.csv"
```

---

## 四、运行命令

以下命令均假设已进入 `code/` 并完成权重与数据准备；`/path/to/...` 需替换为实际路径。

### 4.1 单元测试与 CPU 预检（无需 GPU、不生成图像）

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
  --diffusion_steps 45 \
  --image_size 512 \
  --optim_weight 0 \
  --simple_mask \
  --skip_reid \
  --seed 0 \
  --resume
```

- 输出目录必须是 `code/results/` 下的新目录；相同目录仅允许相同配置/代码续跑（由 `run_manifest.json` 校验）。
- `FULL_SHARED_STATE` 必须设置（保存掩码/潜变量的共享目录）；`FULL_SAVE_LATENTS=0` 表示不保存原始潜变量以节省空间，需要保存时设为 `1`。
- `--resume` 按图像断点续跑：已完成样本跳过，未完成样本整张重算。
- 输出：`results/test2000/images/`（512×512 PNG）、`masks/`、`completed/`、`run_manifest.json`、`gpu_stats.json`、`loss_logs/`。
- 无 CUDA 时 `--joint_loss_config` 模式会主动报错，可先用 4.1 的 CPU 预检验证实现。

### 4.3 将生成图打包为提交 CSV

```bash
# 方式一：使用 make_submission.py（图片名需与 test.csv 的 ID 一致，如 face_00001.png）
python ../tools/make_submission.py /path/to/generated_images \
  --test ../tools/test.csv --output submission.csv
```

方式二：调用 `tools/export_image_csv.py` 中的 `write_csv(records, images, output, expected)`，导出后逐行 Base64 解码回读校验并生成 `.check.json`。

### 4.4 评测脚本

```bash
python ../tools/evaluation/evaluate_results.py --help        # 隐私/属性/质量评价
python ../tools/evaluation/evaluate_joint_results.py --help  # 联合损失配对评价（全图 + 人脸裁剪）
python ../tools/evaluation/audit_final_joint.py --help       # 校验图像、完成标记、损失日志与评价覆盖
python ../tools/evaluation/summarize_joint_experiment.py --help
```

评测脚本的默认路径以原服务器目录结构为参考，使用时按实际路径传参。

---

## 五、结果展示

### 5.1 V3 正式测试结果（2000 张）

- 完成时间：2026-11-04 21:02:10（北京时间），2000/2000 全部完成，中位速度约 18.5 秒/张。
- 提交文件：`results/submission.csv`（校验见 `results/submission.check.json`：2000 行、`id,image_b64`、256×256 JPEG q75、`placeholders_used: false`）。
- 预览图：`results/提交图_JPEG256/face_00001.jpg` ～ `face_02000.jpg`。

### 5.2 V2 与 V3 表情保持三图对比

三张验证图（`val_00001` / `val_01001` / `val_02000`，原文件 55846 / 59243 / 62691）上的配对指标（`results/v3_trial/metrics/summary.json` 与 `expression.json`）：

| 指标 | V2 | V3 |
|---|---:|---:|
| 身份相似度 identity_similarity（越低越匿名） | 0.1631 | 0.1643 |
| 人脸裁剪身份相似度 identity_crop_similarity | 0.1286 | 0.1102 |
| 属性相似度 attribute_similarity（越高越保持） | 0.8429 | 0.8501 |
| **表情 blendshape 平均绝对差（越低越好）** | 0.0658 | **0.0546** |
| 监督图人脸 LPIPS supervision_face_lpips | 0.0250 | 0.0265 |
| 背景 L1 background_l1 | 0.01163 | 0.01163 |
| SSIM | 0.7712 | 0.7721 |

V3 对比图（Original / V2 / V3）：

![V3 对比图](results/v3_trial/preview/comparison.png)

- V3 三张验证图：`results/v3_trial/preview/val_00001_v3.png`、`val_01001_v3.png`、`val_02000_v3.png`
- V2 三张验证图：`results/v2_trial/preview/val_00001_v2.png`、`val_01001_v2.png`、`val_02000_v2.png`

### 5.3 上一版联合损失与基线 2000 张对比

`results/baseline_comparison_2000/` 为**上一版**联合损失与基线的对比结果（2026-11-03 完成），**不是 V3 的 Kaggle 得分**：

| 指标 | Baseline | 上一版 Joint |
|---|---:|---:|
| identity_similarity | 0.3868 | 0.2932 |
| identity_crop_similarity | 0.3232 | 0.1917 |
| attribute_similarity | 0.8390 | 0.8385 |
| background_l1 | 0.01764 | 0.01736 |
| supervision_face_lpips | 0.0685 | 0.0638 |
| ssim | 0.7225 | 0.7219 |
| brisque | 8.158 | 8.363 |

![上一版联合损失对比](results/baseline_comparison_2000/comparison_test_first8.png)

### 5.4 说明与限制

- 三张图的 V2/V3 对比是固定样本的小规模验证试验，用于确认表情保持项的效果，不代表 2000 张全量统计。
- 本文件夹不包含模型权重、原始人脸数据、2000 张 512×512 PNG 原件和 V3 全量运行日志；复跑需按第三节准备资源。
- `code/scripts/run_joint.sh`、`run_selected_suite.sh` 为原服务器脚本，含原服务器绝对路径（`/root/rivermind-data/...`）与 tmux 用法，迁移时需修改。
- `results/baseline_comparison_2000/` 中的指标与对比图属于上一版方法，不能当作 V3 结果提交。

---

## 六、常见问题与核对方法

### 6.1 只保留某个子文件夹能运行吗？

- 只保留 `results/` 或 `results/v3_trial/`：只能查看结果和日志，不能运行模型（试验记录中只有部分源码片段）。
- 运行模型需要 `code/` 完整源码 + `code/configs/joint_loss/v3.json` + 权重 + 原始数据 + Linux CUDA 环境。
- 只交作业/上传 Kaggle：只用 `results/submission.csv` 即可，无需运行。

### 6.2 提交文件快速核对（Python）

```python
import csv
with open('results/submission.csv', newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    rows = list(reader)
print(reader.fieldnames, len(rows), rows[0]['id'], len(rows[0]['image_b64']))
# 期望：['id', 'image_b64'] 2000 face_00001 <Base64 长度>
```

### 6.3 权重从哪里获取？

本文件夹不包含模型权重。旧模型权重在本地 `服务器备份_20261103/04_model_weights.zip`；V3 新增的 2D-FAN `fan.zip`（`expression_checkpoint`）需从原服务器 `/root/rivermind-data/face_expression_v3_trial_20261104/fan.zip` 获取，SHA-256 为 `cd938726adb1f15f361263cce2db9cb820c42585fa8796ec72ce19107f369a46`。

### 6.4 运行时常见报错

- `No CUDA GPU`：`--joint_loss_config` 模式要求 CUDA；无卡时请只用 4.1 的 CPU 单元测试与预检。
- `Joint outputs must be a fresh directory inside this copy/results/`：`--anonymized_image_dir` 必须是 `code/results/` 下的目录。
- `KeyError: 'FULL_SHARED_STATE'`：运行前需设置 `FULL_SHARED_STATE` 环境变量（见 4.2）。
- `Output belongs to a different configuration/code version`：该输出目录已被其他配置占用，换新目录，不要混跑。
