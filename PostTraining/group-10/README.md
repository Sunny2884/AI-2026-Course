# 第 10 组：视频情感识别与不确定性后训练

- **课程题目**：大模型后训练
- **组号**：10
- **基座模型**：Qwen/Qwen2.5-Omni-7B
- **作业仓库**：[KununK/BUAA_AI_Group10](https://github.com/KununK/BUAA_AI_Group10)
- **项目代码与详细使用说明**：[code/README.md](code/README.md)

## 项目内容

在统一的多模态情感数据上，完成原始模型推理、LoRA 监督微调、GRPO 强化学习后训练、蒸馏及视觉和音频专项训练。模型输出整体情绪、是否需要进一步确认及澄清问题。交互式 Demo 支持同一视频的原始模型与后训练模型对比，并根据用户的补充回答更新判断。

实验主线依次为：原始 Omni 基线、基线推理优化、独立模态 SFT、GRPO、蒸馏数据准备、对照 SFT、蒸馏 SFT、视觉增强训练、音频冲突专项训练。

数据协议中，VT 比较画面与文本，VA 比较画面与音频；M1 为视觉标签，M2 为另一模态标签，M12 为整体标签。后期整体情绪采用正负二分类，独立模态保留中性类别。

## 北航云盘补充材料

从**北航云盘**下载 `第10组-大模型后训练-补.zip`。外层压缩包包含 Demo 视频、PPT、Word 报告和 `复现说明.md`。运行实验时，再解压其中的 `第10组-大模型后训练code.zip`，进入同名源码目录。

下表路径均相对于源码目录。随包权重已放在对应位置，每份包含 `adapter_config.json` 和 `adapter_model.safetensors`。前四行的方案编号与推理脚本的 `STAGES` 一致。[查看 STAGES](code/scripts/eval/test_submissions.py)

| 方案 | 权重目录 | 用途与获取方式 |
| --- | --- | --- |
| `01_teacher_sft800` | `outputs/distill_omni_v3/candidate_adapters/teacher_800/` | 附加实验，复测蒸馏 SFT 的独立结果时选用。权重保存在组内环境。 |
| `02_control_sft800` | `outputs/distill_omni_v3/candidate_adapters/control_800/` | 附加实验，复测对照 SFT 的独立结果时选用。权重保存在组内环境。 |
| `03_v4` | `outputs/vision_omni_v4_joint/candidate_adapters/vision_frozen_language_800/` | 随包提供。用于最终单模型和 Demo，也是多模型方案的视觉分支。 |
| `04_v4_v7` | `outputs/va_conflict_v7/train/` | 随包提供。音频冲突专项 adapter，与 `03_v4` 的权重组合，用于最终多模型和 Demo 的 VA 判断。 |
| SFT800 | `outputs/independent_omni_v2/selected_sft_adapter/` | 随包提供。用于 SFT 评估，也是 GRPO、对照 SFT 和蒸馏 SFT 的起始权重。 |

**蒸馏材料为可选项。** 重新构建对照 SFT 和蒸馏 SFT 的训练数据时，需从组内获取 `sft_labels_binary_filtered.jsonl` 与 `sft_evidence_filtered.jsonl`，放入 `Dataset/codex_train_annotation_v1/distillation/`。使用随包权重复现最终测试结果或运行 Demo 时，可跳过这一步。

## 环境与准备

实验环境为 Python 3.12、PyTorch 2.8.0、Transformers 4.57.1、PEFT 0.18.1、TRL 0.24.0、Gradio 5.50.0，训练使用 A100 80GB。以下命令在源码目录执行。使用北航云盘补充包时，进入解压得到的 `第10组-大模型后训练code/`。使用课程仓库中的代码时，进入 `PostTraining/group-10/code/`。

```bash
uv venv --python 3.12
source .venv/bin/activate

git clone https://github.com/hiyouga/LLaMAFactory.git LlamaFactory
git -C LlamaFactory checkout c683e59edd8f893abc5e1403184a1d0644817d2a
uv pip install -r requirements.txt -e ./LlamaFactory

hf download Qwen/Qwen2.5-Omni-7B --local-dir models/Qwen2.5-Omni-7B
export OMNI_MODEL_PATH="$PWD/models/Qwen2.5-Omni-7B"
python tools/configure_local.py --model models/Qwen2.5-Omni-7B
```

之后的命令均在同一源码目录下执行。每次重新打开终端运行推理时，先激活环境并设置 `OMNI_MODEL_PATH`。路径配置工具会从 `artifacts/inference/` 安装已保存的门限和权重校验信息。

将课程提供的数据放在以下目录：

```text
Dataset/
├── train.jsonl
├── val.jsonl
├── test_release.jsonl
├── sample_submission.csv
└── videos/
```

训练配置采用继续 LoRA 微调流程，起始权重按上表及对应训练配置准备。运行原始基线需要公开基座模型和课程数据。

## 运行方法

### 原始基线

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.common.baseline   --split val --input-mode protocol --label-set ternary   --fps 2 --run-name baseline
```

输出位于 `outputs/baseline/val/` 的时间戳目录，包括预测、指标和日志。

### SFT 与 GRPO

准备起始 adapter 后，构建监督任务、预处理缓存并运行 LLaMAFactory：

```bash
python -m scripts.data.prepare_sft --mode prepare
python -m scripts.data.prepare_sft --mode preprocess
CUDA_VISIBLE_DEVICES=0 python -m scripts.train.sft --max-hours 7
```

GRPO 从选定的 SFT adapter 继续训练，每组采样 4 个回答，使用情绪和模态冲突标注计算奖励，仅更新语言 LoRA：

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.train.grpo   --adapter outputs/independent_omni_v2/selected_sft_adapter   --output-dir outputs/grpo_course   --input-mode independent --groups 192 --group-size 4 --max-hours 5
```

蒸馏、对照和专项训练的入口、配置与评估方法见 [详细使用说明](code/README.md) 及 `code/configs/sft/`。奖励函数位于 `code/scripts/train/rewards.py`，训练循环位于 `code/scripts/train/grpo.py`。

### 最终测试集推理

在**北航云盘包解压出的源码目录**运行以下命令。该版本的 `--final-only` 选项依次运行 `03_v4` 和 `04_v4_v7`，使用随包的两份推理权重。将 `CUDA_VISIBLE_DEVICES` 设为可用的 GPU 编号，使用新的结果目录。

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.eval.test_submissions --final-only --output-root outputs/final_reproduction
```

预测与 `submission.csv` 分别写入 `outputs/final_reproduction/03_v4/` 和 `outputs/final_reproduction/04_v4_v7/`。

### 交互式 Demo

完成上面的模型与路径配置后启动。使用内置验证集示例时需准备 `Dataset/val.jsonl` 和对应视频。

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.demo.app --port 7860
```

浏览器访问 `http://127.0.0.1:7860`，上传视频或选择本地验证集示例，比较原始与后训练模型；出现澄清问题后填写回答并更新判断。支持单模型与多模型方案切换。

单模型 Demo 加载 `03_v4` 的权重，多模型 Demo 在 VA 判断时另加载 `04_v4_v7` 的音频专项权重。新训练权重应重新在验证集评估并生成匹配的门限配置。

## 结果展示

课程总分为 `0.5 × Macro-F1 + 0.3 × 冲突识别率 + 0.2 × 一致样本校准率`。

| 方案 | 验证集加权分数 | Kaggle Public |
| --- | ---: | ---: |
| 原始 Omni 基线 | 0.42794 | 0.56789 |
| 基线推理优化 | — | 0.77091 |
| 独立模态 SFT | 0.89602 | — |
| GRPO | 0.89636 | 0.90261 |
| 对照 SFT + 决策组合 | 0.93037 | 0.93772 |
| 蒸馏 SFT + 决策组合 | 0.93313 | 0.93786 |
| 视觉增强单模型方案 | 0.93635 | 0.93876 |
| 最终多模型方案 | **0.93837** | **0.94958** |

“—”表示现存记录缺少对应结果或该方案未单独提交。组合验证结果采用按视频分组的折外门限，Public 为实际提交反馈。原始基线包含中性预测，后期整体输出正负两类；本地 Macro-F1 按真值与预测标签的并集计算。

- [验证集分项指标 CSV](code/results/validation_metrics.csv)
- [Kaggle Public 分数 CSV](code/results/public_scores.csv)
- [评价口径说明](code/results/README.md)

![Kaggle Public 结果](code/results/public_scores.png)

![各阶段验证指标](code/results/validation_metrics.png)

![推理方式对照](code/results/inference_ablation.png)

## 目录与材料说明

```text
group-10/
├── README.md
├── .gitignore
├── SUBMISSION.json
└── code/
    ├── README.md
    ├── requirements.txt
    ├── configs/sft/
    ├── scripts/
    │   ├── common/
    │   ├── data/
    │   ├── train/
    │   ├── eval/
    │   └── demo/
    ├── tools/configure_local.py
    ├── artifacts/inference/
    └── results/
```

GitHub 提供源代码、配置、汇总统计图和运行说明。复核所需的权重和演示材料见北航云盘补充包，课程数据通过课程渠道获取。
