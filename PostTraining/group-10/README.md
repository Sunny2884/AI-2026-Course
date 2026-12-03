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

## 环境与准备

实验环境为 Python 3.12、PyTorch 2.8.0、Transformers 4.57.1、PEFT 0.18.1、TRL 0.24.0、Gradio 5.50.0，训练使用 A100 80GB。以下首先从课程仓库根目录进入本组代码目录：

```bash
cd PostTraining/group-10/code
uv venv --python 3.12
source .venv/bin/activate

git clone https://github.com/hiyouga/LLaMAFactory.git LlamaFactory
git -C LlamaFactory checkout c683e59edd8f893abc5e1403184a1d0644817d2a
uv pip install -r requirements.txt -e ./LlamaFactory

hf download Qwen/Qwen2.5-Omni-7B --local-dir models/Qwen2.5-Omni-7B
export OMNI_MODEL_PATH="$PWD/models/Qwen2.5-Omni-7B"
python tools/configure_local.py --model models/Qwen2.5-Omni-7B
```

之后的命令均在 `code/` 下执行。每次重新打开终端运行推理时，先激活环境并设置 `OMNI_MODEL_PATH`。

将课程提供的数据放在以下目录：

```text
code/Dataset/
├── train.jsonl
├── val.jsonl
├── test_release.jsonl
├── sample_submission.csv
└── videos/
```

训练配置采用继续 LoRA 微调流程，需要准备配置所指向的起始 adapter；蒸馏实验还使用课程内部整理的 `Dataset/codex_train_annotation_v1/` 材料。数据、补充标注和模型权重保存在本地。仅运行原始基线时，需要基座模型和课程数据。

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

### 交互式 Demo

准备选定权重后启动：

```bash
CUDA_VISIBLE_DEVICES=0 python -m scripts.demo.app --port 7860
```

浏览器访问 `http://127.0.0.1:7860`，上传视频或选择本地验证集示例，比较原始与后训练模型；出现澄清问题后填写回答并更新判断。支持单模型与多模型方案切换。

选定权重目录见 `code/scripts/eval/test_submissions.py` 中的 `STAGES`；已保存的门限和权重 SHA256 位于 `code/artifacts/inference/`，由配置工具安装到对应输出目录。新训练权重应重新在验证集评估并生成匹配的门限配置。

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

本次提交包含源代码、配置、汇总统计图和运行说明。课程视频、样本级标注、私人报告、运行缓存、环境及模型权重保存在本地，组内 `.gitignore` 对应排除这些文件。汇总结果可直接在 GitHub 查看。
