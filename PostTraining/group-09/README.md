# 多模态视频情感分析课程项目

本项目基于 CH-SIMS v2 和课程补充数据，对 Qwen 多模态模型做监督微调与强化学习后训练。模型输出整体情绪、不确定性和澄清追问。测试提交覆盖 734 条样本，使用 `sample_id`、`pred_emotion`、`is_uncertain`、`clarifying_question` 四列。

## 实验结果

| 版本 | Kaggle 公开榜成绩 | 用途 |
| --- | ---: | --- |
| Omni-3B SFT v4，checkpoint-714 | 0.90813 | 3B SFT 阶段产物 |
| Omni-7B SFT v5，checkpoint-118 | 0.91162 | 7B 后训练起点 |
| Omni-7B NF4 RL，自然分层第 10 步 | 0.91117 | 7B NF4 RL 训练版独立提交最高分 |
| Omni-3B 标准 GRPO | 0.92313 | 方法探索 |
| 综合处理候选 | 0.92493 | 过程记录 |
| 最终提交版本 | **0.92597** | SFT v5 情绪预测、7B NF4 RL 不确定性预测及多模型集成与后处理 |

公开榜成绩按技术报告第 7.6 节记录。本地验证分用于检查点选择与方法对照，计算口径见[复现指南](code/REPRODUCIBILITY.md)。最终版本的部分中间预测、综合处理步骤及最终 CSV 未随附件提供，具体范围见[最终成绩与复现说明](code/rl/RESULTS_OMNI_7B.md)。

## 代码入口

| 环节 | 入口 |
| --- | --- |
| 数据清洗与指令转换 | [data/](code/data/README.md)、[`scripts/prepare_sft_data.py`](code/scripts/prepare_sft_data.py) |
| 基线评测 | [`scripts/run_baselines.sh`](code/scripts/run_baselines.sh)、`code/` 根目录下三个 `*_baseline.py` |
| 3B/4B SFT 训练、选模与推理 | [scripts/](code/scripts/README.md)、[configs/](code/configs/README.md)、[SFT 实验报告](code/reports/sft/README.md) |
| Omni-7B SFT v5 | [训练与推理记录](code/reports/sft/omni7b_v5_results.md)、[`scripts/run_omni7b_sft_v5.sh`](code/scripts/run_omni7b_sft_v5.sh) |
| Omni-3B 标准 GRPO | [训练入口](code/rl/train_grpo.py)、[奖励函数](code/rl/reward.py)、[推理入口](code/rl/inference.py) |
| Omni-7B NF4 RL | [方法与运行条件](code/rl/OMNI_7B_METHOD.md)、[最终成绩与复现说明](code/rl/RESULTS_OMNI_7B.md) |
| 已保存结果、探索实验和历史源码 | `code/output/`、[experiments/](code/experiments/README.md)、[archive/](code/archive/README.md) |

## 快速核对

以下命令在 `code/` 下执行。奖励函数与提交格式测试仅使用 Python 标准库。

```bash
python rl/test_reward.py
python rl/test_make_submission.py
```

也可用包内测试清单验证一份已保存预测的格式与覆盖情况。命令将校验后的 CSV 写入新文件。

```bash
python rl/make_submission.py --strict \
  --test-file data/cleaned/test/test_omni_clean.jsonl \
  --input output/rl/grpo_4bit/submission.csv \
  --output output/rl/grpo_4bit/validated_submission.csv
```

安装 PyYAML、PyTorch 和 Transformers 后，可运行 `python -m unittest discover -s tests` 检查 SFT 选模与字段损失。其中实际 tokenizer 测试需要三个基座的本地 tokenizer 文件。

## 训练与推理

完整运行需要 Linux/CUDA、原始课程数据 `Dataset/` 和模型基座。SFT 训练使用锁定版本的 LLaMAFactory，已有检查点的推理需准备对应 adapter。具体文件和环境配置见[复现指南](code/REPRODUCIBILITY.md)。3B GRPO 的归档提示使用 `videos/...` 相对路径，使用默认训练入口时，在 `code/` 下执行 `ln -s Dataset/videos videos`。训练器默认读取 `rl/data/rl_prompts.jsonl`。
