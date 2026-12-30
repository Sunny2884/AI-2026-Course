# RAG（检索增强生成）｜第七组

**人工智能原理与应用（2026）课程大作业**

## 1. 项目简介

本项目为基于检索增强生成与批判反馈强化学习的多跳问答系统。面向 2WikiMultiHopQA 数据集，构建 Qwen2.5 初始回答、LLaMA-3.1 批判反馈与答案修正机制，并使用监督微调和 PPO 强化学习优化批判策略。系统支持普通 RAG、SFT Critic 与 PPO Critic 三种模式及统一评测。

## 2. 目录结构

| 目录 | 功能 |
|---|---|
| code/ordinary_rag/ | 数据预处理、Qwen 初始回答 |
| code/sft_critic/ | 监督微调、LoRA 批判与多轮修正 |
| code/reward_model/ | 轨迹级奖励计算、偏好对与 RM 训练 |
| code/ppo_critic/ | PPO-LoRA、奖励桥接、价值头和消融实验 |
| code/evaluation/ | 固定 2691 题的三系统统一评测 |
| code/analysis/ | 统计分析、可视化与案例分析 |
| code/kaggle_submission/ | 官方测试集预测与提交文件校验 |
| code/rag/、code/261101/ | 数据准备位置、示例及输入归档说明 |
| results/ | 统一评测结果与可视化 |

各模块的具体入口及配置参见 [代码项目说明](code/README.md)。

## 3. 环境配置

- Python（各模块使用对应依赖环境，Kaggle 推理环境及统计环境分别采用适配的 Python 版本）。
- GPU 训练使用 CUDA 版本的 PyTorch，具体版本按 SFT、RM、PPO 模块的依赖配置与实验设备选择。
- 生成与修正模型：Qwen2.5-7B-Instruct；批判模型：LLaMA-3.1-8B-Instruct。
- API 密钥由环境变量 SILICONFLOW_API_KEY 提供。

基础依赖：

    cd code
    python -m pip install -r requirements.txt

各模块在各自环境安装对应 requirements 文件、PPO environment 约束和模型依赖，详见 [环境与使用方法](code/README.md#环境配置)。

## 4. 数据准备与运行

按照 [数据输入说明](code/rag/README.md) 和 [实验归档说明](code/261101/README.md)，准备课程 2WikiMultiHopQA 数据、相应模型基座及权重、固定评测输入。数据和模型路径按各模块 README 指定。

### 普通 RAG

在 code/rag 目录执行：

    python ../ordinary_rag/data_processor_api.py
    python ../ordinary_rag/siliconflow_initial_rag.py --data_jsonl processed_data/test_eval_api.jsonl --output_log logs/qwen_initial_test_eval_3000.jsonl

### SFT、RM、PPO

- [SFT Critic](code/sft_critic/README.md)：监督标注、训练、批判修正和端到端流程。
- [Reward Model](code/reward_model/README.md)：轨迹奖励、偏好样本及奖励模型训练。
- [PPO Critic](code/ppo_critic/README.md)：训练配置、训练入口及检查点评测。

### 评测与统计分析

按 [统一评测说明](code/evaluation/README.md) 准备固定数据及结果，在 code/evaluation 中运行：

    python code/compute_metrics.py --output analysis/recomputed

按 [统计分析说明](code/analysis/README.md) 准备原始评测归档，从 code/analysis 中运行：

    python scripts/analyze_results.py
    python scripts/extract_cases.py
    python scripts/plot_results.py
    python scripts/build_metric_summary.py

Kaggle 官方无标签测试集的 12,576 题预测流程见 [提交预测模块](code/kaggle_submission/README.md)。

## 5. 运行结果

统一评测集包含 2,691 道有标签问题，三种模型共享 Top-10 检索文档、初始回答与评分定义。

| 系统 | Accuracy | Exact Match | 平均修正次数 | 组合 Wall (s/question) |
|---|---:|---:|---:|---:|
| Ordinary RAG | 43.1067% | 39.6878% | 0.0000 | 4.9639 |
| SFT Critic | 46.3768% | 42.4749% | 1.0015 | 14.6899 |
| PPO Critic | 46.5255% | 41.9918% | 1.3805 | 17.5815 |

Accuracy 与 EM 采用各自归一化匹配规则；组合 Wall 基于同一组 2,689 道流程共同成功题，定义为历史初始成功请求时间与已记录后处理耗时之和。完整统计口径见 [实验指标](results/metrics.md)。

### 准确率与严格匹配率

![Accuracy and Exact Match comparison](results/Fig1_accuracy_em_comparison.svg)

### 推理时间对比

![Inference time comparison](results/Fig5_inference_time_comparison.svg)

## 6. 实验材料获取与结果复现

**Built with Llama**

获取入口：课程教师发布的北航云盘「大作业」作业提交链接。进入该共享目录，选中第七组的补充归档并下载。

- 下载文件：`第七组-RAG-补.zip`（1,706,753,925 字节，约 1.71 GB）
- SHA-256：`aafbce1581b5fde53030bdbab31fa7dd39763af3734664642ba19e6f4c1d9750`

将 ZIP 解压到新的临时目录，参考以下路径放置各文件。校验清单 SHA256SUMS.txt 随包提供。

### 6.1 归档及存放目录

| 文件 / 目录 | 用途与放置方式 |
|---|---|
| `2WikiMultiHopQA_Data_processed.zip` | 预处理数据和 Ordinary RAG 初始生成材料。原样放入课程项目 `code/261101/`；其中 `processed_data/`、`logs/`、`demos.json` 解压至 `code/rag/` 对应路径。 |
| `task3_person1_handoff_2691.zip` | 固定 2,691 题、初始回答缓存、三种系统逐题结果、轨迹和统计。原样放入 `code/261101/`；其中 `task3_person1_handoff/data/`、`results/`、`traces/` 合并到 `code/evaluation/` 对应目录。 |
| `liuran-ppo-submission.zip` | 训练与评测归档，包含 SFT、PPO checkpoint-275 等 LoRA adapter 与有关配置。原样放入 `code/261101/`，完整解压出 `liuran-ppo-submission/`。 |
| `model_recovery/` | 完整基座的配置、分词器、许可、SHA-256 清单、原始 LLaMA 权重获取方法和 PPO 合并基座无损恢复材料。复制到 `code/261101/model_recovery/`。 |
| `SHA256SUMS.txt` | 本包文件的 SHA-256，解压后可校验。 |

### 6.2 2,691 题离线结果复现

从 `task3_person1_handoff_2691.zip` 提取以下六个文件至 `code/evaluation/`：

- `data/eval_2691.jsonl`
- `data/qwen_initial_2691.jsonl`
- `results/selected_ids_2691.json`
- `results/systems/baseline/results.jsonl`
- `results/systems/sft/results.jsonl`
- `results/systems/ppo275/results.jsonl`

进入 `code/evaluation/` 执行：

    python -m pip install -r requirements-analysis.txt
    python code/compute_metrics.py --output analysis/recomputed

三系统 Accuracy/Exact Match 分别为 43.1067%/39.6878%、46.3768%/42.4749%、46.5255%/41.9918%。固定样本共 2691 道，组合 Wall 使用 2689 道共同成功题。轨迹案例分析另需提取 traces。该流程使用原始逐题记录，不加载模型。

### 6.3 完整基座恢复与重新推理

模型基座使用原始 LLaMA-3.1-8B-Instruct 和 SFT 合并后 PPO 基座，完整原始归档中的 9 个权重分片、11 个评测所需配置/分词器/索引文件均已比对正式评测 SHA-256。为便于课程云盘传输，本包存储公开基座的获取信息与组内合并模型相对于原始权重的逐字节无损异或增量。

#### 6.3.1 准备公开原始权重

进入 `code/261101/model_recovery/`。保留本包内 `models/Llama-3.1-8B-Instruct/` 中已经核验的配置、分词器与索引。取得以下固定版本的四个 safetensors 文件，放入此目录。

- [Meta 官方权重入口](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)（遵循模型许可）
- [四个权重分片 SHA-256 已匹配的固定版本](https://huggingface.co/unsloth/Llama-3.1-8B-Instruct/tree/4699cc75b550f9c6f3173fb80f4703b62d946aa5)

例如使用 Hugging Face CLI（仅获取四个分片）：

    hf download unsloth/Llama-3.1-8B-Instruct --revision 4699cc75b550f9c6f3173fb80f4703b62d946aa5 --include "model-*-of-00004.safetensors" --local-dir models/Llama-3.1-8B-Instruct

#### 6.3.2 无损恢复 PPO 合并基座

    python -m pip install numpy
    python restore_merged.py --raw-base models/Llama-3.1-8B-Instruct --output restored/critic_sft_merged

恢复过程按原始模型索引和历史目标权重头重建 5 个分片，逐分片计算 SHA-256 并与原归档的正式评测指纹比对。已使用完整原始基座执行全量无损恢复校验，五个恢复分片的 SHA-256 全部与正式评测记录一致。使用新的输出目录，不修改公开基座与 adapter。若仅需要验证，可将 --output ... 改成 --verify-only。

#### 6.3.3 运行统一评测

在 Linux/WSL CUDA 环境中，进入 `code/evaluation/`，安装 `requirements-inference.txt`。模型目录分别设为：

- **SFT**：`../261101/model_recovery/models/Llama-3.1-8B-Instruct/`；adapter `../261101/liuran-ppo-submission/models/sft_critic/`
- **PPO**：`../261101/model_recovery/restored/critic_sft_merged/`；adapter `../261101/liuran-ppo-submission/runs/5090-ppo-revision-v2-credit-001/checkpoint/checkpoint-275/`

运行前先预检，以下以 SFT 为例：

    python code/run_evaluation.py --system sft --data data/eval_2691.jsonl --initial-log data/qwen_initial_2691.jsonl --ids-file results/selected_ids_2691.json --base-model ../261101/model_recovery/models/Llama-3.1-8B-Instruct --adapter ../261101/liuran-ppo-submission/models/sft_critic --output analysis/preflight_sft --check-only

PPO 使用 --system ppo、对应基座和 adapter，指定独立输出目录。预检通过后配置 SILICONFLOW_API_KEY 环境变量，移除 --check-only 并指定新的输出目录，即可执行固定模型、评测数据与解码配置的推理。

### 6.4 许可与校验

模型许可、Notice、使用政策和权重来源见 model_recovery/models/ 下两个目录及 MODEL_CHECKSUMS.json。复现使用原始模型许可约束。2WikiMultiHopQA 数据来源见 [Ho et al., COLING 2020](https://aclanthology.org/2020.coling-main.580/) 及课程数据约定。课程云盘归档提供数据、模型与复现材料；GitHub 仓库提供源代码和运行说明。
