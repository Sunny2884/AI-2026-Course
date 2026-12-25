# 第五组：多跳问答中的 RAG 批判与修正

本项目在 2WikiMultiHopQA 上研究独立批判模型如何帮助 RAG 回答模型修正多跳推理错误。回答模型为 Qwen2.5-7B-Instruct，批判模型基于 Llama-3.1-8B-Instruct。组内比较普通 RAG、AlignRAG 的固定和自动修正，以及 SFT、GRPO、SFT + GRPO 三种批判模型训练方案。

## 目录

```text
RAG/group-05/
├── README.md              # 项目、运行方法和结果
├── .gitignore             # 本组生成文件的忽略规则
├── code/                  # 源码、配置和测试
└── materials/
    ├── report.pdf         # 课程报告
    └── slides.pptx        # 汇报 PPT
```

## 环境与数据

代码在 Linux、NVIDIA GPU 环境下运行，依赖 PyTorch、Transformers、vLLM、LLaMA-Factory 和 FlashRAG。运行前需自行准备 Qwen2.5-7B-Instruct、Llama-3.1-8B-Instruct 模型权重，以及带检索文档的 2WikiMultiHopQA 数据。课程仓库不存放数据集、模型权重和训练检查点。

原实验脚本使用服务器上的绝对路径。迁移到其他机器时，先修改 `code/configs/` 中的数据和模型路径，以及 `code/run_sft_stop_pipeline.sh`、`code/run_sft_grpo_pipeline.sh` 中的环境与基线结果路径。

## 主要代码与运行入口

在 `code/` 目录下运行以下命令；运行前配置好 GPU、模型和数据路径。

| 实验 | 入口 |
| --- | --- |
| 普通 RAG | `bash run_phase1_rag.sh` |
| AlignRAG-fixed | `run_local_eval.sh` 的 Phase 2（批判）和 Phase 3（修正），设置 `ITERS=1` |
| AlignRAG-auto | `bash run_alignrag_auto.sh` |
| SFT | `bash start_sft_stop.sh` |
| GRPO | `python -m train.grpo_stop --config configs/grpo_stop.json`，再用 `train/merge_stop_adapter.py` 合并模型并评估 |
| SFT + GRPO | `bash start_sft_grpo.sh` |

核心推理实现在 `code/eval/inference_vllm.py` 和 `code/eval/auto_stop.py`，批判模型训练实现在 `code/train/`，测试位于 `code/tests/`。`start_*.sh` 会在后台启动训练，日志和输出写入 `code/logs/` 与 `code/outputs/`。

## 实验结果

下表采用本组课程报告和 PPT 中的结果；其中 SFT + GRPO 的 47.36% 为组内 Kaggle 测试准确率。

| 方案 | Accuracy | 平均修正次数（次/题） | 平均推理时间（秒/题） |
| --- | ---: | ---: | ---: |
| 普通 RAG | 45.10% | 0 | 0.41 |
| AlignRAG-fixed | 50.39% | 1 | 2.62 |
| AlignRAG-auto | 48.58% | 0.856 | 未记录 |
| GRPO | 46.40% | 2.66 | 2.70 |
| SFT | 46.05% | 1.91 | 2.06 |
| SFT + GRPO | 47.36% | 1.889 | 2.054 |

完整的方法、图表与实验分析见 [课程报告](materials/report.pdf) 和 [汇报 PPT](materials/slides.pptx)。
