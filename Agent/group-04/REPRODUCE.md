# 可复现协议

- 固定测试集：`data/splits/test_200.json`，不得重新抽样。
- Baseline：E1，BM25 Top-50 → Llama 任务 Agent → Top-5。
- 继承 Optimized：E7，Hybrid Top-50 → BGE → 覆盖诊断 Agent → 至多一次补充检索 → 原始 Query BGE → Top-5。
- 本轮 Optimized：E8，保留 E7 主链路，增加确定性停止/补搜查询门控、每源 10 条和最多 20 条新增候选限制；写入独立目录，不复用 E7 预测。
- Agent 不接收 Gold；补充检索仅使用诊断生成的短查询。
- E7/E8 保存初始、补充、新增、最终候选及决策有效性；E8 另存决策来源和策略阻断原因。
- `python scripts/prepare_data.py --write-manifest` 生成资源 SHA-256 清单。

原实验机是 V100 32GB。当前接手电脑是 RTX 5060 Ti 8GB，只完成轻量验证；16GB 路径通过量化 Llama 服务、模型分阶段加载和可调 batch 设计，但没有在 16GB V100 实机上验证，不应把兼容设计表述为实测通过。

## Anaconda 独立环境

Windows 推荐用 `environment.yml` 固定 Python 3.10、PyTorch 2.3/CUDA 12.1 和项目依赖：

```powershell
.\run.ps1 -Action Setup
.\run.ps1 -Action Doctor
.\run.ps1 -Action Test
```

`Doctor` 失败时先修复环境，不要用缺少 `mcp` 或 `PyMuPDF` 的 Anaconda base 环境做课程验收。

## V100 16GB 与 32GB

| 项目 | V100 32GB 原实验 | V100 16GB 兼容路径 |
|---|---|---|
| Llama | Transformers FP16，本机实测峰值约 23.1GB | 必须使用 4-bit llama.cpp/兼容 OpenAI 服务；未在 16GB 实机验证 |
| BGE Dense/Reranker | CUDA FP16，默认 batch 64/8 | 建议 batch 16/4；必要时设置 `LIT_AGENT_REUSE_EMBEDDING_MODELS=0` |
| 模型驻留 | 可让 Llama 与检索模型共享 32GB | 优先把量化 Llama 作为独立服务，检索请求结束释放 Dense/BGE |
| 结论表述 | 可报告既有实测结果 | 只能报告兼容设计，完成真实运行前不能写“已验证” |

## Windows 本机复现

- [当前接手电脑轻量复现记录](docs/current_machine_validation.md)
- [前任 RTX 4090 本机硬件、运行环境与重跑入口（继承档案）](docs/local_reproduction.md)
- [2026-11-24 前任本机复现结果（继承档案）](results/local_reproduction/windows_2026-11-24/README.md)
