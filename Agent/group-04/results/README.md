# Results

This directory intentionally contains no fabricated experiment output. Run `prepare`,
`candidates`, and `baseline --method all` with LitSearch access and a running local model.
The CLI writes the exact required JSONL, CSV, JSON, comparison, and manifest artifacts here.

## 本机复现记录

- [2026-11-24 · Windows / RTX 4090](local_reproduction/windows_2026-11-24/README.md) 包含全量重跑、Llama 实测、优化测量和逐查询记录。
- [本机硬件与运行环境](../docs/local_reproduction.md) 记录软件版本、模型、数据路径及启动方式。

## 本轮 E8

受控补搜方案使用独立的 `e8_controlled_decisions.jsonl` 和 `e8_controlled/`，不会覆盖或复用继承的 E7 预测。当前交付包缺少全量语料、索引和 E4 分数文件，因此只保存了决策规则重放与排序稳定性分析；取得资源后运行 `run.ps1 -Action OptimizedDemo` 做在线 Demo，运行 `run.ps1 -Action OptimizedOffline` 生成完整 E8 指标。
