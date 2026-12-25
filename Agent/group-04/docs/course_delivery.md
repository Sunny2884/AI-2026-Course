# 课程交付清单

## 项目架构图

```mermaid
flowchart LR
    U[研究问题] --> W[网页工作台 / CLI]
    W --> A[主 Agent]
    A --> M[MCP Client]
    M --> S[MCP Server]
    S --> R[arXiv / Semantic Scholar / OpenAlex / Crossref]
    S --> D[去重 + BM25 + Dense + RRF]
    D --> B[BGE 重排]
    B --> G{覆盖诊断与停止策略}
    G -->|充分| K[Top-k]
    G -->|缺失且查询合格| X[受控补充检索]
    X --> B
    K --> P[PDF 下载与 Markdown 转换]
    P --> E[章节级证据提取与校验]
    E --> N[单篇总结]
    N --> C[跨论文综合与引用校验]
    C --> O[Markdown / Word 报告]
```

## 独立环境验收

当前 RTX 5060 Ti 8GB 接手电脑已完成课程所需的简化验收：Python 3.10.11、完整项目依赖、模型路径、固定查询、核心测试（32 passed）、真实 MCP 检索和 PDF 转 Markdown 均已核对。8B 模型完整本地推理因 8GB 显存不足不列为本机通过项，详见 [`current_machine_validation.md`](current_machine_validation.md)。本轮改进展示摘要见 [`improvement_demo.md`](improvement_demo.md)。

1. 在 Anaconda PowerShell Prompt 中进入项目目录。
2. 执行 `.\run.ps1 -Action Setup` 创建或更新 `literature-agent` 环境。
3. 执行 `.\run.ps1 -Action Doctor`，保存 JSON 输出；所有模块应为 `ok: true`，Python 应为 3.10.x。
4. 配置 `LLAMA_MODEL_PATH`，或把 `config/model.yaml` 指向已经运行的 OpenAI-compatible 本地服务。
5. 执行 `.\run.ps1 -Action Test`，保存通过数量。
6. 执行 `.\run.ps1 -Action Web`，打开 `http://127.0.0.1:8765/`。

## Demo 录制顺序

### Baseline

1. 选择 Baseline，输入固定研究问题。
2. 展示 `tool_calls.jsonl` 中的 MCP 连接、多来源返回和 Llama 重排。
3. 展示 Top-k、选择论文、全文转换、单篇证据和综合报告。
4. 记录总耗时及来源失败；429 不得描述为成功返回。

### Optimized

1. 使用同一个研究问题选择 Optimized。
2. 展示 Hybrid+BGE 排名、`decision_source`、`decision_policy`、补搜词和新增候选数量。
3. 展示缓存命中、补搜上限、最终 Top-k 与报告。
4. 与 Baseline 比较调用次数、耗时和结果，不把历史 E1/E7 指标冒充本轮在线 Demo 指标。

## 汇报截图清单

- 首页：研究问题、模式和 Top-k。
- 来源与 MCP：四来源数量、错误、去重前后数量、工具调用轨迹。
- Agent：停止/补搜决定、原因、补搜词、发现数和最终选入数。
- 排序：Top-k 标题、来源、BGE 分数及排名。
- 全文与报告：PDF 转 Markdown、证据索引、单篇总结、综合报告下载。
- 实验页：E0-E7 标明“继承实验结果”；完整复现后另列 E8“本轮结果”。
- 新增验证：测试结果、独立环境 Doctor JSON、Baseline/Optimized 在线 Demo 的运行目录。

## 可用于汇报的历史指标

| 方法 | Recall@5 | MRR@5 | nDCG@5 | Recall@50 | 平均秒/查询 | 失败率 |
|---|---:|---:|---:|---:|---:|---:|
| E1 Baseline（继承） | 0.485167 | 0.373750 | 0.395309 | 0.647167 | 29.220437 | 25.5% |
| E4 原始 Query BGE（继承） | 0.597000 | 0.494750 | 0.516256 | 0.758000 | 0.481099 | 0% |
| E7 Adaptive（继承） | 0.597000 | 0.490833 | 0.513563 | 0.800500 | 4.954068 | 1.5% |

这些数字来自已有 200 道固定测试查询。E7 同时改变了候选检索、重排和 Agent，不能把 E1 到 E7 的全部增益归因于 Agent；本轮受控补搜策略需要重新运行后才能添加新指标。

本轮已完成“历史决策重放”而非完整检索实验：确定性策略把历史补搜决定从 197/200 降到 133/200（98.5% 降到 66.5%），拦截 64 个高度重复的补搜词。该数字可展示为“无模型的策略重放”，不得放入 Recall/MRR/nDCG 实验表。

排序策略选择使用继承的 7 组开发集稳定性记录：E4 原始 Query BGE 在 7 次记录中零波动、零失败；E6 的平均失败率为 18.57%。因此当前 `config/optimized.yaml` 固定 `final_bge_query: original`。这些尝试复用了同一组 10 道开发查询，应表述为稳定性重放，而非 7 份独立样本。
