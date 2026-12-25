# Agent 第 04 组：文献检索与研究报告智能体（Baseline + Optimized）

## 项目简介

本工程基于官方 MCP（Model Context Protocol）Python SDK 实现文献检索与研究报告生成智能体，两条在线流水线与离线评测共用同一相关性任务 Agent 接口：

- **在线研究任务（Baseline）**：主 Agent 通过 MCP Client 连接本项目 MCP Server，依次完成多源检索（arXiv、Semantic Scholar、OpenAlex、Crossref）、去重初排、本地 Llama 二次筛选、公开全文下载、PDF 转 Markdown、逐篇总结和跨论文综合报告生成。
- **优化在线任务（Optimized）**：真实多源候选 → BM25 + Dense + RRF 混合检索 → BGE 重排 → MCP 内覆盖诊断 Agent → 至多一次受控补充检索 → 原始查询 BGE 重排 → Top-k → 同一报告流水线（含章节级证据提取与引用一致性校验）。
- **离线评测**：基于固定 200 条 LitSearch 查询，保留继承的 E0–E7 实验结果，并将本轮受控补搜策略作为 E8 独立运行对比。

## 目录结构

```text
Agent/group-04/
├── src/literature_agent/      # 核心源码（主 Agent、MCP Server/Client、检索重排、报告生成）
├── scripts/                   # 启动脚本、Web 工作台（scripts/web/）、环境校验与分析脚本
├── config/                    # 模型与各阶段实验配置（baseline / hybrid / optimized / online 等）
├── prompts/                   # 任务解析与相关性重排 Prompt 模板
├── data/                      # LitSearch 固定划分（dev / test_200）与资源清单
├── examples/                  # 在线研究任务示例输入（research_task.txt）
├── models/                    # 本地模型获取与放置说明（不含权重文件）
├── tests/                     # 单元测试（32 passed）
├── results/                   # 离线实验结果与指标对比表（E0–E7、comparisons/、本机复现记录）
├── reports/                   # 在线运行记录、MCP 工具调用日志与生成的研究报告（runs/）
├── presentation_materials/    # Web 界面截图、指标总表与汇报素材索引
├── docs/                      # 架构、复现、本机验证、历史进度与课程交付文档
├── run.ps1 / run.sh           # Windows / Linux 统一入口脚本
├── pyproject.toml             # Python 包与依赖配置（另附 environment.yml、requirements.lock）
└── README.md                  # 项目总览（另附 QUICKSTART.md、REPRODUCE.md、PROGRESS.md 等说明）
```

## 架构职责

- **主 Agent（`src/literature_agent/orchestrator.py`）**：理解研究任务、规划 MCP 调用、协调逐篇证据抽取和报告合成、记录阶段耗时。
- **MCP Server（`src/literature_agent/mcp_server.py`）**：使用官方 `mcp` SDK 暴露多源检索、Baseline 筛选、Optimized 自适应检索及 PDF 解析工具。
- **任务 Agent（`src/literature_agent/llm.py`）**：运行本地 Llama 对候选论文做相关性评分；在线与离线共用该接口和评分约束。
- **报告模块（`src/literature_agent/research_reporting.py`）**：按章节/长度分块，从全文或摘要提取结构化证据，生成单篇总结及带真实引用的 Markdown / Word 综合报告。

---

## 结果展示

### 1. Web 文献工作台与实验指标界面

**文献检索与报告工作台首页：**

![文献工作台首页](presentation_materials/screenshots/文献工作台首页.png)

**离线实验指标对比页面：**

![实验指标页面](presentation_materials/screenshots/实验指标页面.png)

### 2. 离线检索评测指标（LitSearch 200 条固定测试查询）

数据来源：[`presentation_materials/指标总表.csv`](presentation_materials/指标总表.csv)、[`results/comparisons/`](results/comparisons/)。

| 实验 | 方法 | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | Recall@50 | 平均耗时(s) | 失败率 | 说明口径 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| E0 | BM25 | 0.4270 | 0.4350 | 0.3463 | 0.3641 | 0.6472 | 1.09 | 0.0% | 继承 200 条测试 |
| E1 | BM25 + Llama（Baseline） | 0.4852 | 0.5100 | 0.3738 | 0.3953 | 0.6472 | 29.22 | 25.5% | 继承 200 条测试 |
| E2 | BM25 + BGE | 0.5270 | 0.5400 | 0.4583 | 0.4716 | 0.6472 | 1.65 | 0.0% | 继承 200 条测试 |
| E3 | BM25 + BGE Top15 + Llama | 0.5477 | 0.5650 | 0.4142 | 0.4435 | 0.6472 | 10.58 | 7.5% | 继承 200 条测试 |
| E4 | Hybrid + 原始 Query BGE | 0.5970 | 0.6100 | 0.4948 | 0.5163 | 0.7580 | 0.48 | 0.0% | 继承 200 条测试 |
| E5 | Hybrid + 增强 Query BGE | 0.4858 | 0.4950 | 0.3525 | 0.3844 | 0.7580 | 1.24 | 0.0% | 继承 200 条测试 |
| E6 | Hybrid + 决策策略 | 0.4958 | 0.5050 | 0.3639 | 0.3954 | 0.7580 | 1.17 | 0.0% | 继承 200 条测试 |
| E7 | Hybrid + BGE + 按需补搜 | 0.5970 | 0.6100 | 0.4908 | 0.5136 | 0.8005 | 4.95 | 1.5% | 继承 200 条测试 |
| V3 策略重放 | 受控补搜策略 | - | - | - | - | - | - | - | 200 条历史决策重放：补搜触发由 197 降至 133，拦截 64 次高度重复补搜 |

### 3. 在线端到端产出与本机验证

- **综合研究报告示例**：[`reports/runs/demo_optimized_label_bias_20261110/综合研究报告.md`](reports/runs/demo_optimized_label_bias_20261110/综合研究报告.md)（同目录含 `.docx` 版本、逐篇 `summary.md`、`agent_decisions.json` 与 `tool_calls.jsonl`）。
- **MCP 真实检索与全文转换示例**：[`reports/runs/current-mcp-demo/`](reports/runs/current-mcp-demo/)（含真实 MCP 工具调用轨迹 `tool_calls.jsonl`、多源检索结果 `search_result.json` 及 arXiv PDF 转 Markdown `fulltext.md`）。
- **单元测试**：核心测试 `32 passed`；更多验证细节见 [`docs/improvement_demo.md`](docs/improvement_demo.md)、[`docs/course_delivery.md`](docs/course_delivery.md) 与 [`docs/current_machine_validation.md`](docs/current_machine_validation.md)。

---

## 环境安装

首先进入本组目录 `Agent/group-04/`（下文所有命令均在该目录下执行）。

### Windows / Anaconda（推荐）

```powershell
cd Agent/group-04
.\run.ps1 -Action Setup
.\run.ps1 -Action Doctor
.\run.ps1 -Action Test
.\run.ps1 -Action Web
```

### Linux / macOS

```bash
cd Agent/group-04
./run.sh setup
./run.sh doctor
```

通过 `LLAMA_MODEL_PATH` 指定本地模型，或连接已启动的 OpenAI-compatible 本地服务。系统也会自动检查项目 `models/`、`/data` 和 Hugging Face 本地缓存。

也可预先启动兼容服务（配置见 `config/model.yaml`）：

```bash
LLAMA_MODEL_PATH=/path/to/Meta-Llama-3-8B-Instruct \
  CUDA_VISIBLE_DEVICES=0 python scripts/transformers_server.py --port 8080
./run.sh doctor
```

---

## 运行方法

### 1. 启动 Web 工作台（无需本地大模型即可体验快速检索与查看实验指标）

使用 Python 3.10，在 `Agent/group-04/` 目录执行：

**Windows（PowerShell）**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install httpx==0.28.1 PyYAML==6.0.2
.\.venv\Scripts\python.exe -B scripts\web_server.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install httpx==0.28.1 PyYAML==6.0.2
./.venv/bin/python -B scripts/web_server.py
```

启动后在浏览器打开：
- 文献检索主页：<http://127.0.0.1:8765/>
- 实验指标页：<http://127.0.0.1:8765/experiments>

说明：
- **快速检索**直接查询学术来源，可浏览标题、摘要和原文链接，仅需 `httpx` 和 `PyYAML`。
- **Baseline / Optimized** 与勾选论文生成报告使用本地模型，安装完整依赖并配置模型后即可运行；支持网页预览及下载 Markdown / Word 报告。
- 检索记录和报告保存在 `reports/runs/`，也可直接从网页加载已有运行记录。

### 2. 命令行在线检索并生成报告

```bash
./run.sh --mode baseline --task online --query-file examples/research_task.txt --top-k 5
./run.sh --mode optimized --task online --query-file examples/research_task.txt --top-k 5
```

每次运行输出到 `reports/runs/<run-id>/`：
- `tool_calls.jsonl`：主 Agent 计划、MCP 连接、每个工具的实际调用参数/结果/耗时；
- `papers/*/{paper.pdf,fulltext.md,evidence.json,summary.md}`：下载状态、全文、结构化证据和单篇总结；
- `综合研究报告.md`、`综合研究报告.docx`：跨论文综合报告；
- `run_manifest.json`：来源计数、错误、Top-k、文件路径和阶段耗时。

MCP 连接冒烟测试：

```bash
PYTHONPATH=src python scripts/mcp_smoke.py
```

### 3. 单元测试

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -q
```

测试覆盖指标计算、固定划分、稳定去重/排序、长文分块及报告引用校验。

---

## 离线实验复现（LitSearch）

### Baseline（E0–E1）

```bash
lit-agent prepare
lit-agent candidates
lit-agent baseline --method bm25
lit-agent baseline --method agent
# 或两组一起运行并生成对比表
lit-agent baseline --method all
```

固定 `seed=42`；两个方法读取同一份 `data/indexes/top50.jsonl`，任务 Agent 不接收 Gold。正式结果位于 `results/baseline_bm25/`、`results/baseline_agent/` 和 `results/comparisons/`。

### 重排序优化实验（E2–E3）

```bash
lit-agent rerank-experiment --method e2
lit-agent rerank-experiment --method e3
lit-agent rerank-experiment --method compare
python scripts/analyze_reranking.py
```

配置位于 `config/reranker.yaml`。E2 与 E3 分阶段运行，不要求 BGE 与 Llama 同时驻留 GPU。

### 混合检索与决策 Agent 实验（E4–E6）

```bash
lit-agent hybrid-experiment --stage index
lit-agent hybrid-experiment --stage dev
lit-agent hybrid-experiment --stage candidates
lit-agent hybrid-experiment --stage decisions
lit-agent hybrid-experiment --stage e4
lit-agent hybrid-experiment --stage e5
lit-agent hybrid-experiment --stage e6
lit-agent hybrid-experiment --stage compare
python scripts/analyze_hybrid_decisions.py
```

### E7 继承基线、E8 本轮优化与统一入口

```bash
./run.sh --mode baseline --task offline
./run.sh --mode optimized --task offline
./run.sh --task compare
```

资源包校验运行 `python scripts/prepare_data.py`，详细复现步骤见 [`REPRODUCE.md`](REPRODUCE.md)。



更多进度与交接说明见 [`PROGRESS.md`](PROGRESS.md) 和 [`docs/optimization_takeover.md`](docs/optimization_takeover.md)。
