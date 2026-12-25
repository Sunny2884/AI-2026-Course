# 文献检索 Agent 第三版交接说明

这是一个可继续开发、也可直接提取课程汇报素材的完整交接包。它以第二版项目为基础，合并了第三版的检索/任务 Agent 优化、复现验证和真实 MCP/PDF 示例。

## 先看这几个文件

1. `docs/V2_V3_整合说明.md`：区分第二版继承成果与第三版新增工作。
2. `docs/optimization_takeover.md`：第三版策略、证据和边界。
3. `docs/后续开发指南.md`：继续改代码时从哪里入手。
4. `presentation_materials/素材索引.md`：做 PPT 或答辩时直接取用。
5. `REPRODUCE.md`：环境、模型和运行方式。

## 当前系统能力

- 主 Agent 通过官方 MCP Python SDK 调用文献工具。
- 支持 arXiv、Semantic Scholar、OpenAlex、Crossref 多来源检索、统一数据结构、合并去重和排序。
- 支持 Baseline、Optimized 与快速在线检索模式。
- 支持公开 PDF 下载、PDF 转 Markdown、章节级证据、单篇总结和综合报告。
- 支持网页工作台、实验指标页面、运行记录和报告下载。
- 保留 LitSearch 200 条固定查询及 E0-E7 历史实验结果。
- 第三版增加受控补搜、稳定排序选择、缓存/并发/重试、模型复用和引用校验。

## 第三版实测结论

- 自动化测试：`32 passed`。
- 历史决策重放：补搜由 `197/200` 降为 `133/200`，拦截 64 次高度重复补搜。
- 排序策略：开发记录选择原始 Query BGE；7 次稳定性记录零波动、零失败。
- MCP 示例：真实请求四个来源，arXiv 与 Crossref 成功返回，另外两个来源的 429 如实保留；合并去重后 9 篇。
- PDF 示例：公开 arXiv PDF 已成功下载并转换 Markdown。
- 当前 RTX 5060 Ti 8GB 无法完整加载 8B FP16 模型，因此不把本机真实 Llama 在线推理写成已通过。

## 快速启动

在 Anaconda PowerShell Prompt 中进入本目录：

```powershell
conda env create -f environment.yml
conda activate literature-agent
python -m pip install -e .
.\run.ps1 -Action Doctor
.\run.ps1 -Action Test
.\run.ps1 -Action Web
```

网页地址：

- 工作台：`http://127.0.0.1:8765/`
- 实验指标：`http://127.0.0.1:8765/experiments`

如果只需轻量检查，可先使用 Python 3.10 创建虚拟环境并执行 `python -m pip install -e .`。模型、全量语料和索引没有放入交接包，获取方式见 `docs/resources.md` 和 `models/模型获取与放置.md`。

## 目录说明

| 目录 | 内容 |
|---|---|
| `src/literature_agent/` | 核心 Agent、MCP、检索、排序与报告代码 |
| `scripts/` | 启动、环境检查、网页、实验分析脚本 |
| `config/` | Baseline、Optimized、模型和离线实验配置 |
| `tests/` | 单元与流程测试 |
| `data/splits/` | 固定开发集与 200 条测试查询 |
| `results/` | E0-E7 指标、逐题结果、策略重放和稳定性分析 |
| `reports/runs/` | 代表性在线 Demo、全文和报告产物 |
| `docs/history/` | 原始任务要求、第一版计划和第二版进展 |
| `presentation_materials/` | 做 PPT/答辩可直接使用的提纲、指标和素材索引 |

## 未随包提供的内容

- `.venv`、Conda 环境和 Python 缓存。
- 约 32GB 的本地模型权重。
- LitSearch 全量语料、Dense 向量和大索引。
- Hugging Face/在线检索缓存、临时下载和不完整 GGUF 文件。

这些内容体积大或与机器相关，不适合直接交接；所需目录结构和获取方式已保留。
