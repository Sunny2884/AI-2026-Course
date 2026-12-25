# 实施与实测状态

> 交接更新（2026-11-26）：当前交接环境已补齐完整项目依赖，自动化测试为 `32 passed`；已真实验证 MCP 多来源请求以及公开 PDF 下载和 Markdown 转换。当前 RTX 5060 Ti 8GB 的完整 8B 本地推理因显存不足未列为通过项。以下内容保留第二版与第三版形成过程中的历史记录，最新口径以 `README_交接说明.md` 和 `docs/V2_V3_整合说明.md` 为准。

## 接手增量（2026-11-25）

本文件夹为上一位同学完成可视化后的第二版；下述 E0-E7、网页和历史 Demo 均属于继承基线。本轮新增方案编号为 E8，不覆盖 E7。

- Agent 决策增加语义一致性校验、保守精确标题停止门控，以及补搜词新意/重复度门控。
- 补搜限制为每来源 10 条、最多选入 20 条、最终最多 70 条；最终排序固定使用开发记录中更稳定的原始 Query BGE。
- 在线来源默认并发，成功结果缓存 24 小时；409/429、5xx、网络超时和 PDF 下载统一使用退避重试。
- Dense/BGE 按需加载并在一次 MCP 进程内复用；重复候选向量复用。报告章节证据改为批量提取，并校验证据原文、E 编号和 P 编号。
- 历史 200 条 E7 决策的无模型重放将补搜从 197 次降到 133 次（98.5% 到 66.5%），拦截 64 条高度重复查询；这不是完整检索指标。
- 7 组继承开发记录的稳定性分析选择 E4 原始 Query BGE：E4 零失败、零波动；E6 平均失败率 18.57%。
- 新增 Anaconda `environment.yml`、Windows `run.ps1`、独立环境 Doctor、E8 独立输出目录、架构/Demo/截图清单和 V100 16GB/32GB 差异说明。
- 当前 Anaconda base 为 Python 3.14.6 且缺少 MCP/PyMuPDF/PyTorch；不把它作为成功复现环境。现有环境运行 30 项测试通过，2 项完整依赖测试按规则跳过。完整 E8 尚需补齐语料、BM25/Hybrid 候选、Dense 索引和 E4 分数后运行。

本轮详细边界与验收见 `docs/optimization_takeover.md` 和 `docs/course_delivery.md`。

## 继承状态（2026-11-10 起）

## 已实现

- 官方 MCP Python SDK 的 stdio Server/Client 与完整 JSONL 工具调用日志。
- arXiv、Semantic Scholar、OpenAlex 三个指定来源及 Crossref 第四来源，支持稳定 ID、跨源去重和在线 BM25 初排。
- MCP Server 内本地 Llama 任务 Agent 二次筛选；在线与离线复用同一 `LocalLLM` 评分接口。
- 公开 PDF 下载、PyMuPDF4LLM 优先转换、全文 Markdown 留存、章节感知分块及结构化证据抽取。
- Top-k 每篇独立 Markdown 总结；全文失败时显式降级为“仅基于摘要”。
- 跨论文综合报告 Markdown/DOCX、确定性参考文献、引用/空内容/重复/缺章节基础校验。
- 单命令在线主 Agent、阶段日志与阶段耗时。
- 固定 seed=42 的 LitSearch 200 查询、共享 Top-50、BM25 与 Agent 两组可续跑评测。

## 在线真实运行

研究问题：`What methods reduce label order bias and control label cardinality in LLM-based multi-label text classification?`

产物目录：`reports/runs/demo_label_bias_20261110_v3/`

- arXiv 返回 50，OpenAlex 返回 50；Semantic Scholar 在重试后仍返回 HTTP 429，错误原样写入 manifest。
- 合并原始记录 100，去重/初排候选 50，任务 Agent 返回 Top-5。
- Top-5 的 5 个公开 PDF 均成功下载并转换 Markdown，5 份单篇总结均已生成。
- 综合报告 Markdown 与 DOCX 均已生成，正文实际引用 P1–P5。
- 全新 run-id 已由标准 `research` 单命令无中断跑通：主 Agent 解析约 9.50 秒、MCP 检索约 16.39 秒、任务 Agent 重排约 30.17 秒、下载/转换约 132.49 秒、逐篇总结约 687.72 秒、首次综合报告约 66.48 秒，总计约 944.58 秒。
- 验收复核发现首次报告含证据未明确支持的推测性局限，随后收紧校验规则并从已保存证据重生成终稿。因此当前 manifest 如实标记 `resumed_final_stage: true`；原单命令运行事实和首次 draft 仍保留供审计。

## 离线 200 查询正式结果

| 方法 | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | Recall@50 | 平均耗时/查询 | 失败率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 Top-5 | 0.427000 | 0.435000 | 0.346250 | 0.364080 | 0.647167 | 1.0918 秒 | 0.000000 |
| BM25 Top-50 + Llama Agent Top-5 | 0.485167 | 0.510000 | 0.373750 | 0.395309 | 0.647167 | 29.2204 秒 | 0.255000 |

Agent 组 51/200 查询触发失败记录并按预设 BM25 回退策略产出结果；因此指标可完整复现，但 25.5% 失败率是当前 Baseline 的真实限制，不能视为模型调用全部成功。

正式文件：

- `results/baseline_bm25/metrics.json`
- `results/baseline_agent/metrics.json`
- `results/comparisons/baseline_comparison.csv`
- `results/comparisons/baseline_comparison.md`

## 尚未完全验证/实现

- 当前 FP16 Transformers 服务在本机 V100 32GB 上运行，未在单卡 V100 16GB 上验证；16GB 需配置 4-bit llama.cpp/兼容服务。
- 真实 Demo 确实调用了三个来源，但 Semantic Scholar 因公共 API 429 没有返回记录；未使用 API key 绕过限流。
- 后续实测长退避：Semantic Scholar 在约 191 秒内完成初次请求及 4 次重试后仍为 429；同一查询的 Crossref 公开 API 在约 6.86 秒返回 5 条真实记录。
- 最终报告校验能捕获已知的无效引用、缺失论文、缺失语义章节、无证据优越性和若干推测性局限表达，但不能形式化证明模型生成的每句话都受原文蕴含；全文、分块证据和 draft 均已保留供人工审计。
- 在线检索与报告流程未因离线重排序实验而改动；本阶段也未加入 Dense Retrieval、RRF 或模型微调。

## 重排序优化第一阶段实测（E0–E3）

固定使用原 seed=42 的 200 条查询和同一份 BM25 Top-50；候选文件 SHA-256 为 `636b715fe1a0fe55eed0882ce597cc7760cc6bb22cb68e50e2065d240effe94c`。已校验 E0–E3 的查询集合及每条查询的 50 个候选 ID 完全一致。

| 实验 | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | Recall@50 | 平均总时间 | 失败率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E0 BM25 | 0.427000 | 0.435000 | 0.346250 | 0.364080 | 0.647167 | 1.0918 秒 | 0% |
| E1 BM25 + Llama | 0.485167 | 0.510000 | 0.373750 | 0.395309 | 0.647167 | 29.2204 秒 | 25.5% |
| E2 BM25 + BGE | 0.527000 | 0.540000 | 0.458250 | 0.471579 | 0.647167 | 1.6492 秒 | 0% |
| E3 BM25 + BGE Top-15 + Llama | 0.547667 | 0.565000 | 0.414167 | 0.443517 | 0.647167 | 10.5755 秒 | 7.5% |

- E2 相对 E1：Recall@5 +0.041833，Hit@5 +0.030000，MRR@5 +0.084500，nDCG@5 +0.076269。
- E3 相对 E2：Recall@5 +0.020667，Hit@5 +0.025000，但 MRR@5 -0.044083，nDCG@5 -0.028061。
- E3 在 28 条查询改善、40 条下降、132 条不变；因此联合重排提高召回/命中，但整体排序位置质量不如单独 BGE。
- 219 个 Gold 中 140 个位于 BM25 Top-50；BGE Top-15 覆盖其中 133 个（95%），7 个 Gold 在 7 条查询中因 Top-15 截断无法交给 Llama。
- E2 BGE 推理平均约 0.5574 秒/查询；显存观测约 1.86GB。E3 Llama 排序平均约 9.4837 秒/查询。
- 当前机器实测为 V100 32GB，FP16 Llama 并行 E3 峰值约 23.1GB；16GB 要求仍需切换题设中的 4-bit Llama 服务。BGE 配置本身适合 16GB。

## 混合检索决策 Agent 实测（E4–E6）

先在开发集前 10 条完成候选、决策和 E4–E6 全流程调试，再冻结 `decision_v1` Prompt 和参数运行原固定 200 条测试集。E4–E6 共享同一份 RRF Hybrid Top-50；排除运行耗时字段后的候选内容 SHA-256 为 `1b7cdb3ebffa9dbc78ead7573c13e8e64ca8f61ffb6f733cf389f0156249ed87`。

| 实验 | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | Recall@50 | 平均总时间 | 失败率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E4 Hybrid + 原始 Query BGE | 0.597000 | 0.610000 | 0.494750 | 0.516256 | 0.758000 | 0.4811 秒 | 0% |
| E5 Hybrid + 任务增强 Query BGE | 0.485833 | 0.495000 | 0.352500 | 0.384431 | 0.758000 | 1.2358 秒 | 0% |
| E6 Hybrid + 决策策略 | 0.495833 | 0.505000 | 0.363917 | 0.395402 | 0.758000 | 1.1659 秒 | 0% |

- 相比 E2 的 BM25-only 候选 Recall@50 0.647167，Hybrid Top-50 提升到 0.758，证明 Dense+RRF 改善候选召回。
- E4 是 E0–E6 中所有 Top-5 指标最高的方法。
- E6 相比 E4：Recall@5 -0.101167、Hit@5 -0.105000、MRR@5 -0.130833、nDCG@5 -0.120854，完整决策 Agent 未带来提升。
- 正式 200 个决策全部有效：original 18、enhanced 181、dual 1；E6 相对 E4 改善 14 条、下降 58 条、不变 128 条。
- enhanced 策略的平均 nDCG@5 变化为 -0.133540；主要问题是增强输入重复并扩张原查询，稀释了精确实体和方法信号。
- E5/E6 时间已包含平均约 0.5985 秒/查询的决策 Agent 推理；E6 还包含其实际选择的 BGE 路径，不使用仅策略组合时间冒充总耗时。
