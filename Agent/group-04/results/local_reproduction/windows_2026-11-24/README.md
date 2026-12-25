# Windows 本机实验复现 · 2026-11-24

实验使用本机 RTX 4090 重建 LitSearch 语料和索引，测试沿用项目固定的 [200 道查询](../../../data/splits/test_200.json)。[硬件、依赖与运行方法](../../../docs/local_reproduction.md) · [环境清单](manifests/environment.json)

## E0–E7 指标重算

使用作者保存的逐题排名、耗时和回退记录，在本机对固定测试集的 200 道查询重算了八组指标。平均耗时沿用历史运行的逐题耗时，失败率按历史回退记录计算。八组的七项指标均与原记录一致。[重算结果 JSON](historical_metrics_check.json)

| 实验 | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | Recall@50 | 平均耗时（秒/题） | 失败率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E0 | 0.427000 | 0.435000 | 0.346250 | 0.364080 | 0.647167 | 1.091787 | 0.00% |
| E1 | 0.485167 | 0.510000 | 0.373750 | 0.395309 | 0.647167 | 29.220437 | 25.50% |
| E2 | 0.527000 | 0.540000 | 0.458250 | 0.471579 | 0.647167 | 1.649171 | 0.00% |
| E3 | 0.547667 | 0.565000 | 0.414167 | 0.443517 | 0.647167 | 10.575472 | 7.50% |
| E4 | 0.597000 | 0.610000 | 0.494750 | 0.516256 | 0.758000 | 0.481099 | 0.00% |
| E5 | 0.485833 | 0.495000 | 0.352500 | 0.384431 | 0.758000 | 1.235782 | 0.00% |
| E6 | 0.495833 | 0.505000 | 0.363917 | 0.395402 | 0.758000 | 1.165895 | 0.00% |
| E7 | 0.597000 | 0.610000 | 0.490833 | 0.513563 | 0.800500 | 4.954068 | 1.50% |

## 200 道查询的本机重跑

E0 从语料重建 BM25 后重新检索，E4 重建混合检索候选后使用 BGE 重排，E7 复用历史 Llama 决策后重新检索、补搜和重排。三组的五项总体排序指标与上表一致。逐题比较时，E0 的前 50 名有 200 道顺序一致，E4 和 E7 的前 5 名分别有 194 道和 196 道顺序一致。全量 E7 触发补搜 197 次，3 条历史决策无效。此处的本机 E7 计时仅包含检索和重排。

- **E0** [运行摘要](e0_reproduction.json) · [逐题指标](e0_bm25/per_query_metrics.csv) · [排名](e0_bm25/predictions.jsonl)
- **E4** [指标](e4_test/metrics.json) · [逐题指标](e4_test/per_query_metrics.csv) · [排名](e4_test/predictions.jsonl)
- **E7** [指标](e7_recorded_decisions/metrics.json) · [逐题指标](e7_recorded_decisions/per_query_metrics.csv) · [排名](e7_recorded_decisions/predictions.jsonl) · [补搜轨迹](e7_recorded_decisions/adaptive_results.jsonl)
- [全量 GPU 运行摘要](gpu_reproduction_summary.json) · [本次复用的决策](archived_decisions_for_reproduction.jsonl)

## 本机 Llama 端到端验证

两组使用相同的 3 道查询，即固定测试集前 3 道。样本用于验证运行流程。

| 实验 | 本机 Llama 结果 |
| --- | --- |
| E1 | 每道重排 50 篇候选，30 批推理均成功，3 道的前五名顺序均发生变化 |
| E7 | 2 条新决策有效，补搜分别新增 10 篇和 22 篇候选；1 条补搜词超过 20 个词，按规则使用初始检索结果 |

- [E1 推理摘要](e1_fresh_3/local_llama_summary.json) · [E1 逐题排名](e1_fresh_3/predictions.jsonl)
- [E7 推理摘要](e7_fresh_3/local_llama_summary.json) · [E7 新决策](e7_fresh_3/fresh_decisions.jsonl) · [E7 补搜轨迹](e7_fresh_3/adaptive_results.jsonl)

## 补搜优化验证

- **复用向量转换结果。** 在 24 条实际补搜查询上，稠密向量打分和前 50 名均保持一致。重复转换加打分平均 87.10 毫秒，初始化缓存后每次打分平均 6.65 毫秒。首次转换约 108.42 毫秒，常驻缓存约 188.04 MiB。该测速只覆盖稠密向量打分步骤。[测速原始记录](dense_conversion_benchmark.json) · [源码](../../../src/literature_agent/adaptive_experiments.py)
- **测试按首篇得分提前停止。** 在前 30 道开发查询上，分数阈值 2 可跳过 11 道，其中前五命中率约 72.7%；阈值 4 的命中率为 100%，可跳过 2 道。没有阈值同时满足至少跳过 5 道和命中率至少 90% 的条件，保留原停止规则。[阈值记录](supplement_gate_calibration.json) · [开发集逐题指标](e4_dev/per_query_metrics.csv)

[归档原始文件 SHA-256](manifests/artifact_sha256.json) · [LitSearch 六个分片和语料校验](manifests/litsearch_source.json)
