# LitSearch BM25 Baseline 实测报告

运行日期：2026-11-09（Asia/Shanghai）

- 数据：LitSearch `query/full` 597 条、`corpus_clean/full` 64,183 篇。
- 固定划分：seed=42；测试 200 条、开发 397 条。
- Gold 映射：缺失 0；空 Gold 0；评估有效查询 200。
- 检索：论文标题+摘要 BM25，k1=1.5、b=0.75、Top-50；ID 平分按字典序。
- 结果：Recall@5=0.427；Hit@5=0.435；MRR@5=0.34625；nDCG@5=0.3640799882；Recall@50=0.6471666667。
- 效率：缓存中平均检索 1.0917545314 秒/查询；BM25 Top-5 输出平均 0.0000328228 秒/查询。
- 稳定性：失败 0，失败率 0。

Agent Baseline 未运行：当前机器没有发现 llama-server 或 GGUF 模型，localhost:8080 连接被拒绝。没有用 BM25 回退结果冒充 Agent 指标。
