# 实验协议

固定 `seed=42` 和 `data/splits/test_200.json`。E0–E3 复用 BM25 Top-50；E4–E6 复用 Hybrid Top-50；E7 从同一初始 Hybrid Top-50 开始，允许由无 Gold 的覆盖诊断生成一次补充查询。最终 BGE 始终使用原始 Query。正式指标读取 `results/*/predictions.jsonl` 计算，历史结果与重跑结果不得混称。

正式 E7：200 条、决策有效率 98.5%、补充触发率 98.5%、平均新增 27.715 个候选、失败率 1.5%。触发率过高，E7 的 Top-5 并未超过 E4；这表明本轮 Agent 主要改善候选覆盖，不足以证明决策本身改善了 Top-5。
