# 故障排查

- Semantic Scholar 429：系统会记录来源失败；配置退避重试，不能把 0 条计为成功。
- Llama 不可用：先运行 `./run.sh doctor`，检查服务地址和模型路径。
- 模型缺失：设置 `LLAMA_MODEL_PATH`；BGE 模型按 Hugging Face 标识缓存。
- 索引缺失：运行 `python scripts/prepare_data.py` 查看准确缺项；不要重新抽取测试集。
- OOM：降低 BGE batch/context，使用 4-bit Llama 服务并分阶段执行。
- PDF 失败：保留失败状态，摘要总结明确标注“仅基于摘要”。
