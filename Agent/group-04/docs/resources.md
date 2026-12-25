# 大文件资源

Git 仓库不分发模型权重、LitSearch 全量语料、Dense/BM25 索引及论文 PDF。所需文件及 SHA-256 见 `data/manifests/resources.json`。

- Llama：使用有权访问的 Meta-Llama Instruct 权重、ModelScope 对应镜像或兼容 GGUF；设置 `LLAMA_MODEL_PATH`。
- Dense：`BAAI/bge-base-en-v1.5`。
- Reranker：`BAAI/bge-reranker-v2-m3`。
- LitSearch：按课程数据授权获取；必须保持 64,183 篇论文顺序及固定查询 ID。

推荐在有网络的机器上预先下载，再把缓存/文件复制到离线实验机：

```powershell
huggingface-cli download BAAI/bge-base-en-v1.5
huggingface-cli download BAAI/bge-reranker-v2-m3
# Meta-Llama 权重需先在对应模型页面获得授权
```

若 Hugging Face 下载受证书或网络限制，可使用本轮已验证的 ModelScope 镜像：

```powershell
modelscope download --model LLM-Research/Meta-Llama-3-8B-Instruct --local_dir models\Meta-Llama-3-8B-Instruct-ms
$env:LLAMA_MODEL_PATH = (Resolve-Path 'models\Meta-Llama-3-8B-Instruct-ms').Path
```

下载完成后运行 `python scripts/verify_environment.py --profile web`。输出中的 `model.complete_models` 必须列出该目录且 `weight_bytes` 大于 0；仅有目录名或部分分片不算完成。

LitSearch 使用 `princeton-nlp/LitSearch` 的固定版本 `9573fb284a1026c998df47024b888a163f0f0e25`。复制大文件后必须执行清单校验，不能只凭文件名判断版本。

资源放入清单对应相对路径后运行 `python scripts/prepare_data.py` 校验。若无预构建 Dense 索引，可运行 `lit-agent hybrid-experiment --stage index` 重建；不得重新随机划分测试集。

`data/manifests/resources.json` 是前任实验机生成的期望文件大小与 SHA-256 清单，不表示当前交付压缩包仍包含这些大文件。当前仓库只保留查询划分；`corpus.json`、BM25/Hybrid 候选和 Dense 向量需要另行复制或重建。独立环境应以 `scripts/prepare_data.py` 的实时输出为准。
