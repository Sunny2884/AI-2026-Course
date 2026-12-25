# 当前电脑复现记录

本记录对应 2026-11-25 的接手电脑，只说明本轮实际完成的验证；前任同学的 RTX 4090 复现记录仍单独保存在 [`local_reproduction.md`](local_reproduction.md)，两者不能混用。

## 实测结果

| 项目 | 当前电脑结果 |
|---|---|
| 操作系统 | Microsoft Windows 10.0.26200.9974 |
| GPU | NVIDIA GeForce RTX 5060 Ti，8,151 MiB，驱动 610.88 |
| Python 环境 | 项目 `.venv`，Python 3.10.11 |
| 核心测试 | `32 passed` |
| MCP 与在线检索 | MCP stdio 连接通过；真实四来源请求完成，限流来源如实记录，合并去重后 9 篇 |
| PDF 全文处理 | 公开 arXiv PDF 下载并成功转换为 Markdown |
| Llama 权重 | `models\Meta-Llama-3-8B-Instruct-ms`，完整权重 16,060,556,376 字节（约 14.96 GiB） |
| 固定查询 | `data/splits/test_200.json` 存在并通过资源检查 |
| 大型离线资源 | 全量语料、BM25/Hybrid 候选和 Dense 向量未包含在当前工作区 |

模型来自 ModelScope 的 `LLM-Research/Meta-Llama-3-8B-Instruct`，采用标准 Transformers/Safetensors 文件。项目的模型发现逻辑会读取权重索引并确认所有分片存在，因此不会把先前未下载完整的同名目录误判为可用模型。

## 本轮已验证与未验证边界

已经验证：Python 3.10 环境、项目完整依赖、模型定位和完整性检查、固定查询加载、32 项核心单元测试、MCP 工具连接、真实多来源检索、公开 PDF 转 Markdown、历史决策重放以及排序策略稳定性重放。

当前 RTX 5060 Ti 只有 8GB 显存，完整 8B 模型本地推理加载时显存不足。因此，本记录不声称已在当前电脑完成真实 Llama 在线推理；这不影响本轮策略、检索、PDF 解析、可视化和测试结果的课程展示。需要完整在线推理时，应在 V100 32GB 环境运行 FP16 服务，或在 V100 16GB 环境连接 4-bit OpenAI-compatible 服务。

大型数据和模型的获取、校验与放置方法见 [`resources.md`](resources.md)。正式 Anaconda 环境与 V100 差异见项目根目录的 [`REPRODUCE.md`](../REPRODUCE.md)。

## 当前电脑复查命令

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe scripts\verify_environment.py --profile web
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\prepare_data.py
```

全量离线资源补齐后运行 `--profile offline`。检查失败必须保留真实结果，不能把缺失资源或未完成的模型推理写成已通过。
