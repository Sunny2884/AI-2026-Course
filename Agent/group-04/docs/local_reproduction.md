# Windows 本机配置与复现

> **继承档案说明：** 本页记录的是前任同学的 RTX 4090 环境，不是当前接手电脑。当前电脑的实际状态见 [`current_machine_validation.md`](current_machine_validation.md)，课程汇报时不得把两台机器的验证结果合并表述。

实验执行于 2026-11-24，环境于 2026-11-25 核对，时间均为北京时间。[实验结果](../results/local_reproduction/windows_2026-11-24/README.md) · [机器可读环境清单](../results/local_reproduction/windows_2026-11-24/manifests/environment.json)

## 本机环境

| 项目 | 实测配置 |
| --- | --- |
| 操作系统 | Windows 10 Home 22H2，内部版本 19045.6466 |
| CPU 与内存 | Intel Core i7-14700KF，28 个逻辑处理器，约 64 GiB 内存 |
| GPU 与驱动 | NVIDIA GeForce RTX 4090，驱动报告 49,140 MiB 显存，计算能力 8.9，驱动 595.97 |
| Python 与 CUDA | Python 3.10.20，PyTorch 2.5.0+cu124，PyTorch CUDA 12.4，CUDA 可用 |
| 主要 Python 依赖 | Transformers 4.42.4，Sentence Transformers 3.0.1，NumPy 1.26.4，PyArrow 16.1.0 |

本机环境使用 Conda `torch10` 激活 CUDA 依赖，再运行项目专用虚拟环境的 Python。原实验使用 V100 32GB，运行协议见[项目复现协议](../REPRODUCE.md)。

## 模型与数据

| 用途 | 本机配置 |
| --- | --- |
| E1 重排和 E7 补搜决策 | Meta-Llama-3-8B-Instruct，Transformers 服务以 FP16 在 GPU 上推理，接口 `http://127.0.0.1:8080/v1` |
| E4/E7 向量检索 | `BAAI/bge-base-en-v1.5`，GPU 编码，批大小 64，最大长度 512 |
| E4/E7 重排 | `BAAI/bge-reranker-v2-m3`，GPU FP16，批大小 8，最大长度 512 |
| LitSearch | `princeton-nlp/LitSearch`，版本 `9573fb284a1026c998df47024b888a163f0f0e25`，六个语料分片共 64,183 篇 |
| 评估划分 | 固定 [200 道测试查询](../data/splits/test_200.json)，开发集实验采用 [开发集](../data/splits/dev.json) 的前 30 道 |

参数见 [BM25 和划分配置](../config/offline.yaml)、[混合检索配置](../config/hybrid.yaml)及 [Llama 配置](../config/model.yaml)。六个语料分片逐一检查了 SHA-256，生成的语料 JSON 统一为 LF 换行后与项目资源清单中的哈希一致。[LitSearch 来源清单](../results/local_reproduction/windows_2026-11-24/manifests/litsearch_source.json) · [项目资源清单](../data/manifests/resources.json)

## 本机文件位置

以下目录均以 `%LOCALAPPDATA%\LiteratureAgent` 为根目录。

| 相对路径 | 内容 |
| --- | --- |
| `runtime\Scripts\python.exe` | 本次实验用的 Python |
| `models\Meta-Llama-3-8B-Instruct` | Llama 权重和分词器 |
| `huggingface` | BGE 模型缓存 |
| `offline\litsearch-parquet`、`offline\corpus.json` | 原始语料分片和提取标题、摘要后的语料 |
| `offline\reproduction\indexes` | BM25、Dense、Hybrid 的本地索引和候选 |
| `offline\reproduction` | 本机运行脚本、中间评分和运行结果 |
| `start-web.cmd` | 本机网页启动入口，默认地址 `http://127.0.0.1:8765/` |

项目内归档了指标、逐题指标、排名和决策记录。语料、模型、索引及中间评分留在上述本机路径。[归档入口](../results/local_reproduction/windows_2026-11-24/README.md)

## 用现有本机资源重跑

从项目根目录打开 PowerShell，加载本机环境变量。

```powershell
$litHome = Join-Path $env:LOCALAPPDATA 'LiteratureAgent'
$litPython = Join-Path $litHome 'runtime\Scripts\python.exe'
$litConda = Join-Path $env:USERPROFILE '.conda\envs\torch10'
$litRepro = Join-Path $litHome 'offline\reproduction'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = 'src'
$env:HF_HOME = Join-Path $litHome 'huggingface'
$env:HF_HUB_OFFLINE = '1'
```

全量 GPU 脚本使用本机已重建的 BM25 候选 `indexes\bm25_top50_test_dev.jsonl`，执行 E4 和复用原决策的 E7。原 BM25 候选和 E0 排名均由本机从全量语料重建。脚本复用现有索引与结果检查点，写入本机实验目录。

```powershell
conda run --no-capture-output --prefix $litConda $litPython -B -u (Join-Path $litRepro 'run_gpu_reproduction.py')
```

E1 和 E7 的本机 Llama 样本各运行测试集前 3 道。先确认模型服务在线。若服务尚未启动，可在另一个已设置相同变量的 PowerShell 窗口中运行项目的 [模型服务脚本](../scripts/transformers_server.py)。

```powershell
# 模型服务尚未启动时，在另一个 PowerShell 窗口运行
conda run --no-capture-output --prefix $litConda $litPython -B scripts/transformers_server.py --model (Join-Path $litHome 'models\Meta-Llama-3-8B-Instruct')
```

```powershell
Invoke-RestMethod 'http://127.0.0.1:8080/v1/models'
conda run --no-capture-output --prefix $litConda $litPython -B -u (Join-Path $litRepro 'run_llama_smoke.py') e1
conda run --no-capture-output --prefix $litConda $litPython -B -u (Join-Path $litRepro 'run_llama_smoke.py') e7
```
