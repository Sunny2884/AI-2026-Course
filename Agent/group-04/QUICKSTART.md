# Quickstart

Windows/Anaconda 推荐入口：

```powershell
.\run.ps1 -Action Setup
.\run.ps1 -Action Doctor
.\run.ps1 -Action Web
```

使用固定问题运行真实 Demo：

```powershell
.\run.ps1 -Action BaselineDemo -Query "your research question" -TopK 5
.\run.ps1 -Action OptimizedDemo -Query "your research question" -TopK 5
```

固定测试集离线复现（需要先补齐大文件资源）：

```powershell
.\run.ps1 -Action BaselineOffline
.\run.ps1 -Action OptimizedOffline
.\run.ps1 -Action Compare
```

macOS/Linux 或已有虚拟环境可继续使用：

```bash
./run.sh setup
./run.sh doctor
./run.sh --mode baseline --task online --query-file examples/research_task.txt --top-k 5
./run.sh --mode optimized --task online --query-file examples/research_task.txt --top-k 5
```

[在另一台电脑上安装并启动网页](README.md#其他电脑安装与启动网页)。

离线复现使用固定的 200 条 LitSearch 查询：

```bash
./run.sh --mode baseline --task offline
./run.sh --mode optimized --task offline
./run.sh --task compare
```

模型可通过 `LLAMA_MODEL_PATH` 指定；也可在 `config/model.yaml` 配置已运行的 OpenAI-compatible 本地服务和模型路径。在线结果位于 `reports/runs/<run_id>/`，离线结果位于 `results/`。
