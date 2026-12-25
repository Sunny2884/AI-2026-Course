# ReasonAlignment 自动停止 Demo

这个 Demo 复用自动停止实验的模型组合：

- 生成器：Qwen-2.5-7B-Instruct
- 批判器：CLM8B（Llama-3-Instruct 8B 基座）
- 最大推理轮数：5
- 自动停止：批判器输出 `[Good]` 时停止，否则继续修正

## 服务器启动

在 atrust 服务器项目根目录执行：

```bash
bash demo/start_demo.sh
```

默认使用前两张卡运行生成器、后两张卡运行批判器。查看日志：

```bash
tail -f logs/demo_app.log
tail -f logs/demo_generator.log
tail -f logs/demo_critic.log
```

停止：

```bash
bash demo/stop_demo.sh
```

如果只想先查看网页交互，不加载模型：

```bash
DEMO_MOCK=1 bash demo/start_demo.sh
```

## 本地访问服务器 Demo

在本地执行 SSH 端口转发：

```bash
ssh -N -L 8000:127.0.0.1:8000 59.67.149.83
```

然后浏览器打开 `http://127.0.0.1:8000`。

## 注意

服务器端的 `test.json` 用于提供 2WikiMultiHopQA 的检索文档。对数据集中已有问题，Demo 会优先找到相似问题及其文档；对于新问题，它使用问题词项重叠做轻量检索。正式展示时建议准备 3–5 个数据集中的示例问题。
