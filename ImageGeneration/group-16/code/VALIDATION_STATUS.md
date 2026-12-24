# 联合损失无卡交付状态

当前实现已部署在服务器独立副本：
`/root/rivermind-data/face_anonymization_jointloss_20261024/repo`

已通过：

- 12 项 CPU 单元/采样器接入测试，退出码 0（`validation/cpu_unit_tests.log`）。
- 真实 FaRL、FaceNet、LPIPS 权重严格加载与 CPU 前向/反向，退出码 0（`validation/cpu_preflight.json` / `.log` / `.exit`）。
- 100 张输入、100 张对应监督图 X' 以及全部需要的权重文件检查。
- 真实网络测试总损失 1.28905；输入梯度 RMS 0.0046338，有限且非零；辅助网络全部冻结。这是小图梯度预检数值，不是新方法生成效果指标。
- 命令行帮助与 shell 脚本语法检查。
- 无 GPU 时生成入口主动拒绝启动，未运行图像生成。
- 原项目代码 SHA256 前后核对一致（`../audit/original_code_after_check.log`）。

尚待有卡时验证：

- 3090 上真实扩散模型单图的完整运行、显存峰值和速度。
- 10 张调参及四组消融；之后 100 张正式实验与独立评价。
- 联合损失的权重、匿名化边界尚未通过 GPU 实验调优；不能声称已有效果提升。

首次有卡执行：

```bash
cd /root/rivermind-data/face_anonymization_jointloss_20261024/repo
bash scripts/run_joint.sh start smoke1
bash scripts/run_joint.sh status smoke1
```

之后按 `JOINT_LOSS_README.md` 依次运行 smoke10、full100 和评价。每个 start 都脱离 SSH 在 tmux 中运行，已完成图像可恢复；未完成图像从头计算。
