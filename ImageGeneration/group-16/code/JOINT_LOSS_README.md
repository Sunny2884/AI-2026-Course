# 联合监督损失副本（2026-10-24）

原项目：`/root/rivermind-data/face_anonymization_step5/repo`

新项目：`/root/rivermind-data/face_anonymization_jointloss_20261024/repo`

原代码、模型权重和旧结果不修改。新项目的代码及 assets 为独立文件副本（无硬链接）；原数据与 Python 环境通过只读用途的软链接复用，不在本次安装或修改依赖。100 张 X' 已复制到新项目。旧基线/旧 FaRL 结果通过 `results/reference_*` 链接供评价读取。

## 联合损失

令 Y 为当前预测图，X0 为原图，X' 为已筛选匿名监督图，M=1 表示待匿名化的人脸区域。

`L = 1.0 L_attr + 2.0 L_id + 10.0 L_bg + 0.5 L_perc + 0.05 L_texture`

- **非身份属性保持**：`L_attr = mean_k(1 - cos(F_k(Y), F_k(X')))`。FaRL 的 CLS 和 patch token 分别单位化后求平均余弦距离，使用正确的 CLIP RGB 归一化。与旧仓库逐 token MSE 求和相比，数值尺度更明确。FaRL 仍是人脸通用特征，不能保证完全不含身份信息。
- **身份匿名化**：`L_id = relu(cos(R(crop(Y)), R(crop(X0))) - 0.30)^2`。FaceNet/VGGFace2 在人脸掩码包围框内提取身份嵌入。相似度高于边界才惩罚，减轻过度匿名化导致的面部扭曲。归一化使用 `(RGB01*255-127.5)/128`。0.30 是待校准的损失边界，不是经验证的安全阈值。
- **背景保持**：`L_bg = masked_mean(abs(Y-X0), 1-M)`，直接约束背景颜色和结构。
- **感知质量/监督一致性**：`L_perc = LPIPS(M*Y+(1-M)*X', X')`。只让人脸区域贡献变化，参考是匿名 X'，避免用原身份脸作为像素或感知重建目标。
- **额外高频伪影**：`L_texture = mean_M relu(abs(dx Y)-abs(dx X')) + mean_M relu(abs(dy Y)-abs(dy X'))`。只惩罚超过监督图的局部变化量，保留监督图已有纹理；它是正则项，不能单独证明自然质量提升。

上述五项均在同一个总损失中求梯度。参考特征提前 detach 并缓存；FaRL、FaceNet、LPIPS 和预训练生成主干全部冻结，只更新扩散采样的潜变量方向：

`latent_(t-1) = DDIM_step - sigma_t * strength(progress) * clip_rms(grad_latent L)`

前 30% 去噪步骤关闭引导，接下来 10% 线性增加到 0.10；单样本梯度 RMS 上限 0.10，只裁剪大梯度，不放大小梯度。所有权重与阈值是设计初值，必须等 GPU 单图/10 图测试后检查，不声称已获得新的效果提升。

## 与上一版的区别

上一版只用仓库现有 FaRL 目标特征 MSE 直接引导；身份和质量用于 X' 筛选及评价。这一版把显式身份 hinge、背景、LPIPS、纹理项加入同一个可微总损失，并改用规范化的平均 FaRL token 余弦损失。

`attr_only.json`、`attr_identity.json`、`attr_quality.json`、`joint_v1.json` 为一致实现下的四组消融配置。旧版 attr 结果可作额外参考，但因为属性损失公式和预处理也改变，不能把新旧差异全部归因于新增身份项；归因应比较这四组消融。

## 无卡时验证

```bash
cd /root/rivermind-data/face_anonymization_jointloss_20261024/repo
bash scripts/run_joint.sh cpu
```

CPU 测试覆盖五项单独梯度、权重组合、掩码语义、冻结模型、潜变量梯度、引导调度、梯度裁剪与异常输入。真实 FaRL/FaceNet/LPIPS 预检只做小图前向和反向，不加载大扩散主干，也不运行生成。预检结果保存在 `validation/cpu_preflight.json`。

## 有 3090 后执行

```bash
cd /root/rivermind-data/face_anonymization_jointloss_20261024/repo
bash scripts/run_joint.sh start smoke1
bash scripts/run_joint.sh status smoke1
# 确认单图退出码 0、损失日志和显存后再做 10 张：
bash scripts/run_joint.sh start smoke10
bash scripts/run_joint.sh status smoke10
# 检查 10 张效果，必要时新建配置，不覆盖已运行的配置目录。
bash scripts/run_joint.sh start full100
bash scripts/run_joint.sh status full100
bash scripts/run_joint.sh evaluate full100
```

同一张 3090 上按顺序运行任务，不要同时启动多个模式。每个 `start` 都使用 tmux；SSH 断线不影响运行，重发相同命令可继续剩余样本。若会话仍存在则不会重复启动。

需要消融时，顺序执行 `start ablation10 attr_only`、`start ablation10 attr_identity`、`start ablation10 attr_quality`、`start ablation10 joint_v1`；每次确认上一个退出后再开下一个，并用 `evaluate ablation10 配置名` 保存评价。

## 结果与恢复

- `results/joint_模式_配置/images/`：生成图；`masks/`：遮挡原图；`latents/`：原始编码及条件。
- `loss_logs/图片名.jsonl`：每步损失及加权分量、身份相似度、梯度 RMS、调度强度。
- `run_manifest.json`：参数、输入路径与核心代码 SHA256。参数/代码不一致会拒绝混跑。
- `completed/图片名.json`：输出全保存成功后原子写入完成标记。只跳过具有同一运行 ID 且三类输出齐全的样本。
- `logs/*.log` / `logs/*.exit`：tmux 日志和退出码；0 表示正常结束。

恢复粒度为“图像”：未完成的一张从其第一个扩散步骤重算，已完成图像跳过。不是扩散中间步断点，也没有网络参数训练/优化器 checkpoint。无卡阶段不能验证真实生成显存峰值与 GPU 效果；3090 的 24 GB 仍需 smoke1 实测。

联合损失的设计与接入已实现，不能将 CPU 梯度验证称为完成 GPU 实验。上一版 100 张结果是旧方法结果，不能用作这版联合损失的结果。
