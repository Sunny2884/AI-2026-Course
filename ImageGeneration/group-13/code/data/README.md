# 数据目录约定

本目录不包含数据集。复现前请准备以下结构：

```text
face_data/
├── train/    16,000 张 FFHQ 训练图像
├── val/       2,000 张验证图像
└── test/      2,000 张测试图像
face_dataset_test.csv   测试集 id → image_path 映射
```

最终实验使用 FFHQ 的 20,000 张图像，按 16,000:2,000:2,000 划分；`face_dataset_test.csv` 中 `id` 为 Kaggle 的 2,000 个测试 ID，`image_path` 为 `face_data/test` 下的文件名。

运行 `scripts/build_full16_remote.sh` 后会生成几何 X′：

```text
data/full16_shards/shard0..7/       训练图软链
data/dataset_16k/shard0..7/{train,val}/
```

运行 `semantic_v1/run_pipeline.sh` 后会生成语义 X′：

```text
semantic_v1/data/shard0..7/{train,val}/
```

数据集、X′ 和生成图像均不随本代码包提供。
