**基本信息**
================

* 研究任务: 研究大语言模型多标签分类中的标签顺序偏差
* 基础信息: 仅基于摘要

**研究问题和背景**
================

Inter-patient variability and complex multi-label correlations in electrocardiogram analysis

**核心方法与技术路线**
================

Low-rank adaptation (LoRA) fine-tuned large language models with a dynamic graph convolutional network

**实验设计及主要结果**
================

F 1-scores of 0.781 for the five class task and 0.370 for the twenty class task on the PTB-XL dataset, and an F 1-score of 0.606 on the CPSC2018 dataset

**主要贡献**
================

A scalable and accurate solution for diagnosing cardiac conditions in complex clinical environments where annotated data is limited

**存在的局限性**
================

Not stated in this chunk

**与用户研究任务的相关性**
================

The proposed framework provides a solution for diagnosing cardiac conditions in complex clinical environments where annotated data is limited

**证据索引**
================

[E1] The application of LoRA allows the model to encode specific signal features and mitigate inter-patient variability while retaining essential clinical semantic knowledge.
[E2] The dynamic graph convolutional module is designed to capture the complex correlations between diverse cardiac diseases, thereby enhancing the modeling of multi-label dependencies.
[E3] The proposed framework provides a scalable and accurate solution for diagnosing cardiac conditions in complex clinical environments where annotated data is limited.
