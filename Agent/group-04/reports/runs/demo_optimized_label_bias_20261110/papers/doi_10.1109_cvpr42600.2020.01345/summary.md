**基本信息**
================

* 作者: Vacit Oguz Yazici, Abel Gonzalez-Garcia, Arnau Ramisa, Bartlomiej Twardowski, Joost van de Weijer
* 标题: Orderless Recurrent Models for Multi-Label Classification
* 年份: 2020
* 来源: openalex
* DOI: 10.1109/cvpr42600.2020.01345
* URL: https://doi.org/10.1109/cvpr42600.2020.01345
* PDF URL: https://arxiv.org/pdf/1911.09996

**研究问题和背景**
================

* 研究大语言模型多标签分类中的标签顺序偏差

**核心方法与技术路线**
================

* Orderless Recurrent Models

**实验设计及主要结果**
================

* 训练方法: Orderless Recurrent Models
* 实验结果: The order of the ground truth labels is critical to determine the loss a given prediction will receive. The frequent-first approach, rare-first approach, and dictionary-order approach are proposed to improve the alignment between ground truth and predicted labels.
* 实验结果: Comparison of different ordering methods, results of different ordering algorithms, comparison of BCE and LSTM methods

**主要贡献**
================

* 提出了一种新的架构来解决多标签分类中的标签顺序偏差问题

**存在的局限性**
================

* 该论文没有提到具体的局限性

**与用户研究任务的相关性**
================

* 该论文解决了大语言模型多标签分类中的标签顺序偏差问题

**证据索引**
================

* [E1] The order of the ground truth labels is critical to determine the loss a given prediction will receive.
* [E2] The frequent-first approach, rare-first approach, and dictionary-order approach are proposed to improve the alignment between ground truth and predicted labels.
* [E3] Imposing any order (default order in this example) leads to high losses even though the labels are correct.
* [E4] We use per-class and overall precision, recall and F1 scores.
* [E5] We use an order-rigidness measure on the test set.
* [E6] We show order-rigidness and the percentage of images with duplicate predictions in Table 1.
* [E7] The results of different ordering algorithms can be seen in Table 2.
* [E8] We observed that the BCE models that we train yield much higher results than the ones cited in previous works.
* [E9] PLA outperforms the other strategies, and the attention model improves results with a significant gain.
* [E10] BCE re-uses evidence to predict different objects, and hence has higher co-occurence levels due to false positives.
* [E11] Figure 3: Co-occurence matrices for BCE (left) and PLA (right) models.
* [E12] The co-occurrence matrices show the relationships between different objects.
