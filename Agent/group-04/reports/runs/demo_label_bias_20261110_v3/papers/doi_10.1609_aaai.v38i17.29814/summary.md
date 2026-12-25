**基本信息**
================

* 作者：Jiangnan Li, Yice Zhang, Shiwei Chen, Ruifeng Xu
* 标题：Enhancing Multi-Label Classification via Dynamic Label-Order Learning
* 出版日期：2024
* 来源：openalex
* DOI：10.1609/aaai.v38i17.29814
* URL：https://doi.org/10.1609/aaai.v38i17.29814
* PDF URL：https://ojs.aaai.org/index.php/AAAI/article/download/29814/31412

**研究问题和背景**
================

What methods reduce label order bias and control label cardinality in LLM-based multi-label text classification?

**核心方法与技术路线**
================

* Dynamic label-order learning approach that adaptively learns a label order for each sample
* SEQ2SEQ models, separator tokens, autoregressive decomposition

**实验设计及主要结果**
================

* Extensive experiments on public datasets reveal that our approach greatly outperforms previous methods
* The approach consistently outperforms previous methods across all four datasets, achieving an average improvement of 2% in F1-score
* The difficulty-prioritized label ordering principle attains the best performance on LLMs

**主要贡献**
================

* Proposes a dynamic label-order learning approach that adaptively learns a label order for each sample
* Reduces label order bias and controls label cardinality in LLM-based multi-label text classification

**存在的局限性**
================

* Not stated in this paper

**与用户研究任务的相关性**
================

* The paper proposes a method to reduce label order bias and control label cardinality in LLM-based multi-label text classification, which is relevant to the research task

**证据索引**
================

* [E1] Generative methods tackle Multi-Label Classification (MLC) by autoregressively generating label sequences.
* [E2] Previous works adopt static label-ordering methods, assigning a unified label order for all samples based on label frequencies or co-occurrences.
* [E3] Extensive experiments on public datasets reveal that our approach greatly outperforms previous methods.
* [E4] The probability p(L|x) is approximated by p(y|x).
* [E5] The SEQ2SEQ model further decomposes p(y|x) autoregressively using the chain rule.
* [E6] The objective is to optimize the parameters θ through the following objective: _θˆ = argmax_ � log pθ(y|x).
* [E7] We construct multiple candidate label sequences based on both the ordered and unordered labels.
* [E8] We estimate the difficulty of labels by calculating the perplexity of these sequences using a SEQ2SEQ model.
* [E9] We optimize the SEQ2SEQ model on these sequences through a loss function.
* [E10] Following previous works Qin et al. (2019); Madaan et al. (2022), we leverage BART-base (Lewis et al. 2020) as the backbone and implement our approach on top of it.
* [E11] To reduce randomness, we repeat our approach three times with different seeds and report the average results.
* [E12] Our approach consistently outperforms previous methods across all four datasets, achieving an average improvement of 2% in F1-score.
* [E13] The difficulty-prioritized label ordering principle attains the best performance on LLMs.
* [E14] The approach reduces label order bias and controls label cardinality in LLM-based multi-label text classification.
* [E15] Both the alphabetical order method and our approach predict love first.
* [E16] However, in alphabetical order, joy precedes love, causing the alphabetical order method to overlook joy once love has been predicted.
* [E17] When the sequence is not too long, we can ignore the consumption of attention, that the time complexity of a SEQ2SEQ model is linearly related to the sequence length.
* [E18] This paper investigates the label order in multi-label classification.
* [E19] We first uncover the significant impact of label order on label generation and highlight the limitations of previous label-ordering methods.
* [E20] Empirical evaluations on public datasets demonstrate the superiority of our approach over previous methods.
