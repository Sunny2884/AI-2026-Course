**基本信息**
================

* 作者:Ximing Zhang, Qian-Wen Zhang, Zhao Yan, Ruifang Liu, Yunbo Cao
* 论文标题:Enhancing Label Correlation Feedback in Multi-Label Text Classification via Multi-Task Learning
* 发表期刊:arxiv
* 发表时间:2021
* DOI:arxiv:2106.03103v1

**研究问题和背景**
================

Multi-label text classification (MLTC) is an important natural language processing task with applications in text categorization, information retrieval, web mining, and many other real-world scenarios. In MLTC, each given document is associated with a set of labels which are often related statistically and semantically. Label correlations should be sufficiently utilized to build multi-label text classification models.

**核心方法与技术路线**
================

The input structure is designed to guarantee that words and labels are embedded together in the same space. With the joint embedding mechanism, the model could pay more attention to two facets: 1) The correlations between document and labels. 2) The correlations among labels. Various methods are adopted as baselines, including Binary Relevance (BR), CNN, LEAM, LSAN, and BERT.

**实验设计及主要结果**
================

The experiment shows that LACO produces more diverse label combinations and achieves good accuracy, while Seq2SeqT tends to "remember" label combinations and has poor generalization ability to unseen label combinations.

**主要贡献**
================

The proposed multi-task mechanisms enhance LACO to converge much faster and learn a more robust and common representation.

**存在的局限性**
================

Not stated in the paper.

**与用户研究任务的相关性**
================

The paper presents a method to reduce label order bias and control label cardinality in LLM-based multi-label text classification.

**证据索引**
================

[E1] Multi-label text classification (MLTC) is an important natural language processing task with applications in text categorization, information retrieval, web mining, and many other real-world scenarios (Zhang and Zhou, 2014; Liu et al., 2020).

[E2] The input structure is designed to guarantee that words and labels are embedded together in the same space.

[E3] With the joint embedding mechanism, the model could pay more attention to two facets: 1) The correlations between document and labels. 2) The correlations among labels.

[E4] Various methods are adopted as baselines, including Binary Relevance (BR), CNN, LEAM, LSAN, and BERT.

[E5] The proposed multi-task mechanisms are able to enhance LACO to converge much faster.

[E6] The feature exchanging through multi-tasks accelerates the model to learn a more robust and common representation.

[E7] Seq2SeqT tends to “remember” label combinations, the generated label sets are most alike, indicating a poor generalization ability to unseen label combinations.

[E8] The proposed multi-task mechanisms enhance LACO to converge much faster.

[E9] The feature exchanging through multi-tasks accelerates the model to learn a more robust and common representation.

[E10] The experiment shows that LACO produces more diverse label combinations and achieves good accuracy, while Seq2SeqT tends to “remember” label combinations and has poor generalization ability to unseen label combinations.
