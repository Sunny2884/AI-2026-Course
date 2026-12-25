**基本信息**
================

* 研究任务:研究大语言模型多标签分类中的标签顺序偏差
* 基础文献:全文
* 证据索引:
	+ [E1] doi:10.1007/s11042-026-21971-7

**研究问题和背景**
================

* 研究问题:multi-label text classification
* 背景:Multi-label text classification (MLTC) with label order bias

**核心方法与技术路线**
================

* 方法:MFLRA: leveraging multi-order feature–label relevance and ambiguity with label interaction for feature selection
* 技术路线:CODAS, MFLRA, Elastic Net Regression, MLKNN

**实验设计及主要结果**
================

* 实验设计: not stated in this chunk
* 主要结果: not stated in this chunk

**主要贡献**
================

* MFLRA addresses the gap of label–label correlations or second-order feature–label interactions in existing methods
* MFLRA jointly models first- and second-order feature–label importance through Elastic Net Regression and incorporates entropy-based label uncertainty weights

**存在的局限性**
================

* Applicability to other types of ML data
* Scalability for high-dimensional datasets
* Tuning of Elastic Net regularization parameters
* Performance on low-resource datasets

**与用户研究任务的相关性**
================

* The paper presents a novel approach to feature selection for multi-label text classification, which can be applied to various real-world applications

**证据索引**
================

* [E1] doi:10.1007/s11042-026-21971-7
