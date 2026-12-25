**基本信息**
* 作者：Che-Ping Tsai, Hung-Yi Lee
* 标题：Order-free Learning Alleviating Exposure Bias in Multi-label Classification
* 来源：arxiv
* 年份：2019
* URL：http://arxiv.org/abs/1909.03434v1
* PDF URL：https://arxiv.org/pdf/1909.03434v1

**研究问题和背景**
* 问题：What methods reduce label order bias and control label cardinality in LLM-based multi-label text classification?
* 背景：[E1]

**核心方法与技术路线**
* proposed a new framework for MLC which does not rely on a predefined label order
* employed a bidirectional LSTM as an encoder E
* used binary relevance decoder
* Order-free Learning alleviates exposure bias in multi-label classification

**实验设计及主要结果**
* Experiments on Audio set: The performance of each model is shown in Table 4. OCD outperforms other RNN decoder-based models in maF1, miF1 and ebF1, and performs worse than BR only in terms of miF1.
* Position-wise accuracy on AAPD: Position-wise accuracy of different models at each time step on AAPD.

**主要贡献**
* alleviates exposure bias
* has better generalization capability

**存在的局限性**
* not stated in this chunk

**与用户研究任务的相关性**
* The paper presents a method to reduce label order bias and control label cardinality in LLM-based multi-label text classification

**证据索引**
[E1] Che-Ping Tsai and Hung-Yi Lee. Order-free Learning Alleviating Exposure Bias in Multi-label Classification. arXiv preprint arXiv:1909.03434v1, 2019.
