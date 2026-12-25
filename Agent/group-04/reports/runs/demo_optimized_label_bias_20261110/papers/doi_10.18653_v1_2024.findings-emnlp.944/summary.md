**基本信息**
================

* 作者:Mengfei Lan, Lecheng Zheng, Shufan Ming, Halil Kilicoglu
* 标题:Multi-label Sequential Sentence Classification via Large Language Model
* 年份:2024
* 来源:crossref, openalex
* DOI:10.18653/v1/2024.findings-emnlp.944
* URL:https://doi.org/10.18653/v1/2024.findings-emnlp.944
* PDF URL:https://aclanthology.org/2024.findings-emnlp.944

**研究问题和背景**
================

* 研究问题:研究大语言模型多标签分类中的标签顺序偏差

**核心方法与技术路线**
================

* 使用大语言模型(LLM)框架,结合in-context学习和参数高效的微调框架,考虑邻近上下文信息

**实验设计及主要结果**
================

* 实验结果:LLM-SSC框架在SSC任务中取得了出色的性能,在both in-context学习和参数高效微调设置下都取得了良好的结果

**主要贡献**
================

* 提出auto-weighting多标签对比学习损失,设计参数高效微调LLM框架,引入空间思考机制

**存在的局限性**
================

* 无

**与用户研究任务的相关性**
================

* 无

**证据索引**
================

* [E1] We utilize in-context learning to leverage the power of LLMs for this task.
* [E2] The goal for in-context learning is to generate the SSC label Ypredict given the input prompt XICL.
* [E3] To further explore the LLM application in SSC, we design a parameter-efficient fine-tuning framework of LLM.
* [E4] LLM-SSC integrates complete contextual information within the prompt and considers neighboring context when making predictions.
* [E5] we present a multi-label contrastive learning loss with auto-weighting scheme to reweight the importance of negative pairs and address the multi-label sequential sentence classification problem.
* [E6] Extensive experiments validate the remarkable capability of LLM-SSC in SSC tasks under both in-context learning and parameter-efficient finetuning settings.
* [E7] Automatically classifying sentences in full-text biomedical articles into introduction, methods, results and discussion.
* [E8] Fast and scalable neural embedding models for biomedical sentence classification.
* [E9] Pretrained language models for sequential sentence classification.
* [E10] by analyzing, as an example, the cytochrome P450BM3 monooxygenase (CYP102A1).
* [E11] pharmacologic inhibition of p38 MAPK exacerbated OA-induced DNA fragmentation and loss of delta psi(m) in T leukemia cells.
* [E12] suggesting that, in this instance, the p38 MAPK signaling pathway promoted cell survival.
* [E13] _Although working smoke alarms halve deaths_.
* [E14] _We tested whether theory-based education increases alarm operability_.
* [E15] _Randomised multiarm trial, with a single arm randomly selected for use each day, in low-income neighbourhoods in Maryland, USA._
