**基本信息**
================

* 作者: Yuval Reif, Roy Schwartz
* 来源: [E1] Beyond Performance: Quantifying and Mitigating Label Bias in LLMs
* 年份: 2024
* 关键词: LLM, label order bias, label cardinality, multi-label text classification

**研究问题和背景**
================

LLMs have shown remarkable adaptability to diverse tasks, but recent work revealed they also exhibit label bias—an undesirable preference toward pre-predicting certain answers over others. This paper investigates label bias in LLMs and proposes a novel calibration method to mitigate it.

**核心方法与技术路线**
================

The authors propose a label bias calibration method tailored for few-shot prompting and use the Relative Standard Deviation of class-wise accuracy (RSD) as a metric to assess label bias.

**实验设计及主要结果**
================

The authors conduct extensive experiments with ten LLMs across 279 classification tasks and find that LLMs exhibit label bias even on tasks with semantically equivalent labels, and are resistant to label imbalance in most cases, except for extreme imbalance.

**主要贡献**
================

The authors propose a novel calibration method that outperforms existing calibration approaches and reduces label bias dramatically.

**存在的局限性**
================

LLMs still exhibit substantial label bias when faced with semantically equivalent labels.

**与用户研究任务的相关性**
================

Understanding and mitigating label bias in LLMs is important for their effective use in real-world applications.

**证据索引**
================

[E1] Beyond Performance: Quantifying and Mitigating Label Bias in LLMs, Yuval Reif, Roy Schwartz, 2024.
