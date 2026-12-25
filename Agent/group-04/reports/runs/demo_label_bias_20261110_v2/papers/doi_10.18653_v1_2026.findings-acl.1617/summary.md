**基本信息**
: OPINE: A Prior-calibrated Scoring Framework for LLM-based Multi-label Scientific Opinion Classification
**研究问题和背景**
: What methods reduce label order bias and control label cardinality in LLM-based multi-label text classification?
**核心方法与技术路线**
: OPINE: A Prior-calibrated Scoring Framework for LLM-based Multi-label Scientific Opinion Classification
**实验设计及主要结果**
: The paper presents the results of several experiments, including the evaluation of different LLMs and input configurations. OPINE consistently provides substantial gains, particularly on smaller architectures. Label-wise scoring yields the most stable and superior performance across various LLMs.
**主要贡献**
: OPINE enables mid-sized models to bridge the performance gap, achieving high-level results with far greater parameter efficiency. OPINE's superiority likely stems from reducing the model's cognitive load by evaluating labels independently.
**存在的局限性**
: not stated in this chunk
**与用户研究任务的相关性**
: The paper is relevant to the research problem of reducing label order bias and controlling label cardinality in LLM-based multi-label text classification.
**证据索引**
: [E1] autoregressive generation tends to suppress concurrent labels, often obscuring the model's true underlying confidence.
[E2] This limitation highlights the potential of transitioning from direct text generation toward more explicit scoring-based inference.
[E3] Existing applications of scoring-based inference remain largely confined to ranking and evaluation tasks, and its potential within scientific opinion classification remains underexplored.
[E4] We construct a new benchmark for fine-grained scientific opinion classification, comprising 5,024 opinion sentences annotated from 82 full-text papers in ACL 2024.
[E5] The dataset was annotated by two PhD students, achieving a Cohen’s Kappa of 0.863, indicating a high level of inter-annotator agreement.
[E6] We report Micro-, Macro-, and Example-average precision, recall, and F1 for all models under our proposed OPINE.
[E7] OPINE consistently provides substantial gains, particularly on smaller architectures.
[E8] Label-wise scoring yields the most stable and superior performance across various LLMs.
[E9] OPINE's superiority likely stems from reducing the model's cognitive load by evaluating labels independently.
[E10] The best result is bold and the second best is underlined.
[E11] ↑ means the improvement of over the baseline configuration that uses only sentence content information; while means the decrease.
[E12] OPINE is built upon the context-enhanced settings.
