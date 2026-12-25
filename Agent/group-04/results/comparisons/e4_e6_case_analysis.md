# E4 与 E6 决策 Agent 案例分析

- 改善 14 条，下降 58 条，不变 128 条。
- 案例按 nDCG@5 差值自动选择；Gold 仅用于运行后解释。

## 改善案例

### inline_nonacl:0131

Could you recommend a study that investigates enhancing prompt engineering techniques for generative models using meta-learning strategies?

- 策略：enhanced；nDCG@5 0.000000 → 1.000000（+1.000000）
- core_topic：Natural Language Processing
- research_focus：Prompt Engineering
- refined_query：Investigate studies on enhancing prompt engineering techniques for generative models using meta-learning strategies
- 实际增强 BGE 输入：Investigate studies on enhancing prompt engineering techniques for generative models using meta-learning strategies Core topic: Natural Language Processing. Research focus: Prompt Engineering. Required aspects: generative models; meta-learning; study. Exclude: survey; review. Original query: Could you recommend a study that investigates enhancing prompt engineering techniques for generative models using meta-learning strategies?
  - Gold `252519660`：E4 rank=6，增强 BGE rank=1；MetaPrompting: Learning to Learn Better Prompts

### inline_nonacl:0279

In multi-hop question answering, is there a paper that explores "per-hop" retrieval evaluation that treats each hop of retrieval independently?

- 策略：enhanced；nDCG@5 0.000000 → 1.000000（+1.000000）
- core_topic：multi-hop question answering
- research_focus：evaluation methods
- refined_query：Multi-hop QA evaluation methods that assess per-hop retrieval independently
- 实际增强 BGE 输入：Multi-hop QA evaluation methods that assess per-hop retrieval independently Core topic: multi-hop question answering. Research focus: evaluation methods. Required aspects: per-hop retrieval; independent evaluation. Exclude: full-text retrieval; end-to-end evaluation. Original query: In multi-hop question answering, is there a paper that explores "per-hop" retrieval evaluation that treats each hop of retrieval independently?
  - Gold `237592852`：E4 rank=12，增强 BGE rank=1；Combining Lexical and Dense Retrieval for Computationally Efficient Multi-hop Question Answering

### inline_nonacl:0107

Can you give me a paper that does self-supervised contrastive learning of sentence embeddings by sampling in-batch negatives?

- 策略：enhanced；nDCG@5 0.430677 → 1.000000（+0.569323）
- core_topic：self-supervised contrastive learning of sentence embeddings
- research_focus：natural language processing
- refined_query：Self-supervised contrastive learning of sentence embeddings using in-batch negatives
- 实际增强 BGE 输入：Self-supervised contrastive learning of sentence embeddings using in-batch negatives Core topic: self-supervised contrastive learning of sentence embeddings. Research focus: natural language processing. Required aspects: sentence embeddings; contrastive learning; in-batch negatives. Exclude: supervised learning; out-of-batch negatives. Original query: Can you give me a paper that does self-supervised contrastive learning of sentence embeddings by sampling in-batch negatives?
  - Gold `233296292`：E4 rank=4，增强 BGE rank=1；SimCSE: Simple Contrastive Learning of Sentence Embeddings

### manual_acl:0437

Which paper about parameter-efficient finetuning first proposes to feed the pretrained weight instead of the activation to an adapter?

- 策略：enhanced；nDCG@5 0.500000 → 1.000000（+0.500000）
- core_topic：parameter-efficient finetuning
- research_focus：adapter-based fine-tuning
- refined_query：Parameter-efficient finetuning papers that propose feeding pretrained weights to adapters
- 实际增强 BGE 输入：Parameter-efficient finetuning papers that propose feeding pretrained weights to adapters Core topic: parameter-efficient finetuning. Research focus: adapter-based fine-tuning. Required aspects: pretrained weight; adapter; finetuning. Exclude: activation; adapter-free. Original query: Which paper about parameter-efficient finetuning first proposes to feed the pretrained weight instead of the activation to an adapter?
  - Gold `258947572`：E4 rank=3，增强 BGE rank=1；Parameter-Efficient Fine-Tuning without Introducing New Latency

### inline_nonacl:0291

Is there research on a specialized language model designed to detect mental health issues on social media platforms?

- 策略：enhanced；nDCG@5 0.000000 → 0.500000（+0.500000）
- core_topic：Mental Health Detection on Social Media
- research_focus：Language Models
- refined_query：Research on specialized language models designed to detect mental health issues on social media platforms
- 实际增强 BGE 输入：Research on specialized language models designed to detect mental health issues on social media platforms Core topic: Mental Health Detection on Social Media. Research focus: Language Models. Required aspects: specialized language model; mental health issues; social media platforms. Exclude: general language models; non-mental health issues. Original query: Is there research on a specialized language model designed to detect mental health issues on social media platforms?
  - Gold `240288892`：E4 rank=9，增强 BGE rank=3；MentalBERT: Publicly Available Pretrained Language Models for Mental Healthcare

## 下降案例

### inline_nonacl:0186

Could you suggest a dataset containing diverse, intricate natural language queries that necessitate multi-step reasoning, comparing attributes, and performing set operations for answering questions from a knowledge base, without depending on entity linking?

- 策略：enhanced；nDCG@5 1.000000 → 0.000000（-1.000000）
- core_topic：Natural Language Queries
- research_focus：Dataset for Multi-Step Reasoning
- refined_query：A dataset containing diverse, intricate natural language queries that necessitate multi-step reasoning, comparing attributes, and performing set operations for answering questions from a knowledge base, without entity linking.
- 实际增强 BGE 输入：A dataset containing diverse, intricate natural language queries that necessitate multi-step reasoning, comparing attributes, and performing set operations for answering questions from a knowledge base, without entity linking. Core topic: Natural Language Queries. Research focus: Dataset for Multi-Step Reasoning. Required aspects: diverse; intricate; multi-step reasoning; set operations. Exclude: entity linking. Original query: Could you suggest a dataset containing diverse, intricate natural language queries that necessitate multi-step reasoning, comparing attributes, and performing set operations for answering questions from a knowledge base, without depending on entity linking?
  - Gold `247362971`：E4 rank=1，增强 BGE rank=12；KQA Pro: A Dataset with Explicit Compositional Programs for Complex Question Answering over Knowledge Base

### manual_acl:0478

Which paper produces a dataset for text simplification in over 12 languages and evaluates both finetuning and in context learning approaches to text simplification in those languages?

- 策略：enhanced；nDCG@5 1.000000 → 0.000000（-1.000000）
- core_topic：Text Simplification
- research_focus：Dataset and Evaluation
- refined_query：Dataset for text simplification in over 12 languages, evaluating finetuning and in context learning approaches
- 实际增强 BGE 输入：Dataset for text simplification in over 12 languages, evaluating finetuning and in context learning approaches Core topic: Text Simplification. Research focus: Dataset and Evaluation. Required aspects: text simplification; finetuning; in context learning. Exclude: specific paper ID; evaluation metrics. Original query: Which paper produces a dataset for text simplification in over 12 languages and evaluates both finetuning and in context learning approaches to text simplification in those languages?
  - Gold `258887622`：E4 rank=1，增强 BGE rank=19；Revisiting non-English Text Simplification: A Unified Multilingual Benchmark

### inline_nonacl:0211

Could you suggest research that examines how prompt tuning can be used for domain transfer?

- 策略：enhanced；nDCG@5 1.000000 → 0.000000（-1.000000）
- core_topic：Natural Language Processing
- research_focus：Prompt Tuning for Domain Transfer
- refined_query：Research on using prompt tuning for domain transfer in natural language processing
- 实际增强 BGE 输入：Research on using prompt tuning for domain transfer in natural language processing Core topic: Natural Language Processing. Research focus: Prompt Tuning for Domain Transfer. Required aspects: domain transfer; prompt tuning; natural language processing. Exclude: specific models; evaluation metrics. Original query: Could you suggest research that examines how prompt tuning can be used for domain transfer?
  - Gold `233296808`：E4 rank=1，增强 BGE rank=12；The Power of Scale for Parameter-Efficient Prompt Tuning

### inline_nonacl:0302

What concerns or key points have been highlighted in scholarly articles about employing random divisions in machine learning datasets, especially with respect to contamination of the test set?

- 策略：enhanced；nDCG@5 1.000000 → 0.000000（-1.000000）
- core_topic：Machine Learning
- research_focus：Dataset Division
- refined_query：Scholarly articles on random divisions in machine learning datasets, focusing on test set contamination
- 实际增强 BGE 输入：Scholarly articles on random divisions in machine learning datasets, focusing on test set contamination Core topic: Machine Learning. Research focus: Dataset Division. Required aspects: random divisions; machine learning; dataset contamination. Exclude: specific algorithms; evaluation metrics. Original query: What concerns or key points have been highlighted in scholarly articles about employing random divisions in machine learning datasets, especially with respect to contamination of the test set?
  - Gold `218487319`：E4 rank=1，增强 BGE rank=19；We Need to Talk About Random Splits

### manual_acl:0492

Which paper used both automatically generated and manual templates with word tuples to adapt language models from one timestamp to another?

- 策略：enhanced；nDCG@5 1.000000 → 0.000000（-1.000000）
- core_topic：Natural Language Processing
- research_focus：Language Model Adaptation
- refined_query：Papers using both automatically generated and manual templates with word tuples to adapt language models across different timestamps
- 实际增强 BGE 输入：Papers using both automatically generated and manual templates with word tuples to adapt language models across different timestamps Core topic: Natural Language Processing. Research focus: Language Model Adaptation. Required aspects: automatic generation; manual templates; word tuples. Exclude: non-linguistic adaptation; non-time-based adaptation. Original query: Which paper used both automatically generated and manual templates with word tuples to adapt language models from one timestamp to another?
  - Gold `251741028`：E4 rank=1，增强 BGE rank=15；Learning Dynamic Contextualised Word Embeddings via Template-based Temporal Adaptation

