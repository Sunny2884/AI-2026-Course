# E2/E3 典型案例分析

- E3 相对 E2 改善：28 条；下降：40 条；不变：132 条。
- E3 回退查询：15/200。
- 下列案例按 nDCG@5 差值自动排序；Gold 只用于事后分析。

## 改善最大的案例

### manual_acl:0415

Is there any work that allows large numbers of model outputs to be encoded and compared by causal language models in a single forward pass?

- nDCG@5：E2=0.000000，E3=1.000000，变化=+1.000000
- E3 是否回退：False
  - Gold `258999673`：BGE rank=7，Llama rank=1；EEL: Efficiently Encoding Lattices for Reranking；Llama=80.0，理由=Efficient encoding of large numbers of model outputs for comparison by causal language models.

### inline_nonacl:0318

What research has been conducted on creating neural network frameworks for parsing text into SQL?

- nDCG@5：E2=0.000000，E3=1.000000，变化=+1.000000
- E3 是否回退：False
  - Gold `233210172`：BGE rank=6，Llama rank=1；ShadowGNN: Graph Projection Neural Network for Text-to-SQL Parser；Llama=95.0，理由=Directly addresses text-to-SQL parsing with neural networks.

### inline_nonacl:0307

What papers explore replacing schema linking with human annotations to study the maximum potential benefit of schema linking for text-to-SQL tasks?

- nDCG@5：E2=0.000000，E3=1.000000，变化=+1.000000
- E3 是否回退：False
  - Gold `236478283`：BGE rank=15，Llama rank=1；Awakening Latent Grounding from Pretrained Language Models for Semantic Parsing；Llama=90.0，理由=Explores awakening latent grounding from pretrained language models for semantic parsing, which could potentially be applied to replacing schema linking with human annotations

### inline_nonacl:0189

Could you suggest a study examining how transformer models utilize feed-forward neural networks (FFNs) to encode factual information?

- nDCG@5：E2=0.000000，E3=0.630930，变化=+0.630930
- E3 是否回退：False
  - Gold `229923720`：BGE rank=6，Llama rank=2；Transformer Feed-Forward Layers Are Key-Value Memories；Llama=85.0，理由=Directly examines FFNs in transformer models.

### manual_acl:0477

Which paper presents an easy to implement and high performing method for OOD detection with language models?

- nDCG@5：E2=0.386853，E3=1.000000，变化=+0.613147
- E3 是否回退：False
  - Gold `258832820`：BGE rank=5，Llama rank=1；Is Fine-tuning Needed? Pre-trained Language Models Are Near Perfect for Out-of-Domain Detection；Llama=95.0，理由=Directly leveraging pre-trained language models for OOD detection, with near-perfect performance and ease of implementation

## 下降最大的案例

### manual_acl:0462

Which paper first shows that it is possible to maintain high LLM reasoning performance with in-context examples that are absurdly wrong?

- nDCG@5：E2=1.000000，E3=0.000000，变化=-1.000000
- E3 是否回退：False
  - Gold `254877569`：BGE rank=1，Llama rank=6；Towards Understanding Chain-of-Thought Prompting: An Empirical Study of What Matters；Llama=20.0，理由=Paper does not address the specific question of maintaining high LLM reasoning performance with in-context examples that are absurdly wrong.

### inline_nonacl:0113

Could you direct me to studies investigating the enhancement of bi-encoder text matching performance through the application of knowledge distillation methods?

- nDCG@5：E2=1.000000，E3=0.000000，变化=-1.000000
- E3 是否回退：False
  - Gold `244954670`：BGE rank=1，Llama rank=13；VIRT: Improving Representation-based Text Matching via Virtual Interaction；Llama=20.0，理由=No direct relevance to knowledge distillation for bi-encoder text matching.
  - Gold `256461055`：BGE rank=2，Llama rank=14；VIRT: Improving Representation-based Text Matching via Virtual Interaction；Llama=20.0，理由=No direct relevance to knowledge distillation for bi-encoder text matching.

### inline_nonacl:0341

Which paper presents a platform that emphasizes evaluating the robustness of models on benchmarks?

- nDCG@5：E2=0.630930，E3=0.000000，变化=-0.630930
- E3 是否回退：False
  - Gold `233444226`：BGE rank=2，Llama rank=9；Dynabench: Rethinking Benchmarking in NLP；Llama=60.0，理由=Introduces a platform for dynamic dataset creation and model benchmarking

### manual_acl:0457

Which paper first proposed extracting the pair of target and stance from sentences?

- nDCG@5：E2=0.630930，E3=0.000000，变化=-0.630930
- E3 是否回退：False
  - Gold `259370562`：BGE rank=2，Llama rank=10；A New Direction in Stance Detection: Target-Stance Extraction in the Wild；Llama=20.0，理由=Does not mention target-stance extraction.

### manual_iclr:0592

Which paper trains on linear regression to hypothesize how fine-tuning affects language models?

- nDCG@5：E2=0.630930，E3=0.000000，变化=-0.630930
- E3 是否回退：False
  - Gold `262054014`：BGE rank=2，Llama rank=7；UNDERSTANDING CATASTROPHIC FORGETTING IN LANGUAGE MODELS VIA IMPLICIT INFERENCE；Llama=40.0，理由=Studies catastrophic forgetting, not fine-tuning effects on language models

