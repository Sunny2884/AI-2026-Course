# Information Aware Max-Norm Dirichlet Networks for Predictive Uncertainty Estimation

> 证据范围：全文；自动结构化生成失败，以下使用保守证据摘录。

## 基本信息

- 作者：Theodoros Tsiligkaridis
- 年份：2019
- 来源：arxiv

## 研究问题和背景

未能从现有证据可靠结构化，请参见证据索引。

## 核心方法与技术路线

未能从现有证据可靠结构化，请参见证据索引。

## 实验设计及主要结果

未能从现有证据可靠结构化，请参见证据索引。

## 主要贡献

未能从现有证据可靠结构化，请参见证据索引。

## 存在的局限性

证据中未明确说明或提取失败。

## 与用户研究任务的相关性

以任务 Agent 的相关性评分和理由为准：未提供。

## 证据索引

- [E1] Precise estimation of uncertainty in predictions for AI systems is a critical factor in ensuring trust and safety.
- [E2] Conventional neural networks are overconfident in their predictions and provide inaccurate predictive uncertainty.
- [E3] Our method improves upon the mean-square error loss used in [27] because the L2 norm is sensitive to outlier scores while the L∞ norm minimizes the maximum error.
- [E4] Our contributions include the following:
- [E5] The proposed loss does not enforce the hard constraint that all examples yield sharp Dirichlet priors and do not rely on OOD data at training time.
- [E6] The additional level of distributional uncertainty is incorporated to control the information spread over the simplex by learning f(p|x∗, θ) in a robust manner during the training procedure.
- [E7] The loss function Fi is strictly convex and decreases as αc increases (and increases when αc decreases).
- [E8] The loss function Fi is increasing in αj for any j ≠ c as αj grows.
- [E9] The information regularization loss R(α) is increasing in αj for j ≠ c.
- [E10] The total loss to be minimized is: (θ) = [1] _L_ _N_ _N_ _Fi(θ) + λRi(θ)_ (5)
- [E11] The gradual annealing allows the network to learn discriminative features for classification first before introducing the information penalty.
- [E12] IAD offers a drastic improvement over all methods with 63% of the misclassified samples falling within 95% of the max-entropy (log 10 2.3)
