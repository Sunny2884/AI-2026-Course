**基本信息**
================

* 作者：Theodoros Tsiligkaridis
* 年份：2019
* 来源：arxiv
* URL：http://arxiv.org/abs/1910.04819v4
* PDF URL：https://arxiv.org/pdf/1910.04819v4

**研究问题和背景**
================

* Precise estimation of uncertainty in predictions for AI systems is a critical factor in ensuring trust and safety.
* Conventional neural networks are overconfident in their predictions and provide inaccurate predictive uncertainty.

**核心方法与技术路线**
================

* Information Aware Max-Norm Dirichlet Networks (IAD) for predictive uncertainty estimation
* Learning an explicit Dirichlet prior distribution on predictive distributions
* Closed-form approximation to the loss function

**实验设计及主要结果**
================

* Outperforms state-of-the-art neural networks for estimating within-distribution and out-of-distribution uncertainty, and detecting adversarial examples
* Improved uncertainty quantification for within-distribution, out-of-distribution, and adversarial examples
* Competitive results on Fashion-MNIST dataset, outperforming other methods in uncertainty estimation

**主要贡献**
================

* Proposes a novel method for estimating predictive uncertainty
* Improves upon existing methods
* Encourages the learned distribution of probability vectors to concentrate towards the correct class, and avoids assigning high concentration parameters to incorrect classes

**存在的局限性**
================

* Not stated in this paper

**与用户研究任务的相关性**
================

* Uncertainty modeling in deep learning is crucial for ensuring trust and safety in AI systems
* The proposed method can be used for uncertainty estimation in various applications

**证据索引**
================

* [E1] Precise estimation of uncertainty in predictions for AI systems is a critical factor in ensuring trust and safety.
* [E2] Conventional neural networks are overconfident in their predictions and provide inaccurate predictive uncertainty.
* [E3] Our method improves upon the mean-square error loss used in [27] because the L2 norm is sensitive to outlier scores while the L∞ norm minimizes the maximum error.
* [E4] Our contributions include the following:
* [E5] The proposed loss does not enforce the hard constraint that all examples yield sharp Dirichlet priors and do not rely on OOD data at training time.
* [E6] The additional level of distributional uncertainty is incorporated to control the information spread over the simplex by learning f(p|x∗, θ) in a robust manner during the training procedure.
* [E7] The loss function Fi is strictly convex and decreases as αc increases (and increases when αc decreases).
* [E8] The loss function Fi is increasing in αj for any j ≠ c as αj grows.
* [E9] The information regularization loss R(α) is increasing in αj for j ≠ c.
* [E10] The total loss to be minimized is: (θ) = [1] _L_ _N_ _N_ _Fi(θ) + λRi(θ)_ (5)
* [E11] The gradual annealing allows the network to learn discriminative features for classification first before introducing the information penalty.
* [E12] IAD achieves higher predictive uncertainty on out-of-distribution and adversarial examples, and improves upon competing methods.
* [E13] IAD offers an improvement over all methods as the tail of the distribution of predictive entropies associated with misclassified examples is more heavily concentrated on higher values, while maintaining an improved correct prediction confidence over other Dirichlet neural networks.
* [E14] IAD starts at low predictive entropy/mutual information and quickly increases its uncertainty as more adversarial noise is added.
* [E15] Our proposed loss function aims to approximate the maximum prediction error Epi∼f (·;αi)[maxk |yik − _pik|] using an Lp norm relaxation (2).
* [E16] Our max-norm objective minimizes the cost of the highest prediction error among the classes, while the L2 norm minimizes the aggregate sum-of-squares, which is more prone to being affected by outlier scores.
* [E17] Experiments in Section 4 show improvements in predictive uncertainty estimation for failure cases associated with within distribution queries, and anomalous queries including out-of-distribution and adversarial examples.
* [E18] This material is based upon work supported by the Under Secretary of Defense
* [E19] Any opinions, findings, conclusions or recommendations expressed in this material are those of the author(s) and do not necessarily reflect the views of the Under Secretary of Defense for Research and Engineering.
* [E20] Deep Learning, Nature 521 (7533) (2015) 436–444.
* [E21] Uncertainty and Adversarial Robustness, in: Conference on Neural Information Processing Systems (NeurIPS), 2019.
* [E22] On measures of entropy and information, in: Fourth Berkeley Symposium on Mathematical Statistics and Probability, Volume 1: Contributions to the Theory of Statistics, 1961, pp. 547–561.
* [E23] Tensorflow: A system for large-scale machine learning, in: Proceedings of the 12th USENIX Conference on Operating Systems Design and Implementation, OSDI’16, USENIX Association, Berkeley, CA, USA, 2016, pp. 265–283.
