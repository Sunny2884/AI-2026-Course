## Information Aware Max-Norm Dirichlet Networks for Predictive Uncertainty Estimation

Theodoros Tsiligkaridis[∗]


_MIT Lincoln Laboratory_
_Lexington, MA 02421_


**Abstract**

Precise estimation of uncertainty in predictions for AI systems is a critical factor in ensuring
trust and safety. Deep neural networks trained with a conventional method are prone to
over-confident predictions. In contrast to Bayesian neural networks that learn approximate
distributions on weights to infer prediction confidence, we propose a novel method,
Information Aware Dirichlet networks, that learn an explicit Dirichlet prior distribution
on predictive distributions by minimizing a bound on the expected max norm of the
prediction error and penalizing information associated with incorrect outcomes. Properties
of the new cost function are derived to indicate how improved uncertainty estimation
is achieved. Experiments using real datasets show that our technique outperforms, by
a large margin, state-of-the-art neural networks for estimating within-distribution and
out-of-distribution uncertainty, and detecting adversarial examples.


_Keywords:_ Predictive Uncertainty, Neural Networks, Deep Learning, Uncertainty
Quantification, Dirichlet

**1. Introduction**


Deep learning systems have achieved state-of-the-art performance in various domains

[1]. The first successful applications of deep learning include large-scale object recognition [2] and machine translation [3, 4]. While further advances have achieved strong
performance and often surpass human-level ability in computer vision [5, 6, 7], speech
recognition [8, 9], medicine [10], bioinformatics [11], other aspects of deep learning are
less well understood. Conventional neural networks (NNs) are overconfident in their
predictions [12] and provide inaccurate predictive uncertainty [13]. NNs have to be accurate, but also provide an indicator of when an error is likely to be made. Intepretability,
10 robustness, and safety are becoming increasingly important as deep learning is deployed
across various industries including healthcare, autonomous driving and cybersecurity.
Uncertainty modeling in deep learning is a crucial aspect that has been the topic of
various Bayesian neural network (BNN) research studies [14, 15, 16, 17]. BNNs capture

_∗Corresponding author_
_Email address: ttsili@ll.mit.edu (Theodoros Tsiligkaridis)_
1


-----

parameter uncertainty of the network by learning distributions on weights and estimate a
posterior predictive distribution by approximate integration over these parameters. The
non-linearities embedded in deep neural networks make the weight posterior intractable
and several tractable approximations have been proposed and trained using variational
inference [14, 15, 17, 16, 18], the Laplace approximation [19, 20], expectation propagation

[21, 22], and Hamiltonian Monte Carlo [23]. The success of approximate BNN methods
20 depends on how well the approximate weight distributions match their true counterparts,
and their computational complexity is determined by the degree of approximation. Most
BNNs take more effort to implement and are harder to train in comparison to conventional
NNs. Furthermore, approximate integration over the parameter uncertainties increases
the test time due to posterior sampling, and yields an approximate predictive distribution
using stochastic averaging. Thus, it is of interest to develop methods that provide good
uncertainty estimates while reusing the training pipeline and maintaining scalability. To
this end, a simple approach was proposed that combines NN ensembles with adversarial
training to improve predictive uncertainty estimates in a non-Bayesian manner [24], but
is computationally expensive. It is also known that deterministic NNs are brittle to
30 adversarial attacks [25, 26]. Predictive uncertainty can be used to reason about neural network predictions and detect when a network is likely to make an error, identify
anomalous examples, and detect adversarial attacks. Recent works [27, 28] explicitly
use the Dirichlet distribution to model distributions of class compositions and propose
to learn its parameters by training deterministic neural networks. This approach yields
closed-form predictive distributions and outperforms BNNs in uncertainty quantification for out-of-distribution (OOD) and adversarial queries. However, these methods
require OOD data during training which is an unrealistic assumption, and uncertainty
estimation performance can be improved for out-of-distribution and adversarial examples.
Furthermore, uncertainty quantification for within-distribution queries were not studied.
40 In this paper, we propose Information Aware Dirichlet (IAD) networks that deliver
accurate predictive uncertainty by learning distributions on class probability vectors
through minimizing a regularized L∞ norm of the prediction error under a Dirichlet
prior distribution. Our method improves upon the mean-square error loss used in [27]
because the L2 norm is sensitive to outlier scores while the L∞ norm minimizes the cost
of the highest prediction error among the classes which further tends to yield higher
uncertainties for misclassifications because the effect of favoring one class over others is
mitigated. In addition, we improve upon the KL-loss in [28] because the proposed loss
does not enforce the hard constraint that all examples yield sharp Dirichlet priors and do
not rely on OOD data at training time.
50 Our contributions include the following:

    - First, a new training loss is proposed based on minimizing an approximation to the
expected L∞ norm of the prediction error under a Dirichlet prior distribution. A
closed-form approximation to this loss is derived.

    - Second, a regularization loss is proposed to align the concentration parameters to an
information direction that minimizes information captured associated with incorrect
outcomes.

    - Third, an analysis is provided that shows how properties of the new loss function
improve uncertainty estimation.
2


-----

   - Finally, we demonstrate on real datasets where our technique improves upon
60 uncertainty quantification for within-distribution, out-of-distribution and adversarial
examples.

**2. Dirichlet Prior Networks**

Outputs of neural networks for classification tasks are probability vectors over classes.
The basis of our approach is an explicit prior on class probability distributions [28]. Given
dataset D = {(xi, yi)}, the class probability vectors for sample i given by pi are modeled
as random vectors drawn from a Dirichlet distribution [29, 30] f (pi|xi; θ) = f (pi; αi)
conditioned on the input xi and weights θ. Dirichlet prior networks have inputs xi and
outputs concentration parameters αi.
Given the probability simplex as S = {(p1, . . ., pK) : pi ≥ 0, [�]i _[p][i][ = 1][}][, the Dirichlet]_
distribution is a probability density function on vectors p given by
_∈S_


1
_f_ (p; α) =

_B(α)_


_K_
�

_pj[α][j]_ _[−][1]_ (1)
_j=1_


where B(α) = [�]j[K]=1 [Γ(][α][j][)][/][Γ(][α][0][) is the multivariate Beta function. It is characterized by]
70 concentration parameters α = (α1, . . ., αK), here assumed to be larger than unity. [1]
The predictive uncertainty of a classification model trained over this dataset can be
expressed as:

�
_P_ (y = j **x[∗],** ) = _P_ (y = j **x[∗], θ)p(θ** )dθ
_|_ _D_ _|_ _|D_

��
= _P_ (y = j **p)f** (p **x[∗], θ)dp** _p(θ_ )dθ
_|_ _|_ _·_ _|D_

�
= _P_ (y = j **p)f** (p **x[∗],** )dp
_|_ _|_ _D_

The terms above represent data uncertainty, P (y = j|p), distribution uncertainty,
_f_ (p **x[∗], θ), and model uncertainty, p(θ** ). The Bayesian hierarchy implies that model
_|_ _|D_
uncertainty affects distributional uncertainty, which as a result influences the data uncertainty estimates. In our framework, the additional level of distributional uncertainty is
incorporated to control the information spread over the simplex by learning f (p|x[∗], θ)
in a robust manner during the training procedure. This in turn regularizes the density
_f_ (p **x[∗],** ) to produce improved predictive uncertainty estimates.
_|_ _D_
Since the posterior p(θ ) is intractable, approximate variational inference methods
_|D_
may be used in similar spirit to [14, 16] to estimate it. In addition, ensemble approaches
80 are computationally expensive. For clarity in this paper, we assume a point-estimate of
the weight parameters is sufficient given a large training set and proper regularization
control, which yields f (p **x[∗],** ) _f_ (p **x[∗],** **_θ[¯]). This simplifying approximation was also_**
_|_ _D_ _≈_ _|_
made in recent works [27, 28].

1The reason for this constraint is that the Dirichlet distribution becomes inverted for αj < 1
concentrating in the corners of the simplex and along its boundaries.
3


-----

Conventional NNs for classification trained with a cross-entropy loss with a softmax
output layer provide a point estimate of the predictive class probabilities of each example
and do not have a handle on the underlying uncertainty. Cross-entropy training may be
interpreted as maximum likelihood estimation which cannot infer predictive distribution
variance. This is the prevalent setting for training neural networks for classification, which
tends to produce overconfident wrong predictions.
90 Concentration parameters may be interpreted as how likely a class is relative to others.
In the special case of the all-ones α vector, the distribution becomes uniform over the
probability simplex (see Fig. 1(d)). The mean of the proportions is given by ˆpj = αj/α0,
where α0 = [�]j _[α][j][ is the Dirichlet strength.]_

The Dirichlet distribution is conjugate to the multinomial distribution with posterior
parameters updated as αj[′] [=][ α][j][ +][ y][j][ for a multinomial sample][ y][ = (][y][1][, . . ., y][K][). For a]
single sample, yj = I{j=c}, where c is the index of the correct class. A Dirichlet neural
network’s output layer parametrizes the simplex distribution representing the spread of
class assignment probabilities. The softmax classification layer is replaced by a softplus
activation layer that outputs non-negative continuous values, obtaining

**_α = gα(x[∗]; θ[¯]) + 1_**

that parametrize the density f (p **x[∗],** **_θ[¯]) = f_** (p; α). The posterior distribution P (y **x[∗],** **_θ[¯])_**
_|_ _|_
is given by:
_P_ (y = j|x[∗]; θ[¯]) = Ep∼f (p|x∗; ¯θ)[P (y = j|p)] = _α[α]0[j]_

The concentration parameters determine the shape of the Dirichlet distribution on
the probability simplex, as is visualized in Fig. 1 for K = 3. Fig. 1(a) shows a confident
prediction characterized by low entropy, (b) shows a more challenging prediction that
has higher uncertainty, (c) shows a prediction characterized by high data uncertainty
due to class overlap, and (d) shows a flat Dirichlet distribution that arises for an out-ofdistribution example.

Figure 1: Illustration of Dirichlet distribution over categorical class probability distributions
(similar to [28]).

Predictive entropy measures total uncertainty and may be decomposed into epistemic
(or knowledge) uncertainty (arises due to model’s difficulty in understanding inputs) and
aleatoric (or data) uncertainty (arises due to class-overlap and noise) [28], given by:


�
_H(P_ (y|x[∗], **_θ[¯])) = H(Ep∼f_** (·|x∗; ¯θ)[P (y|p)]) = −

_j_


_αj_
log _[α][j]_
_α0_ _α0_


The mutual information between the labels y and the class probability vector p, I(y, p **x[∗];** **_θ[¯]),_**
_|_
captures epistemic uncertainty, and can be calculated by subtracting the expected data
4


-----

uncertainty from the total uncertainty:

_I(y, p_ **x[∗]; θ[¯])**
_|_

= H(Ep∼f (·|x∗; ¯θ)[P (y|p)]) − Ep∼f (·|x∗, ¯θ)[H(P (y|p))]

� _αj_ � �
= − log _[α][j]_ _−_ _ψ(αj + 1) + ψ(α0 + 1)_

_α0_ _α0_

_j_


100 where ψ( ) denotes the digamma function. This metric explicitly captures the spread due

_·_
to distributional uncertainty and is particularly useful for detection of out-of-distribution
and adversarial examples. A variation of it was used in the context of active learning [31].

**3. Learning Framework**

_3.1. Classification Loss_
Available are one-hot encoded labels yi of examples xi with correct class ci. Treating
the Dirichlet distribution fαi (pi) as a prior on the multinomial likelihood function [�]k _[p]ik[y][ik]_ [,]

one can minimize the negative log-marginal likelihood:


��

_p[y]ik[ik]_
_k_


�


log
_−_


�

Epi∼f (·;αi)


or the Bayes risk of the cross-entropy loss:


�


�


�� � �

_[ik]_ = log _αi,ci_

_−_ �

_j_ _[α][ij]_



�

= − ψ(αi,ci ) − _ψ(_ _αij)_

_j_







Epi∼f (·;αi)


�
_−_ _yik log pik_

_k_


It was observed in [27] that these loss functions generate excessively high belief masses
for classes hurting quantification of uncertainty and are less stable than minimizing the
sum of squares of prediction errors instead. This can be attributed to the nature of these
loss functions encouraging the maximization of correct class likelihoods.
Unlike conventional cross-entropy training that only seeks to maximize the correct class
likelihood, we propose a distance-based objective that minimizes the expected prediction
error capturing errors across all classes simultaneously by learning the appropriate Dirichlet
concentration parameters that govern the spread of class probability vectors. We propose
to minimize the Bayes risk of the prediction error in L∞ space, which we approximate by
relaxing the norm to the Lp space and further use Jensen’s inequality as

Epi∼f (·;αi)∥yi − **pi∥∞** _≤_ Epi∼f (·;αi)∥yi − **pi∥p**

� �1/p
_≤_ Epi∼f (·;αi)[∥yi − **pi∥p[p][]]**


1/p




=




�
E[(1 − _pi,ci_ )[p]] + E[p[p]ij[]]

_j≠_ _ci_


=: Fi(θ) (2)


where we made use of the norm inequality ∥ei∥∞ _≤∥ei∥p. The larger p, the tighter the_
110 _Lp norm approximates the max-norm of the prediction error. As the expectation of the_
5


-----

max-norm is difficult to directly optimize, Jensen’s inequality yields a tractable upper
bound that encompasses higher-order moments of the Dirichlet experiment generated
by the NN as opposed to just the bias and variance for the L2 case. In practice, p is
chosen to strike a balance between the correct prediction confidence and uncertainties of
errors/out-of-distribution queries.
Our loss improves upon the mean-square-error loss Epi∼f (·;αi)[∥yi − **pi∥2[2][] proposed in]**

[27] because the L∞ norm minimizes the cost of the highest prediction error among the
classes, while the L2 norm minimizes the sum-of-squares easily affected by outlier scores,
_∥ei∥∞_ _≤∥ei∥p ≤∥ei∥2 for p > 2, and as a result, when errors are made, the uncertainty_
120 is expected to be higher as we mitigate the effect of favoring one class more than others. It
also improves upon the proposed KL-loss in [28] DKL(f (·; αi) ∥ _f_ (·; (β + 1)yi + (1 − **yi)))**
for some arbitrary target parameter β as our loss does not require specifying a target
true class concentration parameter, and instead tries to fit the best Dirichlet prior to
each training example (since one cannot expect all examples to yield highly-concentrated
Dirichlet prior distributions); perhaps more importantly we do not rely on access to OOD
data at training time.
To calculate each term in Fi(θ), we note 1 − _pi,ci has a distribution Beta(αi,0 −_
_αi,ci_ _, αi,ci) due to mirror symmetry, and pij has distribution Beta(αi,j, αi,0 −_ _αi,j)._
Marginals of the Dirichlet distribution are Beta random variables, pj ∼ Beta(αj, α0 − _αj)_
with support on [0, 1]. The q-th moment of the Beta distribution Beta(a, b) is given by

� 1
E[p[q]] = _p[q][ p][a][−][1][(1][ −]_ _[p][)][b][−][1]_ _dp =_ _[B][u][(][a][ +][ q, b][)]_ (3)

0 _Bu(a, b)_ _Bu(a, b)_


where Bu(a, b) = Γ(a)Γ(b)/Γ(a + b) is the univariate Beta function. Using the moment
expression (3):


� _p[1]_


_Fi(θ) =_


�
_Bu(αi,0 −_ _αi,ci + p, αi,ci_ ) + �

_Bu(αi,0 −_ _αi,ci_ _, αi,ci_ ) _j≠_ _ci_


_Bu(αi,j + p, αi,0_ _αi,j)_
_−_

_Bu(αi,j, αi,0 −_ _αi,j)_


1
_p_


� �
� _αk + p_

_k≠_ _c_ �

+

� �

Γ � _αk_ _k≠_ _c_

_k≠_ _c_


Γ(αk + p)

Γ(αk)











Γ


� Γ(α0)
=

Γ(α0 + p)


� _p[1]_











The following theorem shows that the loss function Fi has the correct behavior as the
information flow increases towards the correct class which is consistent when an image
sample of that class is observed in a Bayesian Dirichlet experiment and hyperparameters
130 are incremented (see Section 2).

**Theorem 1. For a given sample xi with correct label c, the loss function Fi is strictly**
_convex and decreases as αc increases (and increases when αc decreases)._

Theorem 1 shows that our objective function encourages the learned distribution of
probability vectors to concentrate towards the correct class, consistent with Dirichlet
sampling experiments. While increasing information flow towards the correct class reduces
the loss, it is also important for the loss to capture elements of incorrect classes. It is
expected that increasing information flow towards incorrect classes increases uncertainty.
6


-----

**Theorem 2. For a given sample xi with correct label c, the loss function Fi is increasing**
_in αj for any j ̸= c as αj grows._

140 Theorem 2 implies that through minimizing the loss function the model avoids assigning
high concentration parameters to incorrect classes as the model cannot explain observations
that are assigned incorrect outcomes. The proofs are included in the Appendix.

_3.2. Information Regularization Loss_
The classification loss can discover interesting patterns in the data to achieve high
classification accuracy. However, the network may learn that certain patterns lead to
strong information flow towards incorrect classes, e.g., a common pattern of one correct
class might contribute to a large αj associated with an incorrect class. While for accuracy
this might not be an issue as long as αc is larger than the incorrect αj, it does affect its
predictive uncertainty. Thus, it is of interest to minimize the contributions of concentration
150 parameters associated with incorrect outcomes.
Given the auxiliary vector ˜αi = (1 − **yi) ⊙** **_αi + yi formed by nulling out the correct_**
class concentration parameter αci, we minimize the following distance function that aligns
the concentration parameter vector ˜α towards unity:

def
_Ri_ = [1]

2 [( ˜][α][i][ −] **[1][)][T][ diag(][J][( ˜][α][i][))( ˜][α][i][ −]** **[1][)]**

�

= [1]2 (αij − 1)[2](ψ[(1)](αij) − _ψ[(1)](˜αi0))_ (4)

_j≠_ _ci_


where ψ[(1)](z) = _dzd_ _[ψ][(][z][) is the polygamma function of order 1, and][ J][(][ ˜][α][) denotes the Fisher]_

information matrix E[∇ log f (p; ˜α)∇ log f (p; ˜α)[T] ] = −E[∇[2] log f (p; ˜α)]. We remark that
(4) is not a quadratic function in αij due to the nonlinearity of the polygamma functions
and the fact that terms are tied together through the constraint ˜αi0 = 1 + [�]j≠ _c_ _[α][ij][. This]_

regularization is related to a local approximation of the R´enyi information divergence

[32, 33] of the Dirichlet distribution f (p; ˜α) from the uniform Dirichlet f (p; 1) given by

_Du[R][(][f]_ [(][p][; ˜][α][)][ ∥] _[f]_ [(][p][;][ 1][))][ ∼][=][ u]

2 [( ˜][α][ −] **[1][)][T][ J][( ˜][α][)( ˜][α][ −]** **[1][)]**

��

= _[u]2_ (αj − 1)[2](ψ[(1)](αj) − _ψ[(1)](˜α0))_

_j≠_ _c_

� �
_−_ _ψ[(1)](˜α0)_ (αi − 1)(αj − 1)

_i≠_ _j,i≠_ _c,j≠_ _c_


in the local regime ∥α˜ − **1∥2[2]** [=][ �]j≠ _c[(][α][j][ −]_ [1)][2][ →] [0. This approximation follows from]

[34] (p. 2472) after using the second-order Taylor’s expansion and substituting the Fisher
information matrix J( ˜α) = diag({ψ[(1)](α˜i)}i[K]=1[)][ −] _[ψ][(1)][(][α][˜][0][)1][K][×][K][. The next theorem]_
shows a desirable monotonicity property of the information regularization loss (4).

**Theorem 3. The information regularization loss R(α) given in (4) is increasing in αj**
_for j_ = c.
_̸_

Theorem 2 and 3 imply that the strength of concentration parameters associated
with misleading outcomes is expected to decrease during training. This preferable
7


-----

behavior of our objective function leads to higher uncertainties for misclassifications as
160 the concentration parameters are all aimed to be minimized instead of allowing one to be
much larger than others.

_3.3. Implementation Details_

The total loss to be minimized is:


(θ) = [1]
_L_

_N_


_N_
�

_Fi(θ) + λRi(θ)_ (5)
_i=1_


where λ is a nonnegative parameter controlling the tradeoff between minimizing the
approximate Bayes risk and the information regularization penalty.
Our method modifies the output layer of neural networks and the training loss,
therefore maintaining computational efficiency and ease of implementation. Once the
network architecture is set and the regularized loss (5) is defined, training is performed
using a gradient-based optimizer using minibatches with λ increasing using an annealing
schedule, e.g., λt = λ min{ _[t][−]T[T][0]_ _, 1} for t > T0 for rate parameter (e.g. T = 60) and λt = 0_

170 for t ≤ _T0. The gradual annealing allows the network to learn discriminative features for_
classification first before introducing the information penalty. Training is stopped once
the test/validation loss does not improve after 20 epochs.
The computational complexity of computing a gradient step is O(Nw) for each epoch
and training example, where Nw are the number of network parameters as it’s based on
the runtime complexity of backpropagation. The total train time complexity assuming a
batch size of B and Ne epochs is O(NeBNw).

**4. Experimental Results**

All experiments are implemented in Tensorflow [35] and the Adam [36] optimizer was
used for training. As recent prior works [27, 28] have shown Dirichlet NNs outperforming
180 BNNs on several benchmark image datasets, we mainly focus on comparing our method
with these Dirichlet NNs trained with different loss functions. Comparisons are made with
the following methods: (a) L2 corresponds to deterministic neural network with softmax
output and weight decay, (b) Dropout is the uncertainty estimation method of [16], (c)
EDL is the evidential approach of [27], (d) RKLPN is the reverse KL divergence-based
prior network method of [28] with no OOD regularization, and (e) IAD is our proposed
technique.

_4.1. Fashion-MNIST Dataset_
The LeNet CNN architecture with 20 and 50 filters of size 5 × 5 is used for the
Fashion-MNIST dataset [37] with 500 hidden units at the dense layer. The train/test set
190 contains 60, 000/10, 000 examples. The results were generated with λ = 0.5, p = 4. Table
1 shows the test accuracy on Fashion-MNIST for these methods; IAD is shown to be
competitive assigning low uncertainty to correct predictions and high uncertainty to errors.
In general, a small accuracy loss is expected as the NN is trained so that data examples
near the decision boundary (likely errors) lie in a high-uncertainty region that might
affect predictions of nearby data; this can be mitigated by adjusting λ or p. However,
8


-----

Table 1: Fashion-MNIST Dataset: Test accuracy (%), median predictive entropy for correct and
misclassified examples for various deep learning methods.


Method Accuracy Median
EntropySuccesses


Median
EntropyErrors


L2 91.4 0.01 0.67
Dropout 91.4 0.17 0.93
EDL 91.6 0.58 1.50
RKLPN 92.5 0.48 1.19
IAD 90.6 0.20 2.30

our results show that accuracy loss is not significant and OOD/adversarial uncertainty
quantification improves upon prior methods while maintaining low uncertainty on correct
predictions.
To measure within-distribution uncertainty, Fig. 2 shows boxplots of predictive
200 distribution entropy for correct and misclassified examples across competing methods.
The overconfidence of conventional L2 NNs is evident since the distribution mass of
correct and wrong predictions is concentrated on lower uncertainties. The Dirichlet-based
methods, EDL and RKLPN, tend to sacrifice correct class confidence for providing higher
uncertainties on misclassified examples. IAD offers a drastic improvement over all methods
with 63% of the misclassified samples falling within 95% of the max-entropy (log 10 2.3),
_≈_
as opposed to 3% and 4% of the misclassified samples of the RKLPN and EDL methods
respectively.

Figure 2: Boxplots of predictive distribution entropy for successes and errors on Fashion-MNIST
dataset.

9


-----

To evaluate out-of-distribution uncertainty quantification, the trained model on
Fashion-MNIST is tested with image data from different datasets. Specifically, IAD
210 is tested on notMNIST [38] which contains only English letters, and OmniGlot [39] which
contains characters from multiple alphabets, serving as out-of-distribution data. The
uncertainty is expected to be high for all such images as they do not fit into any trained
category. Figure 3 shows boxplots of the predictive entropy and mutual information; and
it’s more desirable to have these metrics higher. IAD is much more tightly concentrated
towards higher entropy values; for notMNIST/OmniGlot, an impressive 60%/72% of
images have entropy larger than 95% of the max-entropy, while EDL and PN have 5%/10%
and 9%/14% approximately.

Figure 3: Boxplots of predictive distribution entropy (left) and mutual information (right) on
out-of-distribution data (notMNIST, OmniGlot) when network is trained on Fashion-MNIST
dataset.

Adversarial uncertainty quantification on Fashion-MNIST was also evaluated. Figure
4 shows the adversarial performance when each model is evaluated using adversarial
220 examples generated with the untargeted Fast Gradient Sign method (FGSM) [25] for
different noise values ϵ, i.e., xadv = x + _ϵsgn(∇xF_ (x, y, θ)). We observe that IAD achieves
higher predictive uncertainty on adversarial examples as ϵ increases than other methods
while achieving lower uncertainty for ϵ = 0 due to the higher confidence of correct
predictions. The quantile spread is shown in Fig. 5 for a given noise value. Interestingly,
a large entropy is also assigned to misclassified samples as Fig. 2 shows.
The test accuracy as a function of epochs is shown in Fig. 6 during the training
process. While IAD training takes a longer time to converge, it achieves significantly
higher predictive uncertainty for OOD and adversarial examples.

_4.2. CIFAR-10 Dataset_
230 A VGG-based CNN architecture, consisting of three filter blocks with 64, 128, 256
filters, respectively with filter sizes 3 3, was used for the CIFAR-10 dataset [40] with
_×_
256 hidden units at the dense layer. The train/test set is made up of 60, 000/10, 000
examples. Regularization parameter λ = 0.3 was adopted with p = 4. Data augmentation,
dropout and batch-normalization was used for all methods to mitigate overfitting. Table 2

10


-----

Figure 4: Test accuracy (left), predictive entropy (middle) and mutual information (right) for
FGSM adversarial examples as a function of adversarial noise ϵ on Fashion-MNIST dataset. The
metrics are averaged over the test set here.

Figure 5: Boxplots of predictive distribution entropy (left) and mutual information (right) for
clean examples (ϵ = 0) and untargeted FGSM perturbations (ϵ = 0.9) when network is trained
on Fashion-MNIST dataset.

shows the test accuracy on CIFAR-10 for these methods; IAD is shown to be competitive
assigning low uncertainty to correct predictions and high uncertainty to errors.
Within-distribution uncertainty quantification is evaluated in Fig. 7 which shows
boxplots of predictive distribution entropy for correct and misclassified examples. Similar
to the previous set of results, conventional L2 NNs yield overconfident predictions and
240 EDL and RKLPN sacrifice correct class confidence for providing higher uncertainties
on misclassified examples. IAD offers an improvement over all methods as the tail of
the distribution of predictive entropies associated with misclassified examples is more
heavily concentrated on higher values, while maintaining an improved correct prediction
confidence over other Dirichlet neural networks.
For out-of-distribution testing, IAD is tested on SUN [41] which contains various
environmental scene and places images, and SVHN [42] which contains street-view house
numbers. High uncertainty is expected for all such images as they do not fit into any
trained category. Figure 8 shows the spread of predictive entropy and mutual information
using boxplots. IAD improves upon competing methods as it concentrates more towards
250 higher uncertainty metrics.
The adversarial performance for CIFAR-10 is shown in Fig. 9 under FGSM adver11


-----

Figure 6: Test accuracy as a function of epochs for learning rate 1e − 3 for networks trained on
Fashion-MNIST dataset.

sarial attacks as a function of noise ϵ. It is observed that IAD starts at low predictive
entropy/mutual information and quickly increases its uncertainty as more adversarial
noise is added. The spread of the predictive entropy and mutual information distributions
are shown in Fig. 10. We note IAD offers a significant improvement over other methods
in the mutual information metric specifically.

**5. Related Work**

The authors in [27] propose a mean-square error loss, Epi∼f (·;αi)[∥yi − **pi∥2[2][] =]**
�
_k[(][y][ik][ −]_ [E][[][p][ik][])][2][ +][ Var][(][p][ik][), and provide a limited analysis by showing the squared-bias]
260 decreasing in the true class concentration parameter, αi,ci, and it decreases when the
largest incorrect concentration parameter, αij, j ̸= ci, decays. However, these properties
were not shown for the aggregate loss function or the regularizer, and the behavior of the
loss is not studied in terms of all concentration parameters.
The work [28] proposed the KL loss given by DKL(f (·; αi) ∥ _f_ (·; (β + 1)yi + (1 − **yi)))**
for some arbitrary target parameter β ≫ 1. The authors do not provide an analysis
that related the Dirichlet concentration parameters with their loss, and further require
OOD data for learning what is anomalous using an auxiliary loss biasing the predictive
uncertainty of the trained model which is a questionable assumption for most applications.
In contrast to these works, we provide theoretical properties of our proposed aggregate
270 loss function. We analytically show the proposed loss is decreasing as the true class
concentration parameter grows, and increasing as incorrect concentration parameters
grow, which yields insights into how Dirichlet distributions are shaped on the simplex,
while not relying on access to OOD data during training.
Our proposed loss function aims to approximate the maximum prediction error
Epi∼f (·;αi)[maxk |yik − _pik|] using an Lp norm relaxation (2). Our max-norm objective_
12


-----

Table 2: CIFAR-10 Dataset: Test accuracy (%), median predictive entropy for correct and
misclassified examples for various deep learning methods.


Method Accuracy Median
EntropySuccesses


Median
EntropyErrors


L2 85.2 0.02 0.84
Dropout 86.7 0.14 1.10
EDL 87.8 0.55 1.26
RKLPN 85.1 0.41 1.16
IAD 85.6 0.29 1.51

Figure 7: Boxplots of predictive distribution entropy for successes and errors on CIFAR-10 dataset.

minimizes the cost of the highest prediction error among the classes, while the L2
norm minimizes the aggregate sum-of-squares, which is more prone to being affected by
outlier scores, e.g. ∥ei∥∞ _≤∥ei∥p ≤∥ei∥2 for p > 2. Experiments in Section 4 show_
improvements in predictive uncertainty estimation for failure cases associated with within280 distribution queries, and anomalous queries including out-of-distribution and adversarial
examples.

**6. Conclusion**

In this work, we presented a new method for training Dirichlet neural networks that
are aware of the uncertainty associated with predictions. Our training objective fits
predictive distributions to data using a classification loss that minimizes an approximation
to the maximum expected prediction error measured in, and an information regularization
loss that penalizes information flow towards incorrect classes. We derived closed-form
13


-----

Figure 8: Boxplots of predictive distribution entropy (left) and mutual information (right) on
out-of-distribution data (SUN, SVHN) when network is trained on CIFAR-10 dataset.

Figure 9: Test accuracy (left), predictive entropy (middle) and mutual information (right) for
FGSM adversarial examples as a function of adversarial noise ϵ on CIFAR-10 dataset.

expressions for our training loss and desirable properties on how improved uncertainty
estimation is achieved. Experimental results were shown on image classification tasks,
290 highlighting improvements in predictive uncertainty estimation for within-distribution,
out-of-distribution and adversarial queries in comparison to conventional neural networks
with weight decay, Bayesian neural networks, and other recent Dirichlet networks trained
with different loss functions.
Future work directions include evaluating predictive uncertainty of our proposed network to detect stronger adversarial attacks (e.g. iterative FGSM), optimizing the network
for adversarial robustness with the information-aware penalty (e.g., using adversarial
training), and considering extensions to more flexible prior distributions on the simplex
(e.g. Dirichlet mixtures).

**Appendix**

300 We make use of the following lemmas in the proofs.

**Lemma 1. Consider the digamma function ψ. Assuming x1 > x2 > 1 and p > 0, the**
_following inequality strictly holds:_

0 < ψ(x1 + p) − _ψ(x2 + p) < ψ(x1) −_ _ψ(x2)_
14


-----

Figure 10: Boxplots of predictive distribution entropy (left) and mutual information (right) for
clean examples (ϵ = 0) and untargeted FGSM perturbations (ϵ = 0.04) when network is trained
on CIFAR-10 dataset.

_Furthermore, we have limx→∞_ _ψ(x + p) −_ _ψ(x) = 0._

_Proof. Since x1 > x2 > 1, we can write x1 = s1 + 1 and x2 = s2 + 1 for some s1 > s2._
Upon substitution of the Gauss integral representation ψ(z + 1) = −γ + �01 � 11−−tt[z] � _dt_

(here γ is the Euler-Mascheroni constant), we have:


� 1
_ψ(x1) −_ _ψ(x2) =_

0


� _ts2 −_ _ts1_

1 _t_
_−_


�
_dt_


which is strictly positive since the integrand is positive for t (0, 1). Using the integral
_∈_
representation again, the inequality ψ(x1 + p) − _ψ(x2 + p) < ψ(x1) −_ _ψ(x2) is equivalent_
to:
� 1 � (1 _tp)(ts2_ _ts1_ ) �

_−_ _−_

_> 0_

0 1 − _t_

which holds since the integrand is positive due to t[p] _< 1 an t[s][1]_ _< t[s][2]. The limit of_
_ψ(x + p) −_ _ψ(x) follows from the asymptotic expansion ψ(x) = log(x) −_ 21x [+][ O] � _x1[2]_ �,

which yields ψ(x + p) − _ψ(x) ∼_ log(1 + p/x) − 2(x1+p) [+][ 1]2x

_[→]_ [0 as][ x][ →∞][. This concludes]
the proof.

**Lemma 2. Consider the polygamma function of order 1 ψ[(1)](z) =** _dzd_ _[ψ][(][z][)][. Assuming]_

_x1 > x2 > 1 and p > 0, the following inequality strictly holds:_

_ψ[(1)](x1) −_ _ψ[(1)](x2) < ψ[(1)](x1 + p) −_ _ψ[(1)](x2 + p) < 0_


_Proof. Proceeding similarly as in the Proof of Lemma 1, we write x1 = s1 + 1 and_
_x2 = s2_ +1 for some s1 > s2. Upon substitution of the integral representation ψ[(1)](z+1) =
�01 � 1t−[z] _t_ [ln] � 1t �[�] _dt, we have:_


� 1
_ψ[(1)](x1) −_ _ψ[(1)](x2) =_

0

15


� _ts1 −_ _ts2_ � 1

ln
1 _t_ _t_
_−_


��
_dt_


-----

which is strictly negative since the integrand is negative for t (0, 1). Using the integral
_∈_
representation again, the inequality ψ[(1)](x1) − _ψ[(1)](x2) < ψ[(1)](x1 + p) −_ _ψ[(1)](x2 + p) is_
equivalent to:
� 1 � (1 _tp)(ts1_ _ts2_ ) � 1 ��

_−_ _−_

ln _< 0_

0 1 − _t_ _t_

which holds true since ln(1/t) > 0 for t (0, 1). This concludes the proof.
_∈_

_Proof of Theorem 1_
_Proof. Taking the logarithm of Fi, we have:_




_k≠_ _c_ _[α][k][ +][ p][)]_ + �
 [Γ(][�]

Γ([�]k≠ _c_ _[α][k][)]_ _j≠_ _c_


Γ(αj + p)

Γ(αj)


� Γ(α0)

log Fi = [1]

_p_ [log] Γ(α0 + p)


�
+ [1]

_p_ [log]







where the second term is independent of αc. Letting the first term be denoted as
_g(αc) :=_ _p[1]_ [log] � Γ(Γ(αα0+0)p) �, it suffices to show f (αc) := exp(g(αc)) is strictly convex and

decreasing in αc. Differentiating g(αc) twice we obtain:

_g[′](αc) = [1]_

_p_ [(][ψ][(][α][0][)][ −] _[ψ][(][α][0][ +][ p][))]_


_g[′′](αc) = [1]_

_p_


� �
_ψ[(1)](α0) −_ _ψ[(1)](α0 + p)_


Lemmas 1 and 2 then yield that g[′](αc) < 0 and g[′′](αc) > 0 respectively. Differentiating
_f_ (αc) twice, we have:

_f_ _[′](αc) = e[g][(][α][c][)]g[′](αc)_

_f_ _[′′](αc) = e[g][(][α][c][)][ �]g[′′](αc) + (g[′](αc))[2][�]_

Using the inequalities above and the positivity of e[g][(][α][c][)], it follows that f _[′](αc) < 0 and_
_f_ _[′′](αc) > 0. Thus, f_ (αc) is a strictly convex decreasing function in αc. This concludes
310 the proof.

_Proof of Theorem 2_
_Proof. Consider a concentration parameter αj corresponding to an incorrect class, i.e.,_
_j_ = c. Define the ratio of Gamma functions as:
_̸_

def
_µ(α)_ = [Γ(][α][ +][ p][)]

Γ(α)

This function is positive, increasing and convex with derivative given by:


_µ[′](α) =_ + [Γ][′][(][α][ +][ p][)]
_−_ [Γ(][α][ +][ p][)Γ][′][(][α][)]

Γ(α)[2] Γ(α)

= + [Γ(][α][ +][ p][)][ψ][(][α][ +][ p][)]
_−_ [Γ(][α][ +][ p][)][ψ][(][α][)]

Γ(α) Γ(α)

= µ(α) (ψ(α + p) _ψ(α))_
_−_

= µ(α)ν(α) (6)

16


-----

where we used the relation Γ[′](z) = Γ(z)ψ(z) and defined

def
_ν(α)_ = ψ(α + p) _ψ(α)._
_−_

From Lemma 1, it follows that ν(α) > 0 which implies µ(α) is increasing.
Since (·)[1][/p] is a continuous increasing function, it suffices to show the objective G = Fi[p]

� � � �

is increasing, given by G(αj) = _µ_ _l�≠_ _c_ _αl_ + _l[�]≠_ _c_ _µ(αl)_ _/µ(α0). The derivative is then_

calculated as:


�


+ _µ(αl)_

_l[�]≠_ _c_


�


�


_µ[′](α0) ·_


_µ_


�
� _αl_

_l≠_ _c_


_G[′](αj) =_


� �
_µ[′]_ � _αl_ + µ[′](αj)

_l≠_ _c_

_−_
_µ(α0)_


The condition G[′](αj) > 0 is equivalent to:

� �
_µ[′]_ � _αl_ + µ[′](αj)

_l≠_ _c_

_>_
_µ[′](α0)_


_µ_


_µ(α0)_

� �
� _αl_ + _µ(αl)_

_l≠_ _c_ _l[�]≠_ _c_

=
_G_
_µ(α0)_


Upon substituting the expression (6), this condition becomes:




_ν_





[�] _αl_

_l≠_ _c_




 + µ(αj)ν(αj) >




_µ_





[�] _αl_

_l≠_ _c_




 _ν(α0)_ (7)




�
 + _µ(αl)_

_l≠_ _c_


_µ_




[�] _αl_

_l≠_ _c_


�


From Lemma 1, it follows that ν


�
� _αl_

_l≠_ _c_



_> ν(α0) and ν(αj) > ν(α0). In addition, the_


�


�


functions µ


�
� _αl_

_l≠_ _c_


_ν_


�
� _αl_

_l≠_ _c_


and µ(αj)ν(αj) are both increasing as αj grows. Using


� �

these results and the fact that � _µ(αl)_ _ν(α0) →_ 0 as αj grows (due to Lemma 1), it

_l≠_ _c,j_

follows that the inequality (7) holds true for large αj. Thus, we conclude that the loss
function is increasing as αj gets large. The proof is complete.

An illustration of Theorem 2 is shown in Fig. 11 below. An approximate loss function
is also shown due to limα→∞ Γ(Γ(αα+)αp[p])[ = 1, from which we obtain the approximation]
320 _µ(α)_ _α[p]. This approximation to the loss behaves similarly. Despite the initial dip, the_
_∼_
loss is increasing as αj increases. We remark that the loss is neither convex nor concave
in αj.

17


-----

Figure 11: Illustrative example for Theorem 2. Here, the loss function Fi is plotted as a function of αj,
_j ̸= c. Parameters p = 2 and a random α vector were used for K = 10 classes with αc small relative to_
other concentration parameters. As Theorem 2 shows, the loss is increasing for large αj .

_Proof of Theorem 3_
_Proof. Consider R(αk) as a function of αk for some k ̸= c. Then, it may be decomposed_
as R(αk) = Rk(αk) + R≠ _k(αk) where_

_Rk(αk) = [1]_

2 [(][α][k][ −] [1)][2][(][ψ][(1)][(][α][k][)][ −] _[ψ][(1)][(˜][α][0][))]_

�

_R≠_ _k(αk) = [1]2_ (αj − 1)[2](ψ[(1)](αj) − _ψ[(1)](˜α0))_

_j≠_ _c,j≠_ _k_


The first term is an increasing function since q(α) = (α − 1)[2](ψ[(1)](α) − _ψ[(1)](α + z)) is_
increasing for any z > 1. The second term is also increasing since


_∂R≠_ _k(αk)_

=

_[−][ψ][(2)][(˜][α][0][)]_
_∂αk_ 2


�

(αj − 1)[2] _≥_ 0
_j≠_ _c,j≠_ _k_


which follows from the integral representation ψ[(2)](x) = − �0∞ _t1[2]−ee[−][−][tx][t][ dt][ ≤]_ [0.]

**Acknowledgements**

DISTRIBUTION STATEMENT A. Approved for public release. Distribution is
unlimited. This material is based upon work supported by the Under Secretary of Defense
18


-----

for Research and Engineering under Air Force Contract No. FA8702-15-D-0001. Any
opinions, findings, conclusions or recommendations expressed in this material are those of
330 the author(s) and do not necessarily reflect the views of the Under Secretary of Defense
for Research and Engineering.

**References**

[1] Y. LeCun, Y. Bengio, G. Hinton, Deep Learning, Nature 521 (7533) (2015) 436–444.

[2] A. Krizhevsky, I. Sutskever, G. E. Hinton, ImageNet classification with deep convolutional neural
networks, in: Advances in Neural Information Processing Systems (NIPS), 2012.

[3] I. Sutskever, O. Vinyals, Q. V. Le, Sequence to sequence learning with neural networks, in: Advances
in Neural Information Processing Systems, 2014.

[4] Y. Wu, et al., Google‘s neural machine translation system: Bridging the gap between human and
machine translation, Tech. rep., arXiv:1609.08144 (2016).
340 [5] R. Geirhos, C. R. M. Temme, J. Rauber, M. Bethge, F. A. Wichmann, Generalization in humans
and deep neural networks, in: Advances in Neural Information Processing Systems, 2018.

[6] K. He, X. Zhang, S. Ren, J. Sun, Delving Deep into Rectifiers: Surpassing Human-level Performance
on ImageNet classification, in: IEEE International Conference on Computer Vision (ICCV), 2015.

[7] D. C. Ciresan, U. Meier, J. Masci, J. Schmidhuber, Multi-column deep neural network for traffic
sign classification, Neural Networks 32 (2012) 333–338.

[8] W. Xiong, J. Droppo, X. Huang, F. Seide, M. L. Seltzer, A. Stolcke, D. Yu, G. Zweig, Toward
Human Parity in Conversational Speech Recognition, IEEE Transactions on Audio, Speech, and
Language Processing 25 (12) (2017) 2410–2423.

[9] G. Hinton, L. Deng, et al., Deep neural networks for acoustic modeling in speech recognition: The
350 shared views of four research groups, IEEE Signal Processing Magazine 29 (6) (2012) 82–97.

[10] D. Wang, A. Khosla, R. Gargeya, H. Irshad, A. H. Beck, Deep Learning for Identifying Metastatic
Breast Cancer, Tech. rep., arXiv:1606.05718 (June 2016).

[11] B. Alipanahi, A. Delong, M. T. Weirauch, B. J. Frey, Predicting the sequence specificities of DNA-and
RNA-binding proteins by deep learning, Nature biotechnology 33 (8) (2015) 831–838.

[12] C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger, On Calibration of Modern Neural Networks, in:
International Conference on Machine Learning, 2017.

[13] C. Louizos, M. Welling, Multiplicative Normalizing Flows for Variational Bayesian Neural Networks,
in: International Conference on Machine Learning (ICML), 2017.

[14] C. Blundell, J. Cornebise, K. Kavukcuoglu, D. Wierstra, Weight Uncertainty in Neural Networks, in:
360 International Conference on Machine Learning (ICML), 2015.

[15] D. P. Kingma, T. Salimans, M. Welling, Variational dropout and the local reparameterization trick,
in: Advances in Neural Information Processing (NIPS), 2015.

[16] Y. Gal, Z. Ghahramani, Dropout as a Bayesian Approximation: Representing Model Uncertainty in
Deep Learning, in: International Conference on Machine Learning (ICML), 2016.

[17] D. Molchanov, A. Ashukha, D. Vetrov, Variational dropout sparsifies deep neural networks, in:
International Conference on Machine Learning (ICML), 2017.

[18] Y. Li, Y. Gal, Dropout inference in Bayesian neural networks with alpha-divergences, in: International
Conference on Machine Learning, 2017.

[19] D. J. MacKay, A practical Bayesian framework for backpropagation networks, Neural Computation
370 4 (3) (1992) 448–472.

[20] H. Ritter, A. Botev, D. Barber, A Scalable Laplace Approximation for Neural Networks, in:
International Conference on Learning Representations, 2018.

[21] J. M. Hernandez-Lobato, R. P. Adams, Probabilistic backpropagation for scalable learning of bayesian
neural networks, in: International Conference on Machine Learning, 2015.

[22] S. Sun, C. Chen, L. Carin, Learning Structured Weight Uncertainty in Bayesian Neural Networks,
in: International Conference on Artificial Intelligence and Statistics (AISTATS), 2017.

[23] T. Chen, E. Fox, C. Guestrin, Stochastic Gradient Hamiltonian Monte Carlo, in: International
Conference on Machine Learning, 2014.

[24] B. Lakshminarayanan, A. Pritzel, C. Blundell, Simple and Scalable Predictive Uncertainty Estimation
380 using Deep Ensembles, in: Advances in Neural Information Processing Systems, 2017.

[25] I. J. Goodfellow, J. Shlens, C. Szegedy, Explaining and Harnessing Adversarial Examples, in:
International Conference for Learning Representations, 2014.
19


-----

[26] A. Kurakin, I. J. Goodfellow, S. Bengio, Adversarial Machine Learning at Scale, in: International
Conference for Learning Representations, 2017.

[27] M. Sensoy, L. Kaplan, M. Kandemir, Evidential Deep Learning to Quantify Classification Uncertainty,
in: Advances in Neural Information Processing Systems (NIPS) 31, 2018.

[28] A. Malinin, M. Gales, Reverse KL-Divergence Training of Prior Networks: Improved Uncertainty
and Adversarial Robustness, in: Conference on Neural Information Processing Systems (NeurIPS),
2019.
390 [29] J. G. Mauldon, A generalization of the Beta-distributions, Annals of Mathematical Statistics 30
(1959) 502–520.

[30] J. E. Mosimann, On the compound multinomial distribution, the multivariate beta-distribution,
and correlations among proportions, Biometrika 49 (1962) 65–82.

[31] N. Houlsby, F. Huszar, Z. Ghahramani, M. Lengyel, Bayesian Active Learning for Classification and
Preference Learning, Tech. rep., arXiv:1112.5745 (2011).

[32] A. R´enyi, On measures of entropy and information, in: Fourth Berkeley Symposium on Mathematical
Statistics and Probability, Volume 1: Contributions to the Theory of Statistics, 1961, pp. 547–561.

[33] T. V. Erven, P. Harremos, R´enyi divergence and Kullback-Leibler divergence, IEEE Transactions on
Information Theory 60 (7) (2014) 3797–3820.
400 [34] D. Haussler, M. Opper, Mutual Information, Metric Entropy and Cumulative Relative Entropy Risk,
The Annals of Statistics 25 (6) (1997) 2451–2492.

[35] M. Abadi, P. Barham, J. Chen, Z. Chen, A. Davis, J. Dean, M. Devin, S. Ghemawat, G. Irving,
M. Isard, M. Kudlur, J. Levenberg, R. Monga, S. Moore, D. G. Murray, B. Steiner, P. Tucker,
[V. Vasudevan, P. Warden, M. Wicke, Y. Yu, X. Zheng, Tensorflow: A system for large-scale](http://dl.acm.org/citation.cfm?id=3026877.3026899)
[machine learning, in: Proceedings of the 12th USENIX Conference on Operating Systems Design](http://dl.acm.org/citation.cfm?id=3026877.3026899)
and Implementation, OSDI’16, USENIX Association, Berkeley, CA, USA, 2016, pp. 265–283.
[URL http://dl.acm.org/citation.cfm?id=3026877.3026899](http://dl.acm.org/citation.cfm?id=3026877.3026899)

[36] D. P. Kingma, J. Ba, Adam: A Method for Stochastic Optimization, in: International Conference
for Learning Representations, 2015.
410 [37] H. Xiao, K. Rasul, R. Vollgraf, Fashion-mnist: a novel image dataset for benchmarking machine
[learning algorithms (2017). arXiv:cs.LG/1708.07747.](http://arxiv.org/abs/cs.LG/1708.07747)

[[38] Y. Bulatov, notMNIST dataset (2011).](http://yaroslavvb.com/upload/notMNIST/)
[URL http://yaroslavvb.com/upload/notMNIST/](http://yaroslavvb.com/upload/notMNIST/)

[[39] B. Lake, R. Salakhutdinov, J. B. Tenenbaum, OmniGlot dataset (2015).](https://github.com/brendenlake/omniglot)
[URL https://github.com/brendenlake/omniglot](https://github.com/brendenlake/omniglot)

[[40] A. Krizhevsky, The CIFAR-10 Dataset.](https://www.cs.toronto.edu/~kriz/cifar.html)
[URL https://www.cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)

[[41] J. Xiao, J. Hayes, K. Ehinger, A. Oliva, A. Torralba, SUN Database: Large-scale scene recognition](https://groups.csail.mit.edu/vision/SUN/)
[from Abbey to Zoo (2012).](https://groups.csail.mit.edu/vision/SUN/)
420 [URL https://groups.csail.mit.edu/vision/SUN/](https://groups.csail.mit.edu/vision/SUN/)

[[42] Y. Netzer, T. Wang, A. Coates, A. Bissacco, B. Wu, A. Y. Ng, Reading Digits in Natural Images](http://ufldl.stanford.edu/housenumbers/)
[with Unsupervised Feature Learning (2011).](http://ufldl.stanford.edu/housenumbers/)
[URL http://ufldl.stanford.edu/housenumbers/](http://ufldl.stanford.edu/housenumbers/)

20


-----

