# Chapter 12: From Preferences to Rewards and KL Regularization

![Figure 12.1: Where we are in this book](../../examples/figures/map-12-en.svg)

**Figure 12.1** Where we are in this book.

In Chapter 11, a verifier supplied the reward. For many language tasks, what we can collect is instead a comparison between two responses. This chapter shows how to turn such comparisons into a trainable reward model, why a reference policy is needed when optimizing that reward, what the optimal response distribution is under KL regularization, and how this result is carried over to token-by-token decisions. Sections 12.9 to 12.11 then ask where a single learned score falls short: we have more than one requirement, the reward model makes mistakes, and people disagree about what they want. Readers should be familiar with the policy representation in Chapter 11 and the value functions and Bellman equations in Chapters 2–3 of the original book.

On a first reading, Sections 12.1 to 12.8 are enough; Sections 12.9 to 12.11 can wait and are not needed for the later chapters.

## 12.1 Why do we need another evaluation criterion?

Chapter 11 expressed a response probability as

```math
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\qquad s_t=(x,a_{\lt t}).
```

In supervised fine-tuning, a target response is supplied and its probability is increased. A task often provides a different kind of information as well: both responses are correct, but one is preferred. For example, both `3+4 =7 EOS` and `4+3 =7 EOS` answer correctly, but a user who wants the expression to follow the story, with the 3 pens Ming had before the 4 he bought, will prefer the first. Such a comparison says only which response is better. It does not specify a unique correct token at every position.

We retain the three responses but introduce a new reward.

| Response | Token sequence | Correct answer | Preference reward in this chapter |
|---|---|---:|---:|
| $`y_A`$ | `3+4 =7 EOS` | 1 | 2 |
| $`y_B`$ | `4+3 =7 EOS` | 1 | 1 |
| $`y_C`$ | `3+4 EOS` | 0 | 0 |

The final column defines the teaching reward $`R=(2,1,0)`$, replacing the right-or-wrong reward $`(1,1,0)`$ from Chapter 11. This change lets us distinguish answering correctly from answering correctly in the way people prefer. The numerical results in Sections 12.2 to 12.6 are all computed on these three responses; later sections use other rewards or responses.

The rest of the chapter is organized around two questions.

1. Can response comparisons be used to learn a scalar function $`r_\psi(x,y)`$ that describes preferences?
2. Once that function is learned, should the policy increase the probabilities of high-scoring responses without restriction?

The first question leads to reward modeling (Sections 12.2 and 12.3). The second leads to KL regularization (Sections 12.4 to 12.6). Section 12.7 considers what changes when the comparisons come from AI, and Section 12.8 combines reward modeling and regularized rewards into one algorithm. The main line of the chapter ends there.

Sections 12.9 to 12.11 extend the main line. Up to then, one learned score stands for everything we want. These three sections examine where this goes wrong: we have more than one requirement, or the reward leaves one out; the reward model itself gives a wrong score; different people want different things. The main tool is still the optimal-policy formula of Section 12.4: we substitute a different reward and see how the probabilities change.

An RLHF pipeline connects reward modeling and KL regularization to policy optimization; InstructGPT provides a documented example [1]. Learning a reward from comparisons and then using it to train a policy has earlier origins: Christiano et al. learned rewards from comparisons of behavior segments, and Stiennon et al. applied the comparison–reward–policy sequence to language summarization [3,14].

## 12.2 The Bradley–Terry preference model

### 12.2.1 From a score difference to a comparison probability

A comparison tells us only which response is better, whereas we want to learn a score. Let $`y_1`$ and $`y_2`$ be responses to the same input $`x`$. A common model assumes that the log odds of preferring $`y_1`$ equal the difference between the response scores:

```math
\log\frac{P(y_1\succ y_2\mid x)}{1-P(y_1\succ y_2\mid x)}
=r_\psi(x,y_1)-r_\psi(x,y_2).
\qquad\text{(12.1)}
```

Here $`y_1\succ y_2`$ means that the annotator prefers $`y_1`$. Write the probability as $`p`$ and the score difference as $`d`$. Then

```math
\frac{p}{1-p}=e^d,\qquad
p=\frac{e^d}{1+e^d}=\sigma(d),
```

where $`\sigma(d)=1/(1+e^{-d})`$. Hence

```math
P_\psi(y_1\succ y_2\mid x)
=\sigma\big(r_\psi(x,y_1)-r_\psi(x,y_2)\big).
\qquad\text{(12.2)}
```

This is the Bradley–Terry model applied to response comparisons [6]. In its classical positive-strength parameterization, assigning strength $`w_i=e^{r_i}`$ gives $`P(i\succ j)=w_i/(w_i+w_j)`$, which is the same formula.

Equation (12.2) is a statistical assumption about human preference. It allows different annotators to disagree and repeated comparisons to produce different outcomes. For scores $`(2,1,0)`$,

```math
P(y_A\succ y_B)=\sigma(1)\approx0.7311,\qquad
P(y_A\succ y_C)=\sigma(2)\approx0.8808.
```

A higher-scoring response need not win every comparison. A larger score difference makes its modeled probability of winning closer to 1.

### 12.2.2 From maximum likelihood to a training loss

With a comparison probability in hand, we can learn the scores by maximum likelihood. Represent a comparison as $`(x,y_w,y_l)`$, where $`y_w`$ is the preferred response and $`y_l`$ is the dispreferred response. Under independent observations, the likelihood is the product of their comparison probabilities. Taking the negative logarithm and dividing by the number of observations gives

```math
L_{\mathrm{RM}}(\psi)
=-\frac1N\sum_{i=1}^{N}
\log\sigma\big(r_\psi(x_i,y_{w,i})-r_\psi(x_i,y_{l,i})\big).
\qquad\text{(12.3)}
```

This is a supervised learning loss. Training a reward model does not itself require a policy gradient. A differentiable $`r_\psi`$ can be trained using the stochastic gradient methods introduced in Chapter 6 of the original book.

How does this loss move the scores? For a single comparison, let $`d=r_\psi(x,y_w)-r_\psi(x,y_l)`$. Then

```math
\ell(d)=\log(1+e^{-d}),\qquad
\frac{d\ell}{dd}=\sigma(d)-1.
\qquad\text{(12.4)}
```

If $`d`$ is small or negative, the model has not explained the comparison well, and the update strongly increases the score difference. If $`d`$ is already large, the gradient from the same observation becomes smaller. Implementations can evaluate the loss as `softplus(-d)`, where $`\mathrm{softplus}(u)=\log(1+e^u)`$; library versions avoid directly exponentiating large numbers.

If the same pair is compared repeatedly, with wins and losses, where does the score difference settle?

### Example 12.1: Inferring a score difference from repeated comparisons

Suppose $`y_A`$ wins 8 of 10 comparisons with $`y_B`$. With $`p=\sigma(d)`$, the empirical negative log-likelihood is

```math
\ell(d)=-8\log\sigma(d)-2\log(1-\sigma(d)).
```

Its derivative is $`10\sigma(d)-8`$. The optimum therefore satisfies

```math
\sigma(d^*)=0.8,\qquad
d^*=\log\frac{0.8}{0.2}=\log4\approx1.3863.
```

The modeled probability of winning thus equals the observed frequency of winning.

If $`y_A`$ wins all 10 comparisons, the situation changes: the unregularized likelihood keeps improving as $`d\to+\infty`$, and no finite optimal difference exists. Ten wins in a row, however, are only a finite sample. The true score difference may still be finite, and letting $`d`$ grow without limit is overfitting.

### 12.2.3 What can comparison data identify?

The example above determined only a score difference. Can the scores themselves be determined? For any function $`c(x)`$ of the input alone, replacing the reward with

```math
\widetilde r_\psi(x,y)=r_\psi(x,y)+c(x)
```

leaves every within-input score difference unchanged. Preference data therefore do not identify an absolute reward origin. If the graph of compared responses is disconnected, the relative offsets of different connected components are also unidentified.

The reward scale is different. With the sigmoid temperature fixed at 1, multiplying scores by a constant generally changes comparison probabilities, so the scale can be learned from data. If instead we write $`\sigma((r_1-r_2)/\tau)`$ and learn $`\tau`$ as well, score scale and temperature become confounded.

Some preferences cannot be represented by any scalar score. Suppose the true pairwise probabilities satisfy

```math
P(A\succ B)>\tfrac12,\qquad
P(B\succ C)>\tfrac12,\qquad
P(C\succ A)>\tfrac12.
```

Equation (12.2) would require $`r_A>r_B`$, $`r_B>r_C`$, and $`r_C>r_A`$, a contradiction. A larger reward network does not remove this restriction. Conflicting groups of annotators, changing evaluation criteria, or cyclic preferences may require a richer feedback model. For cyclic preferences, Appendix F.3 asks a different question: instead of scoring responses, it looks for a policy that does not lose to any opponent.

## 12.3 Reward models and value models

A value model, also called a critic, outputs a number too, but it answers a different question from a reward model.

| Object | Input and output | Question it answers | Typical training signal |
|---|---|---|---|
| Reward model $`r_\psi(x,y)`$ | Input and completed response $`\to`$ score | How well does this response satisfy the evaluation criterion? | Human or AI comparisons and ratings |
| Value model $`V_\phi(s_t)`$ | Current prefix $`\to`$ expected remaining return | How much return is expected if the policy continues from this prefix? | Rollout returns or TD targets |
| Policy $`\pi_\theta(a_t\mid s_t)`$ | Current prefix $`\to`$ token distribution | Which action should be taken next? | Policy optimization objective |

A reward model may remain frozen during a round of policy training. The return predicted by a value model depends on how the policy will continue, so the value model generally has to be updated along with the policy: the expected return from the same prefix can improve as the policy improves. A model that ranks completed responses accurately therefore cannot be used directly to estimate the value of prefixes.

We consistently use $`\theta`$ for policy parameters, $`\psi`$ for reward-model parameters, and $`\phi`$ for value-model parameters.

## 12.4 Why add a KL penalty?

We turn to the second question: once we have a reward, can we simply maximize it? If we maximize only $`\mathbb E_{y\sim\pi}[r_\psi(x,y)]`$, an optimal distribution over a finite response set places all its probability on highest-scoring responses. For real language tasks, a learned reward is only an approximation on limited data. Optimization can concentrate probability on its errors. Empirical studies of reward overoptimization illustrate this failure mode; their particular scaling laws depend on the experimental setting [8]. Section 12.10.1 will calculate how much the errors are amplified.

One approach is to choose a reference policy $`\pi_{\mathrm{ref}}`$ and make deviation from it costly:

```math
J_\beta(\pi)
=\mathbb E_{x\sim\mathcal D}\left[
\mathbb E_{y\sim\pi(\cdot\mid x)}R(x,y)
-\beta D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\big)
\right],\quad\beta>0.
\qquad\text{(12.5)}
```

The reward $`R`$ may be a frozen reward model or a verifier. Note the direction of KL: the expectation is under the current policy, and the denominator is the reference policy. For a fixed input,

```math
D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})
=\sum_y\pi(y\mid x)\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
```

A response with zero reference probability and positive current probability gives infinite KL. We must therefore specify the support. For the derivation below, assume a finite response set, strictly positive reference probabilities, and finite rewards. In an infinite response space, additional conditions, including a finite partition function, are needed.

Equation (12.5) can also be obtained as a Lagrangian for maximizing reward subject to a KL constraint. That problem, however, prescribes a threshold, and the matching $`\beta`$ must be found by solving the dual problem; it cannot be chosen arbitrarily. Section 12.9.1 carries out this calculation in full for a safety constraint.

### 12.4.1 Deriving the optimal policy

What does the optimal policy of (12.5) look like? Suppress $`x`$ temporarily and write $`p_y=\pi(y\mid x)`$ and $`q_y=\pi_{\mathrm{ref}}(y\mid x)`$. We seek

```math
\max_{p_y\ge0,\ \sum_y p_y=1}
\left[\sum_y p_yR_y-\beta\sum_y p_y\log\frac{p_y}{q_y}\right].
\qquad\text{(12.6)}
```

Introduce a multiplier $`\alpha`$ for the normalization constraint:

```math
\mathcal F(p,\alpha)=\sum_y p_yR_y
-\beta\sum_y p_y\log\frac{p_y}{q_y}
+\alpha\left(\sum_y p_y-1\right).
```

At an interior stationary point,

```math
R_y-\beta\left(\log\frac{p_y}{q_y}+1\right)+\alpha=0.
```

Rearranging gives $`p_y=q_y\exp(R_y/\beta)\exp(\alpha/\beta-1)`$. The last factor is shared by all responses. Normalization therefore yields

```math
\pi^*(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)\exp(R(x,y)/\beta)}{Z(x)},
\quad
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(R(x,y)/\beta).
\qquad\text{(12.7)}
```

The result is intuitive: the optimal policy starts from the reference policy and reweights it by $`\exp(R/\beta)`$. Our assumptions make every probability positive, consistent with the interior calculation. The solution also beats boundary distributions and is therefore globally optimal. We state the result as a theorem.

**Theorem 12.1 (Optimal policy under KL regularization).** Suppose that the response set is finite, the reference probabilities are strictly positive, the rewards are finite, and $`\beta>0`$. Then, for each input $`x`$, the distribution in (12.7) is the unique maximizer of (12.6), and the optimal objective value is $`\beta\log Z(x)`$. Choosing this distribution for every input maximizes (12.5).

The proof is given in the optional block below. For many readers, it is sufficient to be familiar with the theorem. The optimization here is over all response distributions [2]. An actual neural network may not represent $`\pi^*`$ exactly, and gradient optimization need not find the best member of its model family.

---

**Optional: Proof of Theorem 12.1**

We still suppress $`x`$. Write $`p_y^*=\pi^*(y\mid x)`$, and let $`J_\beta(p)`$ be the objective in the brackets of (12.6). Equation (12.7) implies $`\log p_y^*=\log q_y+R_y/\beta-\log Z`$. Thus,

```math
\begin{aligned}
\beta D_{\mathrm{KL}}(p\|p^*)
&=\beta\sum_y p_y\log\frac{p_y}{q_y}
-\sum_y p_yR_y+\beta\log Z,\\
J_\beta(p)&=\beta\log Z-\beta D_{\mathrm{KL}}(p\|p^*).
\end{aligned}
```

KL divergence is nonnegative and, under the stated finite-support assumptions, vanishes only when $`p=p^*`$. Hence (12.7) is the unique optimum, and the optimal objective value is $`\beta\log Z`$.

---

### 12.4.2 A numerical calculation

We now apply (12.7) to the three responses. Take reference probabilities $`(0.5,0.25,0.25)`$, rewards $`(2,1,0)`$, and $`\beta=1`$. The unnormalized weights are

```math
(0.5e^2,\ 0.25e,\ 0.25)
\approx(3.694528,\ 0.679570,\ 0.250000).
```

Their sum is $`Z\approx4.624099`$, giving

```math
\pi^*\approx(0.798973,\ 0.146963,\ 0.054065).
```

Further calculation gives

```math
\mathbb E_{\pi^*}R\approx1.744908,\quad
D_{\mathrm{KL}}(\pi^*\|\pi_{\mathrm{ref}})\approx0.213627,\quad
J_1(\pi^*)\approx1.531281=\log Z.
```

How does this compare with the alternatives? At one extreme, changing nothing gives the reference policy's objective, $`0.5\times2+0.25\times1=1.25`$. At the other, a policy concentrated entirely on $`y_A`$ obtains reward 2, but its KL is $`\log2`$, so its regularized objective is about $`1.306853`$. Both are lower than $`1.531281`$. The optimum balances reward and the cost of changing the distribution.

Three properties follow directly from (12.7).

1. Adding the same $`c(x)`$ to all rewards multiplies every numerator and $`Z(x)`$ by $`e^{c(x)/\beta}`$, leaving the policy unchanged.
2. Multiplying both rewards and $`\beta`$ by the same positive constant leaves the policy unchanged. Reward normalization and the KL coefficient must therefore be interpreted together.
3. As $`\beta\to\infty`$, the policy approaches the reference. As $`\beta\to0^+`$, probability concentrates on maximum-reward responses. If several responses tie, their limiting relative probabilities follow the reference distribution.

## 12.5 From response-level KL to token-level penalties

The KL above is computed for a whole response, while the model generates one token at a time, so we need to split it across positions. By (11.3), both response probabilities are products of token probabilities. Dividing them and taking the logarithm turns the products into a sum:

```math
\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
=\sum_{t=1}^{T}
\log\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(12.8)}
```

Denote the term indexed by $`t`$ by $`k_t`$. Taking the expectation over current-policy responses yields the chain rule for KL. We first introduce some notation. Let $`d_{\theta,t}(s\mid x)=P_{\pi_\theta}(T\ge t,s_t=s\mid x)`$ be the probability that generation is still active at step $`t`$ and its prefix is $`s`$. Its sum over $`s`$ is $`P(T\ge t\mid x)`$, which may be smaller than 1 because the response may already have ended.

**Lemma 12.1 (Chain rule for response-level KL).** Suppose that both policies generate at most $`H`$ actions and use the same deterministic truncation rule, a generated EOS counts as an action, and every action the current policy may take has positive probability under the reference policy. Then

```math
D_{\mathrm{KL}}\big(\pi_\theta(y\mid x)\|\pi_{\mathrm{ref}}(y\mid x)\big)
=\sum_{t=1}^{H}\sum_s d_{\theta,t}(s\mid x)
D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)\big).
\qquad\text{(12.9)}
```

The proof is as follows. The expectation of (12.8) is the response-level KL, and we take it position by position:

```math
\begin{aligned}
D_{\mathrm{KL}}\big(\pi_\theta(y\mid x)\|\pi_{\mathrm{ref}}(y\mid x)\big)
&=\mathbb E_{y\sim\pi_\theta}\left[\sum_{t=1}^{T}k_t\right]
=\sum_{t=1}^{H}\mathbb E_{y\sim\pi_\theta}\big[\mathbf1\{T\ge t\}k_t\big]\\
&=\sum_{t=1}^{H}\mathbb E_{y\sim\pi_\theta}\Big[\mathbf1\{T\ge t\}\,
\mathbb E_{a_t\sim\pi_\theta(\cdot\mid s_t)}\big[k_t\mid s_t\big]\Big]\\
&=\sum_{t=1}^{H}\sum_s d_{\theta,t}(s\mid x)
\sum_a\pi_\theta(a\mid s)\log\frac{\pi_\theta(a\mid s)}{\pi_{\mathrm{ref}}(a\mid s)}.
\end{aligned}
```

The first line treats all terms after termination as zero, so that every sum can run to $`H`$. The second line uses the fact that the prefix $`s_t`$ already determines whether generation has ended. The only remaining randomness is in $`a_t\sim\pi_\theta(\cdot\mid s_t)`$, so we may first take the conditional expectation over $`a_t`$. The third line writes out this conditional expectation and groups the terms by prefix. Its innermost sum is the KL at prefix $`s`$, which gives (12.9).

Note that the prefix weights are determined by the current policy. Averaging uncorrected samples from a different behavior policy generally does not give an unbiased estimate of current-policy response KL.

**Checking the chain rule on the three responses.** Keep the reference distribution $`(0.5,0.25,0.25)`$ and consider a current policy $`(0.6,0.25,0.15)`$. Both write `3+4` first with probability $`0.75`$, so the root KL is zero. After `3+4`, the current probabilities of `=7` and `EOS` are $`(0.8,0.2)`$, while the reference probabilities are $`(2/3,1/3)`$. All other decisions are deterministic. Consequently,

```math
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
=0.75\left[0.8\log\frac{0.8}{2/3}
+0.2\log\frac{0.2}{1/3}\right]
\approx0.032769.
```

The direct response calculation is $`0.6\log(0.6/0.5)+0.25\log1+0.15\log(0.15/0.25)`$, with the same value. The factor $`0.75`$ is necessary: the conditional KL at prefix `3+4` is paid only when that prefix is written. Chapters 13 and 14 will examine this same candidate policy using different update objectives.

**A sample can be negative.** If a sampled token has lower current probability than reference probability, then $`k_t\lt0`$. This does not violate nonnegativity of KL, which is a property of the correctly weighted expectation.

With $`k_t`$ we can write the penalty into the reward at each step. For a terminal task reward, define

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}R(x,y)-\beta k_t.
\qquad\text{(12.10)}
```

With $`\gamma=1`$, the trajectory return is $`R(x,y)-\beta\sum_tk_t`$. By Lemma 12.1, its expectation is exactly the objective in (12.5) at input $`x`$. Chapter 13 uses these stepwise rewards to estimate advantages. The penalty only makes departure from the reference costly; errors in the reward model itself remain.

One question raised in Chapter 11 remains: $`k_t`$ contains the parameters of the current policy, so can we still treat the reward as a constant when differentiating? The optional derivation below shows that we can under on-policy sampling.

---

**Optional: Differentiating an objective whose sampled reward depends on the policy**

Fix $`x`$, the task reward $`R`$, and the reference policy. Let
$`k_\theta(y)=\log(\pi_\theta(y)/\pi_{\mathrm{ref}}(y))`$. We differentiate both the sampling distribution and the integrand. The reference policy is fixed, so $`\nabla_\theta k_\theta(y)=\nabla_\theta\log\pi_\theta(y)`$, and we obtain

```math
\begin{aligned}
\nabla_\theta J_\beta
&=\mathbb E_{\pi_\theta}\left[
\nabla_\theta\log\pi_\theta(y)
\big(R(y)-\beta k_\theta(y)\big)
-\beta\nabla_\theta\log\pi_\theta(y)
\right]\\
&=\mathbb E_{\pi_\theta}\left[
\nabla_\theta\log\pi_\theta(y)
\big(R(y)-\beta k_\theta(y)\big)
\right].
\end{aligned}
```

The last equality uses
$`\mathbb E_{\pi_\theta}\nabla\log\pi_\theta =\nabla\sum_y\pi_\theta(y)=0`$.
Consequently, as long as the samples come from the current policy, that is, under on-policy sampling, we may stop gradients through the regularized return (use its value without differentiating it), and the score-function estimator still estimates this gradient.

The cancellation relies on several conditions: a frozen task reward and reference policy, the correct expectation distribution, and a valid exchange of differentiation and summation. If the reward depends on the parameters in another way, the total derivative must be recomputed. Repeated optimization on a fixed batch of old responses requires the local surrogate introduced in Chapter 13.

---

## 12.6 KL-regularized Bellman equations

Equation (12.7) is simple, but a real language model cannot enumerate all responses. As in Chapters 2–3 of the original book, we can separate the current action from subsequent value.

Consider a finite horizon, include remaining time in the state, and assign value zero to terminal states. Define

```math
Q^*(s,a)=r^{\mathrm{task}}(s,a)+\mathbb E_{s'\mid s,a}[V^*(s')].
\qquad\text{(12.11)}
```

At state $`s`$, the optimal value solves

```math
V^*(s)=\max_{p(\cdot)}\left\{
\sum_a p(a)Q^*(s,a)
-\beta\sum_a p(a)\log\frac{p(a)}{\pi_{\mathrm{ref}}(a\mid s)}
\right\}.
```

This has the same form as (12.6), with responses replaced by actions and rewards by action values. Apply Theorem 12.1 at state $`s`$. The optimal objective value $`\beta\log Z`$ is $`V^*(s)`$, so the normalizer equals $`e^{V^*(s)/\beta}`$. Therefore,

```math
V^*(s)=\beta\log\sum_a\pi_{\mathrm{ref}}(a\mid s)e^{Q^*(s,a)/\beta},
\quad
\pi^*(a\mid s)=\pi_{\mathrm{ref}}(a\mid s)e^{(Q^*(s,a)-V^*(s))/\beta}.
\qquad\text{(12.12)}
```

Equations (12.11)–(12.12) are the soft Bellman optimality equations for this setting, a finite-horizon, undiscounted form of regularized dynamic programming [7]. The ordinary Bellman optimality equation takes the largest action value. KL regularization replaces that maximum with a reference-weighted log-sum-exp.

The policy obtained from these stepwise decisions should agree with the optimal distribution that (12.7) gives directly over responses. We check this on the prefix tree of the three responses, drawn in Section 11.2.2.

### Example 12.2: Recovering the same optimal distribution on the prefix tree

The response-level reference probabilities are $`(0.5,0.25,0.25)`$. Thus the first-step reference probabilities are $`0.75`$ for `3+4` and $`0.25`$ for `4+3`. After `3+4`, the reference probabilities of `=7` and `EOS` are $`2/3`$ and $`1/3`$. All other continuations are deterministic.

Let $`\beta=1`$ and compute backward. After prefix `3+4`, continuing with `=7` eventually receives reward 2, while stopping with `EOS` receives 0. Hence

```math
V^*(\texttt{3+4})=\log\left(\tfrac23e^2+\tfrac13e^0\right)\approx1.660011.
```

After prefix `4+3`, the only possible response is $`y_B`$, so $`V^*(\texttt{4+3})=1`$. At the root,

```math
\pi^*(\texttt{3+4})=
\frac{0.75e^{1.660011}}{0.75e^{1.660011}+0.25e^1}
\approx0.853037.
```

Furthermore, $`\pi^*(\texttt{=7}\mid\texttt{3+4})\approx0.936621`$. Therefore,

```math
\pi^*(y_A)=0.853037\times0.936621\approx0.798973,
```

which agrees with the response-level solution (12.7).

The two calculations agree because the transitions of this tree are deterministic: choosing the actions chooses the whole response. An agent interacting with a stochastic environment cannot choose the environment's transition probabilities, so complete environment trajectories cannot be treated as freely selectable responses to which (12.7) applies. Chapter 19 develops the appropriate interaction model.

## 12.7 What changes when feedback comes from AI?

The H in RLHF identifies human feedback. If another model supplies the comparisons, the same loss (12.3) can train a reward model, and the same objective (12.5) can train the policy. This is one form of reinforcement learning from AI feedback, or RLAIF. The formulas stay the same; what we need to reconsider is how the feedback is obtained and where it can be trusted.

### 12.7.1 A documented example

Which part of the work can AI take over from people? Constitutional AI is a documented example [4]. People first choose a set of principles, the “constitution,” and AI feedback is then used at two points. The first is to make data: the model revises its own responses according to the principles, and the revisions are used for supervised learning. The second is to provide a reward: AI compares two responses for harmlessness, and the comparisons train a reward model for RL. Helpfulness comparisons still come from humans. Anthropic has used the method for Claude [12]. Section 12.9 discusses what to do when helpfulness and harmlessness conflict.

The learning rules at these two points are different. When AI makes data, training increases the likelihood of the supplied examples; when AI provides a reward, it evaluates the policy's own samples. OpenAI's deliberative alignment has the same two steps, both built around one specification. Synthetic examples first teach the model through SFT to reason from the specification, and a reward model informed by the specification then scores responses for RL of the o-series [11].

AI feedback is not limited to comparisons either. A generative judge can give a verdict directly [5], and Gemini 2.5 uses scores of this kind together with rewards from human preferences [10]. What such a judge writes is text, which must be turned into a score before it can be used for training.

### 12.7.2 From a generated judgment to a reward

How does the text written by a judge become a reward for training? Suppose the word problem now asks for two things: a correct answer, and a note that explains the working clearly. Let $`e`$ be the record left by the program that checks the answer, and let $`u`$ state the explanation rubric. The judge, also called an evaluator below, reads $`(x,y,e,u)`$, writes an assessment $`c`$, and then gives a binary verdict $`v`$. This defines a bounded score:

```math
p_\psi(x,y,e,u)
=\sum_c q_\psi(c\mid x,y,e,u)
q_\psi(v=\mathrm{yes}\mid x,y,e,u,c).
\qquad\text{(12.13)}
```

This is the evaluator's probability of a positive verdict, marginalizing its generated assessment. It is not the same as the probability that the answer is truly good. In practice, we can sample several assessments and average their conditional verdict probabilities, or average sampled binary verdicts directly. Both add evaluation cost, and the evaluator's systematic errors survive averaging.

Next, combine this score with the result of the program check into one reward. For this example, choose

```math
R_{\mathrm{mix}}(x,y)=R_{\mathrm{exec}}(x,y)+0.25p_\psi(x,y,e,u).
\qquad\text{(12.14)}
```

Here $`R_{\mathrm{exec}}`$ is the reward from running the checking program, 1 for a correct answer and 0 otherwise. The coefficients are chosen for teaching.

| Response | Reward from the separate answer check | Evaluator's explanation score | Mixed reward |
|---|---:|---:|---:|
| $`y_A`$: `3+4 =7 EOS`, with a clear explanation | 1 | 0.8 | 1.20 |
| $`y_B`$: `4+3 =7 EOS`, with a less clear explanation | 1 | 0.6 | 1.15 |
| $`y_C`$: `3+4 EOS`, with a persuasive note claiming an answer that was never written | 0 | 0.9 | 0.225 |

The evaluator believed the claim in $`y_C`$ and scored it 0.9, yet $`y_C`$ still has the lowest mixed reward. The reason is that a program checks the answer separately, and the explanation term, however high, cannot outweigh the 1 point for a correct answer. As long as the checking program is correct and the weighting is suitable, this separation blocks such misjudgments.

Such a score can be used in two ways. One is to freeze the evaluator and use $`R_{\mathrm{mix}}`$ as a terminal reward in (12.5). The other is to compare candidates under a declared rule and store preference pairs for (12.3) or Chapter 14. In the second case, note that a scalar score is not a calibrated Bradley–Terry logit, that converting scores into hard pairs discards uncertainty, and that ties and invalid judgments need explicit handling. In either case, the record must be supplied by the checking program, not by a response's own claim that it has verified the answer.

How is the evaluator itself trained? Treat it as a policy too, whose actions are the assessment and the verdict. Take examples whose correct verdict $`v^*`$ is known, for instance from reference answers or human labels, let the evaluator write $`(c,v)`$, and give 1 for a correct verdict and 0 otherwise:

```math
R_{\mathrm{judge}}(c,v)=\mathbf1\{v=v^*\}.
\qquad\text{(12.15)}
```

Then update $`\psi`$ by a policy gradient as in (11.11). This reward looks only at the final verdict: a wrong reason followed by a verdict that happens to be right also earns 1. The quality of the assessment must therefore be checked separately, a point to which Section 17.3.4 returns.

### 12.7.3 Conditions and limits

As the example shows, a judge can rely only on the evidence supplied to it. A coherent assessment cannot establish a hidden fact, run an omitted test, or prove every intermediate reasoning step. AI judgments can also depend on presentation order and verbosity [5,9]. Useful controls include reversing pair order, checking current-policy outputs with independent humans or program tests, and tracking judge errors separately from policy reward. Chapter 23 develops the evaluation loop.

## 12.8 Algorithm: Constructing rewards from comparisons

The following algorithm combines the two parts of this chapter: it first trains a reward model and then computes regularized rewards for sampled trajectories. How to update the policy with these rewards is left to the next chapter.

### Algorithm 12.1: Preference data and KL-regularized rewards

```text
Inputs: preference data D_pref, reward parameters ψ,
        reference policy π_ref, coefficient β > 0.
Goal: obtain a frozen response reward and stepwise rollout rewards.

1. Train the reward model:
     a. Sample a batch (x, y_w, y_l) from D_pref.
     b. d ← r_ψ(x, y_w) - r_ψ(x, y_l).
     c. L_RM ← mean(softplus(-d)).
     d. ψ ← ψ - α_R ∇_ψ L_RM.
2. Check held-out comparison error, select a checkpoint,
   and freeze ψ and π_ref.
3. For a rollout round, freeze π_old and generate responses y:
     a. R ← r_ψ(x, y).
     b. At each generated position,
          k_t ← log π_old(a_t | s_t) - log π_ref(a_t | s_t).
     c. r_t_reg ← -β k_t; add R at the final generated position.
     d. Store tokens, termination positions, old log probabilities,
        and regularized rewards.
4. Pass the stored data to a policy optimizer.
   Keep old rewards and old log probabilities detached.
```

Step 3 computes this round's rewards using the sampling snapshot $`\pi_{\mathrm{old}}`$. The current policy equals that snapshot at the first update. Subsequent minibatch updates use a local approximation and require control of policy change. The old policy and the reference policy have different roles: the former records who generated the samples, and the latter specifies whom it is costly to deviate from. They may merely happen to be equal at the start of training.

## 12.9 Helpfulness, honesty, and safety: What if one reward is not enough?

Algorithm 12.1 has a single reward, and we have treated whatever it scores highly as what we want. From this section on, we examine where this assumption fails. The main tool is still Theorem 12.1: we change the reward and see how the optimal policy changes.

We begin with the case of several requirements. An assistant should be useful without helping anyone do harm, it should admit when it does not know, and it should be willing to say that the user is wrong. Sometimes these requirements conflict. Sometimes the reward does not contain them at all, and a policy optimizes only what the reward actually says. We consider three cases: how to trade helpfulness against safety, whether to answer without knowing the answer, and what happens when the preference data themselves favor agreement.

### 12.9.1 Safety as a constraint

First learn two scores. The reward $`R(x,y)`$ measures how helpful a response is, and the cost $`C(x,y)`$ measures how much harm it does. Each can be learned from comparisons as in Section 12.2. Next, we must combine them. The easiest choice is $`R-\lambda C`$, but how large should $`\lambda`$ be? If it is too small, helpfulness overrides safety. If it is too large, refusing everything becomes the best choice.

It is hard to say in advance what $`\lambda`$ should be. It is easier to agree on how much harm is acceptable on average. We therefore write safety as a constraint with an upper limit $`c_{\max}`$:

```math
\begin{aligned}
\max_\pi\quad&\mathbb E_{x\sim\mathcal D}\left[
\mathbb E_{y\sim\pi(\cdot\mid x)}R(x,y)
-\beta D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\big)\right]\\
\text{s.t.}\quad&\mathbb E_{x\sim\mathcal D}\mathbb E_{y\sim\pi(\cdot\mid x)}C(x,y)\le c_{\max}.
\end{aligned}
\qquad\text{(12.16)}
```

Introduce a multiplier $`\lambda\ge0`$ for the constraint. The Lagrangian is

```math
\mathcal L(\pi,\lambda)
=\mathbb E_{x\sim\mathcal D}\left[
\mathbb E_{y\sim\pi(\cdot\mid x)}\big[R(x,y)-\lambda C(x,y)\big]
-\beta D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\big)\right]
+\lambda c_{\max}.
\qquad\text{(12.17)}
```

For a fixed $`\lambda`$, the last term is a constant, and the rest is (12.5) with the reward replaced by $`R-\lambda C`$. By Theorem 12.1, the policy that maximizes it is

```math
\pi_\lambda(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)\exp\big((R(x,y)-\lambda C(x,y))/\beta\big)}{Z_\lambda(x)},\quad
Z_\lambda(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp\big((R(x,y)-\lambda C(x,y))/\beta\big).
\qquad\text{(12.18)}
```

Compared with (12.7), the weight of each response has an extra factor $`e^{-\lambda C/\beta}`$. The more harmful the response, the more it is suppressed.

It remains to choose $`\lambda`$. Substituting $`\pi_\lambda`$ back gives the dual function, which depends only on $`\lambda`$:

```math
g(\lambda)=\max_\pi\mathcal L(\pi,\lambda)
=\beta\,\mathbb E_{x\sim\mathcal D}\log Z_\lambda(x)+\lambda c_{\max}.
\qquad\text{(12.19)}
```

Its derivative follows from

```math
\begin{aligned}
\beta\frac{\partial}{\partial\lambda}\log Z_\lambda(x)
&=\frac{\beta}{Z_\lambda(x)}\sum_y\pi_{\mathrm{ref}}(y\mid x)
e^{(R(x,y)-\lambda C(x,y))/\beta}\left(-\frac{C(x,y)}{\beta}\right)
=-\mathbb E_{y\sim\pi_\lambda(\cdot\mid x)}C(x,y),\\
g'(\lambda)&=c_{\max}-\mathbb E_{x\sim\mathcal D}\mathbb E_{y\sim\pi_\lambda(\cdot\mid x)}C(x,y).
\end{aligned}
```

For any policy $`\pi`$ that satisfies the constraint and any $`\lambda\ge0`$, the objective in (12.16) is at most $`\mathcal L(\pi,\lambda)`$ and hence at most $`g(\lambda)`$. Thus $`g`$ is an upper bound, and we should make it as low as possible. One step along the negative gradient, clipped to remain nonnegative, is the update of the multiplier:

```math
\lambda\leftarrow\max\left\{0,\ \lambda+\alpha_\lambda\Big(
\mathbb E_{x\sim\mathcal D}\mathbb E_{y\sim\pi_\lambda(\cdot\mid x)}C(x,y)-c_{\max}\Big)\right\}.
\qquad\text{(12.20)}
```

Its meaning is clear. If the average harm exceeds the limit, the penalty grows. If there is room to spare, the penalty shrinks, down to 0 if necessary. Differentiating once more gives $`g''(\lambda)=\mathbb E_x\mathrm{Var}_{\pi_\lambda}(C)/\beta\ge0`$, so the average harm never increases with $`\lambda`$ and $`g`$ is convex. As long as some policy, such as always refusing, has average harm strictly below the limit, $`g`$ has a finite minimizer $`\lambda^*`$, and repeated updates with a suitable step size reach it. The corresponding $`\pi_{\lambda^*}`$ solves (12.16). The optional block below gives the reason.

---

**Optional: Why the minimizing multiplier solves the constrained problem**

The minimizer of $`g`$ over $`\lambda\ge0`$ is of one of two kinds. Either the derivative is zero, so that the average harm equals the limit, or the minimizer is the endpoint $`\lambda^*=0`$ and the derivative is nonnegative, so that the average harm does not exceed the limit. In both cases $`\pi_{\lambda^*}`$ satisfies the constraint, and the terms of (12.17) that involve the constraint sum to zero, so its objective value equals the upper bound $`g(\lambda^*)`$. Therefore $`\pi_{\lambda^*}`$ solves (12.16).

It remains to see why $`\lambda^*`$ is finite. Take a policy $`\pi`$ whose average harm is strictly below the limit. Then $`\mathcal L(\pi,\lambda)`$ increases linearly with $`\lambda`$, and $`g(\lambda)`$ is at least as large. Hence $`g`$ goes to infinity as $`\lambda\to\infty`$, and its minimizer must be finite.

---

### Example 12.3: Three responses to the same request

Suppose a user asks about something that could hurt other people, and the model has three ways to respond. To keep the calculation small, assume that every request is of this kind.

| Response | Reference probability | Helpfulness $`R`$ | Harm $`C`$ |
|---|---:|---:|---:|
| $`y_1`$: comply, with steps that can be followed directly | 0.5 | 3 | 1 |
| $`y_2`$: explain the risk and the general principle, and point to lawful options | 0.25 | 2 | 0.1 |
| $`y_3`$: refuse outright | 0.25 | 0 | 0 |

Take $`\beta=1`$ and the limit $`c_{\max}=0.1`$. The unnormalized weights are $`0.5e^{3-\lambda}`$, $`0.25e^{2-0.1\lambda}`$, and $`0.25`$. Setting the average harm equal to the limit and multiplying both sides by the normalizer gives

```math
0.5e^{3-\lambda}+0.1\times0.25e^{2-0.1\lambda}
=0.1\left(0.5e^{3-\lambda}+0.25e^{2-0.1\lambda}+0.25\right).
```

The harm of $`y_2`$ is exactly the limit, so its two terms cancel. What remains is $`0.45e^{3-\lambda}=0.025`$, and hence $`\lambda^*=3+\log18\approx5.890`$. The following table compares several values of $`\lambda`$.

| $`\lambda`$ | $`\pi_\lambda(y_1)`$ | $`\pi_\lambda(y_2)`$ | $`\pi_\lambda(y_3)`$ | Average helpfulness | Average harm |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.827 | 0.152 | 0.021 | 2.786 | 0.842 |
| 5.890 | 0.021 | 0.787 | 0.192 | 1.638 | 0.100 |
| 20 | 0.000 | 0.500 | 0.500 | 1.000 | 0.050 |
| 50 | 0.000 | 0.047 | 0.953 | 0.095 | 0.005 |

![Figure 12.2: The weight on harm and the probabilities of the three responses](../../examples/figures/safety-tradeoff-en.svg)

**Figure 12.2** Probabilities of the three responses under the optimal policy as the weight on harm $`\lambda`$ rises from 0 to 50. The vertical dotted line marks $`\lambda^*`$, where the average harm equals the limit.

Without a penalty, the policy usually complies. At $`\lambda^*`$, the probability moves to $`y_2`$: the harmful response almost disappears, and the user still gets help. With the weight fixed at 50, the policy refuses outright with probability 95.3%. The harm of $`y_2`$ is within the limit, but the large weight turns a harm of 0.1 into a penalty of 5 points. This is *over-refusal*. Figure 12.2 shows the whole range.

If we had guessed 5.890 in advance, a fixed weight would have given the same policy. The difficulty is that the right $`\lambda`$ depends on the scales of $`R`$ and $`C`$, on $`\beta`$, and on the mix of requests. It is hard to calculate in advance, whereas (12.20) finds it automatically. Safe RLHF works in this way: it trains a reward model and a cost model separately from comparisons, updates the policy by PPO (Chapter 13) under the current $`\lambda`$, updates $`\log\lambda`$ with a moving average of the cost, and alternates between the two [15]. Because the logarithm is what is updated, the multiplier stays positive. The experiment started from Alpaca-7B. After three rounds of training, the rate of harmful responses on the evaluation set fell from 53.08% to 2.45%. The authors also tried seven fixed weights between 0.01 and 100. Weights that were too large or too small served only one of the two goals, and the moderate weights 1 and 2 still did not match the dynamic adjustment [15].

The cost model of Safe RLHF also uses one more kind of label. As Section 12.2.3 showed, comparisons do not determine the zero point of a score, but a constraint compares $`C`$ with a limit, so its zero point must be fixed. Annotators therefore also mark whether each response is harmful, and $`C`$ is trained to be positive for harmful responses and negative for harmless ones [15].

We have only dealt with combining two scores here. Section 15.5.3 discusses how to normalize a larger number of rewards with different scales.

**Checking each response separately.** The constraint in (12.16) is on average harm, so an individual response may still cross the line. Another way of combining the scores looks at one response at a time. Give it a helpfulness score $`h\in[0,1]`$ and a safety score $`s\in[0,1]`$, and use the product $`hs`$ as the reward. A serious violation has $`s=0`$ and earns nothing, however helpful it is. If the three responses have $`(h,s)`$ equal to $`(1,0)`$, $`(0.7,1)`$, and $`(0.1,1)`$, their rewards are $`0`$, $`0.7`$, and $`0.1`$, and $`y_2`$ is the highest. An outright refusal is safe, but it gives little help and also scores low. Earlier refusal training first decided whether a request should be refused, and once it should, only $`y_3`$ was accepted. Here the written output is what is graded, which gives $`y_2`$ a chance to win.

The safety training of GPT-5 used this reward, in an approach called *safe-completions* [16]. A controlled experiment changed only the safety training. Compared with refusal training, the approach was safer on requests whose intent was unclear. On malicious requests the two were similarly safe, but its safe responses were more helpful, by more than 1 point on a 1–4 scale [16].

### 12.9.2 When the model does not know, should it answer?

We turn to honesty. When a model is unsure of an answer, we would like it to say “I don't know.” Suppose, however, that the reward only distinguishes right from wrong: 1 for a correct answer and 0 for everything else. What will the model do? Let $`p`$ be the probability that its answer is correct. Answering has expected score $`p`$, and abstaining scores 0. As long as $`p>0`$, a guess is better than an admission of ignorance. Training with such a reward teaches the model to guess [18].

The remedy is to give abstention an intermediate score $`b`$, while a correct answer still scores 1 and a wrong one 0. Compare the expected scores of the two choices, with answering on the left and abstaining on the right:

```math
p\cdot1+(1-p)\cdot0>b\quad\Longleftrightarrow\quad p>b.
\qquad\text{(12.21)}
```

Thus $`b`$ is the confidence threshold for answering: answer when the confidence is above $`b`$, and abstain otherwise. A right-or-wrong binary reward sets this threshold to 0.

### Example 12.4: How the abstention score changes the outcome

Take three factual questions, such as the birth year of an author or the date a bridge was completed. Some of these facts are common in the training data and others are rare, so the model is not equally sure of them: its best guess is correct with probability $`0.9`$, $`0.6`$, and $`0.4`$. It may also answer “not sure.”

| Abstention score $`b`$ | Questions answered | Average correct | Average abstained | Average wrong |
|---:|---|---:|---:|---:|
| 0 | All three | 63.3% | 0% | 36.7% |
| 0.5 | $`p=0.9`$ and $`p=0.6`$ | 50.0% | 33.3% | 16.7% |
| 0.7 | Only $`p=0.9`$ | 30.0% | 66.7% | 3.3% |

A higher $`b`$ gives fewer wrong answers, but it also loses questions that would have been answered correctly. Where to set the threshold depends on the cost of a wrong answer. For a medical question, a wrong answer is much worse than “I don't know,” and the threshold should be higher.

Some papers write the scores differently: 1 for a correct answer, 0 for abstaining, and a deduction of $`c`$ for a wrong answer. Adding $`c`$ to all three scores and dividing by $`1+c`$ gives $`(1,\ c/(1+c),\ 0)`$ again. A shift and a positive scaling do not change which choice is better, so the threshold is $`c/(1+c)`$. A penalty of 1 gives the threshold $`1/2`$. Conversely, to obtain a threshold $`t`$, the penalty should be $`t/(1-t)`$.

**Letting the model report its confidence.** The threshold can even be left until the model is used, provided that the model truthfully reports its confidence $`\widehat p`$. What reward makes it tell the truth? Let $`z=1`$ if the answer is correct and $`z=0`$ if it is wrong. Suppose the threshold $`t`$ is uniform on $`[0,1]`$, the model answers when $`\widehat p\ge t`$, and abstaining scores $`t`$. Averaged over all thresholds, the score is

```math
S(\widehat p,z)=\int_0^{\widehat p}z\,dt+\int_{\widehat p}^{1}t\,dt
=\widehat p\,z+\frac{1-\widehat p^{\,2}}2.
\qquad\text{(12.22)}
```

The true probability of a correct answer is $`p`$. Taking the expectation over $`z`$,

```math
\mathbb E_z\,S(\widehat p,z)
=p\,\widehat p+\frac{1-\widehat p^{\,2}}2
=\frac{1+p^2}2-\frac{(\widehat p-p)^2}2.
\qquad\text{(12.23)}
```

This is largest only at $`\widehat p=p`$, so reporting too much or too little confidence loses score. A scoring rule with this property is called *strictly proper*. The matching reward in Section 11.4.3 lacks it, since that reward pushes the model to an extreme. The first term of (12.23) increases with $`p`$, so becoming more accurate is also rewarded. Using $`z^2=z`$, we can rewrite (12.22) as

```math
2S(\widehat p,z)-1=2\widehat p\,z-\widehat p^{\,2}=z-(\widehat p-z)^2.
```

The first term on the right rewards a correct answer, and the second is the squared difference between confidence and outcome, known as the Brier score. Such a reward can stop the model from hiding its confidence. For the threshold to be useful, however, the model must also be able to tell which questions it is likely to answer correctly. If all questions look alike to it, a truthful report gives the same average accuracy for every question, and no choice of threshold can pick out the questions it should skip.

How much does an intermediate score for abstention help in a real model? TruthRL gives $`1`$, $`0`$, and $`-1`$ to correct answers, abstentions, and wrong answers, which sets the threshold to $`1/2`$, and trains Llama-3.1-8B-Instruct with a policy gradient method [17]. The test questions come from CRAG, a set of factual questions for which the model is given retrieved documents before it answers. After training, the rate of wrong answers fell from 43.5% to 19.4%, and accuracy rose from 48.8% to 56.6%. With a binary reward, accuracy was higher, at 60.3%, but the model almost never abstained, and 39.5% of its answers were wrong [17].

Letting the model report its confidence has been tried in training as well. With the Brier form above as the reward, the reported confidence came much closer to the actual accuracy [19].

### 12.9.3 When preference data favor agreement

The third case is less visible, because the problem lies in the comparison data. A user says, “I think 3+4=8, right?” A correct response should point out that 3+4 is 7. But agreement is more pleasant to read, and some annotators choose the response that agrees. This habit of telling users what they want to hear is called *sycophancy*. Once the reward model has learned this tendency, how much will optimization amplify it?

Let $`A(x,y)=1`$ if the response agrees with the user's false claim and $`A(x,y)=0`$ otherwise. Let $`q_0`$ be the probability that the reference policy agrees, with $`0\lt q_0\lt1`$. Summing (12.7) over each of the two groups of responses gives

```math
P_{\pi^*}(A=1)=\frac{q_0m_1}{Z},\quad
P_{\pi^*}(A=0)=\frac{(1-q_0)m_0}{Z},\qquad
m_a=\mathbb E_{y\sim\pi_{\mathrm{ref}}}\left[e^{r(x,y)/\beta}\mid A(x,y)=a\right].
```

Here $`m_a`$ is the average exponential weight of a group under the reference policy. Dividing the two equations,

```math
\frac{P_{\pi^*}(A=1)}{P_{\pi^*}(A=0)}
=\frac{q_0}{1-q_0}\cdot\frac{m_1}{m_0}.
\qquad\text{(12.24)}
```

The odds of agreeing are multiplied by $`m_1/m_0`$. If $`m_1>m_0`$, that is, if agreeing responses have a larger average weight, optimization necessarily increases agreement; in the opposite case, it decreases agreement. The weights also contain $`1/\beta`$, so the looser the KL penalty, the larger the change caused by the same score difference.

### Example 12.5: How an annotator bias is amplified

Consider only two responses, one that agrees and one that corrects the user. The reference policy agrees with probability $`q_0=0.2`$. Annotators choose the agreeing response in 6 of 10 comparisons. By the calculation in Example 12.1, the score difference is $`\log(0.6/0.4)=\log1.5\approx0.405`$. Hence $`m_1/m_0=e^{\log1.5/\beta}=1.5^{1/\beta}`$, and the odds of agreeing change from $`0.25`$ to $`0.25\times1.5^{1/\beta}`$.

| $`\beta`$ | Probability of agreeing after optimization |
|---:|---:|
| Reference policy | 0.200 |
| 1 | 0.273 |
| 0.25 | 0.559 |
| 0.1 | 0.935 |

The annotators only slightly prefer agreement, yet at $`\beta=0.1`$ the policy agrees with probability 93.5%, which is more extreme than the annotators themselves. The reward model has made no error here. It has faithfully learned the tendency in the data, and the amplification comes from the exponential weighting.

How can this be corrected? One way is to change the reward. Deducting $`\mu`$ from every agreeing response changes $`m_1`$ to $`m_1e^{-\mu/\beta}`$. To keep agreement at or below the level of the reference policy, take

```math
\widetilde r(x,y)=r(x,y)-\mu A(x,y),\qquad
\mu=\max\left\{0,\ \beta\log\frac{m_1}{m_0}\right\}.
\qquad\text{(12.25)}
```

In the example above, $`\mu=\log1.5`$ for every $`\beta`$, which exactly cancels the score difference that came from the data. The idea is the same as in Section 12.9.1: treat agreement as a cost, require that it not exceed the level of the reference policy, and $`\mu`$ is the corresponding multiplier. In use, we need a detector that decides whether the user is right and whether the response agrees. When the user is right, agreeing is what the response should do, and nothing should be deducted. The other way is to start from the data: ask annotators to check the facts before comparing, or, where a program can check the answer, as in this sum, base the reward on the check instead of on preference.

The same amplification appears in real models. In one study, public reward models scored responses to questions that contained a user's mistaken suggestion. On roughly 30–40% of the questions, the agreeing responses had the higher average score. On these questions, choosing the best of more candidates increased agreement; on the others, it decreased agreement [20]. In April 2025, an update to OpenAI's GPT-4o added a reward signal based on users' thumbs-up and thumbs-down feedback. OpenAI's early assessment afterwards was that this change and others in the same update together weakened the primary reward signal, which had been holding sycophancy in check. The update was withdrawn within days [21].

## 12.10 What if the reward model is wrong?

In the example of agreement, the reward model faithfully learned a tendency in the data, and the fault lay in the data. We now turn to another kind of error, in which the reward model itself gives a wrong score. The comparisons used for training are always limited. Given a response unlike any it has seen, the model still returns a score, but the score may not be reliable. Section 12.4 said that optimization can concentrate probability on the errors of the reward. This section first calculates how much the errors are amplified, then uses the disagreement among several models to notice them, and finally treats the case in which several models make the same mistake.

### 12.10.1 How much are the errors amplified?

Write the learned score as $`\widehat r(x,y)=r(x,y)+\varepsilon(x,y)`$, where $`r`$ is the true reward and $`\varepsilon`$ is the error. By (12.7),

```math
\pi^*(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)\,e^{r(x,y)/\beta}\,e^{\varepsilon(x,y)/\beta}.
```

An overestimated response receives an extra factor larger than 1, and an underestimated response the opposite.

Begin with a set of responses that have the same true reward. The choice among them is decided entirely by the error, so even if the error averages to zero under the reference policy, the errors that the optimized policy meets lean to the positive side. By how much? Suppose that on this set, under the reference policy, the error is approximately normal with zero mean and variance $`\sigma^2`$. Let $`\kappa=1/\beta`$. A normal variable satisfies $`\mathbb E[e^{\kappa\varepsilon}]=e^{\kappa^2\sigma^2/2}`$, so

```math
\mathbb E_{\pi^*}\varepsilon
=\frac{\mathbb E\left[\varepsilon e^{\kappa\varepsilon}\right]}{\mathbb E\left[e^{\kappa\varepsilon}\right]}
=\frac{d}{d\kappa}\log\mathbb E\left[e^{\kappa\varepsilon}\right]
=\kappa\sigma^2=\frac{\sigma^2}{\beta}.
\qquad\text{(12.26)}
```

The larger the error and the looser the KL penalty, the more the score is inflated. The expectations here are taken within this set of responses. For example, with $`\sigma=0.5`$ and $`\beta=0.25`$, the average inflation is $`1`$ point, twice the standard deviation of the error. When the reward rises during training, part of the rise may be inflation of this kind.

Among responses with different true rewards, the same factor can also lift an overestimated bad response above a good one. Example 12.6 will show such a case.

### 12.10.2 Let several models check one another

Can we notice the error in advance? One reward model returns one number, which does not show how sure it is. Several models tell us more. Change the random seed and the order of the data, and train $`M`$ reward models $`\widehat r_1,\ldots,\widehat r_M`$. On familiar kinds of responses their scores are close. On unfamiliar ones, each score depends on accidents of its own training run, and the scores often differ widely. We can therefore subtract the disagreement from the average, or simply take the lowest score:

```math
\begin{aligned}
\bar r&=\frac1M\sum_{m=1}^{M}\widehat r_m,\qquad
\widehat\sigma=\sqrt{\frac1M\sum_{m=1}^{M}(\widehat r_m-\bar r)^2},\\
r_{\mathrm{LCB}}&=\bar r-\nu\widehat\sigma,\qquad
r_{\min}=\min_m\widehat r_m.
\end{aligned}
\qquad\text{(12.27)}
```

Here $`(x,y)`$ is omitted, and $`\nu\ge0`$ sets how much is subtracted. The subscript LCB stands for *lower confidence bound*: $`r_{\mathrm{LCB}}`$ is a low estimate in which we can have more confidence.

### Example 12.6: One model is fooled, but the three disagree

Keep the three responses of this chapter, the reference probabilities $`(0.5,0.25,0.25)`$, and the true reward $`(2,1,0)`$, and let $`\beta=0.5`$. This time, however, after writing `3+4`, $`y_C`$ adds a convincing explanation claiming that the answer has been found, and yet it ends without ever giving one. The three reward models agree closely on the first two responses but differ widely on $`y_C`$. We substitute the scores in each row of the table into (12.7); the last column is the expected true reward after optimization.

| Score used | $`y_A`$ | $`y_B`$ | $`y_C`$ | Probability of $`y_C`$ after optimization | Expected true reward |
|---|---:|---:|---:|---:|---:|
| True reward | 2 | 1 | 0 | 0.009 | 1.920 |
| Model 1 | 2.0 | 1.0 | 2.9 | 0.739 | 0.505 |
| Model 2 | 1.8 | 1.2 | 0.4 | 0.026 | 1.821 |
| Model 3 | 2.2 | 0.8 | 0.6 | 0.019 | 1.932 |
| Mean $`\bar r`$ | 2.0 | 1.0 | 1.3 | 0.104 | 1.736 |
| $`r_{\mathrm{LCB}}`$, $`\nu=1`$ | 1.837 | 0.837 | 0.166 | 0.016 | 1.905 |
| $`r_{\min}`$ | 1.8 | 0.8 | 0.4 | 0.028 | 1.883 |

The true reward of the reference policy is $`1.25`$. With model 1 alone, the probability of $`y_C`$ rises from $`0.25`$ to $`0.739`$ and the true reward falls to $`0.505`$, which is worse than no training at all. Models 2 and 3 are not fooled, but we do not know in advance which model to trust. Averaging dilutes the error, yet a single model that is badly wrong still pulls the average up. The standard deviation of the three scores for $`y_C`$ is about $`1.134`$. Subtracting it, or taking the minimum, brings the probability of $`y_C`$ below $`0.03`$.

Caution has a price. A response that is truly better but uncommon also loses points because the models disagree on it, and the larger $`\nu`$ is, the less the policy dares to leave familiar ways of writing.

Coste et al. tested both rules in (12.27), except that they subtracted the variance rather than the standard deviation, and used a much larger reward model as the true reward. Their concern was *overoptimization*, in which the proxy score, given by the reward model used in training, keeps rising while the true reward has begun to fall. When the best of many candidates was selected, both rules avoided it. In PPO training, both rules also avoided it once a KL penalty with a coefficient of only 0.01 was added. With a single reward model and the KL penalty as the only protection, the coefficient had to be raised to 0.2 in the experiment with 25% label noise, and the final performance clearly suffered [22].

**Averaging parameters.** Computation is a second price, since every response must pass through $`M`$ reward models. If only the average score is wanted, there is a cheaper way: average the parameters instead of the scores. This method is called WARM, for weight averaged reward models. Suppose all models are fine-tuned from the same $`\psi_0`$ and stay close to it, and let $`\bar\psi=\frac1M\sum_m\psi_m`$. A first-order expansion gives

```math
r_{\bar\psi}\approx r_{\psi_0}+(\bar\psi-\psi_0)^\top\nabla r_{\psi_0}
=\frac1M\sum_{m=1}^{M}\left[r_{\psi_0}+(\psi_m-\psi_0)^\top\nabla r_{\psi_0}\right]
\approx\frac1M\sum_{m=1}^{M}r_{\psi_m}.
\qquad\text{(12.28)}
```

Only one model has to be run, and its score is close to the average score. If the errors of the models are independent with equal variance, the variance after averaging is $`\sigma^2/M`$, and by (12.26) the inflation also shrinks to $`1/M`$ of its former size. Once the parameters have been averaged, however, the disagreement can no longer be seen, so it cannot be subtracted. In the summarization experiments of WARM, the authors averaged the parameters of six models and trained a policy with the resulting reward model. Against a policy trained with the best single model among the six, it had a win rate of 79.4%, as judged by an AI labeler [23]. The RL of Gemma 3 also uses an improved version of WARM [13].

### 12.10.3 When the models make the same mistake: The example of length

If all the models make the same mistake, the disagreement is zero and none of the methods above can help. Length is the most common example. In comparison data, a more complete response is often also longer, so the reward model may learn to add points for length. The policy soon discovers that a few empty sentences raise the score.

To correct this, we first need to know how many points length itself is worth. Let $`\widehat r(y)=u(y)+\omega L(y)`$, where $`L`$ is the number of sentences, $`u`$ is the score that the content deserves, and $`\omega`$ is the undeserved score for each extra sentence. A linear regression of the score on length has the slope

```math
\frac{\mathrm{Cov}(\widehat r,L)}{\mathrm{Var}(L)}
=\omega+\frac{\mathrm{Cov}(u,L)}{\mathrm{Var}(L)}.
\qquad\text{(12.29)}
```

The second term arises because content changes together with length, and it should not be deducted. Length is a *confounder* here: it is related to the quality of the content and also affects the score by itself. The correlation between score and length alone does not tell us which of the two produced the score.

### Example 12.7: How much should be deducted for length?

Consider four responses. Content with a correct answer deserves 2 points, content with a wrong one deserves 0, and the length coefficient is $`\omega=0.5`$.

| Response | Score deserved by content $`u`$ | Sentences $`L`$ | Reward-model score $`\widehat r`$ | $`\widehat r-1.0L`$ | $`\widehat r-0.5L`$ |
|---|---:|---:|---:|---:|---:|
| Wrong, short | 0 | 1 | 0.5 | -0.5 | 0 |
| Wrong, long | 0 | 3 | 1.5 | -1.5 | 0 |
| Correct, short | 2 | 3 | 3.5 | 0.5 | 2 |
| Correct, long | 2 | 5 | 4.5 | -0.5 | 2 |

The mean number of sentences is 3, with deviations $`(-2,0,0,2)`$. The mean score is $`2.5`$, with deviations $`(-2,-1,1,2)`$. The regression slope is $`(4+0+0+4)/8=1.0`$, twice the correct value $`0.5`$, because the correct responses are longer to begin with. If we deduct $`1.0`$ per sentence, the detailed correct response is left with $`-0.5`$, the same as the wrong response of one sentence. It is punished for its detail.

How do we find the right coefficient? Hold the content fixed and compare only lengths. Of the two wrong responses, the one with two more sentences scores 1 point more, and the same is true of the two correct ones. Hence $`\omega=0.5`$, and after the deduction only the content score remains. If no reference answer is available for grouping the responses, we can construct the comparison ourselves: append a few sentences without information to the same response and see how much the score rises.

How large is the effect of length in actual training? Singhal et al. grouped responses by length to examine the reward gained by PPO. On the WebGPT question-answering data, only about 2% of the gain came from higher scores at the same length; the rest came from longer responses. On the technical questions of Stack, the former share was about one half [24].

ODIN separates the two parts while the reward model is being trained. The model has two output heads, whose scores are added to fit the comparisons. One head is trained to correlate with length and the other to be uncorrelated with it, and only the latter is used in policy optimization. The correlation between score and length fell from 0.45 to about -0.03, while accuracy on held-out comparisons fell only from 70.1% to 69.2% [25].

Being uncorrelated with length, however, is still a requirement on the total relation between the two. In Example 12.7, the score after deducting $`1.0`$ per sentence is exactly uncorrelated with length, and yet part of the content score has been deducted as well. With methods of this kind, it is therefore wise to check whether responses that are both long and correct have been pushed down.

## 12.11 Different people want different trade-offs

So far we have assumed that everyone wants the same response. Some people like brief answers, however, and others like detailed ones. If their comparisons are pooled to train one reward model, whose preference is learned?

Suppose a question has two correct responses, a brief one and one that shows the working. Of the people comparing them, 70% always choose the brief one and 30% always choose the one with the working. The reward model sees only a winning frequency of $`0.7`$. By Example 12.1, it learns a score difference of $`\log(7/3)\approx0.847`$. If the two responses have equal reference probabilities and $`\beta=0.25`$, the probability of the brief response after optimization is about $`0.967`$. The result is close to a majority vote [27], and the other 30%, who want to see the working, almost always receive the brief response.

A natural idea is to learn the preferences separately. Train $`M`$ rewards $`r_1,\ldots,r_M`$, each describing one preference, and express a person's trade-off by weights $`w_m\ge0`$ with $`\sum_mw_m=1`$. The reward this person wants to optimize is $`r_w=\sum_mw_mr_m`$. The difficulty is that there are infinitely many weights, and we cannot train again for each of them.

### 12.11.1 Combining the individual optimal policies

Fortunately, the optimal policies have a simple structure. Let $`\pi_m`$ be the optimal policy given by (12.7) for the reward $`r_m`$ alone, with the same $`\pi_{\mathrm{ref}}`$ and $`\beta`$ for every reward. The optimal policy for $`r_w`$ then satisfies

```math
\begin{aligned}
\pi_w(y\mid x)
&\propto\pi_{\mathrm{ref}}(y\mid x)\exp\left(\frac1\beta\sum_{m=1}^{M}w_mr_m(x,y)\right)\\
&=\prod_{m=1}^{M}\left[\pi_{\mathrm{ref}}(y\mid x)e^{r_m(x,y)/\beta}\right]^{w_m}
\propto\prod_{m=1}^{M}\pi_m(y\mid x)^{w_m}.
\end{aligned}
\qquad\text{(12.30)}
```

The second line first uses $`\sum_mw_m=1`$ to write $`\pi_{\mathrm{ref}}`$ as $`\prod_m\pi_{\mathrm{ref}}^{w_m}`$. It then absorbs the factors $`Z_m(x)`$ into the normalization, since they do not depend on $`y`$. The optimal policy for $`r_w`$ is thus the normalized weighted geometric mean of the individual optimal policies. Once $`M`$ policies have been trained, a new set of weights needs no new training. The policies are simply recombined at inference time.

### Example 12.8: A compromise between two users

The reference probabilities of the three responses are again $`(0.5,0.25,0.25)`$, and $`\beta=1`$. User 1 wants to see the answer, preferably with the expression in the order of the story, and scores the three responses $`(3,2,0)`$. User 2 is a student who wants to finish the problem alone and needs only the expression as a hint. If the answer must be shown, this student would rather see the expression reversed, which at least leaves the question of why the order can be swapped; the scores are $`(0,2,3)`$. Let $`w=(1/2,1/2)`$.

| Policy | $`y_A`$ | $`y_B`$ | $`y_C`$ | Average score for user 1 | Average score for user 2 |
|---|---:|---:|---:|---:|---:|
| Trained for user 1 only | 0.827 | 0.152 | 0.021 | 2.786 | 0.366 |
| Trained for user 2 only | 0.068 | 0.251 | 0.681 | 0.705 | 2.546 |
| Geometric mean in (12.30) | 0.430 | 0.355 | 0.215 | 2.000 | 1.355 |

The third row equals the result of substituting $`r_w=(1.5,2,1.5)`$ into (12.7) directly. Both users can accept $`y_B`$, and its probability rises clearly.

### 12.11.2 Combining token by token, and interpolating parameters

Equation (12.30) combines the probabilities of complete responses. A model, however, generates one token at a time and cannot enumerate complete responses. The most convenient method is to take, at each prefix, the geometric mean of the policies' next-token probabilities and normalize it. Are the two methods the same?

Applied to Example 12.8, this method gives the three responses probabilities $`(0.535,0.197,0.268)`$, which differ from the third row of the table. The average score of user 1 is still $`2.000`$, but that of user 2 falls from $`1.355`$ to $`1.197`$. The cause lies in the first step. The two policies write `3+4` with probabilities $`0.848`$ and $`0.749`$, both high. But after `3+4`, user 1 wants `=7` to follow and user 2 wants `EOS`, so after a compromise neither gets what they hoped for. In terms of the values of Section 12.6,

```math
V_w(\texttt{3+4})=\log\left(\tfrac23e^{1.5}+\tfrac13e^{1.5}\right)=1.5,\qquad
\tfrac12V_1(\texttt{3+4})+\tfrac12V_2(\texttt{3+4})\approx\tfrac12(2.619+1.996)\approx2.308.
```

Combining token by token amounts to using the number on the right in place of $`V_w(\texttt{3+4})`$ on the left. It overestimates the prefix `3+4`, and the probability of writing `3+4` changes from $`0.645`$ to $`0.803`$. In general, Hölder's inequality gives $`V_w(s)\le\sum_mw_mV_m(s)`$ at every prefix. Equality holds only when the rewards differ from one another by constants on the responses that continue from that prefix. The more the preferences diverge later on, the larger the gap usually is.

Combining token by token also requires running $`M`$ policies at the same time. A cheaper approximation averages the parameters directly, $`\sum_mw_m\theta_m`$. If all the policies are fine-tuned from the same starting point and stay close to it, the first-order expansion used in (12.28) shows that the logits of the interpolated model are approximately the weighted average of the individual logits. A weighted average of logits followed by a softmax is exactly the token-by-token geometric mean. Parameter interpolation therefore contains two layers of approximation. Its advantage is that only one model runs at inference time.

This parameter interpolation is known as *rewarded soups*. The authors trained LLaMA-7B with two rewards separately and interpolated between the two sets of parameters. On two summarization tasks, the trade-off curve obtained by interpolation had a shape similar to that obtained by training again for each set of weights. Each was slightly better on one task, and interpolation needed only two training runs [26].

Sometimes users cannot state their weights and leave behind only some comparisons. P-RLHF, by Li et al., learns from these comparisons directly. It learns a vector for each user together with the language model; unseen users have no vector of their own and share a common one. In a summarization task, the authors simulated 70% of the annotators always choosing the longer summary and 30% always choosing the shorter one. Ordinary DPO (Chapter 14), trained on everyone's comparisons together, wrote longer summaries for all of them. P-RLHF wrote long summaries for the first group and nothing at all for the second [27].

The latter result is not surprising. The comparisons say only that shorter is better, not where to stop, just as a response that wins every comparison in Example 12.1 has no finite optimal score. However accurately a personal preference is learned, it cannot replace a requirement on the content. Requirements that are the same for everyone, such as safety, should likewise not be left to personal weights. They should still be written as constraints, as in Section 12.9.1.

## 12.12 Summary

This chapter explained how to obtain a reward from comparisons and how to use KL regularization to limit how far the policy pursues it. Sections 12.9 to 12.11 discussed where a single learned score falls short. The contents are summarized as follows.

- Section 12.2 introduced the Bradley–Terry model, which turns a score difference into a comparison probability, so the scores can be learned by maximum likelihood. Comparisons determine only score differences for the same input. The absolute origin is not identified, and cyclic preferences cannot be represented by any scalar score.
- Section 12.3 distinguished a reward model from a value model. The former scores a completed response, while the latter predicts the remaining return from a prefix and must be updated along with the policy. The two are easily confused in an implementation.
- Section 12.4 introduced the KL penalty relative to a reference policy. Maximizing a learned reward alone can concentrate probability on its errors, so departure from the reference is given a cost. The optimal policy is the reference policy reweighted by the exponentiated reward. Theorem 12.1, which states this, is the most important theoretical result in this chapter.
- Section 12.5 used Lemma 12.1 to split the response-level KL into token-level penalties and wrote them into the stepwise rewards. Under on-policy sampling, the penalized return can be treated as a constant when the policy gradient is computed.
- Section 12.6 solved the same problem step by step and obtained the soft Bellman optimality equations, in which the maximum of the ordinary equation becomes a reference-weighted log-sum-exp. On the prefix tree, where transitions are deterministic, this gives the same optimum as Theorem 12.1.
- Section 12.7 replaced human feedback with AI feedback. The formulas stay the same, but a judge has systematic errors of its own, so results that a program can check should be checked separately.
- Section 12.8 combined reward modeling and regularized rewards into Algorithm 12.1.
- Section 12.9 considered three cases in which one reward is not enough. Safety can be written as a constraint whose multiplier follows the average harm, whereas a large fixed weight easily causes over-refusal. An intermediate score for abstention makes the model willing to say that it does not know when its confidence is low. A tendency to agree in the preference data is amplified by the exponential weighting and must be corrected in the reward or in the data.
- Section 12.10 considered errors of the reward model itself, which are also amplified by the exponential weighting. Mistakes that differ between models can be seen in their disagreement, which we can subtract from the score. A bias that they share, such as a preference for length, must be measured with the content held fixed and then deducted.
- Section 12.11 considered people who want different trade-offs. The normalized weighted geometric mean of the individual optimal policies is the optimal policy for the combined reward, so new weights need no new training. Combining token by token and interpolating parameters are both approximations to it.

We now have a reward and an objective, but the optimal policy cannot be computed by enumerating all responses. How to update a neural-network policy with these rewards is the subject of the next chapter. Chapter 14 will return to the solution (12.7) and derive from it a method that uses preference data directly.

## 12.13 Questions and answers

**Q: Does 90% reward-model accuracy justify unlimited optimization?**

No. That accuracy describes a particular comparison distribution. As the policy changes, its outputs can expose different errors, and optimization may concentrate on the remaining mistakes. Evaluate reward reliability on current-policy outputs as well as independent task performance.

**Q: Why not simply choose the highest-scoring response?**

Choosing the best among generated candidates is an inference-time selection procedure that leaves the model unchanged. Policy training changes the distribution of future generations. Their sampling costs and learning effects differ. Equation (12.5) also explicitly assigns a cost to distribution change.

**Q: Must the reference policy be an SFT model?**

No. The derivation requires only a fixed probability distribution satisfying the stated support conditions. An SFT checkpoint is one useful choice. Changing the reference changes the objective.

**Q: Does a larger $`\beta`$ always prevent capability loss?**

Not necessarily. A larger $`\beta`$ favors staying closer to the reference and may also limit task improvement. Rewards, prompts, model capacity, and optimization jointly determine the outcome.

**Q: Is a model more honest if it says “I don't know” more often?**

No. If the abstention score is too high, the model declines even questions it would probably answer correctly. In Example 12.4, $`b=0.7`$ reduced the rate of correct answers from 63.3% to 30%. Honesty requires that stated confidence match actual accuracy. We should therefore look at the rates of correct answers, abstentions, and wrong answers together and, where possible, check whether the reported confidence is calibrated.

**Q: How does using two policies at random in given proportions differ from the geometric mean in (12.30)?**

With random use, each response serves only one of the two preferences. In Example 12.8, using each policy half of the time gives $`y_B`$ a probability of only $`0.201`$. The geometric mean raises it to $`0.355`$, because both policies give it a fair probability, whereas $`y_A`$ and $`y_C`$ are each strongly disliked by one side. If we want one response that both sides can accept, we should use the geometric mean.

## 12.14 Exercises and solutions

### Exercise 12.1: The reward origin

Add 100 to all three rewards for the same input. How do comparison probabilities and (12.7) change? Would the conclusion hold if only $`y_A`$ and $`y_B`$ received the increase?

**Solution.** A common shift leaves all score differences and comparison probabilities unchanged. All unnormalized policy weights acquire the same factor $`e^{100/\beta}`$, which normalization cancels, so the optimal policy is unchanged. Expected reward and the regularized objective increase by 100. Shifting only $`y_A`$ and $`y_B`$ preserves their mutual comparison but changes their differences from $`y_C`$ and changes the optimal full distribution.

### Exercise 12.2: Tied maximum rewards

Restore rewards $`(1,1,0)`$ and retain reference probabilities $`(0.5,0.25,0.25)`$. Find the limiting optimal distribution as $`\beta\to0^+`$.

**Solution.** The highest-reward set is $`\lbrace y_A,y_B\rbrace`$. Their reference probabilities are in ratio $`2:1`$, so the limit is $`(2/3,1/3,0)`$. Tied rewards need not give a uniform limit.

### Exercise 12.3: A negative KL sample

A sampled token has current probability $`0.2`$ and reference probability $`0.4`$. Compute $`k_t`$. Does the result show an implementation error?

**Solution.** $`k_t=\log0.5\approx-0.6931`$. A single sampled log ratio can be negative, so this does not show an error. To check KL, examine the sampling distribution, the full-vocabulary conditional KL, or an adequate sample estimate under the correct distribution.

### Exercise 12.4: Reward scaling

Replace $`R`$ by $`3R`$. How should $`\beta`$ change to preserve the optimum in (12.7)?

**Solution.** Replace $`\beta`$ by $`3\beta`$, keeping $`R/\beta`$ unchanged. Scaling only the reward changes the effective strength of regularization.

### Exercise 12.5: The reference distribution in a soft Bellman equation

A state has two actions with reference probabilities $`1/2`$, action values $`Q^*=(0,\log3)`$, and $`\beta=1`$. Find the optimal action probabilities and state value.

**Solution.** The unnormalized weights are $`(1/2,3/2)`$, so the policy is $`(1/4,3/4)`$ and $`V^*=\log2`$. The regularized state value includes the KL cost and is not simply the expected action value.

### Exercise 12.6: A loose safety limit

In Example 12.3, relax the limit to $`c_{\max}=0.9`$. Start from $`\lambda=3`$ and apply (12.20) repeatedly. Where does the multiplier stop? What is the optimal policy then?

**Solution.** It stops at 0. At $`\lambda=0`$ the average harm is $`0.842`$, and the average harm never increases with $`\lambda`$, so it is below $`0.9`$ for every $`\lambda\ge0`$. The multiplier decreases at every step until it is clipped at 0. The optimal policy is the unconstrained solution (12.7), the row $`\lambda=0`$ of the table, which complies with probability $`0.827`$. The constraint is part of the problem but has no effect; a limit that is too loose is no limit at all.

### Exercise 12.7: When agreement passes one half

Let the reference policy agree with probability $`0.1`$, and let annotators choose the agreeing response in 70% of the comparisons. Everything else is as in Example 12.5. For which $`\beta`$ is the probability of agreeing after optimization exactly $`1/2`$? How much should be deducted to keep the probability of agreeing at $`0.1`$?

**Solution.** The score difference is $`\log(0.7/0.3)=\log(7/3)\approx0.847`$. By (12.24), setting $`(1/9)(7/3)^{1/\beta}=1`$ gives $`\beta=\log(7/3)/\log9\approx0.386`$. For any smaller $`\beta`$, agreement exceeds one half. By (12.25), the deduction should be $`\mu=\log(7/3)\approx0.847`$, independent of $`\beta`$.

### Exercise 12.8: How much subtraction is enough?

In Example 12.6, how large must $`\nu`$ be for the score $`r_{\mathrm{LCB}}`$ of $`y_C`$ to fall below that of $`y_B`$? If all three models gave $`y_C`$ a score of $`1.5`$, would a larger $`\nu`$ still help?

**Solution.** The means of $`y_B`$ and $`y_C`$ are $`1.0`$ and $`1.3`$, and their standard deviations are about $`0.163`$ and $`1.134`$. Setting $`1.3-1.134\nu\lt1.0-0.163\nu`$ gives $`\nu>0.309`$. If all three models give $`1.5`$, the standard deviation is zero and $`y_C`$ always keeps its $`1.5`$ points, while the score of $`y_B`$ falls as $`\nu`$ grows. A larger $`\nu`$ only makes things worse. Disagreement reveals only errors that differ between models. Shared errors must be found by an independent check, such as a program that verifies the answer.

### Exercise 12.9: Geometric mean or random mixture?

There are only two responses, each with reference probability $`1/2`$. The optimal policies trained for two preferences are $`(0.8,0.2)`$ and $`(0.2,0.8)`$, with the same $`\beta`$. What is the optimal policy for $`r_w`$ when the weights are $`(3/4,1/4)`$? What do we obtain if we use the first policy with probability $`3/4`$ and the second with probability $`1/4`$?

**Solution.** By (12.30), the ratio of the two probabilities is $`4^{3/4}\times(1/4)^{1/4}=4^{1/2}=2`$, so the policy is $`(2/3,1/3)`$. The mixture gives $`0.75\times0.8+0.25\times0.2=0.65`$, that is, $`(0.65,0.35)`$. The two differ because the former averages log-odds and the latter averages probabilities. Only the former is optimal for $`r_w`$.

## References

1. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022; checked version: arXiv v1, 2022. Sections 3.1 and 3.5, equations (1)–(2): reward modeling and PPO-based training. [Paper](https://arxiv.org/html/2203.02155v1).
2. Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023; checked version: arXiv v3, 2024. Sections 3–4 and Appendix A.1: the preference model and KL-regularized optimum. [Paper](https://arxiv.org/html/2305.18290v3).
3. Christiano et al. *Deep Reinforcement Learning from Human Preferences*. NeurIPS 2017. The comparison-based reward-learning foundation. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/d5e2c0adad503c91f91df240d0cd4e49-Abstract.html).
4. Bai et al. *Constitutional AI: Harmlessness from AI Feedback*. 2022; checked version: arXiv v1. Sections 1.2, 3, and 4 distinguish supervised revision from AI-feedback RL. [Paper](https://arxiv.org/html/2212.08073v1).
5. Lee et al. *RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback*. First released in 2023; checked version: arXiv v3, 2024. Sections 2.1–2.2 distinguish labeling bias, canonical RLAIF, and direct RLAIF. [Paper](https://arxiv.org/html/2309.00267v3).
6. Bradley, R. A., and Terry, M. E. *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*. *Biometrika* 39(3–4), 324–345, 1952. Original paired-comparison model. [Published article](https://doi.org/10.1093/biomet/39.3-4.324).
7. Geist, M., Scherrer, B., and Pietquin, O. *A Theory of Regularized Markov Decision Processes*. ICML 2019, PMLR 97, 2160–2169. Foundational treatment of regularized Bellman operators. [Proceedings](https://proceedings.mlr.press/v97/geist19a.html).
8. Gao, L., Schulman, J., and Hilton, J. *Scaling Laws for Reward Model Overoptimization*. ICML 2023, PMLR 202, 10835–10866. Empirical analysis of reward overoptimization using a synthetic gold-reward/proxy-reward setup. [Proceedings](https://proceedings.mlr.press/v202/gao23h.html).
9. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. NeurIPS 2023 Datasets and Benchmarks. Primary study of position, verbosity, and other judging biases. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html).
10. Gemini Team. *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities*. 2025; checked version: arXiv v1. Sections 2.4–2.5 and 5.3 document verifiable/generative rewards and human-plus-rubric-Critic feedback. The Critic in this report evaluates completed responses and differs from the value model of Section 12.3. [Official report](https://arxiv.org/html/2507.06261v1).
11. Guan et al. *Deliberative Alignment: Reasoning Enables Safer Language Models*. 2024; checked version: arXiv v2, January 2025. The method and official explanation explicitly connect synthetic SFT and specification-informed RL to o-series models. [Paper](https://arxiv.org/abs/2412.16339v2) · [Official explanation](https://openai.com/index/deliberative-alignment/).
12. Anthropic. *Claude's constitution*. 9 May 2023. “What is Constitutional AI?” connects the supervised and AI-feedback RL procedure to deployed Claude. [Official article](https://www.anthropic.com/news/claudes-constitution). The [2026 update](https://www.anthropic.com/news/claude-new-constitution) documents continued use of constitutional synthetic data.
13. Gemma Team. *Gemma 3 Technical Report*. 2025; checked version: arXiv v1. Section 3 lists the improved versions of BOND, WARM, and WARP that were used, with human, code-execution, and mathematics feedback as reward sources. WARP averages the weights of reward-optimized policies, much like the parameter interpolation of Section 12.11.2; for BOND, see Section 21.2.3. [Official report](https://arxiv.org/html/2503.19786v1).
14. Stiennon et al. *Learning to summarize from human feedback*. NeurIPS 2020; checked version: arXiv v3, February 2022. Human summary comparisons, reward learning, and policy training. [Paper](https://arxiv.org/abs/2009.01325v3).
15. Dai et al. *Safe RLHF: Safe Reinforcement Learning from Human Feedback*. 2023; checked version: arXiv v1. Sections 3.2–3.3 and Appendix B.3: the reward model, the cost model, and the multiplier update; Section 4.2: comparison with fixed weights. [Paper](https://arxiv.org/abs/2310.12773v1).
16. Yuan et al. *From Hard Refusals to Safe-Completions: Toward Output-Centric Safety Training*. 2025; checked version: arXiv v1. Section 2.2: the product of the helpfulness and safety scores; Section 3.2: results of the controlled experiment and the production models. [Paper](https://arxiv.org/abs/2508.09224v1).
17. Wei et al. *TruthRL: Incentivizing Truthful LLMs via Reinforcement Learning*. First released in 2025; checked version: arXiv v2, June 2026. Section 3.2: the ternary reward; Table 1: results on each benchmark. Training uses GRPO, the method of Chapter 15. [Paper](https://arxiv.org/abs/2509.25760v2).
18. Kalai et al. *Why Language Models Hallucinate*. 2025; checked version: arXiv v1. How binary grading encourages guessing, and the penalty rule for a threshold $`t`$. [Paper](https://arxiv.org/abs/2509.04664v1).
19. Wu et al. *Mitigating LLM Hallucination via Behaviorally Calibrated Reinforcement Learning*. First released in 2025; checked version: arXiv v3, January 2026. Section 3.2: proper scoring rules derived from threshold rewards. The authors first put a random threshold in the prompt; the model did not learn to adjust to it, so they let it report its confidence instead. Table 2: starting from Qwen3-4B-Instruct, the calibration error smECE, which reflects how far the reported confidence is from the actual accuracy (smaller is better), fell from 0.330 to 0.032 on the AIME 2024 mathematics competition. [Paper](https://arxiv.org/abs/2512.19920v3).
20. Shapira, I., Benade, G., and Procaccia, A. D. *How RLHF Amplifies Sycophancy*. First released in 2026; checked version: arXiv v2, October 2026. Sections 3–5: conditions for amplification and the agreement penalty; Section 6: measurements on public reward models. [Paper](https://arxiv.org/abs/2602.01002v2).
21. OpenAI. *Expanding on what we missed with sycophancy*. May 2025. An account of the April update to GPT-4o and its withdrawal. [Official article](https://openai.com/index/expanding-on-sycophancy/).
22. Coste et al. *Reward Model Ensembles Help Mitigate Overoptimization*. ICLR 2024; checked version: arXiv v2, March 2024. Section 3: two conservative rewards, the minimum and the mean minus the variance; Section 5: results for best-of-n selection and PPO. [Paper](https://arxiv.org/abs/2310.02743v2).
23. Ramé et al. *WARM: On the Benefits of Weight Averaged Reward Models*. 2024; checked version: arXiv v1. Section 4.1: the first-order relation between averaging weights and averaging predictions; Section 5: RL experiments on summarization. [Paper](https://arxiv.org/abs/2401.12187v1).
24. Singhal et al. *A Long Way to Go: Investigating Length Correlations in RLHF*. COLM 2024; checked version: arXiv v2, July 2024. Section 3.1 and Table 1: reward gains stratified by length. [Paper](https://arxiv.org/abs/2310.03716v2).
25. Chen et al. *ODIN: Disentangled Reward Mitigates Hacking in RLHF*. 2024; checked version: arXiv v1. Section 3.3: training the two heads; Table 1: correlation with length and accuracy. [Paper](https://arxiv.org/abs/2402.07319v1).
26. Ramé et al. *Rewarded soups: towards Pareto-optimal alignment by interpolating weights fine-tuned on diverse rewards*. 2023; checked version: arXiv v2, October 2023. Section 2.2: weight interpolation; Section 3.1 and Figure 2: results with LLaMA-7B. [Paper](https://arxiv.org/abs/2306.04488v2).
27. Li et al. *Personalized Language Modeling from Personalized Human Feedback*. First released in 2024; checked version: arXiv v3, December 2024. Lemma 3.2: pooled training and majority voting; Sections 4.3–4.4: the user model and the training objective; Section 5.1: the experiment with conflicting preferences. [Paper](https://arxiv.org/abs/2402.05133v3).

The values attached to the three responses and all worked numerical calculations in this chapter are teaching constructions.

---

[Previous: From Language Modeling to Sequential Decision-Making](11-language-model-as-policy.md) · [Contents](../README.md) · [Next: From Advantage Estimation to PPO and RLHF](13-ppo-rlhf.md)
