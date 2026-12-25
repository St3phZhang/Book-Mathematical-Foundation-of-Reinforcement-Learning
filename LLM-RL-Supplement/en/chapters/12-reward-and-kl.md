# Chapter 12: From Preferences to Rewards and KL Regularization

> In Chapter 11, a verifier supplied the reward. For many language tasks, what we can collect is instead a comparison between two responses. This chapter shows how to turn such comparisons into a trainable reward model, why a reference policy is needed when optimizing that reward, what the optimal response distribution is under KL regularization, and how this result is carried over to token-by-token decisions. Readers should be familiar with the policy representation in Chapter 11 and the value functions and Bellman equations in Chapters 2–3 of the original book.

## 12.1 Why do we need another evaluation criterion?

Chapter 11 expressed a response probability as

```math
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\qquad s_t=(x,a_{\lt t}).
```

In supervised fine-tuning, a target response is supplied and its probability is increased. A task often provides a different kind of information as well: both responses are valid, but one is preferred. For example, both `R D STOP` and `D R STOP` reach the goal, and a user may prefer the first because of a route constraint. Such a comparison says only which response is better. It does not specify a unique correct token at every position.

We retain the three responses but introduce a new reward.

| Response | Commands | Basic task success | Route-preference reward in this chapter |
|---|---|---:|---:|
| $`y_A`$ | `R D STOP` | 1 | 2 |
| $`y_B`$ | `D R STOP` | 1 | 1 |
| $`y_C`$ | `R STOP` | 0 | 0 |

The final column defines the teaching reward $`R=(2,1,0)`$, replacing the success reward $`(1,1,0)`$ from Chapter 11. This change lets us distinguish task completion from a preferred way of completing the task. All numerical results below are computed on these three responses.

The rest of the chapter is organized around two questions.

1. Can response comparisons be used to learn a scalar function $`r_\psi(x,y)`$ that describes preferences?
2. Once that function is learned, should the policy increase the probabilities of high-scoring responses without restriction?

The first question leads to reward modeling (Sections 12.2 and 12.3). The second leads to KL regularization (Sections 12.4 to 12.6). Section 12.7 then considers what changes when the comparisons come from AI. An RLHF pipeline connects both components to policy optimization; InstructGPT provides a documented example [1].

Learning a reward from comparisons and then using it to train a policy has earlier origins: Christiano et al. learned rewards from comparisons of behavior segments, and Stiennon et al. applied the comparison–reward–policy sequence to language summarization [3,14].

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

If $`d`$ is small or negative, the model has not explained the comparison well, and the update strongly increases the score difference. If $`d`$ is already large, the gradient from the same observation becomes smaller. Implementations can evaluate the loss as `softplus(-d)` to avoid directly exponentiating large numbers.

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

Equation (12.2) would require $`r_A>r_B`$, $`r_B>r_C`$, and $`r_C>r_A`$, a contradiction. A larger reward network does not remove this restriction. Conflicting groups of annotators, changing evaluation criteria, or cyclic preferences may require a richer feedback model.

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

We turn to the second question: once we have a reward, can we simply maximize it? If we maximize only $`\mathbb E_{y\sim\pi}[r_\psi(x,y)]`$, an optimal distribution over a finite response set places all its probability on highest-scoring responses. For real language tasks, a learned reward is only an approximation on limited data. Optimization can concentrate probability on its errors. Empirical studies of reward overoptimization illustrate this failure mode; their particular scaling laws depend on the experimental setting [8].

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

Equation (12.5) can also be obtained as a Lagrangian for maximizing reward subject to a KL constraint. That problem, however, prescribes a threshold, and the matching $`\beta`$ must be found by solving the dual problem; it cannot be chosen arbitrarily.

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
\boxed{
\pi^*(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)\exp(R(x,y)/\beta)}{Z(x)},
\quad
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(R(x,y)/\beta).
}
\qquad\text{(12.7)}
```

The result is intuitive: the optimal policy starts from the reference policy and reweights it by $`\exp(R/\beta)`$. Our assumptions make every probability positive, consistent with the interior calculation. The solution also beats boundary distributions and is therefore globally optimal. We state the result as a theorem.

**Theorem 12.1 (Optimal policy under KL regularization).** Suppose that the response set is finite, the reference probabilities are strictly positive, the rewards are finite, and $`\beta>0`$. Then the policy in (12.7) is the unique maximizer of (12.5), and for each input $`x`$ the optimal objective value is $`\beta\log Z(x)`$.

The proof is given in the optional block below. For many readers, it is sufficient to be familiar with the theorem. The optimization here is over all response distributions [2]. An actual neural network may not represent $`\pi^*`$ exactly, and gradient optimization need not find the best member of its model family.

---

**Optional: Proof of Theorem 12.1**

Equation (12.7) implies $`\log\pi^*(y)=\log q_y+R_y/\beta-\log Z`$. Thus,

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

The KL above is computed for a whole response, while the model generates one token at a time, so we need to split it across positions. Autoregressive factorization gives

```math
\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
=\sum_{t=1}^{T}
\log\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(12.8)}
```

Denote the term indexed by $`t`$ by $`k_t`$. Taking expectation over current-policy responses yields the KL chain rule:

```math
\begin{aligned}
D_{\mathrm{KL}}\big(\pi_\theta(y\mid x)\|\pi_{\mathrm{ref}}(y\mid x)\big)
&=\mathbb E_{y\sim\pi_\theta}\left[\sum_t k_t\right]\\
&=\sum_{t=1}^{H}\sum_s d_{\theta,t}(s\mid x)
D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)\big).
\end{aligned}
\qquad\text{(12.9)}
```

Here $`d_{\theta,t}(s\mid x)=P_{\pi_\theta}(T\ge t,s_t=s\mid x)`$ is the probability that generation is still active and its prefix is $`s`$. Its sum over $`s`$ is $`P(T\ge t\mid x)`$, which may be smaller than 1 because the response may already have ended. Equation (12.9) uses a finite horizon, includes generated EOS actions, and treats all post-termination terms as zero. Both policies use the same deterministic budget rule for truncation.

Note that the prefix weights are determined by the current policy. Averaging uncorrected samples from a different behavior policy generally does not give an unbiased estimate of current-policy response KL.

**Checking the chain rule on the grid.** Keep the reference distribution $`(0.5,0.25,0.25)`$ and consider a current policy $`(0.6,0.25,0.15)`$. Both choose `R` first with probability $`0.75`$, so the root KL is zero. After `R`, the current probabilities of `D` and `STOP` are $`(0.8,0.2)`$, while the reference probabilities are $`(2/3,1/3)`$. All other decisions are deterministic. Consequently,

```math
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
=0.75\left[0.8\log\frac{0.8}{2/3}
+0.2\log\frac{0.2}{1/3}\right]
\approx0.032769.
```

The direct response calculation is $`0.6\log(0.6/0.5)+0.25\log1+0.15\log(0.15/0.25)`$, with the same value. The factor $`0.75`$ is necessary: the conditional KL at prefix `R` is paid only when that prefix is reached. Chapters 13 and 14 will examine this same candidate policy using different update objectives.

**A sample can be negative.** If a sampled token has lower current probability than reference probability, then $`k_t\lt0`$. This does not violate nonnegativity of KL, which is a property of the correctly weighted expectation.

With $`k_t`$ we can write the penalty into the reward at each step. For a terminal task reward, define

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}R(x,y)-\beta k_t.
\qquad\text{(12.10)}
```

With $`\gamma=1`$, the trajectory return is $`R(x,y)-\beta\sum_tk_t`$. Chapter 13 uses these stepwise rewards to estimate advantages. The penalty only makes departure from the reference costly; errors in the reward model itself remain.

One question raised in Chapter 11 remains: $`k_t`$ contains the parameters of the current policy, so can we still treat the reward as a constant when differentiating? The optional derivation below shows that we can under on-policy sampling.

---

**Optional: Differentiating an objective whose sampled reward depends on the policy**

Fix $`x`$, the task reward $`R`$, and the reference policy. Let
$`k_\theta(y)=\log(\pi_\theta(y)/\pi_{\mathrm{ref}}(y))`$. Differentiating both the sampling distribution and the integrand gives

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

This has the same form as (12.6), with responses replaced by actions and rewards by action values. We therefore obtain directly

```math
\boxed{
V^*(s)=\beta\log\sum_a\pi_{\mathrm{ref}}(a\mid s)e^{Q^*(s,a)/\beta},
\quad
\pi^*(a\mid s)=\pi_{\mathrm{ref}}(a\mid s)e^{(Q^*(s,a)-V^*(s))/\beta}.
}
\qquad\text{(12.12)}
```

Equations (12.11)–(12.12) are the soft Bellman optimality equations for this setting, a finite-horizon, undiscounted form of regularized dynamic programming [7]. The ordinary Bellman optimality equation takes the largest action value. KL regularization replaces that maximum with a reference-weighted log-sum-exp.

The policy obtained from these stepwise decisions should agree with the optimal distribution that (12.7) gives directly over responses. We check this on the prefix tree.

### Example 12.2: Recovering the same optimal distribution on the prefix tree

The response-level reference probabilities are $`(0.5,0.25,0.25)`$. Thus the first-step reference probabilities are $`0.75`$ for `R` and $`0.25`$ for `D`. After `R`, the reference probabilities of `D` and `STOP` are $`2/3`$ and $`1/3`$. All other continuations are deterministic.

Let $`\beta=1`$ and compute backward. After prefix `R`, continuing with `D` eventually receives reward 2, while stopping receives 0. Hence

```math
V^*(R)=\log\left(\tfrac23e^2+\tfrac13e^0\right)\approx1.660011.
```

After prefix `D`, the only path reaches $`y_B`$, so $`V^*(D)=1`$. At the root,

```math
\pi^*(R)=
\frac{0.75e^{1.660011}}{0.75e^{1.660011}+0.25e^1}
\approx0.853037.
```

Furthermore, $`\pi^*(D\mid R)\approx0.936621`$. Therefore,

```math
\pi^*(y_A)=0.853037\times0.936621\approx0.798973,
```

which agrees with the response-level solution (12.7).

The two calculations agree because the transitions of this tree are deterministic: choosing the actions chooses the whole response. An agent interacting with a stochastic environment cannot choose the environment's transition probabilities, so complete environment trajectories cannot be treated as freely selectable responses to which (12.7) applies. Chapter 19 develops the appropriate interaction model.

## 12.7 What changes when feedback comes from AI?

The H in RLHF identifies human feedback. If another model supplies the comparisons, the same loss (12.3) can train a reward model, and the same objective (12.5) can train the policy. This is one form of reinforcement learning from AI feedback, or RLAIF. The formulas stay the same; what we need to reconsider is how the feedback is obtained and where it can be trusted.

### 12.7.1 Documented training uses

AI feedback can enter a training pipeline at different points. Constitutional AI uses it twice. The model first revises responses according to a set of principles, and the revisions are used for supervised learning; AI comparisons then train a preference model for RL [4]. Anthropic documents its use in Claude [12]. In the original recipe, AI replaces only the harmlessness labels: helpfulness comparisons still come from humans, and humans also choose the constitution.

OpenAI's deliberative alignment likewise has a supervised step and an RL step, both built around the same specification. Synthetic examples first teach specification-aware reasoning through SFT, and a specification-informed reward model then guides RL for the o-series [11]. The specification influences both data and reward, but the two steps follow different learning rules: SFT increases the likelihood of supplied reasoning-and-answer examples, whereas RL evaluates the policy's own samples.

Gemini 2.5 combines several kinds of feedback. Besides reward models trained on human preferences, it uses a prompted Critic that grades against rubrics, as well as verifiable and generative model rewards [10]. This *Critic* evaluates completed responses and should not be confused with the value model in Section 12.3. Such a generative evaluator can produce a verdict directly or supply comparisons for training a reward model or for DPO [5].

### 12.7.2 From a generated judgment to a reward

A generative evaluator outputs text. How does that become a reward for training? Consider a new teaching objective for the grid: reach the goal and explain the route clearly. Let $`e`$ be an execution record produced by the grid simulator, and let $`u`$ state the explanation rubric. An evaluator reads $`(x,y,e,u)`$, writes an assessment $`c`$, and then gives a binary verdict $`v`$. This defines a bounded score:

```math
p_\psi(x,y,e,u)
=\sum_c q_\psi(c\mid x,y,e,u)
q_\psi(v=\mathrm{yes}\mid x,y,e,u,c).
\qquad\text{(12.13)}
```

This is the evaluator's probability of a positive verdict, marginalizing its generated assessment. It is not the same as the probability that the answer is truly good. In practice, we can sample several assessments and average their conditional verdict probabilities, or average sampled binary verdicts directly. Both add evaluation cost, and the evaluator's systematic errors survive averaging.

Next, combine this score with the execution result into one reward. For this example, choose

```math
R_{\mathrm{mix}}(x,y)=R_{\mathrm{exec}}(x,y)+0.25p_\psi(x,y,e,u).
\qquad\text{(12.14)}
```

The coefficients are chosen for teaching.

| Response action | Independent execution reward | Evaluator's explanation score | Mixed reward |
|---|---:|---:|---:|
| $`y_A`$: `R D STOP`, with a clear explanation | 1 | 0.8 | 1.20 |
| $`y_B`$: `D R STOP`, with a less clear explanation | 1 | 0.6 | 1.15 |
| $`y_C`$: `R STOP`, with a persuasive but false success claim | 0 | 0.9 | 0.225 |

The evaluator believed the claim in $`y_C`$ and scored it 0.9, yet $`y_C`$ still has the lowest mixed reward. The reason is that execution is checked separately, and the explanation term, however high, cannot outweigh one unit of execution success. As long as the execution check is correct and the weighting is suitable, this separation blocks such misjudgments.

Such a score can be used in two ways. One is to freeze the evaluator and use $`R_{\mathrm{mix}}`$ as a terminal reward in (12.5). The other is to compare candidates under a declared rule and store preference pairs for (12.3) or Chapter 14. In the second case, note that a scalar score is not a calibrated Bradley–Terry logit, that converting scores into hard pairs discards uncertainty, and that ties and invalid judgments need explicit handling. In either case, the environment record must be supplied by the checker, not by a response's own claim of passing a test.

How is the evaluator itself trained? Treat it as a policy too, whose actions are the assessment and the verdict. Take examples whose correct verdict $`v^*`$ is known, for instance from reference answers or human labels, let the evaluator write $`(c,v)`$, and give 1 for a correct verdict and 0 otherwise:

```math
R_{\mathrm{judge}}(c,v)=\mathbf1\{v=v^*\}.
\qquad\text{(12.15)}
```

Then update $`\psi`$ by a policy gradient as in (11.11). This reward looks only at the final verdict: a wrong reason followed by a verdict that happens to be right also earns 1. The quality of the assessment must therefore be checked separately, a point to which Section 17.3.4 returns.

### 12.7.3 Conditions and limits

As the example shows, a judge can rely only on the evidence supplied to it. A coherent assessment cannot establish a hidden fact, run an omitted test, or prove every intermediate reasoning step. AI judgments can also depend on presentation order and verbosity [5,9]. Useful controls include reversing pair order, checking current-policy outputs with independent humans or program tests, and tracking judge errors separately from policy reward. Chapter 23 develops the evaluation loop.

The Gemma 3 report gives an example of combining several kinds of feedback. Its RL is based on improved versions of BOND, WARM, and WARP, with human, code-execution, and mathematics feedback [13]. Two further kinds of averaging appear here: WARM averages reward-model weights, and WARP averages the weights of reward-optimized policies, whereas (12.13) averages an evaluator's verdicts. BOND instead moves the policy toward the distribution obtained by choosing the best of several candidates; Chapter 21 explains the selection and distillation principles behind it.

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

## 12.9 Summary

This chapter explained how to obtain a reward from comparisons and how to use KL regularization to limit how far the policy pursues it. The contents are summarized as follows.

- Section 12.2 introduced the Bradley–Terry model, which turns a score difference into a comparison probability, so the scores can be learned by maximum likelihood. Comparisons determine only score differences for the same input. The absolute origin is not identified, and cyclic preferences cannot be represented by any scalar score.
- Section 12.3 distinguished a reward model from a value model. The former scores a completed response, while the latter predicts the remaining return from a prefix and must be updated along with the policy. The two are easily confused in an implementation.
- Section 12.4 introduced the KL penalty relative to a reference policy. Maximizing a learned reward alone can concentrate probability on its errors, so departure from the reference is given a cost. The optimal policy is the reference policy reweighted by the exponentiated reward. Theorem 12.1, which states this, is the most important theoretical result in this chapter.
- Section 12.5 split the response-level KL into token-level penalties and wrote them into the stepwise rewards. Under on-policy sampling, the penalized return can be treated as a constant when the policy gradient is computed.
- Section 12.6 solved the same problem step by step and obtained the soft Bellman optimality equations, in which the maximum of the ordinary equation becomes a reference-weighted log-sum-exp. On the prefix tree, where transitions are deterministic, this gives the same optimum as Theorem 12.1.
- Section 12.7 replaced human feedback with AI feedback. The formulas stay the same, but a judge has systematic errors of its own, so results that can be checked by execution should be checked separately.
- Section 12.8 combined reward modeling and regularized rewards into Algorithm 12.1.

We now have a reward and an objective, but the optimal policy cannot be computed by enumerating all responses. How to update a neural-network policy with these rewards is the subject of the next chapter. Chapter 14 will return to the solution (12.7) and derive from it a method that uses preference data directly.

## 12.10 Questions and answers

**Q: Does 90% reward-model accuracy justify unlimited optimization?**

No. That accuracy describes a particular comparison distribution. As the policy changes, its outputs can expose different errors, and optimization may concentrate on the remaining mistakes. Evaluate reward reliability on current-policy outputs as well as independent task performance.

**Q: Why not simply choose the highest-scoring response?**

Choosing the best among generated candidates is an inference-time selection procedure that leaves the model unchanged. Policy training changes the distribution of future generations. Their sampling costs and learning effects differ. Equation (12.5) also explicitly assigns a cost to distribution change.

**Q: Must the reference policy be an SFT model?**

No. The derivation requires only a fixed probability distribution satisfying the stated support conditions. An SFT checkpoint is one useful choice. Changing the reference changes the objective.

**Q: Does a larger $`\beta`$ always prevent capability loss?**

Not necessarily. A larger $`\beta`$ favors staying closer to the reference and may also limit task improvement. Rewards, prompts, model capacity, and optimization jointly determine the outcome.

## 12.11 Exercises and solutions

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
10. Gemini Team. *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities*. 2025; checked version: arXiv v1. Sections 2.4–2.5 and 5.3 document verifiable/generative rewards and human-plus-rubric-Critic feedback. [Official report](https://arxiv.org/html/2507.06261v1).
11. Guan et al. *Deliberative Alignment: Reasoning Enables Safer Language Models*. 2024; checked version: arXiv v2, January 2025. The method and official explanation explicitly connect synthetic SFT and specification-informed RL to o-series models. [Paper](https://arxiv.org/abs/2412.16339v2) · [Official explanation](https://openai.com/index/deliberative-alignment/).
12. Anthropic. *Claude's constitution*. 9 May 2023. “What is Constitutional AI?” connects the supervised and AI-feedback RL procedure to deployed Claude. [Official article](https://www.anthropic.com/news/claudes-constitution). The [2026 update](https://www.anthropic.com/news/claude-new-constitution) documents continued use of constitutional synthetic data.
13. Gemma Team. *Gemma 3 Technical Report*. 2025; checked version: arXiv v1. Section 3 names improved BOND/WARM/WARP in the deployed training recipe and identifies its reward sources; bibliography gives the original methods. [Official report](https://arxiv.org/html/2503.19786v1).
14. Stiennon et al. *Learning to summarize from human feedback*. NeurIPS 2020; checked version: arXiv v3, February 2022. Human summary comparisons, reward learning, and policy training. [Paper](https://arxiv.org/abs/2009.01325v3).

All grid values and worked numerical calculations in this chapter are teaching constructions.

---

[Previous: From Language Modeling to Sequential Decision-Making](11-language-model-as-policy.md) · [Contents](../README.md) · [Next: From Advantage Estimation to PPO and RLHF](13-ppo-rlhf.md)
