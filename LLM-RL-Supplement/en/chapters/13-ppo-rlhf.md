# Chapter 13 From Advantage Estimation to PPO and RLHF

> This chapter builds on policy gradients in Chapter 9 of the original book, actor–critic methods in Chapter 10, and KL-regularized rewards in Chapter 12 of this supplement. We will derive generalized advantage estimation, distinguish exact importance sampling from a local surrogate, explain trust-region and clipped updates, and assemble these components into a complete round of language model RLHF.

## 13.1 Three separate problems

A policy gradient must be estimated from samples. For a language model, a response may be long, and generating it may cost more than a training forward pass. Three questions arise.

1. How can one final reward provide an update signal at each token?
2. Can the same batch of responses support several parameter updates?
3. How can we reduce the risk of a large, harmful update?

We will introduce advantage estimation, a surrogate evaluated on old-policy data, and trust-region or clipping mechanisms in that order. GAE, TRPO, and PPO address different parts of this problem and can be combined with other components.[1–3]

Our default setting is a finite horizon with $`\gamma=1`$. A generation state is $`s_t=(x,a_{\lt t})`$. Freeze the reward model $`r_\psi`$ and reference policy $`\pi_{\mathrm{ref}}`$, and construct the regularized reward

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}r_\psi(x,y)
-\beta\log\frac{\pi_{\mathrm{old}}(a_t\mid s_t)}
{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(13.1)}
```

The policy $`\pi_{\mathrm{old}}`$ is a snapshot taken before this round of sampling. Initially, we assume responses are actually sampled from this distribution. Chapter 19 treats changes caused by temperature, top $`p`$ sampling, and asynchronous policy versions.

## 13.2 Policy gradients and advantages

For a terminal task reward that does not explicitly depend on the policy parameters,

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,y\sim\pi_\theta}[R(x,y)].
```

Expanding over a finite response space gives

```math
\begin{aligned}
\nabla_\theta J
&=\mathbb E_x\sum_y\nabla_\theta\pi_\theta(y\mid x)R(x,y)\\
&=\mathbb E_{x,y}\left[R(x,y)\nabla_\theta\log\pi_\theta(y\mid x)\right]\\
&=\mathbb E_{x,y}\left[\sum_{t=1}^{T}
R(x,y)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
\qquad\text{(13.2)}
```

For general stepwise rewards, action $`a_t`$ cannot change rewards already received. Conditional expectation removes the product of past rewards with the current score function, giving the reward-to-go form

```math
\nabla_\theta J
=\mathbb E\left[\sum_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t\right],
\qquad G_t=\sum_{k=t}^{T}r_k.
\qquad\text{(13.3)}
```

There is no discount in (13.3). If the objective is instead
$`J=\mathbb E[\sum_t\gamma^{t-1}r_t]`$, the corresponding expansion includes an outer factor $`\gamma^{t-1}`$ multiplying the gradient term at time $`t`$. Some presentations absorb this factor into the state-visitation measure. Adding discount only inside $`G_t`$ does not establish the gradient of the same start-state objective.

For a fixed state, any action-independent baseline $`b(s)`$ satisfies

```math
\begin{aligned}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]
&=b(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)\\
&=b(s)\nabla_\theta1=0.
\end{aligned}
```

We may therefore replace $`G_t`$ with $`G_t-b(s_t)`$ without changing the expected policy gradient. Taking the baseline to be the state value leads to

```math
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
```

An advantage compares the selected action with the average performance at its state. We need an estimator of this quantity, and its design affects bias, variance, and computational cost.

Chapter 12 checked the total derivative when a KL reward explicitly depends on policy parameters. With a frozen task reward and reference policy, an on-policy score-function estimate can use a detached regularized return at the current policy point. Here we freeze rewards computed from $`\pi_{\mathrm{old}}`$ and perform several updates around that point. This is a local optimization construction.

## 13.3 Generalized advantage estimation

### 13.3.1 One-step and multistep estimators

The rewards $`r_t^{\mathrm{reg}}`$ in this subsection are those already constructed from the frozen old policy in (13.1). To keep the discount explicit, define

```math
G_t^\gamma=\sum_{k=t}^{T}\gamma^{k-t}r_k^{\mathrm{reg}}.
```

Let $`V_{\phi_{\mathrm{old}}}`$ be the value model saved during sampling, abbreviated as $`V_{\mathrm{old}}`$. It estimates $`\mathbb E_{\pi_{\mathrm{old}}}[G_t^\gamma\mid s_t]`$ for these same rewards and discount. The main examples use $`\gamma=1`$. Its one-step TD residual is

```math
\delta_t
=r_t^{\mathrm{reg}}+\gamma V_{\mathrm{old}}(s_{t+1})
-V_{\mathrm{old}}(s_t).
\qquad\text{(13.4)}
```

After true termination, set $`V_{\mathrm{old}}(s_{T+1})=0`$. If $`V_{\mathrm{old}}`$ equals the true old-policy value, the conditional expectation of $`\delta_t`$ given $`(s_t,a_t)`$ is the old-policy advantage. An inaccurate value function can introduce error into this estimate.

An $`n`$-step estimator is

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l r_{t+l}^{\mathrm{reg}}
+\gamma^nV_{\mathrm{old}}(s_{t+n})-V_{\mathrm{old}}(s_t).
\qquad\text{(13.5)}
```

Adding consecutive TD residuals causes the intermediate value terms to cancel:

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.
\qquad\text{(13.6)}
```

Short estimators rely more heavily on the value model. Longer estimators use more observed rewards but are exposed to more future randomness. Generalized advantage estimation, or GAE, combines these estimators using $`\lambda\in[0,1]`$.[1]

### 13.3.2 From a mixture of estimators to a backward recursion

Suppose $`H_t=T-t+1`$ actions remain before termination. Assign weight $`(1-\lambda)\lambda^{n-1}`$ to the $`n`$-step estimator for $`n\lt H_t`$, and weight $`\lambda^{H_t-1}`$ to the final $`H_t`$-step estimator. These weights sum to 1. Substituting (13.6), the total coefficient of $`\delta_{t+l}`$ is

```math
\gamma^l\left[
(1-\lambda)\sum_{n=l+1}^{H_t-1}\lambda^{n-1}
+\lambda^{H_t-1}
\right]
=(\gamma\lambda)^l.
```

Thus,

```math
\boxed{
\widehat A_t^{\mathrm{GAE}}
=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l},
\qquad
\widehat A_t^{\mathrm{GAE}}
=\delta_t+\gamma\lambda\widehat A_{t+1}^{\mathrm{GAE}}.
}
\qquad\text{(13.7)}
```

The recursion computes all advantages in linear time by traversing the trajectory backward. Initialize $`\widehat A_{T+1}=0`$. Reset it between responses; two adjacent batch entries are not one trajectory.

At the endpoints, $`\lambda=0`$ retains only the one-step TD residual, while $`\lambda=1`$ gives $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$ on a complete terminated trajectory. Intermediate values mix different estimator lengths.

The usual interpretation is a bias–variance tradeoff, but two kinds of bias must be distinguished. With $`\lambda=1`$, an inaccurate baseline means $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$ need not be an unbiased numerical estimate of the true advantage. Nevertheless, the baseline is action-independent at the current state, so it does not bias the on-policy policy-gradient estimate when the time weights described in Section 13.2 are used. When $`\lambda\lt1`$, errors at subsequent states can enter the expected gradient because those states depend on the current action. With an exact value function and matched sampling, every $`\lambda`$ has the correct conditional advantage expectation. No single $`\lambda`$ is best for every task.

---

**Optional: Where value error enters GAE**

Let $`e(s)=V_{\mathrm{old}}(s)-V^{\pi_{\mathrm{old}}}(s)`$, with terminal error zero. Comparing GAE formed from the approximate and exact value functions gives

```math
\widehat A_t[V_{\mathrm{old}}]
-\widehat A_t[V^{\pi_{\mathrm{old}}}]
=-e(s_t)+\gamma(1-\lambda)
\sum_{l=1}^{H_t-1}(\gamma\lambda)^{l-1}e(s_{t+l}).
```

The identity follows by collecting the value-error terms in consecutive TD residuals. The first term depends only on the current state and vanishes in expectation after multiplication by the current score function. Later terms depend on states visited after the current action, so the same cancellation generally does not apply. They all disappear when $`\lambda=1`$.

For a segment truncated at a system boundary with nonzero continuation-value error, retain the boundary term
$`\gamma(\gamma\lambda)^{H_t-1}e(s_{t+H_t})`$.
This explains why termination semantics and bootstrap accuracy affect bias.

---

### 13.3.3 Computing advantages for three tokens

Consider `R D STOP`, with terminal task reward 2. Suppose $`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$ this round, making its sampled KL penalties zero. The stepwise rewards are $`(0,0,2)`$. Choose the illustrative value predictions

```math
V_{\mathrm{old}}(s_1)=1.2,\qquad
V_{\mathrm{old}}(s_2)=1.5,\qquad
V_{\mathrm{old}}(s_3)=1.8,\qquad
V_{\mathrm{old}}(s_4)=0.
```

With $`\gamma=1`$, the residuals are

```math
\delta_1=0.3,\qquad\delta_2=0.3,\qquad\delta_3=0.2.
```

For $`\lambda=0.5`$, compute backward:

```math
\widehat A_3=0.2,\qquad
\widehat A_2=0.3+0.5\times0.2=0.4,\qquad
\widehat A_1=0.3+0.5\times0.4=0.5.
```

A corresponding value-learning target is

```math
\widehat V_t
=\mathrm{sg}\left(\widehat A_t+V_{\mathrm{old}}(s_t)\right),
\qquad\text{(13.8)}
```

Here $`\mathrm{sg}`$ denotes stop gradient: its numerical value is retained, while the regression target is held fixed when updating the critic. The resulting targets are $`(1.7,1.9,2.0)`$. If $`\lambda=1`$, the advantages are $`(0.8,0.5,0.2)`$, and all three value targets equal the observed return 2. If $`\lambda=0`$, the advantages are simply $`(0.3,0.3,0.2)`$.

**How a value error changes the expected update.** Return to the entire grid tree with old response probabilities $`(0.5,0.25,0.25)`$ and rewards $`(2,1,0)`$; keep $`\gamma=1`$ and $`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$. At the root let $`p=\sigma(\alpha)=0.75`$ denote the probability of `R`. The `R` branch contains the responses with probabilities 0.5 and 0.25 and rewards 2 and 0, respectively; the `D` branch contains the response with probability 0.25 and reward 1. Thus the true continuation values are $`V^\pi(R)=(0.5\times2+0.25\times0)/0.75=4/3`$ and $`V^\pi(D)=1`$, so

```math
\frac{\partial J}{\partial\alpha}
=p(1-p)\left(\tfrac43-1\right)=0.0625.
```

Now use a critic with $`V_{\mathrm{old}}(s_1)=1.25`$, $`V_{\mathrm{old}}(R)=2`$, and $`V_{\mathrm{old}}(D)=1`$. The first-step TD residual is $`0.75`$ after `R` and $`-0.25`$ after `D`. Its expected score-weighted update is

```math
0.75(1-0.75)(0.75)
+0.25(-0.75)(-0.25)=0.1875.
```

Thus $`\lambda=0`$ overestimates this gradient even with unlimited rollout samples. With $`\lambda=1`$ and complete trajectories, the subsequent value terms telescope away and the expectation returns to $`0.0625`$. This example isolates bootstrap bias; it does not compare the estimators' variances.

**Termination and truncation.** A genuine terminal EOS leaves no future reward, so the successor value is zero. If a system merely cuts a segment from an environment trajectory that will continue, the boundary generally requires bootstrapping. If the task itself defines reaching the length budget as terminal and assigns a score there, follow that task definition. A single unexplained `done` flag cannot resolve these different cases.

## 13.4 Why save an old policy?

Suppose responses were generated by $`\pi_{\mathrm{old}}`$, but the current parameters have changed to $`\theta`$. Define the token probability ratio

```math
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
\qquad\text{(13.9)}
```

The exact importance-sampling ratio for an entire response is

```math
w(y)=\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}
=\prod_t\rho_t(\theta).
```

Under support coverage and integrability,
$`\mathbb E_{\pi_\theta}f=\mathbb E_{\pi_{\mathrm{old}}}[wf]`$.
The product of many ratios can have high variance.

PPO uses a different object: a local surrogate,

```math
L^{\mathrm{sur}}(\theta)
=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_{\mathrm{old}}(\cdot\mid x)}
\left[\sum_t\rho_t(\theta)\widehat A_t\right].
\qquad\text{(13.10)}
```

The advantages are fixed during optimization. Differentiating at $`\theta=\theta_{\mathrm{old}}`$, where $`\rho_t=1`$, gives

```math
\left.\nabla_\theta L^{\mathrm{sur}}\right|_{\theta_{\mathrm{old}}}
=\mathbb E_{\pi_{\mathrm{old}}}\left[
\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\widehat A_t
\right]_{\theta_{\mathrm{old}}}.
\qquad\text{(13.11)}
```

The surrogate therefore has the desired advantage-weighted gradient at the sampling point, subject to the accuracy conditions for the advantage estimator.

Why is it only local? Equation (13.10) retains the old-policy distribution of prefixes. A token ratio corrects the action distribution **given that prefix**, not the probability of having reached the prefix.

We can see the missing change through an exact identity. For fixed, parameter-independent rewards, exact old-policy advantages, and complete finite-horizon trajectories,

```math
J(\pi)-J(\pi_{\mathrm{old}})
=\mathbb E_{\tau\sim\pi}\sum_t A^{\pi_{\mathrm{old}}}(s_t,a_t).
```

To verify it, substitute the old-policy Bellman definition of the advantage and take expectations:

```math
\begin{aligned}
\mathbb E_{\tau\sim\pi}\sum_t A^{\pi_{\mathrm{old}}}(s_t,a_t)
&=\mathbb E_{\tau\sim\pi}\sum_t
\left[r_t+V^{\pi_{\mathrm{old}}}(s_{t+1})-V^{\pi_{\mathrm{old}}}(s_t)\right]\\
&=J(\pi)-\mathbb E_{s_1}V^{\pi_{\mathrm{old}}}(s_1)
=J(\pi)-J(\pi_{\mathrm{old}}).
\end{aligned}
```

The terminal value is zero, and both policies use the same initial-state distribution. Replacing the **new** visitation distribution in this identity by the old one gives a local surrogate of the form (13.10). The identity is presented here for a fixed reward; the old-policy KL rewards in (13.1) are frozen for the local update and are not the new policy's exact regularized objective.

Thus, away from the old policy, (13.10) generally differs from true return and from exact trajectory importance sampling. Larger updates require greater care.

## 13.5 Trust regions and TRPO

Trust Region Policy Optimization, or TRPO, improves a surrogate while limiting policy change. A practical formulation is

```math
\max_\theta L^{\mathrm{sur}}(\theta),\qquad
\mathbb E_{s\sim d_{\mathrm{old}}}
D_{\mathrm{KL}}\big(
\pi_{\mathrm{old}}(\cdot\mid s)\|
\pi_\theta(\cdot\mid s)
\big)
\le\eta_{\mathrm{KL}}.
\qquad\text{(13.12)}
```

Here $`d_{\mathrm{old}}`$ is a specified old-policy state-visitation distribution, with time included in the finite-horizon state, and $`\eta_{\mathrm{KL}}`$ is the allowed average KL change. The new policy is the denominator of this KL. This is a local update constraint, distinct from Chapter 12's objective penalty relative to a fixed reference policy.[2]

Near the old parameters, let $`\Delta=\theta-\theta_{\mathrm{old}}`$. A first-order objective approximation and second-order KL approximation give

```math
\max_\Delta g^\top\Delta,\qquad
\tfrac12\Delta^\top F\Delta\le\eta_{\mathrm{KL}},
\qquad\text{(13.13)}
```

where $`g`$ is the surrogate gradient. Why does the KL approximation start at second order? At identical policies, KL is zero and minimized, so its first derivative vanishes.

Let
$`u(s,a)=\left.\nabla_\theta\log\pi_\theta(a\mid s)\right\rvert_{\theta_{\mathrm{old}}}`$.
Under fixed finite support and valid interchange of differentiation and summation,

```math
F=\mathbb E_{s\sim d_{\mathrm{old}},a\sim\pi_{\mathrm{old}}}
[u(s,a)u(s,a)^\top].
```

This is the Fisher information matrix. The quadratic form measures the local distribution change caused by a parameter step. If $`F`$ is invertible and $`g\ne0`$, introduce a multiplier $`\kappa>0`$. Differentiating $`g^\top\Delta-\kappa(\tfrac12\Delta^\top F\Delta-\eta_{\mathrm{KL}})`$ gives

```math
g-\kappa F\Delta=0,\qquad
\Delta=\kappa^{-1}F^{-1}g.
```

The nonzero linear objective uses the full quadratic budget, so $`\tfrac{1}{2\kappa^2}g^\top F^{-1}g=\eta_{\mathrm{KL}}`$. Solving for $`\kappa`$ gives

```math
\Delta^*
=\sqrt{\frac{2\eta_{\mathrm{KL}}}{g^\top F^{-1}g}}\,F^{-1}g.
\qquad\text{(13.14)}
```

For a two-action prefix, write the first-action probability as $`p=\sigma(\theta)`$. The action score functions are $`1-p`$ and $`-p`$, so

```math
F=p(1-p)^2+(1-p)p^2=p(1-p).
```

At $`p=1/2`$, if only the first action receives reward 1, then $`g=p(1-p)=1/4`$. With $`\eta_{\mathrm{KL}}=0.005`$, (13.14) gives $`\Delta^*=0.2`$ and a new probability of approximately $`0.5498`$. The KL between these two Bernoulli distributions can be computed directly to check the local approximation.

If $`g=0`$, the local linear model supplies no improvement direction; choose $`\Delta=0`$ rather than evaluate (13.14) with a zero denominator. Neural-network parameter redundancy can also make $`F`$ singular. Practical algorithms use Fisher-vector products, approximate linear solves such as conjugate gradients, damping, and line searches, rather than explicitly forming a large inverse.

TRPO's theoretical improvement analysis motivates constrained updates. The practical use of average constraints, finite samples, and approximate solves differs from the ideal assumptions in that analysis. It does not guarantee that every implemented update improves true return.

## 13.6 The clipped PPO objective

PPO-Clip uses an objective suitable for first-order optimization.[3] For a sample, define

```math
\ell_t^{\mathrm{clip}}(\theta)
=\min\left(
\rho_t(\theta)\widehat A_t,\,
\mathrm{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\widehat A_t
\right).
\qquad\text{(13.15)}
```

We maximize a specified aggregation of these terms. To match the finite-horizon response objective, our default is to sum token terms within each response and average across responses:

```math
L^{\mathrm{clip}}(\theta)
=\frac1B\sum_{i=1}^{B}\sum_{t=1}^{T_i}
\ell_{i,t}^{\mathrm{clip}}(\theta).
\qquad\text{(13.16)}
```

Normalization is part of the update definition. Dividing each response by its own length changes relative weights across lengths. Dividing the full batch by its total token count rather than its response count changes only a common scale within that fixed batch, but the scale varies across batches and changes the relative strength of other losses. Chapter 16 studies these effects.

### 13.6.1 Why use both clipping and a minimum?

Hold $`A`$ fixed and view (13.15) as a function of $`\rho`$. If $`A>0`$,

```math
\ell^{\mathrm{clip}}(\rho)=
\begin{cases}
\rho A,&\rho\le1+\epsilon,\\
(1+\epsilon)A,&\rho>1+\epsilon.
\end{cases}
\qquad\text{(13.17)}
```

Increasing a good action's probability improves this sample term until the upper threshold is reached. Beyond the threshold, the term supplies no additional benefit for increasing it.

If $`A\lt0`$,

```math
\ell^{\mathrm{clip}}(\rho)=
\begin{cases}
(1-\epsilon)A,&\rho\lt1-\epsilon,\\
\rho A,&\rho\ge1-\epsilon.
\end{cases}
\qquad\text{(13.18)}
```

Reducing a bad action's probability improves the term until the lower threshold is reached. However, increasing the bad action's probability remains penalized even when the ratio exceeds the upper threshold.

For $`\epsilon=0.2`$:

| Advantage $`A`$ | Ratio $`\rho`$ | Unclipped term $`\rho A`$ | Clipped objective | Interpretation |
|---:|---:|---:|---:|---|
| 2 | 1.4 | 2.8 | 2.4 | Further increase of a good action receives no extra benefit |
| 2 | 0.6 | 1.2 | 1.2 | Reducing a good action remains unfavorable |
| -2 | 0.6 | -1.2 | -1.6 | Further decrease of a bad action receives no extra benefit |
| -2 | 1.4 | -2.8 | -2.8 | Increasing a bad action remains penalized |

Using only $`\mathrm{clip}(\rho)A`$ would also remove some penalties in unfavorable directions. The minimum preserves those penalties.

### 13.6.2 What clipping does not guarantee

Each clipped sample term is no larger than its corresponding unclipped term. This is a lower bound on that surrogate term, not a global lower bound on true return.

PPO also does not project every probability ratio into $`[1-\epsilon,1+\epsilon]`$. Parameters are shared across samples. Even when one sample's own gradient becomes zero, other updates can change its probability. Probabilities of unobserved actions can change as well. Implementations may therefore monitor KL relative to the old policy and stop a round early when the observed change becomes too large.

## 13.7 A response-level PPO calculation

To inspect the objective directly, temporarily treat each complete response as one contextual-bandit action. Let

```math
\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}=(0.5,0.25,0.25),
\qquad R=(2,1,0).
```

The old mean reward is 1.25, so exact advantages are $`(0.75,-0.25,-1.25)`$. Consider the candidate policy $`(0.6,0.25,0.15)`$, whose ratios are $`(1.2,1,0.6)`$.

For $`\epsilon=0.2`$,

```math
\begin{aligned}
\ell_A&=\min(1.2\times0.75,1.2\times0.75)=0.9,\\
\ell_B&=\min(1\times(-0.25),1\times(-0.25))=-0.25,\\
\ell_C&=\min(0.6\times(-1.25),0.8\times(-1.25))=-1.
\end{aligned}
```

Taking expectation under the old policy gives

```math
L^{\mathrm{clip}}
=0.5\times0.9+0.25\times(-0.25)+0.25\times(-1)
=0.1375.
```

The unclipped surrogate is $`0.2`$. Their difference comes from $`y_C`$: its probability has already fallen enough that its clipped term does not reward further reduction.

Because this example is enumerable, we can additionally inspect the true regularized objective. With $`\beta=1`$, the new mean reward is $`1.45`$, the KL is approximately $`0.032769`$, and the objective is approximately $`1.417231`$, exceeding the old value $`1.25`$. This verifies the particular candidate change. It is not a guarantee about arbitrary PPO updates.

## 13.8 Combining the components in RLHF

PPO is included because of both its role in understanding controlled policy updates and its documented use in important models. InstructGPT uses it after demonstration and reward-model training.[4] Llama 2-Chat later combines PPO with rejection-sampling fine-tuning.[5] The latter first selects high-reward responses for supervised updates, then improves the resulting policy with PPO; Chapter 20 explains the selected-data distribution. A complete training recipe therefore contains more than the optimizer in this chapter.

GAE and the short TRPO derivation supply the estimator and local-update reasoning needed to understand PPO. Their inclusion does not assert that every modern language model trains with a learned critic or a TRPO solver. Conversely, a report that discloses reasoning RL without an update equation does not establish that it uses PPO. OpenAI's o1 announcement is one such high-level disclosure.[6]

The following five roles should be distinguished. They need not correspond to five separate large models resident in memory at the same time.

| Role | Updated within this round? | Purpose |
|---|---|---|
| Current policy $`\pi_\theta`$ | Yes | Computes current log probabilities and receives policy updates |
| Old policy $`\pi_{\mathrm{old}}`$ | No | Generates rollouts and supplies ratio denominators |
| Reference policy $`\pi_{\mathrm{ref}}`$ | No | Defines the regularization cost |
| Reward model $`r_\psi`$ | Usually no | Scores completed responses |
| Value model $`V_\phi`$ | Yes | Predicts remaining return and supports advantage estimation |

Old-policy log probabilities and old value predictions can be stored as tensors for the sampled data. A frozen old-model copy is not required for every later use of those quantities. Even if the reference and old policies coincide in the first round, they generally separate in later rounds.

A value loss is

```math
L_V(\phi)=\frac{1}{2B}\sum_{i,t}
\left(V_\phi(s_{i,t})-\widehat V_{i,t}\right)^2,
\qquad \widehat V_{i,t}\text{ is detached}.
\qquad\text{(13.19)}
```

The policy loss for minimization is $`L_\pi=-L^{\mathrm{clip}}`$. Entropy bonuses, value clipping, reward normalization, and auxiliary supervised losses are additional choices; none is automatically contained in (13.15). If policy and value models share parameters, the value loss also affects the policy through those shared parameters.

InstructGPT also studied PPO-ptx, which mixes pretraining language-model gradients into post-training.[4] In our notation,

```math
J_{\mathrm{total}}(\theta)
=J_\beta(\theta)+\alpha_{\mathrm{ptx}}
\mathbb E_{z\sim\mathcal D_{\mathrm{pretrain}}}[\log\pi_\theta(z)],
\qquad \alpha_{\mathrm{ptx}}\ge0.
\qquad\text{(13.20)}
```

The second term is still maximum likelihood on pretraining data. Combining it with an RL objective does not change the mathematical nature of that term. We use $`\alpha_{\mathrm{ptx}}`$ to distinguish its weight from the discount factor $`\gamma`$.

### Algorithm 13.1: A teaching implementation of PPO-RLHF

```text
Inputs: initial policy πθ, value model Vφ, frozen reward model rψ,
        fixed reference π_ref, prompt distribution D,
        coefficients β, ε, λ, and learning rates.
Assumptions: finite horizon, γ = 1, rollout behavior equals π_old.
Goal: improve the KL-regularized expected reward of Chapter 12.

Repeat for several rollout rounds:
  1. Save π_old ← πθ and V_old ← Vφ.
  2. Sample prompts and generate complete responses with π_old.
     Record EOS and task-termination positions.
  3. Store old log probabilities, reference log probabilities,
     and old value predictions at response positions.
  4. Score each response and form regularized rewards using (13.1).
  5. Compute TD residuals and GAE backward within each response.
     Store A_hat and V_target = A_hat + V_old; detach both.
  6. Perform a limited number of minibatch updates:
       a. Compute current log probabilities on the stored prefixes.
       b. ρ ← exp(logp_current - logp_old).
       c. Compute (13.15) with explicit masks and aggregation.
       d. Minimize Lπ = -L_clip to update θ.
       e. Minimize LV to update φ.
       f. Monitor old-policy KL, clipping fractions, and numerical
          behavior; stop this round under predefined conditions.
  7. Discard old data or handle them under an explicit off-policy rule.
     Sample new responses for the next round.

Output: the trained policy and training records.
```

Prompt tokens, padding, and tool observations are not response actions for this loss. Generated EOS is a stopping action and should be handled consistently with the task definition. This algorithm fixes particular aggregation, reward, and masking conventions for teaching; it is not a claim about every framework's defaults.

## 13.9 Questions and answers

**Is PPO the same as RLHF?**

PPO is a policy optimization algorithm. RLHF describes learning from objectives constructed using human feedback. RLHF can use other optimizers, and PPO can optimize program-verification rewards or other nonhuman signals.

**Why does PPO use a critic when REINFORCE need not?**

A critic supplies a value baseline and bootstrap estimates, trading extra computation and approximation error for potentially lower variance. The clipping formula itself only needs advantage estimates. They need not come from a separate critic. Chapter 15 discusses alternatives without a trained value model.

**Is reducing $`\epsilon`$ equivalent to increasing $`\beta`$?**

No. The clipping parameter controls a local update relative to the old policy, while $`\beta`$ defines the objective relative to a fixed reference. Many small updates can accumulate into a large departure from that reference.

**Why not replace old log probabilities with current ones after every update?**

That would change the ratio denominator so that it no longer describes the distribution that generated the batch. Recomputing probabilities with the unchanged old checkpoint is valid, but usually unnecessary when its values have been cached. What must remain fixed is the sampling distribution represented by the denominator.

**Can the reward model and critic start from the same weights?**

That is an initialization choice. Their subsequent objectives and roles remain different: one evaluates completed responses, while the other estimates remaining return under the evolving policy.

## 13.10 Exercises and solution outlines

### Exercise 13.1: The endpoints of GAE

Using the rewards and values in Section 13.3.3, compute the advantages for $`\lambda=0`$ and $`\lambda=1`$ and explain their difference.

**Solution outline.** At $`\lambda=0`$, the result is $`(0.3,0.3,0.2)`$. At $`\lambda=1`$, it is $`(0.8,0.5,0.2)`$. The latter subtracts the current value from the observed return; the former uses one reward and a next-state value estimate.

### Exercise 13.2: Clipping directions

Let $`A=-3`$ and $`\epsilon=0.2`$. Compute the clipped objective at $`\rho=0.5`$ and $`\rho=1.5`$.

**Solution outline.** The first value is $`\min(-1.5,-2.4)=-2.4`$; the second is $`\min(-4.5,-3.6)=-4.5`$. Increasing a bad action remains penalized beyond the upper clipping threshold.

### Exercise 13.3: Token ratios and response ratios

A three-token response has ratios $`1.1`$, $`0.9`$, and $`1.2`$. Find the exact response importance weight. Can the average ratio replace it?

**Solution outline.** The exact weight is $`1.1\times0.9\times1.2=1.188`$. The average is approximately $`1.0667`$. They are different quantities, and the average does not satisfy the exact importance-sampling identity in general.

### Exercise 13.4: The surrogate gradient at the old policy

Prove
$`\nabla_\theta\rho_t(\theta)=\rho_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)`$
and use it to explain (13.11).

**Solution outline.** The denominator is constant during differentiation. At the old parameters, $`\rho_t=1`$, giving the advantage-weighted score function. The advantage must be detached in this calculation.

### Exercise 13.5: Two roles for KL

A model changes little relative to the preceding round but has moved far from its initial SFT checkpoint. Does this contradict PPO clipping?

**Solution outline.** No. Local changes can accumulate, and clipping itself is not a hard bound on every round's KL. The fixed-reference regularizer and independent quality metrics must also be monitored.

## References

1. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. First released in 2015; ICLR 2016; checked version: arXiv v6, 20 October 2018. Section 3: multistep estimators, GAE, and its accuracy conditions. [Paper](https://arxiv.org/html/1506.02438v6).
2. Schulman et al. *Trust Region Policy Optimization*. ICML 2015; checked version: arXiv v5, 20 April 2017. Sections 3–6 and Appendix C: performance bounds, surrogates, practical constraints, and approximate updates. [Paper](https://arxiv.org/html/1502.05477v5).
3. Schulman et al. *Proximal Policy Optimization Algorithms*. 2017; checked version: arXiv v2, 28 August 2017. Sections 2–5, equations (6)–(9), and Algorithm 1. The PDF is the usable full-text source; this version's experimental HTML does not contain the main paper. [Paper](https://arxiv.org/pdf/1707.06347v2).
4. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022; checked version: arXiv v1. Section 3.5, equation (2), and Appendix C.4: PPO-based language model training and PPO-ptx. [Paper](https://arxiv.org/html/2203.02155v1).
5. Touvron et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023; checked version: arXiv v2. Section 3.2.3 documents iterative rejection-sampling fine-tuning and its later combination with PPO. [Report](https://arxiv.org/html/2307.09288v2).
6. OpenAI. *Learning to reason with LLMs*. 12 September 2024. Documents large-scale reasoning RL for o1 without identifying the policy optimizer. [Official article](https://openai.com/index/learning-to-reason-with-llms/).

The finite-horizon GAE expansion, value-error decomposition, Bernoulli trust-region calculation, and three-response PPO example are worked derivations for this supplement. Their numerical values are teaching choices, not reported large-model experiments.

---

[Previous: Rewards and KL Regularization](12-reward-and-kl.md) · [Contents](../README.md) · [Next: Direct Preference Optimization](14-direct-preference-optimization.md)
