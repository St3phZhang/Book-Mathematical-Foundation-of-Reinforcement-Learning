# Chapter 13: From Advantage Estimation to PPO and RLHF

![Figure 13.1: Where we are in this book](../../examples/figures/map-13-en.svg)

**Figure 13.1** Where we are in this book.

Chapter 12 gave us a reward and a regularized objective. This chapter shows how to update a language model with them. The basic framework is the actor-critic method in Chapter 10 of the original book: a value model evaluates and a policy improves. We will derive generalized advantage estimation, distinguish exact importance sampling from a local surrogate, explain trust-region and clipped updates, assemble these components into a complete round of language model RLHF, and finally ask how a value model can be made accurate when responses are long. Readers should be familiar with Chapters 9 and 10 of the original book and the KL-regularized rewards in Chapter 12.

On a first reading, Sections 13.1 to 13.8 are enough; Section 13.9 can wait and is not needed for the later chapters.

## 13.1 Three separate problems

A policy gradient must be estimated from samples. For a language model, a response may be long, and generating it may cost more than a training forward pass. Three questions arise.

1. The reward arrives once, at the end of the response. Where does the update signal for each token come from?
2. Can the same batch of responses support several parameter updates?
3. How can we reduce the risk of a large, harmful update?

This chapter takes them in order: advantage estimation distributes the signal (Sections 13.2 and 13.3), a surrogate evaluated on old-policy data reuses the samples (Section 13.4), and a trust region or clipping limits the step (Sections 13.5 to 13.7). GAE, TRPO, and PPO address different parts of this problem and can be combined with other components [1–3]. Once they are assembled in Section 13.8, Section 13.9 returns to the first question: advantage estimation relies on a value model, and with responses of several thousand tokens the value model is itself hard to learn accurately.

Our default setting is a finite horizon with $`\gamma=1`$. A generation state is $`s_t=(x,a_{\lt t})`$. Freeze the reward model $`r_\psi`$ and reference policy $`\pi_{\mathrm{ref}}`$, and keep the regularized reward of Chapter 12:

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}r_\psi(x,y)
-\beta\log\frac{\pi_{\mathrm{old}}(a_t\mid s_t)}
{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(13.1)}
```

The policy $`\pi_{\mathrm{old}}`$ is a snapshot taken before this round of sampling. Initially, we assume responses are actually sampled from this distribution. Chapter 20 treats changes caused by temperature, top $`p`$ sampling, and asynchronous policy versions.

## 13.2 Policy gradients and advantages

Begin with the first question. Section 11.5 has already derived the policy gradient. For a terminal task reward that does not explicitly depend on the policy parameters, the gradient of $`J(\theta)=\mathbb E_{x\sim\mathcal D,y\sim\pi_\theta}[R(x,y)]`$ is

```math
\nabla_\theta J
=\mathbb E_{x,y}\left[\sum_{t=1}^{T}
R(x,y)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\qquad\text{(13.2)}
```

Here the score function of every token is multiplied by the same coefficient $`R(x,y)`$, which does not tell us which step mattered. In this section we replace it by a more specific coefficient while keeping the expected gradient unchanged. This is possible because the score function has expectation zero given the state $`s`$. Any quantity $`b(s)`$ that is determined by the state and does not depend on the action can therefore multiply it, and the expectation is still zero:

```math
\begin{aligned}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]
&=b(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)\\
&=b(s)\nabla_\theta1=0.
\end{aligned}
```

We use this property twice.

**Removing past rewards.** When rewards arrive step by step, so that $`R(x,y)=\sum_{k=1}^{T}r_k`$, action $`a_t`$ cannot change rewards already received, and there is no reason to credit it with them. Split the total reward into the past rewards $`\sum_{k\lt t}r_k`$ and the return from the current step onward, $`G_t`$, called the reward-to-go. Given the prefix $`s_t`$, the first $`t-1`$ tokens have been written, so the past rewards are fixed and can play the role of $`b(s_t)`$. Their terms have expectation zero, and (13.2) reduces to

```math
\nabla_\theta J
=\mathbb E\left[\sum_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t\right],
\qquad G_t=\sum_{k=t}^{T}r_k.
\qquad\text{(13.3)}
```

There is no discount in (13.3). If the objective is instead
$`J=\mathbb E[\sum_t\gamma^{t-1}r_t]`$, the corresponding expansion includes an outer factor $`\gamma^{t-1}`$ multiplying the gradient term at time $`t`$. Some presentations absorb this factor into the state-visitation measure. Discounting only inside $`G_t`$, without the outer factor, no longer gives the gradient of this objective.

**Subtracting a baseline.** Much of $`G_t`$ has nothing to do with the current action: at a state where scoring is easy, every action has a high return. This part can be subtracted as well. By the same property, replacing $`G_t`$ with $`G_t-b(s_t)`$ leaves the expected gradient unchanged. This is the baseline of Section 10.2 of the original book. The most natural baseline is the state value, which leads to the advantage function

```math
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
```

An advantage compares the selected action with the average performance at its state. The true advantage is unknown and must be estimated, and the choice of estimator affects bias, variance, and computational cost. That is the subject of the next section.

One remark on the KL reward first. Chapter 12 checked the total derivative when a KL reward explicitly depends on policy parameters. With a frozen task reward and reference policy, an on-policy score-function estimate can use a detached regularized return at the current policy point. Here we freeze rewards computed from $`\pi_{\mathrm{old}}`$ and perform several updates around that point. This is a local optimization construction.

## 13.3 Generalized advantage estimation

### 13.3.1 One-step and multistep estimators

The rewards $`r_t^{\mathrm{reg}}`$ in this subsection are those already constructed from the frozen old policy in (13.1). To keep the discount explicit, define

```math
G_t^\gamma=\sum_{k=t}^{T}\gamma^{k-t}r_k^{\mathrm{reg}}.
```

Let $`V_{\phi_{\mathrm{old}}}`$ be the value model (the critic) saved during sampling, abbreviated as $`V_{\mathrm{old}}`$. It estimates $`\mathbb E_{\pi_{\mathrm{old}}}[G_t^\gamma\mid s_t]`$ for these same rewards and discount. The main examples use $`\gamma=1`$. With this model, a single step already gives an advantage estimate, the TD residual, which the original book calls the TD error:

```math
\delta_t
=r_t^{\mathrm{reg}}+\gamma V_{\mathrm{old}}(s_{t+1})
-V_{\mathrm{old}}(s_t).
\qquad\text{(13.4)}
```

Mind the sign. This is the TD target minus the current estimate, as in Chapter 10 of the original book, where the TD error approximates the advantage. Chapter 7 of the original book defines the TD error as the current estimate minus the TD target, which has the opposite sign.

After true termination, set $`V_{\mathrm{old}}(s_{T+1})=0`$. If $`V_{\mathrm{old}}`$ equals the true old-policy value, the conditional expectation of $`\delta_t`$ given $`(s_t,a_t)`$ is the old-policy advantage. An inaccurate value function can introduce error into this estimate.

To rely less on the value model, we can observe several actual rewards before inserting a value estimate. The $`n`$-step estimator is

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l r_{t+l}^{\mathrm{reg}}
+\gamma^nV_{\mathrm{old}}(s_{t+n})-V_{\mathrm{old}}(s_t).
\qquad\text{(13.5)}
```

How is it related to the TD residuals? Add $`n`$ consecutive residuals with weights $`\gamma^l`$, substitute (13.4), and shift the index of the second sum by one:

```math
\begin{aligned}
\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}
&=\sum_{l=0}^{n-1}\gamma^l r_{t+l}^{\mathrm{reg}}
+\sum_{l=0}^{n-1}\gamma^{l+1}V_{\mathrm{old}}(s_{t+l+1})
-\sum_{l=0}^{n-1}\gamma^lV_{\mathrm{old}}(s_{t+l})\\
&=\sum_{l=0}^{n-1}\gamma^l r_{t+l}^{\mathrm{reg}}
+\sum_{l=1}^{n}\gamma^{l}V_{\mathrm{old}}(s_{t+l})
-\sum_{l=0}^{n-1}\gamma^lV_{\mathrm{old}}(s_{t+l})\\
&=\sum_{l=0}^{n-1}\gamma^l r_{t+l}^{\mathrm{reg}}
+\gamma^nV_{\mathrm{old}}(s_{t+n})-V_{\mathrm{old}}(s_t).
\end{aligned}
```

The terms from $`l=1`$ to $`l=n-1`$ in the two value sums cancel one by one, leaving only the first and the last. The final line is (13.5), so

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.
\qquad\text{(13.6)}
```

Short estimators rely more heavily on the value model. Longer estimators use more observed rewards but are exposed to more future randomness. Rather than fix one $`n`$, generalized advantage estimation, or GAE, mixes all the lengths, with a parameter $`\lambda\in[0,1]`$ controlling the proportions [1].

### 13.3.2 From a mixture of estimators to a backward recursion

How should they be mixed? Suppose $`H_t=T-t+1`$ actions remain before termination. Assign weight $`(1-\lambda)\lambda^{n-1}`$ to the $`n`$-step estimator for $`n\lt H_t`$, and weight $`\lambda^{H_t-1}`$ to the final $`H_t`$-step estimator. By the geometric sum, the weights add up to 1:

```math
(1-\lambda)\sum_{n=1}^{H_t-1}\lambda^{n-1}+\lambda^{H_t-1}
=\left(1-\lambda^{H_t-1}\right)+\lambda^{H_t-1}=1.
```

For example, with three steps left and $`\lambda=0.5`$, the three estimators have weights $`0.5`$, $`0.25`$, and $`0.25`$. The residual $`\delta_t`$ appears in all three estimators, with total weight $`1`$. The residual $`\delta_{t+1}`$ appears only in the last two, with total weight $`0.5`$, and $`\delta_{t+2}`$ only in the last, with weight $`0.25`$. Each further step multiplies the weight by another $`\lambda`$. Together with the factor $`\gamma^l`$ already present in (13.6), the coefficient should be $`(\gamma\lambda)^l`$. This pattern holds for any length.

**Lemma 13.1 (GAE as a sum and as a recursion).** Suppose that the response terminates at step $`T`$ and $`\lambda\in[0,1]`$, with the convention $`0^0=1`$, and let $`\widehat A_{T+1}^{\mathrm{GAE}}=0`$. The advantage estimate obtained by mixing the $`n`$-step estimators with the weights above satisfies

```math
\widehat A_t^{\mathrm{GAE}}
=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l},
\qquad
\widehat A_t^{\mathrm{GAE}}
=\delta_t+\gamma\lambda\widehat A_{t+1}^{\mathrm{GAE}}.
\qquad\text{(13.7)}
```

The proof has two steps. First substitute (13.6) into the mixture and exchange the order of summation. Since $`\delta_{t+l}`$ appears only in estimators with $`n\ge l+1`$,

```math
\begin{aligned}
\widehat A_t^{\mathrm{GAE}}
&=(1-\lambda)\sum_{n=1}^{H_t-1}\lambda^{n-1}
\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}
+\lambda^{H_t-1}\sum_{l=0}^{H_t-1}\gamma^l\delta_{t+l}\\
&=\sum_{l=0}^{H_t-1}\gamma^l\delta_{t+l}\left[
(1-\lambda)\sum_{n=l+1}^{H_t-1}\lambda^{n-1}
+\lambda^{H_t-1}\right]\\
&=\sum_{l=0}^{H_t-1}\gamma^l\delta_{t+l}\left[
\left(\lambda^l-\lambda^{H_t-1}\right)+\lambda^{H_t-1}\right]
=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l}.
\end{aligned}
```

The third line uses the geometric sum, and the last step uses $`H_t-1=T-t`$. This is the first equality.

Next consider the recursion. Separate the term with $`l=0`$, take a factor $`\gamma\lambda`$ out of the rest, and let $`m=l-1`$:

```math
\begin{aligned}
\widehat A_t^{\mathrm{GAE}}
&=\delta_t+\sum_{l=1}^{T-t}(\gamma\lambda)^l\delta_{t+l}\\
&=\delta_t+\gamma\lambda
\sum_{m=0}^{T-(t+1)}(\gamma\lambda)^m\delta_{t+1+m}
=\delta_t+\gamma\lambda\widehat A_{t+1}^{\mathrm{GAE}}.
\end{aligned}
```

At $`t=T`$ no residual remains, and the equality still holds because $`\widehat A_{T+1}^{\mathrm{GAE}}=0`$.

The recursion computes all advantages in linear time by traversing the trajectory backward. Initialize $`\widehat A_{T+1}=0`$. Reset it between responses; two adjacent batch entries are not one trajectory.

At the endpoints, $`\lambda=0`$ retains only the one-step TD residual, while $`\lambda=1`$ is (13.5) with $`n=H_t`$, which gives $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$ because the value after termination is zero. Intermediate values mix different estimator lengths.

The usual interpretation is a bias–variance tradeoff, but “bias” here can mean two things: bias in the advantage value, and bias in the policy gradient.

- With $`\lambda=1`$, an inaccurate baseline generally makes $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$ a biased numerical estimate of the true advantage. The baseline is nevertheless action-independent at the current state, so the on-policy policy-gradient estimate stays unbiased when the time weights of Section 13.2 are used.
- With $`\lambda\lt1`$, the estimator uses values at subsequent states. Which states are reached depends on the current action, so value errors there can enter the expected gradient.

With an exact value function and matched sampling, every $`\lambda`$ has the correct conditional advantage expectation. In practice the value function always has some error, and a suitable $`\lambda`$ depends on the task.

---

**Optional: Where value error enters GAE**

Let $`e(s)=V_{\mathrm{old}}(s)-V^{\pi_{\mathrm{old}}}(s)`$, with terminal error zero. Compute (13.4) once with the approximate values and once with the exact ones. The reward is the same in both, so only value errors remain after subtraction:

```math
\delta_t[V_{\mathrm{old}}]-\delta_t[V^{\pi_{\mathrm{old}}}]
=\gamma e(s_{t+1})-e(s_t).
```

Now sum the residuals with the weights in (13.7):

```math
\begin{aligned}
\widehat A_t[V_{\mathrm{old}}]
-\widehat A_t[V^{\pi_{\mathrm{old}}}]
&=\sum_{l=0}^{H_t-1}(\gamma\lambda)^l
\left[\gamma e(s_{t+l+1})-e(s_{t+l})\right]\\
&=\gamma\sum_{l=1}^{H_t}(\gamma\lambda)^{l-1}e(s_{t+l})
-\sum_{l=0}^{H_t-1}(\gamma\lambda)^le(s_{t+l})\\
&=-e(s_t)+\sum_{l=1}^{H_t-1}
\left[\gamma(\gamma\lambda)^{l-1}-(\gamma\lambda)^l\right]e(s_{t+l})
+\gamma(\gamma\lambda)^{H_t-1}e(s_{t+H_t})\\
&=-e(s_t)+\gamma(1-\lambda)
\sum_{l=1}^{H_t-1}(\gamma\lambda)^{l-1}e(s_{t+l}).
\end{aligned}
```

The second equality shifts the index of the first sum by one, the third collects the two coefficients of $`e(s_{t+l})`$, and the last uses the terminal condition $`e(s_{t+H_t})=0`$. The first term of the result depends only on the current state and vanishes in expectation after multiplication by the current score function. Later terms depend on states visited after the current action, so they generally do not cancel. They all disappear when $`\lambda=1`$.

For a segment truncated at a system boundary with nonzero continuation-value error, retain the boundary term in the line before last,
$`\gamma(\gamma\lambda)^{H_t-1}e(s_{t+H_t})`$.
This explains why termination semantics and bootstrap accuracy affect bias.

---

### 13.3.3 Computing advantages for three tokens

Let us run the recursion on a concrete response. The problem is still the word problem of Chapter 11, and the response is `3+4 =7 EOS`, with terminal task reward 2. Suppose $`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$ this round, making its sampled KL penalties zero. The stepwise rewards are $`(0,0,2)`$. Choose the illustrative value predictions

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

![Figure 13.2: rewards, values, TD residuals, and the backward advantage recursion for the three steps of 3+4 =7 EOS](../../examples/figures/gae-timeline-en.svg)

**Figure 13.2** GAE for the response `3+4 =7 EOS` with $`\gamma=1`$ and $`\lambda=0.5`$. Each TD residual comes from the reward and two adjacent values. Starting from the last step, each step back adds $`\gamma\lambda`$ times the later advantage to the current residual.

In Figure 13.2, the final reward appears only at the third step, yet the first two advantages are also positive. The value predictions rise along the way, and the recursion carries later residuals backward.

With the advantages in hand, a corresponding value-learning target is

```math
\widehat V_t
=\mathrm{sg}\left(\widehat A_t+V_{\mathrm{old}}(s_t)\right),
\qquad\text{(13.8)}
```

where $`\mathrm{sg}`$ is the stop gradient from Chapter 11, which holds the regression target fixed when updating the critic. The resulting targets are $`(1.7,1.9,2.0)`$. If $`\lambda=1`$, the advantages are $`(0.8,0.5,0.2)`$, and all three value targets equal the observed return 2. If $`\lambda=0`$, the advantages are simply $`(0.3,0.3,0.2)`$.

**How a value error changes the expected update.** We said that value errors can enter the expected gradient when $`\lambda\lt1`$. By listing every possible prefix, we can compute the effect exactly. The three responses `3+4 =7 EOS`, `4+3 =7 EOS`, and `3+4 EOS` ($`y_A`$, $`y_B`$, and $`y_C`$ of Chapter 11) have old probabilities $`(0.5,0.25,0.25)`$. The rewards $`(2,1,0)`$ are the user-preference rewards of Chapter 12: the first two responses are correct, but the user likes the first better because its expression follows the order of the problem; the third gives no answer and earns 0. Keep $`\gamma=1`$ and $`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$. At the root, where the model has seen the problem but written nothing, let $`p=\sigma(\alpha)=0.75`$ denote the probability of writing `3+4` first. Two responses begin with `3+4`, with probabilities 0.5 and 0.25 and rewards 2 and 0, respectively; one begins with `4+3`, with probability 0.25 and reward 1. Thus the true continuation values are $`V^\pi(\texttt{3+4})=(0.5\times2+0.25\times0)/0.75=4/3`$ and $`V^\pi(\texttt{4+3})=1`$, so

```math
\frac{\partial J}{\partial\alpha}
=p(1-p)\left(\tfrac43-1\right)=0.0625.
```

Now use a critic with $`V_{\mathrm{old}}(s_1)=1.25`$, $`V_{\mathrm{old}}(\texttt{3+4})=2`$, and $`V_{\mathrm{old}}(\texttt{4+3})=1`$; it overestimates the value after `3+4`, as if a correct expression guaranteed the full reward, and overlooks that the model sometimes stops there. The first-step TD residual is $`0.75`$ after `3+4` and $`-0.25`$ after `4+3`. With $`p=\sigma(\alpha)`$, the score function is $`\partial\log p/\partial\alpha=1-p=0.25`$ for `3+4` and $`\partial\log(1-p)/\partial\alpha=-p=-0.75`$ for `4+3`. Multiplying each residual by its score function and taking the expectation gives

```math
0.75(1-0.75)(0.75)
+0.25(-0.75)(-0.25)=0.1875.
```

This is three times the true gradient, and collecting more trajectories does not correct it. With $`\lambda=1`$ and complete trajectories, the subsequent value terms telescope away and the expectation returns to $`0.0625`$. The comparison concerns only bootstrap bias, not variance.

**Termination and truncation.** These calculations set the value after termination to zero. That is right for a genuine terminal EOS, which leaves no future reward. If a system merely cuts a segment from an environment trajectory that will continue, the boundary generally requires bootstrapping. If the task itself defines reaching the length budget as terminal and assigns a score there, treat it as termination. When code provides only a `done` flag, first find out which case it means.

## 13.4 Why save an old policy?

Now the second question: can one batch of responses support several updates? After the first update the parameters have changed to $`\theta`$, while the responses still come from $`\pi_{\mathrm{old}}`$. To compare the two, define the token probability ratio

```math
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
\qquad\text{(13.9)}
```

The importance sampling of Section 10.3 of the original book uses the probability ratio of the whole sample. For an entire response, the exact weight is

```math
w(y)=\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}
=\prod_t\rho_t(\theta).
```

Under support coverage and integrability,
$`\mathbb E_{\pi_\theta}f=\mathbb E_{\pi_{\mathrm{old}}}[wf]`$.
A long response contains many ratios, and their product can have high variance.

PPO therefore avoids this product and uses a local surrogate in which each token is weighted by its own ratio:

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

What happens away from the sampling point? Equation (13.10) retains the old-policy distribution of prefixes. A token ratio corrects the action distribution **given that prefix**, not the probability of having written the prefix.

An exact identity shows what is missing.

**Lemma 13.2 (Performance difference between two policies).** Let $`\gamma=1`$. Suppose that the rewards are fixed and do not depend on the policy parameters, that trajectories are complete with a finite horizon, and that both policies have the same initial-state distribution. With the exact old-policy advantage,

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

The verification uses the zero terminal value and the common initial-state distribution. Note that the expectation in the lemma is over trajectories of the **new policy**. Suppose instead that states are visited under the old policy while actions are still chosen by the new one. Importance sampling then lets us use old-policy actions as well, at the cost of a factor $`\rho_t`$ in each term, and the result is a surrogate of the form (13.10). The factor $`\rho_t`$ accounts for the change in actions; what is ignored is the change in state visitation. The lemma also requires a fixed reward; the old-policy KL rewards in (13.1) are frozen for the local update and are not the new policy's exact regularized objective.

The further the new policy moves from the old one, the more the visitation distributions usually differ, and the less reliably (13.10) tells us whether true return has improved. This leads to the third question: how do we control the size of an update?

## 13.5 Trust regions and TRPO

Trust Region Policy Optimization, or TRPO, follows directly: if the surrogate is reliable only near the old policy, improve it while limiting policy change. A practical formulation is [2]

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

Here $`d_{\mathrm{old}}`$ is a specified old-policy state-visitation distribution, with time included in the finite-horizon state, and $`\eta_{\mathrm{KL}}`$ is the allowed average KL change. The new policy is the denominator of this KL. This is a local update constraint, distinct from Chapter 12's objective penalty relative to a fixed reference policy.

How do we solve this problem? Near the old parameters, let $`\Delta=\theta-\theta_{\mathrm{old}}`$. A first-order objective approximation and second-order KL approximation give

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

This is the Fisher information matrix. The quadratic form measures the local distribution change caused by a parameter step. The optional reading at the end of this section proves that the second derivative of the KL is exactly this expected outer product of score functions.

If $`F`$ is invertible and $`g\ne0`$, introduce a multiplier $`\kappa>0`$. Differentiating $`g^\top\Delta-\kappa(\tfrac12\Delta^\top F\Delta-\eta_{\mathrm{KL}})`$ gives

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

We can check this result on a prefix with only two actions. After `3+4`, for example, suppose that the next token can only be `=7` or `EOS`. Write the probability of the first action as $`p=\sigma(\theta)`$. The score functions of the two actions are $`1-p`$ and $`-p`$, so

```math
F=p(1-p)^2+(1-p)p^2=p(1-p).
```

At $`p=1/2`$, if only the first action, `=7`, receives reward 1, then $`g=p(1-p)=1/4`$. With $`\eta_{\mathrm{KL}}=0.005`$, (13.14) gives $`\Delta^*=0.2`$ and a new probability of approximately $`0.5498`$. Computed directly, the KL between these two Bernoulli distributions is approximately $`0.00499`$, almost equal to the budget $`0.005`$, so the second-order approximation is accurate for this step.

The derivation also assumed $`g\ne0`$ and an invertible $`F`$. If $`g=0`$, the local linear model supplies no improvement direction; choose $`\Delta=0`$ rather than evaluate (13.14) with a zero denominator. Neural-network parameter redundancy can also make $`F`$ singular, and it is too large to invert explicitly. Practical algorithms use Fisher-vector products, approximate linear solves such as conjugate gradients, damping, and line searches.

TRPO's theoretical analysis explains why updates should be constrained, but its improvement guarantee belongs to an ideal setting. A practical implementation constrains the average KL and uses finite samples and approximate solves, so the effect of each update still has to be checked against true return.

---

**Optional: Why is the second-order approximation of the KL the Fisher matrix?**

Assume that the support is finite and fixed and that the log probabilities are twice differentiable. Fix a state $`s`$ and regard the KL as a function of the new parameters,

```math
D_s(\theta)=\sum_a\pi_{\mathrm{old}}(a\mid s)
\left[\log\pi_{\mathrm{old}}(a\mid s)-\log\pi_\theta(a\mid s)\right].
```

It is zero at $`\theta_{\mathrm{old}}`$. Differentiate once in $`\theta`$. At $`\theta_{\mathrm{old}}`$ the factor $`\pi_{\mathrm{old}}`$ cancels the denominator:

```math
\left.\nabla_\theta D_s\right|_{\theta_{\mathrm{old}}}
=-\sum_a\pi_{\mathrm{old}}(a\mid s)
\left.\frac{\nabla_\theta\pi_\theta(a\mid s)}
{\pi_\theta(a\mid s)}\right|_{\theta_{\mathrm{old}}}
=-\left.\nabla_\theta\sum_a\pi_\theta(a\mid s)\right|_{\theta_{\mathrm{old}}}=0.
```

The first-order term is therefore also zero. For the second derivative, differentiate the score function once more. The quotient rule gives

```math
\nabla_\theta^2\log\pi_\theta
=\nabla_\theta\frac{\nabla_\theta\pi_\theta}{\pi_\theta}
=\frac{\nabla_\theta^2\pi_\theta}{\pi_\theta}
-\left(\nabla_\theta\log\pi_\theta\right)
\left(\nabla_\theta\log\pi_\theta\right)^\top.
```

Take the expectation of both sides over $`a\sim\pi_{\mathrm{old}}`$ at $`\theta_{\mathrm{old}}`$. The denominator of the first term on the right cancels again, leaving $`\sum_a\nabla_\theta^2\pi_\theta(a\mid s)=\nabla_\theta^2 1=0`$. Therefore,

```math
\begin{aligned}
\left.\nabla_\theta^2D_s\right|_{\theta_{\mathrm{old}}}
&=-\mathbb E_{a\sim\pi_{\mathrm{old}}}\left[
\nabla_\theta^2\log\pi_\theta(a\mid s)\right]_{\theta_{\mathrm{old}}}\\
&=-\left.\sum_a\nabla_\theta^2\pi_\theta(a\mid s)\right|_{\theta_{\mathrm{old}}}
+\mathbb E_{a\sim\pi_{\mathrm{old}}}\left[u(s,a)u(s,a)^\top\right]\\
&=\mathbb E_{a\sim\pi_{\mathrm{old}}}\left[u(s,a)u(s,a)^\top\right].
\end{aligned}
```

Finally, average over $`s\sim d_{\mathrm{old}}`$. The second-order matrix becomes $`F`$, and the Taylor expansion is

```math
\mathbb E_{s\sim d_{\mathrm{old}}}D_s(\theta_{\mathrm{old}}+\Delta)
=\tfrac12\Delta^\top F\Delta+o(\|\Delta\|^2).
```

Dropping the higher-order terms gives the constraint in (13.13).

We can check this on the two-action prefix used above. The second derivatives of $`\log\sigma(\theta)`$ and $`\log(1-\sigma(\theta))`$ are both $`-p(1-p)`$. Changing the sign and averaging gives $`p(1-p)`$, the same $`F`$ as the one computed from outer products of score functions.

---

## 13.6 The clipped PPO objective

TRPO solves a constrained problem, which is heavy to implement. Can “do not move too far” be written into the objective itself, so that an ordinary first-order optimizer suffices? PPO-Clip does this [3]. For a sample, define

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

Equation (13.15) contains both a `clip` and a `min`. What does each do? Hold the advantage $`A`$ fixed and view (13.15) as a function of the probability ratio $`\rho`$.

If $`A>0`$,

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

![Figure 13.3: the clipped objective as a function of the probability ratio for positive and negative advantages](../../examples/figures/ppo-clip-en.svg)

**Figure 13.3** The clipped objective for $`\epsilon=0.2`$, with $`A=2`$ on the left and $`A=-2`$ on the right. The curve becomes flat only in the favorable direction: for $`\rho>1.2`$ with a good action and for $`\rho\lt0.8`$ with a bad one.

In Figure 13.3, each case is flat on one side only. Some numerical values:

| Advantage $`A`$ | Ratio $`\rho`$ | Unclipped term $`\rho A`$ | Clipped objective | Interpretation |
|---:|---:|---:|---:|---|
| 2 | 1.4 | 2.8 | 2.4 | Further increase of a good action receives no extra benefit |
| 2 | 0.6 | 1.2 | 1.2 | Reducing a good action remains unfavorable |
| -2 | 0.6 | -1.2 | -1.6 | Further decrease of a bad action receives no extra benefit |
| -2 | 1.4 | -2.8 | -2.8 | Increasing a bad action remains penalized |

Using only $`\mathrm{clip}(\rho)A`$ would also flatten the penalties in the second and fourth rows. The minimum preserves them.

### 13.6.2 What clipping does not guarantee

Each clipped sample term is no larger than its corresponding unclipped term. The clipped objective is therefore a lower bound on the surrogate; it does not bound true return.

PPO also does not project every probability ratio into $`[1-\epsilon,1+\epsilon]`$. Parameters are shared across samples. Even when one sample's own gradient becomes zero, other updates can change its probability. Probabilities of unobserved actions can change as well. Implementations therefore often monitor KL relative to the old policy and stop a round early when the observed change becomes too large.

## 13.7 A response-level PPO calculation

Let us compute the objective in full on numbers. For simplicity, keep the three responses above and temporarily treat each complete response as one contextual-bandit action and ignore its token structure. Let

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

The surrogate has improved. What about the true objective? Every response in this example can be enumerated, so we can compute it. With $`\beta=1`$, the new mean reward is $`1.45`$, the KL is approximately $`0.032769`$, and the objective is approximately $`1.417231`$, exceeding the old value $`1.25`$. The candidate is indeed better. In general, a PPO update can raise the surrogate and still lower the true objective, and it cannot be checked response by response like this, so it has to be evaluated with fresh samples.

## 13.8 Combining the components in RLHF

With advantage estimation and the clipped objective, we can return to the framework of Chapter 12 and assemble a complete RLHF procedure. InstructGPT does this: it uses PPO after demonstration and reward-model training [4]. The first several versions of Llama 2-Chat used only rejection-sampling fine-tuning, which samples several responses to a prompt and performs a supervised update on the one with the highest reward. PPO was added only at the end, starting from the model obtained in this way [5]. Chapter 21 explains how selection changes the data distribution. OpenAI's o1 announcement also reports large-scale reinforcement learning for reasoning, without naming the policy optimizer [6].

In an implementation, the identities of the models are the easiest thing to confuse. The following five roles must be distinguished, although they need not be five large models resident in memory at the same time.

| Role | Updated within this round? | Purpose |
|---|---|---|
| Current policy $`\pi_\theta`$ | Yes | Computes current log probabilities and receives policy updates |
| Old policy $`\pi_{\mathrm{old}}`$ | No | Generates rollouts and supplies ratio denominators |
| Reference policy $`\pi_{\mathrm{ref}}`$ | No | Defines the regularization cost |
| Reward model $`r_\psi`$ | Usually no | Scores completed responses |
| Value model $`V_\phi`$ | Yes | Predicts remaining return and supports advantage estimation |

For the old policy, for example, it is enough to store its log probabilities and the old value predictions as tensors after sampling; no model copy has to be kept. The reference and old policies may coincide in the first round, but they generally separate later.

The value model is trained alongside the policy. A value loss is

```math
L_V(\phi)=\frac{1}{2B}\sum_{i,t}
\left(V_\phi(s_{i,t})-\widehat V_{i,t}\right)^2,
\qquad \widehat V_{i,t}\text{ is detached}.
\qquad\text{(13.19)}
```

The policy loss for minimization is $`L_\pi=-L^{\mathrm{clip}}`$. Some implementations also add entropy bonuses, value clipping, reward normalization, or auxiliary supervised losses. These are not part of (13.15); they are further modifications. If policy and value models share parameters, the value loss also affects the policy through those shared parameters.

Optimizing the reward alone has a side effect: the model gets worse on some public language tasks. InstructGPT's remedy is PPO-ptx, which mixes pretraining language-model gradients into the PPO updates. Unless stated otherwise, “InstructGPT” in that paper means this version [4]. In our notation,

```math
J_{\mathrm{total}}(\theta)
=J_\beta(\theta)+\alpha_{\mathrm{ptx}}
\mathbb E_{z\sim\mathcal D_{\mathrm{pretrain}}}[\log\pi_\theta(z)],
\qquad \alpha_{\mathrm{ptx}}\ge0.
\qquad\text{(13.20)}
```

The second term is still maximum likelihood on pretraining data, now added to an RL objective. We use $`\alpha_{\mathrm{ptx}}`$ to distinguish its weight from the discount factor $`\gamma`$.

### Algorithm 13.1: A teaching implementation of PPO-RLHF

```text
Inputs: initial policy πθ, value model Vφ, frozen reward model rψ,
        fixed reference π_ref, prompt distribution D,
        coefficients β, ε, λ, learning rates α_θ, α_φ, a KL threshold.
Assumptions: finite horizon, γ = 1, rollout behavior equals π_old.
Goal: improve the KL-regularized expected reward of Chapter 12.

Repeat for several rollout rounds:
  1. Save π_old ← πθ and V_old ← Vφ.
  2. Sample B prompts and generate one complete response to each
     with π_old.
  3. At every response position store log π_old(a_t|s_t),
     log π_ref(a_t|s_t), and V_old(s_t).
  4. Score each response and form the regularized rewards:
       r_t ← 1{t=T} rψ(x,y)
             - β [log π_old(a_t|s_t) - log π_ref(a_t|s_t)].
  5. Within each response, set V_old(s_{T+1}) = 0 and A_hat_{T+1} = 0,
     and for t = T, T-1, ..., 1 compute
       δ_t        ← r_t + V_old(s_{t+1}) - V_old(s_t),
       A_hat_t    ← δ_t + λ A_hat_{t+1},
       V_target_t ← A_hat_t + V_old(s_t).
  6. Repeat a limited number of updates (the B responses may be
     split into minibatches; B below is then the number of
     responses in the minibatch):
       a. Compute log πθ(a_t|s_t) on the stored prefixes.
       b. ρ_t ← exp(log πθ(a_t|s_t) - log π_old(a_t|s_t)).
       c. L_clip ← (1/B) Σ_i Σ_t min( ρ_t A_hat_t,
                       clip(ρ_t, 1-ε, 1+ε) A_hat_t ).
       d. Policy update: θ ← θ + α_θ ∇θ L_clip.
       e. Value update:  L_V ← (1/(2B)) Σ_i Σ_t (Vφ(s_t) - V_target_t)²,
                         φ ← φ - α_φ ∇φ L_V.
       f. If the KL of the current policy relative to π_old exceeds
          the threshold, end the updates of this round.
  7. Discard the data of this round and return to step 1.

Output: the trained policy πθ.
```

A few details deserve attention. Step 2 must record the positions of EOS and of task termination, so that the recursion in step 5 knows where to start and where the value is set to zero. The advantages and value targets from step 5 are both detached. When step 6c sums over tokens, prompt tokens, padding, and tool observations are not actions chosen by the policy and must be masked out. A generated EOS is a stopping action chosen by the policy and should be handled consistently with the task definition.

During training it is also common to record the clipping fraction, the share of tokens whose ratio is clipped, together with the KL relative to the old policy, to judge whether the updates are too large. Step 7 discards old data because the ratio denominators describe only the sampling policy of this round; reusing older data requires the methods of Chapter 20. Frameworks differ in their default aggregation, reward, and masking conventions, so check these first when reproducing a result.

How large are these coefficients in practice? InstructGPT uses $`\epsilon=0.2`$ and $`\beta=0.02`$ and applies no discount when estimating advantages. Each round samples 512 responses, splits them at random into 8 minibatches, and passes over them only once before discarding them [4]. The number of repetitions in step 6 can thus be very small.

## 13.9 Value models for long responses

The response in Section 13.3.3 had three tokens, and its values were simply given. In mathematical reasoning a response often runs to thousands of tokens, and a verifier scores it once, after the last one. Where is the value model supposed to learn what a half-written prefix is worth? And if it learns badly, where does the policy end up?

We keep the notation of Section 13.3 and set $`\gamma=1`$ and $`\beta=0`$, so the only stepwise reward left is the final one, $`R`$.

### 13.9.1 How far does the final reward reach?

Begin by separating what GAE takes from the actual reward and what it takes from the value model. When the reward arrives only at the end, every earlier TD residual is a difference of two adjacent values, and the last one is $`R-V_{\mathrm{old}}(s_T)`$. Substitute these into (13.7). The value $`V_{\mathrm{old}}(s_{t+l})`$ appears in one residual with coefficient $`\lambda^{l-1}`$ and in the next with $`-\lambda^l`$, for a total of $`(1-\lambda)\lambda^{l-1}`$. Hence

```math
\widehat A_t^{\mathrm{GAE}}
=\lambda^{T-t}R
+(1-\lambda)\sum_{l=1}^{T-t}\lambda^{l-1}V_{\mathrm{old}}(s_{t+l})
-V_{\mathrm{old}}(s_t).
\qquad\text{(13.21)}
```

The coefficients in the first two parts sum to exactly 1. GAE therefore estimates the future return by a weighted average of the actual reward and the value predictions along the way, then subtracts the current value. The reward's share of that average is $`\lambda^{T-t}`$, which shrinks with distance from the end.

Take the common choice $`\lambda=0.95`$. At 20 tokens from the end, the reward still holds a share of about $`0.36`$. At 100 tokens the share is $`0.95^{100}\approx0.0059`$, and at 1000 tokens it is about $`5\times10^{-23}`$, effectively nothing. The same $`\lambda`$ thus means different things at different lengths. In a response of a few dozen tokens the reward acts directly on every position; in one of several thousand, the advantage at most positions is determined almost entirely by the value model.

With an accurate value model this does no harm, since the model has already carried the final outcome forward to earlier prefixes. Early in training, however, it is often inaccurate. Consider the extreme case in which it has learned nothing and outputs the same constant $`c`$ for every prefix. Equation (13.21) becomes

```math
\widehat A_t^{\mathrm{GAE}}=\lambda^{T-t}(R-c).
```

For $`\lambda\lt1`$, early tokens receive almost no update signal. For $`\lambda=1`$, every token receives $`R-c`$.

Why not simply make the value model accurate as soon as possible? The trouble lies in its learning target. If (13.8) is built with the same $`\lambda`$, the target is the sum of the first two parts of (13.21), and at early positions that is almost entirely the model's own old predictions. If the old predictions are inaccurate, so is the new target.

We state the result first. Write the old model's error as $`e(s)=V_{\mathrm{old}}(s)-V^{\pi_{\mathrm{old}}}(s)`$. The average amount by which the value target is off is then

```math
\mathbb E[\widehat V_t\mid s_t]-V^{\pi_{\mathrm{old}}}(s_t)
=(1-\lambda)\,\mathbb E\left[
\sum_{l=1}^{T-t}\lambda^{l-1}e(s_{t+l})\,\middle|\,s_t\right].
\qquad\text{(13.22)}
```

The right-hand side is a weighted sum of the old errors at later prefixes, with larger weights on those closer to the current position. Suppose every unfinished prefix is overestimated by $`\varepsilon`$ and the remaining length is fixed at $`T-t`$. The right-hand side is then $`\varepsilon(1-\lambda^{T-t})`$. With $`\lambda=0.95`$ and $`T-t=100`$, fitting this round's target perfectly still leaves 99.4% of the error. Further rounds clear the error gradually from the end toward the front, but the policy is changing meanwhile, and so are the values to be learned. With $`\lambda=1`$ the right-hand side is zero: errors in the old predictions no longer enter the target. The methods of Section 13.9.3 build on this result.

Where does (13.22) come from? Write each old prediction in the target as the exact value plus an error. The errors together give the right-hand side. What remains is the same weighted average with exact values in it. We therefore need to show only one thing: the weighted average formed with exact values has conditional expectation exactly $`V^{\pi_{\mathrm{old}}}(s_t)`$.

The key is that all intermediate rewards are zero. As the response continues, the exact value goes up or down, but its average under the old policy does not change. We would like one symbol for “the value $`l`$ steps later,” and there is a small difficulty: responses differ in length, and after $`l`$ steps some may have ended and have no prefix left to evaluate. In that case we use the reward already obtained. That is, let $`U_l=V^{\pi_{\mathrm{old}}}(s_{t+l})`$ if the response has not ended when it reaches $`s_{t+l}`$. If it has ended, let $`U_l=R`$, which stays fixed from then on. With zero intermediate rewards and $`\gamma=1`$, the Bellman equation is simply $`V^{\pi_{\mathrm{old}}}(s_t)=\mathbb E[U_1\mid s_t]`$. Applying the same equation at each later state gives

```math
V^{\pi_{\mathrm{old}}}(s_t)
=\mathbb E[U_1\mid s_t]
=\mathbb E\big[\mathbb E[U_2\mid s_{t+1}]\,\big|\,s_t\big]
=\mathbb E[U_2\mid s_t]
=\cdots
=\mathbb E[U_l\mid s_t].
```

Check this on the three responses, where the exact value at the root is $`1.25`$. After the first token the average value is $`0.75\times\tfrac43+0.25\times1=1.25`$. After the second, `3+4 =7` has value 2, `3+4 EOS` has ended with reward 0, and `4+3 =7` has value 1, so the average is $`0.5\times2+0.25\times0+0.25\times1=1.25`$. Neither token changes it.

Now return to the weighted average. For $`\lambda\lt1`$, the coefficient of $`R`$ can be written as $`\lambda^{T-t}=(1-\lambda)\sum_{l>T-t}\lambda^{l-1}`$, which supplies exactly the weights of the terms $`U_l=R`$ after the response has ended. Hence

```math
\begin{aligned}
&\mathbb E\left[\lambda^{T-t}R
+(1-\lambda)\sum_{l=1}^{T-t}\lambda^{l-1}V^{\pi_{\mathrm{old}}}(s_{t+l})
\,\middle|\,s_t\right]\\
&\quad=(1-\lambda)\sum_{l=1}^{\infty}\lambda^{l-1}\,
\mathbb E[U_l\mid s_t]
=V^{\pi_{\mathrm{old}}}(s_t).
\end{aligned}
```

For $`\lambda=1`$ the weighted average is $`R`$ itself, and its conditional expectation is again $`V^{\pi_{\mathrm{old}}}(s_t)`$. This proves (13.22).

### 13.9.2 Working it out on the three responses

How much do value errors change the policy gradient? Section 13.3.3 already computed one endpoint. There the value model overestimated the value after `3+4`, and at $`\lambda=0`$ the expected gradient at the root was $`0.1875`$, three times the true $`0.0625`$. We now fill in the intermediate values of $`\lambda`$.

Keep the probabilities $`(0.5,0.25,0.25)`$, the rewards $`(2,1,0)`$, and the values $`V_{\mathrm{old}}(s_1)=1.25`$, $`V_{\mathrm{old}}(\texttt{3+4})=2`$, and $`V_{\mathrm{old}}(\texttt{4+3})=1`$. Give the two longer prefixes their exact values, $`V_{\mathrm{old}}(\texttt{3+4 =7})=2`$ and $`V_{\mathrm{old}}(\texttt{4+3 =7})=1`$. There is then a single error: the true value after `3+4` is $`4/3`$, and the model overestimates it by $`2/3`$.

For each response, write down the TD residuals and use the recursion to get the first-step advantage:

- `3+4 =7 EOS`: residuals $`(0.75,0,0)`$, advantage $`0.75`$.
- `3+4 EOS`: residuals $`(0.75,-2)`$, advantage $`0.75-2\lambda`$.
- `4+3 =7 EOS`: residuals $`(-0.25,0,0)`$, advantage $`-0.25`$.

Given `3+4`, the first two responses have conditional probabilities $`2/3`$ and $`1/3`$, so the expected advantage is $`0.75-\tfrac23\lambda`$. The score functions of `3+4` and `4+3` are $`0.25`$ and $`-0.75`$, and the expected gradient is

```math
0.75\times0.25\left[\left(0.75-\tfrac23\lambda\right)-(-0.25)\right]
=0.0625+0.125(1-\lambda).
\qquad\text{(13.23)}
```

The first term is the true gradient. The second is the bias, which falls linearly as $`\lambda`$ grows. The variance is just as direct. The single-sample gradients of the three responses are $`0.1875`$, $`0.1875-0.5\lambda`$, and $`0.1875`$; only `3+4 EOS`, with probability 0.25, differs from the others. The variance is therefore $`0.25\times0.75\times(0.5\lambda)^2=0.046875\lambda^2`$.

| $`\lambda`$ | Expected advantage after `3+4` | Expected gradient | Gradient bias | Gradient variance, one response |
|---:|---:|---:|---:|---:|
| 0 | 0.7500 | 0.1875 | 0.1250 | 0 |
| 0.5 | 0.4167 | 0.1250 | 0.0625 | 0.0117 |
| 1 | 0.0833 | 0.0625 | 0 | 0.0469 |

Bias goes down as variance goes up. If we average $`N`$ independent responses to the same prompt, the mean squared error is the squared bias plus $`1/N`$ of the variance. At $`N=1`$ the three rows give $`0.0156`$, $`0.0156`$, and $`0.0469`$, so $`\lambda=1`$ is worst. At $`N=64`$ they give $`0.0156`$, $`0.0041`$, and $`0.0007`$, and $`\lambda=1`$ is best. More samples reduce only the variance; the bias from the value model stays where it was.

Now look at the choice made at prefix `3+4` itself. With $`\lambda=0`$, the inaccurate values give `=7` and `EOS` advantages of $`0`$ and $`-2`$, while the true advantages are $`2/3`$ and $`-4/3`$. Both are too low by $`2/3`$, their difference is still 2, and the expected gradient of this choice is unchanged. This is the conclusion of Section 13.3.2: a value error at the current state amounts to a different baseline. The damage is done one step earlier, where the policy decides whether to begin with `3+4` at all.

One action is especially exposed: `EOS`. The value after termination is zero by definition and carries no error, whereas any unfinished prefix may carry one. Suppose every unfinished prefix is underestimated by $`c`$. At prefix `3+4`, the advantage of `EOS` rises by $`c`$ but that of `=7` only by $`\lambda c`$, so stopping without an answer looks better than it is. Exercise 13.6 completes the calculation. Yuan et al. saw something similar in long reasoning tasks. After they initialized the value model from a reward model, its predictions were lower for earlier prefixes; as soon as PPO training began, responses became markedly shorter and performance fell. Their explanation is that predictions rising along the response give early tokens systematically inflated advantages [7]. The calculation above adds another mechanism: if those predictions lie below the true values, `EOS` gains more than continuing does, and the policy again leans toward stopping early.

### 13.9.3 Learn the value first, then decide how far to trust it

Knowing where the error enters, we can act in three places: the value model before training starts, the value target, and the advantage used by the policy. Of the three measures below, the first two were proposed in VC-PPO [7]; VAPO adopts them and adds the third [8].

**Value pretraining.** A reward model has learned to score finished responses, and a language model has learned to predict the next token. Neither set of weights comes with knowledge of how well the current policy will do from a given prefix. So hold the policy fixed at first, sample responses from it, and regress the value model at every prefix onto the observed return $`G_t`$. Start PPO once the value loss and similar metrics have come down. Why does regression onto a random return recover its expectation? Expand the squared error around $`V^{\pi_{\mathrm{old}}}(s_t)`$; the cross term has conditional expectation zero, leaving

```math
\mathbb E\left[(V_\phi(s_t)-G_t)^2\mid s_t\right]
=\left(V_\phi(s_t)-V^{\pi_{\mathrm{old}}}(s_t)\right)^2
+\mathrm{Var}(G_t\mid s_t).
```

The second term does not depend on $`\phi`$, so the minimizer is the true value. Randomness in the return means that more samples are needed, but it does not move the minimizer.

**Decoupled GAE.** Once PPO starts, the value model must keep learning as the policy changes. Equation (13.22) favors $`\lambda=1`$ for the value target, while the policy gradient is more directly affected by variance and still prefers a smaller $`\lambda`$. Since the two sides want different things, give each its own parameter:

```math
\widehat A_t=\widehat A_t^{\mathrm{GAE}(\lambda_\pi)},\qquad
\widehat V_t=\mathrm{sg}\left(
\widehat A_t^{\mathrm{GAE}(\lambda_V)}+V_{\mathrm{old}}(s_t)\right),
\qquad \lambda_V=1,\quad \lambda_\pi\lt1.
\qquad\text{(13.24)}
```

VC-PPO uses $`\lambda_\pi=0.95`$ [7]. In Algorithm 13.1 the change affects only step 5, which now makes two backward passes, one for the value targets and one for the policy advantages. With only a final reward, the value target at $`\lambda_V=1`$ is simply $`R`$.

**Length-adaptive $`\lambda`$.** What remains is the problem of Section 13.9.1: one $`\lambda_\pi`$ does not suit both short and long responses. The coefficients of the TD residuals in (13.7) sum to about $`1/(1-\lambda)`$, which can be read roughly as how many tokens ahead the advantage looks. At $`\lambda=0.95`$ that is 20. VAPO makes this range proportional to the length $`T`$ of the whole response, so all positions in one response share the same $`\lambda_\pi`$:

```math
\frac1{1-\lambda_\pi}=\alpha_{\mathrm{len}}T
\quad\Longrightarrow\quad
\lambda_\pi(T)=1-\frac1{\alpha_{\mathrm{len}}T}.
\qquad\text{(13.25)}
```

Here $`\alpha_{\mathrm{len}}`$ is a hyperparameter. With $`\alpha_{\mathrm{len}}=0.05`$, the advantage always looks ahead over 5% of the response. At $`T=400`$, $`\lambda_\pi`$ is exactly $`0.95`$; at $`T=2000`$ it is $`0.99`$; at $`T=8000`$ it is $`0.9975`$. For responses shorter than 20 tokens the formula turns negative, and an implementation must clip it at 0.

Does the reward now reach the beginning directly? With $`\alpha_{\mathrm{len}}=0.05`$ as before, still no. Its share $`\lambda_\pi^{T-t}`$ is now approximately $`\exp[-(T-t)/(\alpha_{\mathrm{len}}T)]`$. At a distance of 5% of the length from the end, about $`0.37`$ remains; at the beginning, only $`e^{-20}\approx2\times10^{-9}`$. After this change to $`\lambda_\pi`$, every response has a final stretch, proportional to its length, that receives the reward directly; earlier tokens still depend on the value model. The first two measures therefore cannot be skipped: tuning $`\lambda_\pi`$ makes sense only once the value model is accurate. A larger $`\alpha_{\mathrm{len}}`$ lengthens the stretch that receives the reward directly, but the variance of the advantages grows with it.

How much does each of the three measures contribute? VAPO trains from the Qwen2.5-32B base model with $`\alpha_{\mathrm{len}}=0.05`$. Its authors remove one measure at a time and evaluate on the competition problems of AIME 2024; the score is the pass rate averaged over 32 samples [8].

| Method | Score on AIME 2024 |
|---|---:|
| Plain PPO | 5 |
| VAPO without value pretraining | 11 |
| VAPO without decoupled GAE | 33 |
| VAPO without length adaptation | 45 |
| Full VAPO | 60 |

Without value pretraining, the score falls almost back to that of plain PPO. This agrees with the analysis above: until the value model is accurate, the later adjustments cannot help. VAPO also makes several changes that do not concern the value model. Chapter 16 discusses two of them, a higher upper clipping bound and averaging over tokens.

### 13.9.4 Keep the value model or replace it?

Another idea is to train no value model and estimate values directly by sampling. Language generation makes this convenient: hand any prefix back to the policy, and it can continue from there. VinePPO does so. From a prefix $`s`$ it samples $`K`$ independent continuations, giving $`K`$ complete responses $`y^{(1)},\ldots,y^{(K)}`$, and uses their mean reward as the value [9]:

```math
\widehat V_{\mathrm{MC}}(s)=\frac1K\sum_{k=1}^{K}R(x,y^{(k)}),
\qquad
\widehat A_t=r_t+\widehat V_{\mathrm{MC}}(s_{t+1})-\widehat V_{\mathrm{MC}}(s_t).
\qquad\text{(13.26)}
```

This estimate has no fitting error. At the prefix `3+4`, a continuation earns 2 with probability $`2/3`$ and 0 with probability $`1/3`$, which averages to $`4/3`$, so the expected gradient at the root is $`0.0625`$ even with $`K=1`$. The price is $`K`$ extra continuations at every position to be valued. VinePPO therefore values reasoning steps rather than individual tokens, with $`K=9`$ by default [9]. Section 17.4 will use the same continuation success rates to label reasoning steps.

Repeated continuations have another use: they tell us how accurate a value model is. A common metric is the explained variance, which is 1 minus the ratio of the squared prediction errors to the squared deviations of the true values from their mean. A perfect model scores 1. Yet a high explained variance does not make the advantages reliable. Here is a small example. Take two adjacent prefixes from each of two problems, with true values $`(0.1,0.2)`$ and $`(0.8,0.9)`$, and suppose the value model outputs $`(0.15,0.15)`$ and $`(0.85,0.85)`$. The squared errors sum to $`4\times0.05^2=0.01`$ and the squared deviations to $`2\times(0.4^2+0.3^2)=0.5`$, so the explained variance is $`0.98`$. Within each problem, however, the model gives both prefixes the same number, and the gain of $`0.1`$ from the step between them is invisible. Problems differ greatly in difficulty, and telling hard ones from easy ones is enough for a high explained variance, whereas an advantage needs the small differences between adjacent prefixes of one response. When checking a value model, then, look beyond the value loss: sample several continuations from a few prefixes and compare the results with its predictions.

The VinePPO authors made such a check with DeepSeekMath 7B on MATH, a dataset of mathematics problems. They sampled 256 continuations from each reasoning step and took the mean reward as ground truth. The errors of the value model grew toward the later part of the reasoning. When asked to pick the best of five candidate next steps, it did about as well as random choice for most of training. Its explained variance nevertheless reached $`0.7`$–$`0.9`$ across tasks, which looks well trained [9].

A still cheaper approach does not estimate values at intermediate prefixes at all; Chapter 15 is devoted to methods of this kind. Set $`\lambda=1`$ in (13.21) and replace $`V_{\mathrm{old}}(s_t)`$ by the mean reward $`b`$ of several responses to the same prompt; every token then receives $`R-b`$. For `3+4 =7 EOS` with $`b=1.25`$, the three advantages are $`(0.75,0.75,0.75)`$. An exact value model with $`\lambda=1`$ gives $`(0.75,0.667,0)`$: once `3+4 =7` has been written, a reward of 2 is certain, and the last step has no credit to earn.

The choice between a value model and a group mean turns on whether such distinctions between positions can be trusted. A group mean saves a model and has no bootstrap bias, but it needs several responses per prompt and cannot tell which step mattered. A value model can tell positions apart, provided it is accurate; otherwise the distinctions are just another source of error. The two can also be combined: VAPO trains a value model and still samples several responses per prompt [8].

A group mean also takes one thing for granted: the samples being compared start from the same state. This holds when each response answers the same problem from the beginning, but long-horizon agent tasks break it. An agent interacts with its environment for many turns. When the context is nearly full, the earlier history is compressed into a summary, and work continues from there. Trajectories for the same task are thus cut at different places. One may finish in a single segment and another in several, and the summary that opens each segment is different.

What happens if we still subtract the group mean? Suppose a group has mean reward $`0.5`$, and one trajectory had finished most of the work when it was compressed, so that continuing from its summary succeeds with probability $`0.9`$. If the later segment succeeds, the group mean gives it an advantage of $`0.5`$, although it is only $`0.1`$ better than average. If it fails, the group mean gives $`-0.5`$, whereas the correct value is $`-0.9`$. An accurate value model can evaluate the prefix containing the summary directly, with no other trajectory for comparison. CompactionRL does exactly this. Instead of comparing within a group, it goes back to PPO with a trained value model and samples a single trajectory per prompt. The authors give two reasons. Comparison within a group does not account for the different intermediate states of the segments. Compression also makes the running times of trajectories more uneven, so a group must wait for its slowest member and the data become more outdated [11]. Section 19.8.4 explains how advantages are joined across segments and how the summaries themselves are trained.

---

**Optional: Results with a value model and with group comparison**

Which does better, a value model or group comparison? This block refers to GRPO in Chapter 15 and DAPO in Chapter 16 and is best read after Chapter 16. GRPO is the standard method of group comparison, and DAPO is an improved version of it. The first two rows below come from the Seed1.5-Thinking report. Their scores are pass rates averaged over 32 samples, and the 150B mixture-of-experts (MoE) model was trained for a limited number of steps [10]. The last two rows come from the CompactionRL experiments, where the tasks are modifying code repositories (SWE-bench Verified) and operating a command line (Terminal-Bench 2.0). The model is GLM-4.5-Air after SFT. The baseline there is a GRPO method that uses group comparison, and both methods train task execution and summaries together. SWE-bench Verified is represented by 200 randomly drawn tasks, and the scores are pass rates for a single attempt [11].

| Model and benchmark | With a value model | Group comparison |
|---|---:|---:|
| Qwen-32B, AIME | VAPO, 60% | DAPO, 50% |
| 150B MoE, AIME | VAPO, 79% | DAPO, 73% |
| GLM-4.5-Air, SWE-bench Verified | CompactionRL, 66.4% | GRPO method, 61.8% |
| GLM-4.5-Air, Terminal-Bench 2.0 | CompactionRL, 26.2% | GRPO method, 21.3% |

The method with a value model scores higher in all four rows. The methods in each pair, however, differ in more than the value model. CompactionRL, for example, also averages its loss over tokens, and without this its score on SWE-bench Verified falls to 60.0%, so a value model alone is not enough. It also uses the measures of Section 13.9.3: it pretrains the value model and lets $`\lambda`$ depend on length, with $`\alpha_{\mathrm{len}}`$ set to $`1.5`$. The authors report that the method is used in the RL training of GLM-5.2 [11].

---

## 13.10 Summary

This chapter introduced PPO and used it to complete the training procedure of RLHF. The contents are summarized as follows.

- Section 13.2 started from the policy gradient of Chapter 11. It replaced the whole reward multiplying each score function first by the return from the current step onward and then by an advantage. Subtracting a baseline that does not depend on the action leaves the expected gradient unchanged, and an advantage tells us how much better an action is than the average at its state.
- Section 13.3 introduced GAE, which mixes multistep estimators with one parameter $`\lambda`$. By Lemma 13.1, the mixture is a weighted sum of TD residuals, so one backward pass computes all advantages. A smaller $`\lambda`$ relies more on the value model, whose errors may then enter the expected gradient. A larger $`\lambda`$ relies more on actual rewards and is exposed to more randomness.
- Section 13.4 explained how responses from an old policy can support several updates. The surrogate weights each token by its own probability ratio. Its gradient is correct at the old policy, but it ignores the change in state visitation, so it is reliable only nearby. Lemma 13.2 shows exactly what is ignored.
- Section 13.5 introduced TRPO, which limits the average KL between the old and new policies and obtains the step from the Fisher information matrix, which is the second derivative of the KL at the old policy. It explains why an update should be measured by how much the policy distribution changes.
- Sections 13.6 and 13.7 introduced the clipped objective of PPO and computed it on the three responses. Clipping removes the extra benefit of moving further in the favorable direction, so an ordinary first-order optimizer can be used. It does not bound every probability ratio, and an increase in the surrogate does not guarantee an increase in the true objective.
- Section 13.8 assembled the components into Algorithm 13.1. The most important point in an implementation is to keep the roles of the models apart. In particular, the old policy supplies the ratio denominators, whereas the reference policy defines the regularization cost.
- Sections 13.9.1 and 13.9.2 examined long responses. The share of the final reward in GAE decays with distance from the end, so the advantages at most positions depend on the value model, and more samples do not remove the bias caused by its errors.
- Sections 13.9.3 and 13.9.4 introduced the remedies. We can pretrain the value model, use separate $`\lambda`$ values for the value target and the policy advantage, and adjust $`\lambda`$ with length. We can also estimate values by sampling, or use no intermediate values at all. When context compression cuts trajectories into different numbers of segments, group comparison loses its common starting point, and a value model becomes useful again.

This chapter combined the actor-critic method of the original book with the regularized reward of Chapter 12. The resulting procedure needs a reward model, a value model, and repeated sampling. The next two chapters simplify it in two directions: Chapter 14 updates the policy directly with preference data, and Chapter 15 removes the value model.

## 13.11 Questions and answers

**Q: Is PPO the same as RLHF?**

PPO is a policy optimization algorithm. RLHF describes learning from objectives constructed using human feedback. RLHF can use other optimizers, and PPO can optimize program-verification rewards or other nonhuman signals.

**Q: Why does PPO use a critic when REINFORCE need not?**

A critic supplies a value baseline and bootstrap estimates, trading extra computation and approximation error for potentially lower variance. The clipping formula itself only needs advantage estimates. They need not come from a separate critic. Chapter 15 discusses alternatives without a trained value model.

**Q: Is reducing $`\epsilon`$ equivalent to increasing $`\beta`$?**

No. The clipping parameter controls a local update relative to the old policy, while $`\beta`$ defines the objective relative to a fixed reference. Many small updates can accumulate into a large departure from that reference.

**Q: Why not replace old log probabilities with current ones after every update?**

That would change the ratio denominator so that it no longer describes the distribution that generated the batch. Recomputing probabilities with the unchanged old checkpoint is valid, but usually unnecessary when its values have been cached. What must remain fixed is the sampling distribution represented by the denominator.

**Q: Can the reward model and critic start from the same weights?**

Yes. The value model of InstructGPT is initialized from its reward model [4]. This is only an initialization choice, however, and their later objectives differ: the reward model evaluates completed responses, while the critic estimates the remaining return under the current policy, which keeps changing. For long responses this initialization is not enough, and the value model should first be pretrained as in Section 13.9.3.

**Q: With $`\lambda=1`$ there is no bootstrap bias. Why not use it for the policy too?**

Because of variance. At $`\lambda=1`$, the advantage at every position carries the randomness of everything written afterward. In the table of Section 13.9.2 it has the largest variance and, with few samples, the largest total error. Which side matters more depends on the task and the batch. Yuan et al. fix $`\lambda_V=1`$ and compare $`\lambda_\pi=0.9`$, $`0.95`$, $`0.99`$, and $`1`$ on Qwen2.5-32B; the single-attempt pass rates on AIME are 34.3%, 41.3%, 41.9%, and 29.4%, so $`1`$ is worst [7]. The VinePPO authors, tuning PPO with a 1.1B model on MATH and GSM8K, searched from $`0.95`$ to $`1`$ and selected $`1`$ instead [9].

**Q: For training agents, should we compare within groups or train a value model?**

First ask whether the trajectories in a group start from the same state. If they do, and each runs without interruption, the group mean is a suitable baseline and saves a model. If trajectories are compressed and segmented along the way, or their running times differ widely, the group mean no longer matches the starting point of each segment, and waiting for the slowest trajectory slows training down. A value model is then the better choice, provided it is first made accurate by the methods of Section 13.9.3.

**Q: Once $`\lambda`$ depends on response length, is the expected advantage still correct when the values are exact?**

Not in general. With a fixed $`\lambda`$, later residuals have conditional expectation zero, and a fixed coefficient leaves it at zero. Now the coefficient depends on how long the response eventually becomes, and hence on later actions. Return to the three responses, with exact values and $`\alpha_{\mathrm{len}}=2/3`$, so that $`\lambda_\pi=0.5`$ at $`T=3`$ and $`\lambda_\pi=0.25`$ at $`T=2`$. After `3+4`, the second residual is $`2/3`$ with probability $`2/3`$ and $`-4/3`$ with probability $`1/3`$. Its weighted expectation is $`\tfrac23\times0.5\times\tfrac23-\tfrac13\times0.25\times\tfrac43=\tfrac19`$, and the expected advantage moves from $`1/12\approx0.083`$ to $`7/36\approx0.194`$. Length adaptation is a useful compromise, but the accuracy result for a fixed $`\lambda`$ does not carry over to it.

## 13.12 Exercises and solutions

### Exercise 13.1: The endpoints of GAE

Using the rewards and values in Section 13.3.3, compute the advantages for $`\lambda=0`$ and $`\lambda=1`$ and explain their difference.

**Solution.** At $`\lambda=0`$, the result is $`(0.3,0.3,0.2)`$. At $`\lambda=1`$, it is $`(0.8,0.5,0.2)`$. The latter subtracts the current value from the observed return; the former uses one reward and a next-state value estimate.

### Exercise 13.2: Clipping directions

Let $`A=-3`$ and $`\epsilon=0.2`$. Compute the clipped objective at $`\rho=0.5`$ and $`\rho=1.5`$.

**Solution.** The first value is $`\min(-1.5,-2.4)=-2.4`$; the second is $`\min(-4.5,-3.6)=-4.5`$. Increasing a bad action remains penalized beyond the upper clipping threshold.

### Exercise 13.3: Token ratios and response ratios

A three-token response has ratios $`1.1`$, $`0.9`$, and $`1.2`$. Find the exact response importance weight. Can the average ratio replace it?

**Solution.** The exact weight is $`1.1\times0.9\times1.2=1.188`$. The average is approximately $`1.0667`$. They are different quantities, and the average does not satisfy the exact importance-sampling identity in general.

### Exercise 13.4: The surrogate gradient at the old policy

Prove
$`\nabla_\theta\rho_t(\theta)=\rho_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)`$
and use it to explain (13.11).

**Solution.** The denominator is constant during differentiation. At the old parameters, $`\rho_t=1`$, giving the advantage-weighted score function. The advantage must be detached in this calculation.

### Exercise 13.5: Two roles for KL

In every round, the KL of a model relative to the preceding round is small, but its KL relative to the initial SFT model has become large. Does this contradict PPO clipping?

**Solution.** No. Small changes in each round can accumulate into a large overall change, and clipping does not put a hard bound on the KL of a round either. The KL relative to the fixed reference policy and independent quality metrics must therefore be monitored as well.

### Exercise 13.6: Underestimated values and early stopping

Use the three responses of Section 13.9.2. Suppose the value model underestimates every unfinished prefix by $`c`$, so $`V_{\mathrm{old}}(s)=V^\pi(s)-c`$, while the value after termination is still zero. Find the advantages of `=7` and `EOS` at prefix `3+4`. At $`\lambda=0`$, how large must $`c`$ be to reverse the direction of the update?

**Solution.** The true values are $`V^\pi(\texttt{3+4})=4/3`$ and $`V^\pi(\texttt{3+4 =7})=2`$. `EOS` ends the response at once, so its advantage is $`0-(4/3-c)=-4/3+c`$. After `=7`, the two residuals are $`(2-c)-(4/3-c)=2/3`$ and $`2-(2-c)=c`$, giving the advantage $`2/3+\lambda c`$. The difference is $`2-(1-\lambda)c`$, compared with a true value of 2. For $`c=1`$ it is 1 at $`\lambda=0`$, 1.5 at $`\lambda=0.5`$, and 2 again at $`\lambda=1`$. With $`\lambda=0`$ and $`c>2`$ the difference is negative, and the update raises the probability of `EOS` even though only writing the answer earns a reward.

### Exercise 13.7: A length-dependent $`\lambda`$

Let $`\alpha_{\mathrm{len}}=0.05`$. For responses of length 400, 2000, and 8000, use (13.25) to find $`\lambda_\pi`$, then find the share held by the actual reward at 100 tokens from the end. What happens with a fixed $`\lambda=0.95`$?

**Solution.** The values of $`\lambda_\pi`$ are $`0.95`$, $`0.99`$, and $`0.9975`$. The reward's share is $`\lambda_\pi^{100}`$, approximately $`0.006`$, $`0.366`$, and $`0.779`$. With a fixed $`\lambda=0.95`$ it is $`0.006`$ at all three lengths. The same 100 tokens are a quarter of a response of length 400 but one eightieth of a response of length 8000. Equation (13.25) measures distance as a fraction of the length, so the shares differ.

## References

1. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. First released in 2015; ICLR 2016; checked version: arXiv v6, 20 October 2018. Section 3: multistep estimators, GAE, and its accuracy conditions. [Paper](https://arxiv.org/html/1506.02438v6).
2. Schulman et al. *Trust Region Policy Optimization*. ICML 2015; checked version: arXiv v5, 20 April 2017. Sections 3–6 and Appendix C: performance bounds, surrogates, practical constraints, and approximate updates. [Paper](https://arxiv.org/html/1502.05477v5).
3. Schulman et al. *Proximal Policy Optimization Algorithms*. 2017; checked version: arXiv v2, 28 August 2017. Sections 2–5, equations (6)–(9), and Algorithm 1. [Paper](https://arxiv.org/pdf/1707.06347v2).
4. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022; checked version: arXiv v1. Section 3.5, equation (2), and Appendix C.4: PPO-based language model training, hyperparameters, and PPO-ptx. [Paper](https://arxiv.org/html/2203.02155v1).
5. Touvron et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023; checked version: arXiv v2. Section 3.2.3 documents iterative rejection-sampling fine-tuning and its later combination with PPO. [Report](https://arxiv.org/html/2307.09288v2).
6. OpenAI. *Learning to reason with LLMs*. 12 September 2024. Describes large-scale reasoning RL for o1. [Official article](https://openai.com/index/learning-to-reason-with-llms/).
7. Yuan et al. *What's Behind PPO's Collapse in Long-CoT? Value Optimization Holds the Secret*. arXiv:2503.01491v1, 3 March 2025. Sections 3.1–3.3 and 4.2: length collapse, value pretraining, decoupled GAE, and ablations over $`\lambda`$. [Paper](https://arxiv.org/pdf/2503.01491v1).
8. Yue et al. *VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks*. arXiv:2504.05118v3, 11 April 2025. Sections 3–5, equations (4)–(5), and Table 1: length-adaptive GAE, hyperparameters, and ablations. [Paper](https://arxiv.org/html/2504.05118v3).
9. Kazemnejad et al. *VinePPO: Refining Credit Assignment in RL Training of LLMs*. ICML 2025; checked version: arXiv:2410.01679v2, 3 June 2025. Sections 4–5, 6.1, and 7 and Appendices A and C.6: Monte Carlo value estimation and an examination of PPO's value model. [Paper](https://arxiv.org/html/2410.01679v2).
10. ByteDance Seed. *Seed1.5-Thinking: Advancing Superb Reasoning Models with Reinforcement Learning*. arXiv:2504.13914v3, 29 April 2025. Sections 1, 4.2, and 6.3 and Table 4: the roles of VAPO and DAPO and their comparison. [Report](https://arxiv.org/html/2504.13914v3).
11. Li et al. *CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents*. arXiv:2607.05378v2, 1 October 2026. Sections 1, 3.2, and 4.1–4.3 and Table 3: the reasons for returning to a value model, the experimental setting, and the comparison with a group-based method. [Paper](https://arxiv.org/html/2607.05378v2).

The numerical values in this chapter's examples are teaching constructions.

---

[Previous: From Preferences to Rewards and KL Regularization](12-reward-and-kl.md) · [Contents](../README.md) · [Next: Direct Preference Optimization in Training Pipelines](14-direct-preference-optimization.md)
