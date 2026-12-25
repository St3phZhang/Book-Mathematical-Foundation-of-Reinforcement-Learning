# Chapter 15: From REINFORCE to RLOO and GRPO

![Figure 15.1: Where we are in this book](../../examples/figures/map-15-en.svg)

**Figure 15.1** Where we are in this book.

DPO in the previous chapter trains directly on comparisons and does not need to score new responses. This chapter returns to policy gradients driven by a reward, building on Chapters 9 and 10 of the original book and Chapter 13 of this supplement. We will use one policy-gradient identity to understand methods that do not train a value model: how to construct a baseline, how leave-one-out estimation differs from subtracting a group mean, and how normalization and clipping change the resulting update.

## 15.1 Motivating question: Does every token need a value estimate?

Chapter 13 used a value function $`V_\phi(s_t)`$ to estimate the return available from a response prefix. GAE then converted these estimates into an advantage for each token. Training the value function requires memory, computation, and data, and on long responses it is itself hard to learn accurately (Section 13.9). When the task supplies a reward only after an entire response has been generated, a natural question follows: can we update the policy using the completed response and its final reward directly?

Yes. REINFORCE, introduced in Chapter 9 of the original book, already supplies the tool we need [6]. The log probability of a response is the sum of its token log probabilities. Consequently, a response-level reward can supply a policy-gradient estimate for every generated action. A value model (the critic) is one way to estimate future returns and reduce variance; the policy-gradient identity does not require one.

The difficulty now moves elsewhere. If responses to the same prompt receive very different rewards, multiplying by the final reward gives a high-variance update. If all sampled responses receive the same reward, a relative comparison supplies no learning signal. We first use the leave-one-out baseline (RLOO) to address variance without changing the expected gradient, then develop the group-relative update GRPO [1, 2], and return to equal-reward groups in Section 15.6.

Both methods have been used to train large models. DeepSeek-R1, Qwen2.5, and the initial Qwen3 use GRPO [3, 9, 10]. Command A uses CoPG both offline and online on-policy, and the on-policy case is equivalent to RLOO [12].

We begin with a simplified setting. The reward function $`R(x,y)`$ is fixed during sampling and updating, $`\gamma=1`$, and no KL term is included; we restore it explicitly when it is needed. Responses obey the finite generation budget and termination convention of Chapter 11, so the sample space includes both normally terminated responses and explicitly marked truncated outcomes.

## 15.2 The policy gradient for a complete response

Given a prompt $`x`$, let the policy generate a response

```math
y=(a_1,\ldots,a_T),\qquad
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\quad s_t=(x,a_{\lt t}).
\qquad\text{(15.1)}
```

The length $`T`$ counts all actions actually sampled, including EOS when it occurs. Fix $`x`$ for the moment, and consider

```math
J_x(\theta)=\sum_y\pi_\theta(y\mid x)R(x,y).
\qquad\text{(15.2)}
```

Assume that differentiation can be interchanged with summation and that the score is defined on the sampled support. For the finite examples in this chapter, strictly positive softmax probabilities satisfy these conditions. Applying $`\nabla p=p\nabla\log p`$ gives

```math
\begin{aligned}
\nabla_\theta J_x
&=\sum_y \pi_\theta(y\mid x)R(x,y)
      \nabla_\theta\log\pi_\theta(y\mid x)\\
&=\mathbb E_{y\sim\pi_\theta}
  \left[R(x,y)\sum_{t=1}^{T}
  \nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
\qquad\text{(15.3)}
```

Taking the expectation over $`x\sim\mathcal D`$ gives the gradient for the training distribution. Equation (15.3) also explains how discrete generation can be used in gradient-based learning. We sample tokens, evaluate their reward, and differentiate their log probabilities. We do not differentiate through the discrete sampling operation or the verifier.

### 15.2.1 Why can the same reward be used for every token?

Suppose the navigation response is **R D STOP**, and its final success reward is $`1`$. Its contribution in (15.3) is

```math
\nabla\log\pi_\theta(R\mid x)
+\nabla\log\pi_\theta(D\mid x,R)
+\nabla\log\pi_\theta(STOP\mid x,R,D).
```

All three coefficients are the same, but the actions and conditioning prefixes differ. Increasing the probability of the successful response involves all three conditional distributions.

This estimator is valid in expectation. A single successful response, however, does not identify which action was most responsible for success. This is the credit-assignment difficulty associated with terminal rewards.

If rewards are available at intermediate steps, causality allows us to use the return from the current action onward:

```math
G_t=\sum_{u=t}^{T}r_u,
\qquad
g=\sum_tG_t\nabla\log\pi_\theta(a_t\mid s_t).
\qquad\text{(15.4)}
```

Why may past rewards be dropped? Condition on the history before $`a_t`$. Past rewards are already determined, while the conditional expectation of $`\nabla\log\pi_\theta(a_t\mid s_t)`$ is zero. Their contribution to the expected gradient therefore vanishes. With only a terminal task reward, every $`G_t`$ equals $`R`$. With a token-level KL penalty, the remaining accumulated penalty generally differs between positions.

### 15.2.2 A gradient that can be calculated exactly

Return to the three navigation responses used throughout the supplement:

| Response | Token sequence | Probability | Reward |
|---|---|---:|---:|
| $`y_A`$ | **R D STOP** | $`0.50`$ | $`1`$ |
| $`y_B`$ | **D R STOP** | $`0.25`$ | $`1`$ |
| $`y_C`$ | **R STOP** | $`0.25`$ | $`0`$ |

For this calculation, represent the three complete responses by a softmax policy with logits $`z_A,z_B,z_C`$:

```math
p_j=\frac{e^{z_j}}{\sum_ke^{z_k}}.
```

The expected reward is $`J=0.5+0.25=0.75`$. Since

```math
\frac{\partial\log p_i}{\partial z_j}
=\mathbf1\{i=j\}-p_j,
```

we obtain

```math
\frac{\partial J}{\partial z_j}=p_j(R_j-J),
\qquad
\nabla_zJ=(0.125,\ 0.0625,\ -0.1875).
\qquad\text{(15.5)}
```

Both successful responses should receive an increase in their logits, and the unsuccessful response should receive a decrease. This exact vector gives us a reference for examining stochastic estimators.

A gradient calculated from one random sample need not equal (15.5). Such a discrepancy alone does not establish bias. Bias concerns the expectation over repeated sampling at the same parameter value.

## 15.3 What does a baseline change?

Equation (15.3) uses the reward itself as the coefficient. If we first subtract a reference value $`b(x)`$ from the reward, does the expected gradient change?

**Lemma 15.1 (Baseline invariance).** Under the differentiation conditions of Section 15.2, fix $`x`$ and $`\theta`$. If, conditional on $`x`$, $`b(x)`$ has a finite expectation and is independent of the current random response $`y`$, then

```math
\mathbb E[(R(x,y)-b(x))\nabla\log\pi_\theta(y\mid x)\mid x]
=\nabla J_x.
\qquad\text{(15.6)}
```

For the proof, only the additional term needs to be checked. The probabilities always sum to one, so the score has zero expectation:

```math
\mathbb E_y[\nabla\log\pi_\theta(y\mid x)]
=\sum_y\nabla\pi_\theta(y\mid x)
=\nabla1=0.
```

By independence,

```math
\mathbb E[b(x)\nabla\log\pi_\theta(y\mid x)\mid x]
=\mathbb E[b(x)\mid x]\,
\mathbb E_y[\nabla\log\pi_\theta(y\mid x)]
=0.
```

Subtracting $`b(x)`$ therefore leaves the expectation unchanged, and what remains is $`\nabla J_x`$ from (15.3). The baseline $`b(x)`$ may itself be random; Section 15.4 uses a baseline of this kind.

This is the response-level form of baseline invariance from Chapter 10 of the original book. Subtracting a baseline expresses the reward relative to a reference value while preserving the expected gradient.

A baseline can be obtained from a moving average, other responses to the same prompt, a greedily decoded response, or a value model. It may depend on the current parameter. Equation (15.6) still holds at each fixed parameter value, provided the baseline does not depend on the current sampled response. In the policy-gradient update, however, the baseline is treated as a coefficient: its gradient is stopped. Differentiating every factor in $`(R-b_\theta)\log\pi_\theta`$ would introduce the additional term $`-\nabla b_\theta\log\pi_\theta`$.

A common loss implementation is therefore

```math
L_{\mathrm{RF}}=-\frac1N\sum_{i=1}^{N}
\mathrm{sg}(R_i-b_i)\log\pi_\theta(y_i\mid x_i),
\qquad\text{(15.7)}
```

where $`\mathrm{sg}`$ denotes the stopped gradient of Chapter 11. Minimizing this loss follows the estimated reward gradient in the ascent direction.

If a baseline leaves the mean unchanged, why introduce it? Consider again the three-response example. Write the single-sample logit gradient as $`g_b=(R-b)(e_y-p)`$, where $`e_y`$ is the one-hot vector for the sampled response. The squared lengths for the three outcomes are

```math
\|e_A-p\|^2=0.5^2+0.25^2+0.25^2=0.375,\qquad
\|e_B-p\|^2=\|e_C-p\|^2=0.5^2+0.75^2+0.25^2=0.875.
```

The rewards of $`y_A`$ and $`y_B`$ are $`1`$, and that of $`y_C`$ is $`0`$. Weighting by the probabilities $`0.5,0.25,0.25`$ gives

```math
\begin{aligned}
\mathbb E\|g_b\|^2
&=0.5(0.375)(1-b)^2+0.25(0.875)(1-b)^2+0.25(0.875)b^2\\
&=0.40625(1-b)^2+0.21875b^2.
\end{aligned}
```

The mean does not depend on $`b`$. By (15.5), $`\Vert\mathbb E g_b\Vert ^2=0.125^2+0.0625^2+0.1875^2=0.0546875`$. Subtracting,

```math
\begin{aligned}
\mathrm{tr}\,\mathrm{Cov}(g_b)
&=\mathbb E\|g_b\|^2-\|\mathbb E g_b\|^2\\
&=0.40625(1-b)^2+0.21875b^2-0.0546875\\
&=0.3515625-0.8125b+0.625b^2.
\end{aligned}
```

Several baselines can now be compared:

| Baseline $`b`$ | Mean gradient | Total variance |
|---|---|---:|
| $`0`$ | $`(0.125,0.0625,-0.1875)`$ | $`0.3515625`$ |
| Mean reward $`0.75`$ | Same | $`0.09375`$ |
| $`0.65`$ | Same | $`0.0875`$ |
| $`2`$ | Same | $`1.2265625`$ |

As a function of $`b`$, the total variance is an upward-opening parabola, shown in Figure 15.2.

![Figure 15.2: Total gradient variance as a function of the baseline](../../examples/figures/baseline-variance-en.svg)

**Figure 15.2** Total gradient variance as a function of the baseline $`b`$, with the same values as the table. The lowest point is at $`b=0.65`$, close to the mean reward $`0.75`$. At $`b=1.3`$ the variance is back to its level without a baseline, and beyond that it is worse.

A suitable baseline makes finite-sample estimates less dispersed. A poorly chosen baseline can increase their variance. Baseline invariance establishes the mean; a separate variance calculation determines usefulness.

---

**Optional: Is the mean reward the minimum-variance baseline?**

Fix $`x`$ and write $`u(y)=\nabla\log\pi_\theta(y\mid x)`$. Since a baseline leaves the mean gradient unchanged, minimizing the trace of the gradient covariance is equivalent to minimizing

```math
F(b)=\mathbb E[(R-b)^2\|u\|^2].
```

Differentiating with respect to the scalar $`b`$ gives

```math
F'(b)=2b\mathbb E\|u\|^2-2\mathbb E[R\|u\|^2].
```

If $`\mathbb E\Vert u\Vert ^2>0`$, then $`F''(b)=2\mathbb E\Vert u\Vert ^2>0`$, and the unique minimizer is

```math
b^*(x)=\frac{\mathbb E[R\|u\|^2]}{\mathbb E[\|u\|^2]}.
\qquad\text{(15.8)}
```

Thus the optimal scalar baseline weights rewards by the squared norm of their score gradients. It equals the ordinary mean reward when $`\mathrm{Cov}(R,\Vert u\Vert ^2)=0`$; a constant score-gradient norm is one sufficient condition.

In the example, $`\mathbb E[R\Vert u\Vert ^2]=0.40625`$ and $`\mathbb E\Vert u\Vert ^2=0.625`$, so $`b^*=0.65`$, the row with the smallest variance in the table above. If the denominator is zero, the score gradient vanishes almost surely and every baseline gives the zero gradient.

The general theory of baseline variance reduction, including the fact that the mean reward need not be optimal, is developed by Greensmith, Bartlett, and Baxter [8]. They study a continuing process, so its assumptions should be checked before the results are applied to finite responses.

---

### 15.3.1 Optional: A greedy-response baseline

ReMax [5] decodes one additional greedy response and uses its reward as the baseline:

```math
b(x)=R(x,y_{\mathrm{greedy}}).
\qquad\text{(15.9)}
```

At fixed parameters and with deterministic tie breaking, this baseline is independent of the random response used for the score gradient. It therefore satisfies (15.6) when its gradient is stopped. A successful greedy response gives a failed sampled response a negative coefficient; a failed greedy response leaves a sampled success with a positive coefficient. The price is one extra generation, and whether the variance falls depends on the case at hand. The greedy response serves only as a baseline; it is not an additional on-policy sample.

## 15.4 RLOO: Other responses provide the baseline

If we sample several responses to the same prompt anyway, can they serve as baselines for one another? For one prompt $`x`$, independently sample $`K\ge2`$ responses $`y_1,\ldots,y_K`$ and obtain rewards $`R_1,\ldots,R_K`$. Exclude the current response when constructing its baseline:

```math
b_{-i}=\frac1{K-1}\sum_{j\ne i}R_j,
\qquad
\widehat A_i^{\mathrm{LOO}}=R_i-b_{-i}.
\qquad\text{(15.10)}
```

The resulting gradient estimate is

```math
\widehat g_{\mathrm{LOO}}
=\frac1K\sum_{i=1}^{K}\widehat A_i^{\mathrm{LOO}}
\nabla\log\pi_\theta(y_i\mid x).
\qquad\text{(15.11)}
```

LOO stands for *leave one out*. Why exclude the current response? Because the baseline is then independent of response $`i`$, conditional on the prompt, and Lemma 15.1 applies.

**Theorem 15.1 (Unbiasedness of RLOO).** Assume the differentiation conditions of Section 15.2, and let $`K\ge2`$. Suppose that, conditional on $`x`$, the responses $`y_1,\ldots,y_K`$ are drawn independently from the current policy $`\pi_\theta`$, that the reward function is fixed, and that the coefficients are neither clipped nor subjected to any further random normalization. Then (15.11) satisfies

```math
\mathbb E[\widehat g_{\mathrm{LOO}}\mid x]=\nabla J_x.
```

For the proof, let $`u_i=\nabla\log\pi_\theta(y_i\mid x)`$. For $`j\ne i`$, $`R_j`$ and $`u_i`$ are independent, so

```math
\mathbb E[R_ju_i\mid x]
=\mathbb E[R_j\mid x]\mathbb E[u_i\mid x]=0.
```

Averaging over $`j\ne i`$ gives $`\mathbb E[b_{-i}u_i\mid x]=0`$, and hence $`\mathbb E[\widehat A_i^{\mathrm{LOO}}u_i\mid x]=\mathbb E[R_iu_i\mid x]=\nabla J_x`$. Each of the $`K`$ summands has expectation $`\nabla J_x`$, and so does their average. The summands are not independent of one another, but linearity of expectation does not require this.

The multi-sample baseline predates its use in LLM alignment: Kool, van Hoof, and Welling discuss the estimator in structured prediction [7], and Ahmadian et al. study its LLM application [1].

### 15.4.1 How does subtracting the group mean differ?

A simpler choice is to subtract the mean reward of the whole group, which includes the current response. How far is this from leave-one-out? Let $`\bar R=K^{-1}\sum_iR_i`$. The rewards of the other responses sum to $`K\bar R-R_i`$, so

```math
\begin{aligned}
R_i-b_{-i}
&=R_i-\frac{K\bar R-R_i}{K-1}
=\frac{(K-1)R_i+R_i-K\bar R}{K-1}\\
&=\frac{K}{K-1}(R_i-\bar R).
\end{aligned}
\qquad\text{(15.12)}
```

The two coefficients differ only by a factor, which immediately gives the following result.

**Lemma 15.2 (Group mean including the current response).** Under the conditions of Theorem 15.1, subtracting the mean that includes the current response, without the correction factor, yields

```math
\mathbb E\left[\frac1K\sum_i(R_i-\bar R)u_i\,\middle|\,x\right]
=\frac{K-1}{K}\nabla J_x.
\qquad\text{(15.13)}
```

For the proof, write (15.12) as $`R_i-\bar R=\frac{K-1}{K}\widehat A_i^{\mathrm{LOO}}`$ and apply Theorem 15.1.

For fixed $`K`$, the discrepancy is a common multiplicative factor and can often be absorbed into the learning rate. Numerically, however, the estimate of $`\nabla J_x`$ remains biased. If group size differs between prompts, the factor also changes their relative weights. Dividing by a random group standard deviation takes us outside Theorem 15.1 altogether; Section 15.5.1 gives an example.

### 15.4.2 A complete group calculation

Suppose four independent draws produce $`y_A,y_B,y_C,y_C`$, with rewards $`(1,1,0,0)`$. Repeated responses are permitted under independent sampling.

| Sample | $`R_i`$ | $`b_{-i}`$ | RLOO coefficient | Group-centered coefficient |
|---|---:|---:|---:|---:|
| $`y_A`$ | $`1`$ | $`1/3`$ | $`2/3`$ | $`1/2`$ |
| $`y_B`$ | $`1`$ | $`1/3`$ | $`2/3`$ | $`1/2`$ |
| First $`y_C`$ | $`0`$ | $`2/3`$ | $`-2/3`$ | $`-1/2`$ |
| Second $`y_C`$ | $`0`$ | $`2/3`$ | $`-2/3`$ | $`-1/2`$ |

The four RLOO coefficients sum to zero. Since $`\nabla_z\log p_i=e_i-p`$, the common $`-p`$ terms cancel, leaving

```math
\widehat g_{\mathrm{LOO}}=(1/6,1/6,-1/3),
\qquad
\widehat g_{\mathrm{centered}}=(1/8,1/8,-1/4).
\qquad\text{(15.14)}
```

The factor between the two is $`4/3`$, as predicted by (15.12). Neither sample vector equals the exact gradient in (15.5). By Theorem 15.1, averaging the RLOO estimator over all possible groups, with their probabilities, recovers that gradient.

### Algorithm 15.1: Basic on-policy RLOO

```text
Input: policy πθ, prompt distribution D, fixed reward R, group size K ≥ 2

Repeat:
    Sample a batch of prompts x.
    For each x, independently generate K complete responses from πθ.
    Evaluate Ri and set bi = (sum_j Rj - Ri) / (K - 1).
    Set Ai = stop_gradient(Ri - bi).
    Form L = -mean over prompts and responses
             [Ai × sum_t log πθ(ai,t | si,t)].
    Take one gradient-descent step on L.
    Generate fresh data.
```

Multiple updates on the same generated batch use old-policy data after the first update. Such reuse requires an explicitly specified surrogate, importance ratio, or other correction. An RLOO baseline can also be combined with PPO clipping, and the combined method then needs its own analysis.

## 15.5 GRPO: Group-relative coefficients and a clipped objective

Algorithm 15.1 generates fresh data after every update. GRPO keeps the within-group comparison while allowing a batch to be used several times. It samples several responses to each prompt, replaces the value model by group centering and standardization, and applies PPO-style clipping [2]. Later recipes modify these components: DeepSeek-V3.2, for example, centers rewards but drops the group standard-deviation factor [11]. We first analyze the original formula. For unambiguous calculations, we use the population standard deviation:

```math
\bar R=\frac1K\sum_iR_i,\qquad
\sigma_R=\sqrt{\frac1K\sum_i(R_i-\bar R)^2},
\qquad
\widehat A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.15)}
```

Some implementations use $`K-1`$ in the variance denominator and obtain different coefficients, so the convention must be stated.

With only a terminal reward, the same $`\widehat A_i`$ is assigned to every generated token in response $`i`$. This is the setting considered here. DeepSeekMath also describes a process-reward variant, in which coefficients can differ within a response.

Freeze the sampling snapshot $`\pi_{\mathrm{old}}`$ and define

```math
\rho_{i,t}(\theta)=
\frac{\pi_\theta(a_{i,t}\mid s_{i,t})}
     {\pi_{\mathrm{old}}(a_{i,t}\mid s_{i,t})},
\quad
\ell_\epsilon(\rho,A)=
\min\{\rho A,\mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A\}.
\qquad\text{(15.16)}
```

The original GRPO surrogate can be written

```math
J_{\mathrm{GRPO}}
=\mathbb E_{x,\,y_{1:K}\sim\pi_{\mathrm{old}}}
\left[
\frac1K\sum_i\frac1{T_i}\sum_{t=1}^{T_i}
\left\{\ell_\epsilon(\rho_{i,t},\mathrm{sg}(\widehat A_i))
-\beta\widehat k_{i,t}\right\}\right].
\qquad\text{(15.17)}
```

Four distinct decisions appear in this expression: a group-relative coefficient, a token-level ratio, an average within each response, and regularization toward a reference policy. Chapter 16 will vary them one at a time.

### 15.5.1 What does standardization change?

Start with the standard-deviation denominator. For $`(1,1,0,0)`$, the group mean and population standard deviation are both $`0.5`$. Ignoring the numerical stabilizer, the standardized coefficients are $`(1,1,-1,-1)`$. If we temporarily omit clipping, KL, and $`1/T_i`$, their sample logit gradient is $`(1/4,1/4,-1/2)`$, twice the centered estimate.

More generally, consider a binary-reward group with success fraction $`\hat p\in(0,1)`$, whose mean is $`\hat p`$. A success lies $`1-\hat p`$ above the mean and a failure $`\hat p`$ below it, so the variance is

```math
\sigma_R^2=\hat p(1-\hat p)^2+(1-\hat p)\hat p^2
=\hat p(1-\hat p)\left[(1-\hat p)+\hat p\right]
=\hat p(1-\hat p).
```

Dividing the two deviations by the standard deviation gives

```math
\sigma_R=\sqrt{\hat p(1-\hat p)},\qquad
\widehat A_{\mathrm{success}}=\sqrt{\frac{1-\hat p}{\hat p}},
\quad
\widehat A_{\mathrm{failure}}=-\sqrt{\frac{\hat p}{1-\hat p}}.
\qquad\text{(15.18)}
```

The fewer successes a group contains, the larger the positive coefficient of each success. This may be useful for learning from difficult prompts, but it changes the weighting of prompts and samples. Whether the variance is lower, or the result closer to the original expected-reward gradient, must be checked separately.

Nor does a large coefficient for one response mean a large expected contribution from its prompt. When success is rare, most groups may contain no success at all, so the coefficient must be considered together with the probability of drawing such a group.

**Can standardization change the direction even for one prompt?** Keep the three-response probabilities $`p=(1/2,1/4,1/4)`$, and use the route-preference rewards $`R=(2,1,0)`$ from Chapter 12. Independently draw $`K=2`$ responses. Evaluate at the sampling policy, omit length averaging, clipping, and KL, and take the zero-stabilizer limit, defining equal-reward groups to have zero coefficients.

For two distinct responses, the standardized coefficients are $`+1,-1`$, regardless of the reward gap. Their averaged logit gradient is therefore $`(e_{\mathrm{higher}}-e_{\mathrm{lower}})/2`$. Combining the two orders of each pair gives:

| Unordered sampled pair | Probability, including both orders | Standardized sample gradient |
|---|---:|---|
| $`A,B`$ | $`1/4`$ | $`(1/2,-1/2,0)`$ |
| $`A,C`$ | $`1/4`$ | $`(1/2,0,-1/2)`$ |
| $`B,C`$ | $`1/8`$ | $`(0,1/2,-1/2)`$ |
| Two identical responses | $`3/8`$ | $`(0,0,0)`$ |

Thus

```math
\mathbb E[\widehat g_{\mathrm{standardized}}]
=(1/4,-1/16,-3/16),\qquad
\nabla_zJ=(3/8,-1/16,-5/16).
```

The second vector follows from $`J=5/4`$ and $`\partial J/\partial z_j=p_j(R_j-J)`$. The vectors are not parallel, so no common learning-rate adjustment can make them equal. The reason is that for $`K=2`$, standardization removes the distinction between reward gaps of one and two. This is a finite-group effect: the divisor is itself random, and Theorem 15.1 no longer applies.

### 15.5.2 The sampled KL term and its conditions

Equation (15.17) also contains a KL penalty. DeepSeekMath estimates it with the following nonnegative sample expression:

```math
\widehat k_{i,t}=u_{i,t}-\log u_{i,t}-1,
\qquad
u_{i,t}=\frac{\pi_{\mathrm{ref}}(a_{i,t}\mid s_{i,t})}
              {\pi_\theta(a_{i,t}\mid s_{i,t})}.
\qquad\text{(15.19)}
```

The inequality $`u-1\ge\log u`$ establishes nonnegativity. At a fixed state, suppose that the current and reference policies have the same finite support and are strictly positive there. If $`a\sim\pi_\theta(\cdot\mid s)`$, then

```math
\mathbb E_{a\sim\pi_\theta}[u-\log u-1]
=D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)).
\qquad\text{(15.20)}
```

Indeed, $`\mathbb E_{\pi_\theta}u=\sum_a\pi_{\mathrm{ref}}(a\mid s)=1`$. The common-support condition matters: if the reference puts probability outside the current policy's support, this equality for $`\mathbb E u`$ fails.

Two points matter in actual training. First, GRPO generally reuses samples from $`\pi_{\mathrm{old}}`$, and once the policy changes, the sampling condition in (15.20) no longer holds exactly. Second, an unbiased estimate of the KL value and an unbiased estimate of the KL gradient are separate questions: differentiating a frozen sample leaves out the derivative of the sampling distribution.

---

**Optional: Why does direct differentiation give a different KL gradient?**

At a fixed state, write $`p_\theta(a)=\pi_\theta(a\mid s)`$ and $`q(a)=\pi_{\mathrm{ref}}(a\mid s)`$, with common finite, strictly positive support. For an already sampled action,

```math
\nabla_\theta(u-\log u-1)
=(1-u)\nabla_\theta\log p_\theta(a).
```

Even if that action was sampled from the current $`p_\theta`$, the expectation of this direct derivative is

```math
\begin{aligned}
\mathbb E_{p_\theta}[\nabla_\theta\widehat k]
&=\mathbb E_{p_\theta}[\nabla_\theta\log p_\theta]
-\mathbb E_q[\nabla_\theta\log p_\theta]\\
&=-\mathbb E_q[\nabla_\theta\log p_\theta]
=\nabla_\theta D_{\mathrm{KL}}(q\|p_\theta).
\end{aligned}
```

This is the gradient of the KL with its two distributions swapped, which generally differs from $`\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert q)`$. The total derivative of the expectation in (15.20) also includes a score term:

```math
\nabla_\theta\mathbb E_{p_\theta}[\widehat k]
=\mathbb E_{p_\theta}\left[
\nabla_\theta\widehat k+
\widehat k\nabla_\theta\log p_\theta\right].
```

The sample KL therefore estimates the value of $`D_{\mathrm{KL}}(p_\theta\Vert q)`$, while direct backpropagation follows a different gradient. With old-policy samples, even the correspondence with $`D_{\mathrm{KL}}(q\Vert p_\theta)`$ must be rederived from the actual sampling distribution.

---

For a small vocabulary, an educational implementation can calculate the conditional KL exactly; if the prefixes come from the old policy, however, their distribution remains uncorrected. A reproduction of a paper must instead check its actual sample expression, weights, and stopped gradients.

How can the gradient be made to match as well? DeepSeek-V3.2 multiplies the sampled KL expression by the current-to-behavior token ratio before differentiating it [11]. The ratio must participate in this differentiation. To see why, keep the prefix $`s`$ fixed and write $`p_\theta=\pi_\theta(\cdot\mid s)`$ and $`q=\pi_{\mathrm{ref}}(\cdot\mid s)`$. Let $`\mu`$ be the frozen behavior distribution, with the same strictly positive finite support as both. Define $`w=p_\theta/\mu`$. Then

```math
\begin{aligned}
\mathbb E_{a\sim\mu}[w\widehat k]
&=D_{\mathrm{KL}}(p_\theta\|q),\\
\nabla_\theta(w\widehat k)
&=w\log\frac{p_\theta(a)}{q(a)}
\nabla_\theta\log p_\theta(a).
\end{aligned}
```

The second line follows by writing $`w\widehat k=[q+p_\theta\log(p_\theta/q)-p_\theta]/\mu`$ before differentiating. Averaging that derivative under the frozen $`\mu`$ gives the gradient of the KL in the first line. Replacing $`w`$ by $`\mathrm{sg}(w)`$ preserves the forward value but changes the gradient: what remains is the direct derivative analyzed in the optional passage, reweighted to $`p_\theta`$.

For example, take $`p_\theta=(0.8,0.2)`$, $`q=(0.5,0.5)`$, and $`\mu=(0.6,0.4)`$, and parameterize $`p_\theta(1)=\sigma(z)`$. The correct KL derivative is $`0.8(0.2)\log4\approx0.2218`$; stopping the ratio gradient instead gives $`0.8-0.5=0.3`$. Looking only at the KL value would not reveal the difference.

This correction concerns the conditional action distribution at a fixed prefix. The distribution of the prefixes themselves needs a separate correction, which Chapter 20 develops.

Finally, two policies are easily confused. $`\pi_{\mathrm{old}}`$ is the snapshot that generated the samples; $`\pi_{\mathrm{ref}}`$ is the policy toward which regularization is applied. Chapters 12 and 20 discuss these objectives and distribution corrections in greater detail.

### Algorithm 15.2: A basic terminal-reward GRPO loop

```text
Input: policy πθ, reference policy πref, prompt distribution D, group size K

Repeat:
    Freeze πold ← πθ.
    For each sampled prompt, independently generate K responses from πold.
    Store the old log probability of every generated token.
    Evaluate each Ri; compute the group mean, standard deviation, and Ai.
    Freeze Ai, old log probabilities, sampled tokens, and masks.

    For the specified number of updates on this batch:
        Calculate current token log probabilities.
        Calculate ρi,t = exp(current_logp - old_logp).
        Calculate the clipped term
        li,t = min(ρi,t × Ai, clip(ρi,t, 1-ε, 1+ε) × Ai),
        retaining the sign of Ai.
        Calculate the KL term ki,t with the chosen estimator.
        J = mean over prompts
            [(1/K) × sum_i (1/Ti) × sum_t (li,t - β × ki,t)].
        θ ← θ + learning_rate × ∇θ J, one ascent step on (15.17).

    Discard the old data or handle it using an explicit off-policy scheme.
```

Prompt tokens and padding are not generated actions. An actually generated STOP/EOS token is an action and contributes to $`T_i`$. A response cut off by the generation budget contains no sampled EOS to add. The reward assigned to that truncated response is part of the objective.

### 15.5.3 How should several rewards be normalized?

So far each response has had a single reward. Training often asks for several things at once, for example a correct answer that is also well formatted. The simplest approach is to add the rewards and standardize the sum by (15.15). What does this lose?

Consider a group of four responses with two rewards, each equal to $`0`$ or $`1`$. If the rewards are added first, the four totals are $`(2,1,1,1)`$, with mean $`1.25`$ and standard deviation about $`0.433`$. If they are normalized separately, correctness has mean $`0.75`$ and standard deviation about $`0.433`$, while format has mean and standard deviation $`0.5`$. Ignoring the numerical stabilizer, we obtain the following results.

| Response | Correct | Format | Sum, then standardize | Correctness alone | Format alone | Standardize separately, then add |
|---|---:|---:|---:|---:|---:|---:|
| 1 | $`1`$ | $`1`$ | $`1.732`$ | $`0.577`$ | $`1`$ | $`1.577`$ |
| 2 | $`1`$ | $`0`$ | $`-0.577`$ | $`0.577`$ | $`-1`$ | $`-0.423`$ |
| 3 | $`1`$ | $`0`$ | $`-0.577`$ | $`0.577`$ | $`-1`$ | $`-0.423`$ |
| 4 | $`0`$ | $`1`$ | $`-0.577`$ | $`-1.732`$ | $`1`$ | $`-0.732`$ |

Response 2 is correct but badly formatted; response 4 is well formatted but wrong. When the rewards are added first, the two receive the same coefficient, and the update cannot tell what was wrong with either. Separate normalization distinguishes them: only one response in this group is wrong, so being wrong is pushed down harder.

Different groups can also be confused. In a group with totals $`(1,1,0,0)`$, the first two responses are better only in correctness, and all four have the same format reward; in a group with totals $`(2,2,0,0)`$, they are better in both rewards. Adding first and then standardizing gives $`(1,1,-1,-1)`$ for both groups, for the same reason that standardization with $`K=2`$ removed the size of the reward gap in Section 15.5.1. Separate normalization gives $`(1,1,-1,-1)`$ and $`(2,2,-2,-2)`$.

In general, suppose that there are $`M`$ rewards. Let $`\bar R^{(m)}`$ and $`\sigma_m`$ be the group mean and group standard deviation of reward $`m`$, and let $`w_m`$ be its weight. Normalizing separately and then adding gives

```math
\widehat A_i=\sum_{m=1}^{M}w_m\,
\frac{R_i^{(m)}-\bar R^{(m)}}{\sigma_m+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.21)}
```

Which step makes the difference? Centering is linear:

```math
\sum_{m=1}^{M}\left(R_i^{(m)}-\bar R^{(m)}\right)
=R_i-\bar R,\qquad R_i=\sum_{m=1}^{M}R_i^{(m)}.
```

If we only subtract means, it therefore does not matter whether the rewards are added before or after. The two methods differ only in the denominator: the first uses one standard deviation, that of the total, while the second uses a separate one for each reward. This amounts to multiplying reward $`m`$ by the group-dependent weight $`w_m/\sigma_m`$. The benefit is that a reward with a large range does not drown out one with a small range. The price is that the original weighted sum is no longer what we optimize. For rewards equal to $`0`$ or $`1`$, (15.18) applies to each reward separately: the rarer a success is within the group, the larger its coefficient.

This method comes from GDPO [13]. After (15.21), it standardizes the advantages once more over the whole batch, so that the size of the coefficients does not grow with the number of rewards.

Nor can weights always express priorities: a reward that is easy to satisfy may still be learned first even when its weight is small. The authors suggest granting a secondary reward only when the primary one is met; for example, a wrong answer earns nothing for being short enough [13].

The authors compared GRPO and GDPO using one reward for correctness and one for staying within 4,000 tokens [13, Table 3]. On AIME, the accuracy of DeepSeek-R1-1.5B after training with the two methods was 23.1% and 29.4%, respectively, and that of Qwen3-4B-Instruct was 54.6% and 56.9%. GDPO also left fewer overlength responses. Before training, the two models scored 29.8% and 63.7%, but most of their responses exceeded 4,000 tokens. On AIME, then, GDPO lost less accuracy than GRPO while shortening the responses, but it did not exceed the level before training.

## 15.6 Equal-reward groups and exploration

Section 15.1 left one more problem: what happens when every response in a group receives the same reward? Every centered reward is then zero. The stabilizer $`\varepsilon_{\mathrm{num}}`$ prevents division by zero; it cannot produce a task-learning signal. KL or entropy terms may still have nonzero gradients, so the precise conclusion is that the group-relative task-reward term vanishes.

How likely is a useful group? For a prompt whose independent responses succeed with probability $`p`$, a binary-reward group contains both successes and failures with probability

```math
P_{\mathrm{informative}}
=1-p^K-(1-p)^K.
\qquad\text{(15.22)}
```

For $`p=0.1`$ and $`K=4`$, this probability is $`0.3438`$. Increasing $`K`$ to $`8`$ raises it to approximately $`0.5695`$, while doubling the number of generated responses. If $`p=0`$, no finite group size can produce a success. Improving the initial policy, the curriculum, the sampling distribution, or the feedback may then be necessary; Chapter 18 takes this up.

An all-success group can still contain differences in length or tool cost; the chosen reward has merely mapped them to the same value. A new reward component introduced to separate them should correspond to a stated task requirement.

## 15.7 Batch-level normalization

---

**Optional: REINFORCE++ and the choice of normalization domain**

So far, normalization has taken place within the responses to one prompt. It can also be extended to a whole batch. A basic REINFORCE++ version [4] constructs returns and standardizes over valid tokens in a global batch:

```math
\widetilde G_{i,t}=R_i-\beta\sum_{u=t}^{T_i}
\log\frac{\pi_{\mathrm{old}}(a_{i,u}\mid s_{i,u})}
              {\pi_{\mathrm{ref}}(a_{i,u}\mid s_{i,u})},
\quad
\widehat A_{i,t}=
\frac{\widetilde G_{i,t}-m_{\mathrm{batch}}}
     {s_{\mathrm{batch}}+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.23)}
```

It uses a PPO-style clipped surrogate without a critic. The baseline variant additionally centers rewards within prompts. Batch statistics couple prompts, and token statistics give longer responses more entries; both can introduce bias. A method of this kind should state its normalization population and sampling budget.

---

## 15.8 Summary

This chapter introduced policy-gradient methods that do not train a value model. They replace the value estimate by comparing several responses to the same prompt. The contents are summarized as follows.

- Sections 15.1 and 15.2 started from REINFORCE in the original book and obtained the policy gradient for a complete response. The log probability of a response is the sum of its token log probabilities, so one terminal reward can update every token, and differentiation need not pass through sampling or the verifier. The difficulty is that the variance can be large, and the reward does not show which step contributed most.
- Section 15.3 explained the role of a baseline. By Lemma 15.1, as long as the baseline does not depend on the current sampled response, the expected gradient is unchanged and only the variance changes. The mean reward is not necessarily the best baseline, and a poorly chosen baseline can increase the variance.
- Section 15.4 introduced RLOO. It uses the average reward of the other responses as the baseline and gives an unbiased estimate under independent on-policy sampling (Theorem 15.1), which is the most important theoretical result in this chapter. Subtracting the mean of the whole group differs only by a factor determined by the group size.
- Section 15.5 introduced GRPO. It replaces the value model by group centering and standardization, and it uses a clipped objective to reuse a batch several times. The group standard deviation is random. After dividing by it, Theorem 15.1 no longer applies, and the direction of the expected update may also change.
- Section 15.5.2 analyzed the sampled KL in GRPO. A correct estimate of the KL value does not guarantee a correct gradient. To make both match, the probability ratio must also be differentiated.
- Section 15.5.3 discussed several rewards. Adding them before standardizing can merge different combinations of rewards. Normalizing each one separately and then adding keeps the combinations apart, at the price that the effective weight of each reward varies between groups.
- Section 15.6 discussed groups whose rewards are all equal, for which the group-relative task signal is zero. A larger group raises the probability of drawing an informative group, but if the success probability is zero, no group size can produce a success.
- Section 15.7 was optional reading on batch-level normalization. A wider normalization domain couples different prompts, so the domain should be stated clearly.

The tools of this chapter are the policy gradient and baseline invariance from Chapters 9 and 10 of the original book, together with the clipping of Chapter 13. The GRPO formula contains several separable choices. The next chapter changes them one at a time to see how the training of long responses is affected.

## 15.9 Questions and answers

**Q: Without a critic, are we still estimating an advantage?**

The update still uses a return relative to a baseline. RLOO estimates a prompt-level expected response reward through other samples; it does not estimate $`V^\pi(s_t)`$ separately at every intermediate prefix. A standardized GRPO coefficient should likewise not be identified with the true token advantage without additional assumptions.

**Q: Does removing the critic always reduce total computation?**

Not necessarily. It removes the value model's training and inference cost, but may require several generations per prompt. Total cost also depends on response length, group size, generation speed, reward-evaluation speed, and the iterations required to reach a target performance.

**Q: If the coefficients sum to zero, why is the gradient nonzero?**

They multiply different score gradients. From $`\sum_iA_i=0`$ we cannot conclude that $`\sum_iA_i\nabla\log\pi(y_i\mid x)=0`$. Equation (15.14) is a direct example.

**Q: If each reward is normalized separately, do we still need weights?**

Yes. Normalization only puts the rewards on similar scales; the weights $`w_m`$ still decide which one matters more. Note also that the effective weight is $`w_m/\sigma_m`$. If almost every response in a group satisfies a reward, an occasional failure receives a large negative coefficient.

**Q: Does starting RL from a base model make pretraining unimportant?**

No. The initial policy determines which useful responses are accessible within a sampling budget. DeepSeek-R1-Zero's absence of a preceding SFT stage refers to RL starting from an already pretrained base model [3]. Chapter 21 places this choice within the complete training process.

## 15.10 Exercises and solutions

### Exercise 15.1: A random baseline

One implementation uses the current response's own reward as its baseline, $`b_i=R_i`$. Another uses the reward of an independently generated second response to the same prompt. Which satisfies the condition behind (15.6)?

**Solution.** The second. The first update is identically zero and generally differs from the true gradient, because its baseline depends on the current sampled response. The second baseline is conditionally independent of the current response, so its cross term has zero expectation. Whether it reduces variance requires a separate calculation.

### Exercise 15.2: Finite-group scaling

Let $`K=2`$ and the rewards be $`1`$ and $`0`$. Calculate the RLOO, centered, and standardized coefficients, ignoring the numerical stabilizer.

**Solution.** They are $`(1,-1)`$, $`(1/2,-1/2)`$, and $`(1,-1)`$, respectively. The population standard deviation is $`1/2`$. The RLOO and standardized coefficients agree here only because the reward gap happens to be one. They differ in general, and GRPO additionally uses length averaging and clipping.

### Exercise 15.3: The probability of an informative group

A prompt has success probability $`0.5`$. Calculate the probability that a binary-reward group has nonzero variance for $`K=2`$ and $`K=4`$.

**Solution.** The probabilities are $`1-2(1/2)^2=0.5`$ and $`1-2(1/2)^4=0.875`$. The increased probability must be considered alongside generation cost.

### Exercise 15.4: Averaging token log probabilities

An implementation replaces $`\log\pi_\theta(y\mid x)`$ in (15.7) by $`T^{-1}\sum_t\log\pi_\theta(a_t\mid s_t)`$. Is this merely a numerical rescaling?

**Solution.** It is a common constant rescaling when all sampled lengths are identical. With variable lengths, different responses receive different weights, which can change their relative contributions and the update direction. Chapter 16 examines this distinction.

### Exercise 15.5: A reward that depends on the parameter

Let $`R_\theta(y)=R_0(y)-\beta\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]`$. Can (15.3) be used unchanged?

**Solution.** First take the total derivative:

```math
\nabla\mathbb E_{\pi_\theta}R_\theta
=\mathbb E_{\pi_\theta}
[R_\theta\nabla\log\pi_\theta+\nabla R_\theta].
```

The second term is $`-\beta\mathbb E_{\pi_\theta}[\nabla\log\pi_\theta]=0`$. Thus the score term remains correct under on-policy sampling and the stated support and differentiability conditions. This cancellation does not hold for an arbitrary parameter-dependent reward. Old-policy samples and alternative KL expressions require their own analysis.

### Exercise 15.6: Two rewards on different scales

Four responses in a group have correctness rewards $`(1,0,1,0)`$ and style scores $`(2,8,4,6)`$ on a scale from $`0`$ to $`10`$, both with weight $`1`$. Compute the coefficients by adding first and then standardizing, and by (15.21), ignoring the numerical stabilizer. What signal does each of the two correct responses receive?

**Solution.** The totals are $`(3,8,5,6)`$, with mean $`5.5`$ and standard deviation $`\sqrt{3.25}\approx1.803`$, so the coefficients are about $`(-1.387,1.387,-0.277,0.277)`$. Both correct responses are pushed down, because the style score has a large range and almost determines the total by itself. With separate normalization, correctness gives $`(1,-1,1,-1)`$. The style score has standard deviation $`\sqrt5\approx2.236`$ and gives about $`(-1.342,1.342,-0.447,0.447)`$. The sum is $`(-0.342,0.342,0.553,-0.553)`$. The third response is now encouraged; the first has the lowest style score and is still pushed down slightly. If correctness matters more, increase its weight, or grant no style reward to a wrong answer.

## References

1. Ahmadian et al. *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. ACL 2024, Sections 2.2–2.3. The LLM application of response-level REINFORCE and RLOO. [Published paper](https://aclanthology.org/2024.acl-long.662/).
2. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300v3, 27 April 2024, Section 4.1, especially Equations (3)–(4). Source of GRPO and its outcome- and process-reward variants. [Versioned paper](https://arxiv.org/html/2402.03300v3).
3. DeepSeek-AI et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature, 2025. “DeepSeek-R1” and Methods “GRPO” describe R1-Zero and the multistage training procedure. [Published paper](https://www.nature.com/articles/s41586-025-09422-z).
4. Hu, Liu, and Wei. *REINFORCE++: An Efficient RLHF Algorithm with Robustness to Both Prompt and Reward Models*. arXiv:2501.03262v2, 3 April 2025, Section 3 and Appendix A. The basic and baseline variants are distinguished here; the title and content differ from v1. [Versioned paper](https://arxiv.org/html/2501.03262v2).
5. Li et al. *ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models*. arXiv:2310.10505v4, 16 May 2024, Section 4.2. Source of the greedy-response baseline. [Versioned paper](https://arxiv.org/html/2310.10505v4).
6. Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. Machine Learning **8**, 229–256, 1992. Original REINFORCE algorithms. [Publisher and DOI](https://doi.org/10.1007/BF00992696).
7. Kool, W., van Hoof, H., and Welling, M. *Buy 4 REINFORCE Samples, Get a Baseline for Free!*. ICLR 2019 Workshop on Deep Reinforcement Learning Meets Structured Prediction, May 2019. Earlier multi-sample baseline work. [Author's publication page](https://wouterkool.github.io/publication/buy-4-samples-free-baseline/).
8. Greensmith, E., Bartlett, P. L., and Baxter, J. *Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning*. Journal of Machine Learning Research **5**, 1471–1530, 2004. Foundational analysis of baselines and variance reduction. [Journal paper](https://jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf).
9. Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115v1, 2024, Sections 4.1–4.3. SFT, offline DPO and online GRPO pipeline. [Official technical report](https://arxiv.org/html/2412.15115v1).
10. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1, 2025, Section 4.2. The initial reasoning stage uses GRPO. [Official technical report](https://arxiv.org/html/2505.09388v1).
11. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.1. Group centering and the importance-corrected KL estimator are separately specified. [Official technical report](https://arxiv.org/html/2512.02556v1).
12. Cohere. *Command A: An Enterprise-Ready Large Language Model*. arXiv:2504.00698, 2025, Section 3.2.2.2. Reports offline and online on-policy CoPG and its on-policy equivalence to RLOO. [Official technical report](https://arxiv.org/pdf/2504.00698).
13. Liu et al. *GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization*. arXiv:2601.05242v1, 8 January 2026, Sections 2–3, Equations (4)–(8), and Section 4.2 with Table 3. Separate normalization of each reward, batch normalization, and conditioned rewards. [Versioned paper](https://arxiv.org/html/2601.05242v1).

The examples, exercises, and KL differentiation in this chapter are teaching constructions.

---

[Previous: Direct Preference Optimization in Training Pipelines](14-direct-preference-optimization.md) · [Contents](../README.md) · [Next: Objectives and Stability for Long Responses](16-stable-reasoning-optimization.md)
