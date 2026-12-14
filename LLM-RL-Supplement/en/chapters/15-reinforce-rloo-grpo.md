# Chapter 15. From REINFORCE to RLOO and GRPO

> This chapter builds on Chapters 9 and 10 of the original book and Chapter 13 of this supplement. We will use one policy-gradient identity to understand methods that do not train a value network. The main questions are how to construct a baseline, how leave-one-out estimation differs from subtracting a group mean, and how normalization and clipping change the resulting update.

## 15.1 Motivating question: Does every token need a value estimate?

Chapter 13 used a value function $`V_\phi(s_t)`$ to estimate the return available from a response prefix. GAE then converted these estimates into an advantage for each token. Training the value function requires memory, computation, and data. When the task supplies a reward only after an entire response has been generated, a natural question follows: can we update the policy using the completed response and its final reward directly?

The answer follows from REINFORCE, introduced in Chapter 9 of the original book. The log probability of a response is the sum of its token log probabilities. Consequently, a response-level reward can supply a policy-gradient estimate for every generated action. A value network is one way to estimate future returns and reduce variance; its existence is not a requirement of the policy-gradient identity. The original REINFORCE paper provides the historical foundation [6].

Removing the value network leaves two questions. First, how can we reduce the variance of an update when responses to the same prompt receive very different rewards? Second, how can a relative comparison provide a learning signal when all sampled responses receive the same reward? We use the leave-one-out baseline to establish the estimation principle, then develop the group-relative update used in important model-training pipelines [1, 2].

GRPO is a central example because DeepSeek-R1, Qwen2.5 and the initial Qwen3 report explicitly identify it as a training method [3, 9, 10]. Their data, reward mixtures and training stages differ. A shared optimizer name therefore does not specify a complete recipe. RLOO also has a documented connection to deployed-model training: Command A reports using CoPG offline and online on-policy, and identifies the on-policy case as equivalent to RLOO [12]. We retain the baseline derivation for this connection and for understanding why a within-group mean changes a finite-sample estimate. Additional baseline and batch-normalization variants are optional examples.

Throughout the initial derivations, the reward function $`R(x,y)`$ is fixed during sampling and updating, $`\gamma=1`$, and no KL term is included. We restore KL regularization explicitly when it is needed. Responses obey the finite generation budget and termination convention of Chapter 11, so the sample space includes both normally terminated responses and explicitly marked truncated outcomes.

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

To see why, condition on the history before $`a_t`$. Past rewards are already determined, while the conditional expectation of $`\nabla\log\pi_\theta(a_t\mid s_t)`$ is zero. Their contribution to the expected gradient therefore vanishes. With only a terminal task reward, every $`G_t`$ equals $`R`$. With a token-level KL penalty, the remaining accumulated penalty generally differs between positions.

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

## 15.3 What a baseline changes

Let $`b(x)`$ be independent of the current random response $`y`$, conditional on $`x`$. Then

```math
\mathbb E_y[\nabla\log\pi_\theta(y\mid x)]
=\sum_y\nabla\pi_\theta(y\mid x)
=\nabla1=0.
```

It follows that

```math
\mathbb E_y[(R(x,y)-b(x))\nabla\log\pi_\theta(y\mid x)]
=\nabla J_x.
\qquad\text{(15.6)}
```

This is the response-level form of baseline invariance from Chapter 10. Subtracting a baseline expresses the reward relative to a reference value while preserving the expected gradient.

A baseline can be obtained from a moving average, other responses to the same prompt, a greedily decoded response, or a value network. It may depend on the current parameter. Equation (15.6) still holds at each fixed parameter value, provided the baseline does not depend on the current sampled response. In the policy-gradient update, however, the baseline is treated as a coefficient: its gradient is stopped. Differentiating every factor in $`(R-b_\theta)\log\pi_\theta`$ would introduce the additional term $`-\nabla b_\theta\log\pi_\theta`$.

A common loss implementation is therefore

```math
L_{\mathrm{RF}}=-\frac1N\sum_{i=1}^{N}
\mathrm{sg}(R_i-b_i)\log\pi_\theta(y_i\mid x_i),
\qquad\text{(15.7)}
```

where $`\mathrm{sg}`$ retains the value of an expression and stops its gradient. Minimizing this loss follows the estimated reward gradient in the ascent direction.

If a baseline leaves the mean unchanged, why introduce it? Consider again the three-response example. Write the single-sample logit gradient as $`g_b=(R-b)(e_y-p)`$, where $`e_y`$ is the one-hot vector for the sampled response. Direct enumeration gives

```math
\mathrm{tr}\,\mathrm{Cov}(g_b)
=\mathbb E\|g_b\|^2-\|\mathbb E g_b\|^2
=0.3515625-0.8125b+0.625b^2.
```

| Baseline $`b`$ | Mean gradient | Total variance |
|---|---|---:|
| $`0`$ | $`(0.125,0.0625,-0.1875)`$ | $`0.3515625`$ |
| Mean reward $`0.75`$ | Same | $`0.09375`$ |
| $`0.65`$ | Same | $`0.0875`$ |
| $`2`$ | Same | $`1.2265625`$ |

For example, the squared norm of the gradient when $`y_A`$ is sampled is

```math
(1-b)^2\|(0.5,-0.25,-0.25)\|^2=0.375(1-b)^2.
```

The other two outcomes are treated similarly and then weighted by their probabilities. A suitable baseline makes finite-sample estimates less dispersed. A poorly chosen baseline can increase their variance. Baseline invariance establishes the mean; a separate variance calculation determines usefulness.

---

**Further discussion: Is the mean reward the minimum-variance baseline?**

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

In the example, $`\mathbb E[R\Vert u\Vert ^2]=0.40625`$ and $`\mathbb E\Vert u\Vert ^2=0.625`$, so $`b^*=0.65`$. If the denominator is zero, the score gradient vanishes almost surely and every baseline gives the zero gradient.

Equation (15.8) is derived here for a response-level estimator. The broader theory of baseline variance reduction, including the fact that the mean reward need not be optimal, is developed by Greensmith, Bartlett, and Baxter [8]. Their continuing-process setting should not be identified with every finite-response formula without checking assumptions.

---

### 15.3.1 Optional example: A greedy-response baseline

ReMax [5] uses a separately decoded greedy response:

```math
b(x)=R(x,y_{\mathrm{greedy}}).
\qquad\text{(15.9)}
```

At fixed parameters and with deterministic tie breaking, this baseline is independent of the random response used for the score gradient. It therefore satisfies (15.6) when its gradient is stopped. A successful greedy response gives a failed sampled response a negative coefficient; a failed greedy response leaves a sampled success with a positive coefficient. The extra generation has a cost and does not guarantee variance reduction. It is not an additional on-policy sample.

## 15.4 RLOO: Other responses provide the baseline

For one prompt $`x`$, independently sample $`K\ge2`$ responses $`y_1,\ldots,y_K`$ and obtain rewards $`R_1,\ldots,R_K`$. Exclude the current response when constructing its baseline:

```math
b_{-i}=\frac1{K-1}\sum_{j\ne i}R_j,
\qquad
\widehat A_i^{\mathrm{LOO}}=R_i-b_{-i}.
\qquad\text{(15.10)}
```

The resulting estimator is

```math
\widehat g_{\mathrm{LOO}}
=\frac1K\sum_{i=1}^{K}\widehat A_i^{\mathrm{LOO}}
\nabla\log\pi_\theta(y_i\mid x).
\qquad\text{(15.11)}
```

LOO stands for *leave one out*. Excluding response $`i`$ makes its baseline independent of that response, conditional on the prompt. To verify the argument, let $`u_i=\nabla\log\pi_\theta(y_i\mid x)`$. For $`j\ne i`$,

```math
\mathbb E[R_ju_i\mid x]
=\mathbb E[R_j\mid x]\mathbb E[u_i\mid x]=0.
```

Each summand therefore retains the correct expected gradient, and so does their average.

This conclusion assumes independent on-policy sampling, a fixed reward, and the absence of clipping or an additional random normalization. The multi-sample baseline predates its use in LLM alignment: Kool, van Hoof, and Welling discuss the estimator in structured prediction [7], and Ahmadian et al. study its LLM application [1].

### 15.4.1 Why subtracting the group mean is different

Let $`\bar R=K^{-1}\sum_iR_i`$. Simple algebra gives

```math
R_i-b_{-i}=\frac{K}{K-1}(R_i-\bar R).
\qquad\text{(15.12)}
```

Consequently, subtracting the mean that includes the current response, without the correction factor, yields

```math
\mathbb E\left[\frac1K\sum_i(R_i-\bar R)u_i\right]
=\frac{K-1}{K}\nabla J_x.
\qquad\text{(15.13)}
```

For fixed $`K`$, the discrepancy is a common multiplicative factor and can often be absorbed into the learning rate. Nevertheless, the numerical gradient is not an unbiased estimate of $`\nabla J_x`$. If group size differs between prompts, the factor changes their relative weights. Dividing by a random group standard deviation introduces a further change that this proof does not cover.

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

The factor between the two is $`4/3`$, as predicted by (15.12). Neither sample vector equals the exact gradient in (15.5). Averaging the RLOO estimator over all possible groups, with their probabilities, recovers that gradient.

### Algorithm 15.1. Basic on-policy RLOO

~~~text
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
~~~

Multiple updates on the same generated batch use old-policy data after the first update. Such reuse requires an explicitly specified surrogate, importance ratio, or other correction. Combining an RLOO baseline with PPO clipping is possible, but its properties should be analyzed as those of the combined method.

## 15.5 GRPO: Group-relative coefficients and a clipped objective

The original GRPO formulation samples several responses to each prompt and replaces the value network by group centering and standardization [2]. Later recipes can change these components: DeepSeek-V3.2 explicitly uses centered rewards without the group standard-deviation factor [11]. We first analyze the original formula, so that such changes can be understood rather than hidden by the common name. For unambiguous calculations, we use the population standard deviation:

```math
\bar R=\frac1K\sum_iR_i,\qquad
\sigma_R=\sqrt{\frac1K\sum_i(R_i-\bar R)^2},
\qquad
\widehat A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.15)}
```

An implementation that uses $`K-1`$ in the variance denominator obtains different coefficients. The convention must be stated.

For the terminal-reward variant, the same $`\widehat A_i`$ is assigned to every generated token in response $`i`$. DeepSeekMath also describes a process-reward variant. Therefore, the assertion that GRPO always uses a constant advantage throughout a response is specific to the terminal-reward setting considered here.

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

A form of the original GRPO surrogate is

```math
J_{\mathrm{GRPO}}
=\mathbb E_{x,\,y_{1:K}\sim\pi_{\mathrm{old}}}
\left[
\frac1K\sum_i\frac1{T_i}\sum_{t=1}^{T_i}
\left\{\ell_\epsilon(\rho_{i,t},\mathrm{sg}(\widehat A_i))
-\beta\widehat k_{i,t}\right\}\right].
\qquad\text{(15.17)}
```

Four distinct decisions appear in this expression: a group-relative coefficient, a token-level ratio, an average within each response, and regularization toward a reference policy. Chapter 16 will vary these decisions one at a time.

### 15.5.1 What does standardization change?

For $`(1,1,0,0)`$, the group mean and population standard deviation are both $`0.5`$. Ignoring the numerical stabilizer, the standardized coefficients are $`(1,1,-1,-1)`$. If we temporarily omit clipping, KL, and $`1/T_i`$, their sample logit gradient is $`(1/4,1/4,-1/2)`$, twice the centered estimate.

For a binary-reward group with success fraction $`\hat p\in(0,1)`$,

```math
\sigma_R=\sqrt{\hat p(1-\hat p)},\qquad
\widehat A_{\mathrm{success}}=\sqrt{\frac{1-\hat p}{\hat p}},
\quad
\widehat A_{\mathrm{failure}}=-\sqrt{\frac{\hat p}{1-\hat p}}.
\qquad\text{(15.18)}
```

A successful response receives a larger positive coefficient in a group with fewer successes. This may be useful for learning from difficult prompts, but it changes the weighting of prompts and samples. It does not by itself establish lower variance or a closer approximation to the original expected-reward gradient.

A large coefficient for a rare successful response also does not imply a large expected contribution from its prompt. When success is rare, most groups may contain no success at all. Both the coefficient and the probability of observing the corresponding group matter.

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

The second vector follows from $`J=5/4`$ and $`\partial J/\partial z_j=p_j(R_j-J)`$. The vectors are not parallel, so a common learning-rate adjustment cannot make them equal. For $`K=2`$, standardization removes the distinction between reward gaps of one and two. This is a concrete finite-group effect; the earlier RLOO unbiasedness proof does not extend through the random standard-deviation divisor.

### 15.5.2 The sampled KL term and its conditions

DeepSeekMath uses the following nonnegative sample expression:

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

GRPO generally reuses samples from $`\pi_{\mathrm{old}}`$. After the policy changes, the sampling condition in (15.20) no longer holds exactly. In addition, an unbiased numerical estimate of KL and an unbiased gradient of KL are separate questions. Differentiating a frozen sample does not include the derivative of the sampling distribution.

---

**Further discussion: Why does direct differentiation give a different KL gradient?**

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

This generally differs from $`\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert q)`$. The total derivative of the expectation in (15.20) also includes a score term:

```math
\nabla_\theta\mathbb E_{p_\theta}[\widehat k]
=\mathbb E_{p_\theta}\left[
\nabla_\theta\widehat k+
\widehat k\nabla_\theta\log p_\theta\right].
```

These identities are derived here to distinguish the estimated value from the implemented gradient. They do not assert that the original GRPO surrogate is an exact gradient of the current-policy forward KL. With old-policy samples, even the reverse-KL identity for the direct derivative must be reexamined using the actual sample distribution.

---

For a small vocabulary, an educational implementation can calculate the conditional KL exactly. A reproduction of a paper must instead check its actual sample expression, weights, and stopped gradients. Exact conditional KL at old prefixes also does not automatically correct the distribution of prefixes.

DeepSeek-V3.2 addresses this concrete implementation issue by multiplying the sampled KL expression by the current-to-behavior token ratio before differentiating it [11]. The ratio must participate in this differentiation. To see why, keep the prefix $`s`$ fixed and write $`p_\theta=\pi_\theta(\cdot\mid s)`$ and $`q=\pi_{\mathrm{ref}}(\cdot\mid s)`$. Let $`\mu`$ be the frozen behavior distribution, with the same strictly positive finite support as both. Define $`w=p_\theta/\mu`$. Then

```math
\begin{aligned}
\mathbb E_{a\sim\mu}[w\widehat k]
&=D_{\mathrm{KL}}(p_\theta\|q),\\
\nabla_\theta(w\widehat k)
&=w\log\frac{p_\theta(a)}{q(a)}
\nabla_\theta\log p_\theta(a).
\end{aligned}
```

The second line follows by writing $`w\widehat k=[q+p_\theta\log(p_\theta/q)-p_\theta]/\mu`$ before differentiating. Averaging that derivative under the frozen $`\mu`$ gives the forward-KL gradient. Replacing $`w`$ by $`\mathrm{sg}(w)`$ preserves the forward value but loses this result: it leaves the direct derivative analyzed above, reweighted to $`p_\theta`$.

For example, take $`p_\theta=(0.8,0.2)`$, $`q=(0.5,0.5)`$, and $`\mu=(0.6,0.4)`$, and parameterize $`p_\theta(1)=\sigma(z)`$. The correct forward-KL derivative is $`0.8(0.2)\log4\approx0.2218`$; stopping the ratio gradient instead gives $`0.8-0.5=0.3`$. A numerical KL value alone cannot distinguish these updates.

This correction concerns the conditional action distribution at a fixed recorded prefix. It does not by itself correct how that prefix was sampled. Chapter 19 develops the distinction.

Finally, $`\pi_{\mathrm{old}}`$ and $`\pi_{\mathrm{ref}}`$ have different roles. The former identifies the sampling snapshot. The latter specifies the policy toward which regularization is applied. Chapters 12 and 19 discuss these objectives and distribution corrections in greater detail.

### Algorithm 15.2. A basic terminal-reward GRPO loop

~~~text
Input: policy πθ, reference policy πref, prompt distribution D, group size K

Repeat:
    Freeze πold ← πθ.
    For each sampled prompt, independently generate K responses from πold.
    Store the old log probability of every generated token.
    Evaluate each Ri; compute the group mean, standard deviation, and Ai.
    Freeze Ai, old log probabilities, sampled tokens, and masks.

    For the specified number of updates on this batch:
        Calculate current token log probabilities.
        Calculate ρ = exp(current_logp - old_logp).
        Form the minimum-based clipping term, retaining the sign of Ai.
        Add the explicitly chosen KL term.
        Sum over generated tokens, divide each response by its Ti,
        and then average over responses.
        Maximize (15.17).

    Discard the old data or handle it using an explicit off-policy scheme.
~~~

Prompt tokens and padding are not generated actions. An actually generated STOP/EOS token is an action and contributes to $`T_i`$. A response cut off by the generation budget contains no sampled EOS to add. The reward assigned to that truncated response is part of the objective.

## 15.6 Equal-reward groups and exploration

If every response in a group receives the same reward, then every centered reward is zero. The stabilizer $`\varepsilon_{\mathrm{num}}`$ prevents division by zero; it cannot produce a task-learning signal. KL or entropy terms may still have nonzero gradients. The precise conclusion is that the group-relative task-reward term vanishes.

For a prompt whose independent responses succeed with probability $`p`$, a binary-reward group contains both successes and failures with probability

```math
P_{\mathrm{informative}}
=1-p^K-(1-p)^K.
\qquad\text{(15.21)}
```

For $`p=0.1`$ and $`K=4`$, this probability is $`0.3438`$. Increasing $`K`$ to $`8`$ raises it to approximately $`0.5695`$, while doubling the number of generated responses. If $`p=0`$, no finite group size can produce a success. Improving the initial policy, the curriculum, the sampling distribution, or the feedback may then be necessary.

An all-success group can still contain meaningful differences in length or tool cost. These differences disappear only if the chosen reward maps them to the same value. Introducing a new reward component should correspond to a stated task requirement.

## 15.7 Optional comparison: Batch-level normalization

---

**Optional: REINFORCE++ as an example of choosing the normalization domain**

A basic REINFORCE++ version [4] constructs returns and standardizes over valid tokens in a global batch:

```math
\widetilde G_{i,t}=R_i-\beta\sum_{u=t}^{T_i}
\log\frac{\pi_{\mathrm{old}}(a_{i,u}\mid s_{i,u})}
              {\pi_{\mathrm{ref}}(a_{i,u}\mid s_{i,u})},
\quad
\widehat A_{i,t}=
\frac{\widetilde G_{i,t}-m_{\mathrm{batch}}}
     {s_{\mathrm{batch}}+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.22)}
```

It uses a PPO-style clipped surrogate without a critic. The baseline variant additionally centers rewards within prompts. Batch statistics couple prompts, and token statistics give longer responses more entries; neither guarantees an unbiased estimate. The general lesson is to specify the normalization population and sampling budget. The named variant is research reading, with no representative-model adoption established by the sources used here.

---

## 15.8 Questions and answers

**Question 1. Without a critic, are we still estimating an advantage?**

The update still uses a return relative to a baseline. RLOO estimates a prompt-level expected response reward through other samples; it does not estimate $`V^\pi(s_t)`$ separately at every intermediate prefix. A standardized GRPO coefficient should likewise not be identified with the true token advantage without additional assumptions.

**Question 2. Does removing the critic always reduce total computation?**

It removes the value model's training and inference cost, but may require several generations per prompt. Total cost also depends on response length, group size, generation speed, reward-evaluation speed, and the iterations required to reach a target performance.

**Question 3. If the coefficients sum to zero, why is the gradient nonzero?**

They multiply different score gradients. The identity $`\sum_iA_i=0`$ does not imply $`\sum_iA_i\nabla\log\pi(y_i\mid x)=0`$. Equation (15.14) is a direct example.

**Question 4. Does starting RL from a base model make pretraining unimportant?**

The initial policy determines which useful responses are accessible within a sampling budget. DeepSeek-R1-Zero's absence of a preceding SFT stage refers to RL starting from an already pretrained base model [3]. Chapter 20 places this choice within the complete training process.

## 15.9 Exercises and solutions

### Exercise 15.1. A random baseline

One implementation uses the current response's own reward as its baseline, $`b_i=R_i`$. Another uses the reward of an independently generated second response to the same prompt. Which satisfies the condition behind (15.6)?

**Solution.** The first update is identically zero and generally differs from the true gradient. Its baseline depends on the current sampled response. The second baseline is conditionally independent of the current response, so its cross term has zero expectation. Whether it reduces variance requires a separate calculation.

### Exercise 15.2. Finite-group scaling

Let $`K=2`$ and the rewards be $`1`$ and $`0`$. Calculate the RLOO, centered, and standardized coefficients, ignoring the numerical stabilizer.

**Solution.** They are $`(1,-1)`$, $`(1/2,-1/2)`$, and $`(1,-1)`$, respectively. The population standard deviation is $`1/2`$. This numerical coincidence does not establish general equivalence between RLOO and GRPO, which also differ through length averaging and clipping.

### Exercise 15.3. The probability of an informative group

A prompt has success probability $`0.5`$. Calculate the probability that a binary-reward group has nonzero variance for $`K=2`$ and $`K=4`$.

**Solution.** The probabilities are $`1-2(1/2)^2=0.5`$ and $`1-2(1/2)^4=0.875`$. The increased probability must be considered alongside generation cost.

### Exercise 15.4. Averaging token log probabilities

An implementation replaces $`\log\pi_\theta(y\mid x)`$ in (15.7) by $`T^{-1}\sum_t\log\pi_\theta(a_t\mid s_t)`$. Is this merely a numerical rescaling?

**Solution.** It is a common constant rescaling when all sampled lengths are identical. With variable lengths, different responses receive different weights, which can change their relative contributions and the update direction. Chapter 16 examines this distinction.

### Exercise 15.5. A reward that depends on the parameter

Let $`R_\theta(y)=R_0(y)-\beta\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]`$. Can (15.3) be used unchanged?

**Solution.** First take the total derivative:

```math
\nabla\mathbb E_{\pi_\theta}R_\theta
=\mathbb E_{\pi_\theta}
[R_\theta\nabla\log\pi_\theta+\nabla R_\theta].
```

The second term is $`-\beta\mathbb E_{\pi_\theta}[\nabla\log\pi_\theta]=0`$. Thus the score term remains correct under on-policy sampling and the stated support and differentiability conditions. This cancellation does not hold for an arbitrary parameter-dependent reward. Old-policy samples and alternative KL expressions require their own analysis.

## References

1. Ahmadian et al. *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. ACL 2024, Sections 2.2–2.3. The LLM application of response-level REINFORCE and RLOO. [Published paper](https://aclanthology.org/2024.acl-long.662/).
2. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300v3, 27 April 2024, Section 4.1, especially Equations (3)–(4). Source of GRPO and its outcome- and process-reward variants. [Versioned paper](https://arxiv.org/html/2402.03300v3).
3. DeepSeek-AI et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature, 2025. “DeepSeek-R1” and Methods “GRPO” describe R1-Zero and the multistage training procedure. [Published paper](https://www.nature.com/articles/s41586-025-09422-z).
4. Hu, Liu, and Wei. *REINFORCE++: An Efficient RLHF Algorithm with Robustness to Both Prompt and Reward Models*. arXiv:2501.03262v2, 3 April 2025, Section 3 and Appendix A. The basic and baseline variants are distinguished here; the title and content differ from v1. [Versioned paper](https://arxiv.org/html/2501.03262v2).
5. Li et al. *ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models*. arXiv:2310.10505v4, 16 May 2024, Section 4.2. Source of the greedy-response baseline. [Versioned paper](https://arxiv.org/html/2310.10505v4).
6. Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. Machine Learning **8**, 229–256, 1992. Original REINFORCE algorithms. [Publisher and DOI](https://doi.org/10.1007/BF00992696).
7. Kool, W., van Hoof, H., and Welling, M. *Buy 4 REINFORCE Samples, Get a Baseline for Free!*. ICLR 2019 Workshop on Deep Reinforcement Learning Meets Structured Prediction, May 2019. Earlier multi-sample baseline work, distinguished from the 2024 LLM application. [Author's publication page](https://wouterkool.github.io/publication/buy-4-samples-free-baseline/).
8. Greensmith, E., Bartlett, P. L., and Baxter, J. *Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning*. Journal of Machine Learning Research **5**, 1471–1530, 2004. Foundational analysis of baselines and variance reduction. [Journal paper](https://jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf).

9. Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115v1, 2024, Sections 4.1–4.3. Explicit SFT, offline DPO and online GRPO pipeline. [Official technical report](https://arxiv.org/html/2412.15115v1).
10. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1, 2025, Section 4.2. The initial reasoning stage explicitly uses GRPO. [Official technical report](https://arxiv.org/html/2505.09388v1).
11. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.1. Group centering and the importance-corrected KL estimator are separately specified. [Official technical report](https://arxiv.org/html/2512.02556v1).
12. Cohere. *Command A: An Enterprise-Ready Large Language Model*. arXiv:2504.00698, 2025, Section 3.2.2.2. Reports offline and online on-policy CoPG and its on-policy equivalence to RLOO. [Official technical report](https://arxiv.org/pdf/2504.00698).

The finite-response calculations, four-cell examples, exercises, and explicit KL differentiation in this chapter are pedagogical derivations. They do not reproduce large-model performance experiments. Source identities and the cited versions were checked on 14 December 2026 (Australia/Sydney).

---

[Previous: Direct Preference Optimization](14-direct-preference-optimization.md) · [Contents](../README.md) · [Next: Objectives and Stability for Long Responses](16-stable-reasoning-optimization.md)
