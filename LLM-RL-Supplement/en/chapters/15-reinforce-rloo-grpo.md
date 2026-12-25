# Chapter 15: From REINFORCE to RLOO and GRPO

![Figure 15.1: Where we are in this book](../../examples/figures/map-15-en.svg)

**Figure 15.1** Where we are in this book.

DPO in the previous chapter trains directly on comparisons and does not need to score new responses. This chapter returns to policy gradients driven by a reward, building on Chapters 9 and 10 of the original book and Chapter 13 of this supplement. We will use one policy-gradient identity to understand methods that do not train a value model: how to construct a baseline, how leave-one-out estimation differs from subtracting a group mean, and how normalization and clipping change the resulting update.

On a first reading, Sections 15.1–15.6 are enough, without the parts marked optional; Sections 15.5.4 and 15.7 can wait and are not needed for the later chapters.

## 15.1 Motivating question: Does every token need a value estimate?

Chapter 13 used a value function $`V_\phi(s_t)`$ to estimate the return available from a response prefix. GAE then converted these estimates into an advantage for each token. Training the value function requires memory, computation, and data, and on long responses it is itself hard to learn accurately (Section 13.9). When the task supplies a reward only after an entire response has been generated, a natural question follows: can we update the policy using the completed response and its final reward directly?

Yes. REINFORCE, introduced in Chapter 9 of the original book, already supplies the tool we need [6]. The log probability of a response is the sum of its token log probabilities. Consequently, a response-level reward can supply a policy-gradient estimate for every generated action. A value model (the critic) is one way to estimate future returns and reduce variance; the policy-gradient identity does not require one.

The difficulty now moves elsewhere. If responses to the same prompt receive very different rewards, multiplying by the final reward gives a high-variance update. If all sampled responses receive the same reward, a relative comparison supplies no learning signal. We first use the leave-one-out baseline (RLOO) to address variance without changing the expected gradient, then develop the group-relative update GRPO [1, 2], and return to equal-reward groups in Section 15.6.

Both methods have been used to train large models. DeepSeek-R1, Qwen2.5, and the initial Qwen3 use GRPO [3, 9, 10]. Command A uses CoPG (contrastive policy gradient), which updates from the reward differences between pairs of responses to the same prompt. The data can be offline or sampled online from the current policy, and the latter case is equivalent to RLOO [12].

We begin with a simplified setting. The reward function $`R(x,y)`$ is fixed during sampling and updating, $`\gamma=1`$, and no KL term is included; we restore it when it is needed. The optional Section 15.5.4 discusses rewards that depend on the other responses in the group. Responses obey the finite generation budget and termination convention of Chapter 11, so the sample space includes both normally terminated responses and explicitly marked truncated outcomes.

## 15.2 The policy gradient for a complete response

Section 11.5 derived the policy gradient for a complete response. Here we collect the formulas that will be used repeatedly. Given a prompt $`x`$, the policy generates a response

```math
y=(a_1,\ldots,a_T),\qquad
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\quad s_t=(x,a_{\lt t}).
\qquad\text{(15.1)}
```

The length $`T`$ counts all actions actually sampled, including EOS when it occurs. Fix $`x`$ for the moment. The objective is

```math
J_x(\theta)=\sum_y\pi_\theta(y\mid x)R(x,y).
\qquad\text{(15.2)}
```

Assume that there are finitely many possible responses, each with positive probability, that the policy is differentiable in $`\theta`$, and that the reward does not depend on $`\theta`$. By Theorem 11.1,

```math
\nabla_\theta J_x
=\mathbb E_{y\sim\pi_\theta}
\left[R(x,y)\sum_{t=1}^{T}
\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\qquad\text{(15.3)}
```

These assumptions are what we mean below by the differentiation conditions of Section 15.2, and every example in this chapter satisfies them. Taking the expectation over $`x\sim\mathcal D`$ gives the gradient for the training distribution.

### 15.2.1 Why can the same reward be used for every token?

Suppose the response is `3+4 =7 EOS`. Its answer is correct, and its final reward is $`1`$. Its contribution in (15.3) is

```math
\nabla\log\pi_\theta(\texttt{3+4}\mid x)
+\nabla\log\pi_\theta(\texttt{=7}\mid x,\texttt{3+4})
+\nabla\log\pi_\theta(\texttt{EOS}\mid x,\texttt{3+4 =7}).
```

All three coefficients are the same, but the actions and conditioning prefixes differ. Increasing the probability of the successful response involves all three conditional distributions.

This estimator is valid in expectation. A single successful response, however, does not identify which action was most responsible for success. This is the credit-assignment difficulty associated with terminal rewards.

If rewards are also available at intermediate steps, Section 13.2 showed that rewards received before an action contribute nothing to the expected gradient, so we may use only the return from the current action onward:

```math
G_t=\sum_{u=t}^{T}r_u,
\qquad
g=\sum_tG_t\nabla\log\pi_\theta(a_t\mid s_t).
\qquad\text{(15.4)}
```

With only a terminal task reward, every $`G_t`$ equals $`R`$. With a token-level KL penalty, the remaining accumulated penalty generally differs between positions.

### 15.2.2 How far is a single sample from the exact gradient?

Equation (15.3) is an expectation, and training can only estimate it from samples. How accurate is the estimate? Return to the three responses of Example 11.1. Each has its own logit $`z_j`$, and the softmax gives the probabilities $`p=(0.50,0.25,0.25)`$. Here all responses can be enumerated. The expected reward is $`J=0.75`$, and Example 11.1 has already computed the exact gradient:

```math
\frac{\partial J}{\partial z_j}=p_j(R_j-J),
\qquad
\nabla_zJ=(0.125,\ 0.0625,\ -0.1875).
\qquad\text{(15.5)}
```

If we sample only one response $`y`$, the estimate from (15.3) is $`R(y)(e_y-p)`$, where $`e_y`$ is the one-hot vector for the sampled response and $`e_y-p`$ is the gradient of $`\log p_y`$ with respect to $`z`$. There are three possible outcomes:

| Sampled response | Token sequence | Probability | Reward | Gradient from this sample |
|---|---|---:|---:|---|
| $`y_A`$ | `3+4 =7 EOS` | $`0.50`$ | $`1`$ | $`(0.5,-0.25,-0.25)`$ |
| $`y_B`$ | `4+3 =7 EOS` | $`0.25`$ | $`1`$ | $`(-0.5,0.75,-0.25)`$ |
| $`y_C`$ | `3+4 EOS` | $`0.25`$ | $`0`$ | $`(0,0,0)`$ |

The average of the three rows, weighted by probability, is exactly (15.5), so the estimate is unbiased. Yet no single row equals it. When $`y_B`$ is drawn, the equally successful $`y_A`$ is pushed down. When $`y_C`$, which gives no answer, is drawn, nothing is learned.

A sample gradient that differs from the exact one is therefore no sign of bias. Bias concerns the average over repeated sampling at the same parameter value. The trouble here is that the outcomes differ so much from one another; in other words, the variance is large. The next section reduces it.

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

If a baseline leaves the mean unchanged, why introduce it? Consider again the three-response example. With a baseline, the single-sample logit gradient is $`g_b=(R-b)(e_y-p)`$. The squared lengths of $`e_y-p`$ for the three outcomes are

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

If the same batch is used for several updates, the data come from an old policy from the second update onward. Theorem 15.1 then no longer applies, and a probability ratio or clipping is needed. GRPO in the next section works in this way.

## 15.5 GRPO: Group-relative coefficients and a clipped objective

Algorithm 15.1 generates fresh data after every update. GRPO keeps the within-group comparison while allowing a batch to be used several times. It samples several responses to each prompt, replaces the value model by group centering and standardization, and applies PPO-style clipping [2]. Later recipes modify these components: DeepSeek-V3.2, for example, centers rewards but drops the group standard-deviation factor [11]. We first analyze the original formula. For unambiguous calculations, we use the population standard deviation:

```math
\bar R=\frac1K\sum_iR_i,\qquad
\sigma_R=\sqrt{\frac1K\sum_i(R_i-\bar R)^2},
\qquad
\widehat A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.15)}
```

Some implementations use $`K-1`$ in the variance denominator, which makes the coefficients slightly smaller.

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

Here $`\widehat k_{i,t}`$ is a sample estimate of the KL penalty, given in Section 15.5.2, and $`\beta\ge0`$ is the strength of the penalty. Two policies are easily confused at this point. $`\pi_{\mathrm{old}}`$ is the snapshot that generated the samples, and it is refreshed with every new batch of data. $`\pi_{\mathrm{ref}}`$ is the policy that the KL penalty refers to, for example the model before RL; it stays fixed or is refreshed only after a long time.

This expression contains four choices: a group-relative coefficient, a token-level ratio, an average within each response, and a KL penalty. Chapter 16 mainly changes the first three.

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

**Can standardization change the direction even for one prompt?** Keep the three-response probabilities $`p=(1/2,1/4,1/4)`$, and use the user-preference rewards $`R=(2,1,0)`$ from Chapter 12, where $`y_A`$ earns one more than $`y_B`$ because its expression follows the order of the problem. Independently draw $`K=2`$ responses. Evaluate at the sampling policy, omit length averaging, clipping, and KL, and take the zero-stabilizer limit, defining equal-reward groups to have zero coefficients.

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

### 15.5.2 The sampled KL term: Its value and its gradient

Equation (15.17) also contains a KL penalty. At a fixed prefix $`s`$, write $`p_\theta=\pi_\theta(\cdot\mid s)`$ for the current policy, $`q=\pi_{\mathrm{ref}}(\cdot\mid s)`$ for the reference policy, and $`\mu`$ for the frozen old policy that generated the samples. We want to penalize $`D_{\mathrm{KL}}(p_\theta\Vert q)`$ but have only the sampled tokens, so the KL is estimated by a sample expression $`\widehat k`$. The following three uses of it are easily confused. All three estimate the value of the KL correctly, but the last two are also differentiated, and their gradients differ.

| Use | Samples from | Expected value | Expected gradient after differentiation | Derivative in the example |
|---|---|---|---|---:|
| Compute $`\widehat k`$ only | $`p_\theta`$ | $`D_{\mathrm{KL}}(p_\theta\Vert q)`$ | Not differentiated | — |
| Differentiate $`\widehat k`$ directly | $`p_\theta`$ | $`D_{\mathrm{KL}}(p_\theta\Vert q)`$ | $`\nabla_\theta D_{\mathrm{KL}}(q\Vert p_\theta)`$, with the two distributions swapped | $`0.3`$ |
| Multiply by the ratio $`p_\theta/\mu`$, then differentiate | $`\mu`$ | $`D_{\mathrm{KL}}(p_\theta\Vert q)`$ | $`\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert q)`$, as desired | $`0.2218`$ |

The example in the table has two actions, with $`p_\theta=(0.8,0.2)`$ and $`q=(0.5,0.5)`$. We set $`p_\theta(1)=\sigma(z)`$ and differentiate with respect to $`z`$. The value of the KL is about $`0.1927`$ under all three uses, so the KL value in a training log cannot reveal the difference between the gradients. We now explain the three rows in turn.

**First row: Estimating the value.** DeepSeekMath uses the expression

```math
\widehat k_{i,t}=u_{i,t}-\log u_{i,t}-1,
\qquad
u_{i,t}=\frac{\pi_{\mathrm{ref}}(a_{i,t}\mid s_{i,t})}
              {\pi_\theta(a_{i,t}\mid s_{i,t})}.
\qquad\text{(15.19)}
```

By the inequality $`u-1\ge\log u`$, it is never negative. Suppose that $`p_\theta`$ and $`q`$ have the same finite support and are strictly positive there. If $`a\sim p_\theta`$, then

```math
\mathbb E_{a\sim p_\theta}[u-\log u-1]
=D_{\mathrm{KL}}(p_\theta\|q).
\qquad\text{(15.20)}
```

Indeed, $`\mathbb E_{p_\theta}u=\sum_aq(a)=1`$. The common support is needed here: if the reference puts probability outside the support of the current policy, this sum is less than 1.

**Second row: Differentiating directly.** Automatic differentiation treats the sampled token as fixed data and differentiates only the $`p_\theta`$ inside $`\widehat k`$. When the parameter changes, however, the probability of drawing each token changes too, and this part is left out. The result is the gradient of the KL with its two distributions swapped. In the example it equals $`p_\theta(1)-q(1)=0.8-0.5=0.3`$.

This is how the KL term is treated when (15.17) is differentiated as it stands. After a few updates there is a further error: the samples come from the old policy $`\mu`$ and no longer from $`p_\theta`$, so (15.20) is no longer exact, and even the value of the KL is only approximate.

---

**Optional: Derivation of the second row**

For an already sampled action,

```math
\nabla_\theta(u-\log u-1)
=(1-u)\nabla_\theta\log p_\theta(a).
```

Even if that action came from the current $`p_\theta`$, the expectation of this direct derivative is

```math
\begin{aligned}
\mathbb E_{p_\theta}[\nabla_\theta\widehat k]
&=\mathbb E_{p_\theta}[\nabla_\theta\log p_\theta]
-\mathbb E_q[\nabla_\theta\log p_\theta]\\
&=-\mathbb E_q[\nabla_\theta\log p_\theta]
=\nabla_\theta D_{\mathrm{KL}}(q\|p_\theta).
\end{aligned}
```

This generally differs from $`\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert q)`$. The total derivative of the expectation in (15.20) also includes a score term, which is the part that was left out:

```math
\nabla_\theta\mathbb E_{p_\theta}[\widehat k]
=\mathbb E_{p_\theta}\left[
\nabla_\theta\widehat k+
\widehat k\nabla_\theta\log p_\theta\right].
```

---

**Third row: Multiplying by the ratio before differentiating.** During training the tokens come from the old policy $`\mu`$, so a ratio $`w=p_\theta/\mu`$ is needed anyway to correct the sampling distribution. DeepSeek-V3.2 multiplies $`\widehat k`$ by $`w`$ and then differentiates the product [11]. If $`\mu`$ has the same support as $`p_\theta`$ and $`q`$, then

```math
\begin{aligned}
\mathbb E_{a\sim\mu}[w\widehat k]
&=D_{\mathrm{KL}}(p_\theta\|q),\\
\nabla_\theta(w\widehat k)
&=w\log\frac{p_\theta(a)}{q(a)}
\nabla_\theta\log p_\theta(a).
\end{aligned}
```

The second line follows by writing $`w\widehat k=[q+p_\theta\log(p_\theta/q)-p_\theta]/\mu`$ before differentiating. Averaging it under the frozen $`\mu`$ gives the gradient of $`D_{\mathrm{KL}}(p_\theta\Vert q)`$. In the example this equals $`0.8(0.2)\log4\approx0.2218`$, whatever $`\mu`$ is.

The ratio must take part in the differentiation. If $`w`$ is replaced by $`\mathrm{sg}(w)`$, the forward value is unchanged, but the gradient falls back to the second row of the table and becomes $`0.3`$ again.

There is a simpler way if the probabilities of both policies are available over the whole vocabulary: sum over all actions instead of sampling, and both the value and the gradient are exact.

All of this holds at a fixed prefix $`s`$. The prefixes themselves also come from the old policy, and their distribution needs a separate correction, which Chapter 20 develops.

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
        Calculate the KL term ki,t with an estimator of Section 15.5.2.
        J = mean over prompts
            [(1/K) × sum_i (1/Ti) × sum_t (li,t - β × ki,t)].
        θ ← θ + learning_rate × ∇θ J, one ascent step on (15.17).

    Discard the old data. Keeping them requires the off-policy methods of Chapter 20.
```

Prompt tokens and padding are not generated actions. An actually generated `EOS` token is an action and contributes to $`T_i`$. A response cut off by the generation budget contains no sampled EOS to add. The reward assigned to that truncated response is part of the objective.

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

The authors compared GRPO and GDPO using one reward for correctness and one for staying within 4,000 tokens [13, Table 3]. On AIME, a set of competition mathematics problems, the accuracy of DeepSeek-R1-1.5B, with about 1.5 billion parameters, after training with the two methods was 23.1% and 29.4%, respectively, and that of Qwen3-4B-Instruct, with about 4 billion, was 54.6% and 56.9%. GDPO also left fewer overlength responses. Before training, the two models scored 29.8% and 63.7%, but most of their responses exceeded 4,000 tokens. On AIME, then, GDPO lost less accuracy than GRPO while shortening the responses, but it did not exceed the level before training.

### 15.5.4 Optional: When rewards depend on the group

Theorem 15.1 requires a fixed reward function: the score of a response must not depend on which other responses are in its group. Without a reference answer, this condition often fails. Suppose, for example, that a judge model compares the responses in a group in pairs and the reward of a response is its win rate within the group. The same response then scores differently against different opponents. What does an update based on comparison within the group improve in this case? To see this clearly, we first use RLOO from Algorithm 15.1, without dividing by a standard deviation.

**A small example.** Three annotators compare three responses that all answer correctly. Response $`y_1`$ is just `3+4 =7 EOS`, $`y_2`$ adds one sentence of reasoning, and $`y_3`$ explains every step. Their tastes differ:

| Annotator | Taste | Ranking |
|---|---|---|
| First | The shorter the better | $`y_1\succ y_2\succ y_3`$ |
| Second | Wants a reason, but finds the full explanation too long | $`y_2\succ y_3\succ y_1`$ |
| Third | Wants either the full explanation or just the expression and the answer | $`y_3\succ y_1\succ y_2`$ |

One of them is chosen at random to judge each comparison. The first and the third prefer $`y_1`$ to $`y_2`$, so $`P(y_1\succ y_2)=2/3`$. Counting in the same way gives $`P(y_2\succ y_3)=P(y_3\succ y_1)=2/3`$. Each ranking is consistent, yet together they form a cycle, and no response can be called the best. Let the current policy generate the three with probabilities $`(1/2,1/4,1/4)`$.

Sample $`K`$ responses independently. Let $`W_{ij}`$ be the result of comparing $`y_i`$ with $`y_j`$: $`1`$ for a win, $`0`$ for a loss, and $`1/2`$ for a tie. Its expectation is $`P(y_i\succ y_j)`$, and identical responses tie. The reward is the win rate within the group:

```math
R_i=\frac1{K-1}\sum_{j\ne i}W_{ij},
\qquad W_{ij}+W_{ji}=1.
\qquad\text{(15.22)}
```

**What score does a response expect?** Every opponent is drawn independently from the current policy, so

```math
\mathbb E[R_i\mid y_i=y]
=\sum_{y'}\pi_\theta(y'\mid x)P(y\succ y')
=g_{\pi_\theta}(y).
\qquad\text{(15.23)}
```

Here $`g_\pi(y)`$ is the probability that response $`y`$ wins when it is compared with a random response from policy $`\pi`$. In the example, $`y_1`$ ties with itself and beats $`y_2`$ and $`y_3`$ with probabilities $`2/3`$ and $`1/3`$, so

```math
g_{\pi_\theta}(y_1)=\frac12\cdot\frac12+\frac14\cdot\frac23+\frac14\cdot\frac13=\frac12,\qquad
g_{\pi_\theta}(y_2)=\frac{11}{24},\qquad
g_{\pi_\theta}(y_3)=\frac{13}{24}.
```

Since $`y_1`$ appears most often, $`y_3`$, which beats it, has an advantage. The score of a response thus depends on what the current policy tends to generate.

**In which direction does the update move?** The proof of Theorem 15.1 no longer works. When $`y_i`$ wins, its opponent loses, so the rewards $`R_j`$ in the baseline are not independent of $`y_i`$. Fortunately, every comparison hands out exactly $`1`$ point in total. A group contains $`K(K-1)/2`$ comparisons, and dividing by $`K-1`$ shows that its rewards always sum to $`K/2`$. The group mean is therefore always $`1/2`$, and

```math
R_i-b_{-i}=R_i-\frac{K/2-R_i}{K-1}
=\frac{K}{K-1}\left(R_i-\frac12\right).
```

Substituting this into (15.11) and taking the conditional expectation with (15.23) gives

```math
\begin{aligned}
\mathbb E[\widehat g_{\mathrm{LOO}}\mid x]
&=\frac{K}{K-1}\,\mathbb E_{y\sim\pi_\theta}
\left[\left(g_{\pi_\theta}(y)-\frac12\right)\nabla_\theta\log\pi_\theta(y\mid x)\right]\\
&=\frac{K}{K-1}\,\nabla_\theta P(\pi_\theta\succ\bar\pi)\Big|_{\bar\pi=\pi_\theta}.
\end{aligned}
\qquad\text{(15.24)}
```

The second line is obtained as follows. Fix the opponent as some policy $`\bar\pi`$. In the win rate $`P(\pi_\theta\succ\bar\pi)=\sum_y\pi_\theta(y\mid x)g_{\bar\pi}(y)`$, only $`\pi_\theta`$ depends on the parameter. Differentiate, and then set $`\bar\pi=\pi_\theta`$. The constant $`1/2`$ times the score has zero expectation. RLOO therefore raises the win rate against a frozen opponent, and that opponent is the policy that generated the samples. If we subtract only the group mean, the leading factor becomes $`1`$ and the direction is the same. GRPO also divides by the random group standard deviation, which affects the expected direction further, as Section 15.5.1 explained.

The opponent must be frozen, or there is nothing to learn: $`P(\pi_\theta\succ\pi_\theta)`$ always equals $`1/2`$, and its gradient is zero. For the same reason the mean reward of every group is always $`1/2`$, so the training curve shows no progress.

**Is this the gradient of some fixed reward?** Treat the three responses as the three choices of a softmax policy. For a fixed reward $`R`$, (15.5) gives the gradient $`p_j(R_j-J)`$ for logit $`z_j`$. Here $`g_{\pi_\theta}(y_j)`$ takes the place of $`R_j`$, and $`1/2`$ that of $`J`$. We compute it for several policies, omitting the common factor $`K/(K-1)`$:

| Current policy | $`g(y_1)`$ | $`g(y_2)`$ | $`g(y_3)`$ | Gradient with respect to the logits |
|---|---:|---:|---:|---|
| $`(1/2,1/4,1/4)`$ | $`1/2`$ | $`11/24`$ | $`13/24`$ | $`(0,-1/96,1/96)`$ |
| $`(1/4,1/4,1/2)`$ | $`11/24`$ | $`13/24`$ | $`1/2`$ | $`(-1/96,1/96,0)`$ |
| $`(1/4,1/2,1/4)`$ | $`13/24`$ | $`1/2`$ | $`11/24`$ | $`(1/96,0,-1/96)`$ |
| $`(1/3,1/3,1/3)`$ | $`1/2`$ | $`1/2`$ | $`1/2`$ | $`(0,0,0)`$ |

A fixed reward ranks the three responses in one way only. In the first three rows, however, the highest score belongs to $`y_3`$, $`y_2`$, and $`y_1`$ in turn, so no fixed reward can produce this table. In the last row the gradient is zero. When each response has probability one third, every response wins against this policy with probability $`1/2`$, so no opponent can gain from it. Such a policy is called an **equilibrium**.

The update stops at the equilibrium, but it need not get there. Start from $`(1/2,1/4,1/4)`$ and follow the exact gradient of the table with learning rate $`1`$. The most likely response is first $`y_1`$, then $`y_3`$, then $`y_2`$, and then $`y_1`$ again. One round takes about two hundred steps at first; later rounds are wider and slower, and within eight thousand steps one response has a probability above $`0.9`$. A KL penalty that pulls the policy toward a fixed reference can make it settle, and Exercise 15.7 computes where.

Without a cycle, matters are much simpler. If some response beats every other response with probability above $`1/2`$, its $`g_{\pi_\theta}`$ exceeds $`1/2`$ as long as the policy still generates other responses, and its coefficient in (15.24) is always positive.

**What about voting?** The calculation extends to any group reward that treats the peers of a response symmetrically. Let $`r_{\mathrm{self}}(y)=\mathbb E[R_i\mid y_i=y]`$ be the score a response expects for itself, and let $`r_{\mathrm{peer}}(y)=\sum_{j\ne i}\mathbb E[R_j\mid y_i=y]`$ be the total score its $`K-1`$ peers expect. The baseline is the average score of the peers, so

```math
\mathbb E[\widehat g_{\mathrm{LOO}}\mid x]
=\mathbb E_{y\sim\pi_\theta}\left[
\left(r_{\mathrm{self}}(y)-\frac{1}{K-1}r_{\mathrm{peer}}(y)\right)
\nabla_\theta\log\pi_\theta(y\mid x)\right].
\qquad\text{(15.25)}
```

For pairwise comparison, $`r_{\mathrm{peer}}=K/2-r_{\mathrm{self}}`$, and we recover (15.24).

Voting works the other way: peers add to one another's scores. Let $`R_i`$ be the fraction of peers whose answer agrees with that of $`y_i`$, and let $`q(y)`$ be the probability that the current policy gives the answer of $`y`$. Then $`r_{\mathrm{self}}=q`$, and $`r_{\mathrm{peer}}`$ equals $`q`$ plus a constant, so the parentheses in (15.25) reduce to $`\frac{K-2}{K-1}q(y)`$ plus a constant. The update still moves toward agreement with the frozen current policy, and the more common an answer is, the larger its coefficient. With $`K=2`$ the two responses always receive the same score, and the signal vanishes. Voting that rewards only the majority answer gives different numbers, but its scores depend on the current policy in the same way; Appendix G.1 works them out.

If the intention is to raise the total score of the group, for example by rewarding answers that differ from one another, the minus sign does harm. The gradient of the total counts the effect on the peers with weight $`+1`$, whereas (15.25) counts it with weight $`-1/(K-1)`$. When the fraction of identical answers is penalized, the correct coefficient is $`-2q`$, but RLOO supplies only $`-\frac{K-2}{K-1}q`$. This is one third of what it should be for $`K=4`$ and zero for $`K=2`$.

Equation (15.25) is due to Gao et al. [14]. They prove that the part of a reward that one response gains and another loses introduces a rotation, so the update is in general not the gradient of any objective; the cycle above is an example.

They also tested the effect of the minus sign in an experiment. Qwen3.5-9B, a model with about 9 billion parameters, learns to imitate how respondents in different countries answer survey questions. The reward for choosing an option is twice the fraction of people who chose it, minus the fraction of the other responses in the group that agree with it. With only two samples per question, the calculation above says that the penalty has no effect at all, and what remains of the reward simply favors the most popular option. This is what happened. After 200 steps of GRPO with mean-centering only, the answers had concentrated on the majority opinion, and the squared error to the human distribution had risen from 0.20 to 0.49. Counting the effect on the peers with weight $`+1`$ reduced the error to 0.08.

Kimi K3 also uses wins and losses in pairwise comparisons within a group as the reward for general tasks that are hard to verify [15]. Appendix F.3 continues the example as a game: how the equilibrium is defined, and how it can be computed once a KL penalty is added.

## 15.6 Equal-reward groups and exploration

Section 15.1 left one more problem: what happens when every response in a group receives the same reward? Every centered reward is then zero. The stabilizer $`\varepsilon_{\mathrm{num}}`$ prevents division by zero; it cannot produce a task-learning signal. KL or entropy terms may still have nonzero gradients, so the precise conclusion is that the group-relative task-reward term vanishes.

How likely is a useful group? For a prompt whose independent responses succeed with probability $`p`$, a binary-reward group contains both successes and failures with probability

```math
P_{\mathrm{informative}}
=1-p^K-(1-p)^K.
\qquad\text{(15.26)}
```

For $`p=0.1`$ and $`K=4`$, this probability is $`0.3438`$. Increasing $`K`$ to $`8`$ raises it to approximately $`0.5695`$, while doubling the number of generated responses. If $`p=0`$, no finite group size can produce a success. Improving the initial policy, the curriculum, the sampling distribution, or the feedback may then be necessary; Chapter 18 takes this up.

An all-success group can still contain differences in length or tool cost; the chosen reward has merely mapped them to the same value. If we want to tell them apart, another reward term can be added, provided that it reflects something the task really needs.

## 15.7 Batch-level normalization

---

**Optional: REINFORCE++ and the choice of normalization domain**

So far, normalization has taken place within the responses to one prompt. If only one response is sampled per prompt, there is nothing in the group to compare it with, and statistics of the whole batch can be used instead. The basic version of REINFORCE++ [4] computes the return following each token and standardizes it over all valid tokens in the batch:

```math
\widetilde G_{i,t}=R_i-\beta\sum_{u=t}^{T_i}
\log\frac{\pi_{\mathrm{old}}(a_{i,u}\mid s_{i,u})}
              {\pi_{\mathrm{ref}}(a_{i,u}\mid s_{i,u})},
\quad
\widehat A_{i,t}=
\frac{\widetilde G_{i,t}-m_{\mathrm{batch}}}
     {s_{\mathrm{batch}}+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.27)}
```

Here $`m_{\mathrm{batch}}`$ and $`s_{\mathrm{batch}}`$ are the mean and standard deviation of all $`\widetilde G_{i,t}`$ in the batch. The update still uses a PPO-style clipped objective and needs no critic.

What is gained, and what is lost? Suppose that a batch contains two responses of equal length. One is correct on an easy prompt and scores $`1`$; the other is wrong on a very hard prompt and scores $`0`$. Without the KL term, the mean and the standard deviation are both $`0.5`$, and the coefficients are $`+1`$ and $`-1`$. In a large batch, these two statistics hardly depend on any single response and can be regarded as constants. By Lemma 15.1, the direction of the expected gradient at the sampling policy is then essentially unchanged, and the relative weights of the prompts are not altered as they are when we divide by a group standard deviation.

What is lost is the distinction between easy and hard prompts. A wrong answer to a hard prompt is nothing unusual, yet it receives a large negative coefficient; a correct answer to an easy prompt is equally unsurprising, yet it receives a large positive one. The part of a coefficient that reflects only the difficulty of the prompt does not affect the expectation and usually just adds variance. In a small batch there is also bias: the statistics depend on the reward of each response itself, and since they are computed over tokens, longer responses influence them more.

The paper also gives a baseline variant, which samples several responses per prompt, subtracts the group mean reward, and then divides by the standard deviation of the whole batch [4, Appendix A].

---

## 15.8 Summary

This chapter introduced policy-gradient methods that do not train a value model. They replace the value estimate by comparing several responses to the same prompt. The contents are summarized as follows.

- Sections 15.1 and 15.2 started from REINFORCE in the original book and the policy gradient of Chapter 11. The log probability of a response is the sum of its token log probabilities, so one terminal reward can update every token, and differentiation need not pass through sampling or the verifier. The estimate is unbiased, but with a single sampled response its variance is large, and the reward does not show which step contributed most.
- Section 15.3 explained the role of a baseline. By Lemma 15.1, as long as the baseline does not depend on the current sampled response, the expected gradient is unchanged and only the variance changes. The mean reward is not necessarily the best baseline, and a poorly chosen baseline can increase the variance.
- Section 15.4 introduced RLOO. It uses the average reward of the other responses as the baseline and gives an unbiased estimate under independent on-policy sampling (Theorem 15.1), which is the most important theoretical result in this chapter. Subtracting the mean of the whole group differs only by a factor determined by the group size.
- Section 15.5 introduced GRPO. It replaces the value model by group centering and standardization, and it uses a clipped objective to reuse a batch several times. The group standard deviation is random. After dividing by it, Theorem 15.1 no longer applies, and the direction of the expected update may also change.
- Section 15.5.2 analyzed the sampled KL in GRPO. A correct estimate of the KL value does not guarantee a correct gradient. To make both match, the probability ratio must also be differentiated.
- Section 15.5.3 discussed several rewards. Adding them before standardizing can merge different combinations of rewards. Normalizing each one separately and then adding keeps the combinations apart, at the price that the effective weight of each reward varies between groups.
- Section 15.5.4 was optional reading on rewards that depend on the group. When the reward is the win rate in pairwise comparisons within the group, RLOO moves in the direction that raises the win rate against the frozen current policy. If the policy gives every response some probability, the update vanishes exactly at the equilibrium of a game; when the preferences contain a cycle, no fixed reward corresponds to such an update. The mean reward of every group is always $`1/2`$ and cannot measure progress. Voting within the group also depends on the current policy; it raises the answers that are already common.
- Section 15.6 discussed groups whose rewards are all equal, for which the group-relative task signal is zero. A larger group raises the probability of drawing an informative group, but if the success probability is zero, no group size can produce a success.
- Section 15.7 was optional reading on batch-level normalization. It works even with one response per prompt, but all prompts share one baseline, which cannot tell easy prompts from hard ones.

The tools of this chapter are the policy gradient and baseline invariance from Chapters 9 and 10 of the original book, together with the clipping of Chapter 13. The GRPO formula contains several separable choices. The next chapter changes the coefficient, the average, and the ratio one at a time to see how the training of long responses is affected.

## 15.9 Questions and answers

**Q: Without a critic, are we still estimating an advantage?**

The update still uses a return relative to a baseline. RLOO estimates a prompt-level expected response reward through other samples; it does not estimate $`V^\pi(s_t)`$ separately at every intermediate prefix. A standardized GRPO coefficient should likewise not be identified with the true token advantage without additional assumptions.

**Q: Does removing the critic always reduce total computation?**

Not necessarily. It removes the value model's training and inference cost, but may require several generations per prompt. Total cost also depends on response length, group size, generation speed, reward-evaluation speed, and the iterations required to reach a target performance.

**Q: If the coefficients sum to zero, why is the gradient nonzero?**

They multiply different score gradients. From $`\sum_iA_i=0`$ we cannot conclude that $`\sum_iA_i\nabla\log\pi(y_i\mid x)=0`$. Equation (15.14) is a direct example.

**Q: When the reward is the win rate in pairwise comparisons within a group, the mean reward is always $`1/2`$. How do we know whether the model is improving?**

Use a fixed opponent. For example, keep the model from before training. At regular intervals, let the current policy and that model each write a response, and ask the judge to compare them. Win rates at different times can be compared only if the opponent stays the same. If the preferences may contain cycles, beating one old version does not mean beating all of them, so it is better to keep opponents from several stages of training.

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

### Exercise 15.7: Pairwise comparison with a KL penalty

This exercise continues the optional Section 15.5.4. Add a KL penalty to its reward:

```math
R_i=\frac1{K-1}\sum_{j\ne i}W_{ij}
-\beta\log\frac{\pi_\theta(y_i\mid x)}{\pi_{\mathrm{ref}}(y_i\mid x)}.
```

Use the RLOO update (15.11), and give each of the three responses its own logit. At which policy is the expected update zero? How does the group size $`K`$ affect the effective strength of the penalty?

**Solution.** The penalty depends only on $`y_i`$ itself. By Theorem 15.1 and Exercise 15.5, it enters the expected update with coefficient equal to itself, while (15.24) multiplies the win-rate part by $`K/(K-1)`$. The coefficient of $`\nabla_\theta\log\pi_\theta(y\mid x)`$ is therefore

```math
\frac{K}{K-1}\left(g_{\pi_\theta}(y)-\frac12\right)
-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
```

By (15.5), the expected update is zero if and only if this coefficient is the same for all three responses, that is,

```math
\pi_\theta(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)
\exp\left(\frac{g_{\pi_\theta}(y)}{\beta'}\right),
\qquad \beta'=\frac{K-1}{K}\beta.
```

The right side also contains $`\pi_\theta`$, so this equation must be solved numerically, and its solution is where the policy settles. The effective strength of the penalty is $`\beta'`$, which is smaller than the $`\beta`$ written in the reward. The smaller the group, the more the win-rate part is magnified and the weaker the penalty becomes in relative terms: $`\beta'=\beta/2`$ for $`K=2`$, and $`\beta'=3\beta/4`$ for $`K=4`$.

For example, let $`\pi_{\mathrm{ref}}=(0.5,0.25,0.25)`$ and $`\beta'=0.05`$. The numerical solution is about $`(0.367,0.263,0.369)`$. To settle there when training with groups of $`K=4`$, the reward should use $`\beta=0.05\times4/3\approx0.067`$. Appendix F.3.3 starts from a game between two policies and arrives at the same equation, (F.7).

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
14. Gao et al. *When Rewards Depend on the Group, GRPO Plays a Tournament*. arXiv:2611.02404v1, 2 November 2026, Theorem 1, Corollary 2, and Proposition 3 in Section 2, and Section 4.3 with Table 2. The expected group-relative update under group-dependent rewards, and experiments on distributional alignment. [Versioned paper](https://arxiv.org/html/2611.02404v1).
15. Kimi Team. *Kimi K3: Open Frontier Intelligence*. arXiv:2607.24653v2, 2026, Section 4.1.2, “Agentic Generative Reward Model”. Rewards from pairwise comparison within a group. [Versioned paper](https://arxiv.org/abs/2607.24653v2).

The examples, exercises, and KL differentiation in this chapter are teaching constructions.

---

[Previous: Direct Preference Optimization in Training Pipelines](14-direct-preference-optimization.md) · [Contents](../README.md) · [Next: Objectives and Stability for Long Responses](16-stable-reasoning-optimization.md)
