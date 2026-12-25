# Chapter 16: Objectives and Stability for Long Responses

![Figure 16.1: Where we are in this book](../../examples/figures/map-16-en.svg)

**Figure 16.1** Where we are in this book.

Chapters 13 and 15 introduced clipped policy updates and group-relative coefficients. The responses of a reasoning model often contain several thousand tokens. When the methods are applied to them, choices in the formulas that used to look minor become important: what to average over, what to divide by, and what to clip. This chapter examines one by one what these choices change, and ends by asking how one model can think more or less on request.

## 16.1 Motivating question: Why study a denominator in a formula?

Suppose that a GRPO implementation is running and its training reward is increasing. At the same time, responses become longer, especially unsuccessful responses. Several explanations are possible: the task may require more computation, the initial policy may be changing its behavior, the reward may favor length, or the optimization weights may favor particular tokens. A length curve alone does not distinguish these explanations.

The last explanation can be checked directly in the formula. The GRPO objective in Chapter 15 averages token terms within each response before averaging across responses. This ordinary-looking average gives a smaller coefficient to each token in a longer response. Following the question further, updating a policy once from a response involves three decisions:

- **How much does each token count?** Section 16.2 compares three averages, and Section 16.3 asks whether to divide by the group standard deviation.
- **Which data are kept?** Section 16.4 uses DAPO to discuss the selection of informative groups and length control.
- **How far may we push after leaving the old policy?** Section 16.5 moves the ratio from the token to the whole response, and Section 16.6 changes the gradient beyond the clipping boundary.

Section 16.7 takes a different approach and fits a KL-regularized improvement target directly. Section 16.8 returns to length itself and turns it into reasoning effort that a user can adjust. All of these concern a single update. Chapter 18 follows many updates in succession and asks why training can stall.

Unless stated otherwise, advantages have already been calculated and their gradients are stopped, and data are sampled from a frozen $`\pi_{\mathrm{old}}`$. To keep the derivations focused, the main formulas omit reference-policy KL. Original GRPO includes this term; the recipes in Sections 16.4 and 16.6.1 do not [2, 4]. When it is needed, it can be added back as in (15.21).

## 16.2 Three averages and their sample weights

Begin with the first decision. For $`K`$ responses to one prompt, let $`T_i`$ be the number of valid generated tokens in response $`i`$, and let $`\ell_{i,t}(\theta)`$ be its token contribution. Three averages are common:

```math
J_{\mathrm{response}}=
\frac1K\sum_{i=1}^{K}\frac1{T_i}\sum_t\ell_{i,t},
\qquad\text{(16.1)}
```

```math
J_{\mathrm{constant}}=
\frac1{KC}\sum_{i=1}^{K}\sum_t\ell_{i,t},
\quad C>0\text{ fixed in advance},
\qquad\text{(16.2)}
```

```math
J_{\mathrm{token}}=
\frac1{\sum_iT_i}\sum_{i=1}^{K}\sum_t\ell_{i,t}.
\qquad\text{(16.3)}
```

In (16.1), every response has equal total averaging weight, and each token receives weight $`1/(KT_i)`$. In (16.2), every token receives the same fixed weight. In (16.3), all valid tokens in the current group also receive equal weights, but the denominator depends on the realized response lengths.

For one fixed batch, the gradients of (16.2) and (16.3) have the same direction and differ by the scalar $`KC/\sum_iT_i`$. Across random batches, that scalar is data dependent and cannot be treated as a fixed learning-rate change. Equation (16.1) changes relative response weights even within a single batch.

These weights are only the external multipliers. Token log-probability gradients can have different directions and norms, so equally weighted tokens can still change the parameters differently.

### 16.2.1 A length example in the four-cell grid

For this example, expand the response space beyond the three basic candidates. Commands that cross a boundary leave the position unchanged, and STOP counts toward length.

| Response | Outcome | $`T_i`$ | Assigned coefficient $`A_i`$ |
|---|---|---:|---:|
| **R D STOP** | Reaches the goal | $`3`$ | $`+1`$ |
| **R U D D STOP** | Reaches the goal | $`5`$ | $`+1`$ |
| **R STOP** | Misses the goal | $`2`$ | $`-1`$ |
| **R U U STOP** | Misses the goal | $`4`$ | $`-1`$ |

At $`\theta=\theta_{\mathrm{old}}`$, before clipping becomes active,

```math
\nabla\rho_{i,t}
=\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
```

The coefficient multiplying each token's score gradient is therefore as follows.

| Response | Response average | Constant average, $`C=5`$ | Current-group token average |
|---|---:|---:|---:|
| Success, length $`3`$ | $`+1/12`$ | $`+1/20`$ | $`+1/14`$ |
| Success, length $`5`$ | $`+1/20`$ | $`+1/20`$ | $`+1/14`$ |
| Failure, length $`2`$ | $`-1/8`$ | $`-1/20`$ | $`-1/14`$ |
| Failure, length $`4`$ | $`-1/16`$ | $`-1/20`$ | $`-1/14`$ |

Under response averaging, each token in the longer failed response has half the negative coefficient of a token in the shorter failed response. The longer successful response also has a smaller positive coefficient per token. This offers one possible explanation for the observation in Section 16.1: the longer a failed response is, the more lightly each of its tokens is pushed down. Liu et al. pointed out this bias in their analysis of GRPO; after they removed the length average and the group standard deviation, incorrect responses became markedly shorter [1].

How length eventually evolves also depends on shared parameters, reward design, and sampling, and cannot be read from this table alone.

### 16.2.2 State the averaging domain

To say “average over tokens,” we must also say over which domain. Suppose a large batch is divided into microbatches of unequal token counts. Averaging within each microbatch and then averaging their gradients is generally different from a single token average over the large batch.

For example, let two microbatches contain $`10`$ and $`90`$ valid tokens. Giving their local averages equal weight makes a token in the first microbatch count nine times as much as one in the second. Reproducing a global token average requires accumulating unnormalized numerators and using the global valid-token count, or using mathematically equivalent weights.

The DAPO objective in Section 16.4 uses (16.3), with the denominator $`\sum_iT_i`$ counted within a single prompt group. A framework may instead count all tokens in a training batch. When groups have different total lengths, these conventions give different results. We use the single-group form below and leave distributed aggregation to Chapter 20.

### 16.2.3 How can a random denominator change the mean direction?

We saw that (16.2) and (16.3) have the same direction within each fixed batch. Is this still true after averaging over batches? Consider two kinds of batches, each occurring with probability $`1/2`$ and containing $`K=2`$ responses. Batch A has two valid tokens, each with gradient $`(1,0)`$. Batch B has six valid tokens, each with gradient $`(0,1)`$. We specify the token gradients directly to isolate aggregation from reward and clipping.

For a fixed $`C=3`$, the constant-average gradients are $`(1/3,0)`$ and $`(0,1)`$, so

```math
\mathbb E[g_{\mathrm{constant}}]=(1/6,1/2).
```

Token averaging instead gives $`(1,0)`$ and $`(0,1)`$, and hence

```math
\mathbb E[g_{\mathrm{token}}]=(1/2,1/2).
```

The two expected vectors are not parallel. The random denominator changes the relative contribution of different batches, and with it the mean direction. Statements about unbiasedness therefore require an expectation over the entire sampling process; checking one batch is not enough.

## 16.3 Separating reward centering from normalization

The previous section held the coefficients fixed and compared only the averages. The coefficients themselves also set the weights: Chapter 15 subtracts the group mean and then divides by the group standard deviation, and these are separate decisions. DeepSeek-V3.2 centers rewards without the standard-deviation divisor, while retaining a response average [8]. The method of Liu et al., called Dr. GRPO, removes both that divisor and the length average within each response [1]. To isolate the two choices, consider the following constant-scale surrogate:

```math
\widehat A_i^{\mathrm{center}}=R_i-\bar R,\qquad
J_{\mathrm{center}}=
\mathbb E\left[
\frac1{KC}\sum_i\sum_t
\ell_\epsilon(\rho_{i,t},\widehat A_i^{\mathrm{center}})
\right].
\qquad\text{(16.4)}
```

Here $`\ell_\epsilon`$ is the clipping function from Chapter 15. A fixed generation budget is one possible choice of $`C`$. If that budget changes during a curriculum, the update scale changes with it and should be recorded.

Removing the standard deviation gives equal scales to equal reward differences across prompts. For rewards $`(1,1,0,0)`$, the centered coefficients are $`(0.5,0.5,-0.5,-0.5)`$, while standardized coefficients are $`(1,1,-1,-1)`$. The preceding length example used coefficients of $`\pm1`$. Substituting centered coefficients multiplies its constant-average column by another $`0.5`$.

### What does “unbiased” require?

Removing two normalizations makes the weighting easier to inspect, but a finite-group factor remains. Under independent on-policy sampling, fixed reward, group size $`K>1`$ and fixed $`C`$, Lemma 15.2 implies that the unclipped gradient of (16.4) is proportional to the expected-return gradient, with factor $`(K-1)/(KC)`$. For clipped updates on old-policy data, this result no longer holds exactly.

---

**Optional: Derivation of the remaining finite-group factor**

Let

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)].
```

Keep the conditions above and evaluate at $`\theta=\theta_{\mathrm{old}}`$, where clipping is inactive. The sample gradient of (16.4) then satisfies

```math
\begin{aligned}
\mathbb E[\widehat g_{\mathrm{center}}]
&=\frac1C\mathbb E\left[
\frac1K\sum_i(R_i-\bar R)
\nabla_\theta\log\pi_\theta(y_i\mid x)\right]\\
&=\frac{K-1}{KC}\nabla_\theta J.
\end{aligned}
```

Using the RLOO baseline or multiplying by $`K/(K-1)`$ removes the group-mean factor and gives an unbiased estimate of $`\nabla(J/C)`$. To estimate $`\nabla J`$ itself, one must also multiply by $`C`$ or remove it from the averaging denominator.

Fixed common factors can be absorbed into the learning rate. Still, being proportional to a gradient and being a numerically unbiased estimate of it are distinct statements.

Clipping, old-prefix distributions, additional reward normalization, and support changes can introduce further bias. The benefit of removing two normalizations is that the weighting is easier to inspect; it does not follow that every update is unbiased.

---

## 16.4 Selecting informative groups and controlling length: The DAPO recipe

With the weights settled, we turn to the second decision: which data to keep. Section 15.6 showed that all-correct and all-incorrect groups give no group-relative task signal. Responses that run too long, or never finish, also need a rule. DAPO answers these two questions with dynamic sampling and overlength handling, and MiniMax-M1 adopts its dynamic sampling and length penalty [2, 4]. In addition, DAPO retains group-standardized coefficients, uses token aggregation, and separates the lower and upper clipping ranges. Define

```math
\ell_{l,h}(\rho,A)=
\min\{\rho A,\mathrm{clip}(\rho,1-\epsilon_l,1+\epsilon_h)A\}.
\qquad\text{(16.5)}
```

For retained groups, the main surrogate can be written

```math
J_{\mathrm{DAPO}}=
\mathbb E\left[
\frac1{\sum_iT_i}\sum_i\sum_t
\ell_{l,h}(\rho_{i,t},\widehat A_i)
\;\middle|\;0\lt\sum_i c_i\lt K\right],
\qquad\text{(16.6)}
```

where $`c_i\in\lbrace 0,1\rbrace`$ denotes final-answer correctness and $`\widehat A_i`$ is standardized from the actual training reward. Sampling and the retention decision use the frozen old policy. During an update, the retained responses, masks, lengths, and advantages are fixed; the derivative acts on the surrogate integrand. Replacing the sampling policy by the changing $`\pi_\theta`$ inside this conditional expectation would define a different objective, with additional derivatives of the sampling and retention probabilities.

The original paper uses $`+1`$ for correctness and $`-1`$ for incorrectness. For those two rewards alone, changing to $`1/0`$ leaves standardized coefficients unchanged when the numerical stabilizer is ignored. Adding a length penalty breaks this simple equivalence unless all reward components are transformed consistently. The stabilizer can also prevent exact scale invariance.

### 16.4.1 Clip-Higher: Raising the upper bound

Before turning to selection, consider why (16.5) separates the two bounds. For $`A>0`$, a sample term becomes flat when $`\rho>1+\epsilon_h`$. For $`A\lt0`$, it becomes flat when $`\rho\lt1-\epsilon_l`$. Increasing $`\epsilon_h`$ allows a positive-advantage term to continue contributing after a larger probability increase.

The upper bound is most restrictive for tokens with a small old probability. Suppose a sampled token has old probability $`0.01`$ and advantage $`1`$. With $`\epsilon_h=0.2`$, its own term stops directly encouraging an increase after the new probability exceeds $`0.012`$. With $`\epsilon_h=0.4`$, the corresponding value is $`0.014`$. A rare but useful token can hardly grow through its own term. The DAPO authors observed that the entropy of the policy fell quickly during training. They raised $`\epsilon_h`$ to $`0.28`$ and kept $`\epsilon_l`$ at $`0.2`$; the entropy then stayed higher and the sampled responses were more diverse [2]. Section 18.3 explains why falling entropy hinders learning.

These are statements about that term's own derivative. Other samples update shared parameters and can still move the token probability beyond those values. Clipping therefore sets neither a hard probability bound nor an exact KL constraint.

### 16.4.2 Dynamic sampling and its distribution

Now consider selection. Dynamic sampling discards groups that are all correct or all incorrect and continues sampling until enough informative groups have been collected. If independent responses to prompt $`x`$ succeed with probability $`p(x)`$, the retention probability is

```math
h(x)=1-p(x)^K-(1-p(x))^K.
\qquad\text{(16.7)}
```

The retained prompt marginal is proportional to $`\mathcal D(x)h(x)`$. Retention increases the fraction of nonzero task signals in the update batch, but the discarded generations have already incurred a cost.

The prompt distribution has changed. Must the expected gradient direction change with it? Not necessarily. If every discarded group has exactly zero task gradient and the same aggregation rule is used before and after filtering, conditioning on retention produces only a common scalar factor.

To verify this, let $`E`$ denote retention of a complete sampled group and let $`g`$ be its unfiltered gradient. If $`g=0`$ on $`E^c`$ and $`P(E)>0`$, then

```math
\mathbb E[g]=P(E)\mathbb E[g\mid E],
\qquad
\mathbb E[g\mid E]=\frac{\mathbb E[g]}{P(E)}.
```

The probability here includes both prompt sampling and response generation. Resampling separately for each prompt until it passes instead introduces prompt-dependent factors $`1/h(x)`$, which are no longer a common scale.

After adding length rewards, KL, varying group sizes, or new normalization, discarded groups may have nonzero gradients and the conclusion must be checked again. The filtering rule should therefore be stated together with the entire objective.

---

**Optional: How does a finite sampling budget change the expected gradient?**

Actual training cannot resample forever. Suppose we permit at most $`M`$ independent, identically distributed group proposals, with acceptance probability $`p_E=P(E)`$. A cap on proposal count alone preserves the conditional distribution of each retained group. It changes the number retained and gives an empty buffer with probability $`(1-p_E)^M`$. Averaging over the actual number of retained groups gives the following expected gradient supplied to the optimizer, counting a skipped empty-buffer iteration as zero:

```math
\bigl[1-(1-p_E)^M\bigr]\mathbb E[g\mid E].
```

This cap introduces only a common factor. Under a token or wall-clock budget, completion can depend on response length; if the policy changes during collection, the proposal distribution is no longer fixed. Those two cases need a separate analysis.

---

### 16.4.3 A length penalty changes the reward

One way to handle overlong responses is to deduct reward. Let $`L_{\max}`$ be a length limit and $`L_{\mathrm{buf}}`$ the width of a penalty buffer. The soft overlength penalty can be written

```math
R_{\mathrm{len}}(T)=
\begin{cases}
0,&T\le L_{\max}-L_{\mathrm{buf}},\\
\dfrac{L_{\max}-L_{\mathrm{buf}}-T}{L_{\mathrm{buf}}},
&L_{\max}-L_{\mathrm{buf}}\lt T\le L_{\max},\\
-1,&T>L_{\max}.
\end{cases}
\qquad\text{(16.8)}
```

For $`L_{\max}=10`$ and $`L_{\mathrm{buf}}=4`$, lengths $`6,8,10`$ receive penalties $`0,-0.5,-1`$. Adding this quantity to a correctness reward optimizes a joint objective involving correctness and length, which differs from an objective that rewards only correctness.

A response reaching the hard limit may not yet contain its final answer. Labeling it as an ordinary error, masking it entirely, and adding a soft length penalty have different effects. The DAPO paper studies overlength filtering and the soft penalty separately. The aim here is only to stop responses that run too long; Section 16.8 asks how a model can be made to write long or short as requested.

### Algorithm 16.1: An educational DAPO loop

```text
Input: policy πθ, group size K, target B retained groups, generation budget

For each iteration:
    Freeze πold.
    Initialize an empty buffer of retained groups.
    Within the resampling budget:
        Sample prompts and generate K responses to each.
        Calculate correctness and length rewards.
        Retain complete groups containing both correct and incorrect
        answers, using the stated correctness rule.

    After B groups are available or the sampling budget is exhausted:
        Apply the stated action and overlength masks.
        Record retention rate, budget exhaustion, and all generated tokens,
        including tokens from discarded groups.
        If the buffer is empty or no valid action tokens remain:
            Skip the optimizer update.
        Otherwise:
            Calculate group-standardized coefficients and stop their gradients.
            Apply asymmetric clipping.
            Aggregate using actual valid-token counts in the declared domains;
            omit any empty domain before division. A partial buffer uses its
            actual counts, not the target B.
            Update πθ.
            Record lengths and clipping rates.
```

The finite resampling budget and the empty-buffer branch are teaching additions. After a skipped update, whether to continue, stop, or change task selection should follow a rule stated in advance. An actual implementation must also fix the treatment of overlength masks, reward scales, and batch-wide aggregation.

## 16.5 Updating at response level: GSPO

Once kept, data are often used for several updates, and the current policy gradually moves away from the sampling policy. This raises the third decision: how far may we push after the two have separated?

So far, the limit has been applied to tokens: each token has its own ratio $`\rho_{i,t}`$ and its own clipping decision. The whole response, however, has a single terminal reward. When the ratios vary substantially, some tokens of a response continue to update while others have stopped. GSPO uses one length-normalized ratio for the whole response [3], and the later Qwen3 Instruct, Coder, and Thinking models use it [6].

First separate two quantities. The exact response importance ratio is

```math
w_i(\theta)=
\frac{\pi_\theta(y_i\mid x)}{\pi_{\mathrm{old}}(y_i\mid x)}
=\prod_{t=1}^{T_i}\rho_{i,t}(\theta).
\qquad\text{(16.9)}
```

GSPO uses its geometric mean:

```math
q_i(\theta)=w_i(\theta)^{1/T_i}
=\exp\left[\frac1{T_i}\sum_t\log\rho_{i,t}(\theta)\right].
\qquad\text{(16.10)}
```

Its surrogate is

```math
J_{\mathrm{GSPO}}=
\mathbb E\left[\frac1K\sum_i
\ell_\epsilon(q_i,\widehat A_i)\right].
\qquad\text{(16.11)}
```

Since the ratio's scale has changed, the clipping range must be chosen again. After the log ratios of many tokens are averaged, $`q_i`$ is usually very close to $`1`$. In the comparison reported in the paper, the lower and upper bounds are $`1-0.2`$ and $`1+0.27`$ for GRPO, but $`1-0.0003`$ and $`1+0.0004`$ for GSPO, a difference of nearly three orders of magnitude [3, Section 5.1].

### 16.5.1 Deriving the gradient

Without clipping, the chain rule gives

```math
\nabla q_i=q_i\nabla\log q_i
=\frac{q_i}{T_i}\sum_t
\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
```

Hence

```math
\nabla J_{\mathrm{GSPO}}
=\mathbb E\left[
\frac1K\sum_i\frac{q_i\widehat A_i}{T_i}
\sum_t\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t})
\right].
\qquad\text{(16.12)}
```

All tokens in one response share $`q_i`$. Restoring clipping makes them share the same clipping decision, which still depends on the advantage sign. Note that the factor $`1/T_i`$ remains: GSPO changes the clipping granularity, while tokens in a longer response still receive smaller coefficients, unlike the fixed length weighting of Dr. GRPO.

### 16.5.2 Three token ratios

Use the response **R D STOP**, but now allow additional command sequences. We are not using the fixed three-candidate prefix probabilities of Chapter 11. Along the three sampled prefixes, let old selected-token probabilities be $`(0.4,0.6,0.5)`$ and new probabilities be $`(0.6,0.3,0.5)`$. Other available tokens receive the remaining probability at each prefix.

The ratios are then $`(1.5,0.5,1)`$. Let the advantage be $`+1`$ and, for illustration, use the same clipping interval $`[0.8,1.2]`$ for both methods.

GRPO's three local objective terms are $`1.2,0.5,1`$. The first term is flat in the direction of further probability increase; the other two retain local gradients. GSPO instead gives

```math
w=1.5\times0.5\times1=0.75,
\qquad q=0.75^{1/3}\approx0.90856.
\qquad\text{(16.13)}
```

This response ratio remains below the positive-advantage upper threshold. All three tokens retain gradients, each with coefficient $`q/3`$ before averaging across responses.

If all three token ratios equal $`1.3`$, then $`q=1.3`$. A positive advantage makes the entire response term flat. A negative advantage does not, because it stops an update only when the ratio falls below the lower bound. A ratio outside the interval does not always remove the sample's contribution.

### 16.5.3 Geometric normalization is not exact importance sampling

The GSPO ratio is a root of the importance ratio. Does it still correct the sampling distribution? Consider exact importance sampling first. When the behavior distribution covers the target support and the relevant expectations exist,

```math
\mathbb E_{y\sim\pi_\theta}f(y)
=\mathbb E_{y\sim\pi_{\mathrm{old}}}[w(y)f(y)].
\qquad\text{(16.14)}
```

Replacing $`w`$ by $`w^{1/T}`$ generally destroys this identity. GSPO's ratio is a surrogate design for controlling numerical scale and update behavior.

A token ratio has a clear but narrower interpretation: at a fixed state, it corrects the conditional action distribution. Even a single sample can give an unbiased importance-sampling estimate, although its variance may be large. What a token ratio does not generally correct is the distribution of earlier prefixes.

The GSPO paper motivates its method partly through concerns about single-sample token ratios. In terms of the distinction above, the difficulties are variance and the prefix distribution; a single sample does not itself create bias.

### Algorithm 16.2: The core GSPO update

```text
Given grouped responses sampled from frozen πold:

    Compute each group-relative Ai and stop its gradient.
    For each response i:
        Δi = sum over valid generated tokens
             (current_logp - old_logp) / Ti
        qi = exp(Δi)
        Ji = min(qi × Ai, clip(qi, 1-εl, 1+εh) × Ai)

    Maximize the average of the response terms Ji.
```

GSPO-token is a variant that uses stopped-gradient constructions to retain a response-level forward ratio while allowing token-specific coefficients. Equivalence to basic GSPO requires conditions such as equal advantages within each response. Token-specific or multi-turn feedback requires an explicit formula.

## 16.6 Retaining useful gradients beyond a hard clipping boundary

GSPO changes the granularity of the ratio, but not what happens beyond the boundary: once a positive-advantage term crosses the upper bound, its gradient drops to zero. This limits the update, but the term also stops supplying a learning signal. CISPO and SAPO change precisely this derivative beyond the boundary.

### 16.6.1 CISPO: Clip a weight and stop its gradient

The first approach limits only the weight and lets the token continue to contribute. MiniMax-M1 introduced CISPO for this purpose, and the later RL training of M4 specialists retains it [4, 7]. CISPO clips a token ratio and uses the clipped value as a stopped-gradient weight:

```math
\widehat\rho_{i,t}=
\mathrm{clip}(\rho_{i,t},1-\epsilon_l^{\mathrm{IS}},1+\epsilon_h^{\mathrm{IS}}),
```

```math
J_{\mathrm{CISPO}}=
\mathbb E\left[
\frac1{\sum_iT_i}\sum_i\sum_t
\mathrm{sg}(\widehat\rho_{i,t})\,
\mathrm{sg}(\widehat A_i)\,
\log\pi_\theta(a_{i,t}\mid s_{i,t})\right].
\qquad\text{(16.15)}
```

The coefficient of the score gradient is $`\widehat\rho_{i,t}\widehat A_i`$. Take $`A=1`$, $`\rho=1.3`$, and an upper bound of $`1.2`$. A PPO-style term is already flat, with coefficient $`0`$, while the CISPO coefficient is still $`1.2`$. Both formulas contain a clipping operation, but PPO clips the objective being differentiated and CISPO clips a weight that is not, so their derivatives differ.

The original experiments use no effective lower bound and tune the upper bound, together with dynamic sampling and length penalties. The expression above is the general two-sided form.

Weight clipping changes the estimate, and a token ratio does not fully correct prefix distributions. Stopping a gradient only specifies the update rule; these sources of bias remain.

### 16.6.2 SAPO: Smooth control of the update

Beyond the boundary, the CISPO coefficient stays at the upper bound. Could it instead shrink gradually with the size of the deviation? Qwen's **Soft Adaptive Policy Optimization** (SAPO) replaces the hard clip by a smooth function and was used to train the Qwen3-VL family [5]. Define

```math
f_\tau(\rho)=\frac4\tau\sigma(\tau(\rho-1)),
\qquad \sigma(z)=\frac1{1+e^{-z}},\quad\tau>0.
\qquad\text{(16.16)}
```

With response averaging, the objective is

```math
J_{\mathrm{SAPO}}=
\mathbb E\left[\frac1K\sum_i\frac1{T_i}\sum_t
f_{\tau_i}(\rho_{i,t})\,\mathrm{sg}(\widehat A_i)\right].
\qquad\text{(16.17)}
```

Positive and negative coefficients use $`\tau_{\mathrm{pos}}`$ and $`\tau_{\mathrm{neg}}`$, respectively. For $`v=\sigma(\tau(\rho-1))`$, direct differentiation yields

```math
f_\tau'(\rho)=4v(1-v),
\qquad
\nabla[f_\tau(\rho)A]
=4v(1-v)\rho A\nabla\log\pi_\theta(a\mid s).
\qquad\text{(16.18)}
```

At $`\rho=1`$, the gating factor $`4v(1-v)`$ equals $`1`$, so the local gradient agrees with the unclipped term. As $`\lvert\rho-1\rvert`$ grows, this gating factor decreases smoothly; increasing $`\tau`$ makes the decrease sharper.

The full gradient coefficient is also multiplied by $`\rho A`$. The update direction therefore depends on the advantage sign, and the coefficient need not decrease monotonically in $`\rho`$.

Again take $`A=1`$ and $`\rho=1.3`$, with $`\tau=4`$. Then $`v=\sigma(1.2)\approx0.7685`$ and

```math
4v(1-v)\rho\approx0.9251.
```

We can now compare the methods side by side, as shown in Figure 16.2.

![Figure 16.2: Score-gradient coefficients of several methods as the probability ratio varies, for advantage 1 and upper clipping bound 1.2](../../examples/figures/update-coefficients-en.svg)

**Figure 16.2** The coefficient of the score gradient as a function of the probability ratio $`\rho`$, for $`A=1`$ and upper bound $`1.2`$. At $`\rho=1.3`$, the unclipped coefficient is $`1.3`$, PPO clipping gives $`0`$, CISPO gives $`1.2`$, and SAPO ($`\tau=4`$) gives approximately $`0.9251`$.

Beyond the upper bound, the PPO coefficient drops to zero at once, CISPO stays at the bound, and SAPO decreases smoothly, lying between the two at $`\rho=1.3`$. Just past $`\rho=1`$, the SAPO curve first rises slightly before falling; this is the effect of the factor $`\rho`$ in the coefficient.

SAPO still uses group standardization and response-length averaging, so the weighting questions of Sections 16.2 and 16.3 remain. Smoothness changes only how the gradient decays; it does not guarantee unbiasedness for the original expected reward. The paper also gives an approximate connection to a sequence-level GSPO-like formulation, assuming ratios near $`1`$ and low within-response dispersion of log ratios; long responses need not satisfy these conditions.

## 16.7 Another approach: Fitting a KL-regularized improvement step

The preceding sections all start from a ratio multiplied by an advantage, and modify the weights, the data, or the derivative beyond the boundary. This section asks a different question: if the response distribution could be chosen freely, where should this step end? Chapter 12 has already given the KL-regularized optimum. Once the target is known, the policy can be fitted to it directly.

The updates of Kimi k1.5 and K2 are obtained in this way [9, 10], and K2.5 later moved the method to the token level [17]. Training proceeds in rounds. At the start of each round, freeze the current policy and call it $`\mu`$. It is used both to generate the samples and as the reference of the KL penalty. Within the round, the sampled responses and their rewards stay fixed; the next round uses a new $`\mu`$. The KL penalty here therefore limits only how far one round can go. The reference policy of Chapter 12 never changes, so it limits how far the whole of training can go.

### 16.7.1 Fitting the improvement target for a whole response

**Where should this step end?** Fix the prompt $`x`$ and maximize $`\mathbb E_\pi R-\beta D_{\mathrm{KL}}(\pi\Vert \mu)`$ over all response distributions. By Theorem 12.1, the optimum reweights $`\mu`$ by $`\exp(R/\beta)`$:

```math
\pi^*(y\mid x)=\frac{\mu(y\mid x)\exp(R(x,y)/\beta)}{Z(x)},\qquad
Z(x)=\mathbb E_{y\sim\mu}\exp(R(x,y)/\beta).
```

Consider the smallest possible example. There are only two responses, each with probability $`1/2`$ under $`\mu`$, with rewards $`1`$ and $`0`$, and $`\beta=1`$. Then $`Z=(e+1)/2\approx1.859`$, and the target probabilities are $`0.731`$ and $`0.269`$. The response with the higher reward becomes more likely, but its probability does not reach $`1`$, because the KL penalty keeps the policy from moving too far from $`\mu`$ in one step.

**How can the policy approach this target?** Take the logarithm of the optimum and multiply by $`\beta`$:

```math
\beta\log\frac{\pi^*(y\mid x)}{\mu(y\mid x)}
=R(x,y)-\beta\log Z(x).
```

On the left is the log ratio of the policy to $`\mu`$. On the right is the reward minus a number that does not depend on $`y`$, much like a reward minus a baseline. We only need to fit the log ratio of $`\pi_\theta`$ to the right-hand side.

The difficulty is that $`Z(x)`$ is an expectation over all possible responses and cannot be computed directly. The K1.5 paper discusses a sample estimate of it, and also finds that simply using the group mean reward in place of $`\beta\log Z(x)`$ works well; K2 follows the latter [9, 10]. Taking the squared error over $`K`$ sampled responses gives the loss

```math
L(\theta)=\frac1K\sum_i
\left[\beta\log\frac{\pi_\theta(y_i\mid x)}{\mu(y_i\mid x)}
-(R_i-\bar R)\right]^2,
\qquad \bar R=\frac1K\sum_i R_i.
\qquad\text{(16.19)}
```

The ratio uses the probability of the entire response, including its reasoning tokens. Neither its denominator nor the centered rewards receive gradients.

**How does one step on this loss change the policy?** Write $`A_i=R_i-\bar R`$ and $`d_i=\log[\pi_\theta(y_i\mid x)/\mu(y_i\mid x)]`$. Since $`\mu`$ is frozen, $`\nabla d_i=\nabla\log\pi_\theta(y_i\mid x)`$. Differentiate the square, and divide the descent direction by the positive constant $`2\beta`$:

```math
\begin{aligned}
\nabla L
&=\frac{2\beta}{K}\sum_i(\beta d_i-A_i)\nabla\log\pi_\theta(y_i\mid x),\\
-\frac1{2\beta}\nabla L
&=\frac1K\sum_i(A_i-\beta d_i)\nabla\log\pi_\theta(y_i\mid x).
\end{aligned}
\qquad\text{(16.20)}
```

The update coefficient of each response is $`A_i-\beta d_i`$. At the start, $`\pi_\theta=\mu`$ and $`d_i=0`$, so the coefficient is $`A_i`$ and the direction is that of the group-centered update of Chapter 15. Away from this point, the coefficient changes linearly with the log ratio.

In the example above, $`A=(0.5,-0.5)`$. When the log ratio of the first response reaches $`0.2`$, its coefficient has fallen to $`0.3`$; at $`0.5`$ it is zero; beyond that it is negative and pulls the probability back. No clipping is needed here. The quadratic term acts like a spring, pulling harder the farther the policy is from $`\mu`$.

**How much is lost by using the group mean in place of $`\beta\log Z`$?** Suppose that the rewards are bounded. For large $`\beta`$,

```math
\beta\log Z=\mathbb E_\mu R+\frac{\mathrm{Var}_\mu(R)}{2\beta}+O(\beta^{-2}).
```

The larger $`\beta`$ is, or the smaller the variance of the reward, the closer $`\beta\log Z`$ is to the mean reward, and $`\bar R`$ is a sample estimate of that mean.

In the example, $`\beta=1`$ is not large. Here $`\beta\log Z\approx0.620`$, the mean reward is $`0.5`$, and the first two terms above give $`0.625`$. With the mean in place of $`\beta\log Z`$, the target probabilities of the two responses become $`0.5e^{0.5}\approx0.824`$ and $`0.5e^{-0.5}\approx0.303`$. They add up to $`1.128`$, so they cannot both be reached, and the squared loss has to compromise. If the two responses are given equal weight and the loss is minimized, the probability of the first response is about $`0.714`$, not far from the exact target $`0.731`$.

The method needs no value model. It still assigns credit to whole responses and cannot tell which step made the difference.

---

**Optional: Expansion of $`\beta\log Z`$**

Omit $`x`$. Since the rewards are bounded, we can expand the exponential:

```math
Z=\mathbb E_\mu e^{R/\beta}
=1+\frac{\mathbb E_\mu R}{\beta}
+\frac{\mathbb E_\mu R^2}{2\beta^2}+O(\beta^{-3}).
```

With $`\log(1+u)=u-u^2/2+O(u^3)`$, this gives

```math
\begin{aligned}
\beta\log Z
&=\beta\left[\frac{\mathbb E_\mu R}{\beta}
+\frac{\mathbb E_\mu R^2}{2\beta^2}
-\frac{(\mathbb E_\mu R)^2}{2\beta^2}+O(\beta^{-3})\right]\\
&=\mathbb E_\mu R+\frac{\mathrm{Var}_\mu(R)}{2\beta}+O(\beta^{-2}).
\end{aligned}
```

---

### 16.7.2 Moving to the token level: Kimi K2.5

**Why is a constraint on the whole response not enough?** Equation (16.20) controls the update through the log ratio $`d_i`$ of the whole response. For a long response, $`d_i`$ is a sum over thousands of token log ratios. Some are positive and some negative, so the sum may be close to zero while individual tokens have moved far away. Real systems add another source: sampling and training often run on two different frameworks, which do not compute exactly the same probability for the same token, and this amplifies the drift. Kimi K2.5 therefore moves the constraint to each token [17].

**How is the objective rewritten?** First expand the squared error. Take the square for one response in (16.19), drop $`A_i^2`$, which does not depend on $`\theta`$, and divide by $`-2\beta`$:

```math
-\frac1{2\beta}\left[(\beta d_i-A_i)^2-A_i^2\right]
=d_iA_i-\frac\beta2d_i^2.
```

Minimizing the squared error is therefore equivalent to maximizing the average of the right-hand side over the responses. Its first term moves the probability according to the reward, and its second pulls it back.

Now make two replacements, where $`\rho_{i,t}`$ is the token ratio of Chapter 15:

- Replace $`d_i`$ of the whole response by $`\log\rho_{i,t}`$ of a single token, and average over all tokens. Every token now has its own pull.
- In the first term, replace $`\log\rho_{i,t}`$ by the clipped $`\rho_{i,t}`$. The two have the same gradient at $`\rho_{i,t}=1`$; once the ratio leaves the clipping interval, this term no longer has a gradient.

The result is the objective that K2.5 maximizes:

```math
J_{\mathrm{K2.5}}=
\mathbb E\left[
\frac1{\sum_iT_i}\sum_i\sum_t
\left\{\mathrm{clip}(\rho_{i,t},\rho_{\min},\rho_{\max})A_i
-\tau_{\mathrm{reg}}(\log\rho_{i,t})^2\right\}\right],
\quad 0\lt\rho_{\min}\lt1\lt\rho_{\max}.
\qquad\text{(16.21)}
```

Here $`A_i=R_i-\bar R`$ is still the group-centered reward, and $`\tau_{\mathrm{reg}}\gt0`$ is the strength of the pull, playing the role of $`\beta/2`$ above.

**What does the gradient look like?** Differentiate term by term. Away from the two boundary points,

```math
\nabla(\log\rho_{i,t})^2=2\log\rho_{i,t}\,\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}),
\qquad
\nabla\,\mathrm{clip}(\rho_{i,t},\rho_{\min},\rho_{\max})
=\begin{cases}
\rho_{i,t}\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}),&\rho_{\min}\lt\rho_{i,t}\lt\rho_{\max},\\
0,&\rho_{i,t}\lt\rho_{\min}\text{ or }\rho_{i,t}\gt\rho_{\max}.
\end{cases}
```

Apart from the common denominator $`\sum_iT_i`$, the coefficient of the token score gradient is therefore

```math
\mathbf1\{\rho_{\min}\lt\rho_{i,t}\lt\rho_{\max}\}\,\rho_{i,t}A_i
-2\tau_{\mathrm{reg}}\log\rho_{i,t}.
\qquad\text{(16.22)}
```

At $`\rho=1`$ it equals $`A_i`$, as in the group-centered update. Once the ratio leaves the interval, the reward term has no effect, whether the advantage is positive or negative, and only the squared term remains, pulling the ratio back toward $`1`$.

**How does this differ from PPO clipping?** PPO clipping depends on the sign of the advantage. With the interval $`[0.8,1.2]`$ and $`\tau_{\mathrm{reg}}=0.1`$, the two compare as follows:

| Ratio $`\rho`$ | $`A`$ | Coefficient, PPO clipping | Coefficient, K2.5 |
|---:|---:|---:|---:|
| $`1.1`$ | $`+1`$ | $`1.1`$ | $`1.0809`$ |
| $`1.3`$ | $`+1`$ | $`0`$ | $`-0.0525`$ |
| $`1.3`$ | $`-1`$ | $`-1.3`$ | $`-0.0525`$ |
| $`0.7`$ | $`+1`$ | $`0.7`$ | $`0.0713`$ |
| $`0.7`$ | $`-1`$ | $`0`$ | $`0.0713`$ |

While the ratio stays inside the interval (first row), the two are almost the same. Outside it, there are two cases.

- The probability has moved against the advantage (third and fourth rows). In the third row, for example, the advantage is negative, yet the probability has risen by thirty percent. PPO wants to push it down and keeps the full coefficient, whose magnitude grows with $`\rho`$. K2.5 instead regards a sample that has drifted this far as unreliable. It no longer updates by the reward of this sample and keeps only a pull that grows slowly with $`\log\rho`$.
- The probability has moved with the advantage (second and fifth rows). PPO leaves the token where it is, while K2.5 pulls it back a little.

The K2.5 report found this clipping essential for stable training on tasks that need long-horizon, multistep tool use [17]. Kimi K3 follows the same algorithm. Its long trajectories may take several rounds of updates to finish, so the collected data are stale; the report credits the per-token regularization with tolerating such data [11].

---

**Optional: Comparison with the text of the K2.5 report**

Equation (16.21) differs from Equation (1) of the report only in notation. In a few places, the text of the report disagrees with its own formula. Readers of the original should note them; we follow the formula throughout.

- **What is clipped?** The formula clips the probability ratio $`\rho`$, with endpoints written $`\alpha,\beta\gt0`$. The text says instead that a token keeps its gradient when its log ratio lies within $`[\alpha,\beta]`$. Limiting $`\rho`$ to $`[\rho_{\min},\rho_{\max}]`$ is the same as limiting $`\log\rho`$ to $`[\log\rho_{\min},\log\rho_{\max}]`$, so the two descriptions are interchangeable, but the endpoints must be converted. If the positive number $`\alpha`$ were used directly as a lower bound on the log ratio, even $`\rho=1`$ would be excluded.
- **Are all gradients outside the interval zero?** The report says that gradients outside the interval are zeroed out. By (16.22), only the reward term is zeroed; the pull of the squared term remains.
- **Maximize or minimize?** The report calls Equation (1) a loss and says that it is minimized. With the signs as printed, however, minimizing it would push down responses with high rewards and encourage ratios far from $`1`$. By the derivation above, the expression should be maximized or, equivalently, its negative minimized.

---

## 16.8 How can reasoning effort be made adjustable?

Sections 16.2 and 16.4 treated length as something to guard against: averaging should not favor long responses by accident, and responses should not grow out of control. Length can also be chosen on purpose. More reasoning makes a hard problem more likely to be solved, at the cost of more tokens and a longer wait. Some users will wait and others will not. Can one model think more or less on request?

### 16.8.1 Is it worth thinking longer?

First ask how long a model should think. In the grid task, suppose that the model begins with a wrong route and then checks it repeatedly. Each pass writes $`\ell=4`$ tokens. If the route is still wrong, the pass repairs it with probability $`p`$, and a correct route is never spoiled. The model cannot tell for certain that the route is right, so its decision is how many passes to make. After $`n`$ passes the success rate is $`S(n)=1-(1-p)^n`$.

Set a price $`c`$ per token and maximize success minus cost:

```math
\max_n\ \left[S(n)-c\,\ell n\right].
\qquad\text{(16.23)}
```

Pass $`n`$ raises success by $`S(n)-S(n-1)=p(1-p)^{n-1}`$, which shrinks as $`n`$ grows. Another pass is worthwhile while this gain exceeds its cost:

```math
p(1-p)^{n-1}\gt c\,\ell.
\qquad\text{(16.24)}
```

The optimal $`n`$ is the largest integer that satisfies this condition. If even the first pass fails it, the best choice is to make no pass at all.

### Example 16.1: At one price, hard problems get more thought

Take an easy problem with $`p=0.9`$ and a hard one with $`p=0.3`$, and apply (16.24) at three prices:

| Price per token $`c`$ | Passes, easy | Success, easy | Passes, hard | Success, hard |
|---:|---:|---:|---:|---:|
| $`0.05`$ | 1 | $`0.900`$ | 2 | $`0.510`$ |
| $`0.01`$ | 2 | $`0.990`$ | 6 | $`0.882`$ |
| $`0.0025`$ | 2 | $`0.990`$ | 10 | $`0.972`$ |

Lowering the price raises the effort. The easy problem soon needs no further thought, and almost all of the extra tokens go to the hard one.

What if, instead of setting a price, we require four passes on every problem? The two problems together still use eight passes, as at $`c=0.01`$, but average success falls from $`0.936`$ to $`0.880`$. The easy problem gets too much thought and the hard one too little.

Other problems behave the same way: at an equal budget, a common price is never worse than a common length. Let every problem use its optimal number of passes at a common price, for a total of $`N`$ passes, and take any other allocation of at most $`N`$ passes. By (16.23), the other allocation cannot have a higher total success minus cost. Its cost is no higher either, so its total success cannot be higher. In the language of optimization, the price $`c`$ is the Lagrange multiplier of the total budget: it is the same for every problem, while the lengths differ.

The comparison assumes that the model can tell which problem is harder. If it cannot, a common price also gives every problem the same length.

### 16.8.2 Putting effort into the reward

A model can follow a request only if it sees the request. Put the effort level $`e`$ in the prompt, so that the policy becomes $`\pi_\theta(y\mid x,e)`$, and let the reward depend on $`e`$. If the price varies during training but the model is not told, it cannot tell which price applies. It can only adapt to the average price and never learns several levels of effort for the same problem.

The reward is commonly written in one of three ways.

**First form: Charge a price.** Carry (16.23) over directly with $`R_e=R-c_eT`$, using a lower price $`c_e`$ at a higher level. This is the simplest choice, with two difficulties.

The first is that the price is hard to set. Kleinman et al. tried $`c_e=\lambda/e`$ with $`e`$ from 1 to 5 [12]. At $`\lambda=10^{-4}`$ the price was too low: responses became shorter overall but did not differ across levels, so the model had not learned to adjust. At $`\lambda=10^{-3}`$ the levels separated somewhat, but both length and accuracy fell sharply.

The second is that a price encourages giving up. By (16.24), if a problem is so hard that $`p\le c\,\ell`$, making no pass at all is optimal. Even for problems that are not this hard, sampling creates the same pressure. Suppose that all four responses in a group are wrong, with lengths $`4,8,12,16`$, and $`c_e=0.01`$. After centering, the coefficients are

```math
(0.06,\ 0.02,\ -0.02,\ -0.06).
```

A group that used to supply no task gradient now encourages the shorter wrong answers. Dividing by the group standard deviation as well gives approximately $`(1.34,0.45,-0.45,-1.34)`$, the same scale as a group with both right and wrong answers. When problems are hard and whole groups often fail, the model may learn to give up quickly.

**Second form: Specify a length.** Write a target length $`n_e`$ in the prompt, such as “Think for 1000 tokens,” and penalize deviation from it. One of the L1 rewards is [13]

```math
R_e=R-\alpha_{\mathrm{L}}\left|n_e-T\right|,\qquad
\alpha_{\mathrm{L}}=0.0003.
\qquad\text{(16.25)}
```

During training $`n_e`$ is drawn at random between 100 and 4000. How well does the trained model control its length? On mathematics, the average length over a dataset differs from the request by only about 3%, but individual responses vary more, with a root-mean-square error of about 18%. In domains not used for training, the error of the average rises to 20%–40% [13].

The interface is direct, but the user must estimate how many tokens a problem needs. Giving every problem the same number brings back the common-length difficulty of Example 16.1.

**Third form: Specify a relative length.** Fix no absolute number, and measure instead against the length that the problem usually needs. In e1, Kleinman et al. let $`e`$ be a proportion between 0.2 and 1. During training, the problem and $`e`$ go into the prompt together, 16 responses are sampled, and the average length $`\bar T_{+}`$ of the correct ones is computed. A response scores only if it is correct and $`T\lt 2.5\,e\,\bar T_{+}`$ [12].

For example, suppose that three responses in a group are correct, with lengths $`8,10,12`$ and average $`10`$. At $`e=0.4`$ the limit is $`2.5\times0.4\times10=10`$, and only the response of length $`8`$ scores. At $`e=1`$ the limit is $`25`$, and all three score.

Setting the limit in this way has three benefits. Correct responses to hard problems are longer to begin with, so hard problems automatically receive a looser limit. As the model learns to write less, the average falls and the limit tightens with it. The reward is a product, so every wrong response scores zero; a group that fails entirely still has no task gradient and does not favor short responses. The L1 paper contains a comparison on this last point: in another version that sets only an upper limit, replacing the product by a sum made the chain of thought collapse to extremely short lengths [13, Appendix A.7].

The e1 authors report that, on mathematics and at the same performance as the model before RL, tokens fall to about one-third on average. Larger models save less, about half at 32B [12].

Kimi K3 also sets a limit per problem, but measures it against a fixed reference: the model before RL gives an initial budget for each problem, and each level multiplies it by its own factor. The reward of any response over budget, right or wrong, is replaced by $`-1`$ [11].

### 16.8.3 Combining several effort levels in one model

Published approaches fall roughly into three groups.

- **Mix demonstrations and truncate at deployment.** Qwen3 uses SFT on a mixture of responses with and without thinking, switched by `/think` and `/no_think` in the prompt. A user can also set a thinking budget; when it is reached, the system inserts a sentence asking the model to answer from the thinking so far. The report states that this ability was not explicitly trained and emerged after the two modes were combined [14, Section 4.3].
- **Name the level in the prompt and train on all levels.** gpt-oss supports low, medium, and high effort, stated in the system prompt as in “Reasoning: low,” and was trained for these three levels [15, Section 2.5.2].
- **Train one specialist per level, then merge.** DeepSeek-V4 gives each mode its own length penalty and context window and runs RL separately [16, Section 5.1.1]. Kimi K3 trains nine specialists, one for each combination of three domains and three effort levels [11, Sections 4.1.2–4.1.3]. Both then consolidate the specialists by on-policy distillation, as described in Section 21.4.4.

Truncation and low effort are different. A high-effort policy that is interrupted may still be partway through an unfinished line of thought, whereas a policy trained at short lengths has had a chance to learn to write a usable answer early. The authors of L1 compared their 1.5B model with S1, which stops at the budget and forces an answer. At budgets of 512 and 1024 tokens, the accuracy of L1 was 20–25 percentage points higher [13].

How large the gap is for other models has to be measured. Report both success and actual token use at every level (see Section 23.2.2), check that success really rises with effort, and compare low effort with truncated high effort at the same number of tokens.

### 16.8.4 Agent tasks: Charging for thinking and turns together

So far a response has been a single piece of text. If the model can call tools over several turns, a price on thinking alone leaves a gap.

Suppose that each thinking token costs $`0.01`$, and that each tool call takes $`3`$ tokens to write but is free. Both of the following ways complete the task:

| Way | Thinking tokens | Call tokens | Total output | Charge for thinking only | Plus $`0.02`$ per turn |
|---|---:|---:|---:|---:|---:|
| One turn: think for $`12`$ tokens, one call | $`12`$ | $`3`$ | $`15`$ | $`0.12`$ | $`0.14`$ |
| Four turns: $`2`$ thinking tokens and one call each | $`8`$ | $`12`$ | $`20`$ | $`0.08`$ | $`0.16`$ |

If only thinking is charged, the four-turn way is cheaper. Yet it writes more tokens in all, and the tool result of every turn also takes up context. The remedy is to charge for both:

```math
R_e=R-c_eT_{\mathrm{think}}-c'_eN_{\mathrm{turn}},
```

where $`T_{\mathrm{think}}`$ is the number of thinking tokens and $`N_{\mathrm{turn}}`$ the number of turns. With $`c'_e=0.02`$ we obtain the last column of the table, and the order is reversed.

MiniMax met exactly this problem when training M4. With a penalty on thinking length alone, the thinking within each turn became shorter, but the number of tool-call turns grew and the trajectories became fragmented. They changed to penalizing thinking length and turns together, with two further rules [7]. The penalty is measured against a low quantile within the group, a relative standard like that of e1. It is also capped below the reward gap between right and wrong, so a correct response always ranks above a wrong one. The article reports that the total number of turns then fell sharply and that pass rates on DeepSWE v1.1 rose at every effort level, with about 80% of the “original” output tokens; it does not say which training run “original” refers to.

Kimi K3 takes another approach: the budget for agent tasks is set on cumulative output tokens, which include both reasoning and tool-call arguments [11]. Additional turns then count against the budget as well.

## 16.9 How to read a new recipe

For a new training recipe, write it down in terms of the three decisions of this chapter before looking at benchmark results:

- **Weights**: how the reward is built, which baseline is subtracted, whether it is divided by a standard deviation, and over which domain it is averaged.
- **Data**: which distribution generated the samples, which groups or responses are filtered out, how length enters the reward, and whether this depends on an effort level in the prompt.
- **Update**: whether the ratio is computed per token or per response, which quantities have stopped gradients, what the derivative is beyond the boundary, and whether a reference KL or an entropy term is included.

Then compare the result with a specified baseline, item by item, to see exactly what has changed. The table below arranges the choices of this chapter in this way. The first two rows correspond to Sections 16.3 and 16.2, the third and fourth to Section 16.4, and the last four to Sections 16.5 through 16.8 in order.

| Decision | What changes mathematically | Concrete examples in this chapter |
|---|---|---|
| Center or standardize rewards | Finite-group dependence and relative prompt scales | Original GRPO versus centered-reward objectives |
| Average by response, fixed budget, or token count | Relative token/response weights and sometimes the expected update direction | Equations (16.1)–(16.4) |
| Retain only informative groups | Conditional sampling, generation cost and possibly update weighting | DAPO; dynamic sampling as adopted in MiniMax-M1 |
| Penalize excessive length | The reward being optimized | DAPO and MiniMax-M1 length-control recipes |
| Limit token or response updates | Which sampled contributions remain active | Token clipping versus Qwen GSPO |
| Clip a coefficient or soften a surrogate | The derivative, even when forward values look similar | MiniMax CISPO and Qwen SAPO |
| Fit a regularized improvement target | The reward pushes the policy away, and a squared penalty on the log ratio pulls it back | The squared loss of Kimi k1.5 and K2; the per-token version of K2.5 |
| Make the reward depend on an effort level | The prompt names a level, and each level sets its own tradeoff between correctness and length | L1's target length and e1's relative length |

If the optimizer is unchanged, an improvement may also come from the data curriculum, teacher, or verifier. Chapters 17–21 examine these sources.

## 16.10 Summary

This chapter discussed what length, normalization, importance ratios, and clipping each change when a policy is updated from long responses. The contents are summarized as follows.

- Section 16.1 divided one update into three decisions: how much each token counts, which data to keep, and how far to push once the policy has moved away from the old one. Sections 16.2 through 16.6 took them up in order.
- Sections 16.2 and 16.3 discussed the weights. Under response averaging, each token in a long response receives a smaller coefficient. When the denominator varies with the samples, the direction of the expected update may also change. Subtracting the group mean and dividing by the group standard deviation are two independent choices and should be analyzed separately.
- Section 16.4 used DAPO to discuss the data. Dynamic sampling raises the proportion of informative groups, but the discarded responses have also incurred generation cost. A length penalty changes the reward itself and therefore the objective being optimized.
- Section 16.5 introduced GSPO. All tokens of a response share one ratio and hence one clipping decision. This ratio is a geometric mean and generally cannot replace the exact importance weight.
- Section 16.6 compared the gradients beyond the clipping boundary. The coefficient drops to zero at once under PPO clipping, stays at the upper bound in CISPO, and decreases smoothly in SAPO. To judge the effect of clipping, we must therefore look at the derivative; seeing a clipping operation in the formula is not enough.
- Section 16.7 took another approach. It first wrote down the KL-regularized optimal policy and then fitted the policy to it with a squared error. At the current policy, the direction is the same as that of the group-centered update. Away from this point, the coefficient falls linearly with the log ratio until it changes sign and pulls the policy back. Kimi K2.5 moves the constraint to each token: once the ratio leaves the interval, the reward term stops updating whatever the sign of the advantage, and only the pull of the squared term remains.
- Section 16.8 turned length into adjustable reasoning effort. At an equal budget, a common price for all problems is never worse than a common length. When RL trains one model to think more or less on request, the prompt must state the level and the reward must vary with it. In agent tasks, turns must be charged for as well; otherwise the model trades shorter thinking for more turns.
- Section 16.9 organized the three decisions into a checklist for reading new training recipes, and listed in one table what each choice of this chapter changes.

Most methods of this chapter modify the clipping of Chapter 13 and the group-relative coefficients of Chapter 15. They take the correctness reward as given and concern a single update. How a program can verify a response and supply the reward is the subject of Chapter 17. What happens when many updates follow one another is left to Chapter 18.

## 16.11 Questions and answers

**Q: Which algorithm is mathematically best?**

The target of the comparison must be stated first. The methods make different tradeoffs among bias, variance, sample reuse, generation cost, and behavioral constraints. An exact gradient can have high variance, and a biased surrogate can be more useful within a finite budget. Once the target is fixed, compare them in controlled experiments.

**Q: Does increasing response length demonstrate improved reasoning?**

Length alone is not enough. Also examine task correctness, equal-budget performance, unsuccessful-response length, redundant patterns, and generalization. As this chapter has shown, optimization weights by themselves can change length.

**Q: Does a larger clipping fraction always mean worse training?**

Not necessarily. A clipping fraction depends on granularity, advantage sign, and averaging. One clipped response contains several tokens and cannot be directly compared with one clipped token. Reward, gradient behavior, and generation cost must also be examined.

**Q: K2.5 clips without looking at the sign of the advantage. Does this discard useful gradients?**

It discards some. When the advantage is negative and the probability has already risen, pushing it back down is right. PPO keeps this gradient, while K2.5 keeps only the pull of the squared term. In exchange, a token that has drifted far away can no longer dominate the update through a large ratio. The staler the data, and the larger the mismatch between training and sampling probabilities, the more worthwhile this exchange becomes.

**Q: Should all proposed changes be combined?**

A combination may help, but it can also counteract the original mechanism. Removing group standardization, changing to global token averaging, and introducing sequence ratios each change the weights; changing them together makes their separate effects hard to identify. Begin with a specified baseline and isolate changes through ablations.

**Q: To get shorter responses, why not simply lower the generation limit?**

That only truncates; it does not teach the model to choose. The policy is unchanged and thinks at its old pace, so it may reach the limit before writing any answer. Only when training itself constrains length does the model have a chance to learn what to do first within a limited length. For several adjustable levels, the prompt must also state the level.

## 16.12 Exercises and solutions

### Exercise 16.1: Local and global averaging

Two responses contain $`2`$ and $`6`$ tokens. Every token in the first has scalar gradient $`1`$, and every token in the second has gradient $`3`$. Calculate response averaging and global token averaging.

**Solution.** Response averaging gives $`(1+3)/2=2`$. Token averaging gives $`(2\times1+6\times3)/8=2.5`$. The second response is longer and therefore weighs more under token averaging.

### Exercise 16.2: The direction of negative-advantage clipping

Let $`A=-2`$ and the clipping interval be $`[0.8,1.2]`$. Evaluate the clipped objective for $`\rho=0.6`$ and $`\rho=1.4`$, and determine whether the local derivative vanishes.

**Solution.** For $`0.6`$, the objective is $`\min(-1.2,-1.6)=-1.6`$ and is locally flat. For $`1.4`$, it is $`\min(-2.8,-2.4)=-2.8`$ and has a nonzero derivative. Negative-advantage clipping stops the direct push only when probability has already been reduced sufficiently.

### Exercise 16.3: A geometric mean and an exact ratio

A response has $`T=100`$, and every token ratio is $`1.01`$. Calculate $`w`$ and $`q`$.

**Solution.** $`w=1.01^{100}\approx2.7048`$, whereas $`q=1.01`$. Their scales are very different, so the geometric mean cannot replace the exact likelihood ratio in (16.14).

### Exercise 16.4: Removing the stopped gradient in CISPO

What additional term appears if the stop-gradient operation on the ratio weight in (16.15) is removed?

**Solution.** In an unclipped region,

```math
\nabla(\rho A\log\pi)
=A\rho\nabla\log\pi+A\log\pi\nabla\rho.
```

The second term is additional. The update rules can differ even though the forward values are equal.

### Exercise 16.5: An extreme case for dynamic sampling

Suppose every prompt currently has success probability $`1`$. What happens if the sampling loop in (16.6) has no budget limit? Can a numerical stabilizer fix it?

**Solution.** No group contains both correct and incorrect responses, so the buffer never fills. A stabilizer prevents division by zero but cannot create a qualifying group. A finite sampling budget is needed; once it is exhausted, the training objective determines whether to stop, change the task distribution, or introduce a meaningful quality dimension.

### Exercise 16.6: How a price sets the effort

In the setting of Section 16.8.1, take $`p=0.5`$ and $`\ell=4`$. What are the optimal number of passes and the success rate for $`c=0.02`$ and for $`c=0.05`$?

**Solution.** Successive passes add $`0.5,0.25,0.125,0.0625,\ldots`$. At $`c=0.02`$ each pass costs $`0.08`$, so the first three are worthwhile and success is $`0.875`$. At $`c=0.05`$ the cost is $`0.2`$, only the first two are worthwhile, and success is $`0.75`$.

### Exercise 16.7: Subtraction and multiplication

Four responses in a group have lengths $`8,12,20,24`$ and are, in order, right, wrong, right, and wrong. Compute the rewards and centered coefficients for $`R-0.01T`$, and for a reward of 1 given only to right responses of length at most 16. How do the two rewards treat the third response?

**Solution.** Subtraction gives rewards $`(0.92,-0.12,0.80,-0.24)`$ with mean $`0.34`$ and coefficients $`(0.58,-0.46,0.46,-0.58)`$. The limit gives rewards $`(1,0,0,0)`$ and coefficients $`(0.75,-0.25,-0.25,-0.25)`$. The third response is right but long. The first reward still encourages it, less strongly; the second treats it like a wrong response. A limit that is too tight therefore suppresses correct long reasoning, which is a reason to let the limit vary with the problem.

### Exercise 16.8: Where does the update stop?

Consider only a response's own term, with $`A=0.5`$. (i) Under (16.20) with $`\beta=1`$, at what probability ratio of the whole response does the update stop? (ii) Under (16.22) with the interval $`[0.8,1.2]`$ and $`\tau_{\mathrm{reg}}=0.1`$, where does the ratio of each token settle? (iii) For a response of $`100`$ tokens, what log ratio of the whole response does each method allow?

**Solution.** (i) The coefficient $`0.5-d`$ vanishes at $`d=0.5`$, where the ratio is $`e^{0.5}\approx1.649`$. (ii) Just below $`\rho=1.2`$ the coefficient is about $`0.6-0.2\log1.2\approx0.5635`$, still positive; just above it only $`-0.2\log1.2\approx-0.0365`$ remains. The coefficient changes from positive to negative there, so each token settles near $`1.2`$. (iii) The first method allows $`0.5`$, only $`0.005`$ per token on average. The second allows up to about $`100\log1.2\approx18.23`$. Limiting the drift of every token is not the same as limiting the drift of the whole response; the two methods control different things.

## References

1. Liu et al. *Understanding R1-Zero-Like Training: A Critical Perspective*. COLM 2025, Sections 3.1–3.2 and Appendix A. Normalization analysis and Dr. GRPO. [Published paper](https://proceedings.colm.cc/paper_files/paper/2025/hash/ecd8143eeaf83e6dc87ffcb683b0f81b-Abstract-Conference.html).
2. Yu et al. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. NeurIPS 2025, Section 3. Asymmetric clipping, dynamic sampling, token aggregation, and overlength handling. [Published paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4277440d50f1f15d2cb4c14f7e0c0d2-Abstract-Conference.html); [versioned technical text](https://arxiv.org/html/2503.14476v2).
3. Zheng et al. *Group Sequence Policy Optimization*. arXiv:2507.18071v2, 2025, Section 4, Equations (5)–(17), and the clipping ranges in Section 5.1. GSPO and GSPO-token. [Versioned paper](https://arxiv.org/html/2507.18071v2).
4. MiniMax. *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*. arXiv:2506.13585v1, 2025, Section 3.1, Equations (4)–(7). CISPO's stopped-gradient weights and the reported training recipe. [Versioned paper](https://arxiv.org/html/2506.13585v1).
5. Gao et al. *Soft Adaptive Policy Optimization*. arXiv:2511.20347v2, 2025, Sections 3–4 and 5.2. Objective, gradient, and Qwen3-VL training. [Versioned paper](https://arxiv.org/html/2511.20347v2).
6. Qwen Team. *GSPO: Towards Scalable Reinforcement Learning for Language Models*. 27 July 2025. Use of GSPO in later Qwen3 Instruct, Coder and Thinking releases. [Official engineering article](https://qwenlm.github.io/blog/gspo/).
7. MiniMax. *Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4*. 4 December 2026, “RL and MOPD” / “Expert RL”. Use of CISPO in M4 specialist training, and the joint penalty on thinking length and turns. [Official engineering article](https://www.minimax.io/blog/forge-v2).
8. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.1. Centered rewards and separately specified stability corrections. [Official technical report](https://arxiv.org/html/2512.02556v1).
9. Kimi Team. *Kimi k1.5: Scaling Reinforcement Learning with LLMs*. arXiv:2501.12599v1, 2025, Section 2.3.2, Equations (2)–(3). Changing-reference mirror descent, log-ratio regression, and approximation of the log normalizer. [Official technical report](https://arxiv.org/html/2501.12599v1).
10. Kimi Team. *Kimi K2: Open Agentic Intelligence*. arXiv:2507.20534v1, 2025, Section 3.2.3. Reward-centered squared-error objective inherited from K1.5. [Official technical report](https://arxiv.org/html/2507.20534v1).
11. Kimi Team. *Kimi K3: Open Frontier Intelligence*. arXiv:2607.24653v2, 2026, Sections 4.1.2–4.1.3. Attributes its policy optimization to K2.5, with per-token regularization for stale partial rollouts; per-problem token budgets (cumulative output for agent tasks), and specialists by domain and effort level with their consolidation. [Official technical report](https://arxiv.org/html/2607.24653v2).
12. Kleinman et al. *e1: Learning Adaptive Control of Reasoning Effort*. arXiv:2510.27042v2, 12 November 2025, Section 3 with Equation (4), and Sections 5.1 and 5.6. Relative length limits, token savings, and comparison with a per-token length penalty. [Versioned paper](https://arxiv.org/html/2510.27042v2).
13. Aggarwal, P., and Welleck, S. *L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning*. arXiv:2503.04697v2, 3 October 2025, Sections 3–5 and Appendices A.1 and A.7. Target-length rewards, length error, comparison with S1, and ablation of the reward form. [Versioned paper](https://arxiv.org/html/2503.04697v2).
14. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1, 2025, Sections 4.3 and 4.7. Thinking-mode fusion and thinking budgets. [Official technical report](https://arxiv.org/html/2505.09388v1).
15. OpenAI. *gpt-oss-120b & gpt-oss-20b Model Card*. arXiv:2508.10925v1, 8 August 2025, Section 2.5.2. Training for three effort levels. [Model card](https://arxiv.org/html/2508.10925v1).
16. DeepSeek-AI. *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. arXiv:2606.19348v1, 2026, Section 5.1.1 and Tables 2–3. RL configurations for each reasoning mode. [Official technical report](https://arxiv.org/html/2606.19348v1).
17. Kimi Team. *Kimi K2.5: Visual Agentic Intelligence*. arXiv:2602.02276v2, 2026, Section 4.4.2, Equation (1) and the text after it. Per-token clipping, the squared log-ratio penalty, and their differences from K1.5 and PPO. [Official technical report](https://arxiv.org/html/2602.02276v2).

The grid examples, random-denominator counterexample, finite-group scaling calculation, and filtering identities in this chapter are teaching constructions.

---

[Previous: From REINFORCE to RLOO and GRPO](15-reinforce-rloo-grpo.md) · [Contents](../README.md) · [Next: Verifiable Rewards, Process Supervision, and Search](17-verifiable-rewards-and-search.md)
