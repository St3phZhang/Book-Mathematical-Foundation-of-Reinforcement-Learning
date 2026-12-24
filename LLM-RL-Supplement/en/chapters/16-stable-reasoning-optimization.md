# Chapter 16: Objectives and Stability for Long Responses

> Chapters 13 and 15 introduced clipped policy updates and group-relative coefficients. Updating a policy once from a response involves three decisions: how much each token counts, which data to keep, and how far to push once the policy has moved away from the old one. This chapter follows these three decisions to see what length, normalization, importance ratios, and clipping each change.

## 16.1 Motivating question: Why study a denominator in a formula?

Suppose that a GRPO implementation is running and its training reward is increasing. At the same time, responses become longer, especially unsuccessful responses. Several explanations are possible: the task may require more computation, the initial policy may be changing its behavior, the reward may favor length, or the optimization weights may favor particular tokens. A length curve alone does not distinguish these explanations.

The last explanation can be checked directly in the formula. The GRPO objective in Chapter 15 averages token terms within each response before averaging across responses. This ordinary-looking average gives a smaller coefficient to each token in a longer response. Following the question further, updating a policy once from a response involves three decisions:

- **How much does each token count?** Section 16.2 compares three averages, and Section 16.3 asks whether to divide by the group standard deviation.
- **Which data are kept?** Section 16.4 uses DAPO to discuss the selection of informative groups and length control.
- **How far may we push after leaving the old policy?** Section 16.5 moves the ratio from the token to the whole response, and Section 16.6 changes the gradient beyond the clipping boundary.

Section 16.7 takes a different approach and fits a KL-regularized improvement target directly. All of these concern a single update. Chapter 18 follows many updates in succession and asks why training can stall.

The table below lists what each choice changes and serves as a map of the chapter. The first two rows correspond to Sections 16.3 and 16.2, the third and fourth to Section 16.4, and the last three to Sections 16.5, 16.6, and 16.7 in order.

| Decision | What changes mathematically | Concrete examples in this chapter |
|---|---|---|
| Center or standardize rewards | Finite-group dependence and relative prompt scales | Original GRPO versus centered-reward objectives |
| Average by response, fixed budget, or token count | Relative token/response weights and sometimes the expected update direction | Equations (16.1)–(16.4) |
| Retain only informative groups | Conditional sampling, generation cost and possibly update weighting | DAPO; dynamic sampling as adopted in MiniMax-M1 |
| Penalize excessive length | The reward being optimized | DAPO and MiniMax-M1 length-control recipes |
| Limit token or response updates | Which sampled contributions remain active | Token clipping versus Qwen GSPO |
| Clip a coefficient or soften a surrogate | The derivative, even when forward values look similar | MiniMax CISPO and Qwen SAPO |
| Fit a regularized improvement target | The residual between reward and a response log-ratio | Kimi k1.5 and K2's mirror-descent surrogate |

Unless stated otherwise, advantages have already been calculated and their gradients are stopped, and data are sampled from a frozen $`\pi_{\mathrm{old}}`$. To keep the derivations focused, the main formulas omit reference-policy KL. Original GRPO includes this term; the DAPO and MiniMax-M1 CISPO recipes do not [2, 4]. Whether to restore it depends on how reliable the reward is, which behavior must be retained, and the complete data mixture. If restored, it needs its own coefficient, sampling convention, and aggregation rule.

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

Under response averaging, each token in the longer failed response has half the negative coefficient of a token in the shorter failed response. The longer successful response also has a smaller positive coefficient per token. This offers one possible explanation for the observation in Section 16.1: the longer a failed response is, the more lightly each of its tokens is pushed down.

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

The previous section held the coefficients fixed and compared only the averages. The coefficients themselves also set the weights: Chapter 15 subtracts the group mean and then divides by the group standard deviation, and these are separate decisions. DeepSeek-V3.2 centers rewards without the standard-deviation divisor, while retaining a response average [8]. Dr. GRPO removes both that divisor and the length average within each response [1]. To isolate the two choices, consider the following constant-scale surrogate:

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

Removing two normalizations makes the weighting easier to inspect, but a finite-group factor remains. Under independent on-policy sampling, fixed reward, group size $`K>1`$ and fixed $`C`$, equation (15.12) implies that the unclipped gradient of (16.4) is proportional to the expected-return gradient, with factor $`(K-1)/(KC)`$. For clipped updates on old-policy data, this result no longer holds exactly.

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

Suppose a sampled token has old probability $`0.01`$ and positive advantage $`1`$. With $`\epsilon_h=0.2`$, its own term stops directly encouraging an increase after the new probability exceeds $`0.012`$. With $`\epsilon_h=0.4`$, the corresponding value is $`0.014`$.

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

When the sampling budget is finite, we must also say how it is counted. Suppose we permit at most $`M`$ independent, identically distributed group proposals, with acceptance probability $`p_E=P(E)`$. A cap on proposal count alone preserves the conditional distribution of each retained group. It changes the number retained and gives an empty buffer with probability $`(1-p_E)^M`$. Averaging over the actual number of retained groups gives the following expected gradient supplied to the optimizer, counting a skipped empty-buffer iteration as zero:

```math
\bigl[1-(1-p_E)^M\bigr]\mathbb E[g\mid E].
```

This cap introduces only a common factor. Under a token or wall-clock budget, completion can depend on response length; if the policy changes during collection, the proposal distribution is no longer fixed. Those two cases need a separate analysis. Reporting the retention rate, empty-buffer frequency, and cost of discarded samples makes the effect of selection visible.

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

A response reaching the hard limit may not yet contain its final answer. Labeling it as an ordinary error, masking it entirely, and adding a soft length penalty have different effects. The DAPO paper studies overlength filtering and the soft penalty separately.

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

The paper's basic formula uses symmetric clipping; experimental configurations can use asymmetric bounds. Since the ratio's scale has changed, clipping hyperparameters chosen for token ratios do not transfer automatically.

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
=\mathbb E_{y\sim\pi_{\mathrm{old}}}[w(y)f(y)]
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

The first approach limits only the weight and lets the token continue to contribute. MiniMax-M1 introduced CISPO for this purpose, and the later M4 expert RL training retains it [4, 7]. CISPO clips a token ratio and uses the clipped value as a stopped-gradient weight:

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

We can now compare the methods side by side, as shown in Figure 16.1.

![Figure 16.1: Score-gradient coefficients of several methods as the probability ratio varies, for advantage 1 and upper clipping bound 1.2](../../examples/figures/update-coefficients-en.svg)

**Figure 16.1** The coefficient of the score gradient as a function of the probability ratio $`\rho`$, for $`A=1`$ and upper bound $`1.2`$. At $`\rho=1.3`$, the unclipped coefficient is $`1.3`$, PPO clipping gives $`0`$, CISPO gives $`1.2`$, and SAPO ($`\tau=4`$) gives approximately $`0.9251`$.

Beyond the upper bound, the PPO coefficient drops to zero at once, CISPO stays at the bound, and SAPO decreases smoothly, lying between the two at $`\rho=1.3`$. Just past $`\rho=1`$, the SAPO curve first rises slightly before falling; this is the effect of the factor $`\rho`$ in the coefficient.

SAPO still uses group standardization and response-length averaging, so the weighting questions of Sections 16.2 and 16.3 remain. Smoothness changes only how the gradient decays; it does not guarantee unbiasedness for the original expected reward. The paper also gives an approximate connection to a sequence-level GSPO-like formulation, assuming ratios near $`1`$ and low within-response dispersion of log ratios; long responses need not satisfy these conditions.

## 16.7 Another approach: Fitting a KL-regularized improvement step

The preceding sections all start from a ratio multiplied by an advantage, and modify the weights, the data, or the derivative beyond the boundary. We can also ask first: if the response distribution could be chosen freely, where should this step end? Chapter 12 has already given the KL-regularized optimum. Once the target is known, the policy can be fitted to it directly.

Kimi k1.5's online mirror-descent variant and K2's inherited objective are obtained in this way [9, 10]. At each round, freeze the current policy $`\mu`$ as both sampling policy and local reference. Hold sampled responses and rewards fixed during optimization, then refresh the reference for the next round. This reference has a different role from a permanent SFT anchor.

For a fixed prompt, maximizing $`\mathbb E_\pi R-\beta D_{\mathrm{KL}}(\pi\Vert \mu)`$ over response distributions gives

```math
\beta\log\frac{\pi^*(y\mid x)}{\mu(y\mid x)}
=R(x,y)-\beta\log Z(x),\qquad
Z(x)=\mathbb E_{y\sim\mu}\exp(R(x,y)/\beta).
```

The practical update fits this relationship on $`K`$ sampled responses using the squared-error loss

```math
L(\theta)=\frac1K\sum_i
\left[\beta\log\frac{\pi_\theta(y_i\mid x)}{\mu(y_i\mid x)}
-(R_i-\bar R)\right]^2,
\qquad \bar R=\frac1K\sum_i R_i.
```

The ratio uses the probability of the entire response, including its reasoning tokens. Neither its denominator nor the centered rewards receive gradients.

The loss replaces $`\beta\log Z`$ by the group mean $`\bar R`$. K1.5 discusses a sampled log-mean-exp estimate of $`\beta\log Z`$ and the practical substitution by $`\bar R`$; K2 uses the latter [9, 10]. The substitution rests on a limit: $`\beta\log Z`$ approaches $`\mathbb E_\mu R`$ as $`\beta\to\infty`$ under suitable moment conditions. They generally differ at finite $`\beta`$. For two equally likely responses with rewards $`(1,0)`$ and $`\beta=1`$, $`\log Z\approx0.620`$, while the mean is $`0.5`$.

At $`\pi_\theta=\mu`$, the descent direction is proportional to $`\sum_i(R_i-\bar R)\nabla\log\pi_\theta(y_i\mid x)`$, the same direction as the group-centered update of Chapter 15. Away from this point, the update depends on the regression residual and the squared log-ratio term, which differs from PPO/GRPO clipping.

The method needs no learned value baseline, but supplies only response-level credit here. It fits approximate targets and does not solve the original KL problem exactly; reward error, finite-group centering, and stale samples all affect the result. Kimi K3 follows the optimization method of the later K2.5 [11], so the equations above describe only k1.5 and K2.

## 16.8 How to read a new recipe

For a new training recipe, write it down in terms of the three decisions of this chapter before looking at benchmark results:

- **Weights**: how the reward is built, which baseline is subtracted, whether it is divided by a standard deviation, and over which domain it is averaged.
- **Data**: which distribution generated the samples, which groups or responses are filtered out, and how length enters the reward.
- **Update**: whether the ratio is computed per token or per response, which quantities have stopped gradients, what the derivative is beyond the boundary, and whether a reference KL or an entropy term is included.

Then compare the result with a specified baseline, item by item, to see exactly what has changed.

If the optimizer is unchanged, an improvement may also come from the data curriculum, teacher, or verifier. Chapters 17–21 examine these sources.

## 16.9 Questions and answers

**Q: Which algorithm is mathematically best?**

The target of the comparison must be stated first. The methods make different tradeoffs among bias, variance, sample reuse, generation cost, and behavioral constraints. An exact gradient can have high variance, and a biased surrogate can be more useful within a finite budget. Once the target is fixed, compare them in controlled experiments.

**Q: Does increasing response length demonstrate improved reasoning?**

Length alone is not enough. Also examine task correctness, equal-budget performance, unsuccessful-response length, redundant patterns, and generalization. As this chapter has shown, optimization weights by themselves can change length.

**Q: Does a larger clipping fraction always mean worse training?**

Not necessarily. A clipping fraction depends on granularity, advantage sign, and averaging. One clipped response contains several tokens and cannot be directly compared with one clipped token. Reward, gradient behavior, and generation cost must also be examined.

**Q: Should all proposed changes be combined?**

A combination may help, but it can also counteract the original mechanism. Removing group standardization, changing to global token averaging, and introducing sequence ratios each change the weights; changing them together makes their separate effects hard to identify. Begin with a specified baseline and isolate changes through ablations.

## 16.10 Exercises and solutions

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

## References

1. Liu et al. *Understanding R1-Zero-Like Training: A Critical Perspective*. COLM 2025, Sections 3.1–3.2 and Appendix A. Normalization analysis and Dr. GRPO. [Published paper](https://proceedings.colm.cc/paper_files/paper/2025/hash/ecd8143eeaf83e6dc87ffcb683b0f81b-Abstract-Conference.html).
2. Yu et al. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. NeurIPS 2025, Section 3. Asymmetric clipping, dynamic sampling, token aggregation, and overlength handling. [Published paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4277440d50f1f15d2cb4c14f7e0c0d2-Abstract-Conference.html); [versioned technical text](https://arxiv.org/html/2503.14476v2).
3. Zheng et al. *Group Sequence Policy Optimization*. arXiv:2507.18071v2, 2025, Section 4, Equations (6)–(18). GSPO and GSPO-token. [Versioned paper](https://arxiv.org/html/2507.18071v2).
4. MiniMax. *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*. arXiv:2506.13585v1, 2025, Section 3.1, Equations (4)–(7). CISPO's stopped-gradient weights and the reported training recipe. [Versioned paper](https://arxiv.org/html/2506.13585v1).
5. Gao et al. *Soft Adaptive Policy Optimization*. arXiv:2511.20347v2, 2025, Sections 3–4 and 5.2. Objective, gradient, and Qwen3-VL training. [Versioned paper](https://arxiv.org/html/2511.20347v2).
6. Qwen Team. *GSPO: Towards Scalable Reinforcement Learning for Language Models*. 27 July 2025. Use of GSPO in later Qwen3 Instruct, Coder and Thinking releases. [Official engineering article](https://qwenlm.github.io/blog/gspo/).
7. MiniMax. *Forge V2*. 4 December 2026, “RL and MOPD” / “Expert RL”. Use of CISPO in M4 specialist training. [Official engineering article](https://www.minimax.io/blog/forge-v2).
8. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.1. Centered rewards and separately specified stability corrections. [Official technical report](https://arxiv.org/html/2512.02556v1).
9. Kimi Team. *Kimi k1.5: Scaling Reinforcement Learning with LLMs*. arXiv:2501.12599v1, 2025, Section 2.3.2, Equations (2)–(3). Changing-reference mirror descent, log-ratio regression, and approximation of the log normalizer. [Official technical report](https://arxiv.org/html/2501.12599v1).
10. Kimi Team. *Kimi K2: Open Agentic Intelligence*. arXiv:2507.20534v1, 2025, Section 3.2.3. Reward-centered squared-error objective inherited from K1.5. [Official technical report](https://arxiv.org/html/2507.20534v1).
11. Kimi Team. *Kimi K3: Open Frontier Intelligence*. arXiv:2607.24653v2, 2026, Section 4.1.2. Attributes its policy optimization to K2.5, with per-token regularization for stale partial rollouts. [Official technical report](https://arxiv.org/html/2607.24653v2).

The grid examples, random-denominator counterexample, finite-group scaling calculation, and filtering identities in this chapter are pedagogical derivations. Empirical claims in the source papers remain specific to their model, data, and compute settings.

---

[Previous: From REINFORCE to RLOO and GRPO](15-reinforce-rloo-grpo.md) · [Contents](../README.md) · [Next: Verifiable Rewards, Process Supervision, and Search](17-verifiable-rewards-and-search.md)
