# Chapter 16: Objectives and Stability for Long Responses

> Chapters 13 and 15 introduced clipped policy updates and group-relative coefficients. Updating a policy once from a response involves three decisions: how much each token counts, which data to keep, and how far to push once the policy has moved away from the old one. This chapter follows these three decisions to see what length, normalization, importance ratios, and clipping each change. It then follows many updates in succession to ask why the entropy of a policy falls and how training can keep exploring.

## 16.1 Motivating question: Why study a denominator in a formula?

Suppose that a GRPO implementation is running and its training reward is increasing. At the same time, responses become longer, especially unsuccessful responses. Several explanations are possible: the task may require more computation, the initial policy may be changing its behavior, the reward may favor length, or the optimization weights may favor particular tokens. A length curve alone does not distinguish these explanations.

The last explanation can be checked directly in the formula. The GRPO objective in Chapter 15 averages token terms within each response before averaging across responses. This ordinary-looking average gives a smaller coefficient to each token in a longer response. Following the question further, updating a policy once from a response involves three decisions:

- **How much does each token count?** Section 16.2 compares three averages, and Section 16.3 asks whether to divide by the group standard deviation.
- **Which data are kept?** Section 16.4 uses DAPO to discuss the selection of informative groups and length control.
- **How far may we push after leaving the old policy?** Section 16.5 moves the ratio from the token to the whole response, and Section 16.6 changes the gradient beyond the clipping boundary.

Section 16.7 takes a different approach and fits a KL-regularized improvement target directly. All of these concern a single update. Section 16.8 then follows many updates in succession and asks why training can stall.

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

The DAPO objective in Section 16.4 uses (16.3), with the denominator $`\sum_iT_i`$ counted within a single prompt group. A framework may instead count all tokens in a training batch. When groups have different total lengths, these conventions give different results. We use the single-group form below and leave distributed aggregation to Chapter 19.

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

## 16.8 Why does the entropy of a policy keep falling?

The preceding sections examined a single update. Now look at many updates in succession. Long runs often leave the following record: the training reward rises quickly and then stalls, and repeated samples for the same prompt look more and more alike. How are these two observations related?

Entropy measures how alike the responses are. When probability is concentrated on a few responses, entropy is small. We first calculate how one update changes entropy, and then ask why learning stops once entropy is low. After comparing this with what is observed in real training, we compare several ways to keep a policy exploring.

### 16.8.1 How does one update change entropy?

Treat a whole response as a single action. Fix a prompt and let a softmax assign probabilities to a finite set of candidate responses, $`\pi_j=e^{z_j}/\sum_ke^{z_k}`$. The entropy is

```math
H(\pi)=-\sum_j\pi_j\log\pi_j.
```

Differentiate with respect to a logit. Since $`\partial\pi_i/\partial z_j=\pi_i(\mathbf1\{i=j\}-\pi_j)`$, these derivatives sum to zero over $`i`$, and therefore

```math
\frac{\partial H}{\partial z_j}
=-\sum_i(\log\pi_i+1)\frac{\partial\pi_i}{\partial z_j}
=-\pi_j\bigl(\log\pi_j+H(\pi)\bigr).
\qquad\text{(16.19)}
```

Suppose that an update moves the logits from $`z`$ to $`z+\eta u`$ with small $`\eta`$. Because $`-H(\pi)`$ is exactly the mean of $`\log\pi_j`$, the inner product of (16.19) with $`u`$ is a covariance:

```math
\begin{aligned}
H(\pi_{\mathrm{new}})-H(\pi)
&=-\eta\sum_j\pi_ju_j\bigl(\log\pi_j+H(\pi)\bigr)+O(\eta^2)\\
&=-\eta\,\mathrm{Cov}_{j\sim\pi}(\log\pi_j,u_j)+O(\eta^2).
\end{aligned}
\qquad\text{(16.20)}
```

Cui et al. use this relation to analyze entropy in language-model training [12]. The derivation uses only the softmax and a small step, so the update direction is arbitrary. Entropy falls when logit increments are positively correlated with log probabilities, and rises when the correlation is negative. The same holds if $`j`$ indexes the next token at a given prefix.

Now substitute the reward gradient. Suppose that each response has its own independent logit. By (15.5), $`u_j=\pi_jA_j`$ with $`A_j=R_j-J`$, so

```math
H(\pi_{\mathrm{new}})-H(\pi)
\approx-\eta\sum_j\pi_j^2A_j\bigl(\log\pi_j+H(\pi)\bigr).
\qquad\text{(16.21)}
```

Two signs determine the contribution of each response: whether the advantage $`A_j`$ is positive, and whether the probability $`\pi_j`$ exceeds $`e^{-H(\pi)}`$. A common response with a positive advantage lowers entropy, and so does a rare response with a negative advantage. Conversely, rewarding a rare correct response or pushing down a common incorrect one raises entropy.

Why is a decrease more typical in training? First, after pretraining and SFT, the responses a model is confident about also tend to be correct more often, so log probability and advantage start out positively correlated. When Cui et al. trained Qwen2.5-7B with GRPO, the covariance they measured stayed positive throughout [12]. Second, even when they do not, the reward gradient keeps raising the correct responses. Once these become the common ones, the correlation turns from negative to positive. The next example works through both cases, using the same rewards from two starting points.

### Example 16.1: The same rewards can lower or raise entropy

The three responses **R D STOP**, **D R STOP**, and **R STOP** have rewards $`(1,1,0)`$, and each has its own logit. Start 1 uses the probabilities of Chapter 15; in Start 2 the failed response is the most common. Take one exact-gradient step with $`\eta=1`$.

| Quantity | Start 1 | Start 2 |
|---|---:|---:|
| Initial probabilities | $`(0.5,0.25,0.25)`$ | $`(0.25,0.25,0.5)`$ |
| Expected reward $`J`$ | $`0.75`$ | $`0.5`$ |
| Initial entropy | $`1.0397`$ | $`1.0397`$ |
| Update direction $`u`$ | $`(0.125,0.0625,-0.1875)`$ | $`(0.125,0.125,-0.25)`$ |
| Change given by (16.21) | $`-0.0325`$ | $`+0.0650`$ |
| Updated probabilities | $`(0.5448,0.2559,0.1993)`$ | $`(0.2963,0.2963,0.4073)`$ |
| Updated entropy | $`1.0011`$ | $`1.0867`$ |
| Actual change in entropy | $`-0.0386`$ | $`+0.0470`$ |

For a hand calculation, note that both starts have entropy $`\frac32\log2`$, and that $`\log\pi_j+H`$ takes only the values $`\pm\frac12\log2`$. For Start 1, for instance,

```math
-\tfrac12\log2\,(0.5\times0.125-0.25\times0.0625+0.25\times0.1875)
\approx-0.0325.
```

The first-order value differs from the actual change because $`\eta=1`$ is not small, but the direction is right. Continuing the updates gives:

| Updates | Start 1 $`J`$ | Start 1 $`H`$ | Start 2 $`J`$ | Start 2 $`H`$ |
|---:|---:|---:|---:|---:|
| $`0`$ | $`0.750`$ | $`1.040`$ | $`0.500`$ | $`1.040`$ |
| $`2`$ | $`0.838`$ | $`0.960`$ | $`0.676`$ | $`1.098`$ |
| $`10`$ | $`0.942`$ | $`0.745`$ | $`0.918`$ | $`0.920`$ |
| $`100`$ | $`0.994`$ | $`0.398`$ | $`0.993`$ | $`0.730`$ |

From Start 2, entropy first rises and then falls; it turns after the failed response has ceased to be the most common one. Both reward columns improve quickly at first and slowly later.

Start 1 shows something else. The two successful responses have equal rewards, yet at update $`100`$ the probabilities are about $`(0.876,0.118,0.006)`$, and **D R STOP** has fallen below its initial $`0.25`$. The factor $`\pi_j`$ in $`u_j`$ is responsible: the response that was already more common receives a larger push each time. Under the exact improvement step of Section 16.7, the logit increment is $`R_j/\beta`$, and the two successful responses would keep their ratio of $`2:1`$. Diversity is therefore lost for two reasons. Part of the loss is what the reward asks for, since the failed response should disappear. The rest comes from the update rule's preference for responses that are already common.

### 16.8.2 Why does learning stop once entropy is low?

If every prompt converges to correct responses, a flat reward means that the tasks have been learned. The difficulty lies with prompts that have not been learned. At very low entropy, the responses in a group are nearly identical and so are their rewards, and group centering makes every coefficient zero. Take $`K=4`$ and compute the mixed-group probability from (17.12). It is $`0.0394`$ at success probability $`0.99`$, and also $`0.0394`$ at $`0.01`$. The first prompt has been learned; on the second, the policy makes the same mistake almost every time. Neither supplies a task gradient very often, so the training reward settles near the fraction of prompts already learned.

How could a success probability fall to $`0.01`$? For one prompt in isolation, updates along the exact gradient can only raise it, provided the step is not too large, as Start 2 shows. In a real model, however, prompts share parameters. Imagine a second, easier problem whose goal lies one cell to the right of the start, so that **R STOP** is correct. If the model has not yet learned to tell the two problems apart, updates on the easy one also raise **R STOP** in the original. Suppose that this moves the original probabilities from $`(0.1,0.1,0.8)`$ to $`(0.005,0.005,0.99)`$. Entropy drops from $`0.639`$ to $`0.063`$, and the mixed-group probability drops from $`0.5888`$ to $`0.0394`$, so only about one group in twenty-five offers a comparison. The dynamic sampling of Section 16.4.2 can continue until enough informative groups arrive, but the generation cost rises accordingly.

With shared parameters, the general first-order form of (16.20) is $`\eta\,\nabla_\theta H\cdot\nabla_\theta J`$, where $`J`$ covers all prompts in the batch. The entropy on one prompt can thus be moved by the others.

### 16.8.3 From responses to tokens: What is observed in training

Real responses cannot be enumerated, and training logs usually report entropy token by token. How are the two quantities related? Since $`\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(a_t\mid s_t)`$, taking the conditional expectation over the next token at each prefix gives the chain rule for entropy:

```math
\begin{aligned}
H\bigl(\pi_\theta(\cdot\mid x)\bigr)
&=\mathbb E_{y\sim\pi_\theta}\left[\sum_{t=1}^{T}
H\bigl(\pi_\theta(\cdot\mid s_t)\bigr)\right]\\
&=\sum_t\sum_sd_{\theta,t}(s\mid x)\,
H\bigl(\pi_\theta(\cdot\mid s)\bigr).
\end{aligned}
\qquad\text{(16.22)}
```

The weight $`d_{\theta,t}`$ is the one in (12.9), the probability of reaching prefix $`s`$ at step $`t`$. Check it with Start 1. At the root, R has probability $`0.75`$ and the conditional entropy is about $`0.5623`$. After prefix R, D and STOP have probabilities $`(2/3,1/3)`$ and conditional entropy about $`0.6365`$. All other positions are deterministic. Hence $`0.5623+0.75\times0.6365\approx1.0397`$, in agreement with the direct calculation.

Logs often divide by the number of tokens as well. The expected length here is $`2.75`$, and dividing total entropy by it gives about $`0.378`$ per token. Averaging within each response first and then over responses gives $`0.397`$ instead, which is the difference between token and response averaging in Section 16.2. Moreover, if every response contained a few extra, fully determined tokens, its response-level entropy would not change, but the average would fall. When comparing the entropy curves of two runs, read them together with length and the choice of denominator.

How does entropy behave in real training? Cui et al. trained $`11`$ base models from $`0.5`$B to $`32`$B parameters without entropy regularization and with the reference-KL coefficient set to zero. In runs of $`2400`$ steps, the first $`200`$ accounted on average for 73% of the entropy drop and 76% of the performance gain [12]. With two coefficients, they then fit validation performance to the mean entropy $`\overline H`$, which is averaged over the tokens of each response and then over prompts:

```math
R_{\mathrm{val}}\approx-a\exp(\overline H)+b,\qquad a>0.
\qquad\text{(16.23)}
```

The coefficients $`a,b`$ vary with the model and the training data. When entropy is used up, $`\overline H=0`$ and the curve gives performance $`b-a`$, with little left to gain from further training. The curve describes the path of training without intervention. Read causally, it would say that raising entropy lowers performance. Yet when the same paper raises entropy by restricting the updates of a few tokens (Section 16.8.4), performance improves, and the authors no longer observe a definite relation between entropy and performance.

An average also hides differences among tokens. In the mathematical reasoning of Qwen3-8B, Wang et al. found that more than half of the tokens had entropy below $`0.01`$, while the top 20% all lay above $`0.672`$. The words with the highest average entropy mostly linked one stretch of reasoning to the next, for example by marking a contrast, a further step, or an assumption. Updating only the 20% highest-entropy tokens in each batch, they obtained AIME 2024 scores $`5.21`$ and $`7.71`$ points above DAPO on all tokens for the 14B and 32B Qwen3 base models, and roughly equal results for 8B [13]. Their interpretation is that exploration happens mainly at a small number of forks, while low-entropy tokens mostly complete what has already been started.

The cost of exhausted entropy is easier to see after a change of task. Petrenko et al. trained Qwen3-8B on mathematics and then on the tool-use environment AppWorld. The model first trained with GRPO did clearly worse in the second stage than one whose entropy had been preserved, and the same held with the two tasks in the opposite order [15].

### 16.8.4 How can training keep exploring?

The derivation leaves three places to intervene: the objective, the rule that turns samples into an update, and the data supplied to training.

**Begin with the objective.** The most direct method pays a bonus for entropy. Over all response distributions, maximize

```math
J_\alpha(\pi)=\sum_y\pi(y)R_y+\alpha H(\pi),\qquad
\pi_\alpha^*(y)=\frac{e^{R_y/\alpha}}{Z_\alpha},\qquad
Z_\alpha=\sum_ye^{R_y/\alpha}.
\qquad\text{(16.24)}
```

The set of candidate responses is still finite. Why is the distribution on the right optimal? By the definition of $`\pi_\alpha^*`$, $`R_y=\alpha\log\pi_\alpha^*(y)+\alpha\log Z_\alpha`$. Substitution into the objective gives

```math
J_\alpha(\pi)=\alpha\log Z_\alpha
-\alpha D_{\mathrm{KL}}(\pi\Vert\pi_\alpha^*),
```

and KL is nonnegative, so the maximum is attained at $`\pi=\pi_\alpha^*`$. This is (12.7) with a uniform reference policy. In the update itself, (16.19) turns the logit gradient into $`\pi_j[A_j-\alpha(\log\pi_j+H(\pi))]`$. The bonus acts as a deduction from the advantage that grows with how common the response is; rare responses receive a compensation instead. REPO modifies the advantage of each token in this form and adjusts the coefficient automatically by comparing the current entropy with its initial value [15].

### Example 16.2: The entropy coefficient sets where training ends

Keep the rewards $`(1,1,0)`$ and substitute three values of $`\alpha`$ into (16.24):

| $`\alpha`$ | Optimal policy $`\pi_\alpha^*`$ | Success rate | Entropy |
|---:|---:|---:|---:|
| $`1`$ | $`(0.4223,0.4223,0.1554)`$ | $`0.8446`$ | $`1.0174`$ |
| $`0.5`$ | $`(0.4683,0.4683,0.0634)`$ | $`0.9366`$ | $`0.8854`$ |
| $`0.1`$ | $`(0.49999,0.49999,0.00002)`$ | $`0.99998`$ | $`0.6934`$ |

The two successful responses are now equally likely, at the price of leaving some probability on the failed one. As $`\alpha`$ approaches zero, entropy approaches $`\log2`$, an even split between the two successes.

With three responses the price is small. Now imagine $`2`$ successful responses and $`1000`$ failed ones, still with $`\alpha=0.5`$. The success rate is only $`2e^2/(2e^2+1000)\approx0.0146`$. An entropy bonus treats all responses alike, and a language model can write an enormous number of wrong ones. In the experiments of Cui et al., an entropy coefficient of $`0.001`$ had almost no effect and $`0.01`$ made entropy grow out of control; $`0.005`$ stabilized it, but performance did not exceed the baselines [12].

Replacing entropy by a reference-policy KL eases this problem: however many wrong responses there are, together they start with only the probability that the reference gives them. With Start 1 as reference and $`\beta=0.5`$, (12.7) gives $`(0.6379,0.3189,0.0432)`$. The policy is, however, also held near the reference, so the benefit depends on how good that reference is. Starting from base models, Cui et al. found that KL stabilized entropy but lowered performance [12]. ProRL started from DeepSeek-R1-Distill-Qwen-1.5B, which could already reason, and found it useful to retain KL [14]. Over a long run, though, the KL term comes to dominate the loss and updates shrink. When validation performance stalls or declines, ProRL therefore resets the reference to a more recent policy snapshot and reinitializes the optimizer state. If each round were solved exactly, then after $`k`$ rounds separated by $`k-1`$ resets the policy would be proportional to $`\pi_{\mathrm{ref}}(y)e^{kR_y/\beta}`$, as if the KL coefficient had been reduced to $`\beta/k`$. The more frequent the resets, the weaker the hold of the original reference.

**Next, the update rule.** Section 16.4.1 raised the upper clipping bound. Equation (16.21) explains why this helps preserve entropy. A rare token with a positive advantage raises entropy, and the upper bound constrains precisely the less likely tokens: if the old probability exceeds $`1/(1+\epsilon_h)`$, the ratio can never reach the bound. For the tokens admitted by a higher bound, Cui et al. measured an average covariance between log probability and advantage of about $`-0.03`$, a negative value [12]. A more direct method locates the tokens that lower entropy most and restricts their updates. For a batch of $`N`$ tokens, Cui et al. compute

```math
c_i=\Bigl(\log\pi_\theta(a_i\mid s_i)
-\frac1N\sum_{j=1}^{N}\log\pi_\theta(a_j\mid s_j)\Bigr)
\Bigl(\widehat A_i-\frac1N\sum_{j=1}^{N}\widehat A_j\Bigr),
\qquad\text{(16.25)}
```

whose average is the sample covariance of log probability and advantage, corresponding to $`u=A`$ in (16.20). That is, logit increments are proportional to advantages, as in the exact improvement step of Section 16.7. Tokens from different prefixes are pooled here; when the advantage has conditional mean zero at every prefix, the pooled covariance equals the average of the covariances at the individual prefixes. Clip-Cov randomly selects a small portion of the tokens with large $`c_i`$ and stops their gradients. KL-Cov adds a KL penalty relative to the sampling policy for the small fraction of tokens with the largest $`c_i`$. Only $`10^{-4}`$ to $`10^{-3}`$ of all tokens are affected, yet the entropy curve changes markedly [12].

This has a cost too. At Start 1, using exact means, the three responses have $`c`$ values of about $`(0.087,-0.087,0.260)`$. The largest belongs to the failed response **R STOP**: it is already uncommon and has a negative advantage, so pushing it down lowers entropy. Restricting such updates slows the fall of entropy but also slows the removal of errors, and the update no longer follows the original reward gradient.

**Finally, the data.** A higher sampling temperature brings more rare responses into the batch, but it changes the behavior distribution, and the denominator of the probability ratio must use the probabilities after the temperature change (Section 17.6.2 and Chapter 19). ProRL uses a sampling temperature of $`1.2`$ and reports that temperature alone only delays the fall of entropy [14]. On the task side, one can keep supplying prompts that have not been learned but are occasionally solved, so that mixed groups continue to appear; Section 17.6.3 discusses the schedule.

Responses can also be filtered against a target entropy. Entrocraft, by Li et al., discards positive-advantage responses when entropy is below the target and negative-advantage responses when it is above, so that entropy follows a prescribed curve. The all-correct and all-incorrect groups discarded in Section 16.4.2 had no task gradient to begin with. The responses discarded here do, so the expected update direction changes as well. Comparing several curves with Qwen3-4B-Base, Li et al. found that a fixed target became unstable after about $`200{,}000`$ training samples, whereas a linearly decreasing target was still improving at $`400{,}000`$ samples [16].

The table below places these methods side by side.

| Method | What it changes | Effect on entropy | Cost |
|---|---|---|---|
| Entropy bonus | Objective | Rewards dispersion directly; optimum in (16.24) | Wrong responses also gain probability; coefficient is hard to tune |
| Reference-policy KL, optionally with resets | Objective | Stays near the reference's original dispersion | Limits departure; resets loosen the initial constraint |
| Higher upper clipping bound | Update rule | Positive updates of rare tokens stop later | Larger single-step changes; no explicit entropy target |
| Restricting high-covariance tokens | Update rule | Weakens the updates that lower entropy most | Departs from the original gradient; errors are suppressed more slowly |
| Higher sampling temperature | Data | Rare responses enter the batch more often | Behavior distribution changes; more invalid responses |
| Filtering responses by target entropy | Data, and with it the update direction | Selectively keeps positive- or negative-advantage responses | Discards samples; retained advantages no longer average to zero |
| Continued supply of hard tasks | Data | Maintains contrast between success and failure | Needs task sources and difficulty estimates |

Whichever method is chosen, plot entropy, length, and held-out success rate together. Entropy says only how widely probability is spread; to see where it has gone, look at the responses themselves.

## 16.9 How to read a new recipe

For a new training recipe, write it down in terms of the three decisions of this chapter before looking at benchmark results:

- **Weights**: how the reward is built, which baseline is subtracted, whether it is divided by a standard deviation, and over which domain it is averaged.
- **Data**: which distribution generated the samples, which groups or responses are filtered out, and how length enters the reward.
- **Update**: whether the ratio is computed per token or per response, which quantities have stopped gradients, what the derivative is beyond the boundary, and whether a reference KL or an entropy term is included.

Then compare the result with a specified baseline, item by item, to see exactly what has changed.

If the optimizer is unchanged, an improvement may also come from the data curriculum, teacher, or verifier. Chapters 17–20 examine these sources.

## 16.10 Questions and answers

**Q: Which algorithm is mathematically best?**

The target of the comparison must be stated first. The methods make different tradeoffs among bias, variance, sample reuse, generation cost, and behavioral constraints. An exact gradient can have high variance, and a biased surrogate can be more useful within a finite budget. Once the target is fixed, compare them in controlled experiments.

**Q: Does increasing response length demonstrate improved reasoning?**

Length alone is not enough. Also examine task correctness, equal-budget performance, unsuccessful-response length, redundant patterns, and generalization. As this chapter has shown, optimization weights by themselves can change length.

**Q: Does a larger clipping fraction always mean worse training?**

Not necessarily. A clipping fraction depends on granularity, advantage sign, and averaging. One clipped response contains several tokens and cannot be directly compared with one clipped token. Reward, gradient behavior, and generation cost must also be examined.

**Q: Should all proposed changes be combined?**

A combination may help, but it can also counteract the original mechanism. Removing group standardization, changing to global token averaging, and introducing sequence ratios each change the weights; changing them together makes their separate effects hard to identify. Begin with a specified baseline and isolate changes through ablations.

**Q: The training reward has stalled. Have the tasks been learned, or has exploration stopped?**

Count all-correct and all-incorrect groups separately. If most uniform groups are all correct, the current tasks have been learned and harder ones are needed. If most are all incorrect, check whether the responses are alike. Similar responses mean that the policy keeps taking the same wrong route, and the methods of Section 16.8.4 are worth trying. Responses that differ and are all wrong suggest that the task is beyond the model's present ability and calls for demonstrations or easier intermediate tasks. It also helps to compare pass@1 with pass@k on held-out tasks, computing each per task and then averaging (Section 22.2.1). If pass@1 rises during training while pass@k falls, the policy has usually only concentrated probability on solutions it already knew.

**Q: Is higher entropy always better?**

Not necessarily. Raising the success rate means removing probability from failed responses, so some decrease in entropy is normal, and giving probability to meaningless tokens also raises entropy. Compare instead which policy keeps more distinct correct responses at a similar success rate, or whether unlearned prompts still produce mixed groups. When entropy changes abruptly, rule out implementation causes first. When Petrenko et al. trained Qwen3-8B on AppWorld, replaced BF16 by FP16, and computed probability ratios in full precision, the entropy of DAPO went from falling to rising [15].

## 16.11 Exercises and solutions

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

### Exercise 16.6: Entropy that rises before it falls

Three responses have probabilities $`(0.6,0.3,0.1)`$. Only the second has reward $`1`$; the others have reward $`0`$. Use (16.21) to determine how entropy changes after a small step along the exact reward gradient, and explain the contribution of each response. What does entropy approach if training continues?

**Solution.** The initial entropy is $`H\approx0.8979`$, $`J=0.3`$, the update direction is $`(-0.18,0.21,-0.03)`$, and $`\log\pi_j+H`$ is approximately $`(0.3871,-0.3060,-1.4046)`$. Divided by $`\eta`$, the three contributions to the entropy change are approximately

```math
(+0.0418,\ +0.0193,\ -0.0042),
```

for a total of $`+0.0569`$, so entropy rises. The dividing line is $`e^{-H}\approx0.407`$. The first response is common and has a negative advantage, and the second is rare and has a positive one; both raise entropy. The third is rare with a negative advantage and lowers it. With further training the probabilities approach $`(0,1,0)`$ and entropy approaches zero, so it must pass through a maximum on the way.

### Exercise 16.7: Regularization coefficients when wrong responses are numerous

Suppose there are $`M`$ successful responses with reward $`1`$ and $`W`$ failed responses with reward $`0`$. Write the success rate of the optimal policy in (16.24). For $`M=2`$ and $`W=1000`$, how large can $`\alpha`$ be if the success rate must be at least $`0.9`$? If a reference-policy KL is used instead, and the reference has success rate $`0.75`$, how large can $`\beta`$ be?

**Solution.** The success rate is $`Me^{1/\alpha}/(Me^{1/\alpha}+W)`$. Requiring at least $`0.9`$ means $`e^{1/\alpha}\ge9W/M=4500`$, so $`\alpha\le1/\log4500\approx0.119`$. With KL, (12.7) gives the success rate $`0.75e^{1/\beta}/(0.75e^{1/\beta}+0.25)`$. The condition becomes $`e^{1/\beta}\ge3`$, or $`\beta\le1/\log3\approx0.910`$, regardless of how many wrong responses there are. A suitable entropy coefficient changes with the size of the response space, which is one reason it is hard to tune for language models.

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
12. Cui et al. *The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models*. arXiv:2505.22617v1, 2025, Sections 2–4, Equations (5)–(6) and (10)–(14). The entropy–performance fit, the covariance form of entropy change, and Clip-Cov and KL-Cov. [Versioned paper](https://arxiv.org/html/2505.22617v1).
13. Wang et al. *Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning*. arXiv:2506.01939v2, 2025, Sections 3 and 5.3. The distribution of token entropy and experiments that update only high-entropy tokens. [Versioned paper](https://arxiv.org/html/2506.01939v2).
14. Liu et al. *ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models*. arXiv:2505.24864v1, 2025, Sections 2.2.1, 2.3.1, 3.2, and 3.3. Sampling temperature, reference-policy KL, and reference resets. [Versioned paper](https://arxiv.org/html/2505.24864v1).
15. Petrenko et al. *Entropy-Preserving Reinforcement Learning*. arXiv:2603.11682v1, 2026, Sections 4, 5.1, and 6.3. The effect of numerical precision, REPO, and training on two tasks in sequence. [Versioned paper](https://arxiv.org/html/2603.11682v1).
16. Li et al. *Addressing Performance Saturation for LLM RL via Precise Entropy Curve Control*. arXiv:2604.26326v2, 2026, Sections 4 and 5.3. Filtering responses by target entropy and a comparison of entropy curves. [Versioned paper](https://arxiv.org/html/2604.26326v2).

The grid examples, random-denominator counterexample, finite-group scaling calculation, and filtering identities in this chapter are pedagogical derivations. Empirical claims in the source papers remain specific to their model, data, and compute settings.

---

[Previous: From REINFORCE to RLOO and GRPO](15-reinforce-rloo-grpo.md) · [Contents](../README.md) · [Next: Verifiable Rewards, Process Supervision, and Exploration](17-verifiable-rewards-and-exploration.md)
