# Chapter 16. Objectives and Stability for Long Responses

> Chapters 13 and 15 introduced clipped policy updates and group-relative coefficients. This chapter examines how response length, normalization, importance ratios, and clipping affect those updates. The goal is to understand three practical decisions: how to weight responses, which generated data to retain, and how to limit updates when the current policy differs from the sampling policy. We use documented training recipes to make these decisions concrete.

## 16.1 Motivating question: Why study a denominator?

Suppose that a GRPO implementation is running and its training reward is increasing. At the same time, responses become longer, especially unsuccessful responses. Several explanations are possible: the task may require more computation, the initial policy may be changing its behavior, the reward may favor length, or the optimization weights may favor particular tokens. A length curve alone does not distinguish these explanations.

Recall that the GRPO objective in Chapter 15 averages token terms within each response before averaging across responses. This gives a smaller coefficient to each token in a longer response. Group standardization, clipping thresholds, and sample filtering introduce additional choices about prompt weighting, update magnitude, and the sampled data.

We first analyze weighting, then sampling and length control, then update geometry. The examples have different roles. GRPO is used across the DeepSeek and Qwen families; later Qwen3 models use GSPO, MiniMax models use CISPO, and the SAPO paper explicitly reports Qwen3-VL training [3–8]. These are documented recipes, with no implication that one formula is universal.

DAPO provides an influential set of engineering choices: MiniMax-M1 explicitly incorporates its dynamic sampling and length penalty [2, 4]. We study those mechanisms without identifying the whole MiniMax recipe as DAPO. Dr. GRPO contributes a useful analysis of normalization bias [1]; its name is not an additional required model family. The mathematical questions remain the same when a vendor combines or modifies the components.

Unless stated otherwise, advantages have already been calculated and their gradients are stopped. Data are sampled from a frozen $`\pi_{\mathrm{old}}`$. To keep the derivations focused, the main formulas omit reference-policy KL. Any added KL term requires its own coefficient, sampling convention, and aggregation rule.

## 16.2 Three averages and their sample weights

For $`K`$ responses to one prompt, let $`T_i`$ be the number of valid generated tokens in response $`i`$, and let $`\ell_{i,t}(\theta)`$ be its token contribution. Consider three averages:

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

Equal token weights refer to the external multipliers. Token log-probability gradients can have different directions and norms, so equal weights do not imply equal parameter changes.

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

Under response averaging, each token in the longer failed response has half the negative coefficient of a token in the shorter failed response. The longer successful response also has a smaller positive coefficient per token.

The table identifies a mechanism by which length can affect learning. It does not determine the eventual length trajectory. Shared parameters, reward design, and sampling also affect that trajectory.

### 16.2.2 The averaging domain must be specified

Suppose a large batch is divided into microbatches of unequal token counts. Averaging within each microbatch and then averaging their gradients is generally different from a single token average over the large batch.

For example, let two microbatches contain $`10`$ and $`90`$ valid tokens. Giving their local averages equal weight makes a token in the first microbatch count nine times as much as one in the second. Reproducing a global token average requires accumulating unnormalized numerators and using the global valid-token count, or using mathematically equivalent weights.

The DAPO objective introduced in Section 16.4 uses the token average in (16.3), with denominator $`\sum_iT_i`$ within a single prompt group. A framework may instead use all tokens in a training batch. When groups have different total lengths, these conventions differ. The comparisons below use the single-group form. Chapter 19 considers distributed aggregation.

### 16.2.3 How can a random denominator change the mean direction?

Consider two kinds of batches, each occurring with probability $`1/2`$ and containing $`K=2`$ responses. Batch A has two valid tokens, each with gradient $`(1,0)`$. Batch B has six valid tokens, each with gradient $`(0,1)`$. We specify the token gradients directly to isolate aggregation from reward and clipping.

For a fixed $`C=3`$, the constant-average gradients are $`(1/3,0)`$ and $`(0,1)`$, so

```math
\mathbb E[g_{\mathrm{constant}}]=(1/6,1/2).
```

Token averaging instead gives $`(1,0)`$ and $`(0,1)`$, and hence

```math
\mathbb E[g_{\mathrm{token}}]=(1/2,1/2).
```

The two expected vectors are not parallel. Although each realized batch has the same direction under the two rules, the random denominator changes the relative contribution of different batches. Statements about unbiasedness require an expectation over the entire sampling process.

## 16.3 Separating reward centering from normalization

Centering rewards and scaling them by their sample standard deviation are separate decisions. DeepSeek-V3.2 documents centered rewards without the group standard-deviation divisor, while retaining a response-average objective [8]. The Dr. GRPO analysis removes both that divisor and response-specific length averaging [1]. To isolate the two choices, consider the following constant-scale surrogate:

```math
\widehat A_i^{\mathrm{center}}=R_i-\bar R,\qquad
J_{\mathrm{center}}=
\mathbb E\left[
\frac1{KC}\sum_i\sum_t
\ell_\epsilon(\rho_{i,t},\widehat A_i^{\mathrm{center}})
\right].
\qquad\text{(16.4)}
```

Here $`\ell_\epsilon`$ is the minimum-based clipping function from Chapter 15. A fixed generation budget is one possible choice of $`C`$. If that budget changes during a curriculum, its effect on the update scale should be recorded.

Removing the standard deviation gives equal scales to equal reward differences across prompts. For rewards $`(1,1,0,0)`$, the centered coefficients are $`(0.5,0.5,-0.5,-0.5)`$, while standardized coefficients are $`(1,1,-1,-1)`$. The preceding length example held coefficients fixed at $`\pm1`$ to isolate aggregation. Substituting centered coefficients into its constant-average column therefore introduces another factor of $`0.5`$.

### What does “unbiased” require?

Removing two normalizations makes the weighting easier to inspect. It does not remove finite-group effects or make an old-policy clipped update exact. Under independent on-policy sampling, fixed reward, group size $`K>1`$ and fixed $`C`$, equation (15.12) implies that the unclipped gradient of (16.4) is proportional to the expected-return gradient, with factor $`(K-1)/(KC)`$.

---

**Derivation of the remaining finite-group factor**

Let

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)].
```

Assume a fixed reward, fixed $`K>1`$ and $`C`$, independent on-policy sampling within each prompt, and evaluation at $`\theta=\theta_{\mathrm{old}}`$, where clipping is inactive. The sample gradient of (16.4) then satisfies

```math
\begin{aligned}
\mathbb E[\widehat g_{\mathrm{center}}]
&=\frac1C\mathbb E\left[
\frac1K\sum_i(R_i-\bar R)
\nabla_\theta\log\pi_\theta(y_i\mid x)\right]\\
&=\frac{K-1}{KC}\nabla_\theta J.
\end{aligned}
```

Using the RLOO baseline or multiplying by $`K/(K-1)`$ removes the group-mean factor. The result is numerically unbiased for $`\nabla(J/C)`$. To estimate $`\nabla J`$ itself without this constant rescaling, one must also multiply by $`C`$ or remove it from the averaging denominator.

Fixed common factors can be absorbed into the learning rate. Nevertheless, a direction proportional to a gradient and a numerically unbiased estimate of that gradient are distinct statements.

Clipping, old-prefix distributions, additional reward normalization, and support changes can introduce further discrepancies. Removing two normalization factors does not establish that every update in every implementation is unbiased. The value of the simplified objective is that its weighting is easier to inspect.

---

## 16.4 Sampling useful groups and controlling length: The DAPO recipe

DAPO retains group-standardized coefficients, uses token aggregation, separates lower and upper clipping ranges, and introduces dynamic sampling and overlength handling [2]. Define

```math
\ell_{l,h}(\rho,A)=
\min\{\rho A,\mathrm{clip}(\rho,1-\epsilon_l,1+\epsilon_h)A\}.
\qquad\text{(16.5)}
```

For retained groups, a useful expression for the main surrogate is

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

### 16.4.1 Clip-Higher

For $`A>0`$, a sample term becomes flat when $`\rho>1+\epsilon_h`$. For $`A\lt0`$, it becomes flat when $`\rho\lt1-\epsilon_l`$. Increasing $`\epsilon_h`$ allows a positive-advantage term to continue contributing after a larger probability increase.

Suppose a sampled token has old probability $`0.01`$ and positive advantage $`1`$. With $`\epsilon_h=0.2`$, its own term stops directly encouraging an increase after the new probability exceeds $`0.012`$. With $`\epsilon_h=0.4`$, the corresponding value is $`0.014`$.

These are statements about that term's local derivative. Other samples update shared parameters and can still move the token probability beyond those values. Clipping does not impose a hard probability bound or an exact KL constraint.

### 16.4.2 Dynamic sampling and its distribution

Dynamic sampling discards groups that are all correct or all incorrect and continues sampling until enough informative groups have been collected. If independent responses to prompt $`x`$ succeed with probability $`p(x)`$, the retention probability is

```math
h(x)=1-p(x)^K-(1-p(x))^K.
\qquad\text{(16.7)}
```

The retained prompt marginal is proportional to $`\mathcal D(x)h(x)`$. Retention increases the fraction of nonzero task signals in the update batch, but the discarded generations have already incurred a cost.

A changed input marginal does not by itself prove that the expected gradient direction changes. If every discarded group has exactly zero task gradient and the same aggregation rule is used before and after filtering, conditioning on retention produces only a common scalar factor.

To verify this, let $`E`$ denote retention of a complete sampled group and let $`g`$ be its unfiltered gradient. If $`g=0`$ on $`E^c`$ and $`P(E)>0`$, then

```math
\mathbb E[g]=P(E)\mathbb E[g\mid E],
\qquad
\mathbb E[g\mid E]=\frac{\mathbb E[g]}{P(E)}.
```

The probability here includes both prompt sampling and response generation. Resampling separately for each prompt until it passes instead introduces prompt-dependent factors $`1/h(x)`$.

The zero-gradient condition may fail after adding length rewards, KL, varying group sizes, new normalization, or other terms. Filtering should therefore be documented together with the entire objective.

A finite budget also needs a precise definition. Suppose we permit at most $`M`$ independent, identically distributed group proposals, with acceptance probability $`p_E=P(E)`$. A cap on proposal count alone preserves the conditional distribution of each retained group. It changes the number retained and gives an empty buffer with probability $`(1-p_E)^M`$. Averaging over the actual number of retained groups gives the following expected gradient supplied to the optimizer, counting a skipped empty-buffer iteration as zero:

```math
\bigl[1-(1-p_E)^M\bigr]\mathbb E[g\mid E].
```

This particular cap introduces a common factor in the expected gradient. A token or wall-clock budget can depend on response length, and a policy that changes during collection violates the fixed-proposal assumption. Those cases need a separate selection analysis. Reporting the retention rate, empty-buffer frequency, and cost of discarded samples makes the distinction observable.

### 16.4.3 A length penalty changes the reward

Let $`L_{\max}`$ be a length limit and $`L_{\mathrm{buf}}`$ the width of a penalty buffer. The soft overlength penalty can be written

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

For $`L_{\max}=10`$ and $`L_{\mathrm{buf}}=4`$, lengths $`6,8,10`$ receive penalties $`0,-0.5,-1`$. Adding this quantity to a correctness reward optimizes a joint objective involving correctness and length. It does not preserve an objective that rewards only correctness.

A response reaching the hard limit may not yet contain its final answer. Labeling it as an ordinary error, masking it entirely, and adding a soft length penalty have different effects. The DAPO paper studies overlength filtering and the soft penalty separately.

### Algorithm 16.1. An educational DAPO loop

~~~text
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
~~~

The finite resampling budget and the empty-buffer branch are explicit teaching additions. A skipped update must follow a stated rule for continuing, stopping, or changing task selection; the algorithm does not silently change the prompt distribution. A faithful implementation must also fix the treatment of overlength masks, reward scales, and batch-wide aggregation.

## 16.5 Updating at response level: GSPO

Qwen documents GSPO in the later Qwen3 Instruct, Coder and Thinking models [6]. The initial Qwen3 report instead names GRPO; the release-specific distinction matters.

GRPO uses a separate ratio $`\rho_{i,t}`$ for every token. When those ratios vary substantially, tokens in the same response can receive different clipping decisions despite sharing one terminal reward. GSPO uses one length-normalized ratio for the whole response [3].

Two quantities must first be separated. The exact response importance ratio is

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

The paper's basic formula uses symmetric clipping; experimental configurations can use asymmetric bounds. Since the ratio's scale has changed, token-ratio clipping hyperparameters do not transfer automatically.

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

All tokens in one response share $`q_i`$. Restoring clipping makes them share the same clipping decision, which still depends on the advantage sign. The factor $`1/T_i`$ remains. Thus GSPO does not automatically inherit the fixed length weighting of Dr. GRPO.

### 16.5.2 Three token ratios

Use the response **R D STOP**, but now allow additional command sequences. We are not using the fixed three-candidate prefix probabilities of Chapter 11. Along the three sampled prefixes, let old selected-token probabilities be $`(0.4,0.6,0.5)`$ and new probabilities be $`(0.6,0.3,0.5)`$. Other available tokens receive the remaining probability at each prefix.

The ratios are then $`(1.5,0.5,1)`$. Let the advantage be $`+1`$ and use the illustrative clipping interval $`[0.8,1.2]`$.

GRPO's three local objective terms are $`1.2,0.5,1`$. The first term is flat in the direction of further probability increase; the other two retain local gradients. GSPO instead gives

```math
w=1.5\times0.5\times1=0.75,
\qquad q=0.75^{1/3}\approx0.90856.
\qquad\text{(16.13)}
```

This response ratio remains below the positive-advantage upper threshold. All three tokens retain gradients, each with coefficient $`q/3`$ before averaging across responses.

If all three token ratios equal $`1.3`$, then $`q=1.3`$. A positive advantage makes the entire response term flat. A negative advantage does not: $`1.3`$ lies outside the direction in which negative-advantage clipping stops an update. A ratio outside the interval does not invariably remove the sample.

### 16.5.3 Geometric normalization is not exact importance sampling

Exact importance sampling gives

```math
\mathbb E_{y\sim\pi_\theta}f(y)
=\mathbb E_{y\sim\pi_{\mathrm{old}}}[w(y)f(y)]
\qquad\text{(16.14)}
```

when the behavior distribution covers the target support and the relevant expectations exist. Replacing $`w`$ by $`w^{1/T}`$ generally destroys this identity. GSPO's normalized ratio is a surrogate design for controlling numerical scale and update behavior.

A token ratio has a valid but narrower interpretation: at a fixed state, it corrects the conditional action distribution. Even a single sample can give an unbiased importance-sampling estimate, although its variance may be large. What a token ratio does not generally correct is the distribution of earlier prefixes. Conditional action correction, prefix-distribution correction, and a clipped surrogate are different mathematical objects.

The GSPO paper motivates its method partly through concerns about single-sample token ratios. The identities above delimit that interpretation; single-sample importance sampling is not intrinsically biased.

### Algorithm 16.2. The core GSPO update

~~~text
Given grouped responses sampled from frozen πold:

    Compute each group-relative Ai and stop its gradient.
    For each response i:
        Δi = sum over valid generated tokens
             (current_logp - old_logp) / Ti
        qi = exp(Δi)
        Ji = min(qi × Ai, clip(qi, 1-εl, 1+εh) × Ai)

    Maximize the average of the response terms Ji.
~~~

GSPO-token uses stopped-gradient constructions to retain a response-level forward ratio while allowing token-specific coefficients. Equivalence to basic GSPO requires conditions such as equal advantages within each response. Token-specific or multi-turn feedback requires an explicit formula rather than an assumed equivalence.

## 16.6 Retaining useful gradients beyond a hard clipping boundary

### 16.6.1 CISPO: Clip a weight and stop its gradient

MiniMax-M1 introduces CISPO, and MiniMax’s later Forge V2 engineering account retains it for M4 expert RL [4, 7]. Its practical question is how to bound an off-policy weight while continuing to learn from the token. CISPO clips a token ratio and uses the clipped value as a stopped-gradient weight:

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

The coefficient of the score gradient is $`\widehat\rho_{i,t}\widehat A_i`$. If $`A=1`$, $`\rho=1.3`$, and the upper bound is $`1.2`$, a PPO-style term is already flat, while CISPO still gives a gradient coefficient of $`1.2`$. The occurrence of a clipping operation in both formulas does not make their derivatives equal.

The original experiments use no effective lower bound and tune the upper bound, together with dynamic sampling and length penalties. This recipe should be distinguished from the general two-sided expression above.

Weight clipping changes the estimate, and a token ratio does not fully correct prefix distributions. Stopping a gradient specifies an update rule; it does not remove all sources of bias.

### 16.6.2 SAPO: Smooth control of the update

Here SAPO means Qwen's **Soft Adaptive Policy Optimization** [5], explicitly used to train the Qwen3-VL family. We study it as a representative smooth-gating design. The source does not establish that all later Qwen text models use it. Define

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

The full gradient coefficient also contains $`\rho A`$. In particular, the gate alone does not specify the update's direction, and the full coefficient need not decrease monotonically throughout the domain.

For $`A=1`$, $`\rho=1.3`$, and $`\tau=4`$, we have $`v=\sigma(1.2)\approx0.7685`$ and

```math
4v(1-v)\rho\approx0.9251.
```

The coefficient remains nonzero beyond a hard clipping threshold and is not fixed at a clipped upper bound as in CISPO.

Equation (16.18) follows directly from the objective and retains the advantage factor, consistently with the corrected v2 source [5].

SAPO still uses group standardization and response-length averaging. Smoothness does not establish unbiasedness for the original expected reward. The paper's approximate connection to a sequence-level GSPO-like formulation additionally assumes ratios near $`1`$ and low within-response dispersion of log ratios. It should not be extended to arbitrary long responses.

**Representative recipe: Fitting a KL-regularized improvement step.**

Kimi k1.5's online mirror-descent variant and K2's inherited objective connect directly to Chapter 12's KL-regularized optimum [9, 10]. At each round, freeze the current policy $`\mu`$ as both sampling policy and local reference. Hold sampled responses and rewards fixed during optimization, then refresh the reference for the next round. This reference has a different role from a permanent SFT anchor.

For a fixed prompt, maximizing $`\mathbb E_\pi R-\beta D_{\mathrm{KL}}(\pi\Vert \mu)`$ over response distributions gives

```math
\beta\log\frac{\pi^*(y\mid x)}{\mu(y\mid x)}
=R(x,y)-\beta\log Z(x),\qquad
Z(x)=\mathbb E_{y\sim\mu}\exp(R(x,y)/\beta).
```

The practical update instead fits this relationship on $`K`$ sampled responses using the squared-error loss

```math
L(\theta)=\frac1K\sum_i
\left[\beta\log\frac{\pi_\theta(y_i\mid x)}{\mu(y_i\mid x)}
-(R_i-\bar R)\right]^2,
\qquad \bar R=\frac1K\sum_i R_i.
```

The ratio uses the probability of the entire response, including its reasoning tokens. Neither its denominator nor the centered rewards receive gradients. K1.5 discusses a sampled log-mean-exp estimate of $`\beta\log Z`$ and the practical substitution by $`\bar R`$; K2 explicitly uses the latter [9, 10]. Mean centering approximates the normalizer: $`\beta\log Z`$ approaches $`\mathbb E_\mu R`$ as $`\beta\to\infty`$ under suitable moment conditions. They generally differ at finite $`\beta`$. For two equally likely responses with rewards $`(1,0)`$ and $`\beta=1`$, $`\log Z\approx0.620`$, while the mean is $`0.5`$.

At $`\pi_\theta=\mu`$, the descent direction is proportional to $`\sum_i(R_i-\bar R)\nabla\log\pi_\theta(y_i\mid x)`$. Further steps depend on the regression residual and the squared log-ratio term. This local surrogate is distinct from PPO/GRPO clipping, and fitting approximate targets does not exactly solve the original KL problem. Reward error, finite-group centering and stale samples still matter. The method needs no learned value baseline, but supplies only response-level credit here. Kimi K3 explicitly follows K2.5's later optimization, so these equations should not be attributed unchanged to K3 [11].

## 16.7 Reading a training recipe through its decisions

The decisions below are independent until a complete recipe fixes how they interact.

| Decision | What changes mathematically | Concrete examples in this chapter |
|---|---|---|
| Center or standardize rewards | Finite-group dependence and relative prompt scales | Original GRPO versus centered-reward objectives |
| Average by response, fixed budget, or token count | Relative token/response weights and sometimes the expected update direction | Equations (16.1)–(16.4) |
| Retain only informative groups | Conditional sampling, generation cost and possibly update weighting | DAPO; adopted dynamic-sampling component in MiniMax-M1 |
| Penalize excessive length | The reward being optimized | DAPO and MiniMax-M1 length-control recipes |
| Limit token or response updates | Which sampled contributions remain active | Token clipping versus Qwen GSPO |
| Clip a coefficient or soften a surrogate | The derivative, even when forward values look similar | MiniMax CISPO and Qwen SAPO |
| Fit a regularized improvement target | The residual between reward and a response log-ratio | Kimi k1.5 and K2's mirror-descent surrogate |

Original GRPO includes reference KL; DAPO and MiniMax-M1 CISPO omit it in their reported recipes [2, 4]. This does not prescribe KL-free training for every reasoning task. Reward reliability, behavior retention and the complete data mixture determine why a constraint is used. Likewise, DeepSeek-V3.2's centered rewards do not imply that it adopted the whole Dr. GRPO recipe [8].

For a new recipe, write down its reward, baseline, sampling distribution, ratio granularity, stopped-gradient quantities and averaging domain before interpreting a benchmark result. A different data curriculum, teacher or verifier can account for an improvement even when the optimizer is unchanged. Chapters 17–20 examine these other sources of progress.

## 16.8 Questions and answers

**Question 1. Which algorithm is mathematically best?**

The methods make different tradeoffs among bias, variance, sample reuse, generation cost, and behavioral constraints. An exact gradient can have high variance. A biased surrogate can be useful within a finite budget. A comparison requires a stated target and controlled experiments.

**Question 2. Does increasing response length demonstrate improved reasoning?**

The relevant evidence includes task correctness, equal-budget performance, unsuccessful-response length, redundant patterns, and generalization. Length is a behavioral statistic that can also change because of optimization weights.

**Question 3. Does a larger clipping fraction always mean worse training?**

A clipping fraction depends on granularity, advantage sign, and averaging. One clipped response represents several tokens and cannot be directly compared with one clipped token. Reward, gradient behavior, and generation cost must also be examined.

**Question 4. Should all proposed changes be combined?**

A combination may help, but it can also alter or counteract the original mechanism. Removing group standardization, changing to global token averaging, and introducing sequence ratios changes several weights simultaneously. Begin with a specified baseline and isolate changes through ablations.

## 16.9 Exercises and solutions

### Exercise 16.1. Local and global averaging

Two responses contain $`2`$ and $`6`$ tokens. Every token in the first has scalar gradient $`1`$, and every token in the second has gradient $`3`$. Calculate response averaging and global token averaging.

**Solution.** Response averaging gives $`(1+3)/2=2`$. Token averaging gives $`(2\times1+6\times3)/8=2.5`$. The averaging rules assign different weights.

### Exercise 16.2. The direction of negative-advantage clipping

Let $`A=-2`$ and the clipping interval be $`[0.8,1.2]`$. Evaluate the clipped objective for $`\rho=0.6`$ and $`\rho=1.4`$, and determine whether the local derivative vanishes.

**Solution.** For $`0.6`$, the objective is $`\min(-1.2,-1.6)=-1.6`$ and is locally flat. For $`1.4`$, it is $`\min(-2.8,-2.4)=-2.8`$ and has a nonzero derivative. Negative-advantage clipping stops the direct push only when probability has already been reduced sufficiently.

### Exercise 16.3. A geometric mean and an exact ratio

A response has $`T=100`$, and every token ratio is $`1.01`$. Calculate $`w`$ and $`q`$.

**Solution.** $`w=1.01^{100}\approx2.7048`$, whereas $`q=1.01`$. Their different scales illustrate why geometric normalization cannot replace the exact likelihood ratio in (16.14).

### Exercise 16.4. Removing the stopped gradient in CISPO

What additional term appears if the stop-gradient operation on the ratio weight in (16.15) is removed?

**Solution.** In an unclipped region,

```math
\nabla(\rho A\log\pi)
=A\rho\nabla\log\pi+A\log\pi\nabla\rho.
```

The second term is additional. Equal forward values do not imply equal update rules.

### Exercise 16.5. An extreme case for dynamic sampling

Suppose every prompt currently has success probability $`1`$. What happens if the sampling loop in (16.6) has no budget limit? Can a numerical stabilizer fix it?

**Solution.** No group passes the mixed-correctness filter, so the buffer never fills. A stabilizer prevents division by zero but cannot create a qualifying group. A finite sampling budget is needed; the training objective then determines whether to stop, change the task distribution, or introduce a meaningful quality dimension.

## References

1. Liu et al. *Understanding R1-Zero-Like Training: A Critical Perspective*. COLM 2025, Sections 3.1–3.2 and Appendix A. Diagnostic source for normalization analysis; not an adoption claim. [Published paper](https://proceedings.colm.cc/paper_files/paper/2025/hash/ecd8143eeaf83e6dc87ffcb683b0f81b-Abstract-Conference.html).
2. Yu et al. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. NeurIPS 2025, Section 3. Asymmetric clipping, dynamic sampling, token aggregation, and overlength handling. [Published paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4277440d50f1f15d2cb4c14f7e0c0d2-Abstract-Conference.html); [versioned technical text](https://arxiv.org/html/2503.14476v2).
3. Zheng et al. *Group Sequence Policy Optimization*. arXiv:2507.18071v2, 2025, Section 4, Equations (6)–(18). GSPO and GSPO-token. [Versioned paper](https://arxiv.org/html/2507.18071v2).
4. MiniMax. *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*. arXiv:2506.13585v1, 2025, Section 3.1, Equations (4)–(7). CISPO's stopped-gradient weights and the reported training recipe. [Versioned paper](https://arxiv.org/html/2506.13585v1).
5. Gao et al. *Soft Adaptive Policy Optimization*. arXiv:2511.20347v2, 2025, Sections 3–4 and 5.2. Objective, gradient and explicit Qwen3-VL training evidence. [Versioned paper](https://arxiv.org/html/2511.20347v2).
6. Qwen Team. *GSPO: Towards Scalable Reinforcement Learning for Language Models*. 27 July 2025. Explicit attribution to later Qwen3 Instruct, Coder and Thinking releases. [Official engineering article](https://qwenlm.github.io/blog/gspo/).
7. MiniMax. *Forge V2*. 4 December 2026, “RL and MOPD” / “Expert RL”. Documents CISPO in M4 specialist training; this is an adoption source, not evidence of cross-vendor prevalence. [Official engineering article](https://www.minimax.io/blog/forge-v2).
8. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.1. Centered rewards and separately specified stability corrections. [Official technical report](https://arxiv.org/html/2512.02556v1).
9. Kimi Team. *Kimi k1.5: Scaling Reinforcement Learning with LLMs*. arXiv:2501.12599v1, 2025, Section 2.3.2, Equations (2)–(3). Changing-reference mirror descent, log-ratio regression, and approximation of the log normalizer. [Official technical report](https://arxiv.org/html/2501.12599v1).
10. Kimi Team. *Kimi K2: Open Agentic Intelligence*. arXiv:2507.20534v1, 2025, Section 3.2.3. Explicit reward-centered squared-error objective inherited from K1.5. [Official technical report](https://arxiv.org/html/2507.20534v1).
11. Kimi Team. *Kimi K3: Open Frontier Intelligence*. arXiv:2607.24653v2, 2026, Section 4.1.2. Attributes its policy optimization to K2.5, with per-token regularization for stale partial rollouts. [Official technical report](https://arxiv.org/html/2607.24653v2).

The grid examples, random-denominator counterexample, finite-group scaling calculation, and filtering identities are independent pedagogical analyses. Empirical claims in the source papers remain specific to their model, data, and compute settings. The cited versions were checked on 14 December 2026 (Australia/Sydney).

---

[Previous: REINFORCE, RLOO, and GRPO](15-reinforce-rloo-grpo.md) · [Contents](../README.md) · [Next: Verifiable Rewards, Process Supervision, and Exploration](17-verifiable-rewards-and-exploration.md)
