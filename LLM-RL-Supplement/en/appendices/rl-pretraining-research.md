# Appendix E: Optional — RL Objectives Derived from Ordinary Text

Nobody scores ordinary text. Can it still be used for reinforcement learning? This appendix answers the question through three studies: RPT, Quiet-STaR, and RLP. We first turn next-token prediction into a task that can be scored, then replace right-or-wrong scoring with predictive improvement, and finally ask whether the parameters inside the reward are differentiated.

Prerequisites are the next-token objective and policy gradient from Chapter 11 and the group baselines from Chapter 15. The appendix complements Chapter 21, which covers conventional pretraining, filtered SFT, reasoning RL, and specialist consolidation. The other chapters do not depend on it.

## E.1 Constructing reinforcement-learning tasks from ordinary text

### E.1.1 Reasoning before prediction

The next-token objective in Chapter 11 directly raises the likelihood of the token observed in the corpus. Here is another approach. Take a text prefix $`u`$ and its observed next token $`v`$. Ask the model to generate a thought $`c`$ and then a prediction $`\hat v`$. Treat $`(c,\hat v)`$ as an action sequence and define

```math
J_{\mathrm{match}}(\theta)
=\mathbb E_{(u,v)\sim\mathcal D}
\mathbb E_{(c,\hat v)\sim\pi_\theta(\cdot\mid u)}
[\mathbf1\{\hat v=v\}].
\qquad\text{(E.1)}
```

The data supply the label, the model samples the actions, and a correct guess earns one point. This differs from fitting the full next-token distribution by cross-entropy, as the binary example in Chapter 11 showed.

### E.1.2 RPT and prefix-matching rewards

Reinforcement Pre-Training, or RPT, turns text prefixes into reasoning tasks and checks predictions against the observed continuation [1]. Its actual prediction rule is more detailed than the single-token idealization (E.1). A prediction can span several tokens, so it compares byte prefixes and requires the predicted length to end at a ground-truth token boundary.

Let $`b_{\mathrm{gt}}`$ be the true continuation bytes, $`b_{\mathrm{pred}}`$ the predicted bytes, $`\ell`$ their predicted length, and $`\mathcal B`$ the valid ground-truth token-boundary lengths. Then

```math
R_{\mathrm{RPT}}
=\mathbf1\{b_{\mathrm{pred}}=b_{\mathrm{gt}}[1:\ell],\ \ell\in\mathcal B\}.
\qquad\text{(E.2)}
```

Answer extraction, boundaries, and formatting rules therefore affect the reward. The training can use the GRPO machinery already developed in earlier chapters.

The v1 experiments initialize from DeepSeek-R1-Distill-Qwen-14B, use OmniMATH text, and filter positions for prediction difficulty [1, Section 3.3]. Their conclusions therefore concern a model that already reasons and a mathematical corpus; general pretraining from random initialization needs its own experiments.

### E.1.3 The observed next token and a plausible next token

A corpus supplies one observed continuation at a position. Another continuation may be plausible and still receive zero matching reward. Evaluation should therefore match the purpose. Probability calibration requires cross-entropy or distributional evaluation; exact guessing requires match accuracy; reasoning transfer requires separate downstream tasks.

The true continuation $`v`$ must also remain unavailable to the thought-generating policy. The scorer can read it. Giving it to the policy in advance changes the information available and leaks the target.

## E.2 Replacing binary matching with predictive improvement

### E.2.1 A log-likelihood-ratio reward

Binary matches can be sparse. Alternatively, ask whether a thought improves prediction of the observed continuation. Let $`p_\omega(v\mid u,c)`$ be a thought-conditioned predictor and $`p_{\bar\omega}(v\mid u)`$ a no-thought baseline. Define

```math
R_{\mathrm{gain}}(u,v,c)
=\log p_\omega(v\mid u,c)-\log p_{\bar\omega}(v\mid u).
\qquad\text{(E.3)}
```

First freeze both predictors and optimize only the thought policy $`\pi_\theta(c\mid u)`$. The reward then does not depend on $`\theta`$, and the gradient is

```math
\nabla_\theta J
=\mathbb E[R_{\mathrm{gain}}\nabla_\theta\log\pi_\theta(c\mid u)].
\qquad\text{(E.4)}
```

What does the expected reward mean? At fixed $`u,c`$, expectation over $`p_{\mathrm{data}}(v\mid u)`$ gives

```math
\begin{aligned}
\mathbb E_v[R_{\mathrm{gain}}]
&=\sum_vp_{\mathrm{data}}(v\mid u)
\log\frac{p_\omega(v\mid u,c)}{p_{\bar\omega}(v\mid u)}\\
&=H(p_{\mathrm{data}},p_{\bar\omega})
-H(p_{\mathrm{data}},p_\omega(\cdot\mid u,c)).
\end{aligned}
\qquad\text{(E.5)}
```

The expected score is the reduction in cross-entropy relative to the baseline. On a single sample, a positive score says that the predictor assigns that sample more probability; whether the thought's content is correct must be checked separately.

### Example E.1: Two thoughts with opposite predictive effects

Suppose a passage in the corpus reads “Ming has 3 pens and buys 4 more. The total is” and the token that actually follows is `7`. Its probability without a thought is $`0.25`$. Thought $`c_1`$, “add the two numbers,” raises it to $`0.5`$, and thought $`c_2`$, “subtract 3 from 4,” lowers it to $`0.125`$. Therefore,

```math
R_1=\log2\approx0.6931,\qquad
R_2=-\log2\approx-0.6931.
\qquad\text{(E.6)}
```

If the thoughts are equally likely, mean reward is zero. With $`P(c_1)=\sigma(\alpha)`$, the derivative at probability $`1/2`$ is

```math
\frac{\partial J}{\partial\alpha}
=\frac14(R_1-R_2)=\frac12\log2\approx0.3466.
\qquad\text{(E.7)}
```

An ascent step increases the first thought's probability.

### E.2.2 Quiet-STaR and RLP

Quiet-STaR generates internal thoughts at text positions and obtains REINFORCE feedback from prediction of subsequent observed tokens. Its implementation generates thoughts in parallel and includes a mixing head, which decides how much weight the predictions with and without the thought receive [2]. Text therefore supplies feedback without requiring a human-written rationale at every training position.

Quiet-STaR also includes a negative-log-likelihood loss for predicting observed text. That term trains the prediction/mixing components and supplies a next-token signal to the base model, alongside the REINFORCE update for rationale generation. Its v2 procedure suppresses negative rewards in the latter term as a stability heuristic; the paper explicitly notes possible bias [2, Section 4.4.3]. The method thus combines learning which thoughts to generate with learning to predict from them. The frozen-predictor derivation above isolates only the first mechanism.

RLP, *Reinforcement as a Pretraining Objective*, v2 compares a thought-conditioned predictor with a no-thought EMA teacher, whose parameters are an exponential moving average of the current network's, using a reward of the form (E.3). It shares network parameters between thought generation and prediction, while stopping the reward-scoring gradient in the policy update [3, Section 2].

**Version-specific reading.** Section 2.4 and Algorithm 1 of v2 specify no additional standard next-token-prediction (NTP) loss; policy updates act on generated thought tokens. The introduction also mentions interleaving with likelihood training, which is inconsistent with that description. Here we follow the method section and the algorithm.

RLP's corrected group advantage is

```math
\widehat A_i=\frac{K}{K-1}(R_i-\bar R),
\qquad\bar R=\frac1K\sum_jR_j.
\qquad\text{(E.8)}
```

This equals the leave-one-out advantage of Chapter 15. The update also uses token ratios, clipping, and thought-length normalization. The leave-one-out baseline is itself unbiased; whether the whole update remains unbiased after clipping, normalization, and a changing scorer needs separate analysis.

### E.2.3 Shared parameters require a precise derivative

Section E.2.1 froze the predictors. If the scorer also uses current parameters, the reward is $`R_\theta(c)`$. The full derivative is

```math
\nabla_\theta\mathbb E_{c\sim\pi_\theta}[R_\theta(c)]
=\mathbb E[R_\theta(c)\nabla_\theta\log\pi_\theta(c)]
+\mathbb E[\nabla_\theta R_\theta(c)].
\qquad\text{(E.9)}
```

Detaching the reward retains only the first term. One interpretation freezes the scored rewards for an update and optimizes behavior against them. When shared network parameters later change, the scorer may change too. This can be an intentional algorithm, but its update is not the full derivative in (E.9).

Three things should therefore be kept apart: the cross-entropy identity (E.5), the policy gradient for a frozen reward, and the stability of training a shared network. The first two have been derived. The third also involves finite-step optimization, clipping, function approximation, and a moving scorer, so monotonic improvement needs a separate argument. The derivative distinction here is this textbook's analysis of the stated objective, not a theorem in [3].

### E.2.4 What group centering removes

Finally, what does the baseline do inside a group advantage? For one prefix, suppose the baseline score $`B=\log p_{\bar\omega}(v\mid u)`$ is identical for all sampled thoughts. Let their conditioned scores be $`S_i`$. Since $`R_i=S_i-B`$,

```math
R_i-\bar R=(S_i-B)-(\bar S-B)=S_i-\bar S.
\qquad\text{(E.10)}
```

The common baseline cancels. If the policy coefficient uses only group-centered rewards, the value of the baseline does not affect the update. The baseline can still be used to report absolute improvement, or in an additional filtering or scaling step, and only then does it change training.

---

**Optional: Expected log probability and log expected probability**

For fixed $`u,v`$, define the marginal predictor

```math
\widetilde p(v\mid u)=\mathbb E_{c\sim\pi}[p_\omega(v\mid u,c)].
```

Concavity of the logarithm gives

```math
\mathbb E_c\log p_\omega(v\mid u,c)
\leq\log\widetilde p(v\mid u).
```

Equality holds when all thoughts with positive probability assign the same probability to this $`v`$. Optimizing the expected sampled-thought log score can therefore be viewed as optimizing a lower bound on the marginal log score. When the lower bound rises, the marginal log score itself need not rise at every step, especially when the scorer also changes.

---

## References

1. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1, 9 June 2025. Section 3 and equation (3) define prefix-matching rewards; Section 3.3 specifies the starting model and corpus. [Paper](https://arxiv.org/html/2506.08007v1).
2. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2, 18 March 2024. Sections 4.3–4.4 cover prediction mixing, rationale-policy feedback, the additional likelihood loss, and negative-reward suppression. [Paper](https://arxiv.org/html/2403.09629v2).
3. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 camera-ready; arXiv:2510.01265v2, 1 March 2026. Section 2, equations (5)–(8), and Algorithm 1 support the specified reward and update. Sections E.2.3–E.2.4 of this appendix separately analyze shared-parameter differentiation and baseline cancellation. [Paper](https://arxiv.org/html/2510.01265v2).

[Return to Chapter 21](../chapters/21-pretraining-distillation.md) · [English contents](../README.md)
