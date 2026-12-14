# Appendix E: Optional research extension — RL objectives derived from ordinary text

This extension examines RPT, Quiet-STaR, and RLP as research proposals. The adoption review did not establish their use as the general pretraining recipe of the representative major models surveyed. Their value here is to expose distinctions between prediction, sampled actions, and stopped-gradient rewards. They are not prerequisites for the main course.

Chapter 20 concentrates on conventional pretraining, filtered SFT, reasoning RL, and teacher consolidation. This optional extension retains the earlier Chapter 20 equation identifiers (20.12)–(20.21) so the mathematical analyses remain traceable. The examples and derivative analysis are textbook constructions, not claims of production adoption. In particular, a source saying that a model underwent continued pretraining does not establish use of an RL pretraining objective.

## E.1 Constructing reinforcement-learning tasks from ordinary text

### E.1.1 Reasoning before prediction

Chapter 11 gives the conventional next-token prediction objective. Now take a text prefix $`u`$ and its observed next token $`v`$. Ask the model to generate a thought $`c`$ and then a prediction $`\hat v`$. Treat $`(c,\hat v)`$ as an action sequence and define

```math
J_{\mathrm{match}}(\theta)
=\mathbb E_{(u,v)\sim\mathcal D}
\mathbb E_{(c,\hat v)\sim\pi_\theta(\cdot\mid u)}
[\mathbf1\{\hat v=v\}].
\qquad\text{(20.12)}
```

The data provide a verifiable label, while the model provides sampled actions. The binary example in Chapter 11 shows that maximizing this match reward differs from fitting the full next-token distribution by cross-entropy.

### E.1.2 RPT and prefix-matching rewards

Reinforcement Pre-Training, or RPT, turns text prefixes into reasoning tasks and checks predictions against the observed continuation. [1] Its actual prediction rule is more detailed than the single-token idealization (20.12). A prediction can span several tokens, so it compares byte prefixes and requires the predicted length to end at a ground-truth token boundary.

Let $`b_{\mathrm{gt}}`$ be the true continuation bytes, $`b_{\mathrm{pred}}`$ the predicted bytes, $`\ell`$ their predicted length, and $`\mathcal B`$ the valid ground-truth token-boundary lengths. Then

```math
R_{\mathrm{RPT}}
=\mathbf1\{b_{\mathrm{pred}}=b_{\mathrm{gt}}[1:\ell],\ \ell\in\mathcal B\}.
\qquad\text{(20.13)}
```

Answer extraction, boundaries, and formatting rules therefore affect the reward. The training can use the GRPO machinery already developed in earlier chapters.

The v1 experiments initialize from DeepSeek-R1-Distill-Qwen-14B, use OmniMATH text, and filter positions for prediction difficulty. [1, Section 3.3] They support conclusions about this objective under that initialization and corpus. They do not establish that general pretraining from random initialization can be replaced in all settings.

### E.1.3 The observed next token and a plausible next token

A corpus supplies one observed continuation at a position. Another continuation may be plausible and still receive zero matching reward. The distinction follows from the objective. Probability calibration requires cross-entropy or distributional evaluation; exact guessing requires match accuracy; reasoning transfer requires separate downstream tasks.

The true continuation $`v`$ must also remain unavailable to the thought-generating policy. The scorer can read it. Giving it to the policy in advance changes the information available and leaks the target.

## E.2 Replacing binary matching with predictive improvement

### E.2.1 A log-likelihood-ratio reward

Binary matches can be sparse. Alternatively, ask whether a thought improves prediction of the observed continuation. Let $`p_\omega(v\mid u,c)`$ be a thought-conditioned predictor and $`p_{\bar\omega}(v\mid u)`$ a no-thought baseline. Define

```math
R_{\mathrm{gain}}(u,v,c)
=\log p_\omega(v\mid u,c)-\log p_{\bar\omega}(v\mid u).
\qquad\text{(20.14)}
```

First freeze both predictors and optimize only the thought policy $`\pi_\theta(c\mid u)`$. The gradient is

```math
\nabla_\theta J
=\mathbb E[R_{\mathrm{gain}}\nabla_\theta\log\pi_\theta(c\mid u)].
\qquad\text{(20.15)}
```

At fixed $`u,c`$, expectation over $`p_{\mathrm{data}}(v\mid u)`$ gives

```math
\begin{aligned}
\mathbb E_v[R_{\mathrm{gain}}]
&=\sum_vp_{\mathrm{data}}(v\mid u)
\log\frac{p_\omega(v\mid u,c)}{p_{\bar\omega}(v\mid u)}\\
&=H(p_{\mathrm{data}},p_{\bar\omega})
-H(p_{\mathrm{data}},p_\omega(\cdot\mid u,c)).
\end{aligned}
\qquad\text{(20.16)}
```

The expected score is the reduction in cross-entropy relative to the baseline. This is a scoring identity. A positive score on one sample says that the predictor assigns that sample more probability; it does not prove the thought's semantic correctness.

### Example 20.2: Two thoughts with opposite predictive effects

Suppose the next command in a navigation record is `D`. Its probability without a thought is $`0.25`$. Thought $`c_1`$ changes it to $`0.5`$, and thought $`c_2`$ changes it to $`0.125`$. Therefore,

```math
R_1=\log2\approx0.6931,\qquad
R_2=-\log2\approx-0.6931.
\qquad\text{(20.17)}
```

If the thoughts are equally likely, mean reward is zero. With $`P(c_1)=\sigma(\alpha)`$, the derivative at probability $`1/2`$ is

```math
\frac{\partial J}{\partial\alpha}
=\frac14(R_1-R_2)=\frac12\log2\approx0.3466.
\qquad\text{(20.18)}
```

An ascent step increases the first thought's probability. The calculation concerns the specified prediction score; it provides no general guarantee that probability-improving explanations are truthful.

### E.2.2 Quiet-STaR and RLP

Quiet-STaR generates internal thoughts at text positions and obtains REINFORCE feedback from prediction of subsequent observed tokens. Its implementation includes parallel thought generation and a prediction-mixing head. [2] Text therefore supplies feedback without requiring a human-written rationale at every training position.

Quiet-STaR also includes a negative-log-likelihood loss for predicting observed text. That term trains the prediction/mixing components and supplies a next-token signal to the base model, alongside the REINFORCE update for rationale generation. Its v2 procedure suppresses negative rewards in the latter term as a stability heuristic; the paper explicitly notes possible bias. [2, Section 4.4.3] The method thus combines learning which thoughts to generate with learning to predict from them. The frozen-predictor derivation above isolates only the first mechanism.

RLP, *Reinforcement as a Pretraining Objective*, v2 compares a thought-conditioned predictor with a no-thought EMA teacher using a reward of the form (20.14). It shares network parameters between thought generation and prediction, while stopping the reward-scoring gradient in the policy update. [3, Section 2]

**Version-specific reading.** Section 2.4 and Algorithm 1 of v2 specify no additional standard NTP loss; policy updates act on generated thought tokens. The introduction also mentions interleaving with likelihood training, which conflicts with that explicit description. Here we follow the stated method and algorithm and do not infer an unreported training configuration. The inconsistency remains a limitation of the source, rather than evidence for an unspecified mixed objective.

Its corrected group advantage is

```math
\widehat A_i=\frac{K}{K-1}(R_i-\bar R),
\qquad\bar R=\frac1K\sum_jR_j.
\qquad\text{(20.19)}
```

This equals the leave-one-out advantage. The update also uses token ratios, clipping, and thought-length normalization. Unbiasedness of the baseline component does not establish unbiasedness of the entire clipped, normalized procedure with a changing scorer.

### E.2.3 Shared parameters require a precise derivative

If the scorer also uses current parameters, the reward is $`R_\theta(c)`$. The full derivative is

```math
\nabla_\theta\mathbb E_{c\sim\pi_\theta}[R_\theta(c)]
=\mathbb E[R_\theta(c)\nabla_\theta\log\pi_\theta(c)]
+\mathbb E[\nabla_\theta R_\theta(c)].
\qquad\text{(20.20)}
```

Detaching the reward retains only the first term. One interpretation freezes the scored rewards for an update and optimizes behavior against them. When shared network parameters later change, the scorer may change too. This can be an intentional algorithm, but its update is not the full derivative in (20.20).

The cross-entropy identity (20.16), the policy-gradient property for a frozen reward, and the stability of a shared-network implementation are separate statements. Approximate finite-step optimization, clipping, function approximation, and a moving scorer do not inherit a monotonic-improvement guarantee from that identity. The derivative distinction here is our independent analysis of the stated objective; it should not be attributed to a stronger theorem in [3].

### E.2.4 What group centering removes

For one prefix, suppose the baseline score $`B=\log p_{\bar\omega}(v\mid u)`$ is identical for all sampled thoughts. Let their conditioned scores be $`S_i`$. Since $`R_i=S_i-B`$,

```math
R_i-\bar R=(S_i-B)-(\bar S-B)=S_i-\bar S.
\qquad\text{(20.21)}
```

Thus, the common baseline cancels from a purely group-centered policy coefficient. It may still support reporting absolute improvement or an additional filtering or scaling step. To claim that it changes the centered coefficient, one must identify such an additional operation. This conclusion is an algebraic analysis of the objective.

---

**Further discussion: Expected log probability and log expected probability**

For fixed $`u,v`$, define the marginal predictor

```math
\widetilde p(v\mid u)=\mathbb E_{c\sim\pi}[p_\omega(v\mid u,c)].
```

Concavity of the logarithm gives

```math
\mathbb E_c\log p_\omega(v\mid u,c)
\leq\log\widetilde p(v\mid u).
```

Equality holds when all thoughts with positive probability assign the same probability to this $`v`$. Optimizing the expected sampled-thought log score can therefore be viewed as optimizing a lower bound on the marginal log score. An increase of a lower bound does not by itself imply that every finite update increases its upper-bounded quantity, especially when the scorer also changes.

---


## References

1. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1, 9 June 2025. Section 3 and equation (3) define prefix-matching rewards; Section 3.3 specifies the starting model and corpus. [Paper](https://arxiv.org/html/2506.08007v1).
2. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2, 18 March 2024. Sections 4.3–4.4 cover prediction mixing, rationale-policy feedback, the additional likelihood loss, and negative-reward suppression. [Paper](https://arxiv.org/html/2403.09629v2).
3. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 camera-ready; arXiv:2510.01265v2, 1 March 2026. Section 2, equations (5)–(8), and Algorithm 1 support the specified reward and update. Sections E.2.3–E.2.4 of this appendix separately analyze shared-parameter differentiation and baseline cancellation. [Paper](https://arxiv.org/html/2510.01265v2).

[Return to Chapter 20](../chapters/20-pretraining-distillation.md) · [English contents](../README.md)
