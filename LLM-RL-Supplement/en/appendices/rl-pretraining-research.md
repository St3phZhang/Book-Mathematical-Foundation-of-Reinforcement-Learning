# Appendix E: Optional — RL Objectives Derived from Ordinary Text

Nobody scores ordinary text, yet it can still be used for reinforcement learning. This appendix covers three studies. RPT turns next-token prediction into a task that can be scored, while Quiet-STaR and RLP replace right-or-wrong scoring with the improvement in prediction.

You will need the next-token objective and policy gradient of Chapter 11 and the group baselines of Chapter 15.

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

Reinforcement Pre-Training, or RPT, turns text prefixes into reasoning tasks and checks predictions against the observed continuation [1]. In practice a prediction may cover several tokens, not just one as in (E.1). RPT therefore compares bytes, and it requires the prediction to end exactly at a token boundary of the true text.

Let $`b_{\mathrm{gt}}`$ be the true continuation bytes, $`b_{\mathrm{pred}}`$ the predicted bytes, $`\ell`$ their predicted length, and $`\mathcal B`$ the valid ground-truth token-boundary lengths. Then

```math
R_{\mathrm{RPT}}
=\mathbf1\{b_{\mathrm{pred}}=b_{\mathrm{gt}}[1:\ell],\ \ell\in\mathcal B\}.
\qquad\text{(E.2)}
```

How the answer is extracted, where the boundaries lie, and what format is required all affect the reward. Once the reward is defined, GRPO can be applied directly.

The experiments start from DeepSeek-R1-Distill-Qwen-14B, use OmniMATH text, and select training positions by how hard they are to predict [1, Section 3.3]. At positions of medium difficulty, the original model predicted directly with an accuracy of 29.46%; after training, reasoning before predicting reached 33.56%. The downstream reasoning score also rose from 51.2 to 56.3. Ordinary next-token training on the same corpus instead lowered the reasoning score to 10.7 [1, Tables 1 and 2]. This starting model already reasons, and the corpus is mathematical; general pretraining from random initialization is another matter.

### E.1.3 The observed next token and a plausible next token

At each position, a corpus supplies only one actual continuation. Another continuation may be just as plausible and still earn no matching reward. The evaluation should therefore fit the purpose: cross-entropy or the full distribution for calibration, match accuracy for exact guesses, and separate downstream tasks for reasoning transfer.

Only the scorer may read the true continuation $`v`$. Showing it to the policy that writes the thought would leak the answer.

## E.2 Replacing binary matching with predictive improvement

### E.2.1 A log-likelihood-ratio reward

Rewards for exact matches can be sparse. We can ask instead whether a thought makes the actual continuation easier to predict. Let $`p_\omega(v\mid u,c)`$ be a predictor that sees the thought and $`p_{\bar\omega}(v\mid u)`$ a baseline without it. Define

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

Now take the expectation of this reward. With $`u,c`$ fixed, averaging over $`p_{\mathrm{data}}(v\mid u)`$ gives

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

The expected reward is exactly the reduction in cross-entropy relative to the baseline. On a single sample, a positive score means that the thought raised the probability of the actual continuation; whether the thought is correct has to be checked separately.

### Example E.1: Two thoughts with opposite predictive effects

Suppose a passage in the corpus reads “Ming has 3 pens and buys 4 more. The total is” and the token that actually follows is `7`. Its probability without a thought is $`0.25`$. Thought $`c_1`$, “add the two numbers,” raises it to $`0.5`$, and thought $`c_2`$, “subtract 3 from 4,” lowers it to $`0.125`$. Therefore,

```math
R_1=\log2\approx0.6931,\qquad
R_2=-\log2\approx-0.6931.
\qquad\text{(E.6)}
```

If the two thoughts are equally likely, the average reward is zero. With $`P(c_1)=\sigma(\alpha)`$, the derivative at probability $`1/2`$ is

```math
\frac{\partial J}{\partial\alpha}
=\frac14(R_1-R_2)=\frac12\log2\approx0.3466.
\qquad\text{(E.7)}
```

One step of gradient ascent makes the first thought more likely.

### E.2.2 Quiet-STaR and RLP

At each position in a text, Quiet-STaR first lets the model write an internal thought and then looks at how well the actual tokens that follow are predicted; this gives the REINFORCE feedback. The thoughts at different positions are generated in parallel, and a mixing head decides how much weight the predictions with and without the thought receive [2]. The text itself thus provides the feedback, and nobody has to write out the reasoning at every position.

Quiet-STaR also has a negative-log-likelihood loss on the actual text. It trains the prediction and the mixing, and it keeps teaching the base model to predict the next token, alongside the REINFORCE update of the thoughts. For stability, v2 drops negative rewards from the REINFORCE term, and the paper acknowledges that this may introduce bias [2, Section 4.4.3]. The method therefore learns two things at once: which thoughts to write, and how to use them in prediction. The derivation above, with frozen predictors, covers only the first.

RLP (*Reinforcement as a Pretraining Objective*) v2 uses a reward of the same form as (E.3). It compares a predictor that sees the thought with an EMA teacher that does not, whose parameters are an exponential moving average of the current network's. One network both writes the thoughts and makes the predictions, but the policy update does not differentiate through the scoring of the reward. No next-token prediction loss is added, and only the thought tokens are updated [3, Section 2].

RLP's corrected group advantage is

```math
\widehat A_i=\frac{K}{K-1}(R_i-\bar R),
\qquad\bar R=\frac1K\sum_jR_j.
\qquad\text{(E.8)}
```

This equals the leave-one-out advantage of Chapter 15. The update also uses token ratios, clipping, and normalization by thought length.

Both methods help, and both start from a trained model. Trained on the web corpus C4, Quiet-STaR raised Mistral 7B from 5.9% to 8.1% on GSM8K [2, Section 5.1]. On Qwen3-1.7B, the average score of RLP was 17% higher, in relative terms, than continued pretraining on the same text. Writing a thought at every position would be too expensive, so RLP does it for one randomly chosen token in each sequence [3, Section 4 and appendix].

### E.2.3 Shared parameters: What is differentiated?

Section E.2.1 froze the predictors. If the scorer also uses the current parameters, the reward becomes $`R_\theta(c)`$, and the full derivative is

```math
\nabla_\theta\mathbb E_{c\sim\pi_\theta}[R_\theta(c)]
=\mathbb E[R_\theta(c)\nabla_\theta\log\pi_\theta(c)]
+\mathbb E[\nabla_\theta R_\theta(c)].
\qquad\text{(E.9)}
```

Stopping the gradient of the reward keeps only the first term. In other words, each update first fixes the computed rewards and then improves the policy against them. After the update the shared network has changed, and the scorer may have changed with it. An algorithm can be designed this way, but its update is no longer the full derivative in (E.9).

Neither the cross-entropy identity (E.5) nor the policy gradient for a fixed reward therefore shows that training a shared network keeps improving. That also depends on finite-step optimization, clipping, and a scorer that keeps changing.

### E.2.4 What group centering removes

For one prefix, suppose that all sampled thoughts share the baseline score $`B=\log p_{\bar\omega}(v\mid u)`$, and let $`S_i`$ be the score after seeing thought $`i`$. Since $`R_i=S_i-B`$,

```math
R_i-\bar R=(S_i-B)-(\bar S-B)=S_i-\bar S.
\qquad\text{(E.10)}
```

The common baseline cancels. If the policy coefficient uses only rewards with the group mean subtracted, the value of the baseline does not affect the update.

This is the case in RLP. Equation (E.8) subtracts the group mean, so whether the no-thought EMA teacher is updated quickly or slowly makes no difference to the policy update; it can only be used to report how much prediction improved. What earns a reward is being more helpful than the other thoughts in the group. If every thought in a group hurts prediction, the least harmful one is still reinforced.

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

Equality holds when all thoughts with positive probability assign the same probability to this $`v`$. Raising the average log score of the thoughts therefore raises a lower bound on the marginal log score. When the bound rises, the marginal log score itself need not rise at every step.

---

## References

1. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1, 9 June 2025. Section 3 and equation (3) define prefix-matching rewards; Section 3.3 specifies the starting model and corpus; Tables 1 and 2 give the results. [Paper](https://arxiv.org/html/2506.08007v1).
2. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2, 18 March 2024. Sections 4.3–4.4 cover prediction mixing, rationale-policy feedback, the additional likelihood loss, and negative-reward suppression; Section 5.1 reports downstream scores. [Paper](https://arxiv.org/html/2403.09629v2).
3. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 camera-ready; arXiv:2510.01265v2, 1 March 2026. Section 2, equations (5)–(8), and Algorithm 1 give the reward and the update, Section 4 the scores, and “Computational Cost and FLOP Analysis of RLP” in the appendix the cost. The introduction speaks of alternating with likelihood training, unlike Section 2 and Algorithm 1; we follow the latter. [Paper](https://arxiv.org/html/2510.01265v2).

[Return to Chapter 21](../chapters/21-pretraining-distillation.md) · [English contents](../README.md)
