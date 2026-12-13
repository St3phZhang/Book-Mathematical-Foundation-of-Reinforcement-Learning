# Round 3 targeted closure review: Chapters 18–21

Reviewer: author of Chapters 15–17, with no authorship or revision role in Chapters 18–21.
Review date: 2026-12-13.
Scope: independent verification of the second-round amendments and their surrounding mathematical and teaching context.

## Decision

**No remaining critical or medium issue was found in the passages reviewed. All five distinct second-round corrections are closed.** No further required low-priority edit was identified. Chapter 19, which required no second-round amendment, remains consistent with the revised treatment of termination, sampling, and evaluation.

This is a closure review of the identified issues, not a claim that every future implementation or empirical conclusion has been independently reproduced. The RLP v2 introduction/method discrepancy remains an explicitly documented limitation of the external source.

## Independence and method

I first read the current English bodies of Chapters 18–21, including the sections adjacent to each amended passage, without consulting the second-round review. I independently checked the relevant primary sources: Quiet-STaR v2, GKD v3, Cawley–Talbot (2010), Sutton–Precup–Singh (1999), and the relevant conflicting passages of RLP v2. Only after forming an initial judgment did I read en/review/round-2/chapters-18-21.md and compare its findings and resolution table with the actual text.

The review therefore checks the implemented content rather than accepting the resolution claims alone. Two small numerical checks addressed the distinction between zero reward advantages and other gradients, and between action duration and true termination. I did not rerun the existing 33-check experiment: its code and numerical claims were unchanged by these explanatory revisions.

## Closure by finding

| Second-round finding | Current location and independent finding | Disposition |
|---|---|---|
| R2-18-01: duration and termination notation | Section 18.4 now uses $n_j$ for primitive duration; Section 18.6 reserves $d_j$ for the true-termination indicator. The text immediately before (18.15) identifies the displayed TD/GAE recursion as discounting once per turn and refers to $\gamma^{n_j}$ and within-turn discounted rewards for a primitive-time objective. | Closed. The meanings and time conventions are distinguishable before the equations are used. |
| R2-20-01: Quiet-STaR likelihood path | Section 20.6.2 explicitly describes the observed-text negative-log-likelihood term, its prediction/mixing and base-model training roles, and the separate REINFORCE feedback for thought generation. It also identifies negative-reward suppression as a v2 stability choice with possible bias. | Closed. The account matches Algorithm 1 and Section 4.4.3 of the pinned primary source. |
| R2-20-02: GKD special-case scope | Section 20.4.3 identifies (20.11) as the fully student-generated case, states its per-response and per-position reduction, and explains the more general mixture with fixed teacher or ground-truth sequences. Both cases retain the fixed-sampled-prefix differentiation convention. | Closed. The scope, reduction, and gradient convention match GKD v3 Section 3 and Algorithm 1. |
| R2-20-03 / R2-21-01: validation versus final testing | Algorithms 20.1 and 20.2 assign iterative choices to validation data. Algorithm 20.2 reserves final testing for a selected, frozen model and inference protocol. Section 21.7.3 explains selection through checkpoints, prompts, budgets, hyperparameters, and training-round choices; Algorithm 21.1 applies the same division. | Closed. The revised workflow no longer uses nominal final-test feedback to choose the next training procedure. |
| R2-21-02: zero-advantage groups | The question and answer in Section 21.9 now refer specifically to zero reward advantages. They distinguish the vanishing reward-policy term from possible KL or auxiliary gradients, while retaining the requirement to count generation and verification costs. | Closed. The claim is mathematically correct and agrees with the narrower estimator example in Section 21.4. |

## Checks of the surrounding explanations

### Chapter 18: duration, termination, and credit assignment

The amendment fits the existing derivation. The reward-to-go baseline is defined before the turn action, and the subsequent value-learning discussion separately requires an adequate state or history representation. The introduction of $n_j$ does not alter the action factorization or turn-level score-function gradient.

The optional duration discussion correctly distinguishes discounting by primitive elapsed time from dividing a loss by token length. For example, with primitive rewards $1,2$, duration $n_j=2$, discount $\gamma=0.9$, and next-decision value $3$, the accumulated reward is $1+0.9(2)=2.8$. A continuing macro-action has target $2.8+0.9^2(3)=5.23$; a true terminal action has target $2.8$. Duration controls the power of the discount, while termination removes the continuation. This small check confirms that the revised symbols encode different quantities.

The next section's GAE recursion is explicitly turn-based. Its trace parameter continues to control the mixture of decision-level returns; the chapter does not assert that trace decay and physical-time discounting are identical. The corresponding termination conventions in Chapter 19 and the collection-boundary example in Chapter 21 introduce no contradiction.

**Chapter disposition:** no remaining critical or medium issue in the revised passage or its mathematical neighborhood.

### Chapter 19: unchanged connecting material

Chapter 19 required no second-round correction. Its distinction between actual behavior probabilities, reference probabilities, and current policy probabilities remains compatible with Chapter 20's distinction between sampling a prefix and differentiating a loss at that prefix. In particular, neither chapter silently adds a score-function term merely because the training data were generated on-policy.

The treatment of true termination versus a collection boundary also remains consistent with Chapters 18 and 21. The V-trace section keeps its own explicit assumptions and actor coefficient rather than treating all sampled or clipped updates as exact trajectory-gradient estimators.

**Chapter disposition:** no newly introduced contradiction and no closure-related correction required.

### Chapter 20: objectives and gradient paths

Quiet-STaR v2's Algorithm 1 explicitly combines a likelihood-gradient contribution with a REINFORCE contribution. Section 4.4.3 discusses excluding negative rewards and acknowledges possible bias. The revised textbook passage represents both paths and does not invent a universal weighting coefficient. Its statement that the preceding frozen-predictor derivation isolates the thought-selection mechanism is appropriate: that derivation is a teaching construction, while Quiet-STaR also learns to predict from thoughts.

The adjacent RLP paragraph remains deliberately version-specific. It follows the explicit method and algorithm when describing the absence of an additional standard next-token-prediction loss, while preserving the conflicting introduction as a source limitation. The later full derivative for a parameter-dependent reward further prevents readers from interpreting reward detachment as the exact derivative of every shared-parameter objective.

For GKD, the general method's student-data fraction can range between fixed-data and student-generated training. Setting it to one yields the sampling case described by (20.11). Its per-response mean of token divergences matches the paper's sequence-divergence convention. The preceding teacher-sequence KL chain rule uses a sum over positions; the text explicitly identifies the different reduction in (20.11), so the two expressions are not presented as interchangeable. The following paragraph also states the additional distribution-dependence issue that arises if one asks for the complete derivative of an expectation under the current student.

Algorithms 20.1 and 20.2 now use validation feedback consistently. The final-test step is placed after selecting and freezing the model and inference protocol.

**Chapter disposition:** both medium issues and the GKD scope issue are closed; no remaining critical or medium issue found.

### Chapter 21: evaluation and auxiliary gradients

The validation paragraph addresses the relevant mechanism of leakage: using finite held-out outcomes to make choices can create selection bias even without backpropagating through those examples. It names the consequential choices rather than relying only on dataset labels. The adjacent paired-comparison and bootstrap discussion remains about uncertainty after a protocol has been specified; it does not authorize reuse of final-test outcomes for selection.

The revised GRPO answer is appropriately qualified. As a directed check, consider a binary policy with probability $p=\sigma(\alpha)=0.75$ and reference probability $q=0.5$. Even if every reward advantage is zero,

$$
\frac{\partial}{\partial\alpha}D_{\mathrm{KL}}(\pi_\alpha\|\pi_{\mathrm{ref}})
=p(1-p)\log\frac{p(1-q)}{q(1-p)}
=\frac{3}{16}\log 3
\approx 0.2059898041.
$$

A central finite difference agrees within $3.4\times 10^{-11}$. Thus zero reward advantages alone do not imply a zero total gradient. This is a reviewer-generated diagnostic, not an additional experiment claimed by the textbook.

The existing finite-candidate discussion explicitly limits its zero-variance construction to the standardized advantage estimator. No neighboring passage reintroduces the broader “no gradient” claim. Counting the generation and verification cost of discarded groups remains necessary regardless of which loss terms are subsequently applied.

**Chapter disposition:** the shared evaluation-protocol issue and the gradient qualification are closed.

## Primary sources used in this closure review

1. Eric Zelikman et al. *Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking*. [arXiv:2403.09629v2](https://arxiv.org/html/2403.09629v2), 18 March 2024. Algorithm 1 and Section 4.4.3 support the two training contributions and the version-specific negative-reward suppression. These claims were checked in the full primary text.

2. Rishabh Agarwal et al. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*. [arXiv:2306.13649v3](https://arxiv.org/html/2306.13649v3), 17 January 2024. Section 3 and Algorithm 1 support the length-averaged token divergence, student-data mixture, and exclusion of the sampling-distribution gradient in the stated update.

3. Gavin C. Cawley and Nicola L. C. Talbot. *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*. Journal of Machine Learning Research 11, 2079–2107, 2010. [Published paper](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf), especially Sections 4–5. This supports the selection-bias explanation; the concrete training/validation/final-test workflow is the textbook's application of that principle.

4. Richard S. Sutton, Doina Precup, and Satinder Singh. *Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning*. Artificial Intelligence 112, 181–211, 1999. [Published paper](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf). The semi-Markov construction supports discounting the continuation according to the elapsed primitive duration and accumulating rewards on the same time scale.

5. *Reinforcement as a Pretraining Objective*. [arXiv:2510.01265v2](https://arxiv.org/html/2510.01265v2), 1 March 2026. The introduction and Section 2.4 / Algorithm 1 were checked separately. They retain the discrepancy already described in the textbook; this review does not infer an unreported implementation.

## Stop rationale and retained limits

The second-round findings have concrete matching changes in the body, and the changes are supported by the pinned primary sources or by explicit textbook derivations. Their neighboring equations, examples, algorithms, and Q&A remain consistent. The two directed calculations expose no residual mathematical error. Another round of the unchanged finite-candidate experiment would not resolve a remaining risk identified here, because no such risk remains within this closure scope.

No critical or medium issue remains open from this review. The externally unresolved RLP v2 description is already visible to readers and should remain so until the authors or an authoritative implementation clarify it. This review also does not convert published empirical reports into universal guarantees, reproduce large-model experiments, or extend the previous audit to unrelated new literature. Those boundaries do not block closure of the requested second-round amendments.
