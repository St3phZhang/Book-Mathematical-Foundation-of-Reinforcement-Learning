# Independent round-2 review: Chapters 18–21

Reviewer: author of Chapters 11–14, with no authorship role in Chapters 18–21. Review date: 2026-12-13. The review used the English bodies, their complete Chinese counterparts, the original book's representative English chapters, primary publications, and the supplied experiment. The author audit and other reviewers' reports were not consulted.

## Overall assessment

The four chapters are complete, coherent textbook chapters. Their numbered derivations and all twenty exercises with solutions are retained. The equation-label sequences match the Chinese source exactly: 17 labels in Chapter 18, 18 in Chapter 19, 23 in Chapter 20, and 11 in Chapter 21. The prose develops problems, states assumptions, derives updates, works through numerical examples, and limits empirical claims appropriately. No critical mathematical error, fabricated source, or missing Chinese section was found.

Two medium-priority clarifications should be made before declaring the second round stable: distinguish validation feedback from final test evaluation across Chapters 20–21, and identify Quiet-STaR's likelihood-training component in the comparison with RLP. Three small clarifications concern notation, the scope of the GKD example, and the meaning of a zero-signal GRPO group. These do not require restructuring or adding another algorithm survey.

Severity used here: **critical** means an incorrect core result or unsupported central claim; **medium** means a material teaching or experimental-protocol omission; **low** means a localized ambiguity. No critical item was found.

## Chapter 18: Multi-turn tool-using agents

### Content, mathematics, and teaching

The chapter adequately distinguishes environment state, observation, full history, and the actual context. Its added belief-state box supplies a useful sufficient-statistic example without claiming that an arbitrary summary is sufficient. The trajectory factorization correctly assigns tool outputs to the environment kernel, and the distinction between action-loss masks and attention masks is clear.

The reward-to-go derivation conditions on the pre-decision history, so random past costs are correctly removable. The action-independent baseline remains valid even when the context is insufficient for TD prediction. The complete query example gives consistent objective, score-function, and value-function calculations: J = 0.58, the query-logit derivative is 0.048, and the post-query decision-logit derivative is 0.064. The exercise values and the query-cost threshold are correct.

The discounted starting-state objective includes the outer discount factor. The semi-Markov box also correctly discounts both rewards inside an action and the continuation according to primitive duration. Termination, collection boundaries, shared parameters, and token versus turn clipping are handled adequately.

### Actionable item

**R2-18-01 — Low: one symbol has two adjacent meanings.** Location: Section 18.4's discounting box, approximately line 237, and Section 18.6, approximately line 339. The symbol d_j first denotes a positive integer action duration, then a binary termination flag. These definitions are individually correct but make the relationship between semi-Markov discounting and turn-level GAE harder to read.

**Correction:** use a separate duration symbol, such as n_j, throughout the optional duration example, retaining d_j for the termination flag. Add a short phrase before (18.15) that this displayed recurrence uses one discount step per turn; a primitive-time formulation uses the duration-dependent discount described earlier.

### Primary-source checks

- [Search-R1, arXiv:2503.09516v4](https://arxiv.org/html/2503.09516v4), Section 3.1 and Appendix A: retrieved-token masking and multi-turn retrieval formulation support the cited statements.
- [Agent Lightning, arXiv:2508.03680v1](https://arxiv.org/html/2508.03680v1), Sections 3.1–3.3: confirms execution state versus model observation, complete-call actions, and modular credit assignment. The chapter correctly avoids treating the token factorization alone as a hierarchy.
- [Kaelbling, Littman, and Cassandra, 1998](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf), Sections 3.3–3.4: confirms the belief update and sufficient-state interpretation. The cited Cassandra-hosted URL did not load in this retrieval session; the author's MIT copy of the published article was accessible and confirms the bibliography.
- [Sutton, Precup, and Singh, 1999](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf), equations (8)–(12): supports duration-dependent continuation discount and discounted cumulative rewards.
- [Search Agent Policy Optimization, v1](https://arxiv.org/abs/2603.10069v1) and [Single-Rollout Autoregressive Policy Optimization, v4](https://arxiv.org/abs/2608.19842v4): titles, version dates, authors, and the limited capabilities stated in the reading table match their primary abstracts. The chapter makes no unsupported cross-method performance ranking.

**Disposition:** mathematically sound; one notation clarification.

## Chapter 19: Behavior policies and asynchronous systems

### Content, mathematics, and teaching

No revision-worthy defect was found. The four-policy distinction is effective. Temperature and candidate filtering are incorporated into the actual behavior distribution, and the zero-support example correctly states the information that action-ratio correction cannot recover. The trajectory ratio explicitly includes relevant sampler state and requires a shared environment.

The detached local loss has the stated negative gradient. The numerical importance-sampling example, two-step prefix-distribution counterexample, self-normalized estimator qualification, and dynamic-batch denominator examples are correct.

V-trace's recurrence, terminal and collection-boundary conditions, effective target policy, stationary/tabular scope, and separate actor coefficient are accurate. The numerical targets v_1 = v_2 = 0.75, actor coefficients 0.35 and 0.25, and the modified-trace exercise result v_1 = 0.625 are correct. The chapter explicitly avoids identifying clipped actor updates with the exact trajectory-gradient estimator.

The systems material remains tied to mathematical objects: version and cache state determine conditional sampling probabilities; queue selection changes task weights; local mean reduction can change token weights. This is sufficient coverage at this level, without needing another inventory of frameworks.

### Primary-source checks

- [IMPALA, ICML 2018](https://proceedings.mlr.press/v80/espeholt18a/espeholt18a.pdf), Section 4 and Appendix A: confirms the V-trace target, recursion, fixed-point policy, and next-state target in the actor coefficient.
- [PipelineRL, arXiv:2509.19128v1](https://arxiv.org/html/2509.19128v1), Sections 2, 5, and 5.1: supports in-flight weight updates, KV-cache effects, and the reported capped importance-weighted REINFORCE configuration. Calling this configuration V-trace would be incorrect; the chapter expressly avoids doing so.
- [Pinned RLax source](https://github.com/google-deepmind/rlax/blob/036c859d6be16659db1dce7e4381431149a8eed3/rlax/_src/vtrace.py): retrieved independently through the GitHub connector. The file exists at the stated commit; blob SHA is dcecf184182c07aca7c4c0c65ea14f5a48240a9a. Its value errors, next-state bootstrap, separate policy-gradient cap, and return fields support the source attribution. The chapter does not claim to reproduce every additional option in that implementation.

**Disposition:** no critical, medium, or required low-priority correction.

## Chapter 20: Pretraining, self-training, RL, and distillation

### Content, mathematics, and teaching

The chapter preserves the Chinese content and makes several valuable distinctions explicit. Accepted-data SFT fits a conditional distribution; it can change the task marginal as well as the response conditional. The single-task snapshot gradient identity is not extended incorrectly to multiple fixed-data epochs. The conditional EM derivation preserves the input-specific normalizer, and the two-task counterexample correctly distinguishes mean log acceptance from mean acceptance.

The sequence-distillation treatment correctly separates the population teacher distribution from a beam-search approximation. The added chain-rule discussion appropriately uses unnormalized prefix occupancy and a common ending convention. The student-prefix update is correctly presented as differentiating the local divergence while holding sampled prefixes fixed.

The RPT reward and restricted initialization claim are appropriately bounded. The predictive-gain identity, shared-parameter total derivative, cancellation of a common group baseline, and Jensen comparison are correct. RLP v2's introduction does conflict with Section 2.4 and Algorithm 1 about likelihood training; the English chapter clearly records that source limitation instead of silently resolving it. The warning against claiming unbiasedness for the entire clipped, length-normalized procedure is also justified.

### Actionable items

**R2-20-01 — Medium: Quiet-STaR's likelihood path is missing from the objective comparison.** Location: Section 20.6.2, first paragraph. The paragraph mentions REINFORCE, parallel thought generation, and the mixing head, but omits the additional negative-log-likelihood term. This matters in a chapter whose main purpose is to identify each stage's objective and gradient paths, especially immediately before the RLP discussion about the absence of a standard NTP term.

**Correction:** add two or three sentences stating that Quiet-STaR also trains its prediction/mixing components with a likelihood objective; its full procedure combines rationale-policy feedback with a prediction-learning signal. If the paragraph is expanded to describe its practical REINFORCE variant, note that v2 also suppresses negative rewards as a stability heuristic, which the paper acknowledges can introduce bias. Do not present a single undocumented coefficient choice as the paper's universal objective.

**Evidence:** [Quiet-STaR v2, Section 4.4.3](https://arxiv.org/html/2403.09629v2#S4.SS4.SSS3) explicitly describes both the likelihood term and negative-reward exclusion. No new citation is necessary because the paper is already reference [4].

**R2-20-02 — Low: identify (20.11) as the purely student-generated GKD case.** Location: Section 20.4.3. The mathematical update is correct and is already called a teaching expression. The general method in the cited paper additionally mixes fixed-data and student-generated sequences using a student-data fraction.

**Correction:** add one sentence that (20.11) corresponds to the fully on-policy choice, while general GKD can mix these prefixes with teacher-generated or ground-truth sequences; the same stop-sampling-gradient convention applies. A full additional derivation is unnecessary.

**Evidence:** [GKD v3, Section 3.1 and Algorithm 1](https://arxiv.org/html/2306.13649v3#S3.SS1) explicitly defines this mixture and the fixed-sampling convention.

**R2-20-03 — Medium, shared with Chapter 21: separate validation from final testing.** Location: Algorithm 20.2, input line and step 5, approximately lines 399–408. “Independent evaluation” is used to choose the next data distribution and update rule. Such data function as validation data after influencing those choices; they cannot also serve as an untouched final test set.

**Correction:** identify training, validation, and final test data explicitly in the algorithm. Use validation results for choosing the next round, then freeze the procedure before reporting final-test results. Add the corresponding explanation in Section 21.7.3 and Algorithm 21.1. This requires a short paragraph, not a new statistics section.

**Primary support:** Gavin C. Cawley and Nicola L. C. Talbot, [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html), JMLR 11:2079–2107, 2010, especially Sections 4–5. This is one useful addition because it directly supports the missing distinction.

### Other primary-source checks

[ReST-EM v4](https://arxiv.org/html/2312.06585v4), Section 3, confirms both the EM construction and restarting improvement from the base pretrained model. [GKD v3](https://arxiv.org/html/2306.13649v3) explicitly excludes differentiation through the student's sampling distribution. [RLP v2](https://arxiv.org/html/2510.01265v2), Section 2 and Algorithm 1, confirms shared parameters, reward detachment, corrected group mean, and thought-token clipping. Its [arXiv version record](https://arxiv.org/abs/2510.01265v2) explicitly identifies the version as ICLR 2026 camera ready. STaR's answer-conditioned rationalization and the cited sequence-distillation publication metadata were independently verified from their primary records.

**Disposition:** two medium clarifications and one small scope clarification; core derivations pass.

## Chapter 21: Experiments and evaluation

### Content, mathematics, and teaching

The experiment's reward scale is clearly separated from binary task success. Its population DPO calculation uses realizable Bradley–Terry probabilities and a complete comparison graph; neither the text nor the figure is misrepresented as a stochastic LLM training comparison. The added explanation of the disappearing constant in the regularized logit gradient is correct.

The pass@k estimator is derived correctly as an average of overlapping subset indicators. The text correctly distinguishes independence of the original samples from independence of the subsets. The two numerical pass@k examples, heterogeneous-task counterexample, paired comparison, and bootstrap sampling-unit discussion are correct. No estimator correction is needed.

An independent run of the supplied script completed all 33 checks. The maximum reported error was 1.0767720048932006e-10. Both optimization routines reproduced the printed policy to the stated precision. This confirms the chapter's stated run results; it does not validate claims beyond the enumerated experiment.

### Actionable items

**R2-21-01 — Medium:** apply the validation/final-test distinction in R2-20-03 to Section 21.7.3 and the initial line of Algorithm 21.1. Explain that selecting checkpoints, prompts, decoding budgets, or algorithms on a nominal test set makes it part of model selection.

**R2-21-02 — Low:** the Q&A question about “zero-variance GRPO groups” says they contribute no gradient. A zero standardized reward advantage removes that group’s reward-policy term; a KL or auxiliary term can still contribute.

**Correction:** change the premise to “because their reward advantages are zero,” and optionally add a sentence distinguishing other loss terms. The answer's compute-accounting conclusion is already correct.

### Primary-source checks and remaining limits

[Chen et al., arXiv:2107.03374v2](https://arxiv.org/pdf/2107.03374v2), Section 2.1 and Appendix A, supports the combinatorial estimator and its distinction from the plug-in estimator. [Snell et al., v1](https://arxiv.org/html/2408.03314v1) supports the conditional compute-allocation discussion. [Agarwal et al., v4](https://arxiv.org/abs/2108.13264v4) supports uncertainty reporting for finite evaluation runs. Efron's author, publication, volume, pages, and DOI were verified from primary publication metadata; the chapter appropriately labels its paired-problem application as the textbook's own analysis rather than attributing that precise application to Efron.

**Disposition:** estimation mathematics and reported results pass; one shared protocol clarification and one localized qualification.

## Recommended round-2 completion

Apply the two medium clarifications and the three small edits. Then have a reader who did not make those edits inspect their local context. No additional optional algorithm names, literature inventory, or large-model experiments are needed to close the issues identified here. Preserve the explicit RLP source inconsistency as an unresolved external limitation.

## Resolution after the round-1 commit

Implemented on 2026-12-13 after root confirmed round-1 commit e3b579eff6747f5148d5b39f852e19bcde844c9c. The original findings above are preserved.

| Finding | Resolution |
|---|---|
| R2-18-01 | Section 18.4 now uses n_j for primitive duration and retains d_j for termination. Section 18.6 explicitly identifies its once-per-turn discounting and points to duration-dependent discounting for a primitive-time objective. The POMDP reference now links to the accessible MIT author-hosted published article. |
| R2-20-01 | Section 20.6.2 now identifies Quiet-STaR's additional likelihood-training path and separates it from the frozen-predictor teaching derivation. A short, version-specific sentence records negative-reward suppression and its acknowledged bias. Reference [4] now identifies these supported claims. |
| R2-20-02 | Section 20.4.3 identifies (20.11) as the fully student-generated case, describes the optional mixture with fixed teacher or ground-truth data, and retains the same sampling-gradient convention. |
| R2-20-03 / R2-21-01 | Algorithms 20.1 and 20.2 now use validation tasks for iterative choices and reserve final testing for a selected, frozen procedure. Section 21.7.3 explains model-selection leakage, and Algorithm 21.1 makes the same split explicit. Cawley–Talbot (JMLR 2010) was added as Chapter 21 reference [9] and rechecked against the journal's publication record and paper. |
| R2-21-02 | The Q&A premise now refers to zero reward advantages. Its answer distinguishes the missing reward-policy term from KL or other auxiliary gradients while preserving the compute-accounting conclusion. |

Only the corresponding English chapter bodies and this review record were edited. Chapter 19 required no change. The 69 original equation labels remain in the same order, all twenty exercises remain present, and code fences remain balanced. These are local explanatory edits; the experiment code and numerical results were unchanged, so the already completed independent 33-check run was not repeated.

All review findings have now been addressed in the text. The RLP v2 introduction/method discrepancy remains explicitly documented as an external source limitation. A separate reader should confirm the revised passages in context before root closes the round.
