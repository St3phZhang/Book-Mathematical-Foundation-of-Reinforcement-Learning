# Round 2 independent review: English Chapters 11–14

**Reviewer:** author of English Chapters 15–17, with no authorship of Chapters 11–14.
**Review date:** 13 December 2026.
**Scope:** the four English chapter files, their complete Chinese counterparts, representative original English Chapters 2, 9, and 10, and the primary sources identified below. The author report for Chapters 11–14 and other reviewers' findings were not consulted. No chapter text was edited during this review.

## Overall decision

All four chapters are complete, coherent textbook chapters. **No blocking or major mathematical, pedagogical, or source-support defect was found.** Their retained derivations, examples, algorithms, questions, and exercises provide enough substance for their stated learning objectives. The two requested minor edits below improve first-use terminology and one bibliographic locator; they do not require changing any objective or result.

The transition from language generation to rewards, local policy optimization, and direct preference objectives is well developed. Repeated material is usually a necessary bridge: Chapter 11 introduces the score-function identity, Chapter 12 adds a parameter-dependent KL reward, Chapter 13 explains the frozen-reward local update, and Chapter 14 reuses the same regularized optimum to derive a different fitting procedure. That progression is not redundant survey writing.

## Chapter-level assessment

| Chapter | Completeness and teaching assessment | Mathematical assessment | Source assessment | Decision |
|---|---|---|---|---|
| 11 | All 18 numbered equations, the prefix-tree example, training-stage map, tensor/mask discussion, REINFORCE algorithm, four questions, and four solved exercises are retained. The motivation and worked examples suit readers of the original book. | The finite EOS/truncation sample space, likelihood versus matching-reward counterexample, response and token parameterizations, gradient signs, and length-reduction distinction are correct. | The pipeline sources and RPT source are real and support the limited claims made. Williams is used for historical attribution while the estimator is derived in the chapter. | Pass; one minor terminology edit. |
| 12 | All 12 numbered equations, both numerical examples, global-optimality proof, token-KL discussion, reward-construction algorithm, four questions, and five solved exercises are retained. The comparison between reward and value models is particularly useful. | Reward identifiability, fixed-temperature scaling, finite-support assumptions, global KL proof, random-length chain rule, parameter-dependent-return cancellation, and soft Bellman recursion are correct. | Original paired-comparison attribution and foundational regularized-MDP coverage have been added appropriately. Empirical overoptimization and judge-bias claims are qualified and linked to primary studies. | Pass; no key omission or required correction. |
| 13 | All 20 numbered equations, GAE derivation and boundary discussion, trust-region calculation, complete clipped-PPO calculation, full training loop, five questions, and five solved exercises are retained. | Correctly distinguishes advantage-value bias from policy-gradient bias, full-response IS from the old-prefix surrogate, and clipping from a hard trust region. The added performance-difference identity and Fisher derivation are valid under the stated conditions. | GAE, TRPO, PPO, and InstructGPT are the appropriate core primary sources. The exact PPO PDF is usable and correctly distinguished from the incomplete experimental HTML. | Pass; no key omission or required correction. |
| 14 | All 18 numbered equations, DPO derivation, IPO population argument, KTO update, ORPO/SimPO examples, four algorithms, five questions, and six solved exercises are retained. Its optional reading route prevents the variants from obscuring DPO's main argument. | Support/connectivity conditions, relative-margin limitation, IPO symmetry and support, detached KTO reference point, normalized ORPO score, SimPO margin, and the full online-sampling derivative are all correct. | The named objectives match the pinned primary papers. Empirical claims are kept separate from universal mathematical statements. One locator slightly overstates which numbered DPO equations contain the gradient. | Pass; one minor reference-locator edit. |

## Specific findings and proposed changes

### R2-11-01 — Minor: expand RLP at its first appearance

**Location:** Chapter 11, Section 11.6, final row of the training-stage table, and the paragraph after the pipeline diagram.

RPT has been expanded earlier in Section 11.4.3. RLP first appears beside it without expansion. The glossary and Chapter 20 supply the name, but a reader following the introductory chapter alone has no immediate way to distinguish the two abbreviations.

**Suggested change:** write “RPT and RLP (*Reinforcement as a Pretraining Objective*)” at first occurrence, with a direct link to Chapter 20's RLP subsection if convenient. No additional exposition or bibliography padding is needed. The current table's high-level description is accurate.

**Severity rationale:** a first-use terminology issue, not an omitted principle or unsupported algorithm description.

### R2-14-01 — Minor: make the DPO gradient locator exact

**Location:** Chapter 14, References, item 1.

The reference says equations (4)–(7) develop the reward parameterization, loss, and gradient. In the pinned [DPO v3](https://arxiv.org/html/2305.18290v3), equations (4)–(7) give the optimum, reward parameterization, preference probability, and DPO loss. The gradient appears in the unnumbered display immediately after equation (7), and its derivation is in Appendix A.4.

**Suggested change:** “Sections 3–5 and Appendices A.1–A.4; equations (4)–(7) give the reward parameterization and loss, and the display following equation (7) and Appendix A.4 give the gradient.”

**Severity rationale:** the cited paper fully supports the chapter's correct gradient; only the pinpoint description needs adjustment.

## Checks of the most consequential mathematical points

### Chapter 11

The three-response policy gives success probability $0.75$. Direct softmax differentiation gives $(0.125,0.0625,-0.1875)$, whose components sum to zero. The separate prefix parameterization gives $-1/16$ and $1/6$, correctly explained as coordinate-dependent gradients.

The complete response space explicitly includes budget-truncated outcomes without an invented EOS probability. This closes a common normalization gap in language-model MDP presentations.

For parameter-independent reward on the fixed response space, dividing each response's score sum by its own length indeed estimates the gradient of $\mathbb E[R/T]$. The text does not incorrectly extend this identity to arbitrary baseline-subtracted or parameter-dependent rewards.

### Chapter 12

Independent numerical recomputation gives:

- $Z=4.624098506580086$.
- $\pi^*=(0.7989726093006057,0.14696279851039795,0.05406459218899647)$.
- Expected reward $1.7449080171116091$.
- KL $0.21362658264230228$.
- Regularized objective $1.5312814344693069=\log Z$.

These agree with the chapter to the displayed precision. The prefix-tree solution agrees with the response solution.

The differentiation box includes both the distribution derivative and the derivative of the log ratio before invoking the zero-score expectation. It therefore justifies its stopped-return estimator instead of assuming that all parameter-dependent rewards can be detached.

The soft Bellman construction correctly uses task reward plus the next *regularized* value. It does not double-count the current KL cost. The caveat about freely selectable response distributions versus stochastic environment trajectories is necessary and correctly placed.

### Chapter 13

The finite-horizon mixture weights yield the displayed GAE recursion. The optional value-error decomposition, including the nonzero boundary term, was independently checked algebraically and with nontrivial values of $\gamma$, $\lambda$, and boundary error; numerical discrepancy was below $6\times10^{-17}$.

The performance-difference identity uses exact old-policy advantages, fixed reward, and new-policy trajectories. Its transition to the old-visitation surrogate is explained rather than silently equated.

The Bernoulli trust-region example has actual old-to-new KL $0.004991688821646436$, consistent with the quadratic budget $0.005$. The three-response PPO example gives actual reference KL $0.03276909051147414$ and regularized objective $1.4172309094885258$, as stated. The piecewise clipping cases and all exercise values are correct.

### Chapter 14

The DPO probability-reward mapping is explicitly a parameterization, not an assumption that the current model is already optimal. The two distributions with identical $A:C$ ratios correctly show underidentification by one preference pair without claiming that a particular gradient step must follow that path.

The IPO square-loss argument includes the behavior-distribution support condition from Theorem 2 and the iid/symmetry requirements behind Proposition 3. As an independent check, a nonuniform three-response behavior distribution with cyclic complementary preferences gives the same additive difference between the sampled and population squared losses for three distinct score vectors, including the target scores. Thus the derivation does not secretly rely on Bradley–Terry transitivity.

KTO's loss is a bounded sigmoid utility, not negative log-sigmoid; its reference-point approximation is correctly described as biased and detached. ORPO uses geometric-mean scores rather than normalized response probabilities, while SimPO's margin is correctly described as a soft-loss design rather than a hard guarantee.

Independent numerical values are DPO loss $0.4054651081$, the exercise IPO probability $0.6224593312$, ORPO comparison loss $0.3184537311$, and SimPO example loss $0.6443966601$. All match.

## Primary-source verification

The following is a claim-to-source record, not a recommendation to add all these links again to the chapters.

| Chapter(s) | Claim or mechanism checked | Primary source and inspected version | Result |
|---|---|---|---|
| 11 | Conventional pretraining and iterative SFT/rejection-sampling/DPO stages | [Grattafiori et al., Llama 3, v3, 23 November 2024](https://arxiv.org/html/2407.21783v3), Sections 3–4 | Supports the pipeline illustration; the chapter does not attribute PPO to Llama 3. |
| 11–13 | SFT, comparison reward modeling, PPO-RLHF, PPO-ptx | [Ouyang et al., InstructGPT, v1](https://arxiv.org/html/2203.02155v1), Sections 3.1, 3.5 and Appendix C.4 | Matches the mechanisms cited. |
| 11 | Distinct R1-Zero and cold-start R1 arrangements | [DeepSeek-R1, v2, 4 January 2026](https://arxiv.org/html/2501.12948v2) | Supports the limited pipeline distinction. |
| 11 | Policy-generated prediction reward differs from maximum likelihood | [Dong et al., RPT, v1, 9 June 2025](https://arxiv.org/html/2506.08007v1), Section 3 and Appendix A | Supports the research connection; the two-token counterexample remains explicitly a teaching construction. |
| 11 | REINFORCE historical attribution | [Williams, 1992](https://doi.org/10.1007/BF00992696) | Publisher identity and metadata verified; full publisher text unavailable in this review. |
| 12 | Original paired-comparison model | [Bradley and Terry, Biometrika 39(3–4), 324–345, 1952](https://academic.oup.com/biomet/article-abstract/39/3-4/324/326091?login=false) | Publisher title, authors, pages and DOI verified; full article is access-restricted. The chapter gives a self-contained derivation, also supported by the accessible DPO paper. |
| 12, 14 | KL optimum, reward reparameterization, preference likelihood | [Rafailov et al., DPO v3, 29 July 2024](https://arxiv.org/html/2305.18290v3), Sections 3–4 and Appendix A | Correct; locator edit R2-14-01 is sufficient. |
| 12 | Regularized Bellman recursion | [Geist et al., ICML 2019](https://proceedings.mlr.press/v97/geist19a/geist19a.pdf); [Xie et al., XPO v1](https://arxiv.org/html/2405.21046v1), Appendix C.4 | Supports the general construction; the chapter labels its finite-horizon specialization. |
| 12 | Reward overoptimization | [Gao et al., ICML 2023](https://proceedings.mlr.press/v202/gao23h.html) | The chapter correctly limits the empirical evidence to the failure mode and identifies the synthetic gold/proxy setting. |
| 12 | Supervised constitutional revision and AI-feedback RL | [Bai et al., Constitutional AI v1](https://arxiv.org/html/2212.08073v1), Sections 1.2, 3–4 | Correctly separates stages. |
| 12 | Canonical and direct RLAIF, position bias | [Lee et al., RLAIF v3](https://arxiv.org/html/2309.00267v3), Sections 2.1–2.2 | Matches both the mechanism and the position-reversal control. |
| 12 | Position and verbosity biases | [Zheng et al., NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html) | Primary study supports the qualified statement. |
| 13 | GAE, conditional accuracy, bias and variance | [Schulman et al., GAE v6, 20 October 2018](https://arxiv.org/html/1506.02438v6), Section 3 | Correct. The chapter's $\gamma=1$ default and outer-discount caveat prevent an objective ambiguity. |
| 13 | Surrogate, practical average constraint, Fisher approximation | [Schulman et al., TRPO v5, 20 April 2017](https://arxiv.org/html/1502.05477v5), Sections 3–6 and Appendix C | Correctly qualifies practical versus ideal improvement claims. |
| 13 | Clipped surrogate and repeated minibatch updates | [Schulman et al., PPO v2, 28 August 2017](https://arxiv.org/pdf/1707.06347v2), Sections 2–5 | Objective and interpretation match. |
| 14 | IPO objective, support, sampled square loss | [Azar et al., v2, 22 November 2023](https://arxiv.org/html/2310.12036v2), Theorem 2, Proposition 3 | Full conditions are retained. |
| 14 | KTO loss and biased detached reference point | [Ethayarajh et al., v3, 3 September 2024](https://arxiv.org/html/2402.01306v3), Section 4.1 | Matches the pinned version. A later [v5, 8 September 2026](https://arxiv.org/html/2402.01306v5) was also checked: its equation (8), stopped reference-point gradient, and mismatched-data construction retain these mechanisms. |
| 14 | ORPO normalized likelihood and odds loss | [Hong et al., v2, 14 March 2024](https://arxiv.org/html/2403.07691v2), Sections 4.1–4.3 | Matches. The chapter usefully corrects the paper's informal probability/odds interpretation instead of reproducing it uncritically. |
| 14 | SimPO length normalization and target margin | [Meng et al., v2](https://arxiv.org/html/2405.14734v2), Section 2, equations (4)–(6) | Matches, with cautious statements about length effects and generation metrics. |
| 14 | Stop gradients through online sampling and annotation | [Guo et al., OAIF v2, 29 February 2024](https://arxiv.org/html/2402.04792v2), Section 3 | Explicitly stated in the source. |
| 14 | Iterative model-generated comparisons | [Yuan et al., Self-Rewarding v3, 28 March 2025](https://arxiv.org/html/2401.10020v3), Sections 2.2–2.4 | Supports the mechanism; chapter avoids extrapolating the limited experiments into a general improvement guarantee. |
| 14 | Classification and generation need separate evaluation | [Tang et al., v1](https://arxiv.org/html/2405.08448v1), Sections 5–7 | Correctly scoped as experimental motivation rather than a universal ranking. |

## Remaining limits and disposition

The Williams and Bradley–Terry publisher full texts were not available. Their bibliographic identities were verified, and none of the chapter's substantive calculations depends on an inaccessible empirical assertion. This access limit should remain in the review record; it does not leave a mathematical gap in these chapters.

The linked official ORPO and SimPO repositories were not used to claim an exact current implementation default. The chapter explicitly presents its own masks and aggregation conventions. No model training or large-model empirical reproduction was attempted or is implied by this textual review.

After the two minor edits, a targeted reread of those locations is sufficient. The review provides no basis for adding more named algorithms, enlarging these chapters, or reopening their derivations without a concrete new issue.

## Resolution after the Round 1 submission

**Applied and rechecked on 13 December 2026**, after Round 1 commit `e3b579eff6747f5148d5b39f852e19bcde844c9c`:

- **R2-11-01 resolved:** the first RLP occurrence in Section 11.6 now gives *Reinforcement as a Pretraining Objective*. The existing forward reference to Chapter 20 continues to supply the detailed treatment.
- **R2-14-01 resolved:** reference 1 now distinguishes DPO equations (4)–(7), which give the parameterization and loss, from the unnumbered gradient display after equation (7) and its derivation in Appendix A.4.

Both amended locations were reread against the findings above. These changes leave no outstanding required correction from this independent review. Chapter 14 continues to use **KTO v3 as its fixed teaching version**; the v5 check above is a later-version cross-check and does not replace that version or its source locators. The historical full-text access limitations remain as recorded above.
