# Round 3 targeted final review: English Chapters 11–14

**Reviewer:** the author of Chapters 18–21, with no authorship or revision role in Chapters 11–14.
**Date:** 13 December 2026.
**Scope:** the current English chapter texts, their curricular connections, the two revised Round 2 locations, and the primary-source passages needed to check those locations and IPO's conditions. No chapter, navigation file, executable code, or git state was changed.

## Decision

**No remaining critical, high, or medium-severity mathematical, pedagogical, or content-completeness issue was identified.** The chapters supply the prerequisites and intermediate arguments needed to move from next-token likelihood to response rewards, regularized policy optimization, PPO, and direct preference fitting.

The two Round 2 changes are present. The RLP expansion is correct. The DPO bibliography now locates the main-text gradient correctly. One **new low-severity source-precision issue** remains: the same bibliography also cites Appendix A.4 without noting that its displayed formulas contain sign inconsistencies in the pinned DPO v3 itself. The textbook's derivative is correct and has a matching primary-source expression in Section 4. A small bibliographic clarification would close this issue; no change to the chapter's loss, gradient, numerical example, or algorithm is warranted.

## Independence and review order

I first read all four current English chapters, formed an independent assessment of their assumptions and mathematical transitions, and reopened the relevant DPO, IPO, and RLP primary sources. Only afterward did I read `en/review/round-2/chapters-11-14.md` and its resolution section. I did not use the previous review to select the mathematical conclusions of this pass.

This was a targeted final review, not another complete empirical reproduction. I did not repeat the shared 33-check suite or add tests. I checked algebra from the displayed objectives, inspected the source locators, and compared the revised prose with its surrounding assumptions. A targeted comparison with the Chinese Chapter 11 confirmed that its four exercises are the source chapter's four exercises; no fifth exercise is missing.

## Curricular and mathematical checks

| Transition or condition | Current location | Independent assessment |
|---|---|---|
| Dataset likelihood to sampled-action learning | 11.4–11.5 | Teacher forcing specifies where both the prefix and target token come from. Cross-entropy is decomposed into data entropy plus data-to-model KL. The two-token matching-reward counterexample gives a different optimum, followed by a response-level score-function derivation. The distinction does not depend on which gradient optimizer is used. |
| Finite generation and support | 11.3, 11.5; 12.4; 14.2 | EOS-terminated and budget-truncated outcomes form the finite sample space. Only sampled actions contribute probability factors, and an artificial EOS is not inserted. Positive probabilities, finite rewards, and positive reference support are specified where logarithms and the closed-form optimum require them. The infinite-space extension is not asserted without integrability or a finite partition function. |
| Action masks and stopping | 11.7; Algorithms 11.1, 13.1, 14.1 | Prompt tokens, padding, and environmental observations are separated from generated actions. EOS is treated consistently as a generated decision. The PPO text distinguishes genuine task termination from an artificial boundary that requires bootstrapping. |
| Reward model to regularized optimization | 12.2–12.4 | Bradley–Terry is identified as a statistical model. Reward offsets, comparison-graph connectivity, fixed-temperature reward scale, and cyclic preferences are explained. Reward and value models have distinct targets. The KL optimum is derived and then proved globally by a nonnegative-KL decomposition. |
| Response KL to token rewards | 12.5 | The chain rule uses current-policy prefix occupancy, including its subprobability mass at later times. Negative sampled log ratios are distinguished from nonnegative expected KL. The derivative of the policy-dependent sampled reward is included before the zero-score cancellation justifies detachment at the on-policy point. |
| Regularized rewards to PPO | 12.8; 13.1–13.4 | The old sampling policy, fixed reference, reward model, and value snapshot are not conflated. KL rewards are frozen for the round; the text explicitly limits later minibatch optimization to a local construction. GAE's derivation separates numerical advantage error from policy-gradient bias and states the terminal and segment-boundary conditions. |
| Old-prefix distribution and importance sampling | 13.4–13.6 | The complete-response product ratio is separated from a single-token ratio. The latter corrects the next action conditional on an old prefix, not the probability of reaching it. The performance-difference identity uses new-policy trajectories before motivating the old-visitation approximation. Clipping is neither exact trajectory IS nor a hard constraint on every policy ratio. |
| Length and averaging weights | 11.7.2; 13.6; 14.3, 14.5, 14.7 | Per-response averaging is connected to the stated terminal-reward objective only under the explicit fixed-space and parameter-independent-reward assumptions. Random batch token counts are not treated as harmless constants in expectation. Original DPO and IPO retain complete-response log probabilities; ORPO and SimPO introduce different length-normalized scores and objectives deliberately. |
| KL optimum to DPO | 14.2–14.4 | The reward-policy relation is a parameterization, not an assertion that the current policy is already optimal. Same-input cancellation, Bradley–Terry representability, reference coverage, comparison connectivity, expressiveness, and statistical approximation are stated. A single preferred/dispreferred margin is correctly distinguished from control of the entire response distribution. |
| IPO population and sampled objectives | 14.5.1 | The behavior distribution is defined. Independent draws from the same distribution and complementary reversed preferences justify the cross-term equality; the half-margin follows from sorting the pair. Recovery of the entire unique policy additionally requires equal behavior/reference support and optimization over that support. The text explicitly withholds conclusions for unobserved responses or arbitrary pair-selection rules. |
| Fixed versus online preference fitting | 14.8 | Candidate generation, labeling, and fitting are separate operations. The full derivative includes the sampling-score terms, while the teaching online-DPO update deliberately stops those paths. Reference updates and changing evaluators are discussed separately. |

The main teaching progression is complete. Reusing the score-function identity in Chapter 13 and the KL optimum in Chapter 14 supplies a needed connection to the new algorithms. The optional route through the preference extensions prevents those variants from obscuring the core DPO argument. No additional named method or longer literature list is needed to close the stated learning goals.

## Source checks performed in this round

| Source reopened | Exact identity and locator | Result |
|---|---|---|
| [RLP v2](https://arxiv.org/html/2510.01265v2) | *RLP: Reinforcement as a Pretraining Objective*, 1 March 2026, title and introductory method description | Chapter 11.6 now gives the exact paper title expansion. Its broad placement as a research objective is appropriate; detailed method and evidence limitations remain in Chapter 20. |
| [DPO v3 HTML](https://arxiv.org/html/2305.18290v3) and [same-version PDF](https://arxiv.org/pdf/2305.18290v3) | 29 July 2024; Section 4, equation (7) and the following unnumbered gradient; Appendix A.4, printed page 17 | The main-text gradient supports textbook equation (14.7). The PDF confirms that Appendix A.4's sign inconsistencies are present in the cited paper, rather than arising only from HTML conversion. See R3-14-01 below. |
| [IPO v2](https://arxiv.org/html/2310.12036v2) | *A General Theoretical Paradigm to Understand Learning from Human Preferences*, 22 November 2023; Theorem 2, Proposition 3, equations (13)–(17) | The current equality-of-support condition matches Theorem 2. The independent-draw and symmetry assumptions, equality up to a policy-independent constant, and sampled half-margin match the population argument. |

## Round 2 closure and newly identified precision issue

| Item | Current disposition |
|---|---|
| R2-11-01: first-use RLP expansion | **Closed.** Section 11.6 now uses *Reinforcement as a Pretraining Objective*. The existing Chapter 20 forward reference supplies the detailed discussion. |
| R2-14-01: DPO gradient location | **Original locator error closed.** Equations (4)–(7) are now described as the parameterization and loss, and the unnumbered display after equation (7) is correctly identified as the main-text gradient. The separate Appendix A.4 caveat below was not identified in Round 2. |
| R3-14-01: unqualified Appendix A.4 support | **Low severity; clarification recommended.** The bibliography should use the Section 4 gradient as the authoritative matching display and either omit Appendix A.4 from that pinpoint claim or note its sign inconsistencies. The textbook formula requires no correction. |

### R3-14-01: evidence and minimal resolution

For the chapter's preferred-minus-dispreferred margin $h$, differentiating $-\log\sigma(\beta h)$ gives $-\beta\sigma(-\beta h)\nabla h$. This agrees with the DPO paper's Section 4 display. In its Appendix A.4, equation (21) reverses the order inside the sigmoid, and the final displayed derivative uses the opposite sigmoid argument while retaining the preferred-minus-dispreferred score difference. The same expressions appear in the pinned PDF on printed page 17. They do not consistently differentiate the main loss.

This is a primary-source limitation, not an error in the supplement's derivation. A minimal reference clarification is: “Equations (4)–(7) give the reward parameterization and loss; the unnumbered display following equation (7) gives the gradient used here. Appendix A.4 contains sign inconsistencies, so the chapter differentiates the stated loss directly.” The original source should not be treated as internally consistent merely because a correct main-text formula is available.

## Evidence limits retained

The previous review verified the publisher identities and metadata for Williams (1992) and Bradley–Terry (1952) but could not access their complete publisher texts. This pass does not remove or reclassify that limitation. The chapter calculations remain self-contained and accessible modern primary sources support the relevant formulas; this is not a claim of full-text verification of the two historical publications.

The ORPO and SimPO repository links are not evidence that every current implementation uses the teaching masks and reductions. The chapters already state that boundary. No large-model training or empirical reproduction was undertaken in this review. RLP's previously documented internal wording conflict is outside these introductory chapters' detailed scope and remains an unresolved source limitation in Chapter 20.

## Stopping basis

The requested foundations, support assumptions, weighting conventions, and local-versus-exact distinctions are explicit and internally consistent. The Round 2 corrections are present. There is no remaining critical or medium-severity item requiring another derivation or experiment. Resolving the single low-severity bibliography caveat and rereading that sentence is sufficient; extending the review with new algorithm names, repeated numerical suites, or general rewriting would not address an identified risk.

## Final closure after the source clarification

**13 December 2026, following the findings above:** the lead agent independently checked the source discrepancy and revised Chapter 14 reference [1]. I then reread only that final bibliographic entry and Section 14.3, as requested.

**R3-14-01 is closed.** The bibliography now identifies the unnumbered gradient following equation (7) in Section 4 as the matching source, explicitly records Appendix A.4's sign inconsistencies in the same-version PDF on printed page 17, and links both versioned formats. Section 14.3 still obtains $-\beta\sigma(-\beta h_\theta)\nabla h_\theta$ by directly differentiating the stated loss. Its mathematics and interpretation are unchanged and agree with the specified main-text source.

The clarification resolves the supplement's citation ambiguity; it does not claim to repair the external paper. The earlier findings and evidence limitations remain above in their original review order. There are now no open required corrections from this targeted final review, including no critical, high, medium, or low-severity item. No additional full review or numerical test was performed.
