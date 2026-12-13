# Round 3 targeted closing review: Chapters 15–17 and Appendices A–D

Date: 2026-12-13. Reviewer: the agent that authored Chapters 11–14 and independently reviewed Chapters 18–21. I did not write or revise Chapters 15–17 or the four appendices.

## Scope and method

This review examines the current, stable Round 2 text. I first read Chapters 15–17 and all four English appendices, inspected the complete `examples/toy_text_grid.py` implementation and the structural, mathematical-syntax, and continuous-edition scripts, and checked the relevant primary-source passages. Only after forming that assessment did I read `en/review/round-2/chapters-15-17-and-appendices.md` and its resolution record. I also compared Appendix A's new duration and termination symbols directly with Chapter 18.

The purpose was to determine whether the recorded issues are actually resolved and whether their corrections introduce a new mathematical, algorithmic, or documentation problem. I did not repeat the full numerical experiments, expand the algorithm coverage, or edit any chapter, appendix, script, or git state.

**Decision: all four Round 2 findings are closed. No remaining critical or medium-severity issue was found in the reviewed material. No further revision is required by this targeted review.**

## Independent closure assessment

| Finding | Current text and independent verification | Decision |
|---|---|---|
| **R2-16-01 — finite-budget DAPO update** | Algorithm 16.1 applies action and overlength masks before deciding whether an update is possible. An empty retained buffer and a nonempty buffer with no valid action tokens both skip the optimizer update. A nonempty partial buffer uses actual valid-token counts in the stated aggregation domains; empty domains are omitted before division. The generation record includes discarded groups, retention, and budget exhaustion. The following paragraph identifies the finite budget and empty-buffer behavior as teaching additions and requires an explicit continuation, stopping, or task-selection rule. These branches address both division by zero and use of the target buffer size as a false denominator. | **Closed.** The all-success case in Exercise 16.5 now has defined behavior. |
| **R2-D-01 — claims made for the numerical checks** | Appendix D.1 now describes fixed-factor reconstruction of the three candidate probabilities plus separate ending-rule checks; finite differences of expected query utility against the analytic gradient; and second moments at four specified baselines, including the analytically derived optimum. These descriptions match `check_assertions()` exactly at the affected points. The appendix no longer attributes general token-tree enumeration, trajectory-score enumeration, or numerical optimization of the baseline to these assertions. | **Closed.** Documentation scope matches executable evidence. |
| **R2-16-02 — SAPO formula location** | Section 16.6.2 names the omitted advantage in the cited v1 paper's equation (7), relates the textbook derivative to objective equations (5)–(6), and notes the advantage-bearing general gradient in equation (15). I opened the versioned original and verified all four locations. Differentiating the displayed sigmoid surrogate with a detached advantage gives the chapter's coefficient `4 v (1-v) rho A`. The paragraph correctly distinguishes attenuation of the gate from behavior of the full coefficient. | **Closed.** The source discrepancy and the mathematical correction are precise. |
| **R2-17-01 — PUCT initialization** | Section 17.7 applies the zero-count convention to any expanded node, explicitly including newly expanded internal nodes. The highest-prior first edge and fixed equal-prior tie rule resolve the zero exploration numerator. The surrounding definitions initialize unvisited values, define expansion and backup, and restrict the example to an undiscounted single-agent setting. | **Closed.** The convention is usable throughout the tree. |

The source-guide link to Chapter 21's references, already marked closed in Round 2, still resolves conceptually to its current `References` heading. There is no reopened finding.

## Additional consistency checks

### Chapter 15

The chapter continues to distinguish a response policy gradient from an implemented surrogate. The independent-sample condition in RLOO, the `(K-1)/K` factor for a self-inclusive mean, the limitations introduced by random standardization, and the stopped-baseline convention remain consistent. The finite-response variance calculation states the score-norm weighting needed for the optimal scalar baseline.

The sampled-KL discussion also keeps the essential distinctions: expectation of the sampled value, differentiation with fixed samples, and the derivative of an expectation whose sampling distribution changes. Under the stated common-support assumption, the direct derivative and the missing sampling-score term are mathematically correct. No new correction is needed here.

### Appendix A and Chapter 18

Appendix A.2 defines `n_j` as the primitive duration of turn action `j` and `d_j` as the true episode-termination indicator. Chapter 18.4 uses `gamma^{n_j}` and the matching discounted intra-turn reward sum. Chapter 18.6 uses `d_j` in the termination mask and explicitly declares that its displayed TD/GAE recurrences discount once per turn. The names and meanings agree; the glossary does not conflate duration, termination, token averaging, or temporal discounting.

### Appendices B and C

The algorithm map points to the corresponding mathematical treatment and preserves the distinctions among an objective, a reward source, an estimator, an update, and inference-time search. The source guide continues to distinguish primary-method claims, reported experiments, and the supplement's own derivations. Its version explanations and evidence limitations are appropriate. Neither appendix needs to duplicate the chapter bibliographies or add algorithm names to satisfy the current learning goals.

### Appendix D and the actual assertions

I read the complete assertion function rather than relying on the description of its output. In particular:

- `sequence_probability_product` compares three fixed products with the reference distribution. The unfinished-route and post-STOP checks are separate parser/reward assertions.
- `two_turn_agent_gradient` applies central finite differences to `agent_return` and compares with `(0.048, 0.064)`.
- The four `baseline_trace_variance_b...` assertions evaluate the specified baselines `0`, `0.75`, `0.65`, and `2`. The analytically optimal choice is supplied; the script does not search for it.
- The remaining table rows correspond to the stated gradient, stationarity, group enumeration, GAE, signed clipping, centering, random-denominator, change-of-measure, acceptance-objective, and binomial pass-at-k checks.

The function defines 33 checks with the present loop ranges. Appendix D treats the recorded maximum discrepancy as a result of the earlier recorded run, not as a fresh result of this closing review. Its separate 3,000-update optimization description matches the implementation and explicitly retains the population-preference, finite-policy, and representability assumptions. Its structural and syntax checks are described as integrity and parsing checks rather than mathematical proofs. The documented continuous-edition options match the builder.

## Primary sources reopened for the targeted review

| Source | Passage checked and resulting limit |
|---|---|
| Qiying Yu et al., [*DAPO: An Open-Source LLM Reinforcement Learning System at Scale*, arXiv:2503.14476v1](https://arxiv.org/html/2503.14476v1), 2025 | Section 3, equations (8)–(11), and Algorithm 1 support the retained-group criterion, token denominator, and collection procedure. The textbook correctly labels its finite-budget fallback as an addition rather than an exact transcription of the paper. |
| Chang Gao et al., [*Soft Adaptive Policy Optimization*, arXiv:2511.20347v1](https://arxiv.org/html/2511.20347v1), 2025 | Equations (5)–(8) and (15)–(19) confirm the stated objective, the local omission in (7), the general gradient, and the assumptions behind the sequence-gate approximation. The chapter avoids upgrading that approximation into a general equivalence. |
| David Silver et al., [*Mastering the game of Go without human knowledge*, Nature 550, 354–359](https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf), 2017, DOI [10.1038/nature24270](https://doi.org/10.1038/nature24270) | The Methods search algorithm defines the prior, visit count, value sum, mean value, selection, zero-initialized outgoing edges, expansion, backup, and final visit-count distribution. The chapter's highest-prior tie convention and single-agent adaptation are explicit teaching choices; it does not claim to reproduce the full Go system. |

## Stopping basis and evidence limits

The previously identified medium-severity defects are resolved by the exact changes they required. The two low-severity precision issues are also resolved. The changed passages agree with their surrounding definitions, the source-specific formula locations, and the implementation they describe. This targeted pass found no new problem that would justify another revision or another full numerical run.

The review establishes consistency of the current textbook text, its finite examples, and the inspected public primary sources. It does not reproduce full-model performance, validate a production DAPO/PUCT implementation, guarantee that future paper revisions or external links remain unchanged, or constitute external human peer review. Within that scope, the material is ready for the next publication checkpoint.
