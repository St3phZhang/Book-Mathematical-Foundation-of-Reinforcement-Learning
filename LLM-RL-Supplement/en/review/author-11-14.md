# Authoring and source audit: Chapters 11–14

**Round:** 1, complete English drafting and author verification.  
**Date:** 2026-12-13.  
**Chinese baseline:** fork main at `7d8b78da44eab6eb6b2381cba2d488e8ece0ff48`.  
**Scope:** the four corresponding files in `en/chapters/`. No Chinese chapter text was edited by this author.

## Editorial method and completeness

The complete Chinese source chapters and notation appendix were read. Original-book English samples were taken from Chapter 2's motivating grid examples, Chapter 9's policy-representation and objective discussion, and Chapter 10's elementary actor–critic and baseline-invariance sections. The English chapters retain the source's progression from a concrete question to definitions, derivation, a grid calculation, an algorithm, questions, and exercises. Optional proofs remain in collapsible sections. The wording is newly composed English, rather than sentence-by-sentence literal translation.

All **68 original numbered equations** are retained with the same labels and order. All **20 exercises and their solution outlines** are retained: 4 in Chapter 11, 5 in Chapter 12, 5 in Chapter 13, and 6 in Chapter 14. All source algorithms, numerical examples, tables, and substantive qualifications are present. The two Chapter 11 diagrams were translated. A mechanical check found no Chinese characters in these four English chapter files.

| Chapter | Content sufficiency and main changes | Citation work | Remaining limitation at author review |
|---|---|---|---|
| 11 | Full token-MDP and contextual-bandit bridge; EOS/truncation sample space; NTP/SFT versus sampled matching reward; complete score-function and softmax derivations; masks and aggregation. Explicitly states that per-response division by length estimates an `E[R/T]` gradient under fixed-support, parameter-independent terminal rewards. | Verified Llama 3 v3, InstructGPT v1, R1 v2, Williams 1992, and RPT v1. R1's 2025 first release is distinguished from the checked January 2026 revision. | The grid is deliberately finite; Transformer architecture and corpus engineering are outside this chapter's learning goals. |
| 12 | Preserved BT likelihood, identifiability, cyclic-preference counterexample, RM/critic distinction, KL optimum and global proof, variable-length chain rule, total-derivative cancellation, and soft Bellman example. Added the positive-strength form of the original BT model and specified a shared deterministic truncation rule for the KL chain rule. | Added Bradley–Terry 1952, Geist–Scherrer–Pietquin 2019, Gao–Schulman–Hilton 2023, and Zheng et al. 2023. Each supports a concrete existing claim. Retained the RLHF, DPO, XPO, Constitutional AI, and RLAIF sources. | BT historical metadata were checked at the publisher; the publisher's full article is access-limited. The logistic formula is directly checked in DPO and fully derived here. No access to that historical full text is claimed. |
| 13 | Preserved the finite-horizon GAE derivation, value-error boundary term, surrogate gradient, Fisher approximation, clipping cases, numeric PPO example, and full RLHF pseudocode. Added a short telescoping performance-difference identity to explain exactly which visitation distribution the local surrogate freezes. Explicitly limits this identity to fixed rewards. | Checked GAE v6 §3, TRPO v5 §§3–6/Appendix C, PPO v2 PDF §§2–5, and InstructGPT v1 §3.5/Appendix C.4. Used the PPO PDF because the v2 HTML omits the paper body. | No blanket monotonic-improvement guarantee is made for implemented TRPO/PPO. The pseudocode is a declared teaching variant, not a framework reproduction. |
| 14 | Preserved complete DPO derivation, realizability/support conditions, gradient and nonidentification example; IPO objective and proof; KTO; ORPO; SimPO; online derivative; algorithms and all six exercises. Reorganized IPO's optional proof to distinguish unsorted candidate pairs from observed preferred/dispreferred pairs. Added the tie-handling condition and clarified that SimPO's margin is a smooth-loss parameter, not a hard constraint. | Verified each named method against its primary paper. In particular, checked IPO Theorem 2/Proposition 3, KTO §4.1 and its biased detached batch reference point, ORPO's averaged-log score, SimPO equations (4)–(6), and OAIF's explicit stop-gradient description. | Official implementation links are reading aids; no current implementation commit or default configuration is claimed verified. Reference-free and length-averaged objectives are not claimed equivalent to original DPO. |

The derivative and probability calculations are teaching derivations. Empirical claims are scoped to the cited reports; no method is ranked as universally superior.

## Claim-to-source verification

The chapter reference lists contain the complete bibliographic entries. These are the key evidence targets used in this author audit.

| Claim or mechanism | Primary source and checked version | Evidence checked |
|---|---|---|
| Pretraining, SFT, reward modeling, and iterative post-training are distinct stages | [Llama 3](https://arxiv.org/html/2407.21783v3), arXiv v3, 2024 | §§3–4, especially §4.1.6 |
| Demonstration → reward model → PPO, plus pretraining-loss mixing | [InstructGPT](https://arxiv.org/html/2203.02155v1), arXiv v1, 2022 | §3, equation (2), Appendix C.4 |
| R1-Zero versus cold-start R1 and distillation | [DeepSeek-R1](https://arxiv.org/html/2501.12948v2), arXiv v2, 2026 | §§2–3, Appendix B.3 |
| REINFORCE provenance | [Williams](https://doi.org/10.1007/BF00992696), published 1992 | Publisher title, author, volume/pages and algorithm description; chapter derivation is explicit |
| Prediction reward in reinforcement pretraining | [RPT](https://arxiv.org/html/2506.08007v1), arXiv v1, 2025 | §§2–3; only the task/objective distinction is used in Chapter 11 |
| Original paired-comparison model | [Bradley and Terry](https://doi.org/10.1093/biomet/39.3-4.324), published 1952 | Publisher metadata; response-model equation corroborated in DPO §3 |
| KL optimum, reward reparameterization, and DPO | [DPO](https://arxiv.org/html/2305.18290v3), arXiv v3, 2024 | §§3–5, Appendices A.1–A.4 |
| KL-regularized sequential control | [XPO](https://arxiv.org/html/2405.21046v1), arXiv v1, 2024; [Geist et al.](https://proceedings.mlr.press/v97/geist19a/geist19a.pdf), ICML 2019 | XPO §2/Appendix C.4; regularized Bellman operators in Geist et al. §§2–3 |
| Reward-model optimization can worsen an independent reward criterion | [Gao et al.](https://proceedings.mlr.press/v202/gao23h.html), ICML 2023 | Explicit synthetic gold-model/proxy-model experimental scope |
| AI critiques and revisions versus AI-feedback RL | [Constitutional AI](https://arxiv.org/html/2212.08073v1), arXiv v1, 2022 | §1.2 and §§3–4 |
| Canonical and direct AI-feedback RL | [RLAIF vs. RLHF](https://arxiv.org/html/2309.00267v3), arXiv v3, 2024 | §§2.1–2.2, including position bias and direct scoring |
| Position and verbosity bias in model judging | [Zheng et al.](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html), NeurIPS 2023 | Published paper's stated bias categories; no numerical bias rate is claimed |
| GAE and the difference between advantage bias and gradient bias | [GAE](https://arxiv.org/html/1506.02438v6), arXiv v6, 2018 | §3, equations (16)–(18) |
| Local surrogate, KL constraint, and natural-gradient approximation | [TRPO](https://arxiv.org/html/1502.05477v5), arXiv v5, 2017 | §§3–6, Appendix C |
| PPO clipping and its surrogate lower-bound scope | [PPO](https://arxiv.org/pdf/1707.06347v2), arXiv v2, 2017 | Equations (6)–(9), Algorithm 1; PDF full text |
| IPO's behavioral win-rate objective and sampled square loss | [Azar et al.](https://arxiv.org/html/2310.12036v2), arXiv v2, 2023 | §5, Theorem 2, Proposition 3, equations (13)–(17) |
| KTO's unpaired utility loss and biased reference-point estimator | [KTO](https://arxiv.org/html/2402.01306v3), arXiv v3, 2024 | §4.1, equation (8), “KL Estimate” |
| ORPO uses a length-normalized score inside odds | [ORPO](https://arxiv.org/html/2403.07691v2), arXiv v2, 2024 | §§4.1–4.2, equations (3)–(7); the chapter corrects the probabilistic interpretation of that score |
| SimPO uses average log probability and a margin | [SimPO](https://arxiv.org/html/2405.14734v2), arXiv v2, 2024 | §2, equations (4)–(6) |
| Online direct preference fitting stops gradients through sampling and annotation | [OAIF](https://arxiv.org/html/2402.04792v2), arXiv v2, 2024 | §3 “Gradient computation” and Algorithm 1 |
| Iterative self-produced feedback | [Self-Rewarding Language Models](https://arxiv.org/html/2401.10020v3), arXiv v3, 2025 | §§2.2–2.4 |
| Classification performance and generation performance should be assessed separately | [Tang et al.](https://arxiv.org/html/2405.08448v1), arXiv v1, 2024 | §§5–7; conclusions kept within their empirical scope |

## Numerical and structural checks

A local Python calculation independently recomputed the principal finite examples:

- Chapter 12: $Z=4.624098506580086$, optimum $(0.7989726093,0.1469627985,0.0540645922)$, expected reward $1.7449080171$, KL $0.2136265826$, and objective $1.5312814345=\log Z$.
- Chapter 13: GAE at $\lambda=0.5$ is $(0.5,0.4,0.2)$; the enumerated clipped PPO objective is $0.1375$.
- Chapter 14: the example DPO margin is $\log2$, with loss $0.4054651081$. A separate three-candidate calculation with cyclic preferences checked that the two IPO population square losses differ by a parameter-independent constant for three distinct log-score vectors (agreement within $10^{-12}$).
- Equation-label preservation: Chapter 11, 18/18; Chapter 12, 12/12; Chapter 13, 20/20; Chapter 14, 18/18.
- English file word counts at the end of authoring, including formulas, tables, and code as whitespace-delimited tokens: 3,465; 3,494; 3,562; 4,392. These are descriptive counts, not a quality metric.

This is an author audit. Independent chapter review is a separate later round; this record does not claim that it has already occurred.
