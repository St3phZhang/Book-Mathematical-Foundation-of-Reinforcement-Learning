# English edition: chapter review and revision record

**Date:** 13 December 2026.  
**Chinese source baseline:** [`7d8b78da44eab6eb6b2381cba2d488e8ece0ff48`](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/commit/7d8b78da44eab6eb6b2381cba2d488e8ece0ff48).  
**Original-book baseline:** [`05c6c971818c1bb44ad9638b22bab12a35a976c3`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3).

This record accompanies the complete English text. The Chinese edition and its historical review material have moved to `cn/`; the original chapter text is retained, with location-dependent links adjusted. Shared experiments remain under `LLM-RL-Supplement/examples/`.

## 1. Review organization

Three subagents authored Chapters 11–14, 15–17, and 18–21 respectively. They read the complete Chinese source and representative passages from original English Chapters 2, 9, and 10. The coordinating editor prepared the appendices, reading routes, bilingual navigation, and build and verification utilities.

Independent reviewers were assigned to chapters they had not authored: the author of 15–17 reviews 11–14; the author of 11–14 reviews 18–21; the author of 18–21 reviews 15–17 and the appendices. Initial independent findings are formed from the chapter text and primary sources before reading the corresponding author's self-review. The review is a content and source audit, not a claimed blind experiment or an acceptance-probability estimate.

## 2. Chapter-level authoring changes

| Chapter | Content and teaching changes | Sources added or clarified | Remaining qualification |
|---|---|---|---|
| 11 | Retained the prefix tree, all objectives and derivations, algorithm, Q&A, and four solved exercises. Clarified finite generation outcomes and the objective implied by response-length weighting. | Training pipelines are attributed separately to Llama 3, InstructGPT, and DeepSeek-R1; REINFORCE has its original attribution. | The three-response space is a finite teaching task. |
| 12 | Retained preference likelihood, KL optimum, global proof, chain rule, and soft Bellman derivation. Added positive-strength interpretation of paired comparisons. | Bradley–Terry 1952; Geist et al. 2019; direct evidence on reward overoptimization and judge bias. | Historical publisher metadata was accessible even where a full article was not. Mathematical claims have accessible supporting sources and self-contained derivations. |
| 13 | Retained finite-horizon GAE, value-error boundary terms, trust-region approximation, PPO examples, and the full RLHF interface. Added a short performance-difference derivation to explain the frozen prefix distribution. | Original GAE/TRPO/PPO and InstructGPT versions checked against the corresponding formulas. | PPO clipping is a surrogate, with no hard KL or monotonic-improvement guarantee. |
| 14 | Retained the full DPO derivation and exercises. Clarified symmetric pair sampling and ties in IPO, the KTO reference estimate, ORPO scores, and SimPO's soft margin. | Exact primary versions of DPO, IPO, KTO, ORPO, SimPO, and online-feedback papers. | Equivalence claims retain support, coverage, model, and optimization assumptions. |
| 15 | Retained baseline proofs, explicit variance calculations, leave-one-out expectations, sampled-KL analysis, algorithms, and solved exercises. Added common-support conditions. | Williams 1992; Kool et al. 2019 historical multi-sample baseline; Greensmith et al. 2004 variance analysis. | The two historical-source access limitations are recorded in the detailed audit. |
| 16 | Retained the random-denominator counterexample, Dr. GRPO factor, DAPO filtering analysis, GSPO distinction, and CISPO/SAPO derivatives. Clarified the effect of a nonzero numerical stabilizer. | Checked the original Dr. GRPO, DAPO, GSPO, MiniMax-M1, and Soft Adaptive Policy Optimization definitions. | Recent empirical results are recipe-specific; the textbook retains the advantage factor when differentiating SAPO. |
| 17 | Retained verifier error, process-label uncertainty, shaping proof, exploration, and PUCT calculations. Added the connection between shaping and a state baseline. | Formal ACL publication for Math-Shepherd, alongside the checked preprint; primary shaping and search sources. | A process score is not a proof certificate, and finite-budget coverage is not a universal capability claim. |
| 18 | Retained trajectory factorization, tool masks, reward-to-go, query-cost gradients, turn advantages, algorithm, and exercises. Added a belief-state bridge and explicit temporal-abstraction context. | POMDP and semi-Markov foundations; exact agent papers; ambiguous SAPO abbreviations expanded. | A compressed context need not be a sufficient history. |
| 19 | Retained exact trajectory IS, prefix-distribution counterexample, V-trace, asynchronous collection, and global token weighting. | IMPALA and nucleus sampling checked; RLax implementation pinned to a specific commit. | A V-trace actor coefficient is not an unbiased full-trajectory policy gradient. |
| 20 | Retained the normalized acceptance/EM derivation, filtering example, distillation gradients, and RPT/Quiet-STaR/RLP analysis. Added original sequence-distillation support. | Fixed the previously floating historical-paper versions or formal publication links. | RLP v2's introduction and stated algorithm are inconsistent about a standard likelihood term; the text follows the method and records the discrepancy. |
| 21 | Retained the executable experiment, exact-gradient checks, pass@$k$ derivation, budget comparisons, and experimental exercises. | Primary evaluation sources and the actual shared numerical output. | Full-scale language-model experiments have not been reproduced. |

Detailed author audits: [11–14](author-11-14.md), [15–17](author-15-17.md), [18–21](author-18-21.md).

## 3. Revision rounds

### Round 1: complete English draft and author review

The first checkpoint contains the full English chapters, preserved Chinese edition, four English appendices, navigation, a continuous reading edition, and author/source audits. Independent review is a separate stage; this checkpoint does not claim that it has already finished.

The shared numerical program was rerun: all 33 checks passed, with maximum absolute discrepancy approximately $1.08\times10^{-10}$. The new structural check verifies chapter presence, exercise and equation identifiers, citation closure, and local navigation. Mathematical syntax is compiled separately with KaTeX.

The completed first draft preserves **192 numbered source equations and all 55 exercises with solutions**. Its canonical English chapters, appendices, and contents contain **1,706 mathematical snippets**, all of which compiled with KaTeX 0.16.22. The chapter text contains about **42,900 whitespace-delimited tokens**, including formulas, tables, code, and references; this is a descriptive count rather than a quality score.

Subsequent independent findings and their resolutions are recorded below as they are completed.

## 4. Evidence limits

The RLP v2 introduction mentions interleaving standard likelihood training, whereas its method explicitly excludes a standard next-token loss and Algorithm 1 updates thought-token log probabilities. The English chapter follows the specified method and does not infer an undocumented training configuration. This inconsistency cannot be resolved from that paper alone.

Full text was unavailable for several historical references during retrieval: the Bradley–Terry publisher page, the Williams publisher page, and the original Kool workshop PDF. Their identities and historical relevance were checked through publisher or author pages, and no core derivation is supported solely by an inaccessible source. The detailed records identify the accessible primary papers used for the formulas instead.

The reviews and numerical tests do not establish large-model performance or reproduce the cited training runs. They are AI-assisted editorial verification, with the scope and assumptions stated in the text.

[English contents](../README.md) · [Source guide](../appendices/source-guide.md) · [Validation and reproducibility](../appendices/validation-and-reproducibility.md)
