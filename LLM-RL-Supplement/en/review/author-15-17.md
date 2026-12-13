# Author review: Chapters 15–17

**Round:** English drafting and author self-review; independent review remains a separate stage.  
**Reviewed on:** 13 December 2026.  
**Chinese baseline:** main commit 7d8b78da44eab6eb6b2381cba2d488e8ece0ff48.  
**Style samples:** original English Chapters 2, 9, and 10, with particular attention to motivating examples, explicit objectives, baseline invariance, and the transition from equations to algorithms.

## Coverage and substantive changes

| Chapter | Completion and retained material | Main changes in the English edition | Remaining scope limits |
|---|---|---|---|
| [15](../chapters/15-reinforce-rloo-grpo.md) | Complete chapter; all 22 numbered equations, two algorithms, worked gradient/variance/group examples, four questions, five exercises and solutions, and both optional derivations retained | Added original REINFORCE, pre-LLM multi-sample baseline, and baseline-variance references. Made finite-support conditions for the sampled KL identity explicit. Explained that exact conditional KL at old prefixes does not correct prefix distributions. Rewrote derivations as connected textbook exposition | Large-model performance claims are not inferred from the finite examples. Framework-specific KL/autodiff behavior remains an implementation-dependent choice |
| [16](../chapters/16-stable-reasoning-optimization.md) | Complete chapter; all 18 numbered equations, all averaging/rate examples, two algorithms, comparison table, four questions, and five solved exercises retained | Preserved the finite-group and constant-normalization factors in Dr. GRPO; retained the filtering conditional-expectation proof and exact-IS distinction for GSPO. Clarified that a nonzero numerical stabilizer also prevents exact reward-scale invariance. Explicitly identified the missing advantage factor in one displayed SAPO gradient and derived the formula from the objective | No universal optimizer ranking is claimed. Empirical stability is recipe/model dependent; clipped and normalized surrogates are not claimed to be exact reward gradients |
| [17](../chapters/17-verifiable-rewards-and-exploration.md) | Complete chapter; all 15 numbered equations, verifier reversal, process-label variance, shaping and PUCT calculations, training interface, four questions, and five solved exercises retained | Added the connection between potential shaping and action-independent baselines, made generation-budget termination part of the boundary discussion, defined conditional entropy, and added the formal ACL publication for Math-Shepherd while retaining the exact preprint used for equation checking | A PRM score is not a proof certificate; empirical capability claims remain specific to tasks, models, and sampling budgets |

The chapters contain approximately 4,107, 3,975, and 4,365 whitespace-delimited words respectively. Equation-tag sequences match the Chinese sources exactly. The grid continues to use the source's coordinates, boundary rule, STOP convention, and explicitly declared changes to the candidate response set.

## Primary-source verification

The following records identify the evidence for the central algorithm and empirical claims. The small examples, algebraic identities, and counterexamples are independently derived teaching material.

| Chapter / claim | Primary source and exact version | Verification and attribution |
|---|---|---|
| 15 / historical REINFORCE foundation | Williams, Machine Learning 8, 229–256 (1992), [DOI](https://doi.org/10.1007/BF00992696) | Publisher identity, date, and abstract checked. The finite-response score derivation is supplied in the chapter rather than attributed to an inaccessible theorem location |
| 15 / sequence REINFORCE and RLOO | Ahmadian et al., [arXiv:2402.14740v2](https://arxiv.org/html/2402.14740v2), §§2.2–2.3 | Full-text estimator and conditional iid sampling checked; earlier Kool et al. work is explicitly cited by the paper |
| 15 / earlier multi-sample baseline | Kool, van Hoof, Welling, ICLR 2019 workshop, [author publication page](https://wouterkool.github.io/publication/buy-4-samples-free-baseline/) | Author, title, venue, date, and described multi-sample construction checked on the author's page; see access limitation below |
| 15 / variance-minimizing baselines | Greensmith, Bartlett, Baxter, [JMLR 5 (2004), 1471–1530](https://jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf), especially §5 | Journal PDF checked. Its continuing-process scope is distinguished from the chapter's finite-response scalar-baseline derivation |
| 15 / original GRPO, outcome/process variants, sampled KL | Shao et al., [arXiv:2402.03300v3](https://arxiv.org/html/2402.03300v3), §4.1 | Objective and sample expression checked. The value-versus-gradient distinction and common-support condition are stated as mathematical analysis |
| 15 / greedy baseline | Li et al., [arXiv:2310.10505v4](https://arxiv.org/html/2310.10505v4), §4.2 and Algorithm 1 | Confirmed random policy sample versus greedy baseline roles; avoided importing unsupported universal variance or speed claims |
| 15 / global-batch normalization and baseline variant | Hu, Liu, Wei, [arXiv:2501.03262v2](https://arxiv.org/html/2501.03262v2), §3 and Appendix A | Exact v2 title/date and both variants checked; the text does not claim that all variants generate only one response per prompt |
| 15, 17 / R1-Zero initialization and rule rewards | DeepSeek-AI et al., [arXiv:2501.12948v2](https://arxiv.org/html/2501.12948v2), §§2–3 | Confirmed v2 date of 4 January 2026 using the abstract-page version history; accuracy/format rewards and pretrained-base initialization checked |
| 16 / removal of response-length and group-standard-deviation normalization | Liu et al., [arXiv:2503.20783v2](https://arxiv.org/html/2503.20783v2), §§3.1–3.2 and Appendix A | Compared with the stated Dr. GRPO objective; numerical unbiasedness is qualified by the independently derived (K−1)/(KC) factor |
| 16 / DAPO components | Yu et al., [arXiv:2503.14476v1](https://arxiv.org/html/2503.14476v1), §3, Eqs. (8)–(13) | Verified group-level token denominator, asymmetric clipping, correctness filter, +1/−1 reward, soft overlength penalty, and removal of reference KL |
| 16 / response geometric-mean ratio | Zheng et al., [arXiv:2507.18071v1](https://arxiv.org/html/2507.18071v1), §4 | Verified GSPO objective and length normalization. The chapter does not repeat the paper's broad suggestion that a single-sample IS estimator is inherently invalid |
| 16 / CISPO | MiniMax, [arXiv:2506.13585v1](https://arxiv.org/html/2506.13585v1), §3.1 | Verified stopped-gradient clipping, token aggregation, and no effective lower clip in the reported experiments |
| 16 / SAPO | Gao et al., [arXiv:2511.20347v1](https://arxiv.org/html/2511.20347v1), §§3–4 | Objective Eqs. (5)–(6) include the advantage. Differentiation in the textbook retains it; source Eq. (7) omits it. Smooth gate and complete coefficient are distinguished |
| 17 / process versus outcome supervision | Lightman et al., [arXiv:2305.20050v1](https://arxiv.org/html/2305.20050v1), §§2.1, 2.5–2.6, Appendix F | Confirmed fixed generator and absence of generator RL. Binary losses in the chapter are explicitly teaching simplifications |
| 17 / automatic process labels and process PPO | Wang et al., [arXiv:2312.08935v2](https://arxiv.org/html/2312.08935v2), §§3.3–3.5; [ACL 2024 publication](https://aclanthology.org/2024.acl-long.510/) | Soft/hard estimates, reranking, and process PPO checked. Formal publication and full PDF checked; versions are identified as one work |
| 17 / potential-based shaping | Ng, Harada, Russell, ICML 1999, [author-hosted PDF](https://aima.cs.berkeley.edu/~russell/papers/icml99-shaping.pdf) | Theorem 1 and boundary conditions checked. The text gives its own finite-horizon telescoping proof |
| 17 / PUCT and search backup | Silver et al., Nature 550 (2017), [paper PDF](https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf), Methods | Verified selection rule and tree statistics. The single-agent, undiscounted terminal-reward adaptation is labeled explicitly |
| 17 / pass@k | Chen et al., [arXiv:2107.03374v2](https://arxiv.org/html/2107.03374v2), §2.1 and Appendix A | Confirmed source and estimator location; detailed derivation is delegated to Chapter 21 |
| 17 / proxy overoptimization | Gao, Schulman, Hilton, [arXiv:2210.10760v1](https://arxiv.org/html/2210.10760v1), §2.1 | Confirmed that the gold-standard reward is itself a model and experiments are synthetic |
| 17 / reasoning coverage | Yue et al., [arXiv:2504.13837v4](https://arxiv.org/html/2504.13837v4), §§3–4 | Version date 23 October 2025 and budget-dependent empirical scope checked; no universal impossibility claim adopted |

## Numerical and structural checks performed

A direct NumPy enumeration independently recovered the Chapter 15 exact gradient $(0.125,0.0625,-0.1875)$, all four baseline variances, and the expected RLOO gradient for every possible group with K=2 and K=4. Maximum absolute RLOO error was 2.8×10⁻¹⁷. The SAPO example coefficient was 0.92505109136339. These checks target the mathematical claims; they do not test large-model performance.

All 55 numbered equations retain the source order and labels. All 15 exercises retain solutions. Code fences and optional-discussion blocks are balanced. No untranslated Chinese prose remains in these chapter files.

## Access limits and unresolved evidence

The added Kool et al. 2019 historical citation is verified through the author's primary publication page, and the RLOO formula is directly checked in Ahmadian et al. 2024 and independently derived. The author's linked Google Drive PDF was unavailable to the retrieval tool, while OpenReview returned a browser-verification page. Therefore this review does **not** claim a fresh full-text inspection of the 2019 workshop PDF. No chapter-specific mathematical claim depends solely on that inaccessible PDF.

The Williams publisher page exposed metadata and the abstract but not the full article. Its role is the historical attribution of REINFORCE; the required finite-response derivation is written out in the chapter and corroborated by the accessible later primary paper.

The Nature landing page was unavailable, but the complete original AlphaGo Zero paper and Methods were accessible through the MIT-hosted PDF. No substantive search claim remains dependent on the landing page.

There are no known unresolved mathematical blockers in Chapters 15–17 after the author pass. This status is provisional until independent review; it is not an assertion that all training recipes or empirical results were reproduced.
