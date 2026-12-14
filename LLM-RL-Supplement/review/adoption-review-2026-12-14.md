# Independent review and verification — adoption-led English revision

Baseline: main at 7648a555538a8f60c07734e14244b797d001ee46.
Scope: English Chapters 11–21, appendices, continuous edition and replacement coverage audit.
Date: 2026-12-14 (Australia/Sydney).

## Round 1: researched revision

Three independent research groups checked model adoption before editing Chapters
11–14, 15–17 and 18–19. The parent agent edited Chapters 20–21, reconciled the
curriculum, and maintained appendices and the source ledger.

The [replacement audit](coverage-and-literature-audit-2026-12-14.md) records the
decisions, supported by the [model evidence ledger](model-training-evidence-2026-12-14.md).
This round was published to the fork's main branch as
[`71c45f9`](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/commit/71c45f9370c2bd095cec3406c705676a49e3122b).
A separate, fresh set of reviewers then examined the completed text. The
findings below were corrected and returned to the originating reviewers for
closure before the final revision was submitted.

## Declared inventory changes

- Chapter 14 removes long non-core variant equations, reuses 14.13 for the
  adopted DPO/chosen-NLL objective, and renumbers the online-sampling derivative
  to 14.14. IDs 14.15–14.18 are retired. Exercise 14.4 is refocused and Exercise
  14.7 is added; the old variant-template Algorithm 14.4 is retired after the
  remaining algorithms are renumbered. Historical review notes retain their old IDs.
- Optional Chapter 20 research equations 20.12–20.21 move to Appendix E with
  their identifiers preserved. Chapter 20 now teaches expert consolidation
  through new equations 20.23–20.28.
- The integrity checker records these explicit changes and checks citation
  closure in the new appendix. The reading-edition builder includes Appendix E.

## Independent review

Three reviewers who had not edited the chapters independently read the text,
checked primary sources, and recalculated selected examples. Their reports
retain the original findings and append the subsequent closure decisions.

| Review | Scope | Final disposition |
|---|---|---|
| [Preference and feedback](adoption-independent/preference.md) | Chapters 11–14; selected adoption and objective boundaries in 15–16 | Passed; one clarification closed |
| [Reasoning, agents and systems](adoption-independent/reasoning-agent.md) | Chapters 15–19; group estimators, adopted updates, curricula, agent gradients and partial rollout | Passed; one clarification closed |
| [Pipeline, distillation and evaluation](adoption-independent/pipeline-evaluation.md) | Chapters 20–21, appendices, audit and evidence ledger | Passed; two factual/attribution issues and one stale cross-reference closed |

### Findings and corrections

| Finding | Correction | Closure |
|---|---|---|
| The Chapter 14 teaching objective could imply identical DPO and chosen-NLL masks in Llama 3 | Explicitly permits independent masks and states that a common mask is a teaching simplification, not a disclosed production detail | Confirmed by preference reviewer |
| The Chapter 19 partial-rollout timing example could imply updating on an incomplete GRPO group | Defines the four durations as independently admissible, complete prompt groups; explicitly excludes updating on three members of a single four-response group | Confirmed by reasoning/agent reviewer |
| The R1 distillation row overgeneralized the data producer and student initialization | Specifies reuse of the curated reasoning/non-reasoning SFT mixture, first-stage RL and V3 data sources, and the Llama-3.3-70B-Instruct initialization; adds the Nature publication alongside the checked expanded technical version | Confirmed by pipeline reviewer |
| The evidence ledger conflated the K3 and M4 sampled-token OPD denominators | Preserves K3's stopped-gradient current-student notation and M4's recorded rollout-policy notation separately; leaves undisclosed K3 scoring-time details unresolved | Confirmed by pipeline reviewer |
| The glossary retained a removed Chapter 18 SAPO reference | Keeps the Chapter 16 Soft Adaptive Policy Optimization entry and removes the stale attribution | Confirmed by pipeline reviewer |

All five findings are closed. No reviewer requested another mandatory algorithm
chapter or an expanded list of named research variants.

### The five requested acceptance criteria

| Criterion | Final judgment and supporting change |
|---|---|
| Coverage of methods actually adopted by important models | The public core is covered: SFT and data selection, reward/AI feedback, PPO and DPO, grouped reasoning RL, task curricula, environment interaction, asynchronous collection, and specialist-to-generalist distillation. Closed-model optimizer details remain explicitly undisclosed. |
| Proportionate treatment of low-impact variants | Long KTO/ORPO/SimPO derivations were removed; IPO is a short theoretical contrast; ReMax/REINFORCE++ and V-trace are optional. RPT/Quiet-STaR/RLP moved to Appendix E. GSPO/CISPO/SAPO remain representative adopted choices rather than universal defaults. |
| Principles, conditions and limitations | New sections derive feedback interfaces, chosen-NLL anchoring, curriculum probabilities, orchestrator gradients, queue bias and local OPD gradients, with numerical examples and stated support, sampling and differentiation assumptions. |
| Chapter length and boundaries | Chapters 12/17 separate feedback construction from its use; 15/16 separate baselines from update geometry; 18/19 separate agent objectives from collection systems; 20/21 separate training composition from evaluation. Chapter 14 falls from 4,437 to 3,952 whitespace tokens after final clarification. Appendix E is explicitly optional. |
| Primary and formal sources | Adoption claims link to official reports or engineering articles with version/section locators; original algorithm papers support derivations. A formal publication is preferred when available, while a versioned technical report is retained when its detailed appendix supplies the actual claim. |

Counts above are mechanical Markdown whitespace counts, including equations,
tables and references. They measure relative editorial scope, not running-prose
word counts. The independent reports state their own sampling and source-access
limits; passing this review does not reconstruct undisclosed model recipes.

## Verification

The [machine-readable verification record](adoption-verification-2026-12-14.json)
contains individual results and fingerprints of the checked English sources.

| Check | Result |
|---|---|
| Existing finite-grid numerical suite | 33/33 passed; largest absolute error approximately 1.08e-10 |
| Additional teaching-example calculations | 13/13 passed, including OPD finite differences, clipping, the Kimi log normalizer, all three curriculum bands, PARL time, queue proportions and evaluation probabilities |
| English structural inventory | 11 chapters and 56 exercises; declared equation/algorithm migrations, citation closure and local links passed |
| Mathematical syntax | All 1,758 expressions in canonical English chapters, appendices and contents parsed with KaTeX 0.16.22; the duplicate continuous edition is excluded from this count |
| Continuous edition | Rebuilt from current chapters and appendices; an independent rebuild matches byte for byte |
| Review navigation and source hygiene | Current review links resolve locally; no internal retrieval-tool citation identifiers remain in the new evidence/audit/review files |
| Scope and whitespace | Chinese sources are unchanged against the starting main commit; git diff whitespace checks pass |

The shared numerical suite is reproducible with
`python3 LLM-RL-Supplement/examples/toy_text_grid.py --check`.
Structural, math-syntax and continuous-edition commands are documented in
[Appendix D](../en/appendices/validation-and-reproducibility.md).
The additional checks are independent scalar calculations, not an LLM training
run. No vendor performance, stability or acceleration claim was reproduced.

## Follow-up on the published revision

A bounded follow-up started from published commit `7a3d74b936731c24f13e641afed26d789da4aa1d`.
Two new reviewers checked adoption boundaries and semantic references after the
curriculum cuts. They found no new core-method gap. Two minor navigation issues
were corrected, together with the current-review entry points and source-guide
mapping; both reviewers confirmed the relevant changes. The [follow-up record](adoption-followup-2026-12-14.md)
and its verification file record this later pass separately. The numerical and
syntax results above remain the historical record of the preceding revision.
