# Appendix D: Validation and reproducibility

The experiments in this supplement are small mathematical experiments. They use a finite response space so that expectations can be evaluated exactly and gradients can be checked independently by finite differences. This makes the assumptions visible and the calculations reproducible.

## D.1 Running the experiment

From the repository root:

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

The script uses NumPy; Matplotlib is needed only for `--plot`. It does not download a model or contact an inference service. Its outputs are `report.json`, `training.csv`, and, with plotting enabled, `convergence.svg`.

The English-edition preparation reran the shared program on 2026-12-13. All **33 numerical checks passed**. The largest absolute discrepancy was approximately $`1.08\times10^{-10}`$. The [recorded numerical report](../../examples/results/report.json) contains the individual values, and [Chapter 21](../chapters/21-experiments-and-evaluation.md) develops their interpretation.

The adoption-led revision reran the same 33 checks on 2026-12-14 and independently calculated 13 additional examples from the revised chapters. All passed. The [revision verification record](../../review/adoption-verification-2026-12-14.json) records the checks, including a finite-difference comparison for the local OPD gradient; the [independent review record](../../review/adoption-review-2026-12-14.md) separates numerical verification from source and editorial review.

| Mathematical question | Independent numerical comparison |
|---|---|
| Do the three candidate probabilities and ending rules match the stated example? | Reconstruct the three probabilities from fixed token factors; separately check an unfinished route and text after STOP. |
| Are the KL-regularized and DPO gradients correct? | Compare analytic expressions with central finite differences. |
| Do the closed-form policy weights solve the regularized objective? | Evaluate the stationary condition at the analytic optimum. |
| What happens when a group baseline includes the current sample? | Enumerate every candidate group for several group sizes. |
| How do termination and collection truncation affect GAE? | Use distinct successor-value conditions. |
| Does PPO clipping depend on the advantage sign? | Evaluate positive- and negative-advantage cases separately. |
| Does a common reward offset survive group centering? | Compute centered coefficients before and after the offset. |
| Is the analytic tool-query gradient consistent with expected utility? | Compare finite differences of the expected query utility with the analytic gradient. |
| Do the stated baseline variances agree with direct calculation? | Enumerate second moments for four specified baselines, including the analytically derived optimum. |
| Can a random length denominator change a mean update direction? | Normalize each possible batch before taking its expectation. |
| Does a local ratio correct a prefix distribution? | Compare local and full-trajectory changes of measure. |
| Do two acceptance-based objectives weight tasks identically? | Compare mean log acceptance with arithmetic mean success. |
| Is the finite-sample pass@k estimator unbiased? | Enumerate the binomial success-count distribution. |

Passing these checks supports the expressions used in the finite examples. It does not remove the assumptions from the mathematical arguments.

## D.2 A complete optimization example

The program also runs 3,000 steps of exact KL-regularized policy optimization and 3,000 steps of population DPO. The reference distribution is $`(0.5,0.25,0.25)`$, rewards are $`(2,1,0)`$, and the KL coefficient is 1. Both procedures approach the analytic optimum

```math
\pi^*=(0.7989726093,\;0.1469627985,\;0.0540645922).
```

The preference probabilities are exact Bradley–Terry population probabilities on a complete comparison graph. The policy can represent any interior distribution on the three candidates. These assumptions are essential to the agreement. The result does not imply identical optimization trajectories, finite-data behavior, or large-model performance.

See the [training record](../../examples/results/training.csv) and [convergence figure](../../examples/results/convergence.svg). Both editions use the same code and numerical outputs.

## D.3 Checking the Markdown edition

Run the structural check from the repository root:

```bash
python3 LLM-RL-Supplement/scripts/check_english_edition.py
```

It checks that Chapters 11–21 are present, that exercise and algorithm identifiers remain represented except for explicitly recorded curriculum changes, that numbered citations resolve, and that local links resolve. The 2026-12-14 adoption revision retires four equation identifiers and one algorithm identifier in Chapter 14 after replacing its variant catalogue, and moves ten Chapter 20 research equations to Appendix E. The checker reports these declarations rather than requiring the English curriculum to mirror the earlier Chinese edition. It also checks for unbalanced optional-reading blocks, repeated equation identifiers, and unexpected Chinese prose in English chapters.

The revised English edition has **56 exercises**: four in Chapter 11, seven in Chapter 14, and five in each other chapter. The earlier source had 55. Identifier checks establish inventory only; independent review examines the actual questions and solutions.

Earlier mathematical syntax checks used KaTeX 0.16.22; the bilingual pedagogy revision uses KaTeX 0.19.1. The version is recorded with each run. Parsing can identify malformed commands or delimiters, but cannot establish a theorem's correctness. Similarly, file-link checks do not guarantee that every online source remains available or that every Markdown reader renders Mermaid diagrams and optional-reading blocks identically.

Live GitHub inspection during the second pedagogy revision found formulas that passed KaTeX but failed on the published page: GitHub rejected the `operatorname` macro, and Markdown interfered with a few inline expressions. The revision uses equivalent supported notation and protects the affected inline expressions with GitHub's documented delimiters. The checker now recognizes those delimiters and flags the observed macro incompatibility. A further live check found mislaid numbered formulas and consumed TeX escapes in dollar-delimited display blocks. The maintained files therefore use [GitHub math fences](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions) and explicit visible equation numbers. Mathematical optional discussions are displayed explicitly because the live GitHub renderer left math fences inside HTML disclosure elements as source code. The numbering inventory is still checked, and the display expressions were compared before and after this formatting conversion. The [review report](../../review/pedagogy-review-2026-12-14.md) distinguishes mathematical compilation from actual webpage inspection; neither check alone proves portability to every renderer.

The syntax check can be repeated with a separately installed KaTeX package:

```bash
npm install --prefix /tmp/llm-rl-md-tools --no-audit --no-fund katex@0.19.1
node LLM-RL-Supplement/scripts/check_math.cjs \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
```

The bilingual pedagogy review also checks the Chinese canonical files and table cell counts:

```bash
node LLM-RL-Supplement/scripts/check_math.cjs --language cn \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
python3 LLM-RL-Supplement/scripts/check_markdown_tables.py
python3 LLM-RL-Supplement/scripts/check_pedagogy_examples.py
```

The last script independently calculates the added prefix-KL, bootstrap-bias, importance-weighted KL differentiation, finite-proposal filtering, accepted-data gradient, EM-bound, and first-update examples. Its finite differences and enumerations complement the existing 33 checks. The [pedagogy review](../../review/pedagogy-review-2026-12-14.md) records the actual round-specific results and limits. Chinese equation (14.19), the chosen-response likelihood anchor, corresponds to English equation (14.13); the integrity checker records that mapping explicitly.

The subsequent independent recheck adds a standard-library script for eight further finite-example families:

```bash
python3 LLM-RL-Supplement/scripts/check_recheck_examples.py
```

It enumerates the performance-difference identity, DPO coefficient example, IPO cross-term identity, two-sample standardized gradient, shaping under truncation, a data-dependent baseline counterexample, V-trace caps, and retokenized distillation. The [round-specific records](../../review/independent-recheck-2026-12-14/README.md) distinguish these numerical checks from full-chapter audits and anonymous comparisons.

The [review directory](../review/README.md) records the actual checks and independent reviews for the published revision. Any counts there apply to the specified revision rather than all future edits.

## D.4 Rebuilding the continuous edition

The chapter files and appendices are the maintained sources. To rebuild the complete English Markdown file:

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language en \
  --output /tmp/llm-rl-supplement-en.md \
  --revision main
```

Use `--language cn` for the Chinese edition. The default remains `cn` for compatibility with existing commands. The script refuses to build an edition missing one of Chapters 11–21. Mathematical expressions and code blocks are protected while links are rewritten.

## D.5 What has not been reproduced

No full-scale language-model pretraining, RLHF, reasoning-RL, or tool-agent training has been run as part of this edition. The cited papers' performance claims have been checked against their primary reports, not reproduced on matching hardware and datasets. The optional experimental projects in Chapter 21 are proposed exercises, not completed results.

The independent reviews address mathematics, pedagogy, English, coverage, and source support. They are AI-assisted editorial reviews and do not amount to external peer review or endorsement by the original book's author.

[English contents](../README.md) · [Source guide](source-guide.md)
