# Appendix D: Validation and reproducibility

Can you check the derivations in the text for yourself? Yes. The running example has only three candidate responses, so expectations can be enumerated term by term and gradients can be recomputed by finite differences. This appendix shows how to run those calculations, and how to check and rebuild the text after editing it. All commands are run from the repository root.

## D.1 Running the experiments

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

The program depends only on NumPy; `--plot` also needs Matplotlib. It downloads no model and makes no network requests. The output directory will contain `report.json`, `training.csv`, and the convergence plot `convergence.svg`.

`--check` runs 33 numerical checks. All of them pass in the [results stored in the repository](../../examples/results/report.json), with a largest absolute error of about $`1.08\times10^{-10}`$, which comes from finite differences. The checks are as follows.

| Question | Method | Chapters | Checks |
|---|---|---|---:|
| Do the probabilities, rewards, and ending rules of the three responses match the example? | Multiply token probabilities to obtain response probabilities; also test an unfinished route and text after `STOP` | 11 | 4 |
| Are the gradients of the KL-regularized objective and DPO correct? | Compare analytic gradients with central finite differences | 12, 14 | 2 |
| Is the closed-form optimal policy a stationary point of both objectives? | Evaluate both gradients at that policy | 12, 14 | 2 |
| What happens when a group baseline includes the current sample? | Enumerate all sample combinations for group sizes 2, 3, and 4, and compare with RLOO | 15 | 6 |
| How do true termination and collection cutoff affect GAE? | Use a zero and a nonzero successor value in turn | 13 | 2 |
| How does PPO clipping differ for positive and negative advantages? | Calculate the two cases separately | 13 | 2 |
| Does adding one constant to every reward in a group matter after centering? | Compare centered coefficients for two different constants | 15 | 2 |
| Are the expected return and analytic gradient of the tool example correct? | Calculate the expected return of the two-turn interaction directly, then compare with finite differences | 19 | 2 |
| Are the gradient variances under different baselines correct? | Enumerate second moments for four baselines, one of them the analytic optimum | 15 | 4 |
| Does a denominator that varies with response length change the mean update direction? | Normalize each possible batch before taking the expectation | 16 | 2 |
| Does correcting only the current action's probability ratio correct the prefix distribution? | Compare the local correction with the full-trajectory correction | 20 | 2 |
| Can mean success fall while mean log acceptance rises? | Calculate directly from the acceptance rates of two tasks | 21 | 2 |
| Is the pass@k estimator unbiased? | Enumerate the binomial distribution of the success count | 23 | 1 |

## D.2 A complete optimization example

Starting from the same reference policy, the program also runs 3,000 steps of exact KL-regularized policy optimization and 3,000 steps of population DPO. The reference distribution is $`(0.5,0.25,0.25)`$, the rewards are $`(2,1,0)`$, and the KL coefficient is 1. Both converge to the analytic optimum

```math
\pi^*=(0.7989726093,\;0.1469627985,\;0.0540645922).
```

Why do the two methods reach the same answer? The conditions here are ideal: the preference probabilities equal the population probabilities of the Bradley–Terry model, every pair of responses is compared, and the policy can represent any distribution over the three responses with all entries positive. With finite preference data or a less expressive policy, the two will generally separate. Even in this example they take different paths to the end point, as the [training record](../../examples/results/training.csv) and [convergence plot](../../examples/results/convergence.svg) show. [Chapter 22](../chapters/22-finite-experiments.md) gives the derivation and discussion.

## D.3 Checking the text

After editing the text, use the following commands to check it. Each prints its result to the terminal and exits with a nonzero status if it finds a problem.

**Structure and links.** The first script checks chapters, numbering, citations, and local links in the English edition. The second compares the sections, displayed formulas, numbering, exercises, references, and tables of the two editions. The third checks the number of cells in every table row.

```bash
python3 LLM-RL-Supplement/scripts/check_english_edition.py
python3 LLM-RL-Supplement/scripts/check_chinese_sync.py
python3 LLM-RL-Supplement/scripts/check_markdown_tables.py
```

**Formula syntax.** This check needs Node.js and KaTeX. The script compiles each formula and flags notation that GitHub does not support.

```bash
npm install --prefix /tmp/llm-rl-md-tools --no-audit --no-fund katex@0.19.1
node LLM-RL-Supplement/scripts/check_math.cjs --language cn \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
node LLM-RL-Supplement/scripts/check_math.cjs --language en \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
```

Successful compilation shows only that a formula can be displayed; whether it is correct still has to be checked by derivation and example.

**Chapter examples.** Besides the 33 checks in D.1, three scripts that use only the standard library check finite examples found throughout the chapters.

```bash
python3 LLM-RL-Supplement/scripts/check_pedagogy_examples.py
python3 LLM-RL-Supplement/scripts/check_recheck_examples.py
python3 LLM-RL-Supplement/scripts/check_chapter_examples.py
```

The first calculates the prefix KL, the bias of value bootstrapping, the derivative of an importance-weighted KL, filtering with finitely many candidates, the gradient on accepted data, the EM lower bound, and the first updates of RL and DPO. The second calculates the performance-difference identity, the effect of $`\beta`$ in DPO, the IPO cross term, the two-sample standardized gradient, reward shaping under truncation, a counterexample in which the baseline is fitted to the same data, V-trace clipping, and distillation after retokenization. The third runs the scripts in [`scripts/chapter_examples/`](../../scripts/chapter_examples/) one by one. They check numbers in the theorems, examples, and exercises of Chapters 12–23 and Appendices F and G; the opening lines of each script state what it covers.

## D.4 Rebuilding the figures and the continuous edition

One script draws the figures in the text. There are 25 sets: 13 are the maps at the beginning of the chapters, and the other 12 accompany derivations and examples. The Chinese and English versions of each set are produced together. It needs Matplotlib and the Noto Sans CJK SC font.

```bash
python3 LLM-RL-Supplement/examples/figures/make_figures.py
```

The continuous edition combines the chapter files and appendices, turning links between them into jumps within the document.

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language en \
  --output /tmp/llm-rl-supplement-en.md \
  --revision main
```

Use `--language cn` for the Chinese edition. `--revision` sets the version that code and image links point to. The chapter files are the source text, so please do not edit the combined file directly.

## D.5 What has not been reproduced

This supplement runs only the small calculations above; it trains no real language model. The model performance figures quoted in the text come from the original papers or official reports and were not reproduced on the same hardware and data. The course projects in Chapter 23 are exercises for the reader and have no ready-made results.

Records of the writing and checking process are kept in [a fixed version of the repository](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/1fe13736df0d3858ccce77b954c44172607cdf63/LLM-RL-Supplement).

[English contents](../README.md) · [Source guide](source-guide.md)
