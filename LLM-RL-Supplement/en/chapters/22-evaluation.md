# Chapter 22: Evaluating Actual Language Models

> Chapter 21 could enumerate every outcome, so its answers were computed. An actual model has far too many possible responses to enumerate. We can only sample, and every number carries its own measurement conditions. This chapter first explains how to report success rates for tasks that can be checked automatically, then how to judge answers without a standard solution. It next treats the evaluation of reward models and agents, and ends with a course project that leads from the small example to an actual model.

## 22.1 Motivating question: 70% or 80%, which model is better?

Two reports are in front of us. On the same mathematics test set, model A has a success rate of 70% and model B has 80%. Is B better?

Not necessarily. Perhaps A answers each problem once, while B answers sixteen times and counts a problem as solved if any attempt succeeds. Perhaps B's prompt was tuned repeatedly on these very test problems. Perhaps the test set has only one hundred problems, and the gap would disappear on another hundred. A success rate is one number, but several conditions lie behind it: how many attempts were allowed, how much budget was used, whether the problems took part in model selection, and how uncertain the difference is.

Tasks without a standard answer add another layer, because the score comes from a person or a model that can also be wrong. Section 22.2 treats tasks that can be checked automatically. Section 22.3 discusses preference win rates for open-ended answers. Section 22.4 explains why a reward model used for training needs three evaluations. Section 22.5 asks whether an agent can succeed repeatedly, and Section 22.6 combines the methods of both chapters in a course project.

## 22.2 Reporting success rates when answers can be checked

We begin with tasks whose answers can be checked automatically, such as mathematics and programming problems. Judging one response is easy; reporting one overall number is harder. We consider the number of attempts, the budget, the data split, and the comparison of two models in turn.

### 22.2.1 pass@1, pass@k, and answer selection

For a fixed input, suppose each independent generation succeeds with probability $`p`$. The probability that at least one of $`k`$ generations succeeds is

```math
\mathrm{pass}@k=1-(1-p)^k.
\qquad\text{(22.1)}
```

This measures whether the candidate set contains a successful answer. A deployed system must also select an answer. If its selector cannot identify the successful candidate, the actual delivered-answer success rate can be lower. Report candidate coverage and the result of the selection procedure separately.

In practice $`p`$ is unknown. If $`n`$ responses are sampled for a problem and $`c`$ succeed, a commonly used estimator is [1]

```math
\widehat{\mathrm{pass}@k}
=1-\frac{\binom{n-c}{k}}{\binom nk},\qquad n\geq k.
\qquad\text{(22.2)}
```

The ratio is the fraction of ways to choose $`k`$ of the $`n`$ responses that contain only failures. Subtracting it from one gives the fraction containing at least one success. If $`n-c\lt k`$, no all-failure subset exists and the numerator is zero.

**Why is this an unbiased estimator of (22.1)?** Fix the problem and generation protocol. Let $`X_i`$ indicate success of response $`i`$, with $`X_1,\ldots,X_n`$ independently distributed as $`\mathrm{Bernoulli}(p)`$. For an index set $`S`$ of size $`k`$, the all-failure indicator is

```math
I_S=\prod_{i\in S}(1-X_i),\qquad
\mathbb E[I_S]=(1-p)^k.
```

Average $`I_S`$ over all $`\binom nk`$ subsets. Its observed value is exactly $`\binom{n-c}{k}/\binom nk`$. By linearity of expectation, (22.2) therefore has expectation $`1-(1-p)^k`$. The subsets overlap, but independence *between subsets* is unnecessary for this mean calculation. Independence of the original generation outcomes supplies the product expectation.

The argument no longer applies when the outputs are not generated independently: for example, when they come from a search whose branches constrain one another, cross-sample deduplication, a changing policy, or a procedure that stops after success. The combinatorial expression still describes subset coverage of the observed candidate set, but it need not be an unbiased estimate for $`k`$ fresh independent generations.

Success probabilities also differ across problems, so compute the metric for each problem before averaging. Suppose half the problems always succeed and half always fail. Average pass@1 and average pass@2 both equal 0.5. Substituting the mean single-sample probability into (22.1) would incorrectly give pass@2 equal to 0.75.

### Example 22.1: Combinatorial estimate versus direct substitution

For $`n=10`$, $`c=2`$, and $`k=3`$, (22.2) gives $`1-56/120\approx0.5333`$. Substituting the empirical success probability $`0.2`$ into (22.1) gives $`0.488`$. These are different finite-sample estimators, so a report should state which one it uses.

### 22.2.2 A success rate needs a specified budget

More samples or more tool calls often raise the success rate. A report should therefore record generations per problem, generated tokens, tool calls, verifier cost, timeouts, and total elapsed time. Which quantity to hold fixed depends on the question.

| Controlled quantity | Question addressed |
|---|---|
| Samples per problem | What is the success rate for the same number of attempts? |
| Total generated tokens | What quality is obtained within the same output budget? |
| Total FLOPs | How efficiently is computation used, including generation, training, and reward evaluation where applicable? |
| Elapsed time and hardware | How efficient is the complete training system in time? |
| Deployment latency or cost | What answer quality is available within the intended operating budget? |

Training compute and inference compute should be reported separately. Additional inference effort can change the comparison, and search is a resource expenditure. Snell et al. study how to allocate test-time compute for particular models and tasks, treating the budget as an explicit condition of the comparison [2]. How far test-time compute can substitute for a larger model also depends on such conditions.

### 22.2.3 Training reward, verification, and generalization

Training reward can also rise because the policy has found weaknesses in its reward model or verifier; Chapter 17 gave an explicit example of how verifier error changes the optimization direction. Independent evaluation should therefore examine exact or near duplication with training data, whether the verifier covers the task requirements, and whether timeouts or formatting failures were improperly removed.

Separate training, validation, and final test data by their roles. Use validation data to choose checkpoints, prompts, decoding budgets, hyperparameters, and the next training round, as in Chapter 20. Then freeze the selected model and inference protocol before evaluating on the final test set. Once a test result influences these choices, that data set has participated in model selection and no longer provides an untouched final evaluation. Repeated selection can favor configurations that happen to score well on the finite evaluation sample, even when those examples never enter a gradient update. Cawley and Talbot analyze this source of selection bias [3]. Report the selection procedure and its budget together with the final test results.

When comparing models, use the same test problems and consistent inference protocols where possible. Retain both models' outcomes for every problem and analyze the paired differences. Repeated generation measures generation variability. Multiple independent training runs are needed to investigate variability from training. These are different sources of uncertainty. Agarwal et al. likewise emphasize reporting uncertainty from finite evaluation data and training runs in their analysis of deep RL evaluation [4].

Such variability is often estimated with the bootstrap, which resamples the existing data with replacement and observes how a statistic changes [5]. The key choice is the sampling unit. For a bootstrap over problems, resample each problem together with all its associated generations. Treating every generation as an independent new problem would discard the shared difficulty of those outputs. When reporting an interval, specify whether it represents variation in sampled problems, generated answers, or training seeds.

### Example 22.2: A paired comparison

On 100 common problems, both models answer 60 correctly, only A answers 10 correctly, only B answers 20 correctly, and neither answers the remaining 10 correctly. A and B have success rates 0.70 and 0.80, with difference 0.10. Define

```math
d_x=\mathbf1\{\text{B succeeds on }x\}
-\mathbf1\{\text{A succeeds on }x\}.
```

There are 20 values of $`1`$, 10 values of $`-1`$, and 70 values of $`0`$. A paired problem bootstrap resamples complete problem records and recomputes $`\bar d`$. Resampling A's and B's outcomes separately would lose the information about which problems are easy for both models and which only one can solve.

This measures the uncertainty from drawing a different set of problems. If the test problems are fixed and the question concerns repeated-generation variability, fresh generations or an explicit generation model are required.

## 22.3 Without a standard answer: What does a preference win rate measure?

When a model explains a concept or converses with a user, there is often no program that can decide whether the answer is correct, so we rely on people or models as judges. Judges make mistakes, so we must first ask what a score measures.

A common evaluation compares two answers to the same held-out prompt, hides model identity, randomizes presentation order, and asks independent judges to apply a declared rubric. InstructGPT evaluates human preferences over outputs; its result is conditional on its prompt and labeler distributions [6]. Human judgment and AI judgment both require a stated evaluation protocol.

Let $`N`$ be the number of prompt-level comparisons, $`W`$ the wins of the new policy, and $`T`$ the ties. A tie-adjusted score is

```math
\widehat w=\frac{W+\tfrac12T}{N}.
\qquad\text{(22.3)}
```

For 100 prompts with 55 wins, 20 ties, and 25 losses, $`\widehat w=0.65`$. This number says how strongly the new policy is favored under the chosen rubric and tie convention; how likely its claims are to be true is a separate question. If several judges score one prompt, first specify how their judgments are aggregated, and retain that prompt as the cluster when estimating uncertainty. Report tie rate and agreement rather than hiding disagreements inside one average.

An AI judge additionally requires its model/version, rubric, visible evidence, decoding settings, and answer-order protocol. A generative judge can inspect reasoning or execute tools, as Chapter 12 explains, but it still makes mistakes. Position, verbosity, and self-preference biases have been documented for LLM judges [7]. Reversing answer order and auditing a stratified human sample help detect such effects; the audited sample should cover the kinds of tasks the judge will actually handle.

### Example: Can rubric criteria be averaged?

In the grid task, score (i) reaching the goal, (ii) respecting the blocked cell, and (iii) reporting tool use accurately. Suppose an answer receives $`(1,0,1)`$. The arithmetic mean is $`2/3`$, while a task definition requiring all three conditions gives zero. Averaging the criteria changes the intended objective. Report critical failures separately, alongside aggregate preference, cost, refusal behavior, and task completion, so that one total score does not hide them.

## 22.4 A reward model needs three distinct evaluations

A reward model can classify stored preference pairs correctly and still rank newly generated candidates poorly. Optimizing a policy against it changes the answers it sees again. RewardBench 2 studies the empirical relationship between static reward-model evaluation and performance in candidate selection and RLHF training [8]. The same progression suggests three layers of evaluation:

| Evaluation | Fixed inputs and measured result | Question left for the next step |
|---|---|---|
| Held-out feedback prediction | Unseen comparisons or rubric labels; agreement, calibration where probabilities are claimed, and domain-specific errors | Is it reliable on outputs outside this data distribution? |
| Candidate selection | Fixed candidate sets, generator, and sampling budget; independently evaluated quality of the selected answer | What is the quality after RL changes the generator? |
| Policy optimization | Matched starting policy, task mixture, update budget, and stopping rule; independently evaluated outputs across checkpoints | Does the advantage persist for other policies, tasks, or budgets? |

For example, compare reward models A and B on the *same* candidate sets before changing any policy. Then train from the same initial policy with each reward, while keeping generation and scoring budgets explicit. Evaluate with a separate procedure. If model A wins the static classification test but loses after optimization, examine which high-reward failures the policy discovered. Those outputs are the finding, and must not be removed from the test.

Independent evaluation must provide information beyond the training score. A renamed copy of the training judge with the same rubric, data, and blind spots offers little such information. Useful complementary checks include executable tests hidden from the policy, human assessment of sampled outputs, direct inspection of generated artifacts, and requirements that the training verifier did not measure.

Agent tasks make the distinction especially concrete. An agent may alter an artifact, a test process, or an accessible scoring file. Verify the requested end state and the integrity of the measurement, then classify task failures, tool failures, and evaluator failures separately. Anthropic's reward-hacking studies use modified training conditions to investigate these risks [9].

Putting these points together, a complete reward-model evaluation can proceed as follows:

```text
Freeze a policy checkpoint, task split, candidate budget, and evaluation rubric.
Preserve all attempts, including malformed outputs and operational failures.
Score candidates with the training reward and an independent outcome procedure.
Examine disagreements and high-reward failures by domain.
Compare selected answers and post-training policies under matched budgets.
Use validation disagreements to revise training; keep final test outcomes untouched.
```

For multi-domain or multi-teacher training, inspect each domain and effort level in addition to the weighted aggregate. Otherwise, a larger weight on easy tasks can hide a regression in a difficult domain. The task weights discussed in Chapter 20 are part of how an aggregate score should be read.

## 22.5 Can an agent succeed repeatedly?

An agent task often has a final state that can be checked, but one success is not enough. Section 22.2.1 asked whether at least one of $`k`$ attempts succeeds. An agent that must carry out a task repeatedly needs to succeed every time. Under independent, identically configured attempts with success probability $`p`$, the probability that at least one of $`k`$ attempts succeeds is $`1-(1-p)^k`$, while the probability that *all* $`k`$ attempts succeed is

```math
P(\text{all }k\text{ attempts succeed})=p^k.
\qquad\text{(22.4)}
```

At $`p=0.8`$ and $`k=5`$, these are $`0.99968`$ and $`0.32768`$. When reliable repeated execution matters, report the second quantity. Across heterogeneous tasks, compute each task's statistic before averaging; $`(\mathbb E p)^k`$ generally differs from $`\mathbb E[p^k]`$. Shared caches, adaptive retries, or changing external services also break the independence assumption, and the formula no longer applies.

To make the evaluation reproducible, record the environment snapshot, tool schemas, initial files and state, reset procedure, user simulator if any, and agent harness. Compare the resulting artifacts and action traces, not only the final text. Also report turn counts, generated tokens, latency, timeout rate, and the treatment of failed infrastructure calls. The distinction between termination and truncation matters here too: a partially collected training trajectory should not be counted directly as a failed task at evaluation, whereas a deployment deadline can be genuine termination.

To measure behavioral variability, repeat generation on a fixed task/environment configuration. To measure robustness to task conditions, vary the environment in a declared way and keep that variation in the sampling unit. A training-system improvement should finally be assessed by time and total resources needed to reach a specified independent quality level, connecting the system analysis in Chapter 19 with this chapter's evaluation design.

## 22.6 A course project with increasing complexity

The following four stages are for you to carry out. They start from the experiment supplied with Chapter 21. Each stage adds only a few new difficulties, and the last one reaches a small actual model.

### Stage 1: An enumerable model

Begin with three responses. Vary the reward, reference probabilities, $`\beta`$, preference noise, and comparison graph. Determine when the closed-form KL optimum, population DPO optimum, and finite-sample solution agree. This stage identifies changes to the objective itself.

### Stage 2: A complete token-prefix tree

Allow longer strings of `R/D/L/U/STOP` commands generated by a softmax at each prefix. Start with separate parameters for each prefix, then introduce parameter sharing. Compare response-level REINFORCE, RLOO, and token-level value baselines. Record the true expected gradient, variance, success rate, and termination distribution.

### Stage 3: Partially observed interaction

Add the hidden obstacle and query action from Chapter 18. Record tool costs, query frequency, and actions after the observation. Then deliberately make two mistakes: count tool observations as policy actions, or treat a collection cutoff as terminal. Predict the consequences first and check them experimentally; these are negative controls.

### Stage 4: An actual small language model

Hold the training data, verifier, budget, and evaluation protocol fixed while introducing a small autoregressive model. New issues include tokenization, format drift, long answers, generalization from incorrect prefixes, and numerical differences between training and inference. Record behavior probabilities and model versions as discussed in Chapter 19.

### Algorithm 22.1: An interpretable algorithm comparison

```text
Fix training, validation, and final test splits, initialization, reward/verifier,
reference policy, and total budget.
Choose a comparison that changes one mechanism, such as response-length division.
Record the same sampling, updating, and evaluation fields for both conditions.
Use a small example to predict the change in weighting.
Use validation results for model and protocol selection; record the selection budget.
Freeze the selected models and protocols, then compare them on the final test set.
Report means, variability, costs, and anomalous trajectories.
Check whether the improvement persists under independent verification and a fixed budget.
Limit conclusions to the models, tasks, and sampling conditions actually tested.
```

## 22.7 Questions and answers

**Q: Can zero-variance GRPO groups be excluded from the compute budget because their reward advantages are zero?**

No. Generation and verification have already consumed resources. Zero reward advantages remove the group's reward-policy term; KL regularization or other auxiliary terms may still contribute gradients. Filtering may increase the information in each retained update, but an efficiency comparison must count discarded groups as well.

**Q: If pass@64 improves while pass@1 falls, has the model improved?**

Candidate coverage and single-sample quality have changed differently. Whether the change serves the task depends on the deployment budget and the availability of a reliable selector. Report both metrics and the selection procedure.

## 22.8 Exercises and solutions

### Exercise 22.1: Computing the pass@k estimate

Evaluate (22.2) for $`n=5`$, $`c=1`$, and $`k=2`$.

**Solution.** The answer is $`1-\binom42/\binom52=1-6/10=0.4`$.

### Exercise 22.2: Do faster updates mean faster training?

An algorithm reduces time per optimizer update by 20%, but needs twice as many generated answers to obtain the same number of usable groups. Is total training necessarily faster?

**Solution.** No. Account for generation, verification, optimization, waiting, and retries, including which operations overlap. Reporting only optimizer-update time can omit the dominant cost.

### Exercise 22.3: Scoring ties

On 100 prompts, a new policy wins 40, ties 40, and loses 20. What is its score under (22.3)? What is its win rate if ties are dropped and only decided comparisons are counted?

**Solution.** Equation (22.3) gives $`(40+20)/100=0.60`$. Dropping ties gives $`40/60\approx0.667`$. The same results produce two numbers, so a report should state the tie convention and the tie rate.

### Exercise 22.4: Average first or take the power first?

Two tasks have single-attempt success probabilities $`1`$ and $`0.6`$, and each is attempted twice independently. On average, what is the probability that both attempts succeed? What results from averaging the success probabilities first and then using (22.4)?

**Solution.** Computing each task before averaging gives $`(1+0.36)/2=0.68`$. Averaging first gives $`0.8`$, whose square is $`0.64`$, an underestimate of repeated success. The error reverses for at least one success: the correct value is $`(1+0.84)/2=0.92`$, while averaging first gives $`0.96`$, which is too high.

### Exercise 22.5: What does pairing gain?

Using the data of Example 22.2, estimate the standard error of the success-rate difference $`\bar d`$. What would it be if pairing were ignored and the results of A and B were treated as two independent samples? (Use $`n=100`$ in every variance denominator.)

**Solution.** With pairing, $`d_x`$ has mean $`0.1`$ and mean square $`0.3`$, so its variance is $`0.3-0.01=0.29`$ and the standard error is $`\sqrt{0.29/100}\approx0.054`$. Treated as independent samples, the variances add to $`0.7\times0.3+0.8\times0.2=0.37`$, and the standard error is approximately $`0.061`$. The two models succeed or fail together on many problems, and pairing removes this shared variation.

## References

All examples in this chapter are teaching constructions.

1. Mark Chen et al. **Evaluating Large Language Models Trained on Code.** arXiv:2107.03374v2, 14 July 2021. Section 2 introduces the combinatorial pass@k estimator. [Paper](https://arxiv.org/abs/2107.03374v2).
2. Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. **Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters.** arXiv:2408.03314v1, 6 August 2024. Test-time compute allocation and comparisons with model scaling. [Paper](https://arxiv.org/html/2408.03314v1).
3. Gavin C. Cawley and Nicola L. C. Talbot. **On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.** *Journal of Machine Learning Research* 11(70):2079–2107, 2010. Sections 4–5 analyze overfitting to model-selection criteria and the resulting evaluation bias. [Publication](https://www.jmlr.org/papers/v11/cawley10a.html); [paper](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf).
4. Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron Courville, and Marc G. Bellemare. **Deep Reinforcement Learning at the Edge of the Statistical Precipice.** NeurIPS 2021; arXiv:2108.13264v4, 5 January 2022. Uncertainty reporting and evaluation with finite training runs. [Paper](https://arxiv.org/abs/2108.13264v4).
5. Bradley Efron. **Bootstrap Methods: Another Look at the Jackknife.** *The Annals of Statistics* 7(1):1–26, 1979. The primary paper for bootstrap estimation. [Publication](https://doi.org/10.1214/aos/1176344552).
6. Long Ouyang et al. **Training Language Models to Follow Instructions with Human Feedback.** NeurIPS 2022. Sections 3–4 describe training, prompt/labeler distributions, and held-out human evaluation. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html).
7. Lianmin Zheng et al. **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** NeurIPS 2023 Datasets and Benchmarks. The paper examines position, verbosity, and self-enhancement biases and agreement with human judgments. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html).
8. Saumya Malik et al. **RewardBench 2: Advancing Reward Model Evaluation.** ICLR 2026; arXiv:2506.01937. Evaluates reward-model accuracy and its relationship to best-of-N selection and PPO training in the tested settings. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ea4fe0a56d02c93401902b5b4c6b12da-Abstract-Conference.html); [paper](https://arxiv.org/abs/2506.01937).
9. Anthropic. **Natural Emergent Misalignment from Reward Hacking.** Official research article, 21 November 2025; **Training a Misaligned Reward Seeker.** Official research report, 2026. These studies train models in vulnerable environments to investigate the consequences of reward hacking. [2025 article](https://www.anthropic.com/research/emergent-misalignment-reward-hacking); [2026 report](https://alignment.anthropic.com/2026/reward-seeker/).

---

[Previous: Checking Formulas with Finite Examples](21-finite-experiments.md) · [Contents](../README.md)
