# Chapter 21 From Hand Calculations to Credible Experimental Conclusions

> This chapter organizes the preceding formulas into reproducible small experiments and then considers the evaluation of actual language models. We will distinguish mathematical identities, properties of estimators, optimization results in finite models, and empirical claims about large models. We will also learn to design comparisons that change one mechanism at a time.

## 21.1 Motivating question: What does an increasing reward show?

Suppose that training raises the mean reward from 0.5 to 0.8. What have we learned? Before answering, we need to know whether the tasks became easier, the verifier became more permissive, the answers used more computation, or the sampling policy changed. We also need to check performance on independent test data.

A mathematical result has specified conditions. For example, a leave-one-out baseline preserves an expected gradient under independent on-policy sampling. That result alone does not guarantee a particular final success rate in a complex training system. Conversely, an improvement on a large-model benchmark cannot prove that a gradient estimator is unbiased.

We begin with a small environment in which every possible outcome can be enumerated. We then introduce sampling, trajectory boundaries, and task variation. This sequence lets us identify what each experiment measures before deciding what conclusions it supports.

## 21.2 What the accompanying experiment does

The supplement provides [toy_text_grid.py](../../examples/toy_text_grid.py). It uses Python and NumPy to optimize a softmax policy over three complete responses. Matplotlib is optional and is used only for plotting. From the repository root, run:

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

The outputs are `report.json`, `training.csv`, and, when plotting is enabled, `convergence.svg`. Saved results are available in [examples/results](../../examples/results/). The script does not download a model or call an external inference service. [6]

The experiment checks mathematical expressions and finite-policy optimization. It contains no Transformer, natural-language generalization, GPU communication, learned reward model, or realistic long response. An update on the plot is not a unit of matched computation for real training systems. The experiment therefore cannot establish that one algorithm is faster or more effective on actual LLMs.

## 21.3 Experiment 1: KL-regularized policy optimization and population DPO

The next two experiments test different claims. Here we check a common analytic optimum and the paths of two optimization procedures. Section 21.4 instead freezes a policy and checks the expectation of a gradient estimator.

### 21.3.1 Establishing an independently computable answer

Use the three grid responses from Chapter 11 and the reference probabilities

```math
\pi_{\mathrm{ref}}=(0.5,0.25,0.25).
```

To distinguish the two successful routes, this experiment deliberately uses the optimization reward $`R=(2,1,0)`$ and sets $`\beta=1`$. The original navigation-success indicator remains $`(1,1,0)`$. We record these quantities separately: a preference score and a task success rate answer different questions.

By the derivation in Chapter 12, the exact optimal policy is

```math
\pi_i^*=\frac{\pi_{\mathrm{ref},i}e^{R_i}}
{\sum_j\pi_{\mathrm{ref},j}e^{R_j}}
\approx(0.79897261,0.14696280,0.05406459).
\qquad\text{(21.1)}
```

This gives a target that can be computed without either optimization routine. We next approach it in two ways.

The first method uses the exact gradient of

```math
J(\theta)=\sum_i\pi_{\theta,i}R_i
-\beta\sum_i\pi_{\theta,i}\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}.
\qquad\text{(21.2)}
```

Let

```math
f_i=R_i-\beta\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}.
```

For softmax logits, $`\partial\pi_j/\partial\theta_i=\pi_j(\mathbf1\lbrace i=j\rbrace -\pi_i)`$. Differentiating (21.2) initially gives an additional $`-\beta`$ inside each coefficient. This constant disappears because $`\sum_j\partial\pi_j/\partial\theta_i=0`$. The resulting gradient is

```math
\frac{\partial J}{\partial\theta_i}
=\pi_{\theta,i}\left(f_i-\sum_j\pi_{\theta,j}f_j\right).
\qquad\text{(21.3)}
```

The second method constructs every unordered response pair and uses its true Bradley–Terry comparison probability $`q_{ij}=\sigma(R_i-R_j)`$. It minimizes the *population* binary cross-entropy, rather than using one randomly drawn preference label. Define

```math
\Delta_{ij}=\beta\left[
\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}
-\log\frac{\pi_{\theta,j}}{\pi_{\mathrm{ref},j}}\right].
```

The loss for a pair is

```math
\mathcal L_{ij}
=-q_{ij}\log\sigma(\Delta_{ij})
-(1-q_{ij})\log(1-\sigma(\Delta_{ij})).
\qquad\text{(21.4)}
```

The training objective gives each of the three unordered pairs weight $`1/3`$:

```math
\mathcal L_{\mathrm{DPO}}(\theta)
=\frac13\left(\mathcal L_{AB}+\mathcal L_{AC}+\mathcal L_{BC}\right).
```

The reported learning rate applies to this mean loss. Since $`\log\pi_i-\log\pi_j=\theta_i-\theta_j`$, each pair's gradient simplifies to

```math
\nabla_\theta\mathcal L_{ij}
=\beta[\sigma(\Delta_{ij})-q_{ij}](e_i-e_j),
\qquad\text{(21.5)}
```

where $`e_i`$ is the unit vector indexed by $`i`$. Thus we can check both gradients independently of automatic differentiation. At (21.1), $`\Delta_{ij}=R_i-R_j`$, so every pair has its population-optimal predicted probability. This is the conditional relationship between KL-regularized RL and DPO established in Chapter 14 and the original DPO paper. [3]

### 21.3.2 Results of the supplied run

| Method | $`P(y_A)`$ | $`P(y_B)`$ | $`P(y_C)`$ |
|---|---:|---:|---:|
| Closed-form optimum | 0.79897261 | 0.14696280 | 0.05406459 |
| Exact policy gradient, 3,000 updates | 0.79897261 | 0.14696280 | 0.05406459 |
| Population DPO, 3,000 updates | 0.79897261 | 0.14696280 | 0.05406459 |

Both methods use learning rate 0.3 and start from the reference policy. These numbers come from running the accompanying finite-policy script. [6]

A common optimum does not imply a common update. At initialization, (21.3) gives ascent direction $`(0.375,-0.0625,-0.3125)`$. Negating (21.5) and averaging the three pairs instead gives approximately $`(0.203952,0,-0.203952)`$. These vectors are not parallel: DPO initially leaves the second logit unchanged, while the reward objective decreases it. The identical final row tests agreement of the optima under the stated assumptions, without making the learning rate or each update an equivalent unit of progress.

![Optimization of the finite candidate policy](../../examples/results/convergence.svg)

The left panel compares the common KL-regularized objective. The right panel shows the $`L_1`$ distance to the closed-form solution. DPO here has a complete comparison graph, exact population preference probabilities, and a policy family that can represent the optimum. These are deliberately favorable conditions for the correspondence in Chapter 14. Sparse noisy labels, missing comparison edges, limited model capacity, or an inconsistent reward scale require a new analysis.

## 21.4 Experiment 2: Does a baseline preserve the gradient?

Restore the binary task reward $`R=(1,1,0)`$ and fix the policy at $`(0.5,0.25,0.25)`$. Chapter 11 gives the exact logit gradient

```math
g=(0.125,0.0625,-0.1875).
\qquad\text{(21.6)}
```

Take a group size of $`K=4`$ and draw responses independently. There are $`3^4=81`$ ordered groups. Write a group as $`\mathsf g=(i_1,i_2,i_3,i_4)\in\lbrace A,B,C\rbrace ^4`$, with probability $`P(\mathsf g)=\prod_{k=1}^4\pi_{i_k}`$. For advantages $`A_k(\mathsf g)`$, enumerate

```math
\widehat g(\mathsf g)=\frac14\sum_{k=1}^4
 A_k(\mathsf g)(e_{i_k}-\pi),\qquad
\mathbb E[\widehat g]=\sum_{\mathsf g\in\{A,B,C\}^4}
 P(\mathsf g)\widehat g(\mathsf g).
```

For example, $`(A,B,C,C)`$ has probability $`(1/2)(1/4)^3=1/128`$. Its rewards are $`(1,1,0,0)`$, with mean $`1/2`$ and population standard deviation $`1/2`$. Standardization gives advantages $`(1,1,-1,-1)`$, so its estimate is $`(1/4,1/4,-1/2)`$ and its contribution to the sum is $`(1/512,1/512,-1/256)`$. Repeating this calculation over all ordered groups gives the exact expectation; a large Monte Carlo run is unnecessary.

| Advantage construction | First component of expected gradient | Relationship to the true gradient |
|---|---:|---|
| True objective gradient | 0.12500000 | Reference value |
| $`R_i-\bar R`$, including the current sample | 0.09375000 | A factor of $`3/4`$ |
| Leave-one-out baseline, RLOO | 0.12500000 | Equal |
| Normalization by within-group standard deviation | 0.20562897 | Scale and weighting have changed |

The last row isolates the standardized group-advantage component associated with GRPO. It does not include PPO clipping, KL regularization, or length normalization. It is therefore not a complete GRPO trainer. The script uses the population standard deviation within each group and explicitly assigns zero advantage when that standard deviation is zero. [6]

For this one-input, binary-reward example, the standardized expected gradient has the same direction as the original gradient. With several inputs or reward levels, however, different groups can receive different scaling. Their relative contributions can change. The observation above does not establish that standardization is always equivalent to changing the learning rate.

### How should we test a new baseline?

First freeze the policy and input distribution. Compare the estimator's expectation with the true gradient. Separate reward randomness, sampling randomness, and changes caused by optimization. If a baseline uses information about the current action, examine its correlation with the score function. Finally, add clipping and normalization one at a time so that their effects remain identifiable.

## 21.5 Experiment 3: Termination, truncation, and off-policy corrections

### 21.5.1 Boundary conditions for GAE

Consider a trajectory segment with rewards $`(0,1)`$ and value estimates $`(0.4,0.7)`$. Set $`\gamma=1`$ and $`\lambda=0.9`$. These values permit a direct check of the GAE recurrence from Chapter 13. [4]

If the second step truly terminates the task, its successor value is zero. Hence

```math
\delta_2=1-0.7=0.3,\qquad
\delta_1=0+0.7-0.4=0.3,
```

```math
\widehat A_2=0.3,\qquad
\widehat A_1=0.3+0.9(0.3)=0.57.
\qquad\text{(21.7)}
```

Suppose instead that only the collection window ends. The task permits continuation, and the boundary state has bootstrap value 0.5. Then

```math
\delta_2=1+0.5-0.7=0.8,\qquad
(\widehat A_1,\widehat A_2)=(1.02,0.8).
\qquad\text{(21.8)}
```

Either result can be correct for its task definition. If the environment's token budget defines genuine termination, the terminal treatment applies. If the training system merely cuts a continuing trajectory into fragments, the continuation value applies. A single undifferentiated “timeout” flag loses this distinction.

### 21.5.2 Clipping importance weights changes the estimate

Use the two-action example in Chapter 19. The behavior policy is $`\mu=(0.8,0.2)`$, the target policy is $`\pi=(0.4,0.6)`$, and the rewards are $`(0,1)`$. Expected reward is 0.2 under the behavior policy and 0.6 under the target. Exact importance weights are $`(0.5,3)`$, giving

```math
\mathbb E_\mu\left[\frac\pi\mu R\right]
=0.8(0.5)(0)+0.2(3)(1)=0.6.
\qquad\text{(21.9)}
```

Capping these weights at one changes the unnormalized weighted mean to 0.2. The V-trace fixed-point policy is a separate object. With cap one, its mass is proportional to $`\min(\mu,\pi)=(0.4,0.2)`$, which normalizes to $`(2/3,1/3)`$. Its one-step value is $`1/3`$, not 0.2. The unnormalized clipped reward estimate and the normalized effective policy's value must not be interchanged. The fixed-point statement also carries the tabular, stationary-policy assumptions explained in Chapter 19. [5]

## 21.6 What the mathematical checks establish

The supplied script performs 33 checks. They include two finite-difference gradient comparisons, stationarity at the analytic optimum, expectations of RLOO and the self-inclusive mean baseline at three group sizes, GAE boundaries, PPO clipping for both advantage signs, cancellation of a common baseline in a shared-parameter reward, and the multi-turn example's gradient. Additional checks cover baseline variance, a random-length denominator, prefix-distribution corrections, distinct acceptance objectives, and binomial enumeration for pass@k. [6]

An independent rerun for this English edition passed all 33 checks. The largest absolute error was approximately $`1.08\times10^{-10}`$ and came from numerical finite differences. This supports the internal consistency of the specific expressions and examples being checked. It does not prove convergence of every stochastic training procedure or validate production implementations of every algorithm discussed in the supplement.

A useful order of verification is:

1. Derive a finite answer independently, so that the implementation is not compared with itself.
2. Check analytic gradients by finite differences at parameters away from nondifferentiable clipping boundaries.
3. Enumerate outcomes to check an estimator's expectation, then use random experiments to investigate variance.
4. Construct deliberate failure cases involving zero probabilities, zero standard deviation, truncation, and incomplete support.
5. Carry established results to larger models while tracking the new sources of error.

## 21.7 Reporting success rates for actual models

### 21.7.1 pass@1, pass@k, and answer selection

For a fixed input, suppose each independent generation succeeds with probability $`p`$. The probability that at least one of $`k`$ generations succeeds is

```math
\mathrm{pass}@k=1-(1-p)^k.
\qquad\text{(21.10)}
```

This measures whether the candidate set contains a successful answer. A deployed system must also select an answer. If its selector cannot identify the successful candidate, the actual delivered-answer success rate can be lower. Report candidate coverage and the result of the selection procedure separately.

If $`n`$ responses are sampled for a problem and $`c`$ succeed, a commonly used estimator is [1]

```math
\widehat{\mathrm{pass}@k}
=1-\frac{\binom{n-c}{k}}{\binom nk},\qquad n\geq k.
\qquad\text{(21.11)}
```

The ratio counts the fraction of subsets of size $`k`$ containing only failures. Subtracting it from one gives the fraction containing at least one success. If $`n-c\lt k`$, the number of all-failure subsets is zero.

**Why is this an unbiased estimator of (21.10)?** Fix the problem and generation protocol. Let $`X_i`$ indicate success of response $`i`$, with $`X_1,\ldots,X_n`$ independently distributed as $`\mathrm{Bernoulli}(p)`$. For an index set $`S`$ of size $`k`$, the all-failure indicator is

```math
I_S=\prod_{i\in S}(1-X_i),\qquad
\mathbb E[I_S]=(1-p)^k.
```

Average $`I_S`$ over all $`\binom nk`$ subsets. Its observed value is exactly $`\binom{n-c}{k}/\binom nk`$. By linearity of expectation, (21.11) therefore has expectation $`1-(1-p)^k`$. The subsets overlap, but independence *between subsets* is unnecessary for this mean calculation. Independence of the original generation outcomes supplies the product expectation.

This interpretation can fail when outputs come from a search whose branches constrain one another, cross-sample deduplication, a changing policy, or a procedure that stops after success. The combinatorial expression still describes subset coverage of the observed candidate set. It does not automatically remain an unbiased estimate for $`k`$ fresh independent generations.

**Example 21.1.** For $`n=10`$, $`c=2`$, and $`k=3`$, (21.11) gives $`1-56/120\approx0.5333`$. Substituting the empirical success probability $`0.2`$ into (21.10) gives $`0.488`$. These are different finite-sample estimators.

Success probabilities also differ across problems. Compute the metric for each problem before averaging. Suppose half the problems always succeed and half always fail. Average pass@1 and average pass@2 both equal 0.5. Substituting the mean single-sample probability into (21.10) would incorrectly give pass@2 equal to 0.75.

### 21.7.2 A success rate needs a specified budget

Record generations per problem, generated tokens, tool calls, verifier cost, timeouts, and total elapsed time. Different controlled comparisons answer different questions.

| Controlled quantity | Question addressed |
|---|---|
| Samples per problem | What is the success rate for the same number of attempts? |
| Total generated tokens | What quality is obtained within the same output budget? |
| Total FLOPs | How efficiently is computation used, including generation, training, and reward evaluation where applicable? |
| Elapsed time and hardware | How efficient is the complete training system in time? |
| Deployment latency or cost | What answer quality is available within the intended operating budget? |

Training compute and inference compute should be reported separately. Additional inference effort can change the comparison, and search is a resource expenditure. Snell et al. study explicit allocations of test-time compute under particular model and task conditions; their results motivate budget-aware comparisons, rather than a universal claim that test-time computation always replaces model scaling. [2]

### 21.7.3 Training reward, verification, and generalization

A policy may exploit weaknesses of its training reward model or verifier. Independent evaluation should examine exact or near duplication with training data, whether the verifier covers the task requirements, and whether timeouts or formatting failures were improperly removed. Chapter 17 gives an explicit example of how verifier error changes the optimization direction.

Separate training, validation, and final test data by their roles. Use validation data to choose checkpoints, prompts, decoding budgets, hyperparameters, and the next training round, as in Chapter 20. Then freeze the selected model and inference protocol before evaluating on the final test set. Once a test result influences these choices, that data set has participated in model selection and no longer provides an untouched final evaluation. Repeated selection can favor configurations that happen to score well on the finite evaluation sample, even when those examples never enter a gradient update. Cawley and Talbot analyze this source of selection bias. [9] Report the selection procedure and its budget together with the final test results.

When comparing models, use the same test problems and consistent inference protocols where possible. Retain both models' outcomes for every problem and analyze the paired differences. Repeated generation measures generation variability. Multiple independent training runs are needed to investigate variability from training. These are different sources of uncertainty. The need to report uncertainty from finite evaluation data and training runs is also emphasized by Agarwal et al. in their analysis of deep RL evaluation. [8]

For a bootstrap over problems, resample each problem together with all its associated generations. Treating every generation as an independent new problem would discard the shared difficulty of those outputs. When reporting an interval, specify whether it represents variation in sampled problems, generated answers, or training seeds. Bootstrap resampling is a general estimation method; the choice of sampling unit must follow the question being asked. [7]

**Example 21.2: A paired comparison.** On 100 common problems, both models answer 60 correctly, only A answers 10 correctly, only B answers 20 correctly, and neither answers the remaining 10 correctly. A and B have success rates 0.70 and 0.80, with difference 0.10. Define

```math
d_x=\mathbf1\{\text{B succeeds on }x\}
-\mathbf1\{\text{A succeeds on }x\}.
```

There are 20 values of $`1`$, 10 values of $`-1`$, and 70 values of $`0`$. A paired problem bootstrap resamples complete problem records and recomputes $`\bar d`$. It should not independently resample A's and B's outcomes. Keeping the pairs preserves which problems are easy for both models and which only one can solve. If all test problems are fixed and the question concerns repeated-generation variability, fresh generations or an explicit generation model are required. A problem bootstrap addresses a different source of uncertainty.

### 21.7.4 Open-ended answers: What does a preference win rate measure?

For an explanation or an assistant conversation, there may be no executable correct-answer predicate. A useful evaluation compares two answers to the same held-out prompt, hides model identity, randomizes presentation order, and asks independent judges to apply a declared rubric. InstructGPT evaluates human preferences over outputs; its result is conditional on its prompt and labeler distributions. [10] Human judgment and AI judgment both require a stated evaluation protocol.

Let $`N`$ be the number of prompt-level comparisons, $`W`$ the wins of the new policy, and $`T`$ the ties. A tie-adjusted score is

```math
\widehat w=\frac{W+\tfrac12T}{N}.
\qquad\text{(21.12)}
```

For 100 prompts with 55 wins, 20 ties, and 25 losses, $`\widehat w=0.65`$. It is a score under the chosen rubric and tie convention, not a 65% probability that every claim is true. If several judges score one prompt, first specify how their judgments are aggregated, and retain that prompt as the cluster when estimating uncertainty. Report tie rate and agreement rather than hiding disagreements inside one average.

An AI judge additionally requires its model/version, rubric, visible evidence, decoding settings, and answer-order protocol. A generative judge can inspect reasoning or execute tools, as Chapter 12 explains; this does not make its assessment independent or infallible. Position, verbosity, and self-preference biases have been documented for LLM judges. [11] Reversing answer order and auditing a stratified human sample help detect such effects. Their absence on a small audit does not establish reliability on every task.

**A rubric example.** In the grid task, score (i) reaching the goal, (ii) respecting the blocked cell, and (iii) reporting tool use accurately. Suppose an answer receives $`(1,0,1)`$. The arithmetic mean is $`2/3`$, while a task definition requiring all three conditions gives zero. Averaging the criteria changes the intended objective. Keep critical failures visible alongside aggregate preference, cost, refusal behavior, and task completion. No scalar wins across all of these dimensions by definition.

### 21.7.5 A reward model needs three distinct evaluations

A reward model can classify stored preference pairs correctly and still rank newly generated candidates poorly. Optimizing a policy against it changes the answers it sees again. RewardBench 2 explicitly studies static reward-model evaluation in relation to candidate selection and RLHF training; reported correlations are empirical rather than guarantees. [12] The following three-layer protocol makes the distinction testable.

| Evaluation | Fixed inputs and measured result | What it cannot establish alone |
|---|---|---|
| Held-out feedback prediction | Unseen comparisons or rubric labels; agreement, calibration where probabilities are claimed, and domain-specific errors | Reliability on outputs outside this data distribution |
| Candidate selection | Fixed candidate sets, generator, and sampling budget; independently evaluated quality of the selected answer | Quality after changing the generator by RL |
| Policy optimization | Matched starting policy, task mixture, update budget, and stopping rule; independently evaluated outputs across checkpoints | Universal superiority for different policies, tasks, or budgets |

For example, compare reward models A and B on the *same* candidate sets before changing any policy. Then train from the same initial policy with each reward, while keeping generation and scoring budgets explicit. Evaluate with a separate procedure. If model A wins the static classification test but loses after optimization, examine which high-reward failures the policy discovered; do not “repair” the test by removing those outputs.

Independent evaluation must provide information beyond the training score. A renamed copy of the training judge with the same rubric, data, and blind spots offers little such information. Useful complementary checks include executable tests hidden from the policy, human assessment of sampled outputs, direct inspection of generated artifacts, and requirements that the training verifier did not measure. This is a proposed evaluation design, not a claim that one official model used every check.

Agent tasks make the distinction especially concrete. An agent may alter an artifact, a test process, or an accessible scoring file. Verify the requested end state and the integrity of the measurement, then classify task failures, tool failures, and evaluator failures separately. Anthropic's reward-hacking studies use modified training conditions to investigate these risks; their findings are not evidence that every released Claude checkpoint has the same behavior. [13]

    Freeze a policy checkpoint, task split, candidate budget, and evaluation rubric.
    Preserve all attempts, including malformed outputs and operational failures.
    Score candidates with the training reward and an independent outcome procedure.
    Examine disagreements and high-reward failures by domain.
    Compare selected answers and post-training policies under matched budgets.
    Use validation disagreements to revise training; keep final test outcomes untouched.

For multi-domain or multi-teacher training, inspect each domain and effort level in addition to the weighted aggregate. Otherwise, a larger weight on easy tasks can hide a regression in a difficult domain. The task weights in Chapter 20 are part of the interpretation of an evaluation result.

### 21.7.6 Repeated agent success and environment reproducibility

Candidate coverage and repeated execution reliability answer different questions. Under independent, identically configured attempts with success probability $`p`$, the probability that at least one of $`k`$ attempts succeeds is $`1-(1-p)^k`$, while the probability that *all* $`k`$ attempts succeed is

```math
P(\text{all }k\text{ attempts succeed})=p^k.
\qquad\text{(21.13)}
```

At $`p=0.8`$ and $`k=5`$, these are $`0.99968`$ and $`0.32768`$. The second quantity is useful when repeated reliable execution matters. Across heterogeneous tasks, compute each task's statistic before averaging; $`(\mathbb E p)^k`$ generally differs from $`\mathbb E[p^k]`$. Shared caches, adaptive retries, or changing external services also invalidate the simple independence model.

Record the environment snapshot, tool schemas, initial files and state, reset procedure, user simulator if any, and agent harness. Compare the resulting artifacts and action traces, not only the final text. Also report turn counts, generated tokens, latency, timeout rate, and the treatment of failed infrastructure calls. A partial rollout in training is not automatically a failed task at evaluation; a deployment deadline can be genuine termination.

To measure behavioral variability, repeat generation on a fixed task/environment configuration. To measure robustness to task conditions, vary the environment in a declared way and keep that variation in the sampling unit. A training-system improvement should finally be assessed by time and total resources needed to reach a specified independent quality level, connecting the system analysis in Chapter 19 with this chapter's evaluation design.

## 21.8 A course project with increasing complexity

The following are proposed extensions. They have not been run as part of the supplied finite-candidate experiment.

### Stage 1: An enumerable model

Begin with three responses. Vary the reward, reference probabilities, $`\beta`$, preference noise, and comparison graph. Determine when the closed-form KL optimum, population DPO optimum, and finite-sample solution agree. This stage identifies changes to the objective itself.

### Stage 2: A complete token-prefix tree

Allow longer strings of `R/D/L/U/STOP` commands generated by a softmax at each prefix. Start with separate parameters for each prefix, then introduce parameter sharing. Compare response-level REINFORCE, RLOO, and token-level value baselines. Record the true expected gradient, variance, success rate, and termination distribution.

### Stage 3: Partially observed interaction

Add the hidden obstacle and query action from Chapter 18. Record tool costs, query frequency, and actions after the observation. Deliberately count tool observations as policy actions, or treat a collection cutoff as terminal, to construct negative controls whose errors have known predictions.

### Stage 4: An actual small language model

Hold the training data, verifier, budget, and evaluation protocol fixed while introducing a small autoregressive model. New issues include tokenization, format drift, long answers, generalization from incorrect prefixes, and numerical differences between training and inference. Record behavior probabilities and model versions as discussed in Chapter 19.

### Algorithm 21.1: An interpretable algorithm comparison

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

## 21.9 Questions and answers

**What is the value of a small example if it cannot represent a real model?**

An independently known answer helps identify sign errors, changes in normalization, estimator bias, and gradient paths. Actual-model experiments address generalization and efficiency. Each experiment supplies evidence for its own question.

**The plot shows DPO and policy gradient reaching the same point. Are they always equivalent?**

The experiment deliberately satisfies population Bradley–Terry preferences, complete comparison coverage, and a realizable policy. Chapter 14 explains the differences when these assumptions fail. The plot verifies a conditional result.

**Can zero-variance GRPO groups be excluded from the compute budget because their reward advantages are zero?**

Generation and verification have already consumed resources. Zero reward advantages remove the group's reward-policy term; KL regularization or other auxiliary terms may still contribute gradients. Filtering may increase the information in each retained update, but an efficiency comparison must count discarded groups as well.

**If pass@64 improves while pass@1 falls, has the model improved?**

Candidate coverage and single-sample quality have changed differently. Whether the change serves the task depends on the deployment budget and the availability of a reliable selector. Report both metrics and the selection procedure.

## 21.10 Exercises and solutions

**Exercise 21.1.** Add 100 to every reward in Experiment 1. Does the closed-form optimum change? What happens if every reward is multiplied by 100 while $`\beta`$ remains fixed?

**Solution.** An additive constant introduces the same multiplicative factor in every unnormalized policy weight, so it cancels. Multiplication increases the reward's strength relative to KL and concentrates the policy. Multiplying $`\beta`$ by 100 as well restores the same optimum, since $`R_i/\beta`$ is unchanged.

**Exercise 21.2.** Why should a finite-difference check avoid a PPO clipping kink?

**Solution.** There may be no unique ordinary derivative at the kink. Left and right differences can follow different branches. First check derivatives inside each smooth region, then check boundary function values and the chosen derivative or generalized-gradient convention separately.

**Exercise 21.3.** Evaluate (21.11) for $`n=5`$, $`c=1`$, and $`k=2`$.

**Solution.** The answer is $`1-\binom42/\binom52=1-6/10=0.4`$.

**Exercise 21.4.** An algorithm reduces time per optimizer update by 20%, but needs twice as many generated answers to obtain the same number of usable groups. Is total training necessarily faster?

**Solution.** No. Account for generation, verification, optimization, waiting, and retries, including which operations overlap. Reporting only optimizer-update time can omit the dominant cost.

**Exercise 21.5.** Remove every preference comparison involving $`y_C`$ from the finite-candidate experiment. Can its relative probability still be uniquely determined?

**Solution.** Comparisons between $`y_A`$ and $`y_B`$ constrain their log-probability ratio. They do not identify the total probability assigned to this connected component relative to $`y_C`$. Connectivity of the comparison graph or an additional constraint is required.

## References

The three-candidate calculations, estimator enumerations, boundary examples, pass@k explanation, and paired-comparison example are teaching analyses in this supplement. Numerical claims refer to the supplied code and data, not to the cited papers' large-model experiments. The original script checks were recorded on 2026-12-13; the adoption-based revision and added evaluation examples were checked on 2026-12-14 (Australia/Sydney).

1. Mark Chen et al. **Evaluating Large Language Models Trained on Code.** arXiv:2107.03374v2, 14 July 2021. Section 2 introduces the combinatorial pass@k estimator. [Paper](https://arxiv.org/abs/2107.03374v2).
2. Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. **Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters.** arXiv:2408.03314v1, 6 August 2024. Test-time compute allocation and comparisons with model scaling under explicit experimental conditions. [Paper](https://arxiv.org/html/2408.03314v1).
3. Rafael Rafailov et al. **Direct Preference Optimization: Your Language Model is Secretly a Reward Model.** NeurIPS 2023; arXiv:2305.18290v3, 29 July 2024. The reward-policy transformation and preference objective; see Chapter 14 for their assumptions. [Paper](https://arxiv.org/abs/2305.18290v3).
4. John Schulman et al. **High-Dimensional Continuous Control Using Generalized Advantage Estimation.** ICLR 2016; arXiv:1506.02438v6, 20 October 2018. The GAE estimator and value-based temporal-difference construction. [Paper](https://arxiv.org/abs/1506.02438v6).
5. Lasse Espeholt et al. **IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.** ICML 2018, PMLR 80:1407–1416. Section 4 defines V-trace; the fixed-point analysis identifies the effect of clipped importance weights. [Proceedings](https://proceedings.mlr.press/v80/espeholt18a.html).
6. This supplement's experimental implementation: [toy_text_grid.py](../../examples/toy_text_grid.py); full numerical results: [report.json](../../examples/results/report.json); optimization sequences: [training.csv](../../examples/results/training.csv).
7. Bradley Efron. **Bootstrap Methods: Another Look at the Jackknife.** *The Annals of Statistics* 7(1):1–26, 1979. The primary paper for bootstrap estimation. The choice of paired problem records here is the textbook's application to the stated sampling unit. [Publication](https://doi.org/10.1214/aos/1176344552).
8. Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron Courville, and Marc G. Bellemare. **Deep Reinforcement Learning at the Edge of the Statistical Precipice.** NeurIPS 2021; arXiv:2108.13264v4, 5 January 2022. Uncertainty reporting and evaluation with finite training runs. [Paper](https://arxiv.org/abs/2108.13264v4).
9. Gavin C. Cawley and Nicola L. C. Talbot. **On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.** *Journal of Machine Learning Research* 11(70):2079–2107, 2010. Sections 4–5 analyze overfitting to model-selection criteria and the resulting evaluation bias. [Publication](https://www.jmlr.org/papers/v11/cawley10a.html); [paper](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf).

10. Long Ouyang et al. **Training Language Models to Follow Instructions with Human Feedback.** NeurIPS 2022. Sections 3–4 describe training, prompt/labeler distributions, and held-out human evaluation. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html).
11. Lianmin Zheng et al. **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** NeurIPS 2023 Datasets and Benchmarks. The paper examines position, verbosity, and self-enhancement biases and agreement with human judgments. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html).
12. Saumya Malik et al. **RewardBench 2: Advancing Reward Model Evaluation.** ICLR 2026; arXiv:2506.01937. Evaluates reward-model accuracy and its relationship to best-of-N selection and PPO training in the tested settings. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ea4fe0a56d02c93401902b5b4c6b12da-Abstract-Conference.html); [paper](https://arxiv.org/abs/2506.01937).
13. Anthropic. **Natural Emergent Misalignment from Reward Hacking.** Official research article, 21 November 2025; **Training a Misaligned Reward Seeker.** Official research report, 2026. These are research interventions involving vulnerable environments, not descriptions of identical behavior in all deployed models. [2025 article](https://www.anthropic.com/research/emergent-misalignment-reward-hacking); [2026 report](https://alignment.anthropic.com/2026/reward-seeker/).

---

[Previous: Pretraining, Self-Training, Reinforcement Learning, and Distillation](20-pretraining-distillation.md) · [Contents](../README.md)
