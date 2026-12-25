# Chapter 23: Evaluating Actual Language Models

![Figure 23.1: Where we are in this book](../../examples/figures/map-23-en.svg)

**Figure 23.1** Where we are in this book.

Chapter 22 could enumerate every outcome, so its answers were computed. An actual model has far too many possible responses to enumerate. We can only sample, and every number carries its own measurement conditions. This chapter first explains how to report success rates for tasks that can be checked automatically, then how to judge answers without a standard solution. It next treats the evaluation of reward models and agents, asks how small experiments can predict performance at larger training budgets, and ends with a course project that leads from the small example to an actual model.

## 23.1 Motivating question: 70% or 80%, which model is better?

We are given two reports. On the same mathematics test set, model A has a success rate of 70% and model B has 80%. Is B better?

Not necessarily. Perhaps A answers each problem once, while B answers sixteen times and counts a problem as solved if any attempt succeeds. Perhaps B's prompt was tuned repeatedly on these very test problems. Perhaps the test set has only one hundred problems, and the gap would disappear on another hundred. A success rate is one number, but several conditions lie behind it: how many attempts were allowed, how much budget was used, whether the problems took part in model selection, and how uncertain the difference is.

Tasks without a standard answer add another layer, because the score comes from a person or a model that can also be wrong. Section 23.2 treats tasks that can be checked automatically. Section 23.3 discusses preference win rates for open-ended answers. Section 23.4 explains why a reward model used for training needs three evaluations. Section 23.5 asks whether an agent can succeed repeatedly. Section 23.6 returns to the choice of training method and asks whether a method that leads at a small budget still leads at a large one. Section 23.7 combines the methods of both chapters in a course project.

## 23.2 Reporting success rates when answers can be checked

We begin with tasks whose answers can be checked automatically, such as mathematics and programming problems. Judging one response is easy; reporting one overall number is harder. We consider the number of attempts, the budget, the data split, and the comparison of two models in turn, and finally ask how to tell why a score has risen.

### 23.2.1 pass@1, pass@k, and answer selection

For a fixed input, suppose each independent generation succeeds with probability $`p`$. The probability that at least one of $`k`$ generations succeeds is

```math
\mathrm{pass}@k=1-(1-p)^k.
\qquad\text{(23.1)}
```

This measures whether the candidate set contains a successful answer. A deployed system must also select an answer. If its selector cannot identify the successful candidate, the actual delivered-answer success rate can be lower. Report candidate coverage and the result of the selection procedure separately.

In practice $`p`$ is unknown. If $`n`$ responses are sampled for a problem and $`c`$ succeed, a commonly used estimator is [1]

```math
\widehat{\mathrm{pass}@k}
=1-\frac{\binom{n-c}{k}}{\binom nk},\qquad n\geq k.
\qquad\text{(23.2)}
```

The ratio is the fraction of ways to choose $`k`$ of the $`n`$ responses that contain only failures. Subtracting it from one gives the fraction containing at least one success. If $`n-c\lt k`$, no all-failure subset exists and the numerator is zero.

**Why is this an unbiased estimator of (23.1)?** Fix the problem and generation protocol. Let $`X_i`$ indicate success of response $`i`$, with $`X_1,\ldots,X_n`$ independently distributed as $`\mathrm{Bernoulli}(p)`$. For an index set $`S`$ of size $`k`$, the all-failure indicator is

```math
I_S=\prod_{i\in S}(1-X_i),\qquad
\mathbb E[I_S]=(1-p)^k.
```

Average $`I_S`$ over all $`\binom nk`$ subsets. Its observed value is exactly $`\binom{n-c}{k}/\binom nk`$. By linearity of expectation, (23.2) therefore has expectation $`1-(1-p)^k`$. The subsets overlap, but independence *between subsets* is unnecessary for this mean calculation. Independence of the original generation outcomes supplies the product expectation.

The argument no longer applies when the outputs are not generated independently: for example, when they come from a search whose branches constrain one another, cross-sample deduplication, a changing policy, or a procedure that stops after success. The combinatorial expression still describes subset coverage of the observed candidate set, but it need not be an unbiased estimate for $`k`$ fresh independent generations.

Success probabilities also differ across problems, so compute the metric for each problem before averaging. Suppose half the problems always succeed and half always fail. Average pass@1 and average pass@2 both equal 0.5. Substituting the mean single-sample probability into (23.1) would incorrectly give pass@2 equal to 0.75.

### Example 23.1: Combinatorial estimate versus direct substitution

For $`n=10`$, $`c=2`$, and $`k=3`$, (23.2) gives $`1-56/120\approx0.5333`$. Substituting the empirical success probability $`0.2`$ into (23.1) gives $`0.488`$. These are different finite-sample estimators, so a report should state which one it uses.

### 23.2.2 A success rate needs a specified budget

More samples or more tool calls often raise the success rate. A report should therefore record generations per problem, generated tokens, tool calls, verifier cost, timeouts, and total elapsed time. Which quantity to hold fixed depends on the question.

| Controlled quantity | Question addressed |
|---|---|
| Samples per problem | What is the success rate for the same number of attempts? |
| Total generated tokens | What quality is obtained within the same output budget? |
| Total FLOPs | How efficiently is computation used, including generation, training, and reward evaluation where applicable? |
| Elapsed time and hardware | How efficient is the complete training system in time? |
| Deployment latency or cost | What answer quality is available within the intended operating budget? |

Training compute and inference compute should be reported separately. Whether the ranking of methods changes as the training budget grows is the subject of Section 23.6. Additional inference effort can change the comparison, and search is a resource expenditure. Snell et al. study how to allocate test-time compute for particular models and tasks, treating the budget as an explicit condition of the comparison [2]. How far test-time compute can substitute for a larger model also depends on such conditions.

### 23.2.3 Training reward, verification, and generalization

Training reward can also rise because the policy has found weaknesses in its reward model or verifier; Chapter 17 gave an explicit example of how verifier error changes the optimization direction. Independent evaluation should therefore examine exact or near duplication with training data, whether the verifier covers the task requirements, and whether timeouts or formatting failures were improperly removed.

Separate training, validation, and final test data by their roles. Use validation data to choose checkpoints, prompts, decoding budgets, hyperparameters, and the next training round, as in Chapter 21. Then freeze the selected model and inference protocol before evaluating on the final test set. Once a test result influences these choices, that data set has participated in model selection and no longer provides an untouched final evaluation. Repeated selection can favor configurations that happen to score well on the finite evaluation sample, even when those examples never enter a gradient update. Cawley and Talbot analyze this source of selection bias [3]. Report the selection procedure and its budget together with the final test results.

When comparing models, use the same test problems and consistent inference protocols where possible. Retain both models' outcomes for every problem and analyze the paired differences. Repeated generation measures generation variability. Multiple independent training runs are needed to investigate variability from training. These are different sources of uncertainty. Agarwal et al. likewise emphasize reporting uncertainty from finite evaluation data and training runs in their analysis of deep RL evaluation [4].

Such variability is often estimated with the bootstrap, which resamples the existing data with replacement and observes how a statistic changes [5]. The key choice is the sampling unit. For a bootstrap over problems, resample each problem together with all its associated generations. Treating every generation as an independent new problem would discard the shared difficulty of those outputs. When reporting an interval, specify whether it represents variation in sampled problems, generated answers, or training seeds.

### Example 23.2: A paired comparison

On 100 common problems, both models answer 60 correctly, only A answers 10 correctly, only B answers 20 correctly, and neither answers the remaining 10 correctly. A and B have success rates 0.70 and 0.80, with difference 0.10. Define

```math
d_x=\mathbf1\{\text{B succeeds on }x\}
-\mathbf1\{\text{A succeeds on }x\}.
```

There are 20 values of $`1`$, 10 values of $`-1`$, and 70 values of $`0`$. A paired problem bootstrap resamples complete problem records and recomputes $`\bar d`$. Resampling A's and B's outcomes separately would lose the information about which problems are easy for both models and which only one can solve.

This measures the uncertainty from drawing a different set of problems. If the test problems are fixed and the question concerns repeated-generation variability, fresh generations or an explicit generation model are required.

### 23.2.4 How do we know that a gain comes from training?

RL training raises the success rate on a test set from 50% to 70%, and a paired comparison shows that the difference is not accidental. Can we say that the verifier's reward taught the model to solve the problems?

There are two other possibilities. In the first, training did change the outputs, but in a way that has nothing to do with the content of the reward: the answers may be better formatted, or a style that the model already preferred may have been amplified. In the second, the problems were already seen in pretraining, and training only makes the model recite the answers more often. All three cases give 70%, and the number alone cannot separate them. The solution is to run control experiments, each of which takes away one thing, and to see how much of the gain remains.

| Control | Procedure | What is taken away |
|---|---|---|
| Random reward | Decide the reward of each response by a coin flip, with all other settings unchanged | Every connection between reward and response |
| Shuffled labels | Exchange the reference answers among the training problems; the verifier scores as before | Correctness of the reference answers; the format requirement remains |
| New problems | Test on similar problems released after the model's training data | The possibility of having memorized the problems |

**Random reward.** Let $`c`$ be the result of the coin flip, which is independent of the response $`y`$, and let the baseline $`b`$ not depend on $`y`$ either. At the sampling policy,

```math
\mathbb E\bigl[(c-b)\nabla_\theta\log\pi_\theta(y\mid x)\bigr]
=\mathbb E[c-b]\;\mathbb E\bigl[\nabla_\theta\log\pi_\theta(y\mid x)\bigr]=0.
```

The last step uses the fact that the score function has zero mean. A group-mean baseline or standardization within the group does not change this conclusion, because the coefficients are determined by the coins alone and not by the responses. At the sampling policy, the expected update from a random reward is therefore zero, and it should not raise the success rate systematically. If the rate still rises, the gain comes from some other part of the training procedure. For example, once the parameters have left the sampling policy, clipping treats positive and negative advantages asymmetrically.

**Shuffled labels.** This control differs from the random reward. The reward still depends on the response, but it pushes the policy toward wrong answers, so the success rate should fall; Exercise 23.8 computes an example. If it rises instead, the verifier is also rewarding something else, such as the required answer format.

**New problems.** The first two controls change the training; this one changes the test. The problems must have been released after the cutoff of all pretraining and post-training data. It is not enough that they are newer than the RL training set. New problems may differ in difficulty, so we compare the gains from before to after training, and do not compare the scores on the old and new sets directly. There is also a check that needs no training: show the model only the first 60% of an old problem and see whether it can write the rest of the statement word for word. If it can, it has seen the problem.

How should the results be read? Suppose that on the original problems the true reward raises the rate from 50% to 70%, while the random reward raises it to 62%. Of the 20 percentage points, only $`70-62=8`$ can be credited to the information in the reward. Suppose further that on new problems the true reward raises the rate only from 40% to 44%. Then most of the gain on the old problems does not transfer, and we should suspect that the model had seen them. All runs should use the same prompt, decoding budget, and number of updates, and should be repeated with several random seeds as discussed above.

There are real cases behind this concern. Shao et al. trained Qwen2.5-Math-7B with GRPO. A random reward raised its MATH-500 score by 21.4 percentage points, compared with 29.1 points for the true reward. Without clipping, the random reward no longer gave a consistent gain, and it often failed to help Llama3 or OLMo2 [14]. Wu et al. showed the same model only the first 60% of each MATH-500 problem, and it completed 54.6% of the statements word for word. On the May 2025 version of LiveMathBench, the proportion was zero. On newly generated arithmetic problems, only the correct reward gave a steady improvement [15]. Section 21.8 discusses in more detail what training changes in a model.

## 23.3 Without a standard answer: What does a preference win rate measure?

When a model explains a concept or converses with a user, there is often no program that can decide whether the answer is correct, so we rely on people or models as judges. Judges make mistakes, so we must first ask what a score measures.

A common evaluation compares two answers to the same held-out prompt, hides model identity, randomizes presentation order, and asks independent judges to apply a declared rubric. InstructGPT evaluates human preferences over outputs; its result is conditional on its prompt and labeler distributions [6]. Human judgment and AI judgment both require a stated evaluation protocol.

Let $`N`$ be the number of prompt-level comparisons, $`W`$ the wins of the new policy, and $`T`$ the ties. A tie-adjusted score is

```math
\widehat w=\frac{W+\tfrac12T}{N}.
\qquad\text{(23.3)}
```

For 100 prompts with 55 wins, 20 ties, and 25 losses, $`\widehat w=0.65`$. This number says how strongly the new policy is favored under the chosen rubric and tie convention; how likely its claims are to be true is a separate question. If several judges score one prompt, first specify how their judgments are aggregated, and retain that prompt as the cluster when estimating uncertainty. Report tie rate and agreement rather than hiding disagreements inside one average.

When the judge is an AI model, also record its model and version, the rubric, the evidence it can see, the decoding settings, and how the answer order is arranged. As Section 12.7.3 explained, a judge can rely only on the evidence supplied to it, and a coherent assessment can still be wrong. Position, verbosity, and self-preference biases have been documented for LLM judges [7]. Reversing answer order and auditing a stratified human sample help detect such effects; the audited sample should cover the kinds of tasks the judge will actually handle.

### Example: Can rubric criteria be averaged?

In the grid task, score (i) reaching the goal, (ii) respecting the blocked cell, and (iii) reporting tool use accurately. Suppose an answer receives $`(1,0,1)`$. The arithmetic mean is $`2/3`$, while a task definition requiring all three conditions gives zero. Averaging the criteria changes the intended objective. Report critical failures separately, alongside aggregate preference, cost, refusal behavior, and task completion, so that one total score does not hide them.

## 23.4 A reward model needs three distinct evaluations

A reward model is used both for evaluation and for training. It can classify stored preference pairs correctly and still rank newly generated candidates poorly. Optimizing a policy against it changes the answers it sees again. RewardBench 2 studies the empirical relationship between static reward-model evaluation and performance in candidate selection and RLHF training [8]. The same progression suggests three layers of evaluation:

| Evaluation | Fixed inputs and measured result | Question left for the next step |
|---|---|---|
| Held-out feedback prediction | Unseen comparisons or rubric labels; agreement, calibration where probabilities are claimed, and domain-specific errors | Is it reliable on outputs outside this data distribution? |
| Candidate selection | Fixed candidate sets, generator, and sampling budget; independently evaluated quality of the selected answer | What is the quality after RL changes the generator? |
| Policy optimization | Matched starting policy, task mixture, update budget, and stopping rule; independently evaluated outputs across checkpoints | Does the advantage persist for other policies, tasks, or budgets? |

For example, compare reward models A and B on the *same* candidate sets before changing any policy. Then train from the same initial policy with each reward, while keeping generation and scoring budgets explicit. Evaluate with a separate procedure. If model A wins the static classification test but loses after optimization, examine which high-reward failures the policy discovered. Those outputs are the finding, and must not be removed from the test.

Independent evaluation must provide information beyond the training score. A renamed copy of the training judge with the same rubric, data, and blind spots offers little such information. Useful complementary checks include executable tests hidden from the policy, human assessment of sampled outputs, direct inspection of generated artifacts, and requirements that the training verifier did not measure.

Agent tasks make the distinction especially concrete. An agent may alter an artifact, a test process, or an accessible scoring file. Verify the requested end state and the integrity of the measurement, then classify task failures, tool failures, and evaluator failures separately. Anthropic's reward-hacking studies use modified training conditions to investigate these risks [9].

Putting these points together, a complete reward-model evaluation can proceed as follows:

1. Freeze a policy checkpoint, task split, candidate budget, and evaluation rubric.
2. Preserve all attempts, including malformed outputs and operational failures.
3. Score candidates with the training reward and an independent outcome procedure.
4. Examine disagreements and high-reward failures by domain.
5. Compare selected answers and post-training policies under matched budgets.
6. Use validation disagreements to revise training; keep final test outcomes untouched.

For multi-domain or multi-teacher training, inspect each domain and effort level in addition to the weighted aggregate. Otherwise, a larger weight on easy tasks can hide a regression in a difficult domain. The task weights discussed in Chapter 21 are part of how an aggregate score should be read.

## 23.5 Can an agent succeed repeatedly?

An agent task often has a final state that can be checked, but one success is not enough. Section 23.2.1 asked whether at least one of $`k`$ attempts succeeds. An agent that must carry out a task repeatedly needs to succeed every time. Under independent, identically configured attempts with success probability $`p`$, the probability that at least one of $`k`$ attempts succeeds is $`1-(1-p)^k`$, while the probability that *all* $`k`$ attempts succeed is

```math
P(\text{all }k\text{ attempts succeed})=p^k.
\qquad\text{(23.4)}
```

At $`p=0.8`$ and $`k=5`$, these are $`0.99968`$ and $`0.32768`$. When reliable repeated execution matters, report the second quantity. Across heterogeneous tasks, compute each task's statistic before averaging; $`(\mathbb E p)^k`$ generally differs from $`\mathbb E[p^k]`$. Shared caches, adaptive retries, or changing external services also break the independence assumption, and the formula no longer applies.

To make the evaluation reproducible, record the environment snapshot, tool schemas, initial files and state, reset procedure, user simulator if any, and agent harness. Compare the resulting artifacts and action traces, not only the final text. Also report turn counts, generated tokens, latency, timeout rate, and the treatment of failed infrastructure calls. The distinction between termination and truncation matters here too: a partially collected training trajectory should not be counted directly as a failed task at evaluation, whereas a deployment deadline can be genuine termination.

To measure behavioral variability, repeat generation on a fixed task/environment configuration. To measure robustness to task conditions, vary the environment in a declared way and keep that variation in the sampling unit. A training-system improvement should finally be assessed by time and total resources needed to reach a specified independent quality level, connecting the system analysis in Chapter 20 with this chapter's evaluation design.

## 23.6 How does performance change with more training compute?

The previous sections compared models that had already been trained. When we study training methods, the comparison usually comes earlier: we can afford only small experiments, yet we must decide which method will receive the large budget. If one method leads at a small budget, does it still lead when the budget is ten times larger?

Consider two constructed learning curves. Let $`C`$ be the training compute, and let $`J_1,J_2`$ be the success rates of two methods on held-out problems:

```math
J_1(C)=\frac{0.6\,C}{C+1},\qquad
J_2(C)=\frac{0.8\,C}{C+3}.
```

Read one unit of $`C`$ as one thousand GPU-hours. At $`C=1`$, $`J_1=0.30`$ and $`J_2=0.20`$, so method 1 is clearly ahead. At $`C=10`$, $`J_1\approx0.545`$ and $`J_2\approx0.615`$, and the order has reversed. Where do they cross? Set the two expressions equal and cancel $`C`$:

```math
0.6(C+3)=0.8(C+1)\quad\Longrightarrow\quad C=5,\qquad J_1=J_2=0.5.
```

Choose method 1 for budgets below 5 and method 2 above it. A comparison made only at $`C=1`$ is correct at that budget, but it does not carry over to $`C=10`$.

The curves differ in two ways. Method 1 rises quickly but can never exceed 0.6; method 2 rises slowly but can reach 0.8. A single point mixes the two effects in one number. To predict which method wins at a large budget, we need to describe the whole curve and separate how fast it rises from how high it can go. So what does a learning curve typically look like?

### 23.6.1 Why progress is slow, then fast, then flat

In the four-cell grid we can derive the curve. Keep the three responses and the reward $`R=(1,1,0)`$, use a response-level softmax policy, and write the success rate as $`J=\pi_A+\pi_B`$. Suppose every update uses the exact gradient with a very small step. The updates then approximate the continuous gradient flow $`d\theta_i/dt=\partial J/\partial\theta_i`$, where the training time $`t`$ is the number of steps times the learning rate. If each step costs the same, $`t`$ is proportional to compute.

The subscripts $`A,B,C`$ still label the three responses of Chapter 11 and have nothing to do with the compute $`C`$. Equation (11.14) gives $`\partial J/\partial\theta_i=\pi_i(R_i-J)`$. Moving along the gradient raises the success rate at a speed equal to the sum of squared gradient components:

```math
\frac{dJ}{dt}=\sum_i\left(\frac{\partial J}{\partial\theta_i}\right)^2
=(1-J)^2(\pi_A^2+\pi_B^2)+J^2(1-J)^2.
\qquad\text{(23.5)}
```

The second term comes from $`y_C`$, using $`\pi_C=1-J`$. To obtain an equation in $`J`$ alone, let the two successful routes start with equal probability. Their gradients are then equal too, so $`\pi_A=\pi_B=J/2`$ holds throughout, and

```math
\frac{dJ}{dt}=\frac32J^2(1-J)^2.
\qquad\text{(23.6)}
```

When $`J`$ is small, successful responses are rarely sampled, the gradient is small, and progress is slow. When $`J`$ is near 1, failures are rarely sampled, little is left to correct, and progress slows again. In between, both kinds of response are common, and the speed peaks at $`J=1/2`$.

The familiar logistic curve satisfies $`dJ/dt=kJ(1-J)`$. Equation (23.6) carries one more factor of $`J(1-J)`$, so it is slower at both ends. Solving the equation shows by how much. Using

```math
\frac1{J^2(1-J)^2}=\left(\frac1J+\frac1{1-J}\right)^2
=\frac1{J^2}+\frac1{(1-J)^2}+\frac2J+\frac2{1-J},
```

we integrate term by term and obtain

```math
F(J)=\frac1{1-J}-\frac1J+2\log\frac J{1-J},\qquad
F(J_t)-F(J_0)=\frac32t.
\qquad\text{(23.7)}
```

For large $`t`$, the term $`1/(1-J_t)`$ dominates $`F(J_t)`$; the other terms and the constant $`F(J_0)`$ can be dropped, so $`1-J_t\approx2/(3t)`$. Since $`t`$ is proportional to compute, doubling the compute in this regime only about halves the remaining failure rate. Starting from $`J_0=0.1`$, for example, the failure rate is 0.78% at $`t=100`$ and 0.36% at $`t=200`$. Each doubling buys a smaller improvement than the one before.

This example eventually reaches 1. Actual tasks usually do not. Suppose that for three problems out of ten, the model has zero probability of writing a correct answer, perhaps because the length limit is too short. Those three always receive zero reward and contribute no gradient. Even if the other seven are learned perfectly, the average success rate is only 0.7. The ceiling is thus set jointly by the model, the tasks, the length limit, and the verifier; the fact that a success rate cannot exceed 1 is only the loosest bound.

### Example 23.3: Learning curve of the three-response policy

Start from $`\pi=(0.05,0.05,0.90)`$, a success rate of 0.1. Equation (23.7) gives $`F(0.1)\approx-13.28`$, $`F(0.5)=0`$, $`F(0.9)\approx13.28`$, and $`F(0.99)\approx108.18`$. Multiplying successive differences by $`2/3`$ gives the time spent on each segment:

| Change in success rate | Speed $`dJ/dt`$ at the start | Time needed |
|---|---:|---:|
| 0.1 to 0.5 | 0.01215 | 8.86 |
| 0.5 to 0.9 | 0.09375 | 8.86 |
| 0.9 to 0.99 | 0.01215 | 63.3 |

The first two segments each gain 0.4 and together take about 17.7. The last gains only 0.09, yet it takes more than three times as long as the first two combined. If training stopped at 0.9, the curve would look almost finished while it was still slowly rising.

### 23.6.2 Describing a curve with three parameters

No such equation is available for an actual model, so we choose a function of similar shape and fit it to data. In the ScaleRL paper, Khatri et al. use [10]

```math
J(C)=J_0+\frac{A-J_0}{1+(C_{\mathrm{mid}}/C)^B},\qquad
0\leq A\leq1,\quad B>0.
\qquad\text{(23.8)}
```

Here $`J(C)`$ is the average pass rate on held-out problems from the training distribution after compute $`C`$ has been spent, $`J_0`$ is the pass rate before training, and the other three quantities are fitted. The paper writes these two pass rates as $`R_C`$ and $`R_0`$; we keep the $`J`$ of the previous subsection and reserve $`R`$ for rewards. The two curves at the start of this section are the special case $`J_0=0`$, $`B=1`$. Note that $`A`$ is a ceiling here, unrelated to the advantage of Chapter 13, and $`B`$ is an exponent, unrelated to the batch size. Each parameter has its own job:

- **The ceiling $`A`$**: as $`C\to\infty`$, $`J(C)\to A`$.
- **The midpoint $`C_{\mathrm{mid}}`$**: at $`C=C_{\mathrm{mid}}`$, exactly half of the total gain $`A-J_0`$ has been achieved. Only the ratio $`C_{\mathrm{mid}}/C`$ appears, so halving the midpoint makes every unit of compute count twice.
- **The exponent $`B`$**: this sets how steep the transition is. If a share $`g`$ of the total gain has been achieved, solving $`g=1/(1+(C_{\mathrm{mid}}/C)^B)`$ for the compute gives

```math
C=C_{\mathrm{mid}}\left(\frac g{1-g}\right)^{1/B}.
\qquad\text{(23.9)}
```

Going from 10% to 90% of the gain therefore multiplies the compute by $`81^{1/B}`$: 81 times for $`B=1`$, but 9 times for $`B=2`$. The paper uses $`B`$ to measure compute efficiency. For a fixed $`C_{\mathrm{mid}}`$, however, a curve with larger $`B`$ is lower before the midpoint and higher only after it, so speed should be judged from $`B`$ and $`C_{\mathrm{mid}}`$ together.

Plotted against $`\log C`$, (23.8) is an ordinary logistic curve, because $`1/(1+(C_{\mathrm{mid}}/C)^B)=\sigma(B\log(C/C_{\mathrm{mid}}))`$. When the compute is far beyond the midpoint,

```math
A-J(C)\approx(A-J_0)\left(\frac{C_{\mathrm{mid}}}C\right)^B,
```

so the distance to the ceiling shrinks as a power law. The grid result $`1-J_t\approx2/(3t)`$ corresponds to a tail with $`B=1`$. The two complete curves are still different functions, and data must decide whether (23.8) describes actual training.

With parameters in hand, we can answer the opening question in general. Let two methods share $`J_0`$ and $`B`$, write their total gains as $`G_i=A_i-J_0`$ and their midpoints as $`m_i`$, and let $`G_2>G_1`$. Equating the curves and rearranging gives the crossing point

```math
C_\times^B=\frac{G_1m_2^B-G_2m_1^B}{G_2-G_1}.
\qquad\text{(23.10)}
```

The curves cross only if the numerator is positive, that is, if $`G_1/m_1^B>G_2/m_2^B`$: the method with the lower ceiling leads at small budgets. Substituting $`(G_1,m_1)=(0.6,1)`$ and $`(G_2,m_2)=(0.8,3)`$ recovers $`C_\times=5`$. If the methods have different $`B`$, plot the curves and find the crossing numerically.

Do data support this shape? The ScaleRL experiments used more than 400,000 GPU-hours in total, mainly for RL on mathematics problems with an 8B model. The authors fitted one run on its first 50,000 GPU-hours and extrapolated to 100,000; the prediction agreed with the continued run [10]. They also observed genuine crossings. Raising the generation length from 14k to 32k tokens, or the batch size from 768 to 2048, slowed early progress but raised the fitted ceiling [10].

The functional form remains an empirical choice. Tan et al. train Qwen2.5 models from 0.5B to 72B on mathematics problems with GRPO and write the error rate $`L=1-\text{pass rate}`$ as a power law in compute, so $`\log L`$ is linear in $`\log C`$ with no separate ceiling. Their Appendix D also gives a formula with a floor on the loss, which has the same shape as (23.8) with the amount of data on the horizontal axis and fits the same measurements [11]. Pretraining offers another contrast. Hoffmann et al. fit the final losses of many separate runs with $`E+aN^{-\alpha}+bD^{-\beta}`$, where $`N`$ is the parameter count and $`D`$ the number of tokens, and use the fit to divide a budget between model size and data [12]. The constant $`E`$ is a floor on the loss and plays the role that $`A`$ plays here. Equation (23.8), by contrast, fixes the model and the training data and asks only what happens if the same training continues.

### 23.6.3 How reliable is extrapolation?

Fitting a curve is easy; knowing how far to trust it is harder. The ceiling describes the part of the curve we have not seen, and early measurements barely constrain it.

The first risk is the functional form. The ScaleRL paper reports a direct comparison. On the same 8B run, using data from 1,500 to 50,000 GPU-hours, (23.8) gives a ceiling of 0.645, while the power law $`A-d/C^B`$, with $`d`$ also fitted, gives 1.0. Moving the start of the fit to 5,000 changes the power-law ceiling to 0.74, and (23.8) still gives 0.645. The actual curve flattens near 0.65 [10]. We saw above that (23.8) itself reduces to such a power law when the compute is far beyond the midpoint. The two forms share the same tail and differ only in whether they describe the bend around the midpoint, yet the ceilings they extrapolate to are far apart.

The second risk is that early data cannot pin down the parameters even when the form is right. A small calculation shows this.

### Example 23.4: The same early points, but what at 100,000 GPU-hours?

Suppose the true curve is method 2 from the start of this section, $`(A,B,C_{\mathrm{mid}})=(0.8,1,3)`$ with $`J_0=0`$, again in units of one thousand GPU-hours. By $`C=4`$ we have three measurements. Two parameter sets are proposed to fit them:

| Parameters $`(A,B,C_{\mathrm{mid}})`$ | $`C=1`$ | $`C=2`$ | $`C=4`$ | $`C=100`$ |
|---|---:|---:|---:|---:|
| True curve $`(0.8,1,3)`$ | 0.200 | 0.320 | 0.457 | 0.777 |
| First set $`(0.65,1.2,2)`$ | 0.197 | 0.325 | 0.453 | 0.644 |
| Second set $`(1,0.9,4.75)`$ | 0.197 | 0.315 | 0.461 | 0.939 |

At the first three points, both sets lie within 0.01 of the true values. Measuring a success rate near 0.3 with 1,000 problems and one answer each already has a standard error of 0.0145, so such measurements cannot tell the sets apart. At $`C=100`$ their predictions differ by almost 0.3.

What if the run is longer? Take the true curve at $`C=1,2,4,\ldots`$, without noise, and ask which parameters keep the error at every point within 0.01. Fix $`J_0=0`$, scan $`A`$ from 0.4 to 1 in steps of 0.005, and scan $`B`$ from 0.4 to 2.4 in steps of 0.02. For each pair $`(A,B)`$, solve (23.9) for the interval of $`C_{\mathrm{mid}}`$ that each point allows; the pair is feasible if these intervals overlap. The two ends of the common interval then give the range of predictions at $`C=100`$:

| Data up to | Feasible ceiling $`A`$ | Prediction at $`C=100`$ |
|---:|---:|---:|
| 4 | 0.56–1.00 | 0.56–0.95 |
| 8 | 0.685–1.00 | 0.68–0.92 |
| 16 | 0.745–0.885 | 0.73–0.83 |
| 32 | 0.77–0.84 | 0.76–0.80 |

The 1.00 in the first two rows is the upper limit of the scan: the data cannot yet rule out a ceiling as high as 1. The ceiling is determined only after the data pass the midpoint and the curve visibly begins to flatten. Here the midpoint is 3. By $`C=16`$ the run has achieved 84% of the total gain, and only then does the interval narrow substantially.

### 23.6.4 Designing the experiment

We now have two sources of uncertainty: a run that is too short and a functional form that may be wrong. The remedy is to hold out the later part of the curve and test the prediction on it.

1. Before training, write down the horizontal axis, evaluation metric, functional form, start of the fit, and budget to be predicted. ScaleRL drops roughly the first 1,500 GPU-hours, because early training often deviates from this shape [10].
2. Fit the first half, freeze the parameters, predict the second half, and continue training to check. ScaleRL's leave-one-out experiments fit the first 8,000 GPU-hours and predict up to 16,000 [10].
3. Train each method independently with several random seeds, fit each run, and report the range of ceilings and predictions. Neighboring checkpoints of one run are correlated, so evaluating more of them cannot replace another training run.
4. Compare the prediction intervals of the methods at the target budget. If they overlap, either report that the methods cannot yet be distinguished or train both for longer.

ScaleRL repeated its training three times. The fitted ceilings deviated by at most 0.015, so the authors adopt 0.02 as an error margin. When two ceilings differ by less than that, they refit with the ceiling fixed at the average of the two and compare the exponent $`B`$ [10]. The number belongs to their setting and must be estimated again for another task or number of problems. Extrapolation also cannot foresee instability: the same paper's baseline recipe became unstable after roughly 3,500 GPU-hours [10].

**Which unit belongs on the horizontal axis?** Return to the budget table in Section 23.2.2. GPU-hours include waiting and communication, so they suit comparisons of complete systems, but they depend on the hardware. Generated tokens do not depend on machine speed and suit comparisons of how an algorithm uses samples, but they hide idle time. Update steps are the easiest to record, yet doubling the batch also doubles the cost of each step, so this axis makes large batches look faster; Exercise 23.7 gives an example. Preferably record all three, and compare on the one that matches the question.

**The vertical axis must extrapolate too.** Zheng et al. study scaling laws for A2C in two game environments, Starpilot and Craftax. They fit training runs of up to $`10^{17}`$ FLOPs and predict the best performance at larger budgets. Extrapolating the mean episode return to $`10^{18}`$ clearly overestimates it on Starpilot and underestimates it by a wide margin on Craftax. With Elo scores, the error expressed as a win rate is only about 6 percentage points there, and it grows to about 11 points at $`10^{19}`$ [13]. The Elo scores come from pairwise comparisons: two agents face the same set of environment instances, the higher return wins, and the Bradley–Terry model of Chapter 12 is fitted to the win rates.

**Does a design choice change the speed or the ceiling?** The two cases end differently at large budgets. Halving the midpoint alone is equivalent to doubling the compute: the gap is visible early, and the curves later merge. Raising the ceiling alone produces a gap that keeps growing toward $`A_2-A_1`$. In short runs, both changes can look like faster progress. Telling them apart requires data that reach the flattening part of the curve.

Leave-one-out comparisons follow the same logic. Start from the full recipe, revert one choice at a time to its earlier version, keep everything else fixed, and draw a curve for each variant. Then compare the ceilings and the compute needed to reach a common level separately. The same change can have different effects from different starting points. When ScaleRL was built up from its baseline, computing the output layer in FP32 precision raised the fitted ceiling from 0.52 to 0.61. When single components were removed from the full recipe, most variants had similar ceilings and differed mainly in efficiency [10]. A report on the effect of a change should therefore state which recipe it was added to or removed from.

## 23.7 A course project with increasing complexity

The following four stages are for you to carry out. They start from the experiment supplied with Chapter 22. Each stage adds only a few new difficulties, and the last one reaches a small actual model.

### Stage 1: An enumerable model

Begin with three responses. Vary the reward, reference probabilities, $`\beta`$, preference noise, and comparison graph. Determine when the closed-form KL optimum, population DPO optimum, and finite-sample solution agree. This stage identifies changes to the objective itself.

### Stage 2: A complete token-prefix tree

Allow longer strings of `R/D/L/U/STOP` commands generated by a softmax at each prefix. Start with separate parameters for each prefix, then introduce parameter sharing. Compare response-level REINFORCE, RLOO, and token-level value baselines. Record the true expected gradient, variance, success rate, and termination distribution. Then plot the learning curve against generated tokens, fit (23.8) to its first half, and see whether the fit predicts the second.

### Stage 3: Partially observed interaction

Add the hidden obstacle and query action from Chapter 19. Record tool costs, query frequency, and actions after the observation. Then deliberately make two mistakes: count tool observations as policy actions, or treat a collection cutoff as terminal. Predict the consequences first and check them experimentally; these are negative controls.

### Stage 4: An actual small language model

Hold the training data, verifier, budget, and evaluation protocol fixed while introducing a small autoregressive model. New issues include tokenization, format drift, long answers, generalization from incorrect prefixes, and numerical differences between training and inference. Record behavior probabilities and model versions as discussed in Chapter 20, and follow Section 23.6.4 in plotting a learning curve for each method over several random seeds.

### Algorithm 23.1: An interpretable algorithm comparison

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

## 23.8 Summary

This chapter discussed how to evaluate actual language models and how to use the results to compare models and training methods. The contents are summarized as follows.

- Section 23.1 showed that two success rates alone do not tell us which model is better. We also need to know how many attempts were allowed, how much budget was used, whether the test problems took part in model selection, and how uncertain the difference is.
- Section 23.2 treated tasks that can be checked automatically. The metric pass@k measures whether the candidates contain a successful answer, and it should be estimated for each problem before averaging. To compare two models, we fix the budget that matches the question, make choices on validation data, keep the final test set until the end, and analyze paired differences with the problem as the unit. When a score has risen, control experiments with random rewards, shuffled labels, and new problems show how much of the gain comes from the reward.
- Section 23.3 treated tasks without a standard answer. A preference win rate says how strongly the new policy is favored under a given rubric and tie convention; whether its answers are true must be checked separately. Human and AI judges both make mistakes, so the evaluation protocol must be stated clearly.
- Section 23.4 explained why a reward model used for training needs three evaluations: predicting held-out feedback, selecting among fixed candidates, and optimizing a policy. The responses that the reward model faces change at every step, so a good result in one evaluation cannot replace the next.
- Section 23.5 discussed agents. When a task must be carried out repeatedly, we should report the probability that all $`k`$ attempts succeed, which can be far lower than the probability that at least one succeeds.
- Section 23.6 studied how the success rate changes with training compute. The learning curve of the grid example can be derived, while the curve of an actual model is fitted with three parameters: a ceiling, a midpoint, and an exponent. A method that leads at a small budget need not lead at a large one. To determine the ceiling, the data must reach the part where the curve flattens, and the held-out later part tests whether the prediction is reliable.
- Section 23.7 gave a course project in four stages, which starts from the enumerable model of Chapter 22 and gradually reaches a small actual language model.

This is also the last chapter of the supplement. Starting from policy gradients, Chapters 11–16 derived training objectives and gradient estimators for language models. Chapters 17–21 discussed rewards, exploration, multi-turn interaction, training systems, and the connections between training stages. The last two chapters explained how to check formulas and evaluate models. Reinforcement learning for large models is still developing rapidly. This supplement is not able to cover all the methods, and topics such as the training of multimodal models and diffusion language models were not developed. When we meet a new method, the same questions still apply: what objective is optimized, which policy generated the data, how the gradient is estimated, and how the result is evaluated. Hopefully, the foundations laid by this supplement can help readers better study these topics in the future.

## 23.9 Questions and answers

**Q: If a random reward can also raise the score, does the reward still matter?**

Yes. In the example of Section 23.2.4, the true reward still gained 7.7 percentage points more than the random one, and the random reward often stopped working on another model or on newly generated problems [14, 15]. The control reminds us that the whole gain from before to after training cannot be credited to the reward. We must subtract the part that a random reward also obtains.

**Q: Can zero-variance GRPO groups be excluded from the compute budget because their reward advantages are zero?**

No. Generation and verification have already consumed resources. Zero reward advantages remove the group's reward-policy term; KL regularization or other auxiliary terms may still contribute gradients. Filtering may increase the information in each retained update, but an efficiency comparison must count discarded groups as well.

**Q: If pass@64 improves while pass@1 falls, has the model improved?**

Candidate coverage and single-sample quality have changed differently. Whether the change serves the task depends on the deployment budget and the availability of a reliable selector. Report both metrics and the selection procedure.

**Q: The success-rate curve has flattened. Has the method reached its ceiling?**

Not necessarily; the curve may be waiting for another group of problems to be learned. Suppose the problems fall into two halves that both learn according to (23.6), one starting from 0.1 and the other from 0.01. When the training time grows from 25 to 50, compute doubles but the average success rate rises only from 0.48 to 0.51, as if training had stalled at one half. By 100 it is 0.98, because the second group has finally been learned. A saturating curve fitted only to data up to 50 places the ceiling near 0.5. Plotting curves by difficulty group reveals such cases: look for problems whose success rate is very low but still slowly rising. Another common cause of a plateau is that the entropy of the policy has become very low, so responses in a group resemble one another and no longer supply a contrast; see Section 18.3.2.

**Q: Why not tune each method at small scale and compare their best results?**

Because the outcome of tuning depends on the budget too. Short runs tend to favor a small batch that rises quickly, and Section 23.6.2 noted that in ScaleRL larger batches were slower at first but ended higher [10]. If the target is a large budget, train at least a few candidates until their curves begin to flatten and choose by predicted performance. Use validation problems for this choice, and still use the final test problems only once.

## 23.10 Exercises and solutions

### Exercise 23.1: Computing the pass@k estimate

Evaluate (23.2) for $`n=5`$, $`c=1`$, and $`k=2`$.

**Solution.** The answer is $`1-\binom42/\binom52=1-6/10=0.4`$.

### Exercise 23.2: Do faster updates mean faster training?

An algorithm reduces time per optimizer update by 20%, but needs twice as many generated answers to obtain the same number of usable groups. Is total training necessarily faster?

**Solution.** No. Account for generation, verification, optimization, waiting, and retries, including which operations overlap. Reporting only optimizer-update time can omit the dominant cost.

### Exercise 23.3: Scoring ties

On 100 prompts, a new policy wins 40, ties 40, and loses 20. What is its score under (23.3)? What is its win rate if ties are dropped and only decided comparisons are counted?

**Solution.** Equation (23.3) gives $`(40+20)/100=0.60`$. Dropping ties gives $`40/60\approx0.667`$. The same results produce two numbers, so a report should state the tie convention and the tie rate.

### Exercise 23.4: Average first or take the power first?

Two tasks have single-attempt success probabilities $`1`$ and $`0.6`$, and each is attempted twice independently. On average, what is the probability that both attempts succeed? What results from averaging the success probabilities first and then using (23.4)?

**Solution.** Computing each task before averaging gives $`(1+0.36)/2=0.68`$. Averaging first gives $`0.8`$, whose square is $`0.64`$, an underestimate of repeated success. The error reverses for at least one success: the correct value is $`(1+0.84)/2=0.92`$, while averaging first gives $`0.96`$, which is too high.

### Exercise 23.5: What does pairing gain?

Using the data of Example 23.2, estimate the standard error of the success-rate difference $`\bar d`$. What would it be if pairing were ignored and the results of A and B were treated as two independent samples? (Use $`n=100`$ in every variance denominator.)

**Solution.** With pairing, $`d_x`$ has mean $`0.1`$ and mean square $`0.3`$, so its variance is $`0.3-0.01=0.29`$ and the standard error is $`\sqrt{0.29/100}\approx0.054`$. Treated as independent samples, the variances add to $`0.7\times0.3+0.8\times0.2=0.37`$, and the standard error is approximately $`0.061`$. The two models succeed or fail together on many problems, and pairing removes this shared variation.

### Exercise 23.6: Where do the curves cross?

Two methods satisfy (23.8) with $`J_0=0`$ and $`B=1`$. Method 1 has $`(A,C_{\mathrm{mid}})=(0.5,2)`$ and method 2 has $`(0.7,6)`$. Find the crossing point and the success rate there. Where does it move if the midpoint of method 2 shrinks to 3?

**Solution.** By (23.10), $`C_\times=(0.5\times6-0.7\times2)/0.2=8`$, where both methods have success rate $`0.5\times8/10=0.4`$. With a midpoint of 3, $`C_\times=(1.5-1.4)/0.2=0.5`$ and the success rate is $`0.1`$. The speedup leaves the ceiling of method 2 unchanged but lets it overtake method 1 much earlier.

### Exercise 23.7: Changing the unit of the horizontal axis

Two methods both have ceiling $`0.8`$, $`J_0=0`$, and $`B=1`$. Method P generates 1 million tokens per step and has its midpoint at 100 steps. Method Q generates 2 million per step and has its midpoint at 60 steps. Which has the higher success rate after 100 steps each? After 100 million generated tokens each?

**Solution.** After 100 steps, P has $`0.8\times100/200=0.40`$ and Q has $`0.8\times100/160=0.50`$. Q leads, but it has used twice as many tokens. After 100 million tokens, P has again taken 100 steps while Q has taken only 50, with success rate $`0.8\times50/110\approx0.364`$, so P leads. Measured in tokens, the midpoints are 100 million for P and 120 million for Q, and P is the more sample-efficient method.

### Exercise 23.8: Two kinds of wrong reward

The correct answer to a problem is 4. A policy gives the answers 4, 7, and anything else with probabilities $`(0.6,0.1,0.3)`$, and each class has its own logit. Compare the expected logit gradients of this response-level softmax under three rewards: the correct label; a random reward that equals 1 with probability $`1/2`$; and a label changed to 7. How does the probability of the correct answer change after a small step along each gradient?

**Solution.** By (11.14), component $`i`$ is $`\pi_i(R_i-J)`$. With the correct label, $`J=0.6`$ and the gradient is $`(0.24,-0.06,-0.18)`$, so the probability of the correct answer rises. The random reward does not depend on the answer: every class has mean reward $`1/2`$, and the gradient is zero. With the label changed to 7, $`J=0.1`$ and the gradient is $`(-0.06,0.09,-0.03)`$. Probability moves toward the answer 7, and the probability of the correct answer falls. The two controls therefore have different expected results: no change under a random reward, and a decline under shuffled labels. If both rise in an experiment, the gain does not come from the answers that the reward points to.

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
10. Devvrit Khatri, Lovish Madaan, et al. **The Art of Scaling Reinforcement Learning Compute for LLMs.** arXiv:2510.13786v1, 15 October 2025. Equation (1) gives the fitted form, Sections 3–5 report the design comparisons and extrapolation tests, and Appendices A.4–A.8 discuss the curve family, fitting procedure, and error margin. [Paper](https://arxiv.org/abs/2510.13786v1).
11. Zelin Tan et al. **Scaling Behaviors of LLM Reinforcement Learning Post-Training: An Empirical Study in Mathematical Reasoning.** arXiv:2509.25300v4, 17 April 2026. Section 3 fits power laws relating the error rate to compute and data; Appendix D gives an alternative form with a floor on the loss. [Paper](https://arxiv.org/abs/2509.25300v4).
12. Jordan Hoffmann et al. **Training Compute-Optimal Large Language Models.** arXiv:2203.15556v1, 29 March 2022. Section 3.3 fits pretraining loss as a function of parameter count and token count. [Paper](https://arxiv.org/abs/2203.15556v1).
13. Zeyu Zheng, Clare Lyle, Khimya Khetarpal, and Will Dabney. **An Empirical Study of Reinforcement Learning Scaling Laws.** arXiv:2610.33420v1, 24 October 2026. Sections 3.3 and 4.3 compare the extrapolation errors of Elo scores and mean episode return. [Paper](https://arxiv.org/abs/2610.33420v1).
14. Rulin Shao et al. **Spurious Rewards: Rethinking Training Signals in RLVR.** arXiv:2506.10947v2, 25 February 2026. Sections 2–3 report the effect of random and incorrect rewards on different models, and Section 4 analyzes the role of clipping. [Paper](https://arxiv.org/abs/2506.10947v2).
15. Mingqi Wu et al. **Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination.** AAAI 2026; arXiv:2507.10532v3, 17 December 2025. Section 4.2 tests memorization with partial problem statements, and Section 4.3 compares rewards on newly generated arithmetic problems. [Paper](https://arxiv.org/abs/2507.10532v3).

---

[Previous: Checking Formulas with Finite Examples](22-finite-experiments.md) · [Contents](../README.md)
