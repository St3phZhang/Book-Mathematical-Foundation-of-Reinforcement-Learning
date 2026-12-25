# Chapter 22: Checking Formulas with Finite Examples

![Figure 22.1: Where we are in this book](../../examples/figures/map-22-en.svg)

**Figure 22.1** Where we are in this book.

The preceding chapters derived many formulas. This chapter tests them in a small environment where every outcome can be enumerated: it compares the end points and paths of two optimization procedures, checks the expectation of gradient estimators, and then examines termination, truncation, and off-policy corrections. By the end, you should be able to distinguish mathematical identities, properties of estimators, and optimization results in finite models, and to say what a numerical check establishes. The evaluation of actual language models is left to Chapter 23.

All sections are best read in order. Section 22.5.2 uses V-trace from the optional Section 20.6; skip that subsection for now if you have not read it.

## 22.1 Motivating question: What does an increasing reward show?

Suppose that training raises the mean reward from 0.5 to 0.8. What have we learned? Before answering, we need to know whether the tasks became easier, the verifier became more permissive, the answers used more computation, or the sampling policy changed. We also need to check performance on independent test data.

Derivations and large-scale experiments each answer part of the question. A derivation gives a conclusion with specified conditions: for example, a leave-one-out baseline preserves the expected gradient under independent on-policy sampling. The final success rate of a complex system has to be measured. Conversely, a higher benchmark score tells us that the whole system performs better, while the bias of its gradient estimator is still a matter for derivation or enumeration.

We therefore proceed in two steps. This chapter checks formulas in a small environment where every outcome can be enumerated, gradually adding sampling and trajectory boundaries. How to report success rates for actual models, and how to evaluate answers that have no standard solution, is the subject of Chapter 23. At each step, we identify what an experiment measures before deciding what conclusions it supports.

## 22.2 What the accompanying experiment does

The supplement provides [toy_text_policy.py](../../examples/toy_text_policy.py). It uses Python and NumPy to optimize a softmax policy over three complete responses. Matplotlib is optional and is used only for plotting. From the repository root, run:

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_policy.py --check --plot --output /tmp/llm-rl-results
```

The outputs are `report.json`, `training.csv`, and, when plotting is enabled, `convergence.svg`. Saved results are available in [examples/results](../../examples/results/). The script does not download a model or call an external inference service [1].

The experiment checks mathematical expressions and finite-policy optimization. It contains no Transformer, natural-language generalization, GPU communication, learned reward model, or realistic long response, and an update on the plot does not correspond to a fixed amount of computation in a real system. Which algorithm is faster or better on actual LLMs must be evaluated separately, using the methods of Chapter 23.

## 22.3 Experiment 1: KL-regularized policy optimization and population DPO

Chapter 14 showed that, under certain conditions, DPO and KL-regularized policy optimization share the same optimum. The first experiment checks this claim and compares the paths taken by the two optimization procedures.

### 22.3.1 Computing the correct answer first

To test an optimization result, we want an answer that does not depend on the optimization itself. Use the three responses to the word problem of Chapter 11 and the reference probabilities

```math
\pi_{\mathrm{ref}}=(0.5,0.25,0.25).
```

To distinguish the two correct responses, this experiment deliberately uses the optimization reward $`R=(2,1,0)`$, which says that the user prefers the expression in the order of the problem, and sets $`\beta=1`$. The original indicator of a correct answer remains $`(1,1,0)`$. We record these quantities separately: a preference score and a task success rate answer different questions.

By the derivation in Chapter 12, the exact optimal policy is

```math
\pi_i^*=\frac{\pi_{\mathrm{ref},i}e^{R_i}}
{\sum_j\pi_{\mathrm{ref},j}e^{R_j}}
\approx(0.79897261,0.14696280,0.05406459).
\qquad\text{(22.1)}
```

This gives a target that can be computed without either optimization routine. We next approach it in two ways.

The first method uses the exact gradient of

```math
J(\theta)=\sum_i\pi_{\theta,i}R_i
-\beta\sum_i\pi_{\theta,i}\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}.
\qquad\text{(22.2)}
```

Let

```math
f_i=R_i-\beta\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}.
```

For softmax logits, $`\partial\pi_j/\partial\theta_i=\pi_j(\mathbf1\lbrace i=j\rbrace -\pi_i)`$. Differentiating (22.2) directly gives an additional $`-\beta`$ inside each coefficient. This constant sums to zero because $`\sum_j\partial\pi_j/\partial\theta_i=0`$. The resulting gradient is

```math
\frac{\partial J}{\partial\theta_i}
=\pi_{\theta,i}\left(f_i-\sum_j\pi_{\theta,j}f_j\right).
\qquad\text{(22.3)}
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
\qquad\text{(22.4)}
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
\qquad\text{(22.5)}
```

where $`e_i`$ is the unit vector indexed by $`i`$. Both methods now have explicit gradients that can be checked without automatic differentiation. At the optimum (22.1), $`\Delta_{ij}=R_i-R_j`$, so every pair's predicted probability equals its true comparison probability and the population DPO loss is minimized. This is the correspondence established in Chapter 14 and the original DPO paper [2].

### 22.3.2 Results of the supplied run

| Method | $`P(y_A)`$ | $`P(y_B)`$ | $`P(y_C)`$ |
|---|---:|---:|---:|
| Closed-form optimum | 0.79897261 | 0.14696280 | 0.05406459 |
| Exact policy gradient, 3,000 updates | 0.79897261 | 0.14696280 | 0.05406459 |
| Population DPO, 3,000 updates | 0.79897261 | 0.14696280 | 0.05406459 |

Both methods use learning rate 0.3 and start from the reference policy. The numbers come from the accompanying script [1].

The endpoints agree. Do the paths agree as well? The first step already answers the question. At initialization, (22.3) gives ascent direction $`(0.375,-0.0625,-0.3125)`$. Negating (22.5) and averaging the three pairs instead gives approximately $`(0.203952,0,-0.203952)`$. These vectors are not parallel: DPO initially leaves the second logit unchanged, while the reward objective decreases it. What agrees in the table is the optimum; the same learning rate, or the same single update, represents different progress in the two methods.

![Figure 22.2: Objective value and distance to the optimum for the two methods](../../examples/figures/finite-convergence-en.svg)

**Figure 22.2** Optimization by exact policy gradient and population DPO, recorded every 10 steps. Left: the KL-regularized objective over the first 100 steps. Right: the $`L_1`$ distance to the closed-form solution, on a logarithmic axis.

In Figure 22.2, the two methods differ clearly over the first few dozen steps: the policy gradient raises the objective faster at first, and DPO gets closer to the optimum later. Both error curves end near $`10^{-15}`$, the precision of floating-point numbers. DPO here satisfies the conditions for the correspondence in Chapter 14: a complete comparison graph, exact population preference probabilities, and a policy family that can represent the optimum. Sparse noisy labels, missing comparison edges, limited model capacity, or an inconsistent reward scale would require a new analysis.

## 22.4 Experiment 2: Does a baseline preserve the gradient?

Experiment 1 kept updating the policy. We now hold the policy fixed and ask a single question: does a gradient estimated from samples equal the true gradient on average?

Restore the binary task reward $`R=(1,1,0)`$ and fix the policy at $`(0.5,0.25,0.25)`$. Chapter 11 gives the exact logit gradient

```math
g=(0.125,0.0625,-0.1875).
\qquad\text{(22.6)}
```

Take a group size of $`K=4`$ and draw responses independently. There are $`3^4=81`$ ordered groups. Write a group as $`\mathsf g=(i_1,i_2,i_3,i_4)\in\lbrace A,B,C\rbrace ^4`$, with probability $`P(\mathsf g)=\prod_{k=1}^4\pi_{i_k}`$. For advantages $`A_k(\mathsf g)`$, enumerate

```math
\widehat g(\mathsf g)=\frac14\sum_{k=1}^4
 A_k(\mathsf g)(e_{i_k}-\pi),\qquad
\mathbb E[\widehat g]=\sum_{\mathsf g\in\{A,B,C\}^4}
 P(\mathsf g)\widehat g(\mathsf g).
```

For example, $`(A,B,C,C)`$ has probability $`(1/2)(1/4)^3=1/128`$. Its rewards are $`(1,1,0,0)`$, with mean $`1/2`$ and population standard deviation $`1/2`$. Standardization gives advantages $`(1,1,-1,-1)`$, so its estimate is $`(1/4,1/4,-1/2)`$ and its contribution to the sum is $`(1/512,1/512,-1/256)`$. Repeating this calculation over all 81 groups gives the exact expectation; a large Monte Carlo run is unnecessary.

| Advantage construction | First component of expected gradient | Relationship to the true gradient |
|---|---:|---|
| True objective gradient | 0.12500000 | Reference value |
| $`R_i-\bar R`$, including the current sample | 0.09375000 | A factor of $`3/4`$ |
| Leave-one-out baseline, RLOO | 0.12500000 | Equal |
| Normalization by within-group standard deviation | 0.20562897 | Scale and weighting have changed |

The last row isolates the standardized group advantage used in GRPO, without PPO clipping, KL regularization, or length normalization. The script uses the population standard deviation within each group and assigns zero advantage when that standard deviation is zero [1].

For this one-input, binary-reward example, the standardized expected gradient has the same direction as the original gradient, as if only the learning rate had changed. With several inputs or reward levels, however, different groups can receive different scaling. Their relative contributions then change, and standardization can no longer be treated as a learning-rate adjustment.

### How should we test a new baseline?

First freeze the policy and input distribution. Compare the estimator's expectation with the true gradient. Separate reward randomness, sampling randomness, and changes caused by optimization. If a baseline uses information about the current action, examine its correlation with the score function. Finally, add clipping and normalization one at a time so that their effects remain identifiable.

## 22.5 Experiment 3: Termination, truncation, and off-policy corrections

In the first two experiments, every response was complete and the sampling policy was the policy being evaluated. How should the calculation change when a trajectory is cut at a boundary, or when the data come from another policy?

### 22.5.1 Boundary conditions for GAE

Consider a trajectory segment with rewards $`(0,1)`$ and value estimates $`(0.4,0.7)`$. Set $`\gamma=1`$ and $`\lambda=0.9`$. The GAE recurrence from Chapter 13 can then be evaluated by hand [3].

If the second step truly terminates the task, its successor value is zero. Hence

```math
\delta_2=1-0.7=0.3,\qquad
\delta_1=0+0.7-0.4=0.3,
```

```math
\widehat A_2=0.3,\qquad
\widehat A_1=0.3+0.9(0.3)=0.57.
\qquad\text{(22.7)}
```

Suppose instead that only the collection window ends. The task permits continuation, and the boundary state has bootstrap value 0.5. Then

```math
\delta_2=1+0.5-0.7=0.8,\qquad
(\widehat A_1,\widehat A_2)=(1.02,0.8).
\qquad\text{(22.8)}
```

Which result is correct depends on the task definition. If the environment's token budget defines genuine termination, the terminal treatment applies. If the training system merely cuts a continuing trajectory into fragments, the continuation value applies. A single undifferentiated “timeout” flag loses this distinction.

### 22.5.2 Clipping importance weights changes the estimate

Now consider data from another policy, using the two-action example in Chapter 20. The behavior policy is $`\mu=(0.8,0.2)`$, the target policy is $`\pi=(0.4,0.6)`$, and the rewards are $`(0,1)`$. Expected reward is 0.2 under the behavior policy and 0.6 under the target. Exact importance weights are $`(0.5,3)`$, giving

```math
\mathbb E_\mu\left[\frac\pi\mu R\right]
=0.8(0.5)(0)+0.2(3)(1)=0.6.
\qquad\text{(22.9)}
```

Capping these weights at one changes the unnormalized weighted mean to 0.2, far below the 0.6 of the target policy.

V-trace in Section 20.6 also caps the weights, but it uses the weighted TD residuals to update values repeatedly, and it does not settle at 0.2. By Theorem 20.2, it settles at the value of another policy. With a cap of one, the probabilities of this policy are proportional to $`\min(\mu,\pi)=(0.4,0.2)`$, which normalizes to $`(2/3,1/3)`$, and its one-step value is $`1/3`$. The first quantity is a clipped reward estimate and the second is the value of this fixed-point policy; they must not be interchanged. Theorem 20.2 also requires that the values be represented by a table and that both policies be stationary [4].

## 22.6 What the mathematical checks establish

The supplied script performs 33 checks, covering formulas from the preceding chapters as well as the three experiments above. For example, the PPO clipping of Chapter 13 is computed once for a positive and once for a negative advantage. For several baselines from Chapter 15, the variance of the gradient is enumerated. For the tool example of Chapter 19, finite differences check the gradient of the two-turn interaction. For the pass@k estimator of Chapter 23, the number of successes is enumerated to verify that it is unbiased [1]. The table in Appendix D.1 lists the question and method of every check.

All 33 checks pass. The largest absolute error is approximately $`1.08\times10^{-10}`$ and comes from numerical finite differences. Passing them shows that these specific expressions and examples agree with one another. Whether a stochastic training procedure converges, or whether a production implementation is correct, requires its own analysis and tests.

When you implement an algorithm yourself, a useful order of verification is:

1. Derive a finite answer independently, so that the implementation is not compared with itself.
2. Check analytic gradients by finite differences at parameters away from nondifferentiable clipping boundaries.
3. Enumerate outcomes to check an estimator's expectation, then use random experiments to investigate variance.
4. Construct deliberate failure cases involving zero probabilities, zero standard deviation, truncation, and incomplete support.
5. Carry established results to larger models while tracking the new sources of error.

## 22.7 Summary

This chapter tested formulas derived in the preceding chapters in a small environment where every outcome can be enumerated. The contents are summarized as follows.

- Section 22.1 explained how derivations and experiments divide the work. A derivation gives a conclusion with specified conditions, while an experiment measures the performance of a whole system. When the reward increases, we should first identify what the experiment measures and then decide what conclusion it supports.
- Section 22.2 introduced the accompanying script. It optimizes a softmax policy over three complete responses. Since every outcome can be enumerated, expectations can be computed exactly.
- Section 22.3 compared KL-regularized policy optimization with population DPO. Both converge to the closed-form optimum of Chapter 12, but even their first steps are not parallel. Sharing an optimum therefore does not mean sharing an optimization path.
- Section 22.4 enumerated 81 ordered groups to test several group baselines. The leave-one-out baseline preserves the expected gradient. A mean that includes the current sample shrinks the expected gradient to $`3/4`$ of its original size, and normalization by the within-group standard deviation changes both scale and weighting. The same procedure, which fixes the policy and compares expectations, can be used to test a new baseline.
- Section 22.5 examined trajectory boundaries and off-policy data. True termination and a collection cutoff use different successor values and therefore give different advantages. The clipped reward estimate and the value of the V-trace fixed-point policy are two different quantities, and neither equals the expected reward of the target policy.
- Section 22.6 summarized the 33 checks and gave an order of verification for readers who implement an algorithm themselves. Passing the checks shows that the expressions and examples agree with one another. Whether training converges, or whether a system is implemented correctly, requires its own analysis and tests.

The results checked here come from the preceding chapters: the closed-form optimum from Chapter 12, advantage estimation from Chapter 13, DPO from Chapter 14, group baselines from Chapter 15, and off-policy corrections from Chapter 20. The responses of an actual model cannot be enumerated and can only be sampled. How to draw reliable conclusions from samples is the subject of the next chapter.

## 22.8 Questions and answers

**Q: What does it show when a numerical check passes once?**

It shows that, for these parameters and this example, the formula agrees with an answer computed independently. How convincing this is depends on the point chosen for the check. For example, if all three responses have the same reward, the true gradient is zero, and a baseline that includes the current sample also gives an expected gradient of zero, so the missing factor $`3/4`$ goes unnoticed. The difference appears in Section 22.4 because the rewards there are $`(1,1,0)`$. We should therefore choose points where the gradient is nonzero and its components differ, and repeat the check with several sets of parameters. Even if every check passes, we have only failed to find an error. That the formula holds for all parameters still has to be derived.

**Q: Why enumerate all 81 groups? Could we estimate the expectation by random sampling?**

We could, but the error would be much larger. In the example of Section 22.4, the first component of the RLOO gradient estimate from one group has a standard deviation of approximately 0.114. Averaging $`N`$ groups gives a standard error of $`0.114/\sqrt N`$, so an error of $`10^{-4}`$ requires about 1.3 million groups. Enumeration computes only 81 groups, and the only remaining error is floating-point rounding, so even a small bias cannot hide. When there are too many outcomes to enumerate, we turn to sampling and report the standard error as well.

**Q: What is the value of a small example if it cannot represent a real model?**

The correct answer to a small example can be computed independently, so it is well suited to finding sign errors, changes in normalization, estimator bias, and wrong gradient paths. Generalization and efficiency have to be studied by experiments on actual models. Each kind of experiment answers its own questions.

**Q: The plot shows DPO and policy gradient reaching the same point. Are they always equivalent?**

No. The experiment was set up to satisfy several conditions: the preferences follow the population Bradley–Terry model, every pair is compared, and the policy family can represent the optimum. Chapter 14 explains what changes when these conditions fail.

## 22.9 Exercises and solutions

### Exercise 22.1: Shifting and scaling rewards

Add 100 to every reward in Experiment 1. Does the closed-form optimum change? What happens if every reward is multiplied by 100 while $`\beta`$ remains fixed?

**Solution.** An additive constant introduces the same multiplicative factor in every unnormalized policy weight, so it cancels. Multiplication increases the reward's strength relative to KL and concentrates the policy. Multiplying $`\beta`$ by 100 as well restores the same optimum, since $`R_i/\beta`$ is unchanged.

### Exercise 22.2: Finite differences and the clipping kink

Why should a finite-difference check avoid a PPO clipping kink?

**Solution.** There may be no unique ordinary derivative at the kink. Left and right differences can follow different branches. First check derivatives inside each smooth region, then check boundary function values and the chosen derivative or generalized-gradient convention separately.

### Exercise 22.3: A missing comparison edge

Remove every preference comparison involving $`y_C`$ from the finite-candidate experiment. Can its relative probability still be uniquely determined?

**Solution.** No. Comparisons between $`y_A`$ and $`y_B`$ constrain their log-probability ratio. They do not identify the total probability assigned to this connected component relative to $`y_C`$. Connectivity of the comparison graph or an additional constraint is required.

### Exercise 22.4: A different group size

Change the group size of Experiment 2 from $`K=4`$ to $`K=2`$. How many ordered groups must be enumerated? What is the first component of the expected gradient for RLOO and for the self-inclusive mean baseline?

**Solution.** There are $`3^2=9`$ ordered groups. RLOO still gives $`0.125`$. The self-inclusive mean baseline carries the factor $`(K-1)/K=1/2`$ and gives $`0.0625`$. The smaller the group, the further this factor is from 1.

### Exercise 22.5: Boundary conditions with full returns

In the example of Section 22.5.1, change $`\lambda`$ to 1 and keep everything else. Compute $`\widehat A_1`$ for true termination and for a truncated collection window.

**Solution.** With true termination, $`\delta_1=\delta_2=0.3`$, so $`\widehat A_1=0.6`$, which equals the return $`1`$ minus $`V(s_1)=0.4`$. With truncation, $`\delta_2=1+0.5-0.7=0.8`$, so $`\widehat A_1=1.1`$, which equals the bootstrapped return $`1.5`$ minus $`0.4`$. The difference $`0.5`$ is exactly the bootstrap value at the boundary.

## References

All examples in this chapter are teaching constructions; numerical values come from the supplied code and data.

1. This supplement's experimental implementation: [toy_text_policy.py](../../examples/toy_text_policy.py); full numerical results: [report.json](../../examples/results/report.json); optimization sequences: [training.csv](../../examples/results/training.csv).
2. Rafael Rafailov et al. **Direct Preference Optimization: Your Language Model is Secretly a Reward Model.** NeurIPS 2023; arXiv:2305.18290v3, 29 July 2024. The reward-policy transformation and preference objective; see Chapter 14 for their assumptions. [Paper](https://arxiv.org/abs/2305.18290v3).
3. John Schulman et al. **High-Dimensional Continuous Control Using Generalized Advantage Estimation.** ICLR 2016; arXiv:1506.02438v6, 20 October 2018. The GAE estimator and value-based temporal-difference construction. [Paper](https://arxiv.org/abs/1506.02438v6).
4. Lasse Espeholt et al. **IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.** ICML 2018, PMLR 80:1407–1416. Section 4 defines V-trace; the fixed-point analysis identifies the effect of clipped importance weights. [Proceedings](https://proceedings.mlr.press/v80/espeholt18a.html).

---

[Previous: Pretraining, Self-Training, Reinforcement Learning, and Distillation](21-pretraining-distillation.md) · [Contents](../README.md) · [Next: Evaluating Actual Language Models](23-evaluation.md)
