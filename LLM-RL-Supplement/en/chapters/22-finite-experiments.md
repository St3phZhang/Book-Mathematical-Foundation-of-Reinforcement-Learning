# Chapter 22: Checking Formulas with Finite Examples

![Figure 22.1: Where we are in this book](../../examples/figures/map-22-en.svg)

**Figure 22.1** Where we are in this book.

The preceding chapters derived many formulas. This chapter checks them in an environment small enough to enumerate every outcome. It compares the end points and paths of two optimization procedures, then the expectation of gradient estimators, and finally termination, truncation, and off-policy corrections.

Read the sections in order. If you have not read about V-trace in Section 20.6, skip the last paragraph of Section 22.5.2.

## 22.1 Motivation: What an increasing reward shows

Suppose that training raises the mean reward from 0.5 to 0.8. The policy may have improved. Or the tasks may have become easier, the verifier more permissive, or the responses more expensive. There is also a less visible possibility: the code computes the wrong gradient, and the reward rises all the same.

Experiments can separate the first few cases; the last one calls for derivation. A higher benchmark score shows that the whole system performs better, not that its gradient estimator is unbiased. Conversely, a derivation can prove that a leave-one-out baseline preserves the expected gradient under independent on-policy sampling, but it cannot give the final success rate of a complex system.

This chapter checks formulas in an environment that can be enumerated. Chapter 23 then evaluates real models.

## 22.2 What the accompanying experiment does

The supplement provides [toy_text_policy.py](../../examples/toy_text_policy.py). It uses Python and NumPy to optimize a softmax policy over three complete responses. Matplotlib is optional and is used only for plotting. From the repository root, run:

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_policy.py --check --plot --output /tmp/llm-rl-results
```

The outputs are `report.json`, `training.csv`, and, when plotting is enabled, `convergence.svg`. Saved results are available in [examples/results](../../examples/results/). The script does not download a model or call an external inference service [1].

The experiment checks formulas. It does not tell us which algorithm is faster or better on real models; that is the subject of Chapter 23.

## 22.3 Experiment 1: KL-regularized policy optimization and population DPO

Chapter 14 showed that, under certain conditions, DPO and KL-regularized policy optimization share the same optimum. The first experiment checks this and compares the paths of the two methods.

### 22.3.1 Computing the correct answer first

To test an optimization result, we need an answer that does not come from the optimization. Use the three responses to the word problem of Chapter 11 and the reference probabilities

```math
\pi_{\mathrm{ref}}=(0.5,0.25,0.25).
```

The reward is the preference score of Chapter 12, $`R=(2,1,0)`$, which says that the user prefers the expression in the order of the problem. Set $`\beta=1`$.

By the derivation in Chapter 12, the exact optimal policy is

```math
\pi_i^*=\frac{\pi_{\mathrm{ref},i}e^{R_i}}
{\sum_j\pi_{\mathrm{ref},j}e^{R_j}}
\approx(0.79897261,0.14696280,0.05406459).
\qquad\text{(22.1)}
```

We now approach this target in two ways.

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

Both methods start from the reference policy with learning rate 0.3 [1].

The endpoints agree, but the paths do not, as the first step already shows. At initialization, (22.3) gives the ascent direction $`(0.375,-0.0625,-0.3125)`$. Negating (22.5) and averaging the three pairs gives approximately $`(0.203952,0,-0.203952)`$. These vectors are not parallel: the first DPO step leaves the second logit unchanged, while the reward objective decreases it.

![Figure 22.2: Objective value and distance to the optimum for the two methods](../../examples/figures/finite-convergence-en.svg)

**Figure 22.2** Optimization by exact policy gradient and population DPO, recorded every 10 steps. Left: the KL-regularized objective over the first 100 steps. Right: the $`L_1`$ distance to the closed-form solution, on a logarithmic axis.

In Figure 22.2, policy gradient raises the objective faster at first, and DPO gets closer to the optimum later. Both error curves end near $`10^{-15}`$, the precision of floating-point numbers. Which method is ahead, however, depends on how the loss is normalized. If the three pair losses are summed instead of averaged, DPO leads from the first step. What belongs to the methods is the direction. Policy gradient multiplies the push on response $`i`$ by $`\pi_i`$, so rare responses move slowly, while DPO here weights every pair equally and has no such factor.

The common end point rests on three conditions: the preference probabilities are exact population values, the comparisons connect all three responses, and the policy family can represent the optimum. With a finite set of noisy labels, or a model that is not expressive enough, the two end points generally separate.

## 22.4 Experiment 2: How baselines affect the expected gradient

Experiment 1 kept updating the policy. We now hold the policy fixed and check whether a gradient estimated from samples equals the true gradient on average.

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

For example, $`(A,B,C,C)`$ has probability $`(1/2)(1/4)^3=1/128`$. Its rewards are $`(1,1,0,0)`$, with mean $`1/2`$ and population standard deviation $`1/2`$. Standardization gives advantages $`(1,1,-1,-1)`$, so its estimate is $`(1/4,1/4,-1/2)`$ and its contribution to the sum is $`(1/512,1/512,-1/256)`$. Repeating this calculation over all 81 groups gives the exact expectation.

| Advantage construction | First component of expected gradient | Relationship to the true gradient |
|---|---:|---|
| True objective gradient | 0.12500000 | Reference value |
| $`R_i-\bar R`$, including the current sample | 0.09375000 | A factor of $`3/4`$ |
| Leave-one-out baseline, RLOO | 0.12500000 | Equal |
| Normalization by within-group standard deviation | 0.20562897 | Scale and weighting have changed |

The last row isolates the standardized group advantage used in GRPO, without PPO clipping, KL regularization, or length normalization. The script uses the population standard deviation within each group and assigns zero advantage when that standard deviation is zero [1].

With one input and a binary reward, the standardized expected gradient has the same direction as the original, as if only the learning rate had changed. With several inputs or reward levels, different groups are scaled by different amounts. Their relative weights then change, and so does the direction.

### Testing a new baseline

First freeze the policy and the input distribution, and compare the expectation of the estimator with the true gradient. Add randomness one layer at a time: keep the reward fixed so that only sampling is random, then let the reward be random as well, and only then let the policy update. A baseline that uses information about the current action may be correlated with the score function and bias the expectation. Add clipping and normalization one at a time too, comparing after each.

## 22.5 Experiment 3: Termination, truncation, and off-policy corrections

In the first two experiments, every response was complete and the sampling policy was the policy being evaluated. This section treats two other cases: a trajectory cut off midway, and data from another policy.

### 22.5.1 Boundary conditions for GAE

Consider two turns of a tool interaction: an agent queries the version of a library and then writes the code. Count each turn as one step, with rewards $`(0,1)`$ and value estimates $`(0.4,0.7)`$, and set $`\gamma=1`$ and $`\lambda=0.9`$. The GAE recurrence of Chapter 13 can then be evaluated by hand [3].

If the task ends once the code is written, the successor value is zero. Hence

```math
\delta_2=1-0.7=0.3,\qquad
\delta_1=0+0.7-0.4=0.3,
```

```math
\widehat A_2=0.3,\qquad
\widehat A_1=0.3+0.9(0.3)=0.57.
\qquad\text{(22.7)}
```

Suppose instead that only the collection window ends here, while the agent still has other files to change, and the boundary state has bootstrap value 0.5. Then

```math
\delta_2=1+0.5-0.7=0.8,\qquad
(\widehat A_1,\widehat A_2)=(1.02,0.8).
\qquad\text{(22.8)}
```

Which result is correct depends on the task. If the token budget is a termination condition set by the environment, treat it as termination. If the training system merely cut a continuing trajectory into pieces, use the continuation value. Recording both cases under the same "timeout" flag loses the distinction.

### 22.5.2 Clipping importance weights changes the estimate

Now consider data from another policy. After `3+4`, the old policy $`\mu`$ writes `EOS` with probability $`0.8`$ and `=7` with probability $`0.2`$; for the new policy $`\pi`$ the two probabilities are $`0.4`$ and $`0.6`$. Writing `EOS` earns zero and writing `=7` earns one, so the expected reward is 0.2 under $`\mu`$ and 0.6 under $`\pi`$. The exact importance weights are $`(0.5,3)`$, giving

```math
\mathbb E_\mu\left[\frac\pi\mu R\right]
=0.8(0.5)(0)+0.2(3)(1)=0.6.
\qquad\text{(22.9)}
```

Capping these weights at one, that is, truncated importance sampling (TIS), changes the weighted mean to 0.2. This is far below 0.6 and no better than making no correction at all.

V-trace also caps the weights but settles at a different number. It updates values with weighted TD residuals, and by Theorem 20.2 it ends at the value of another policy. With a cap of one, the probabilities of that policy are proportional to $`\min(\mu,\pi)=(0.4,0.2)`$, which normalizes to $`(2/3,1/3)`$, and its one-step value is $`1/3`$. Neither the 0.2 of truncated weights nor the $`1/3`$ of V-trace is the 0.6 of the new policy [4].

## 22.6 What the mathematical checks establish

The supplied script performs 36 checks. They include the results of the three experiments above: the end points of training are compared with the closed form, gradients with finite differences, and enumerated expectations with fractions worked out by hand. The others check formulas from earlier chapters, such as the PPO clipping of Chapter 13, the gradient variance of several baselines in Chapter 15, the gradient of the two-turn interaction in Chapter 19, and the pass@k estimator of Chapter 23 [1]. The table in Appendix D.1 lists what each check tests and how.

All 36 checks pass. The largest absolute error is approximately $`1.08\times10^{-10}`$ and comes from finite differences. The formulas agree with the examples. Whether stochastic training converges, and whether a production implementation is correct, is beyond the reach of these checks.

When you implement an algorithm yourself, verify it in this order:

1. Derive a finite answer independently, so that the implementation is not compared with itself.
2. Check analytic gradients by finite differences at parameters away from nondifferentiable clipping boundaries.
3. Enumerate outcomes to check an estimator's expectation, then use random experiments to investigate variance.
4. Build cases that are likely to break the code: zero probabilities, zero standard deviation, truncated trajectories, and outcomes that the behavior policy never produces.
5. Carry established results to larger models while tracking the new sources of error.

## 22.7 Summary

- A higher benchmark score shows that the whole system performs better. Whether the gradient estimator is unbiased has to be checked by derivation or enumeration (Section 22.1).
- KL-regularized policy optimization and population DPO converge to the same closed-form optimum, but their directions differ from the first step (Section 22.3).
- A leave-one-out baseline preserves the expected gradient. A mean that includes the current sample shrinks it to $`3/4`$, and dividing by the within-group standard deviation also changes the scale and the relative weights of the groups (Section 22.4).
- At true termination the successor value is zero. When only the collection is cut off, the continuation value must be added (Section 22.5.1).
- Clipping importance weights changes the result, which is no longer the expected reward of the target policy (Section 22.5.2).
- To find errors with a small example, compute the answer independently and check at a point where an error would show (Sections 22.6 and 22.8).

The responses of a real model cannot be enumerated and can only be sampled. The next chapter discusses how to draw reliable conclusions from samples.

## 22.8 Questions and answers

**Q: At which point should we run the check?**

At a point where an error would show. Suppose the code omits the KL term entirely. Training starts from $`\pi_{\mathrm{ref}}`$, where the KL gradient is exactly zero, so at the start both the correct and the faulty gradient are $`(0.375,-0.0625,-0.3125)`$ and the error is invisible. At logits $`(0.2,-0.4,0.7)`$ the correct gradient is about $`(0.574,0.127,-0.701)`$ and the faulty one $`(0.376,0.035,-0.411)`$, a difference that is easy to see. The same holds for rewards: if all three responses score the same, the true gradient is zero and the missing factor $`3/4`$ of Section 22.4 goes unnoticed. So choose points where the gradient is nonzero and its components differ, and repeat with several sets of parameters.

**Q: How large should the finite-difference step $`h`$ be?**

A central difference has two errors. The error of the formula is proportional to $`h^2`$, and the floating-point rounding error is proportional to $`1/h`$, so $`h`$ can be too large or too small. At the point above with $`\beta=0.7`$, the error is about $`5\times10^{-6}`$ for $`h=10^{-2}`$, falls to the order of $`10^{-11}`$ for $`h=10^{-5}`$, and rises again to $`10^{-6}`$ for $`h=10^{-10}`$. In double precision, $`10^{-5}`$ or $`10^{-6}`$ works well. In single precision, rounding errors are far larger and $`h`$ should be $`10^{-3}`$ or $`10^{-2}`$.

**Q: Why enumerate all 81 groups? Could we estimate the expectation by random sampling?**

We could, but the error would be much larger. In the example of Section 22.4, the first component of the RLOO gradient estimate from one group has a standard deviation of approximately 0.114. Averaging $`N`$ groups gives a standard error of $`0.114/\sqrt N`$, so an error of $`10^{-4}`$ requires about 1.3 million groups. Enumeration computes only 81 groups, and the only remaining error is floating-point rounding, so even a small bias cannot hide. When there are too many outcomes to enumerate, we turn to sampling and report the standard error as well.

## 22.9 Exercises and solutions

### Exercise 22.1: Shifting and scaling rewards

Add 100 to every reward in Experiment 1. Does the closed-form optimum change? What happens if every reward is multiplied by 100 while $`\beta`$ remains fixed?

**Solution.** An additive constant introduces the same multiplicative factor in every unnormalized policy weight, so it cancels. Multiplication increases the reward's strength relative to KL and concentrates the policy. Multiplying $`\beta`$ by 100 as well restores the same optimum, since $`R_i/\beta`$ is unchanged.

### Exercise 22.2: Finite differences and the clipping kink

Why should a finite-difference check avoid a PPO clipping kink?

**Solution.** There may be no unique ordinary derivative at the kink. Left and right differences can follow different branches. First check derivatives inside each smooth region, then check boundary function values and the chosen derivative or generalized-gradient convention separately.

### Exercise 22.3: A missing comparison edge

Remove every preference comparison involving $`y_C`$ from the finite-candidate experiment. Can its relative probability still be uniquely determined?

**Solution.** No. Comparisons between $`y_A`$ and $`y_B`$ fix only the ratio of their probabilities. How much probability the two share with $`y_C`$ remains undetermined. We need either more comparisons, so that the comparison graph is connected, or another constraint.

### Exercise 22.4: A different group size

Change the group size of Experiment 2 from $`K=4`$ to $`K=2`$. How many ordered groups must be enumerated? What is the first component of the expected gradient for RLOO and for the self-inclusive mean baseline?

**Solution.** There are $`3^2=9`$ ordered groups. RLOO still gives $`0.125`$. The self-inclusive mean baseline carries the factor $`(K-1)/K=1/2`$ and gives $`0.0625`$. The smaller the group, the further this factor is from 1.

### Exercise 22.5: Boundary conditions with full returns

In the example of Section 22.5.1, change $`\lambda`$ to 1 and keep everything else. Compute $`\widehat A_1`$ for true termination and for a truncated collection window.

**Solution.** With true termination, $`\delta_1=\delta_2=0.3`$, so $`\widehat A_1=0.6`$, which equals the return $`1`$ minus $`V(s_1)=0.4`$. With truncation, $`\delta_2=1+0.5-0.7=0.8`$, so $`\widehat A_1=1.1`$, which equals the bootstrapped return $`1.5`$ minus $`0.4`$. The difference $`0.5`$ is exactly the bootstrap value at the boundary.

## References

Numerical values come from the supplied code and data.

1. This supplement's experimental implementation: [toy_text_policy.py](../../examples/toy_text_policy.py); full numerical results: [report.json](../../examples/results/report.json); optimization sequences: [training.csv](../../examples/results/training.csv).
2. Rafael Rafailov et al. **Direct Preference Optimization: Your Language Model is Secretly a Reward Model.** NeurIPS 2023; arXiv:2305.18290v3, 29 July 2024. The reward-policy transformation and preference objective; see Chapter 14 for their assumptions. [Paper](https://arxiv.org/abs/2305.18290v3).
3. John Schulman et al. **High-Dimensional Continuous Control Using Generalized Advantage Estimation.** ICLR 2016; arXiv:1506.02438v6, 20 October 2018. The GAE estimator and value-based temporal-difference construction. [Paper](https://arxiv.org/abs/1506.02438v6).
4. Lasse Espeholt et al. **IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.** ICML 2018, PMLR 80:1407–1416. Section 4 defines V-trace; the fixed-point analysis identifies the effect of clipped importance weights. [Proceedings](https://proceedings.mlr.press/v80/espeholt18a.html).

---

[Previous: Pretraining, Self-Training, Reinforcement Learning, and Distillation](21-pretraining-distillation.md) · [Contents](../README.md) · [Next: Evaluating Real Language Models](23-evaluation.md)
