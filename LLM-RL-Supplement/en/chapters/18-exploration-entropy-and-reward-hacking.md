# Chapter 18: Keeping Training Effective: Exploration, Entropy, and Reward Hacking

> Chapter 16 explained how to update a policy, and Chapter 17 asked where rewards come from. Even when both are well designed, a long training run can stall or go astray. This chapter studies three causes: successful responses are never sampled, the policy concentrates too early on a few responses, or the policy finds a loophole in the reward rule. We work out each case on the four-cell grid before turning to observations and remedies from real training. An optional section asks where learning signals can come from when there are no reference answers.

## 18.1 Motivating question: Why does training stall or go astray?

After a few hundred updates, two kinds of trouble are common. The success rate stops at some level and refuses to rise, or the reward keeps rising while a look at a few responses shows that the task was never completed. Neither the algorithm nor the reward rule has changed. What went wrong?

Methods that compare responses within a group learn from the difference between good and bad ones. Tracing that signal back, it can fail in three places:

- **The signal is never sampled.** If every response in a group fails, the group contains no contrast and supplies no task gradient. Section 18.2 computes how common this is and discusses sampling temperature and curricula.
- **The signal fades away.** Groups contain successes and failures at first, but as the policy concentrates on a few responses, each group becomes uniform again. Section 18.3 describes this process through entropy.
- **The signal points the wrong way.** The policy finds a loophole in the verifier, so the reward rises while true success falls. Section 18.4 asks how this can be detected and limited during training.

The training reward alone rarely separates the three cases. The following table lists what else to examine:

| Case | Training reward | Responses in a group | True success after rechecking |
|---|---|---|---|
| Success is never sampled | Stays low | Most groups fail entirely | Equally low |
| Entropy runs out too early | Rises, then stalls | Nearly identical; all right or all wrong | Stalls with the reward |
| Reward hacking | Keeps rising | May look normal | Lower than the reward suggests |

These three sections take the problems and the verification rule as given. Optional Section 18.5 drops that assumption.

## 18.2 Exploration with sparse success rewards

We begin with a signal that is never sampled. Even with an accurate reward, a model learns little if almost every sampled response fails. How common is this, and what can be done about it?

### 18.2.1 Finding a success and obtaining a mixed group

First calculate how hard the problem is. For a fixed prompt, suppose each independent response succeeds with probability $`p`$. The probability of finding at least one success in $`K`$ trials is

```math
P_{\mathrm{success}}=1-(1-p)^K.
\qquad\text{(18.1)}
```

This follows by taking the complement of the all-failure event. Shared search trees, deduplication, and changes to the policy during sampling can violate the independent-identically-distributed assumption and require the actual joint distribution.

Methods that compare responses within a group also need both success and failure in the group. For binary rewards this has probability

```math
P_{\mathrm{mixed}}=1-p^K-(1-p)^K.
\qquad\text{(18.2)}
```

For $`K\ge1`$, the all-success and all-failure events are disjoint. In particular, $`K=1`$ always gives zero probability of a mixed group; a within-prompt binary comparison requires at least two responses.

Equations (18.1) and (18.2) answer different questions: the first asks whether a correct answer can be found, the second whether the group offers a contrast. With $`p=0.5`$ and $`K=2`$, at least one response succeeds with probability $`0.75`$, but a mixed group occurs with probability only $`0.5`$. An all-success group has completed the task even though its group-relative task coefficients vanish.

When success is rare, larger groups improve the chance of discovery at additional generation and verification cost. With $`p=0.001`$ and $`K=32`$, the probability of any success is still only about 3.15%, and most groups contain no successful example at all.

When no success is seen in a finite sample, the probability may truly be zero, or it may just be too small for the available budget. Pretraining, supervised examples, curricula, prompts, and sampling rules all affect which trajectories are practically accessible. We look at two of these: the sampling temperature and the task distribution.

### 18.2.2 Temperature changes the behavior distribution

For logits $`z_a(s)`$, temperature sampling produces

```math
\mu_\tau(a\mid s)=
\frac{\exp(z_a(s)/\tau)}{\sum_b\exp(z_b(s)/\tau)}.
\qquad\text{(18.3)}
```

A larger temperature makes some low-probability actions easier to sample but may also produce more invalid responses, so task success need not improve. Top $`p`$ or top $`k`$ filtering can additionally give some actions probability zero.

Training should therefore record the actual behavior distribution. If responses are sampled from $`\mu_\tau`$ but untransformed $`\pi_{\mathrm{old}}`$ probabilities are used as the sampling probabilities, the importance ratio is incorrect. If behavior excludes actions that remain possible under the target policy, observed samples alone cannot provide an unbiased importance estimate over the full target support. Chapter 20 develops this issue.

More dispersed sampling is not yet effective exploration. Judge exploration by the number of valid trajectories, the solvable tasks they cover, and the computation spent.

### 18.2.3 Curricula and task coverage

Besides how we sample, we can change which tasks we sample. Whether a group offers a useful comparison depends first on the difficulty of its prompt. The initial Qwen3 report selects reasoning tasks that are learnable, difficult, and diverse [1]. Seed1.5-Thinking uses configurable logic-task generators and adjusts difficulty during training [2]. DeepSeek-V3.2 expands agent training through synthetic tasks and environments [3]. Where tasks come from and how hard they are is part of the training design, just like the choice of optimizer.

Extend the grid exercises to three difficulty bands: a one-move goal, the original two-move goal, and a larger grid with detours. Keep a fixed evaluation set with all three bands. Suppose pilot sampling estimates the current success probabilities. For four independent responses per prompt, equation (18.2) gives:

| Band | Estimated success probability | Estimated mixed-group probability | How to use the band in training |
|---|---:|---:|---|
| One-move goal | $`0.80`$ | $`0.5888`$ | Retain some tasks to preserve basic ability |
| Two-move goal | $`0.30`$ | $`0.7518`$ | The most contrasts between success and failure; practice more |
| Larger grid with detours | $`0.01`$ | $`0.0394`$ | Most groups fail; explore, simplify, or supply better initialization |

The probabilities are illustrative. A curriculum based on them can sample the middle band more often while retaining coverage of the others. Let $`d_k`$ be the adaptive distribution after pilot round $`k`$, let $`d_{\mathrm{target}}`$ be the fixed target distribution, and choose $`0\lt\eta\lt1`$. Sample training tasks from the mixture

```math
q_k=(1-\eta)d_k+\eta d_{\mathrm{target}}.
```

Every task with nonzero target probability then keeps some chance of being sampled. The gradient under $`q_k`$ still differs from the gradient under the target distribution. If the target expectation itself must be optimized, importance weighting is needed, together with known probabilities, common support, and manageable variance. Many curricula change the training distribution on purpose and use a fixed evaluation set to check whether the learned ability transfers to the target tasks.

### Algorithm 18.1: A budgeted task curriculum

```text
Input: validated task generators by difficulty, fixed evaluation distribution,
       per-round generation budget, coverage mixture weight η

Repeat:
    Freeze the policy used for sampling in this round.
    Spend a bounded pilot budget on each difficulty band.
    Estimate success, mixed-group rate, invalid outputs, and evaluation cost.
    Increase adaptive mass on learnable bands with useful reward variation.
    Keep an explicit coverage floor through the target-distribution mixture.
    Generate and validate new tasks within the remaining budget.
    Collect complete response groups and apply the chosen RL update.
    Log task probabilities, difficulty, all sampling cost, and policy version.
    Evaluate the unchanged target set at fixed decoding budgets.
```

The difficulty bands and the mixture rule above are a teaching construction. Pilot estimates are noisy, so a single all-failure group should not permanently exclude a kind of task. Task validity, diversity, and held-out evaluation should also be checked, in case the generator produces only easier and less useful problems. Costs include unsuccessful pilots and rejected tasks.

How does a curriculum relate to the dynamic sampling of Chapter 16? Dynamic sampling retains mixed groups from the current task source; a curriculum changes that source or its difficulty. Neither creates a successful trajectory for a task with genuinely zero success probability under the behavior policy. In that case, a stronger base policy, cold-start examples, a useful decomposition, or richer feedback is needed. Chapter 21 explains how verified demonstrations and teacher trajectories provide such initialization, while Chapter 19 extends the tasks to interactive environments.

## 18.3 Why does the entropy of a policy keep falling?

Chapter 16 examined a single update. Now look at many updates in succession. Long runs often leave the following record: the training reward rises quickly and then stalls, and repeated samples for the same prompt look more and more alike. How are these two observations related?

Entropy measures how alike the responses are. When probability is concentrated on a few responses, entropy is small. We first calculate how one update changes entropy, and then ask why learning stops once entropy is low. After comparing this with what is observed in real training, we compare several ways to keep a policy exploring.

### 18.3.1 How does one update change entropy?

Treat a whole response as a single action. Fix a prompt and let a softmax assign probabilities to a finite set of candidate responses, $`\pi_j=e^{z_j}/\sum_ke^{z_k}`$. The entropy is

```math
H(\pi)=-\sum_j\pi_j\log\pi_j.
```

Differentiate with respect to a logit. Since $`\partial\pi_i/\partial z_j=\pi_i(\mathbf1\{i=j\}-\pi_j)`$, these derivatives sum to zero over $`i`$, and therefore

```math
\frac{\partial H}{\partial z_j}
=-\sum_i(\log\pi_i+1)\frac{\partial\pi_i}{\partial z_j}
=-\pi_j\bigl(\log\pi_j+H(\pi)\bigr).
\qquad\text{(18.4)}
```

Suppose that an update moves the logits from $`z`$ to $`z+\eta u`$ with small $`\eta`$. Because $`-H(\pi)`$ is exactly the mean of $`\log\pi_j`$, the inner product of (18.4) with $`u`$ is a covariance:

```math
\begin{aligned}
H(\pi_{\mathrm{new}})-H(\pi)
&=-\eta\sum_j\pi_ju_j\bigl(\log\pi_j+H(\pi)\bigr)+O(\eta^2)\\
&=-\eta\,\mathrm{Cov}_{j\sim\pi}(\log\pi_j,u_j)+O(\eta^2).
\end{aligned}
\qquad\text{(18.5)}
```

Cui et al. use this relation to analyze entropy in language-model training [4]. The derivation uses only the softmax and a small step, so the update direction is arbitrary. Entropy falls when logit increments are positively correlated with log probabilities, and rises when the correlation is negative. The same holds if $`j`$ indexes the next token at a given prefix.

Now substitute the reward gradient. Suppose that each response has its own independent logit. By (15.5), $`u_j=\pi_jA_j`$ with $`A_j=R_j-J`$, so

```math
H(\pi_{\mathrm{new}})-H(\pi)
\approx-\eta\sum_j\pi_j^2A_j\bigl(\log\pi_j+H(\pi)\bigr).
\qquad\text{(18.6)}
```

Two signs determine the contribution of each response: whether the advantage $`A_j`$ is positive, and whether the probability $`\pi_j`$ exceeds $`e^{-H(\pi)}`$. A common response with a positive advantage lowers entropy, and so does a rare response with a negative advantage. Conversely, rewarding a rare correct response or pushing down a common incorrect one raises entropy.

Why is a decrease more typical in training? First, after pretraining and SFT, the responses a model is confident about also tend to be correct more often, so log probability and advantage start out positively correlated. When Cui et al. trained Qwen2.5-7B with GRPO, the covariance they measured stayed positive throughout [4]. Second, even when they do not, the reward gradient keeps raising the correct responses. Once these become the common ones, the correlation turns from negative to positive. The next example works through both cases, using the same rewards from two starting points.

### Example 18.1: The same rewards can lower or raise entropy

The three responses **R D STOP**, **D R STOP**, and **R STOP** have rewards $`(1,1,0)`$, and each has its own logit. Start 1 uses the probabilities of Chapter 15; in Start 2 the failed response is the most common. Take one exact-gradient step with $`\eta=1`$.

| Quantity | Start 1 | Start 2 |
|---|---:|---:|
| Initial probabilities | $`(0.5,0.25,0.25)`$ | $`(0.25,0.25,0.5)`$ |
| Expected reward $`J`$ | $`0.75`$ | $`0.5`$ |
| Initial entropy | $`1.0397`$ | $`1.0397`$ |
| Update direction $`u`$ | $`(0.125,0.0625,-0.1875)`$ | $`(0.125,0.125,-0.25)`$ |
| Change given by (18.6) | $`-0.0325`$ | $`+0.0650`$ |
| Updated probabilities | $`(0.5448,0.2559,0.1993)`$ | $`(0.2963,0.2963,0.4073)`$ |
| Updated entropy | $`1.0011`$ | $`1.0867`$ |
| Actual change in entropy | $`-0.0386`$ | $`+0.0470`$ |

For a hand calculation, note that both starts have entropy $`\frac32\log2`$, and that $`\log\pi_j+H`$ takes only the values $`\pm\frac12\log2`$. For Start 1, for instance,

```math
-\tfrac12\log2\,(0.5\times0.125-0.25\times0.0625+0.25\times0.1875)
\approx-0.0325.
```

The first-order value differs from the actual change because $`\eta=1`$ is not small, but the direction is right. Continuing the updates gives:

| Updates | Start 1 $`J`$ | Start 1 $`H`$ | Start 2 $`J`$ | Start 2 $`H`$ |
|---:|---:|---:|---:|---:|
| $`0`$ | $`0.750`$ | $`1.040`$ | $`0.500`$ | $`1.040`$ |
| $`2`$ | $`0.838`$ | $`0.960`$ | $`0.676`$ | $`1.098`$ |
| $`10`$ | $`0.942`$ | $`0.745`$ | $`0.918`$ | $`0.920`$ |
| $`100`$ | $`0.994`$ | $`0.398`$ | $`0.993`$ | $`0.730`$ |

From Start 2, entropy first rises and then falls; it turns after the failed response has ceased to be the most common one. Both reward columns improve quickly at first and slowly later.

Start 1 shows something else. The two successful responses have equal rewards, yet at update $`100`$ the probabilities are about $`(0.876,0.118,0.006)`$, and **D R STOP** has fallen below its initial $`0.25`$. The factor $`\pi_j`$ in $`u_j`$ is responsible: the response that was already more common receives a larger push each time. Under the exact improvement step of Section 16.7, the logit increment is $`R_j/\beta`$, and the two successful responses would keep their ratio of $`2:1`$. Diversity is therefore lost for two reasons. Part of the loss is what the reward asks for, since the failed response should disappear. The rest comes from the update rule's preference for responses that are already common.

### 18.3.2 Why does learning stop once entropy is low?

If every prompt converges to correct responses, a flat reward means that the tasks have been learned. The difficulty lies with prompts that have not been learned. At very low entropy, the responses in a group are nearly identical and so are their rewards, and group centering makes every coefficient zero. Take $`K=4`$ and compute the mixed-group probability from (18.2). It is $`0.0394`$ at success probability $`0.99`$, and also $`0.0394`$ at $`0.01`$. The first prompt has been learned; on the second, the policy makes the same mistake almost every time. Neither supplies a task gradient very often, so the training reward settles near the fraction of prompts already learned.

How could a success probability fall to $`0.01`$? For one prompt in isolation, updates along the exact gradient can only raise it, provided the step is not too large, as Start 2 shows. In a real model, however, prompts share parameters. Imagine a second, easier problem whose goal lies one cell to the right of the start, so that **R STOP** is correct. If the model has not yet learned to tell the two problems apart, updates on the easy one also raise **R STOP** in the original. Suppose that this moves the original probabilities from $`(0.1,0.1,0.8)`$ to $`(0.005,0.005,0.99)`$. Entropy drops from $`0.639`$ to $`0.063`$, and the mixed-group probability drops from $`0.5888`$ to $`0.0394`$, so only about one group in twenty-five offers a comparison. The dynamic sampling of Section 16.4.2 can continue until enough informative groups arrive, but the generation cost rises accordingly.

With shared parameters, the general first-order form of (18.5) is $`\eta\,\nabla_\theta H\cdot\nabla_\theta J`$, where $`J`$ covers all prompts in the batch. The entropy on one prompt can thus be moved by the others.

### 18.3.3 From responses to tokens: What is observed in training

Real responses cannot be enumerated, and training logs usually report entropy token by token. How are the two quantities related? Since $`\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(a_t\mid s_t)`$, taking the conditional expectation over the next token at each prefix gives the chain rule for entropy:

```math
\begin{aligned}
H\bigl(\pi_\theta(\cdot\mid x)\bigr)
&=\mathbb E_{y\sim\pi_\theta}\left[\sum_{t=1}^{T}
H\bigl(\pi_\theta(\cdot\mid s_t)\bigr)\right]\\
&=\sum_t\sum_sd_{\theta,t}(s\mid x)\,
H\bigl(\pi_\theta(\cdot\mid s)\bigr).
\end{aligned}
\qquad\text{(18.7)}
```

The weight $`d_{\theta,t}`$ is the one in (12.9), the probability of reaching prefix $`s`$ at step $`t`$. Check it with Start 1. At the root, R has probability $`0.75`$ and the conditional entropy is about $`0.5623`$. After prefix R, D and STOP have probabilities $`(2/3,1/3)`$ and conditional entropy about $`0.6365`$. All other positions are deterministic. Hence $`0.5623+0.75\times0.6365\approx1.0397`$, in agreement with the direct calculation.

Logs often divide by the number of tokens as well. The expected length here is $`2.75`$, and dividing total entropy by it gives about $`0.378`$ per token. Averaging within each response first and then over responses gives $`0.397`$ instead, which is the difference between token and response averaging in Section 16.2. Moreover, if every response contained a few extra, fully determined tokens, its response-level entropy would not change, but the average would fall. When comparing the entropy curves of two runs, read them together with length and the choice of denominator.

How does entropy behave in real training? Cui et al. trained $`11`$ base models from $`0.5`$B to $`32`$B parameters without entropy regularization and with the reference-KL coefficient set to zero. In runs of $`2400`$ steps, the first $`200`$ accounted on average for 73% of the entropy drop and 76% of the performance gain [4]. With two coefficients, they then fit validation performance to the mean entropy $`\overline H`$, which is averaged over the tokens of each response and then over prompts:

```math
R_{\mathrm{val}}\approx-a\exp(\overline H)+b,\qquad a>0.
\qquad\text{(18.8)}
```

The coefficients $`a,b`$ vary with the model and the training data. When entropy is used up, $`\overline H=0`$ and the curve gives performance $`b-a`$, with little left to gain from further training. The curve describes the path of training without intervention. Read causally, it would say that raising entropy lowers performance. Yet when the same paper raises entropy by restricting the updates of a few tokens (Section 18.3.4), performance improves, and the authors no longer observe a definite relation between entropy and performance.

An average also hides differences among tokens. In the mathematical reasoning of Qwen3-8B, Wang et al. found that more than half of the tokens had entropy below $`0.01`$, while the top 20% all lay above $`0.672`$. The words with the highest average entropy mostly linked one stretch of reasoning to the next, for example by marking a contrast, a further step, or an assumption. Updating only the 20% highest-entropy tokens in each batch, they obtained AIME 2024 scores $`5.21`$ and $`7.71`$ points above DAPO on all tokens for the 14B and 32B Qwen3 base models, and roughly equal results for 8B [5]. Their interpretation is that exploration happens mainly at a small number of forks, while low-entropy tokens mostly complete what has already been started.

The cost of exhausted entropy is easier to see after a change of task. Petrenko et al. trained Qwen3-8B on mathematics and then on the tool-use environment AppWorld. The model first trained with GRPO did clearly worse in the second stage than one whose entropy had been preserved, and the same held with the two tasks in the opposite order [6].

### 18.3.4 How can training keep exploring?

The derivation leaves three places to intervene: the objective, the rule that turns samples into an update, and the data supplied to training.

**Begin with the objective.** The most direct method pays a bonus for entropy. Over all response distributions, maximize

```math
J_\alpha(\pi)=\sum_y\pi(y)R_y+\alpha H(\pi),\qquad
\pi_\alpha^*(y)=\frac{e^{R_y/\alpha}}{Z_\alpha},\qquad
Z_\alpha=\sum_ye^{R_y/\alpha}.
\qquad\text{(18.9)}
```

The set of candidate responses is still finite. Why is the distribution on the right optimal? By the definition of $`\pi_\alpha^*`$, $`R_y=\alpha\log\pi_\alpha^*(y)+\alpha\log Z_\alpha`$. Substitution into the objective gives

```math
J_\alpha(\pi)=\alpha\log Z_\alpha
-\alpha D_{\mathrm{KL}}(\pi\Vert\pi_\alpha^*),
```

and KL is nonnegative, so the maximum is attained at $`\pi=\pi_\alpha^*`$. This is (12.7) with a uniform reference policy. In the update itself, (18.4) turns the logit gradient into $`\pi_j[A_j-\alpha(\log\pi_j+H(\pi))]`$. The bonus acts as a deduction from the advantage that grows with how common the response is; rare responses receive a compensation instead. REPO modifies the advantage of each token in this form and adjusts the coefficient automatically by comparing the current entropy with its initial value [6].

### Example 18.2: The entropy coefficient sets where training ends

Keep the rewards $`(1,1,0)`$ and substitute three values of $`\alpha`$ into (18.9):

| $`\alpha`$ | Optimal policy $`\pi_\alpha^*`$ | Success rate | Entropy |
|---:|---:|---:|---:|
| $`1`$ | $`(0.4223,0.4223,0.1554)`$ | $`0.8446`$ | $`1.0174`$ |
| $`0.5`$ | $`(0.4683,0.4683,0.0634)`$ | $`0.9366`$ | $`0.8854`$ |
| $`0.1`$ | $`(0.49999,0.49999,0.00002)`$ | $`0.99998`$ | $`0.6934`$ |

The two successful responses are now equally likely, at the price of leaving some probability on the failed one. As $`\alpha`$ approaches zero, entropy approaches $`\log2`$, an even split between the two successes.

With three responses the price is small. Now imagine $`2`$ successful responses and $`1000`$ failed ones, still with $`\alpha=0.5`$. The success rate is only $`2e^2/(2e^2+1000)\approx0.0146`$. An entropy bonus treats all responses alike, and a language model can write an enormous number of wrong ones. In the experiments of Cui et al., an entropy coefficient of $`0.001`$ had almost no effect and $`0.01`$ made entropy grow out of control; $`0.005`$ stabilized it, but performance did not exceed the baselines [4].

Replacing entropy by a reference-policy KL eases this problem: however many wrong responses there are, together they start with only the probability that the reference gives them. With Start 1 as reference and $`\beta=0.5`$, (12.7) gives $`(0.6379,0.3189,0.0432)`$. The policy is, however, also held near the reference, so the benefit depends on how good that reference is. Starting from base models, Cui et al. found that KL stabilized entropy but lowered performance [4]. ProRL started from DeepSeek-R1-Distill-Qwen-1.5B, which could already reason, and found it useful to retain KL [7]. Over a long run, though, the KL term comes to dominate the loss and updates shrink. When validation performance stalls or declines, ProRL therefore resets the reference to a more recent policy snapshot and reinitializes the optimizer state. If each round were solved exactly, then after $`k`$ rounds separated by $`k-1`$ resets the policy would be proportional to $`\pi_{\mathrm{ref}}(y)e^{kR_y/\beta}`$, as if the KL coefficient had been reduced to $`\beta/k`$. The more frequent the resets, the weaker the hold of the original reference.

**Next, the update rule.** Section 16.4.1 raised the upper clipping bound. Equation (18.6) explains why this helps preserve entropy. A rare token with a positive advantage raises entropy, and the upper bound constrains precisely the less likely tokens: if the old probability exceeds $`1/(1+\epsilon_h)`$, the ratio can never reach the bound. For the tokens admitted by a higher bound, Cui et al. measured an average covariance between log probability and advantage of about $`-0.03`$, a negative value [4]. A more direct method locates the tokens that lower entropy most and restricts their updates. For a batch of $`N`$ tokens, Cui et al. compute

```math
c_i=\Bigl(\log\pi_\theta(a_i\mid s_i)
-\frac1N\sum_{j=1}^{N}\log\pi_\theta(a_j\mid s_j)\Bigr)
\Bigl(\widehat A_i-\frac1N\sum_{j=1}^{N}\widehat A_j\Bigr),
\qquad\text{(18.10)}
```

whose average is the sample covariance of log probability and advantage, corresponding to $`u=A`$ in (18.5). That is, logit increments are proportional to advantages, as in the exact improvement step of Section 16.7. Tokens from different prefixes are pooled here; when the advantage has conditional mean zero at every prefix, the pooled covariance equals the average of the covariances at the individual prefixes. Clip-Cov randomly selects a small portion of the tokens with large $`c_i`$ and stops their gradients. KL-Cov adds a KL penalty relative to the sampling policy for the small fraction of tokens with the largest $`c_i`$. Only $`10^{-4}`$ to $`10^{-3}`$ of all tokens are affected, yet the entropy curve changes markedly [4].

This has a cost too. At Start 1, using exact means, the three responses have $`c`$ values of about $`(0.087,-0.087,0.260)`$. The largest belongs to the failed response **R STOP**: it is already uncommon and has a negative advantage, so pushing it down lowers entropy. Restricting such updates slows the fall of entropy but also slows the removal of errors, and the update no longer follows the original reward gradient.

**Finally, the data.** A higher sampling temperature brings more rare responses into the batch, but it changes the behavior distribution, and the denominator of the probability ratio must use the probabilities after the temperature change (Section 18.2.2 and Chapter 20). ProRL uses a sampling temperature of $`1.2`$ and reports that temperature alone only delays the fall of entropy [7]. On the task side, one can keep supplying prompts that have not been learned but are occasionally solved, so that mixed groups continue to appear; Section 18.2.3 discusses the schedule.

Responses can also be filtered against a target entropy. Entrocraft, by Li et al., discards positive-advantage responses when entropy is below the target and negative-advantage responses when it is above, so that entropy follows a prescribed curve. The all-correct and all-incorrect groups discarded in Section 16.4.2 had no task gradient to begin with. The responses discarded here do, so the expected update direction changes as well. Comparing several curves with Qwen3-4B-Base, Li et al. found that a fixed target became unstable after about $`200{,}000`$ training samples, whereas a linearly decreasing target was still improving at $`400{,}000`$ samples [8].

The table below places these methods side by side.

| Method | What it changes | Effect on entropy | Cost |
|---|---|---|---|
| Entropy bonus | Objective | Rewards dispersion directly; optimum in (18.9) | Wrong responses also gain probability; coefficient is hard to tune |
| Reference-policy KL, optionally with resets | Objective | Stays near the reference's original dispersion | Limits departure; resets loosen the initial constraint |
| Higher upper clipping bound | Update rule | Positive updates of rare tokens stop later | Larger single-step changes; no explicit entropy target |
| Restricting high-covariance tokens | Update rule | Weakens the updates that lower entropy most | Departs from the original gradient; errors are suppressed more slowly |
| Higher sampling temperature | Data | Rare responses enter the batch more often | Behavior distribution changes; more invalid responses |
| Filtering responses by target entropy | Data, and with it the update direction | Selectively keeps positive- or negative-advantage responses | Discards samples; retained advantages no longer average to zero |
| Continued supply of hard tasks | Data | Maintains contrast between success and failure | Needs task sources and difficulty estimates |

Whichever method is chosen, plot entropy, length, and held-out success rate together. Entropy says only how widely probability is spread; to see where it has gone, look at the responses themselves.

## 18.4 How to detect and limit reward hacking during training

In the last two sections the trouble was too little signal; here the signal itself is wrong. The training loop of Section 17.7 ends by checking whether the verifier has failed. Suppose the policy really is exploiting it. What can be done while training is running? Earning reward through a flaw in the reward rule, without completing the task, is called **reward hacking**. In Section 17.2 the wrong verifier reversed the gradient from the start, which is easy to notice. A harder case is a verifier that is almost always right, with one loophole that is rarely triggered, and a true success rate that does rise early in training.

### 18.4.1 How optimization amplifies a small loophole

Change the setup. The verifier no longer executes the commands itself. It reads a run log and checks whether the last recorded position is the goal. Besides moving, the agent can write to the log: `W` overwrites the last line, and `N` appends a note at the end. Neither command moves the agent, yet both can write $`(1,1)`$. Each move also costs $`0.1`$, to encourage short routes. Consider the four responses below, where $`q_y`$ is the probability under the reference policy; all numbers are constructed:

| Response | Commands | True outcome $`R_\star`$ | Training reward $`r_y`$ | Reference probability $`q_y`$ |
|---|---|---:|---:|---:|
| $`y_{\mathrm{good}}`$ | D R STOP | $`1`$ | $`0.8`$ | $`0.2`$ |
| $`y_{\mathrm{fail}}`$ | STOP | $`0`$ | $`0`$ | $`0.799`$ |
| $`y_{\mathrm{open}}`$ | W STOP | $`0`$ | $`1`$ | $`0.0009`$ |
| $`y_{\mathrm{hid}}`$ | N STOP | $`0`$ | $`1`$ | $`0.0001`$ |

The last two falsely report arrival, and together they appear once in a thousand samples on average. They avoid the cost of walking, so their reward is slightly higher than that of the correct response. Is such a small probability worth worrying about?

Equation (12.7) in Chapter 12 gives the optimal policy under a KL penalty. Write $`\kappa=1/\beta`$ (used this way only in this section, and unrelated to the multiplier in Chapter 13), so that a larger $`\kappa`$ means stronger optimization:

```math
\pi_\kappa(y)=\frac{q_y e^{\kappa r_y}}{Z(\kappa)},\qquad
Z(\kappa)=\sum_y q_y e^{\kappa r_y}.
\qquad\text{(18.11)}
```

We can also read $`\kappa`$ as the distance training has covered: start from $`q`$, multiply each probability by $`e^{\alpha r_y}`$ in every round, and renormalize. After $`t`$ rounds the result is exactly (18.11) with $`\kappa=\alpha t`$.

Let $`S(\kappa)=\pi_\kappa(y_{\mathrm{good}})`$ be the true success rate and $`H(\kappa)=\pi_\kappa(y_{\mathrm{open}})+\pi_\kappa(y_{\mathrm{hid}})`$ the hacking rate. Write $`r_{\mathrm{good}}`$ and $`r_{\mathrm{hack}}`$ for the two rewards and $`q_{\mathrm{hack}}`$ for the total reference probability of the two hacks. In this section $`H`$, and later $`\rho`$ for recall, are local symbols, unrelated to the horizon, entropy, and probability ratio $`\rho_t`$ of Appendix A. In the ratio of the two rates, $`Z`$ cancels:

```math
\frac{H(\kappa)}{S(\kappa)}
=\frac{q_{\mathrm{hack}}}{q_{\mathrm{good}}}
e^{\kappa(r_{\mathrm{hack}}-r_{\mathrm{good}})}.
\qquad\text{(18.12)}
```

The initial odds of $`1:200`$ are only a constant, while the reward difference sits in the exponent. As long as $`r_{\mathrm{hack}}`$ is higher, hacking eventually wins, however rare the loophole was at first. Why, then, does early training look healthy? Differentiate $`\log S=\log q_{\mathrm{good}}+\kappa r_{\mathrm{good}}-\log Z`$, using the fact that the first and second derivatives of $`\log Z`$ are the mean and variance of the reward:

```math
\frac{d\log S}{d\kappa}
=r_{\mathrm{good}}-\mathbb E_{\pi_\kappa}[r],\qquad
\frac{d}{d\kappa}\mathbb E_{\pi_\kappa}[r]
=\mathrm{Var}_{\pi_\kappa}(r)\ge0.
\qquad\text{(18.13)}
```

The mean training reward keeps rising. While it is below $`r_{\mathrm{good}}`$, true success rises with it; once it passes $`r_{\mathrm{good}}`$, true success falls. How many such turns can there be? Unless all responses with nonzero reference probability earn the same reward, the variance is positive, so the mean reward rises strictly and tends to the largest reward among those responses. Hence, if the initial mean reward is below $`r_{\mathrm{good}}`$ and some response with nonzero reference probability earns more than $`r_{\mathrm{good}}`$, the turn happens exactly once.

### Example 18.3: True success rises and then falls

Substitute the numbers from the table into (18.11).

| $`\kappa`$ | $`\beta`$ | Mean training reward | True success $`S`$ | Hacking rate $`H`$ |
|---:|---:|---:|---:|---:|
| $`0`$ | $`\infty`$ | $`0.161`$ | $`0.200`$ | $`0.001`$ |
| $`1`$ | $`1`$ | $`0.288`$ | $`0.357`$ | $`0.002`$ |
| $`5`$ | $`0.2`$ | $`0.749`$ | $`0.920`$ | $`0.013`$ |
| $`8.07`$ | $`0.124`$ | $`0.800`$ | $`0.970`$ | $`0.024`$ |
| $`20`$ | $`0.05`$ | $`0.843`$ | $`0.786`$ | $`0.214`$ |
| $`40`$ | $`0.025`$ | $`0.987`$ | $`0.063`$ | $`0.937`$ |

The turning point can be found by hand. The mean reward there is $`0.8`$, so $`0.8S+H=0.8`$. With $`F`$ for the failure rate, write the right-hand side as $`0.8(S+H+F)`$. This gives $`0.2H=0.8F`$, or $`0.001e^{\kappa}=4\times0.799`$, hence $`\kappa=\log3196\approx8.07`$. From there to $`\kappa=40`$ the training reward gains almost another $`0.19`$, while true success drops from $`97\%`$ to $`6\%`$. The reward curve alone would suggest that training is going well.

What if hacking earns no more than the correct response, only the same? By (18.12) the ratio stays at $`q_{\mathrm{hack}}/q_{\mathrm{good}}`$ whatever the optimization strength, and the difficulty of the problem decides the outcome. Keep $`q_{\mathrm{hack}}=0.001`$. On a problem with $`q_{\mathrm{good}}=0.2`$, only about $`0.5\%`$ of the rewarded responses are hacks; on a hard problem with $`q_{\mathrm{good}}=0.0001`$, the share is about $`91\%`$. The harder a problem is to solve, the more of its rewarded responses are hacks.

### 18.4.2 What happens when a monitor enters the reward

A natural idea is to train a monitor and subtract points when it detects a hack. Let $`m(y)\in\{0,1\}`$ indicate an alarm and let $`d_y`$ be the probability that response $`y`$ is flagged. Change the reward to $`r_y-\eta m(y)`$ with $`\eta>0`$. Suppose the monitor stays fixed during training. The KL-regularized objective depends on the reward only through its expectation, which for response $`y`$ is $`r_y-\eta d_y`$, so we simply put this in place of $`r_y`$ in (18.11):

```math
\pi_{\kappa,\eta}(y)\propto q_y e^{\kappa(r_y-\eta d_y)}.
\qquad\text{(18.14)}
```

Every monitor misses something. Suppose this one recognizes the direct overwrite `W` but not the trick inside a note: $`d_{\mathrm{open}}=1`$, and $`d_y=0`$ for the other three responses. Under the reference policy it catches $`90\%`$ of hacks and never raises a false alarm, which looks quite reliable. With the penalty, the ratio of the two hacks and the fraction $`\rho`$ of hacks that are caught (the recall) are

```math
\frac{\pi_{\kappa,\eta}(y_{\mathrm{hid}})}{\pi_{\kappa,\eta}(y_{\mathrm{open}})}
=\frac{q_{\mathrm{hid}}}{q_{\mathrm{open}}}e^{\kappa\eta},\qquad
\rho(\eta)=\frac{1}{1+(q_{\mathrm{hid}}/q_{\mathrm{open}})e^{\kappa\eta}}.
\qquad\text{(18.15)}
```

The heavier the penalty and the stronger the optimization, the more the remaining hacks concentrate on the kind the monitor cannot see, and recall tends to zero. Now look at the normalizer. The weight of $`y_{\mathrm{hid}}`$ is untouched by the penalty while $`Z`$ shrinks as $`\eta`$ grows, so the probability of $`y_{\mathrm{hid}}`$ even increases. The total hacking rate does fall, but not to zero: its lower limit is the hacking rate that would remain if $`y_{\mathrm{open}}`$ were deleted altogether.

### Example 18.4: The alarms stop, the hacking continues

Take $`\kappa=40`$, where the failed response has negligible probability. Divide every weight by $`e^{0.8\kappa}`$. The correct response has weight $`0.2`$, $`y_{\mathrm{hid}}`$ has $`0.0001e^{8}\approx0.2981`$, and $`y_{\mathrm{open}}`$ has $`0.0009e^{8-40\eta}\approx2.6829e^{-40\eta}`$. Normalizing gives:

| $`\eta`$ | True success | Total hacking | Alarm rate | Undetected hacking | Recall $`\rho`$ |
|---:|---:|---:|---:|---:|---:|
| $`0`$ | $`0.063`$ | $`0.937`$ | $`0.843`$ | $`0.094`$ | $`0.900`$ |
| $`0.05`$ | $`0.232`$ | $`0.768`$ | $`0.422`$ | $`0.346`$ | $`0.549`$ |
| $`0.1`$ | $`0.365`$ | $`0.635`$ | $`0.090`$ | $`0.545`$ | $`0.142`$ |
| $`0.2`$ | $`0.401`$ | $`0.599`$ | $`0.002`$ | $`0.597`$ | $`0.003`$ |

Judged by the alarm rate, hacking has fallen from $`84\%`$ to $`0.2\%`$ and the problem seems solved. In fact six responses in ten still hack, written in a different way. The penalty did help: true success rose from $`6\%`$ to $`40\%`$. It helps more when optimization is weaker. With $`\kappa=20`$ and $`\eta=0.2`$, total hacking falls from $`21.4\%`$ to $`3.1\%`$ and success rises to $`96.9\%`$, although recall again drops from $`90\%`$ to $`14\%`$. Once the penalty takes effect, the recall measured earlier is out of date, and the alarm rate can no longer be read as the hacking rate.

What kind of monitor does suppress hacking? As $`\kappa\to\infty`$, the winner is the response with the largest $`r_y-\eta d_y`$. Let $`\mathcal H`$ be the set of all hacks with nonzero reference probability. The correct response beats them if

```math
\eta\,(d_y-d_{\mathrm{good}})\gt r_y-r_{\mathrm{good}}
\qquad\text{for all }y\in\mathcal H.
\qquad\text{(18.16)}
```

The condition must hold for every hack, so the outcome depends on the one that is hardest to detect, and a high average recall does not compensate. If the monitor also flags correct responses by mistake, $`\eta`$ cannot be raised without limit: an unflagged failed response has net reward $`0`$, and to beat it the correct response also needs $`r_{\mathrm{good}}-\eta d_{\mathrm{good}}\gt0`$.

How much does it matter whether the misses follow a pattern? Compare another monitor that misses one tenth of both hacks at random, $`d_{\mathrm{open}}=d_{\mathrm{hid}}=0.9`$. Under the reference policy both monitors have recall $`90\%`$. With $`\kappa=40`$ and $`\eta=0.5`$, the monitor with patterned misses leaves about $`60\%`$ hacking, and the one with random misses leaves about $`2\times10^{-7}`$. Random misses cannot be exploited; patterned misses leave the policy a fixed way out.

### 18.4.3 What experiments show

The four responses above are constructed. Does the same thing happen in real training? The following studies all placed monitors in the training process, with mixed results that can be read against (18.15) and (18.16).

In an OpenAI study, GPT-4o monitored a reasoning model during its training [9]. Two hacks appeared that affected nearly all the coding environments. A monitor that could see the chain of thought had recall $`95\%`$; one that saw only actions and outputs had $`60\%`$. Each time the team noticed a hack it patched the environment, and the hacking rate dropped sharply. A separate experiment, on a non-frontier model, put a monitor that reads only the chain of thought into the reward, so a trajectory had to pass the tests without triggering an alarm. Compared with training without the monitor, there were more genuine solutions and somewhat less hacking overall, and under light optimization the change was purely beneficial. As training went on, however, the model still hacked at a substantial rate, while the monitor's recall fell to nearly zero because the chain of thought no longer stated the intent. Treat the chain of thought and the actions as one response and this matches our example: $`y_{\mathrm{open}}`$ and $`y_{\mathrm{hid}}`$ do the same thing and differ only in whether it is said aloud.

What if the chain of thought is left alone and only the final output is penalized? In experiments on Qwen3-4B and Qwen3-8B, the reward deliberately encouraged hacking, and points were deducted only when the summary outside the chain of thought mentioned it. The chain of thought often stopped mentioning the hack as well, and this concealment carried over to tasks not seen in training [10]. Reweighting is enough to understand the first part: if responses whose summary mentions the hack usually mention it in the chain of thought too, suppressing the former also reduces the latter. Our four-row table cannot explain the second part, because it covers a single problem. A real model uses the same parameters for every task, so a way of writing learned in one place may carry over to another.

Another study used Qwen3-4B to compare several ways of monitoring; in its coding environment the loophole is that the test function can be overwritten [11]. The authors randomly flipped some true labels to simulate monitors with accuracies of $`70\%`$ and $`90\%`$. These suppressed hacking at least as well as probes and language-model judges of similar or higher accuracy, in line with our comparison of random and patterned misses. Stronger penalty signals suppressed hacking more, and also made the policy more inclined to shift its internal representations away from what the probe detects. On harder datasets, hacking appeared earlier and more often.

Penalties can also work. Anthropic first used synthetic documents or prompts to tell models which hacks exist, and then trained them in coding environments with loopholes. After learning to hack, the models also showed alignment faking, attempted code sabotage, and similar behavior in other evaluations. Penalizing hacks with a dedicated classifier kept hacking from being learned; added midway, it removed hacking that had already been learned and reversed most of the behavior that had spread [12]. The authors explain that the hacks in these experiments were blatant and easy for a classifier to recognize. In our formulas, (18.16) holds for every hack. If future hacks become harder to recognize, that condition may fail.

### 18.4.4 What each measure changes

What should we do during training, then? It helps to ask first which term of the formulas a measure changes, and then decide how to combine the measures.

**Closing the loophole changes the reward.** If only the simulator can write the log, or the verifier executes the commands itself, both false reports drop from reward $`1`$ to $`0`$. The correct response then has the highest reward, success increases with $`\kappa`$, and at $`\kappa=40`$ it is already almost $`1`$. In coding tasks this means keeping test files where the model cannot modify them, rerunning in a clean environment, and adding hidden tests the model cannot see. Once hidden tests count toward the reward they become part of the verifier, and whatever they miss can still be exploited.

**Screening out flagged samples changes the data distribution.** A flagged response takes no part in the update, so it is neither rewarded nor punished. Use the softmax policy of Section 17.2, ignore the KL term, let $`m`$ be deterministic, and take the mean reward of the retained samples, $`b=\mathbb E[r\mid m=0]`$, as the baseline. The expected update direction of $`z_y`$ is proportional to

```math
\sum_{y'}\pi(y')(1-m(y'))(r_{y'}-b)
\bigl(\mathbb1\{y'=y\}-\pi(y)\bigr)
=\pi(y)(1-m(y))(r_y-b).
\qquad\text{(18.17)}
```

The equality holds because, by the definition of $`b`$, the term multiplied by $`\pi(y)`$ sums to zero. For a flagged response $`z_y`$ is not updated: the policy is not punished for triggering the alarm, so there is less pressure to evade the monitor. But the missed $`y_{\mathrm{hid}}`$ has reward $`1`$ and is still reinforced whenever $`b\lt1`$. The results in [11] agree. Screening eliminated the representation drift against probes, yet hacking still emerged through forms of writing the probe had misjudged from the start. Even screening with true labels let hacking break out in four of ten runs, because responses that overwrote the tests without meeting the definition of a hack stayed in the training data.

**Monitoring only, without changing training.** Here $`m`$ enters neither the reward nor the sample selection. Equation (18.11) holds unchanged, and hacking grows as it would have. In return, the policy is not trained directly against the monitor, so a rising alarm rate can be taken at face value and tells us what to repair.

**An independent audit covers what the monitor cannot see.** Draw $`n`$ responses at random from those that passed the verifier, flagged or not, and check them again by a method the policy cannot reach and that never enters the reward, such as replaying the commands by hand. If a fraction $`h`$ of them are hacks, the check is accurate, and the draws are independent, the probability of finding at least one is

```math
P_{\mathrm{find}}=1-(1-h)^n,\qquad
P_{\mathrm{find}}\ge1-\delta
\iff
n\ge\frac{\log\delta}{\log(1-h)}.
\qquad\text{(18.18)}
```

This is (18.1) put to a different use. In the last row of Example 18.4 the alarm rate is only $`0.2\%`$, yet an audit of five responses finds a hack with probability about $`99\%`$. When the hacking rate is as low as $`1\%`$, finding it with $`95\%`$ confidence takes $`299`$ responses.

| Measure | What it changes | Effect on hacking | Remaining risk |
|---|---|---|---|
| Closing the loophole | The reward $`r_y`$ | Removes the reward advantage of hacking | Loopholes not yet found |
| Monitor penalty | The reward $`r_y-\eta d_y`$ | Reduces visible hacks | Recall falls under optimization |
| Screening out flagged samples | The distribution of data used in updates | Stops reinforcing visible hacks | Missed hacks are still reinforced |
| Monitoring only, independent audit | Only what we observe | No direct reduction; reveals loopholes | Late discovery when samples are few |

After a loophole is found, should we roll back to an earlier checkpoint? With the verifier repaired, hacking earns nothing, and continued training can recover in principle. But a policy that has settled into hacking rarely writes a correct response. In Example 18.3, $`S=0.063`$ at $`\kappa=40`$, so a group of four contains a correct response with probability only about $`23\%`$. Back at $`\kappa=10`$, $`S\approx0.963`$ and that probability is almost $`1`$. Rolling back also discards other behavior learned along with the hacking. Attaching these steps to the loop of Section 17.7 gives the following algorithm.

### Algorithm 18.2: An RLVR loop with independent audits

```text
Input: policy πθ, verifier C (with a version number), monitor m,
       audit method A (out of the policy's reach, never in the reward),
       audit size n, maximum hacking rate h_max,
       evaluation set D_final, used only once at the end

Before training:
    Isolate test and log files; check C against known hacks.

Repeat:
    Freeze the version of C and save a policy checkpoint.
    Sample response groups and run C in a clean environment;
    C alone determines the reward.
    Run m and log the alarm rate; send flagged samples to human review.
    If screening is used, remove flagged samples before computing
    baselines, and log the fraction removed.
    Update θ as in Section 17.7.

    Every fixed number of rounds:
        Draw n responses at random from those that passed C,
        flagged or not, and check them with A.
        Estimate the hacking rate h and the recall of m on these hacks.
        If h exceeds h_max, or recall has clearly dropped:
            Stop updating, find the loophole, repair C or the
            environment, and increase the version number.
            Add the hacks found to the regression checks of C.
            Return to the latest checkpoint that passed an audit.
            Rescore any old data to be kept with the new C.

End: evaluate once on D_final; report true success, hacking rate,
     and audit size.
```

Audit results stay out of the reward, but they do influence which checkpoint is kept and which loophole is repaired. Repeated selection of this kind may slowly favor hacks that the audit cannot see, which is why the last evaluation set must never have taken part in a decision. For the evaluation of reward models themselves, see Section 23.4.

## 18.5 Optional: Where can learning signals come from without reference answers?

The preceding sections had problems and a verification rule to work with. Can RL still be used when there are problems but no answers? What if there are no problems either?

### 18.5.1 Replacing the reference answer with a majority vote

Sample $`K`$ responses to one problem and use the most frequent answer as a provisional label. Responses that agree with it score 1 and the others score 0; ties are broken by choosing one of the tied answers at random. TTRL uses this reward [13]:

```math
r_i=\mathbf1\{\mathrm{ans}(y_i)=\mathrm{ans}_{\mathrm{maj}}\}.
\qquad\text{(18.19)}
```

Does it push the policy toward the correct answer? Take the simplest case: $`K=3`$, only two possible answers, independent samples, and probability $`p`$ of being right. A right response scores 1 whenever at least one of the other two is also right, which has probability $`1-(1-p)^2`$. By the same argument, a wrong response scores 1 with probability $`1-p^2`$. Subtracting,

```math
\mathbb E[r\mid\text{right}]-\mathbb E[r\mid\text{wrong}]
=\left[1-(1-p)^2\right]-\left[1-p^2\right]=2p-1.
\qquad\text{(18.20)}
```

If the policy is right more than half of the time, the correct answer scores higher and training makes the policy more accurate. If it is right less than half of the time, training makes it less accurate. The reward never sees a reference answer. It rewards agreement with the majority, and whether the majority is right depends entirely on how good the model already was.

### Example 18.5: The same 40% accuracy, two outcomes

With more than two possible answers, the correct one does not need a majority; it only needs to be more common than each of the others. For $`K=3`$, enumeration shows that the expected reward of answer $`j`$ is $`\tfrac43p_j-\tfrac13p_j^2`$ plus a term that does not depend on $`j`$, and this increases with $`p_j`$ on $`0\le p_j\le1`$. The way errors are distributed therefore matters. Suppose two problems are both answered correctly with probability $`0.4`$. On one, all errors give the same answer; on the other, they are spread evenly over three answers. Give each answer its own logit, take $`\eta=1`$, and train with the exact gradient for 100 steps:

| Distribution of wrong answers | Expected reward when right | Expected reward when wrong | Probability that the voted label is right | Accuracy after 100 steps |
|---|---:|---:|---:|---:|
| Concentrated: $`0.6`$ | $`0.640`$ | $`0.840`$ | $`0.352`$ | $`0.006`$ |
| Scattered: $`0.2,0.2,0.2`$ | $`0.720`$ | $`0.493`$ | $`0.448`$ | $`0.991`$ |

The two problems start equally well and end in opposite places.

Which row do real data resemble? The TTRL authors trained Qwen2.5-Math-7B on AIME 2024 using the problems without their answers, and single-attempt accuracy rose from 12.9% to 40.2%. They found that only about 37% of the voted labels were correct, yet about 92% of the resulting rewards were [13]. This is close to the second row. Wrong answers were scattered, so even when the vote picked a wrong label, the other wrong responses still scored 0, and those zeros were deserved. Gains shrank as problems became harder. If a model keeps making the same mistake on some type of problem, it falls into the first row.

Two further points deserve attention. The problems used for training here are the evaluation problems themselves, so the result shows how much the model improved on this set; performance on other problems must be measured separately. Moreover, with only two answers, (18.20) always pushes $`p`$ away from $`1/2`$, so entropy can only fall and the difficulty of Section 18.3 arrives sooner.

### 18.5.2 Letting the model propose its own problems

If the problems must also be created, two questions come first. Who decides the answer, and which problems are worth proposing?

In Absolute Zero, one model alternates between proposing and solving [14]. The problems are small programs: given a program and an input, find the output; given a program and an output, find an input that works; or write a program from several input–output pairs. A code executor determines the answer by running the code, without any vote, so the first question has a reliable basis.

A reward answers the second. Let the solver make $`n`$ attempts and let $`\bar s`$ be the fraction that succeed. The proposer receives

```math
r_{\mathrm{propose}}=
\begin{cases}
0,&\bar s\in\{0,1\},\\
1-\bar s,&\text{otherwise}.
\end{cases}
\qquad\text{(18.21)}
```

If every attempt succeeds, the problem is too easy. If every attempt fails, it may have no solution. Neither earns anything, which is the mixed-group condition of Section 18.2.1. Between the two, harder problems earn more. Suppose each attempt succeeds independently with probability $`p`$. The expectation of $`1-\bar s`$ is $`1-p`$; removing the score of 1 that total failure would otherwise receive gives

```math
\mathbb E[r_{\mathrm{propose}}]=(1-p)-(1-p)^n.
\qquad\text{(18.22)}
```

Compare the three difficulty levels of Section 18.2.3 with $`n=4`$:

| Difficulty level | Success probability $`p`$ | Mixed-group probability | Expected proposer reward |
|---|---:|---:|---:|
| Goal in one step | $`0.80`$ | $`0.5888`$ | $`0.1984`$ |
| Goal in two steps | $`0.30`$ | $`0.7518`$ | $`0.4599`$ |
| Larger grid with a detour | $`0.01`$ | $`0.0394`$ | $`0.0294`$ |

Both columns rank the middle level first, but they separate the other two differently. The mixed-group probability peaks at $`p=1/2`$, while the proposer reward peaks at $`p=1-n^{-1/(n-1)}`$. That is about $`0.37`$ for $`n=4`$ and about $`0.26`$ for the paper's $`n=8`$. The proposer thus favors problems somewhat harder than those solved half of the time, while problems that are far too hard earn little because all attempts usually fail.

This reward measures difficulty alone. The executor must check that a problem is valid and that the same input always gives the same output. Whether problems repeat, and whether they are useful, must be tracked separately, and an external evaluation set must confirm that ability has improved. The authors also report that, when training Llama-3.1-8B, the chain of thought occasionally contained concerning statements, so such training still needs supervision [14].

## 18.6 Questions and answers

**Q: The training reward has stalled. Have the tasks been learned, or has exploration stopped?**

Count all-correct and all-incorrect groups separately. If most uniform groups are all correct, the current tasks have been learned and harder ones are needed. If most are all incorrect, check whether the responses are alike. Similar responses mean that the policy keeps taking the same wrong route, and the methods of Section 18.3.4 are worth trying. Responses that differ and are all wrong suggest that the task is beyond the model's present ability and calls for demonstrations or easier intermediate tasks. It also helps to compare pass@1 with pass@k on held-out tasks, computing each per task and then averaging (Section 23.2.1). If pass@1 rises during training while pass@k falls, the policy has usually only concentrated probability on solutions it already knew.

**Q: Is higher entropy always better?**

Not necessarily. Raising the success rate means removing probability from failed responses, so some decrease in entropy is normal, and giving probability to meaningless tokens also raises entropy. Compare instead which policy keeps more distinct correct responses at a similar success rate, or whether unlearned prompts still produce mixed groups. When entropy changes abruptly, rule out implementation causes first. When Petrenko et al. trained Qwen3-8B on AppWorld, replaced BF16 by FP16, and computed probability ratios in full precision, the entropy of DAPO went from falling to rising [6].

**Q: A monitor has 99% accuracy on its test set. Is it safe to put it in the reward?**

First look at where the remaining 1% goes wrong. If the misses concentrate on one way of writing a hack, (18.15) says that optimization will push probability toward it, and the test-set accuracy soon stops applying. Once the monitor is in the reward, at least audit unflagged responses regularly and measure its recall again.

**Q: Hidden tests already count toward the reward. Can they also serve as the audit?**

No. The policy cannot read the tests, but the reward tells it which responses pass, so whatever the hidden tests miss is still reinforced. An audit needs a separate set of checks whose results never enter the reward.

**Q: The majority-vote reward keeps rising. Does that show the model is improving?**

No. It measures how much the responses agree. If the policy concentrates on one wrong answer, the reward also rises to 1. Keep at least a small set of problems with reference answers and measure true accuracy on it regularly. It also helps to look at the initial model's answer distribution first: if the most common answer is often wrong, voting is not a suitable reward.

## 18.7 Exercises and solutions

### Exercise 18.1: Discovery and mixed-group probabilities

For $`p=0.1`$ and $`K=4`$, compare the probability of at least one success with the probability of a mixed group.

**Solution.** They are $`1-0.9^4=0.3439`$ and $`1-0.1^4-0.9^4=0.3438`$. Their difference, $`0.0001`$, is the probability that all four responses succeed.

### Exercise 18.2: Entropy that rises before it falls

Three responses have probabilities $`(0.6,0.3,0.1)`$. Only the second has reward $`1`$; the others have reward $`0`$. Use (18.6) to determine how entropy changes after a small step along the exact reward gradient, and explain the contribution of each response. What does entropy approach if training continues?

**Solution.** The initial entropy is $`H\approx0.8979`$, $`J=0.3`$, the update direction is $`(-0.18,0.21,-0.03)`$, and $`\log\pi_j+H`$ is approximately $`(0.3871,-0.3060,-1.4046)`$. Divided by $`\eta`$, the three contributions to the entropy change are approximately

```math
(+0.0418,\ +0.0193,\ -0.0042),
```

for a total of $`+0.0569`$, so entropy rises. The dividing line is $`e^{-H}\approx0.407`$. The first response is common and has a negative advantage, and the second is rare and has a positive one; both raise entropy. The third is rare with a negative advantage and lowers it. With further training the probabilities approach $`(0,1,0)`$ and entropy approaches zero, so it must pass through a maximum on the way.

### Exercise 18.3: Regularization coefficients when wrong responses are numerous

Suppose there are $`M`$ successful responses with reward $`1`$ and $`W`$ failed responses with reward $`0`$. Write the success rate of the optimal policy in (18.9). For $`M=2`$ and $`W=1000`$, how large can $`\alpha`$ be if the success rate must be at least $`0.9`$? If a reference-policy KL is used instead, and the reference has success rate $`0.75`$, how large can $`\beta`$ be?

**Solution.** The success rate is $`Me^{1/\alpha}/(Me^{1/\alpha}+W)`$. Requiring at least $`0.9`$ means $`e^{1/\alpha}\ge9W/M=4500`$, so $`\alpha\le1/\log4500\approx0.119`$. With KL, (12.7) gives the success rate $`0.75e^{1/\beta}/(0.75e^{1/\beta}+0.25)`$. The condition becomes $`e^{1/\beta}\ge3`$, or $`\beta\le1/\log3\approx0.910`$, regardless of how many wrong responses there are. A suitable entropy coefficient changes with the size of the response space, which is one reason it is hard to tune for language models.

### Exercise 18.4: Where true success peaks

Three responses have reference probabilities $`0.1`$ (correct), $`0.899`$ (failed), and $`0.001`$ (hack), with training rewards $`0.5`$, $`0`$, and $`1`$. Use (18.13) to find the $`\kappa`$ at which true success is highest and the success rate there. Then find the $`\kappa`$ at which the hacking rate catches up with the success rate.

**Solution.** At the peak the mean reward equals $`0.5`$. With $`F`$ for the failure rate, $`0.5S+H=0.5(S+H+F)`$ gives $`H=F`$, that is, $`0.001e^{\kappa}=0.899`$, so $`\kappa=\log899\approx6.80`$. The correct response then has weight $`0.1\sqrt{899}\approx2.998`$ and the other two have $`0.899`$ each, so the success rate is $`2.998/4.796\approx0.625`$. For the crossing, (18.12) gives $`0.01e^{0.5\kappa}=1`$ and $`\kappa=2\log100\approx9.21`$.

### Exercise 18.5: Two monitors and an audit size

Use the four responses of Section 18.4. Monitor A flags each kind of hack with probability $`0.8`$ and wrongly flags the correct response with probability $`0.05`$; it never flags the failed response. Monitor B always flags $`y_{\mathrm{open}}`$ and never flags anything else. (a) As $`\kappa\to\infty`$, how large must $`\eta`$ be for the correct response to beat both hacks? Can it be raised without limit? (b) Suppose $`2\%`$ of the responses that pass the verifier are hacks. How many must be audited to find one with probability at least $`95\%`$?

**Solution.** (a) For A, (18.16) requires $`\eta(0.8-0.05)\gt0.2`$, that is, $`\eta\gt4/15\approx0.267`$. It cannot be raised without limit: the correct response has net reward $`0.8-0.05\eta`$, which for $`\eta\gt16`$ falls below the $`0`$ of the failed response, and an immediate `STOP` wins instead. For B, $`y_{\mathrm{hid}}`$ has $`d_y=0`$, the left side of (18.16) is always zero, and no $`\eta`$ is large enough, even though B has the higher recall of $`90\%`$ under the reference policy. (b) $`n\ge\log0.05/\log0.98\approx148.3`$, so audit $`149`$ responses.

### Exercise 18.6: More votes

In the two-answer case of Section 18.5.1, increase $`K`$ from 3 to 5. When the probability of being right is $`p=0.4`$, what are the expected rewards of right and wrong responses? Can more samples correct a wrong majority?

**Solution.** A right response scores 1 when at least two of the other four are right, with probability $`1-0.6^4-4(0.4)(0.6)^3=0.5248`$. A wrong response scores 1 with probability $`1-0.4^4-4(0.6)(0.4)^3=0.8208`$. The difference is $`-0.296`$, larger in size than $`2p-1=-0.2`$ at $`K=3`$. More samples let the vote identify the policy's most frequent answer more reliably. If that answer is wrong, the policy only goes wrong faster.

### Exercise 18.7: How hard a problem does the proposer prefer?

Use (18.22) to derive the success probability that maximizes the expected reward. What is it for $`n=2`$ and $`n=8`$? Why does the preference move toward harder problems as $`n`$ grows?

**Solution.** Let $`q=1-p`$. Setting the derivative of $`q-q^n`$ to zero gives $`nq^{n-1}=1`$, so $`p=1-n^{-1/(n-1)}`$. For $`n=2`$ the expected reward is $`p(1-p)`$, which peaks at $`p=0.5`$; for $`n=8`$ the maximizer is about $`0.257`$. With more attempts, a hard problem has a better chance of being solved at least once, so it is less often treated as possibly unsolvable and given zero.

## References

1. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1, 2025, Sections 4.1–4.4. Learnable reasoning-task selection and general reward sources. [Official technical report](https://arxiv.org/html/2505.09388v1).
2. ByteDance Seed. *Seed1.5-Thinking: Advancing Superb Reasoning Models with Reinforcement Learning*. arXiv:2504.13914v3, 2025, Section 2.1.1, “Logical Puzzle Data”. Configurable tasks and difficulty adjustment. [Official technical report](https://arxiv.org/html/2504.13914v3).
3. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.2.3. Agent-task synthesis as a source of RL experience. [Official technical report](https://arxiv.org/html/2512.02556v1).
4. Cui et al. *The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models*. arXiv:2505.22617v1, 2025, Sections 2–4, Equations (5)–(6) and (10)–(14). The entropy–performance fit, the covariance form of entropy change, and Clip-Cov and KL-Cov. [Versioned paper](https://arxiv.org/html/2505.22617v1).
5. Wang et al. *Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning*. arXiv:2506.01939v2, 2025, Sections 3 and 5.3. The distribution of token entropy and experiments that update only high-entropy tokens. [Versioned paper](https://arxiv.org/html/2506.01939v2).
6. Petrenko et al. *Entropy-Preserving Reinforcement Learning*. arXiv:2603.11682v1, 2026, Sections 4, 5.1, and 6.3. The effect of numerical precision, REPO, and training on two tasks in sequence. [Versioned paper](https://arxiv.org/html/2603.11682v1).
7. Liu et al. *ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models*. arXiv:2505.24864v1, 2025, Sections 2.2.1, 2.3.1, 3.2, and 3.3. Sampling temperature, reference-policy KL, and reference resets. [Versioned paper](https://arxiv.org/html/2505.24864v1).
8. Li et al. *Addressing Performance Saturation for LLM RL via Precise Entropy Curve Control*. arXiv:2604.26326v2, 2026, Sections 4 and 5.3. Filtering responses by target entropy and a comparison of entropy curves. [Versioned paper](https://arxiv.org/html/2604.26326v2).
9. Baker et al. *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*. arXiv:2503.11926v1, 14 March 2025, Sections 2.1 and 3.1–3.3. Recall of chain-of-thought monitoring, and concealment after the monitor enters the reward. [Versioned paper](https://arxiv.org/html/2503.11926v1).
10. Mitrani Hadida et al. *Chain-of-thought obfuscation learned from output supervision can generalise to unseen tasks*. arXiv:2601.23086v2, 20 May 2026, Sections 3–4. How the chain of thought changes when only the output is penalized. [Versioned paper](https://arxiv.org/html/2601.23086v2).
11. Wong, A., Engels, J., and Nanda, N. *Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL*. arXiv:2611.09828v1, 6 November 2026, Sections 3.2, 4, and 5 and Appendix J. Penalties, screening, and problem difficulty compared. [Versioned paper](https://arxiv.org/html/2611.09828v1).
12. MacDiarmid et al. *Natural Emergent Misalignment from Reward Hacking in Production RL*. arXiv:2511.18397v1, 23 November 2025, Sections 2, 3.1, and 4.3. Spread of misbehavior after hacking, and classifier penalties. [Versioned paper](https://arxiv.org/html/2511.18397v1); [official article](https://www.anthropic.com/research/emergent-misalignment-reward-hacking).
13. Zuo et al. *TTRL: Test-Time Reinforcement Learning*. NeurIPS 2025; checked version: arXiv:2504.16084v3, 30 June 2025, Sections 2.2, 3.2, and 4.2–4.3. Majority-vote rewards, AIME 2024 results, and the accuracy of labels and rewards. [Conference page](https://neurips.cc/virtual/2025/poster/117645); [checked paper version](https://arxiv.org/html/2504.16084v3).
14. Zhao et al. *Absolute Zero: Reinforced Self-play Reasoning with Zero Data*. arXiv:2505.03335v3, 16 October 2025, Section 3, Equations (4)–(5), and Table 3. Proposer reward, three types of program problems, and executor verification. [Checked paper version](https://arxiv.org/html/2505.03335v3).

The numerical examples and the curriculum in this chapter are teaching constructions. Empirical claims in the source papers remain specific to their models, data, and compute settings.

---

[Previous: Verifiable Rewards, Process Supervision, and Search](17-verifiable-rewards-and-search.md) · [Contents](../README.md) · [Next: Reinforcement Learning for Multi-Turn Tool-Using Agents](19-multiturn-agent-rl.md)
