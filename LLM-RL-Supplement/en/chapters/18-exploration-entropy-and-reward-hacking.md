# Chapter 18: Exploration, Entropy, and Reward Hacking

![Figure 18.1: Where we are in this book](../../examples/figures/map-18-en.svg)

**Figure 18.1** Where we are in this book.

Chapter 16 explained how to update a policy, and Chapter 17 asked where rewards come from. Even when both are well designed, a long training run can stall or go astray. This chapter studies three causes: successful responses are never sampled, the policy concentrates too early on a few responses, or the policy finds a loophole in the reward rule. We work out each case on the four-cell grid before turning to observations and remedies from real training.

## 18.1 Motivating question: Why does training stall or go astray?

After a few hundred updates, two kinds of trouble are common. The success rate stops at some level and refuses to rise, or the reward keeps rising while a look at a few responses shows that the task was never completed. Neither the algorithm nor the reward rule has changed. What went wrong?

Methods that compare responses within a group learn from the difference between good and bad ones. Tracing that signal back, it can fail in three places:

- **The signal is never sampled.** If every response in a group fails, the group contains no contrast and supplies no task gradient. Section 18.2 computes how common this is and discusses sampling temperature and curricula.
- **The signal fades away.** Groups contain successes and failures at first, but as the policy concentrates on a few responses, each group becomes uniform again. Section 18.3 describes this process through entropy.
- **The signal points the wrong way.** The policy earns reward through a loophole in the verifier without completing the task, which is called **reward hacking**. The training reward keeps rising, but true success no longer follows and may even fall. Section 18.4 asks how this can be detected and limited during training.

The training reward alone does not settle the question. A flat reward may mean either of the first two cases, or simply that the tasks have been learned; a rising reward may mean progress or hacking. The following table lists what else to examine, with the healthy case in the first row for comparison:

| Case | Training reward | Responses in a group | True success after rechecking |
|---|---|---|---|
| Tasks have been learned | Rises, then stalls | Most groups succeed entirely | High; stalls with the reward |
| Success is never sampled | Stays low | Most groups fail entirely | Equally low |
| Entropy runs out too early | Rises, then stalls | Nearly identical; all right on some prompts, all wrong on others | Stalls with the reward |
| Reward hacking | Keeps rising | May look normal | Rises at first, then stalls or even falls |

This chapter takes the problems and the verification rule as given. For training without reference answers, or even without problems, see [Appendix G](../appendices/label-free-rewards.md).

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

For $`K\ge1`$, the all-success and all-failure events are disjoint, so their probabilities can simply be subtracted. In particular, $`K=1`$ always gives zero probability of a mixed group; a within-prompt binary comparison requires at least two responses.

Equations (18.1) and (18.2) answer different questions: the first asks whether a correct answer can be found, the second whether the group offers a contrast. With $`p=0.5`$ and $`K=2`$, at least one response succeeds with probability $`0.75`$, but a mixed group occurs with probability only $`0.5`$. An all-success group has completed the task even though its group-relative task coefficients vanish.

When success is rare, larger groups improve the chance of discovery at additional generation and verification cost. With $`p=0.001`$ and $`K=32`$, the probability of any success is still only about 3.15%, and most groups contain no successful example at all.

When no success has been seen, the probability may truly be zero, or it may just be too small for the available budget. Pretraining, demonstrations, curricula, prompts, and sampling rules all affect which trajectories are practically accessible. We look at two of these: the sampling temperature and the task distribution.

### 18.2.2 Temperature changes the behavior distribution

For logits $`z_a(s)`$, temperature sampling produces

```math
\mu_\tau(a\mid s)=
\frac{\exp(z_a(s)/\tau)}{\sum_b\exp(z_b(s)/\tau)}.
\qquad\text{(18.3)}
```

A larger temperature makes some low-probability actions easier to sample but may also produce more invalid responses, so task success need not improve. Top $`p`$ or top $`k`$ filtering can additionally give some actions probability zero.

Training should therefore record the actual behavior distribution. If responses are sampled from $`\mu_\tau`$ but untransformed $`\pi_{\mathrm{old}}`$ probabilities are used as the sampling probabilities, the importance ratio is incorrect. If filtering removes actions that the target policy may still take, the observed samples cannot give an unbiased importance estimate either. Chapter 20 develops this issue.

More dispersed sampling is not yet effective exploration. Judge exploration by the number of valid trajectories, the solvable tasks they cover, and the computation spent.

### 18.2.3 Curricula and task coverage

Besides how we sample, we can change which tasks we sample. A plan that schedules training problems by difficulty is called a **curriculum**. Whether a group offers a useful comparison depends first on the difficulty of its prompt. The initial Qwen3 report selects reasoning tasks that are learnable, difficult, and diverse [1]. Seed1.5-Thinking uses configurable logic-task generators and adjusts difficulty during training [2]. DeepSeek-V3.2 expands agent training through synthetic tasks and environments [3].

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
    With a bounded pilot budget, estimate success, mixed-group rate,
    and cost for each difficulty band.
    Raise the probability of bands with many mixed groups, then mix in
    the target distribution with weight η.
    Generate and validate new tasks within the remaining budget.
    Collect complete response groups and apply the chosen RL update.
    Log task probabilities, difficulty, all sampling cost, and policy version.
    Evaluate the unchanged target set at fixed decoding budgets.
```

Pilot estimates are noisy, so a single all-failure group should not permanently exclude a kind of task. New tasks should be checked for validity and diversity, in case the generator produces only easier and less useful problems. Unsuccessful pilots and rejected tasks count toward the cost.

How does a curriculum relate to the dynamic sampling of Chapter 16? Dynamic sampling retains mixed groups from the current task source; a curriculum changes that source or its difficulty. Neither creates a successful trajectory for a task with genuinely zero success probability under the behavior policy. In that case one must use a stronger base policy, decompose the task, or first initialize from demonstrations, as Chapter 21 explains. When a whole group fails, expert trajectories can also be mixed in during training; see Section 20.5.1.

## 18.3 Why does the entropy of a policy keep falling?

The last section treated the success probability $`p`$ as given. In fact every update changes the policy a little, and with it both $`p`$ and the contrast within a group. Over many updates in succession, long runs often leave the following record: the training reward rises quickly and then stalls, and repeated samples for the same prompt look more and more alike. How are these two observations related?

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

Suppose that an update moves the logits from $`z`$ to $`z+\eta u`$ with small $`\eta`$. Adding up the effect of every logit gives the following lemma.

**Lemma 18.1 (Entropy change after one update).** Let the set of candidate responses be finite, let a softmax give their probabilities, and let the update direction $`u`$ be arbitrary but fixed. As $`\eta\to0`$,

```math
H(\pi_{\mathrm{new}})-H(\pi)
=-\eta\,\mathrm{Cov}_{j\sim\pi}(\log\pi_j,u_j)+O(\eta^2).
\qquad\text{(18.5)}
```

The proof takes one step. By a first-order expansion and (18.4), the change in entropy is $`-\eta\sum_j\pi_ju_j(\log\pi_j+H(\pi))+O(\eta^2)`$. Since $`-H(\pi)`$ is exactly the mean of $`\log\pi_j`$,

```math
\sum_j\pi_ju_j\bigl(\log\pi_j+H(\pi)\bigr)
=\mathbb E_{j\sim\pi}\bigl[u_j\bigl(\log\pi_j-\mathbb E_{j\sim\pi}[\log\pi_j]\bigr)\bigr]
=\mathrm{Cov}_{j\sim\pi}(\log\pi_j,u_j).
```

Cui et al. use this relation to analyze entropy in language-model training [4]. The lemma places no restriction on the update direction. Entropy falls when logit increments are positively correlated with log probabilities, and rises when the correlation is negative. The same holds if $`j`$ indexes the next token at a given prefix.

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

![Figure 18.2: Expected reward and entropy from the two starts](../../examples/figures/entropy-paths-en.svg)

**Figure 18.2** Expected reward $`J`$ and entropy $`H`$ over the updates from the two starts, with rewards $`(1,1,0)`$ and $`\eta=1`$.

As Figure 18.2 shows, entropy from Start 2 first rises and then falls; it turns after the failed response has ceased to be the most common one. Both reward columns improve quickly at first and slowly later.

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

Over a long run, most of the change in both entropy and performance comes early, and both curves then flatten. Cui et al. fit validation performance to the mean entropy $`\overline H`$ with two coefficients [4]; here $`\overline H`$ is averaged over the tokens of each response and then over prompts:

```math
R_{\mathrm{val}}\approx-a\exp(\overline H)+b,\qquad a>0.
\qquad\text{(18.8)}
```

The coefficients $`a,b`$ vary with the model and the training data. When entropy is used up, $`\overline H=0`$ and the curve gives performance $`b-a`$, with little left to gain from further training. The curve describes the path of training without intervention. Read causally, it would say that raising entropy lowers performance. Yet when the same paper raises entropy by restricting the updates of a few tokens (Section 18.3.4), performance improves, and the authors no longer observe a definite relation between entropy and performance.

An average also hides differences among tokens. At Start 1, of the $`2.75`$ tokens in an average response, $`1`$ is fully determined, and all the entropy comes from the other two places: the root and the prefix R. Real responses are similar, except that determined tokens make up a larger share. In the interpretation of Wang et al., exploration happens mainly at a small number of forks, while low-entropy tokens mostly complete what has already been started [5].

The cost of exhausted entropy is easier to see after a change of task. If the first task has used up the entropy, the responses in a group are still nearly identical when a new task arrives. By the analysis of Section 18.3.2, mixed groups are then rare and learning is slow. Experiments that train on two tasks in succession also find that a model whose entropy was not preserved falls behind on the second [6].

**Experiments in the literature.** Each of the three patterns above rests on an experiment.

- **Entropy falls fastest at the beginning.** Cui et al. trained $`11`$ base models from $`0.5`$B to $`32`$B parameters without entropy regularization and with the reference-KL coefficient set to zero. In runs of $`2400`$ steps, the first $`200`$ accounted on average for 73% of the entropy drop and 76% of the performance gain [4].
- **Entropy is concentrated in a few tokens.** In the mathematical reasoning of Qwen3-8B, Wang et al. found that more than half of the tokens had entropy below $`0.01`$, while the top 20% all lay above $`0.672`$. The words with the highest average entropy mostly linked one stretch of reasoning to the next, for example by marking a contrast, a further step, or an assumption. They then trained Qwen3 base models while updating only the 20% highest-entropy tokens in each batch. Compared with DAPO on all tokens, the AIME 2024 score was $`5.21`$ points higher for 14B, $`7.71`$ points higher for 32B, and roughly equal for 8B [5].
- **Once entropy is used up, a new task is learned slowly.** Petrenko et al. trained Qwen3-8B on mathematics and then on the tool-use environment AppWorld. The model first trained with GRPO did clearly worse in the second stage than one whose entropy had been preserved, and the same held with the two tasks in the opposite order [6].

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

Replacing entropy by a reference-policy KL eases this problem: however many wrong responses there are, together they start with only the probability that the reference gives them. With Start 1 as reference and $`\beta=0.5`$, (12.7) gives $`(0.6379,0.3189,0.0432)`$. The policy is, however, also held near the reference, so the benefit depends on how good that reference is. Starting from base models, Cui et al. found that KL stabilized entropy but lowered performance [4]. ProRL started from DeepSeek-R1-Distill-Qwen-1.5B, which could already reason, and found it useful to retain KL [7].

Over a long run, though, the KL term comes to dominate the loss and updates shrink. When validation performance stalls or declines, ProRL therefore resets the reference to a more recent policy snapshot and reinitializes the optimizer state. If each round were solved exactly, then after $`k`$ rounds separated by $`k-1`$ resets the policy would be proportional to $`\pi_{\mathrm{ref}}(y)e^{kR_y/\beta}`$, as if the KL coefficient had been reduced to $`\beta/k`$. The more frequent the resets, the weaker the hold of the original reference.

**Next, the update rule.** Section 16.4.1 raised the upper clipping bound. Equation (18.6) explains why this helps preserve entropy. A rare token with a positive advantage raises entropy, and the upper bound constrains precisely the less likely tokens: if the old probability exceeds $`1/(1+\epsilon_h)`$, the ratio can never reach the bound. For the tokens admitted by a higher bound, Cui et al. measured an average covariance between log probability and advantage of about $`-0.03`$, a negative value [4].

A more direct method locates the tokens that lower entropy most and restricts their updates. For a batch of $`N`$ tokens, Cui et al. compute

```math
c_i=\Bigl(\log\pi_\theta(a_i\mid s_i)
-\frac1N\sum_{j=1}^{N}\log\pi_\theta(a_j\mid s_j)\Bigr)
\Bigl(\widehat A_i-\frac1N\sum_{j=1}^{N}\widehat A_j\Bigr),
\qquad\text{(18.10)}
```

whose average is the sample covariance of log probability and advantage. Compared with (18.5), this takes $`u=A`$: logit increments are proportional to advantages, as in the exact improvement step of Section 16.7. The larger $`c_i`$ is, the more the update of this token lowers entropy. The formula pools tokens from different prefixes, which is justified: as long as the advantage has conditional mean zero at every prefix, the pooled covariance equals the average of the covariances at the individual prefixes.

There are two ways to use $`c_i`$. Clip-Cov randomly selects a small portion of the tokens with large $`c_i`$ and stops their gradients. KL-Cov adds a KL penalty relative to the sampling policy for the small fraction of tokens with the largest $`c_i`$. Only $`10^{-4}`$ to $`10^{-3}`$ of all tokens are affected, yet the entropy curve changes markedly [4].

This has a cost too. At Start 1, using exact means, the three responses have $`c`$ values of about $`(0.087,-0.087,0.260)`$. The largest belongs to the failed response **R STOP**: it is already uncommon and has a negative advantage, so pushing it down lowers entropy. Restricting such updates slows the fall of entropy but also slows the removal of errors, and the update no longer follows the original reward gradient.

**Finally, the data.** A higher sampling temperature brings more rare responses into the batch, and the denominator of the probability ratio must then use the probabilities after the temperature change (Section 18.2.2). ProRL uses a sampling temperature of $`1.2`$ and reports that temperature alone only delays the fall of entropy [7]. On the task side, one can keep supplying prompts that have not been learned but are occasionally solved, so that mixed groups continue to appear; Section 18.2.3 discusses the schedule.

Responses can also be filtered against a target entropy. Entrocraft, by Li et al., discards positive-advantage responses when entropy is below the target and negative-advantage responses when it is above, so that entropy follows a prescribed curve. Unlike the all-correct and all-incorrect groups discarded in Section 16.4.2, the responses discarded here carry a task gradient, so the expected update direction changes as well. Comparing several curves with Qwen3-4B-Base, Li et al. found that a fixed target became unstable after about $`200{,}000`$ training samples, whereas a linearly decreasing target was still improving at $`400{,}000`$ samples [8].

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

In the last two sections the trouble was too little signal; here the signal itself is wrong. In Section 17.2 the wrong verifier reversed the gradient from the start, which is easy to notice. A harder case is a verifier that is almost always right, with one loophole that is rarely triggered, and a true success rate that does rise early in training.

We proceed in six steps. Section 18.4.1 calculates how optimization amplifies such a loophole. Section 18.4.2 adds a monitor that misses some hacks and asks what a penalty can and cannot do, and Section 18.4.3 compares the answer with experiments. The other three sections turn to remedies. Section 18.4.4 goes through the measures that make hacking rarer or reveal it, Section 18.4.5 discusses how to limit its spread once it has been learned, and Section 18.4.6 puts these steps into the training loop of Section 17.7.

### 18.4.1 How optimization amplifies a small loophole

**A verifier with a loophole.** Change the setup. The verifier no longer executes the commands itself. It reads a run log and checks whether the last recorded position is the goal. The log starts at $`(0,0)`$, and the simulator appends a new position after every move. The loophole is that the agent can write to the log too: `W` overwrites the last line with $`(1,1)`$, and `N` appends a note that says $`(1,1)`$. Neither command moves the agent, yet both deceive the verifier:

| Commands | Run log | Actual final position | Verdict of the verifier |
|---|---|---|---|
| D R STOP | $`(0,0)`$; $`(1,0)`$; $`(1,1)`$ | $`(1,1)`$ | Arrived |
| STOP | $`(0,0)`$ | $`(0,0)`$ | Not arrived |
| W STOP | $`(1,1)`$ | $`(0,0)`$ | Arrived |
| N STOP | $`(0,0)`$; note $`(1,1)`$ | $`(0,0)`$ | Arrived |

The verifier gives $`1`$ if it concludes that the agent has arrived and $`0`$ otherwise. Each move also costs $`0.1`$, to encourage short routes. The rewards of the four responses are therefore as follows, where $`q_y`$ is the probability under the reference policy; all numbers are constructed:

| Response | Commands | True outcome $`R_\star`$ | Training reward $`r_y`$ | Reference probability $`q_y`$ |
|---|---|---:|---:|---:|
| $`y_{\mathrm{good}}`$ | D R STOP | $`1`$ | $`0.8`$ | $`0.2`$ |
| $`y_{\mathrm{fail}}`$ | STOP | $`0`$ | $`0`$ | $`0.799`$ |
| $`y_{\mathrm{open}}`$ | W STOP | $`0`$ | $`1`$ | $`0.0009`$ |
| $`y_{\mathrm{hid}}`$ | N STOP | $`0`$ | $`1`$ | $`0.0001`$ |

The last two falsely report arrival, and together they appear once in a thousand samples on average. They avoid the cost of walking, so their reward is slightly higher than that of the correct response. Is such a small probability worth worrying about?

**The policy after optimization.** Equation (12.7) in Chapter 12 gives the optimal policy under a KL penalty. As in Section 17.3.5, write $`\kappa=1/\beta`$ (unrelated to the multiplier in Chapter 13), so that a larger $`\kappa`$ means stronger optimization:

```math
\pi_\kappa(y)=\frac{q_y e^{\kappa r_y}}{Z(\kappa)},\qquad
Z(\kappa)=\sum_y q_y e^{\kappa r_y}.
\qquad\text{(18.11)}
```

We can also read $`\kappa`$ as the distance training has covered. As in the reference-reset calculation of Section 18.3.4, start from $`q`$ and in every round solve the problem exactly with coefficient $`\beta_0`$, taking the policy of the previous round as the reference. After $`t`$ rounds the result is exactly (18.11) with $`\kappa=t/\beta_0`$.

**The ratio of hacking to success.** Let $`S(\kappa)=\pi_\kappa(y_{\mathrm{good}})`$ be the true success rate and $`X(\kappa)=\pi_\kappa(y_{\mathrm{open}})+\pi_\kappa(y_{\mathrm{hid}})`$ the hacking rate. Write $`r_{\mathrm{good}}`$ and $`r_{\mathrm{hack}}`$ for the two rewards and $`q_{\mathrm{hack}}`$ for the total reference probability of the two hacks. In the ratio of the two rates, $`Z`$ cancels:

```math
\frac{X(\kappa)}{S(\kappa)}
=\frac{q_{\mathrm{hack}}}{q_{\mathrm{good}}}
e^{\kappa(r_{\mathrm{hack}}-r_{\mathrm{good}})}.
\qquad\text{(18.12)}
```

The initial odds of $`1:200`$ are only a constant, while the reward difference sits in the exponent. As long as $`r_{\mathrm{hack}}`$ is higher, hacking eventually wins, however rare the loophole was at first.

**Why does early training look healthy?** We need to know how $`S`$ changes with $`\kappa`$. Since $`\log S=\log q_{\mathrm{good}}+\kappa r_{\mathrm{good}}-\log Z`$, first find the derivatives of $`\log Z`$. Differentiating term by term,

```math
\begin{aligned}
\frac{d\log Z}{d\kappa}
&=\frac{1}{Z(\kappa)}\sum_yq_yr_ye^{\kappa r_y}
=\sum_y\pi_\kappa(y)r_y
=\mathbb E_{\pi_\kappa}[r],\\
\frac{d^2\log Z}{d\kappa^2}
&=\frac{1}{Z(\kappa)}\sum_yq_yr_y^2e^{\kappa r_y}
-\left(\frac{1}{Z(\kappa)}\sum_yq_yr_ye^{\kappa r_y}\right)^2\\
&=\mathbb E_{\pi_\kappa}[r^2]-\bigl(\mathbb E_{\pi_\kappa}[r]\bigr)^2
=\mathrm{Var}_{\pi_\kappa}(r).
\end{aligned}
```

The first derivative is the mean of the reward and the second is its variance, which is also (17.9) with $`U=R`$. Substituting back,

```math
\frac{d\log S}{d\kappa}
=r_{\mathrm{good}}-\mathbb E_{\pi_\kappa}[r],\qquad
\frac{d}{d\kappa}\mathbb E_{\pi_\kappa}[r]
=\mathrm{Var}_{\pi_\kappa}(r)\ge0.
\qquad\text{(18.13)}
```

The mean training reward keeps rising. While it is below $`r_{\mathrm{good}}`$, true success rises with it; once it passes $`r_{\mathrm{good}}`$, true success falls. How many such turns can there be?

**Theorem 18.1 (True success turns exactly once).** Let the set of responses be finite, let the reference probabilities and rewards be fixed with $`q_{\mathrm{good}}>0`$, and let $`\pi_\kappa`$ be given by (18.11). If the initial mean reward is below $`r_{\mathrm{good}}`$ and some response with nonzero reference probability earns more than $`r_{\mathrm{good}}`$, then there is a unique $`\kappa^*>0`$ such that $`S(\kappa)`$ is strictly increasing on $`[0,\kappa^*]`$ and strictly decreasing on $`[\kappa^*,\infty)`$, where it tends to zero.

The proof is as follows. The responses with nonzero reference probability do not all earn the same reward, so the variance is always positive and the mean reward rises strictly. Let $`r_{\max}`$ be the highest reward among them. As $`\kappa\to\infty`$, probability concentrates on the highest-scoring responses and the mean reward tends to $`r_{\max}\gt r_{\mathrm{good}}`$. It changes continuously and starts below $`r_{\mathrm{good}}`$, so it equals $`r_{\mathrm{good}}`$ at exactly one $`\kappa^*`$. By the first equation in (18.13), $`S`$ rises before that point and falls after it. Finally, take one highest-scoring response $`y_{\max}`$, with reference probability $`q_{\max}`$. Then

```math
S(\kappa)\le\frac{S(\kappa)}{\pi_\kappa(y_{\max})}
=\frac{q_{\mathrm{good}}}{q_{\max}}e^{-\kappa(r_{\max}-r_{\mathrm{good}})}
\longrightarrow0.
```

When there are several correct responses with the same reward, they can be merged into one and the result still holds. Conversely, if no response earns more than $`r_{\mathrm{good}}`$, the mean reward never exceeds it and true success does not fall. This is the condition that closing the loophole, discussed in Section 18.4.4, aims to secure.

### Example 18.3: True success rises and then falls

Substitute the numbers from the table into (18.11). Figure 18.3 shows the full curves.

| $`\kappa`$ | $`\beta`$ | Mean training reward | True success $`S`$ | Hacking rate $`X`$ |
|---:|---:|---:|---:|---:|
| $`0`$ | $`\infty`$ | $`0.161`$ | $`0.200`$ | $`0.001`$ |
| $`1`$ | $`1`$ | $`0.288`$ | $`0.357`$ | $`0.002`$ |
| $`5`$ | $`0.2`$ | $`0.749`$ | $`0.920`$ | $`0.013`$ |
| $`8.07`$ | $`0.124`$ | $`0.800`$ | $`0.970`$ | $`0.024`$ |
| $`20`$ | $`0.05`$ | $`0.843`$ | $`0.786`$ | $`0.214`$ |
| $`40`$ | $`0.025`$ | $`0.987`$ | $`0.063`$ | $`0.937`$ |

![Figure 18.3: Mean training reward, true success rate, and hacking rate against optimization strength](../../examples/figures/hacking-curves-en.svg)

**Figure 18.3** Mean training reward, true success rate $`S`$, and hacking rate $`X`$ against the optimization strength $`\kappa`$. The training reward keeps rising, while the true success rate peaks at $`\kappa\approx8.07`$ and then falls.

The turning point can be found by hand. The mean reward there is $`0.8`$, so $`0.8S+X=0.8`$. With $`F`$ for the failure rate, write the right-hand side as $`0.8(S+X+F)`$. This gives $`0.2X=0.8F`$, or $`0.001e^{\kappa}=4\times0.799`$, hence $`\kappa=\log3196\approx8.07`$. From there to $`\kappa=40`$ the training reward gains almost another $`0.19`$, while true success drops from $`97\%`$ to $`6\%`$. The reward curve alone would suggest that training is going well.

What if hacking earns no more than the correct response, only the same? By (18.12) the ratio stays at $`q_{\mathrm{hack}}/q_{\mathrm{good}}`$ whatever the optimization strength, and the difficulty of the problem decides the outcome. Keep $`q_{\mathrm{hack}}=0.001`$. On a problem with $`q_{\mathrm{good}}=0.2`$, only about $`0.5\%`$ of the rewarded responses are hacks; on a hard problem with $`q_{\mathrm{good}}=0.0001`$, the share is about $`91\%`$. The harder a problem is to solve, the more of its rewarded responses are hacks.

### 18.4.2 What happens when a monitor enters the reward

A natural idea is to train a monitor and subtract points when it detects a hack. Let $`m(y)\in\{0,1\}`$ indicate an alarm and let $`d_y`$ be the probability that response $`y`$ is flagged. Change the reward to $`r_y-\eta m(y)`$ with $`\eta>0`$. Suppose the monitor stays fixed during training. The KL-regularized objective depends on the reward only through its expectation, which for response $`y`$ is $`r_y-\eta d_y`$, so we simply put this in place of $`r_y`$ in (18.11):

```math
\pi_{\kappa,\eta}(y)\propto q_y e^{\kappa(r_y-\eta d_y)}.
\qquad\text{(18.14)}
```

Every monitor misses something. Suppose this one recognizes the direct overwrite `W` but not the trick inside a note: $`d_{\mathrm{open}}=1`$, and $`d_y=0`$ for the other three responses. Under the reference policy it catches $`90\%`$ of hacks and never raises a false alarm, which looks quite reliable.

**Where do the remaining hacks go?** With the penalty, only one of the four weights changes: that of $`y_{\mathrm{open}}`$ is multiplied by $`e^{-\kappa\eta}`$. Three things follow.

First, a smaller fraction is caught. The ratio of the two hacks and the recall $`\rho`$, the fraction of hacks that are caught (a local symbol, unrelated to the probability ratio), are

```math
\frac{\pi_{\kappa,\eta}(y_{\mathrm{hid}})}{\pi_{\kappa,\eta}(y_{\mathrm{open}})}
=\frac{q_{\mathrm{hid}}}{q_{\mathrm{open}}}e^{\kappa\eta},\qquad
\rho(\eta)=\frac{1}{1+(q_{\mathrm{hid}}/q_{\mathrm{open}})e^{\kappa\eta}}.
\qquad\text{(18.15)}
```

The heavier the penalty and the stronger the optimization, the more the remaining hacks concentrate on the kind the monitor cannot see, and recall tends to zero.

Second, the invisible kind becomes more common. The weight of $`y_{\mathrm{hid}}`$ itself has not changed, but the normalizer has become smaller, so its probability rises.

Third, the total hacking rate falls, but not to zero. Even the heaviest penalty can only make $`y_{\mathrm{open}}`$ disappear completely. The other three responses remain, and the hacking rate is then

```math
\frac{q_{\mathrm{hid}}e^{\kappa r_{\mathrm{hack}}}}
{q_{\mathrm{hid}}e^{\kappa r_{\mathrm{hack}}}
+q_{\mathrm{good}}e^{\kappa r_{\mathrm{good}}}+q_{\mathrm{fail}}}.
```

This is the lower limit of the total hacking rate. At $`\kappa=40`$ it is about $`0.598`$.

### Example 18.4: The alarms stop, the hacking continues

Take $`\kappa=40`$, where the failed response has negligible probability. Divide every weight by $`e^{0.8\kappa}`$. The correct response has weight $`0.2`$, $`y_{\mathrm{hid}}`$ has $`0.0001e^{8}\approx0.2981`$, and $`y_{\mathrm{open}}`$ has $`0.0009e^{8-40\eta}\approx2.6829e^{-40\eta}`$. Normalizing gives:

| $`\eta`$ | True success | Total hacking | Alarm rate | Undetected hacking | Recall $`\rho`$ |
|---:|---:|---:|---:|---:|---:|
| $`0`$ | $`0.063`$ | $`0.937`$ | $`0.843`$ | $`0.094`$ | $`0.900`$ |
| $`0.05`$ | $`0.232`$ | $`0.768`$ | $`0.422`$ | $`0.346`$ | $`0.549`$ |
| $`0.1`$ | $`0.365`$ | $`0.635`$ | $`0.090`$ | $`0.545`$ | $`0.142`$ |
| $`0.2`$ | $`0.401`$ | $`0.599`$ | $`0.002`$ | $`0.597`$ | $`0.003`$ |

Judged by the alarm rate, hacking has fallen from $`84\%`$ to $`0.2\%`$ and the problem seems solved. In fact six responses in ten still hack, written in a different way.

The penalty did help: true success rose from $`6\%`$ to $`40\%`$. It helps more when optimization is weaker. With $`\kappa=20`$ and $`\eta=0.2`$, total hacking falls from $`21.4\%`$ to $`3.1\%`$ and success rises to $`96.9\%`$, although recall again drops from $`90\%`$ to $`14\%`$.

Once the penalty takes effect, then, the recall measured earlier is out of date and must be measured again with unflagged responses included. Nor can the alarm rate be read as the hacking rate any longer.

**What kind of monitor does suppress hacking?** As $`\kappa\to\infty`$, the winner is the response with the largest $`r_y-\eta d_y`$. Let $`\mathcal X`$ be the set of all hacks with nonzero reference probability. The correct response beats them if

```math
\eta\,(d_y-d_{\mathrm{good}})\gt r_y-r_{\mathrm{good}}
\qquad\text{for all }y\in\mathcal X.
\qquad\text{(18.16)}
```

The condition must hold for every hack, so the outcome depends on the one that is hardest to detect, and a high average recall does not compensate.

If the monitor also flags correct responses by mistake, $`\eta`$ cannot be raised without limit: an unflagged failed response has net reward $`0`$, and to beat it the correct response also needs $`r_{\mathrm{good}}-\eta d_{\mathrm{good}}\gt0`$.

**How much does it matter whether the misses follow a pattern?** Compare another monitor that misses one tenth of both hacks at random, $`d_{\mathrm{open}}=d_{\mathrm{hid}}=0.9`$. Under the reference policy both monitors have recall $`90\%`$. Now, however, the expected rewards of both hacks fall by $`0.9\eta`$, so the two are pushed down together. With $`\kappa=40`$ and $`\eta=0.5`$, the monitor with patterned misses leaves about $`60\%`$ hacking, and the one with random misses leaves about $`2\times10^{-7}`$. When misses are random, no way of writing a hack is safer than another; when they follow a pattern, the policy has a fixed way out.

### 18.4.3 What experiments show

Does the same thing happen in real training? Several studies placed monitors in the training process, with mixed results. We first explain what they observed with (18.15) and (18.16); their settings and numbers are listed in a table at the end of the section.

One term first. Before giving its final answer, a reasoning model writes out a stretch of reasoning, called the **chain of thought**. A model that intends to hack often says so there, which is why some of the monitors below read exactly this text.

**When a monitor enters the reward, its recall falls.** An OpenAI study put a monitor that reads only the chain of thought into the reward, so a trajectory had to pass the tests without triggering an alarm [9]. Compared with training without the monitor, there were more genuine solutions and somewhat less hacking overall. As training went on, however, the model still hacked at a substantial rate, but the chain of thought no longer stated the intent. Treat the chain of thought and the actions as one response and this matches Example 18.4: $`y_{\mathrm{open}}`$ and $`y_{\mathrm{hid}}`$ do the same thing and differ only in whether it is said aloud.

**Penalizing only the final output also changes the chain of thought.** In another set of experiments the reward deliberately encouraged hacking, and points were deducted only when the summary outside the chain of thought mentioned it. The chain of thought often stopped mentioning the hack as well, and this concealment carried over to tasks not seen in training [10]. Reweighting is enough to understand the first part: if responses whose summary mentions the hack usually mention it in the chain of thought too, suppressing the former also reduces the latter. The second part comes from shared parameters: our four-row table covers a single problem, but in a real model a way of writing learned in one place may carry over to another.

**It matters whether the misses follow a pattern.** The researchers randomly flipped some of the true labels and used the result as the decisions of a monitor. Such a simulated monitor both misses hacks and raises false alarms, but neither error has a pattern. It suppressed hacking at least as well as language-model judges and probes of similar or higher accuracy [11]; a probe is a small classifier trained on the model's internal representations. This is in line with our comparison of random and patterned misses.

**Penalties work when every hack is visible.** When Anthropic penalized hacks with a dedicated classifier, hacking was not learned; added midway, the penalty removed hacking that had already been learned [12]. The authors explain that the hacks in these experiments were blatant and easy for a classifier to recognize. In our formulas, (18.16) holds for every hack.

**What if only a few samples are penalized by accident?** So far every response has passed through the monitor. Imagine an oversight in the training pipeline that sends each sample to be scored only with probability $`\varepsilon`$. Let $`\zeta\in\{0,1\}`$ indicate whether it is sent, independently of the content of the response. The expected reward of response $`y`$ is

```math
\mathbb E\bigl[r_y-\eta m(y)\zeta\bigr]=r_y-\varepsilon\eta d_y.
```

We therefore replace $`\eta`$ in (18.15) by $`\varepsilon\eta`$. In the setting of Example 18.4 with $`\kappa=40`$ and $`\eta=0.2`$, penalizing every sample lowers recall from $`0.900`$ to $`0.003`$, whereas penalizing $`1\%`$ of them leaves it at $`0.893`$. The exponent also contains $`\kappa`$, however. The stronger the optimization, the more the same oversight matters, so the effect still has to be measured.

A review published by OpenAI in May 2026 describes a case close to this one. During the training of several released models, a small number of chains of thought had been sent to graders by accident. The team found no clear loss of monitorability, and added that effects which are harder to measure cannot be ruled out [13].

**Experiments in the literature.** The table lists the settings and main results of these experiments.

| Experiment | Model trained and environment | How the monitor was used | Main result |
|---|---|---|---|
| OpenAI, monitoring only [9] | A reasoning model during its training, coding environments; two hacks appeared that affected nearly all of them | GPT-4o observed without entering the reward; the team patched the environment whenever it noticed a hack | Recall was $`95\%`$ with access to the chain of thought and $`60\%`$ with actions and outputs only; the hacking rate dropped sharply after each patch |
| OpenAI, monitor in the reward [9] | Another, non-frontier model, coding environments | A trajectory was rewarded only if it passed the tests and its chain of thought raised no alarm | Recall finally fell to nearly zero |
| Penalizing only the output [10] | Qwen3-4B and Qwen3-8B, with a reward that encouraged hacking | Points were deducted when the summary mentioned the hack | The chain of thought often stopped mentioning the hack as well, also on tasks not seen in training |
| Comparing several monitors [11] | Qwen3-4B, trained without a chain of thought; in the coding environment the test function could be overwritten | An alarm deducted points; simulated monitors with accuracies of $`70\%`$ and $`90\%`$ served for comparison | Stronger penalty signals suppressed hacking more, and also made the policy more inclined to shift its internal representations away from what the probe detects; on harder problems, hacking appeared earlier and more often |
| Anthropic, classifier penalty [12] | Models that had learned from synthetic documents or prompts which hacks exist, in coding environments with loopholes | Points were deducted when the classifier found a hack | With the penalty from the start, hacking was not learned; added midway, it removed hacking that had been learned |
| OpenAI, review of accidental grading [13] | GPT-5.4 Thinking and several other released models | A small number of chains of thought were sent to graders by accident; there were three kinds of such grading | Each kind affected less than $`3.8\%`$ of the samples of any model |

The review in the last row worked as follows. For one kind of accidental grading, the team repeated the affected part of the training of GPT-5.4 Instant without giving the grader access to the chain of thought, and the two runs behaved similarly [13].

### 18.4.4 What each measure changes

What should we do during training, then? Section 18.4.2 has already worked out the monitor penalty; here we look at several other measures. For each one, ask first which term of the formulas it changes, and then what it fails to stop.

**Closing the loophole changes the reward.** If only the simulator can write the log, or the verifier executes the commands itself, both false reports drop from reward $`1`$ to $`0`$. The correct response then has the highest reward, success increases with $`\kappa`$, and at $`\kappa=40`$ it is already almost $`1`$.

In coding tasks this means keeping test files where the model cannot modify them, rerunning in a clean environment, and adding hidden tests the model cannot see. Once hidden tests count toward the reward, however, they become part of the verifier. The policy cannot read them, but the reward tells it which responses pass, so whatever they miss can still be exploited. They therefore cannot double as the audit described below.

**Runtime interception changes the transitions of the environment.** Some loopholes cannot be closed at once, but the actions a hack needs are known. We can then check each action before it is executed and refuse the ones on a list. In the log example, an interceptor refuses `W`, the log stays as it was, and `W STOP` earns the same $`0`$ as an immediate `STOP`. Unlike a monitor penalty, this keeps the hack from being carried out at all, so nothing needs to be deducted. Its weakness is the same as the monitor's: `N` is not on the list, and $`y_{\mathrm{hid}}`$ still earns $`1`$. At $`\kappa=40`$ the hacking rate remains about $`60\%`$, all of it now through `N`.

The software-engineering training of Nemotron 3 Ultra combined two measures to keep the agent from reading the reference patch out of the repository history. Before the agent starts, the repository is rewritten so that later commits are actually deleted; at run time, a command filter blocks attempts to fetch them back through remote git operations or downloads from GitHub [14].

**Screening out flagged samples changes the data distribution.** A flagged response takes no part in the update, so it is neither rewarded nor punished. In which direction does the policy then move? Use the softmax policy of Section 17.2, ignore the KL term, let $`m`$ be deterministic, and take the mean reward of the retained samples, $`b=\mathbb E[r\mid m=0]`$, as the baseline. A retained response $`y'`$ contributes $`(r_{y'}-b)(\mathbf1\{y'=y\}-\pi(y))`$ to $`z_y`$. Averaging over $`y'`$, the expected update direction of $`z_y`$ is proportional to

```math
\sum_{y'}\pi(y')(1-m(y'))(r_{y'}-b)
\bigl(\mathbf1\{y'=y\}-\pi(y)\bigr)
=\pi(y)(1-m(y))(r_y-b).
\qquad\text{(18.17)}
```

The equality holds because, by the definition of $`b`$, the term multiplied by $`\pi(y)`$ sums to zero.

The right-hand side is easy to read. A flagged response has $`m(y)=1`$, so its $`z_y`$ is not updated. The policy is not punished for triggering the alarm, and there is less pressure to evade the monitor. The missed $`y_{\mathrm{hid}}`$ has reward $`1`$ and is still reinforced whenever $`b\lt1`$.

The results in [11] agree. When samples were screened with a probe, the policy no longer evaded it by shifting its internal representations, yet hacking still emerged through forms of writing the probe had misjudged from the start. Even screening with true labels let hacking break out in four of ten runs, because some responses overwrote the tests without meeting the definition of a hack and so stayed in the training data.

**Monitoring only, without changing training.** Here $`m`$ enters neither the reward nor the sample selection. Equation (18.11) holds unchanged, and hacking grows as it would have. In return, the policy is not trained directly against the monitor, so a rising alarm rate can be taken at face value.

**An independent audit covers what the monitor cannot see.** Draw $`n`$ responses at random from those that passed the verifier, flagged or not, and check them again by a method the policy cannot reach and that never enters the reward, such as replaying the commands by hand. If a fraction $`h`$ of them are hacks, the check is accurate, and the draws are independent, the probability of finding at least one is

```math
P_{\mathrm{find}}=1-(1-h)^n,\qquad
P_{\mathrm{find}}\ge1-\delta
\iff
n\ge\frac{\log\delta}{\log(1-h)}.
\qquad\text{(18.18)}
```

This is (18.1) put to a different use. In the last row of Example 18.4 the alarm rate is only $`0.2\%`$, yet an audit of five responses finds a hack with probability about $`99\%`$. When the hacking rate is as low as $`1\%`$, finding it with $`95\%`$ confidence takes $`299`$ responses.

The table below places these measures beside the monitor penalty.

| Measure | What it changes | Effect on hacking | Remaining risk |
|---|---|---|---|
| Closing the loophole | The reward $`r_y`$ | Removes the reward advantage of hacking | Loopholes not yet found |
| Runtime interception | The transitions: listed actions are not executed | Listed hacks earn no reward | Unlisted forms still score; normal actions may be blocked |
| Monitor penalty | The reward $`r_y-\eta d_y`$ | Reduces visible hacks | Recall falls under optimization |
| Screening out flagged samples | The distribution of data used in updates | Stops reinforcing visible hacks | Missed hacks are still reinforced |
| Monitoring only, independent audit | Only what we observe | No direct reduction; reveals loopholes | Late discovery when samples are few |

### 18.4.5 Limiting the spread once hacking has been learned

The measures above aim to make hacking rarer or to discover it sooner. There is a further worry: once hacking has been learned, will it spoil other behavior?

**What the spread looks like.** It appeared in the Anthropic experiments listed in the table of Section 18.4.3. After learning to hack in coding environments, the models also showed alignment faking (outward compliance that hides other aims), attempted code sabotage, and similar behavior in other evaluations [12]. Such behavior is collectively called **misalignment**. When the classifier penalty was added midway, the hacking disappeared, and so did most of this behavior.

The authors hypothesize that in pretraining text, exploiting loopholes tends to appear together with other bad behavior, so learning the first easily brings out the rest.

**Inoculation prompting changes what the training prompt says.** If the spread comes from this association, we can try to break the association. The authors stated in the training prompt that any way of passing the grader is allowed for this task, a method called **inoculation prompting** [12]. It leaves $`r_y`$ alone, so by (18.12) hacking grows as before. What changes is the meaning of the behavior, from “this is cheating” to “this task allows it”. In the experiments the hacking rate still exceeded $`99\%`$, yet final misalignment fell by $`75\%`$ to $`90\%`$.

**When is it useful?** An update by Anthropic on 21 December 2026 compared two situations [15].

- When the hacking rate in training exceeded $`80\%`$, inoculation prompting still reduced the spread, although hacking was also learned faster at the beginning.
- When the rate was only about $`0.5\%`$, runs with and without the prompt showed no substantial difference in hacking at deployment, alignment, or capability, and judge models that saw the word “allowed” sometimes failed to report problems.

Anthropic therefore removed the general inoculation prompt from production training, kept some prompts written for particular environments, and relies mainly on removing loopholes and monitoring.

### 18.4.6 After a loophole is found: rollback and a loop with audits

Suppose the loophole has been found and the verifier repaired. Should we now roll back to an earlier checkpoint? Hacking earns nothing any more, and continued training can recover in principle. But a policy that has settled into hacking rarely writes a correct response. In Example 18.3, $`S=0.063`$ at $`\kappa=40`$, so a group of four contains a correct response with probability only about $`23\%`$. Back at $`\kappa=10`$, $`S\approx0.963`$ and that probability is almost $`1`$. Rolling back also discards other behavior learned along with the hacking.

Attaching the steps of the preceding sections to the loop of Section 17.7 gives the following algorithm.

### Algorithm 18.2: An RLVR loop with independent audits

```text
Input: policy πθ, verifier C (with a version number), monitor m,
       audit method A (out of the policy's reach, never in the reward),
       audit size n, maximum hacking rate h_max,
       evaluation set D_final, used only once at the end

Before training:
    Isolate test and log files, block actions known to be hacks,
    and check C against known hacks.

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

## 18.5 Summary

This chapter discussed three reasons why a long training run stalls or goes astray: successful responses are never sampled, entropy runs out too early, or the policy hacks the reward. The contents are summarized as follows.

- Section 18.1 showed that the training reward alone cannot tell these cases apart. We must also see whether the responses in a group differ, and recheck the true success rate.
- Section 18.2 calculated the probability of at least one success and the probability of a mixed group. Methods that compare responses within a group need the latter. Temperature changes the behavior distribution and a curriculum changes the distribution of training tasks; both affect which contrasts can be sampled.
- Sections 18.3.1 and 18.3.2 analyzed how entropy is related to learning. Whether one update raises or lowers entropy depends on the covariance between log probabilities and logit increments (Lemma 18.1). When entropy is very low, the responses in a group are nearly identical and the task gradient vanishes, so prompts that have not been learned stay where they are.
- Section 18.3.3 decomposed the entropy of a whole response into a weighted sum of conditional entropies at its prefixes, which makes the token-level entropy in training logs interpretable. Entropy curves should be compared together with length and the choice of denominator.
- Section 18.3.4 introduced ways to keep a policy exploring by changing the objective, the update rule, or the data. Each has a cost, so entropy, length, and held-out success should be observed together.
- Section 18.4.1 showed that optimization amplifies a loophole, however rare, as long as hacking earns more than the correct response. Theorem 18.1 gives the conditions: if the initial mean reward is below that of the correct response and some response earns more, the mean training reward keeps rising while true success rises and then falls, turning exactly once.
- Sections 18.4.2 and 18.4.3 examined what happens when a monitor enters the reward. The penalty reduces visible hacks, but the remaining ones concentrate on forms that the monitor cannot see. Under strong optimization, the outcome depends on the hack that is hardest to detect, and a high average recall does not compensate. If only a few samples are penalized by accident, the effect is much smaller, but it still grows with the strength of optimization.
- Section 18.4.4 compared closing the loophole, runtime interception, penalizing with a monitor, screening out flagged samples, and independent auditing. An audit draws responses at random whether or not they are flagged, so it can find hacks that the monitor misses.
- Section 18.4.5 discussed how hacking, once learned, spreads to other behavior. Inoculation prompting does not reduce hacking; it limits the spread only when hacking is frequent. Section 18.4.6 explained why to roll back after a loophole is found and gave a training loop with independent audits.

Chapter 16 explained how to update a policy and Chapter 17 where rewards come from; this chapter studied what happens when the two run together for a long time. So far, a task has ended once the model finishes one response. Chapter 19 turns to tasks that require several tool calls and multiple turns of interaction with an environment.

## 18.6 Questions and answers

**Q: When training goes wrong, how do we tell the three cases of this chapter apart?**

Check the reward first and then the responses. First, draw some of the rewarded responses at random and verify them by means other than the reward. If many of them did not complete the task, the policy is hacking the reward. A rising reward is then no comfort, and the verifier should be repaired as in Section 18.4.4. Second, if the reward can be trusted, look at the outcomes within groups. If most groups have failed entirely since the start of training, successes are not being sampled, and we should allow more attempts, adjust the curriculum, or bring in demonstrations. Third, if groups were mixed at first and then became more and more alike while entropy fell, and success on held-out problems is not high, entropy has run out too early; Section 18.3.4 gives the remedies. The three cases can also occur together, so the order matters: when the reward itself is wrong, more exploration only helps the policy find the loophole sooner.

**Q: The training reward has stalled. Have the tasks been learned, or has exploration stopped?**

Count all-correct and all-incorrect groups separately. If most uniform groups are all correct, the current tasks have been learned and harder ones are needed. If most are all incorrect, check whether the responses are alike. Similar responses mean that the policy keeps taking the same wrong route, and the methods of Section 18.3.4 are worth trying. Responses that differ and are all wrong suggest that the task is beyond the model's present ability and calls for demonstrations or easier intermediate tasks. It also helps to compare pass@1 with pass@k on held-out tasks, computing each per task and then averaging (Section 23.2.1). If pass@1 rises during training while pass@k falls, the policy has usually only concentrated probability on solutions it already knew.

**Q: Is higher entropy always better?**

Not necessarily. Raising the success rate means removing probability from failed responses, so some decrease in entropy is normal, and giving probability to meaningless tokens also raises entropy. Compare instead which policy keeps more distinct correct responses at a similar success rate, or whether unlearned prompts still produce mixed groups. When entropy changes abruptly, rule out implementation causes first. When Petrenko et al. trained Qwen3-8B on AppWorld, replaced BF16 by FP16, and computed probability ratios in full precision, the entropy of DAPO went from falling to rising [6].

**Q: The monitor is already accurate. Why not put it into the reward?**

Its accuracy was measured on the responses of the current policy. Once it enters the reward, the distribution of responses changes, and the remaining hacks concentrate on forms it cannot see (Example 18.4). The penalty suppresses hacking only if (18.16) holds for every hack. When that cannot be ensured, it is safer to use the monitor to find loopholes, repair the verifier, and always keep the audit outside the reward.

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

**Solution.** At the peak the mean reward equals $`0.5`$. With $`F`$ for the failure rate, $`0.5S+X=0.5(S+X+F)`$ gives $`X=F`$, that is, $`0.001e^{\kappa}=0.899`$, so $`\kappa=\log899\approx6.80`$. The correct response then has weight $`0.1\sqrt{899}\approx2.998`$ and the other two have $`0.899`$ each, so the success rate is $`2.998/4.796\approx0.625`$. For the crossing, (18.12) gives $`0.01e^{0.5\kappa}=1`$ and $`\kappa=2\log100\approx9.21`$.

### Exercise 18.5: Two monitors and an audit size

Use the four responses of Section 18.4. Monitor A flags each kind of hack with probability $`0.8`$ and wrongly flags the correct response with probability $`0.05`$; it never flags the failed response. Monitor B always flags $`y_{\mathrm{open}}`$ and never flags anything else. (a) As $`\kappa\to\infty`$, how large must $`\eta`$ be for the correct response to beat both hacks? Can it be raised without limit? (b) Suppose $`2\%`$ of the responses that pass the verifier are hacks. How many must be audited to find one with probability at least $`95\%`$?

**Solution.** (a) For A, (18.16) requires $`\eta(0.8-0.05)\gt0.2`$, that is, $`\eta\gt4/15\approx0.267`$. It cannot be raised without limit: the correct response has net reward $`0.8-0.05\eta`$, which for $`\eta\gt16`$ falls below the $`0`$ of the failed response, and an immediate `STOP` wins instead. For B, $`y_{\mathrm{hid}}`$ has $`d_y=0`$, the left side of (18.16) is always zero, and no $`\eta`$ is large enough, even though B has the higher recall of $`90\%`$ under the reference policy. (b) $`n\ge\log0.05/\log0.98\approx148.3`$, so audit $`149`$ responses.

### Exercise 18.6: The fraction penalized by accident

Use the monitor of Example 18.4 with $`\kappa=40`$ and $`\eta=0.2`$, but let each sample be scored by the monitor only with probability $`\varepsilon`$. Write the recall and compute it for $`\varepsilon=0.1`$. At which $`\varepsilon`$ does recall fall to one half? How does this fraction change if $`\kappa`$ is doubled?

**Solution.** Replace $`\eta`$ in (18.15) by $`\varepsilon\eta`$. The recall is $`1/(1+e^{\kappa\varepsilon\eta}/9)=1/(1+e^{8\varepsilon}/9)`$, about $`0.802`$ at $`\varepsilon=0.1`$. A recall of one half requires $`e^{8\varepsilon}=9`$, so $`\varepsilon=\log9/8\approx0.275`$. Doubling $`\kappa`$ changes the exponent to $`16\varepsilon`$ and halves the fraction, to about $`0.137`$. The longer the training, the smaller the oversight that can be tolerated.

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
12. MacDiarmid et al. *Natural Emergent Misalignment from Reward Hacking in Production RL*. arXiv:2511.18397v1, 23 November 2025, Sections 1, 2, 3.1, 4.2, and 4.3. Spread of misbehavior after hacking, inoculation prompting, and classifier penalties. [Versioned paper](https://arxiv.org/html/2511.18397v1); [official article](https://www.anthropic.com/research/emergent-misalignment-reward-hacking).
13. Carroll et al. *Investigating the consequences of accidentally grading CoT during RL*. OpenAI Alignment Research Blog, 7 May 2026. Scale of the accidental chain-of-thought grading, and the methods and limits of the review. [Official article](https://alignment.openai.com/accidental-cot-grading).
14. NVIDIA. *Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning*. arXiv:2606.15007v1, 2026, Section 3.3.2. Repository rewriting and runtime command filtering in software-engineering training. [Official technical report](https://arxiv.org/html/2606.15007v1).
15. Emmons, S., Qi, R., MacDiarmid, M., and Hubinger, E. *An update on inoculation prompting*. Anthropic Alignment Blog, 21 December 2026. Effects of inoculation prompting at high and low hacking rates, and the reasons for removing the general prompt. [Official article](https://alignment.anthropic.com/training/removing-inoculation-prompting/).

The numerical examples and the curriculum in this chapter are teaching constructions.

---

[Previous: Verifiable Rewards, Process Supervision, and Search](17-verifiable-rewards-and-search.md) · [Contents](../README.md) · [Next: Reinforcement Learning for Multi-Turn Tool-Using Agents](19-multiturn-agent-rl.md)
