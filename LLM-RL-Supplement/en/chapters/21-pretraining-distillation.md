# Chapter 21: Pretraining, Self-Training, Reinforcement Learning, and Distillation

![Figure 21.1: Where we are in this book](../../examples/figures/map-21-en.svg)

**Figure 21.1** Where we are in this book.

The preceding chapters started from an existing model and studied how to update it with rewards, and Chapter 20 clarified which policy generated the data for the update. But where does this model come from? How can the abilities that it acquires through RL be passed on to another model? And can it keep learning after it is deployed? A single update cannot answer these questions. We need to look at the complete training process.

This chapter writes down the objective at each stage of that process and shows when the model imitates data, when it optimizes its own sampled behavior, and when it learns from a teacher. We then ask what has actually changed in the model when its score rises, and how it can keep learning from user feedback after deployment. The derivations use the likelihood and policy-gradient objectives in Chapter 11, the KL analysis in Chapter 12, and the group baselines in Chapter 15. Research that constructs RL rewards from ordinary text is optional reading in Appendix E.

## 21.1 Motivating question: What does a training-stage name tell us?

A training report often lists many stages: pretraining, SFT, post-training, distillation. Does knowing their names tell us what the model is learning?

Consider three operations. We can keep successful routes and apply supervised fine-tuning. We can sample routes and use success rewards in a policy gradient. We can also let a student visit a prefix and ask an RL-trained teacher for a distribution over its next action. All three may appear in one language-model project, but their optimization variables and gradient paths differ.

Two descriptions are useful. A project has stages such as pretraining, continued pretraining, SFT, post-training, and distillation. Its mathematical updates may use maximum likelihood, reward-weighted likelihood, preference losses, policy gradients, or distribution matching. One stage can combine several mechanisms, and one mechanism can appear at several stages.

Initialization is another separate choice. Training from random parameters, continuing an existing base model, and starting from a model that already reasons well are different experiments. Published model reports document different combinations of initialization, data, rewards, and transfer stages [8,11–15]. Those dependencies, rather than the stage name alone, determine the learning problem.

We begin with the simplest operation: keeping only successful responses.

## 21.2 How filtering creates a new training distribution

### 21.2.1 The acceptance function

Fix an input $`x`$. Generate $`y`$ using $`\pi_{\mathrm{old}}`$, and accept it with probability $`a(x,y)\in[0,1]`$. The acceptance rate is

```math
Z(x)=\sum_y\pi_{\mathrm{old}}(y\mid x)a(x,y).
\qquad\text{(21.1)}
```

If $`Z(x)>0`$, the conditional distribution of accepted responses is

```math
q(y\mid x,\mathrm{accept})=
\frac{\pi_{\mathrm{old}}(y\mid x)a(x,y)}{Z(x)}.
\qquad\text{(21.2)}
```

This is the conditional-probability formula. The numerator is the probability of generating $`y`$ and accepting it; the denominator is the probability of acceptance. For a binary correctness verifier, one can take $`a(x,y)=R(x,y)`$.

Now apply SFT to accepted responses. Use the sum of token log probabilities for each complete response, without an additional response-length divisor. The ideal population loss is

```math
\mathcal L_{\mathrm{accepted}}(\theta)
=-\mathbb E_{y\sim q}\log\pi_\theta(y\mid x)
=H(q)+D_{\mathrm{KL}}(q\Vert\pi_\theta).
\qquad\text{(21.3)}
```

With adequate model capacity and exact optimization, the new policy approaches $`q`$. If acceptance means true binary success, $`q`$ assigns mass only to successful responses. This explains the improvement in the ideal filtering problem. A general acceptance function need not have this property: one that rewards formatting while overlooking correctness may reduce actual success.

The accepted distribution also inherits the old policy's support. A solution that the old policy never generates cannot appear through filtering alone.

### Example 21.1: Conditioning the grid policy on success

Use the three Chapter 11 responses, with old probabilities $`(0.5,0.25,0.25)`$ and binary rewards $`(1,1,0)`$. The acceptance rate is $`Z=0.75`$, giving

```math
q=(2/3,\ 1/3,\ 0).
\qquad\text{(21.4)}
```

Exact imitation would raise success to one while retaining the original $`2:1`$ ratio between the two successful routes. A success label supplies no preference between them. A finite-logit softmax can approach, but cannot attain, the exact zero in (21.4).

With several tasks, the task distribution needs attention too. If $`Z(x)=0`$ for a task, filtering produces no examples for it. If accepted responses from all tasks are pooled directly, high-acceptance tasks can contribute more examples. Per-task quotas, reweighting, and additional exploration define different training distributions.

### 21.2.2 The local connection to policy gradients

How does imitating filtered responses relate to a policy gradient on the reward itself? For a fixed input, write $`J(\theta)=\mathbb E_{y\sim\pi_\theta}[R(x,y)]`$. Freeze a sampling snapshot and define

```math
F(\theta;\theta_{\mathrm{old}})
=\mathbb E_{y\sim\pi_{\mathrm{old}}}
[R(x,y)\log\pi_\theta(y\mid x)].
\qquad\text{(21.5)}
```

When $`a=R`$ is a valid acceptance probability and $`Z(x)>0`$,

```math
F(\theta;\theta_{\mathrm{old}})
=Z(x)\mathbb E_q\log\pi_\theta(y\mid x)
=-Z(x)\mathcal L_{\mathrm{accepted}}(\theta).
```

The snapshot determines $`Z(x)`$, so it is constant during this update. Minimizing the accepted-data loss maximizes $`F/Z(x)`$. For one input this is a fixed scale. Averaging individually normalized losses equally across inputs introduces task-dependent weights $`1/Z(x)`$.

At $`\theta=\theta_{\mathrm{old}}`$, with a parameter-independent reward,

```math
\left.\nabla_\theta F\right|_{\theta_{\mathrm{old}}}
=\mathbb E_{\pi_{\mathrm{old}}}[R\nabla_\theta\log\pi_\theta]
=\left.\nabla_\theta J\right|_{\theta_{\mathrm{old}}}.
\qquad\text{(21.6)}
```

In the grid example, the ascent gradient of accepted-data log likelihood with respect to the three softmax logits is $`q-\pi_{\mathrm{old}}=(1/6,1/12,-1/4)`$. The reward gradient is $`(1/8,1/16,-3/16)`$; dividing it by $`Z=3/4`$ gives exactly the accepted-data gradient.

This equality holds only at the sampling snapshot. After several epochs on fixed samples, the parameters have moved but the sampling distribution has not, so the update direction departs from the policy gradient.

### 21.2.3 The best-of-N distribution and its distillation

The acceptance function above looks at one response at a time. Another common filter looks at a group: draw $`N`$ responses to the same input and keep only the one with the highest reward. This is best-of-N from Section 17.6. What is the distribution of the response that is kept, and how far is it from the original policy?

Start with two draws. The three routes still have probabilities $`(0.5,0.25,0.25)`$. The first two succeed and the third fails, but the first now has an extra cost, so the rewards are $`(0.8,1,0)`$. The failed route is kept only if both draws produce it, which has probability $`0.25^2=0.0625`$. The first route is kept if neither draw is the better second route and the two draws are not both failures, which has probability $`0.75^2-0.25^2=0.5`$. The remaining $`1-0.75^2=0.4375`$ belongs to the second route.

The general case is counted in the same way. Omit $`x`$, assume that no two responses have the same reward, and draw $`N`$ responses independently from the reference policy $`\pi_{\mathrm{ref}}`$. Let $`F_{\mathrm{ref}}(y)`$ be the probability that one more draw has a reward no higher than $`R(y)`$, and let $`F_{\mathrm{ref}}^-(y)`$ be the probability that its reward is strictly lower. Their difference is exactly $`\pi_{\mathrm{ref}}(y)`$. The response $`y`$ is kept when none of the $`N`$ responses is better than $`y`$, except in the case where all $`N`$ are worse than $`y`$. The second event is contained in the first, so the probabilities can be subtracted:

```math
\pi_{\mathrm{BoN}}(y)=F_{\mathrm{ref}}(y)^N-F_{\mathrm{ref}}^-(y)^N.
\qquad\text{(21.7)}
```

If the reward only says right or wrong, all correct responses are tied. Suppose that we then keep one of them at random. At least one correct response appears with probability $`1-(1-Z)^N`$, and given this event, the response that is kept follows (21.2). When the reward can rank the responses, (21.7) says more.

How is this related to RL with a KL penalty? The optimal policy in (12.7) multiplies the probability of each response by $`e^{R/\beta}/Z`$, where $`Z`$ is now the normalizing constant, so the factor depends on the size of the reward. Factor (21.7) with $`a^N-b^N=(a-b)\sum_ia^ib^{N-1-i}`$ and divide by $`\pi_{\mathrm{ref}}(y)`$. This also gives a multiplier:

```math
N F_{\mathrm{ref}}^-(y)^{N-1}
\ \le\
\frac{\pi_{\mathrm{BoN}}(y)}{\pi_{\mathrm{ref}}(y)}
=\sum_{i=0}^{N-1}F_{\mathrm{ref}}(y)^{i}\,F_{\mathrm{ref}}^-(y)^{N-1-i}
\ \le\
N F_{\mathrm{ref}}(y)^{N-1}.
\qquad\text{(21.8)}
```

Each term of the sum is at least the left end divided by $`N`$ and at most the right end divided by $`N`$, which gives the two inequalities. The multiplier depends only on $`F_{\mathrm{ref}}`$ and $`F_{\mathrm{ref}}^-`$, and the reward enters these only through the ranking. Best-of-N therefore sees the order of the rewards but not their size.

### Example 21.2: Rank or score

Keep the three routes and compare best-of-N at $`N=4`$ with the KL-regularized optimal policy at $`\beta=0.2`$. First use the rewards $`(0.8,1,0)`$. Then lower the reward of the first route to $`0.1`$, which leaves the ranking unchanged.

| Method | Reward | First route | Second route | Failure |
|---|---|---:|---:|---:|
| Reference policy | — | $`0.500`$ | $`0.250`$ | $`0.250`$ |
| Best-of-N | $`(0.8,1,0)`$ | $`0.313`$ | $`0.684`$ | $`0.004`$ |
| Best-of-N | $`(0.1,1,0)`$ | $`0.313`$ | $`0.684`$ | $`0.004`$ |
| KL-regularized | $`(0.8,1,0)`$ | $`0.422`$ | $`0.574`$ | $`0.004`$ |
| KL-regularized | $`(0.1,1,0)`$ | $`0.022`$ | $`0.972`$ | $`0.007`$ |

The first route has gone from slightly worse to much worse. Best-of-N does not react at all, while the KL-regularized policy almost stops choosing it. Using only the ranking has an advantage. The reward scale needs no tuning, and by (21.8) no response can become more than $`N`$ times as likely, so a rare response with an absurdly high score cannot take over the policy at once. The price is that all information about the gaps between rewards is lost.

The two are in fact close relatives. If every response has a small probability, $`F_{\mathrm{ref}}^-`$ is almost equal to $`F_{\mathrm{ref}}`$, the two ends of (21.8) meet, and the multiplier is about $`NF_{\mathrm{ref}}^{N-1}=Ne^{(N-1)\log F_{\mathrm{ref}}}`$. Compared with (12.7), this is the optimal policy for the reward $`\log F_{\mathrm{ref}}(y)`$ and the coefficient $`\beta=1/(N-1)`$ [30]. A larger $`N`$ corresponds to a weaker KL penalty.

For a given $`N`$, how far has the policy moved? By (21.8) the multiplier is at most $`N`$, so the KL divergence cannot exceed $`\log N`$. A more careful calculation takes away almost one more.

**Theorem 21.1 (Distance of best-of-N from the reference policy).** Suppose that there are finitely many possible responses, that no two have the same reward, and that $`N\ge1`$. Then

```math
D_{\mathrm{KL}}(\pi_{\mathrm{BoN}}\Vert\pi_{\mathrm{ref}})
\le\log N-\frac{N-1}{N}.
\qquad\text{(21.9)}
```

For $`N\ge2`$ the inequality is strict. As the reference probability of every response tends to zero, the left-hand side tends to the right-hand side.

The idea of the proof is to lay the discrete responses out on the interval $`[0,1]`$. Order them from the lowest reward to the highest, and let $`y`$ occupy the segment from $`F_{\mathrm{ref}}^-(y)`$ to $`F_{\mathrm{ref}}(y)`$, whose length is exactly $`\pi_{\mathrm{ref}}(y)`$. Choosing a point $`u`$ uniformly on $`[0,1]`$ and reading off its segment is the same as drawing a response from $`\pi_{\mathrm{ref}}`$. If we choose $`N`$ points, the segment containing the rightmost one gives the response that is kept. The largest of the $`N`$ points is at most $`u`$ with probability $`u^N`$, so its density is $`w(u)=Nu^{N-1}`$. The multiplier $`\bar w(y)=\pi_{\mathrm{BoN}}(y)/\pi_{\mathrm{ref}}(y)`$ is therefore the average of $`w`$ over the segment of $`y`$. Since $`w\log w`$ is a convex function, Jensen's inequality gives

```math
\bar w(y)\log\bar w(y)\le
\frac1{\pi_{\mathrm{ref}}(y)}
\int_{F_{\mathrm{ref}}^-(y)}^{F_{\mathrm{ref}}(y)}w(u)\log w(u)\,du.
```

Multiply both sides by $`\pi_{\mathrm{ref}}(y)`$ and sum over $`y`$. The left-hand side becomes the KL divergence, and on the right the integrals over the segments join into one over the whole interval:

```math
\begin{aligned}
D_{\mathrm{KL}}(\pi_{\mathrm{BoN}}\Vert\pi_{\mathrm{ref}})
&=\sum_y\pi_{\mathrm{ref}}(y)\,\bar w(y)\log\bar w(y)\\
&\le\int_0^1Nu^{N-1}\log(Nu^{N-1})\,du\\
&=\log N+(N-1)\int_0^1Nu^{N-1}\log u\,du\\
&=\log N-\frac{N-1}{N}.
\end{aligned}
```

The last step uses $`\int_0^1Nu^{N-1}\log u\,du=[u^N\log u]_0^1-\int_0^1u^{N-1}du=-1/N`$. For $`N\ge2`$, $`w`$ is not constant on any segment, so the inequality is strict. When all segments shrink to zero length, $`w`$ is nearly constant on each of them and the gap disappears. If the reward has a continuous distribution, no single response occupies a segment of its own, and equality holds.

In Example 21.2, the KL divergence at $`N=4`$ is about $`0.525`$, and the bound is $`\log4-3/4\approx0.636`$. With only three responses, a larger $`N`$ can do no more than concentrate the policy on the second route, so the KL divergence tends to $`-\log0.25\approx1.386`$ while the bound keeps growing with $`\log N`$. Earlier work often took the right-hand side of (21.9) as the value of the KL divergence. Beirami et al. pointed out that in general it is only an upper bound, and they proved both the formula for the distribution and the bound [31].

**Distilling best-of-N into the model.** Every answer from best-of-N requires $`N`$ generations and $`N`$ evaluations. Can we train the model to write a single response that is as good as the selected one? Then $`\pi_{\mathrm{BoN}}`$ becomes the target distribution of training, and there are two directions to choose from.

The first is to minimize $`D_{\mathrm{KL}}(\pi_{\mathrm{BoN}}\Vert\pi_\theta)`$, that is, to replace $`q`$ in (21.3) by $`\pi_{\mathrm{BoN}}`$: draw $`N`$ responses, keep the best, and apply SFT to it. This does not require $`F_{\mathrm{ref}}`$. The cost is that each training example takes $`N`$ generations, and the others are thrown away.

The second is to minimize $`D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{BoN}})`$, with the student generating the responses. Write $`\pi_{\mathrm{BoN}}`$ inside the logarithm as $`\pi_{\mathrm{ref}}`$ times the multiplier:

```math
D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{BoN}})
=D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
-\mathbb E_{y\sim\pi_\theta}\left[
\log\frac{\pi_{\mathrm{BoN}}(y)}{\pi_{\mathrm{ref}}(y)}\right].
\qquad\text{(21.10)}
```

The right-hand side is the negative of a KL-regularized RL objective whose coefficient is one and whose reward is the logarithm of the multiplier. By (21.8), for responses with small probabilities this reward is about $`\log N+(N-1)\log F_{\mathrm{ref}}(y)`$. Although $`F_{\mathrm{ref}}(y)`$ is unknown, it is easy to estimate: draw a few responses from $`\pi_{\mathrm{ref}}`$ and count the fraction that are no better than $`y`$. If the estimate is zero, replace it by a small lower limit before taking the logarithm.

A large $`N`$ is difficult in both directions. The first wastes too many samples, and the second multiplies the estimation error of $`\log F_{\mathrm{ref}}`$ by $`N-1`$. Fortunately, best-of-N can be done in several rounds. A draw from $`\pi_{\mathrm{BoN}}`$ has a reward no higher than $`R(y)`$ with probability $`F_{\mathrm{ref}}(y)^N`$. If we apply best-of-N again with this policy as the reference, the probability becomes $`F_{\mathrm{ref}}(y)^{N^2}`$, the same as choosing directly from $`N^2`$ responses. Each round can therefore use only $`N=2`$. After distillation the student becomes the new reference. If every round is distilled accurately, $`M`$ rounds are equivalent to choosing one from $`2^M`$ responses.

J-BOND, the practical version of BOND, is trained in this way. It adds the two directions of KL with weights, distills the best-of-two distribution at each step, and lets the reference policy follow the student slowly. On Gemma 7B it was compared with REINFORCE at four values of the KL coefficient, and it obtained a higher reward at the same distance from the reference policy [30]. Distillation saves computation at inference time, but what it teaches is still the preference of the reward model. If the reward model is wrong, its errors are written into the weights as well.

## 21.3 STaR and ReST: Feeding generated data into the next iteration

Once the model has been updated, we can generate, filter, and fit again with the new model. What does this repetition improve? We proceed in four steps: how STaR constructs its data, how ReST splits the cycle in two, how an EM lower bound explains improvement on a single task, and how several tasks should be weighted.

**STaR: Filtering reasoning trajectories.** STaR generates rationales and answers, retains trajectories with correct answers, and fine-tunes on them. For initially incorrect answers, its original procedure also attempts to generate a rationale while conditioning on the known correct answer. This rationalization step uses additional answer information and should be recorded explicitly [1].

**ReST: Separating generation from improvement.** ReST alternates a generation step and an improvement step [10], and $`\mathrm{ReST}^{\mathrm{EM}}`$ develops an expectation-maximization (EM) interpretation of this alternation [2]. We derive a simple conditional-acceptance version to make the normalization visible.

**The EM lower bound: What improves on a single task.** Let $`O=1`$ mean that a response is accepted, with probability $`a(x,y)`$. The quantity we want to raise is the log acceptance rate

```math
\log P_\theta(O=1\mid x)
=\log\sum_y\pi_\theta(y\mid x)a(x,y).
\qquad\text{(21.11)}
```

The sum inside the logarithm is awkward to optimize directly. Introduce a distribution $`q(y\mid x)`$ covering the relevant accepted support; Jensen's inequality gives

```math
\begin{aligned}
\log P_\theta(O=1\mid x)
&=\log\mathbb E_q\left[
\frac{\pi_\theta(y\mid x)a(x,y)}{q(y\mid x)}\right]\\
&\geq\mathbb E_q\left[
\log\pi_\theta(y\mid x)+\log a(x,y)-\log q(y\mid x)\right].
\end{aligned}
\qquad\text{(21.12)}
```

The two factors can now be optimized alternately. The E-step sets $`q`$ to the accepted posterior (21.2) under the old policy; the M-step fixes $`q`$ and maximizes $`\mathbb E_q\log\pi_\theta`$. The first is generation plus filtering, and the second is the supervised update. With binary acceptance, $`q`$ places mass only on accepted responses, so it does not average $`\log0`$; for finitely many accepted outcomes, a full-support softmax also avoids complications from changing support.

Why choose that posterior in the E-step? Denote the right-hand side of (21.12) by $`\mathcal B(\theta,q)`$ and the accepted posterior under the current policy by $`q_\theta`$. For compatible support and $`Z_\theta(x)>0`$,

```math
\log Z_\theta(x)-\mathcal B(\theta,q)
=\mathbb E_q\log\frac{q(y\mid x)}{q_\theta(y\mid x)}
=D_{\mathrm{KL}}(q\Vert q_\theta)\geq0.
```

The gap between the bound and the true objective is therefore a single KL divergence. Taking $`q=q_{\mathrm{old}}`$ makes the bound tight at the old policy. If we raise the bound from that point, the acceptance rate cannot fall.

**Theorem 21.2 (One round of EM does not lower the acceptance rate).** Fix an input $`x`$ and an acceptance function $`a`$, with finitely many possible responses. Suppose that $`Z_{\mathrm{old}}(x)>0`$, and let $`q_{\mathrm{old}}`$ be the accepted posterior of the old policy. If the new parameters $`\theta`$ satisfy $`\mathbb E_{q_{\mathrm{old}}}\log\pi_\theta\ge\mathbb E_{q_{\mathrm{old}}}\log\pi_{\mathrm{old}}`$, then $`Z_\theta(x)\ge Z_{\mathrm{old}}(x)`$.

The proof takes one line. With $`q_{\mathrm{old}}`$ fixed, $`\mathbb E_{q_{\mathrm{old}}}\log\pi_\theta`$ is the only part of $`\mathcal B`$ that depends on the parameters, so

```math
\log Z_\theta(x)\ \geq\ \mathcal B(\theta,q_{\mathrm{old}})
\ \geq\ \mathcal B(\theta_{\mathrm{old}},q_{\mathrm{old}})
=\log Z_{\mathrm{old}}(x).
```

The first inequality is (21.12), the second is the condition of the theorem, and the final equality holds because $`D_{\mathrm{KL}}(q_{\mathrm{old}}\Vert q_{\mathrm{old}})=0`$.

The theorem does not require the M-step to be solved to optimality; a fit no worse than that of the old policy is enough. But it concerns a single input and exact expectations. Real procedures use finite samples, imperfect filters, and parameters shared across tasks, so validation must still check whether an SFT iteration improves overall success.

**Task weighting: How to average several tasks.** For a fixed task distribution $`\mathcal D`$, averaging (21.11) gives an M-step of the form

```math
\max_\theta\ \mathbb E_{x\sim\mathcal D}\left[
\frac1{Z_{\mathrm{old}}(x)}
\mathbb E_{y\sim\pi_{\mathrm{old}}(\cdot\mid x)}
[a(x,y)\log\pi_\theta(y\mid x)]\right].
\qquad\text{(21.13)}
```

The outer objective is $`\mathbb E_x[\log Z_\theta(x)]`$, which differs from average success $`\mathbb E_x[Z_\theta(x)]`$. For a single task with $`Z>0`$, monotonicity of the logarithm makes the two equivalent; with several tasks and shared parameters, one can rise while the other falls. Suppose two equally weighted tasks change their success probabilities from $`(0.9,0.1)`$ to $`(0.5,0.25)`$. Average log success rises from $`\tfrac12\log0.09`$ to $`\tfrac12\log0.125`$, while average success falls from $`0.5`$ to $`0.375`$. These numbers compare the two objectives; they are not the result of an EM update.

Dropping $`1/Z_{\mathrm{old}}(x)`$ and directly pooling accepted examples produces an input marginal proportional to $`\mathcal D(x)Z_{\mathrm{old}}(x)`$. Easy tasks then take a larger share, which is another task weighting. There is also a compromise: pool the examples, but cap the number of responses kept for each problem. $`\mathrm{ReST}^{\mathrm{EM}}`$ does this. It draws 32 responses for each mathematics problem and 64 for each coding problem, and keeps at most 10 correct ones [2, Section 5].

Finally, each round needs a starting model. $`\mathrm{ReST}^{\mathrm{EM}}`$ fine-tunes the base pretrained model in every round to limit task-specific overfitting [2, Section 3]. The following teaching algorithm permits either a fixed base model or continued updates from the preceding round.

### Algorithm 21.1: Generate, filter, and retrain

```text
Input: training tasks D, held-out validation tasks, initial policy π0,
       verifier V, number of iterations M.
For m = 0, ..., M-1:
    Generate K responses for each task using frozen πm.
    Apply V; save responses, task identities, model versions, and acceptance results.
    Construct the training set with explicit task weights.
    Record tasks for which no response was accepted.
    Starting from the specified initialization, fit accepted responses to obtain πm+1.
    Evaluate success, coverage, and diversity on validation tasks.
```

The two initializations produce different optimization paths and should be reported as experimental settings. Validation results may guide the iteration count and other choices. Keep a separate final test set for evaluating the selected procedure after these choices are fixed; Section 23.2.3 explains the distinction.

## 21.4 Distillation: Learning a teacher's behavior

In self-training, the data come from the model itself. If a stronger model is available, it can supply the training signal instead; this is distillation. From coarse to fine, a teacher can provide complete responses or a token distribution at every position.

### 21.4.1 Distilling complete responses

Let $`\pi_T`$ be a teacher and $`\pi_\theta`$ a student, initially using the same response tokenization and ending convention. Sampling complete responses from the teacher and training the student to imitate them gives

```math
\mathcal L_{\mathrm{seqKD}}
=-\mathbb E_x\mathbb E_{y\sim\pi_T(\cdot\mid x)}
\log\pi_\theta(y\mid x).
\qquad\text{(21.14)}
```

At fixed $`x`$, this differs from $`D_{\mathrm{KL}}(\pi_T\Vert\pi_\theta)`$ only by the teacher entropy. Kim and Rush formulate this sequence-level distillation objective; their practical method uses a beam-search approximation to the teacher's mode [9]. Equation (21.14) describes the population objective or sampling version. Selecting a decoded mode is a further approximation with a different generated-data distribution.

Different tokenizers require an explicit common sample space. Let a fixed map $`m`$ decode a teacher token sequence $`y_T`$ and retokenize its text for the student, with a specified ending convention. The distribution to imitate on student sequences is then

```math
q_{T\to S}(y_S\mid x)
=\sum_{y_T:\,m(y_T)=y_S}\pi_T(y_T\mid x).
```

The cross-entropy identity now uses $`D_{\mathrm{KL}}(q_{T\to S}\Vert\pi_\theta)`$. Several teacher token sequences may map to the same student sequence, so their probabilities add. Ordinary text-based distillation can use these retokenized examples without access to teacher logits; it does not directly compare probabilities of token IDs from different vocabularies.

Teacher responses can include reasoning, tool calls, or verified answers. If they are filtered, the student fits the teacher's accepted conditional distribution. A student can therefore learn behavior acquired by an RL-trained teacher while receiving only supervised updates itself. The DeepSeek-R1 distillation experiments are an example [8]. A model that reasons well therefore need not have undergone RL itself.

### 21.4.2 Distilling token distributions

When teacher and student share an action vocabulary and the teacher distribution is available at a prefix $`s`$, a token-level objective is

```math
D_{\mathrm{KL}}(\pi_T(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s))
=\sum_a\pi_T(a\mid s)
\log\frac{\pi_T(a\mid s)}{\pi_\theta(a\mid s)}.
\qquad\text{(21.15)}
```

The teacher supplies information about several possible tokens rather than only one discrete label. Temperature distillation scales the logits before forming these distributions. The teacher and student temperatures and the loss-scaling convention must be stated [6].

Reversing the direction to $`D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T)`$ weights discrepancies under the student's distribution. With limited student capacity or a multimodal teacher, the two directions can yield different solutions. Always identify the two distributions explicitly when using the terms forward and reverse KL.

---

**Optional: When does token matching equal sequence matching?**

Using the autoregressive factorization from Chapter 11,

```math
\begin{aligned}
D_{\mathrm{KL}}(\pi_T(y\mid x)\Vert\pi_\theta(y\mid x))
&=\mathbb E_{y\sim\pi_T}\sum_{t=1}^{T}
\log\frac{\pi_T(a_t\mid s_t)}{\pi_\theta(a_t\mid s_t)}\\
&=\sum_t\mathbb E_{s_t\text{ reached under }\pi_T}
D_{\mathrm{KL}}(\pi_T(\cdot\mid s_t)\Vert\pi_\theta(\cdot\mid s_t)).
\end{aligned}
```

The final expectation uses the teacher's unnormalized probability of reaching a nonterminated prefix at step $`t`$, as in Appendix A. It includes an actually generated EOS and uses a common ending convention. This identity follows directly by conditioning each term on its prefix.

It requires matching support, a sum over positions, and teacher prefixes. Averaging each response by its random length, using student prefixes, or selecting only a teacher's beam-search output defines a different objective, which should be named separately.

---

### 21.4.3 On-policy distillation: Sampling and differentiation

So far, the prefixes came from the teacher. A deployed student instead encounters its own prefixes, and after a mistake it may reach states that the teacher's data never cover. GKD lets a student generate responses and queries the teacher at those prefixes [7].

When the student generates all of the data, the loss can be written as

```math
\widehat{\mathcal L}_{\mathrm{GKD}}
=\frac1B\sum_{i=1}^{B}\frac1{T_i}\sum_{t=1}^{T_i}
D\bigl(\pi_T(\cdot\mid s_{i,t}),\pi_\theta(\cdot\mid s_{i,t})\bigr).
\qquad\text{(21.16)}
```

Here $`B`$ is the number of student-generated responses, $`T_i`$ their valid lengths, and $`s_{i,t}`$ their prefixes. This convention gives equal weight to responses and averages positions within each response. General GKD also allows a mixture of student-generated sequences and fixed teacher-generated or ground-truth sequences; (21.16) corresponds to a student-data fraction of one.

During an update, the sampled prefixes are treated as fixed data and the local divergence is differentiated. This differentiation convention also applies to the mixture. “On-policy” thus describes where the prefixes came from; the update contains no REINFORCE term for their generation probability. The GKD paper explicitly distinguishes its update from backpropagating through the sampling process [7, Section 3.1].

If the objective is instead written as $`\mathbb E_{s\sim d_{\pi_\theta}}[D_s(\theta)]`$ and its complete derivative is desired, the parameter dependence of $`d_{\pi_\theta}`$ must also be handled. This is the same kind of question as Chapter 20's distinction between behavior and target distributions.

### 21.4.4 Consolidating RL-trained specialists with on-policy distillation

Suppose one specialist solves navigation tasks and another uses a query tool well. We want one student that can do both. Sampling only successful teacher responses supplies demonstrations, but gives little supervision at prefixes produced by the student's own mistakes. On-policy distillation (OPD) fills this gap: it lets the student act and asks the relevant teacher how it would distribute probability at those same prefixes.

Once the teacher has supplied its probabilities, how should the student be updated? We can compute a KL divergence over the whole vocabulary, as in Section 21.4.3. We can also look only at the token that the student actually wrote and compare the probabilities that the two models give it. The two turn out to have the same expected update. Fix a prefix $`s`$, a frozen teacher distribution $`q(a\mid s)`$, and a student $`p_\theta(a\mid s)`$ with compatible vocabulary and support. The local reverse-KL loss and its gradient are

```math
\begin{aligned}
\ell_s(\theta)&=\sum_a p_\theta(a\mid s)
\log\frac{p_\theta(a\mid s)}{q(a\mid s)},\\
\nabla_\theta\ell_s
&=\mathbb E_{a\sim p_\theta}
\left[\log\frac{p_\theta(a\mid s)}{q(a\mid s)}
\nabla_\theta\log p_\theta(a\mid s)\right].
\end{aligned}
\qquad\text{(21.17)}
```

The derivative initially contains an additional $`1`$ in the coefficient. It cancels because $`\sum_a\nabla_\theta p_\theta(a\mid s)=0`$. Therefore, at the sampling snapshot, ascending with detached coefficient

```math
a_{\mathrm{KD}}(s,a)=
\mathrm{sg}\!\left[
\log q(a\mid s)-\log p_{\mathrm{old}}(a\mid s)\right]
\qquad\text{(21.18)}
```

has the negative expected local-KL gradient. This result applies to a fixed prefix, on-policy sampling, and no clipping. As in Section 21.4.3, it does not differentiate the student's state-visitation distribution, and the token-local coefficient differs from the reward-to-go gradient of a full sequence objective.

The expectations agree, but the costs differ. The full-vocabulary KL accounts for every candidate token, so it has no noise from sampling the token, but the teacher must supply probabilities for the whole vocabulary at every position, which is a large amount of data. The log ratio uses only the sampled token. One number per position is enough, and it fits directly into an existing RL program with (21.18) in place of the advantage. The price is a gradient with a larger variance. Published models have chosen differently. DeepSeek-V4 uses the full-vocabulary reverse KL, precisely because the log ratio has a high variance and often makes training unstable. Kimi K3 and MiniMax M4 use the log ratio of the sampled token and clip it [11–13]. All three use the method to combine specialists into one general model, and the student need not be smaller than its teachers.

### Example 21.3: Learning at a student's mistaken prefix

After an unnecessary query, let the student assign $`(0.5,0.5)`$ to “move toward the goal” and “query again,” while a teacher assigns $`(0.8,0.2)`$. The two coefficients are $`\log(1.6)\approx0.4700`$ and $`\log(0.4)\approx-0.9163`$. Let $`\alpha`$ be the student's binary logit. At $`p=1/2`$ the score functions of the two actions are $`1/2`$ and $`-1/2`$, so the expected ascent update is

```math
\mathbb E[a_{\mathrm{KD}}\nabla_\alpha\log p_\alpha]
=\frac14\log4\approx0.3466.
\qquad\text{(21.19)}
```

The student learns to stop repeating the query even though this prefix need not occur in the teacher's own demonstrations. If the teacher is unreliable at that prefix, the same mechanism transfers its error.

With several specialists, which one should be asked? Let $`d`$ denote a task domain and $`e`$ an optional effort level (Section 16.8). Select a teacher $`q_{d,e}`$ using the declared task mixture. At fixed prefixes, the objective is

```math
\mathcal L_{\mathrm{local}}(\theta)
=\mathbb E_{(d,e,x),\,s\sim d_{\pi_{\mathrm{old}}}}
\left[D_{\mathrm{KL}}\!\left(
\pi_\theta(\cdot\mid s,e)\Vert q_{d,e}(\cdot\mid s)
\right)\right].
\qquad\text{(21.20)}
```

Here $`d_{\pi_{\mathrm{old}}}`$ is a frozen prefix distribution with an explicitly chosen weighting over positions. Routing teachers by domain avoids requiring a coding specialist to supervise an unrelated task.

What does the student learn if we instead consult several teachers at the *same* prefix and average their reverse KLs? Consider two actions and two teachers with probabilities $`(0.9,0.1)`$ and $`(0.5,0.5)`$. For each action, multiply the two probabilities and take the square root. This gives $`(\sqrt{0.45},\sqrt{0.05})`$, which normalizes to exactly $`(0.75,0.25)`$. The following lemma shows that this is the optimal student. It differs from the arithmetic mean $`(0.7,0.3)`$.

**Lemma 21.1 (Reverse KL to several teachers).** Suppose that the action set is finite, that the teachers $`q_1,\ldots,q_M`$ give every action a positive probability, and that the weights $`\lambda_m\ge0`$ sum to one. Then for any distribution $`p`$,

```math
\sum_{m=1}^{M}\lambda_mD_{\mathrm{KL}}(p\Vert q_m)
=D_{\mathrm{KL}}(p\Vert\tilde q)-\log Z_{\mathrm g},
\qquad\text{(21.21)}
```

where

```math
\tilde q(a)=\frac1{Z_{\mathrm g}}\prod_{m=1}^{M}q_m(a)^{\lambda_m},
\qquad
Z_{\mathrm g}=\sum_a\prod_{m=1}^{M}q_m(a)^{\lambda_m}.
```

Hence $`p=\tilde q`$ is the unique minimizer, and the smallest loss is $`-\log Z_{\mathrm g}\ge0`$, which is zero only when all teachers with positive weight are identical. For equally weighted teachers, take $`\lambda_m=1/M`$.

To prove the lemma, note that for each action $`a`$,

```math
\sum_m\lambda_m\log\frac{p(a)}{q_m(a)}
=\log p(a)-\log\prod_mq_m(a)^{\lambda_m}
=\log\frac{p(a)}{\tilde q(a)}-\log Z_{\mathrm g}.
```

Taking the expectation under $`p`$ gives (21.21). On the right-hand side only $`D_{\mathrm{KL}}(p\Vert\tilde q)`$ involves the student; it is nonnegative and vanishes only at $`p=\tilde q`$. By the weighted arithmetic–geometric mean inequality, $`\prod_mq_m(a)^{\lambda_m}\le\sum_m\lambda_mq_m(a)`$. Summing over $`a`$ gives $`Z_{\mathrm g}\le1`$, with equality only when the teachers with positive weight agree everywhere.

The term $`-\log Z_{\mathrm g}`$ measures the disagreement among the teachers, and no amount of training the student reduces it. The geometric mean has another property: if a single teacher with positive weight makes an action very unlikely, the product is small and the student rarely chooses that action. The arithmetic mean keeps any action that at least one teacher favors; to match it, use forward KL, as in Section 21.4.5. Both operations combine output distributions, which is different from averaging model weights.

Putting these steps together gives Algorithm 21.2.

### Algorithm 21.2: Consolidating specialists by on-policy distillation

```text
Input: student πθ, frozen teachers q_{d,e} for each domain/effort level,
       domain mixture of tasks, number of tasks B per round.
Repeat:
    Freeze the current student snapshot πold.
    Sample B tasks from the domain mixture; assign a teacher q_{d,e} to each.
    Let πold generate actions and receive actual environment observations.
    Query the assigned teacher at the same observable prefixes.
    Compute the full-vocabulary local KL by (21.17), or the sampled-token
    coefficient by (21.18).
    If using clipping, stale-data correction, or token averaging, state those choices.
    Update the student πθ on trainable action tokens only.
At the end, evaluate each domain, effort budget, and the consolidated model separately.
```

Several choices in the algorithm affect the result. The first is clipping. Equation (21.18) is not clipped. In practice the coefficient is often restricted to a range so that extreme values at a few tokens do not dominate the update, and this changes the gradient; see Exercise 21.4. The second is the age of the data. If a response was written by the student of several steps ago, local importance weights can correct the probability of the current token but not the change in the distribution of prefixes, for the same reason as in Section 20.5. The third is the teacher's competence. In a long trajectory, the student may reach states that the teacher does not handle well either. Guidance there is unreliable, so every domain must still be evaluated after consolidation.

Teacher scoring also costs computation. If only the teacher's text is available, without its probabilities, this method cannot be used, and we must return to the distillation of complete responses in Section 21.4.1.

### 21.4.5 Teaching oneself: On-policy self-distillation

The teachers above were separately trained specialists. What if no stronger teacher is available? During training we often know something that will be missing at deployment: a reference solution, a program's error message, or the position of a blocked cell. Put such information $`z`$ into the context, and the same model usually answers better. **On-policy self-distillation** (OPSD) lets the model that has seen $`z`$ teach the model that has not [16].

The student is still $`p_\theta(a\mid s)`$, which sees only the problem and the prefix written so far. The teacher is the same model with $`z`$ added to its context, written $`q(a\mid s,z)`$, and its gradient is stopped during the update. The student generates the response. The teacher generates nothing; it only assigns probabilities again at each prefix that the student wrote. Following (21.18), the coefficient of a sampled token is

```math
a_{\mathrm{SD}}(s,a;z)=\mathrm{sg}\left[
\log q(a\mid s,z)-\log p_{\mathrm{old}}(a\mid s)\right].
\qquad\text{(21.22)}
```

What does this coefficient measure? If the model's conditional probabilities are mutually consistent, meaning that they all come from one joint distribution, Bayes' rule gives

```math
\log\frac{q(a\mid s,z)}{p_{\mathrm{old}}(a\mid s)}
=\log\frac{P(z\mid s,a)}{P(z\mid s)}.
\qquad\text{(21.23)}
```

The right-hand side asks whether writing $`a`$ makes $`z`$ more likely or less likely than before. If $`z`$ is a reference solution, tokens that agree with it receive positive coefficients and tokens that depart from it receive negative ones. A single score shared by the whole response cannot tell which step deserves the credit; here every token has its own feedback. The conditional probabilities of a real model need not be consistent, so this interpretation is only approximate; in Example 21.4 it fails.

What does the student finally learn? It cannot see $`z`$, and one $`s`$ may go with different values of $`z`$. Average the teacher over $`z`$ and write $`\bar q(a\mid s)=\mathbb E_{z\mid s}[q(a\mid s,z)]`$. For a forward-KL loss, split $`\log(q/p_\theta)`$ into $`\log(q/\bar q)+\log(\bar q/p_\theta)`$ and take the expectation over $`z`$:

```math
\mathbb E_{z\mid s}D_{\mathrm{KL}}\bigl(q(\cdot\mid s,z)\Vert p_\theta\bigr)
=D_{\mathrm{KL}}\bigl(\bar q\Vert p_\theta\bigr)
+\mathbb E_{z\mid s}D_{\mathrm{KL}}\bigl(q(\cdot\mid s,z)\Vert\bar q\bigr).
\qquad\text{(21.24)}
```

The second term does not involve the student. With actions drawn from the teacher, it is the mutual information between the action and $`z`$ given $`s`$, and as long as the teacher is fixed, no amount of training the student reduces it. The best the student can do is make the first term zero, which means $`p_\theta=\bar q`$.

With reverse KL, treat each value of $`z`$ as a separate teacher weighted by its probability. By Lemma 21.1, the student moves toward the normalized geometric mean of these teachers.

Under either KL, the student learns a policy averaged over $`z`$. If $`z`$ can be inferred from $`s`$, the mutual information is zero and the student can in principle match the teacher. If $`z`$ contains information absent from $`s`$, the averaged policy may be a poor one, as the next example shows.

### Example 21.4: The teacher need not query, but the student must

Return to the hidden obstacle of Chapter 19. One of the two middle cells is blocked, each with probability one half, and the student does not know which. It may go right first or down first and succeed half of the time, or it may query at a cost of 0.1 and then take the open route. Suppose that it always chooses correctly after a query, so querying has expected return $`0.9`$.

During training, tell the teacher which cell is blocked. The teacher naturally takes the open route directly; let its probabilities for the open route, the other route, and the query be $`(0.9,0.05,0.05)`$. The student starts from $`(0.2,0.2,0.6)`$ over right first, down first, and query. By (21.24), forward KL takes the arithmetic mean of the teacher probabilities over the two positions of the obstacle; by Lemma 21.1, reverse KL takes their normalized geometric mean. The results are as follows:

| Policy | Right first | Down first | Query | Expected return |
|---|---:|---:|---:|---:|
| Before self-distillation | $`0.200`$ | $`0.200`$ | $`0.600`$ | $`0.740`$ |
| Optimal student under forward KL | $`0.475`$ | $`0.475`$ | $`0.050`$ | $`0.520`$ |
| Optimal student under reverse KL | $`0.447`$ | $`0.447`$ | $`0.105`$ | $`0.542`$ |

The teacher's own expected return is $`0.9+0.05\times0.9=0.945`$, yet a student that copies it sees its return fall from $`0.74`$ to $`0.52`$. The teacher rarely queries because it already knows the answer. The student copies the absence of a query without knowing the answer. The coefficient of the query action is $`\log(0.05/0.6)\approx-2.48`$, negative wherever the obstacle is. Equation (21.23) indeed fails here: under that formula the ratio would average to one over the two positions of the obstacle, so it could not be below one for both.

---

**Optional: How does the student change when the probabilities are consistent?**

Suppose that the teacher does satisfy (21.23), and that $`z`$ in training follows the same joint distribution. What happens then? The two directions of KL give different answers.

Under forward KL the student learns nothing. By the law of total probability, $`\bar q=\sum_zP(z\mid s)\,q(a\mid s,z)`$ equals $`p_{\mathrm{old}}`$, so the loss starts at its optimum. In other words, forward KL can change the student only if the teacher, averaged over $`z`$, differs from it.

Under reverse KL the student still changes. Averaging the right-hand side of (21.23) over $`z`$ gives $`-D_{\mathrm{KL}}(P(z\mid s)\Vert P(z\mid s,a))\le0`$, so the more closely a token is tied to $`z`$, the lower its average coefficient. The student writes fewer tokens that reveal $`z`$ and more that are unrelated to it.

---

How can $`z`$ be used without leading the student astray? One option is to let the reward decide the direction and let $`z`$ adjust only the strength. With $`A`$ the group-relative advantage computed from rewards, RLSD sets the coefficient of each token to [18]

```math
\widetilde A_t=A\left[1-\omega+\omega\,\mathrm{clip}\left(
\left(\frac{q(a_t\mid s_t,z)}{p_{\mathrm{old}}(a_t\mid s_t)}\right)^{\mathrm{sgn}(A)},
1-\epsilon_w,\,1+\epsilon_w\right)\right],
\qquad\text{(21.25)}
```

where $`0\le\omega\le1`$ and $`0\lt\epsilon_w\lt1`$. The bracket is always positive, so $`\widetilde A_t`$ has the same sign as $`A`$. Every token of a successful response is reinforced, those that agree with $`z`$ more and those that do not less. Every token of a failed response is suppressed, those that agree with $`z`$ more lightly. In Example 21.4, take $`\omega=0.5`$ and $`\epsilon_w=0.2`$, and consider a response that queries and then succeeds, with $`A=1`$. The ratio $`0.05/0.6`$ for the query is clipped to $`0.8`$ and the coefficient is $`0.9`$, so the query is still encouraged.

The published methods differ in three places. The first is the choice of $`z`$. Zhao et al., who introduced OPSD, used a reference solution [16]. SDPO uses feedback from the environment, such as an error message, or another response in the group that succeeded [17].

The second is the divergence. SDPO defines its loss as a reverse KL, whose gradient is exactly the update with coefficient (21.22), and uses it in the coding experiments. Where only right-or-wrong scores and no written feedback are available, it switches to a Jensen–Shannon divergence: average the distributions of the teacher and the student, compute the KL divergence from each to this average, and take the mean of the two [17]. OPSD's main experiments also use a Jensen–Shannon divergence, computed over the full vocabulary [16].

The third is the teacher's parameters. SDPO's teacher is a moving average of the student's parameters, so it follows the student slowly [17]. OPSD keeps the teacher fixed at the initial model [16].

How well these methods work depends first of all on the model's ability. The OPSD authors compared several Qwen3 models on mathematics. At 4B and 8B the scores were close to GRPO's; at 1.7B they were slightly below. In one comparison at 4B, OPSD reached a similar score with one-eighth to one-twelfth as many generated tokens as GRPO [16]. With Qwen3-8B on LiveCodeBench v6, SDPO reached 48.8% against 41.2% for GRPO, but with Qwen2.5-1.5B it fell behind GRPO [17]. A model must be able to make use of $`z`$ before it can teach itself.

The kind of degradation in Example 21.4 has also appeared in training. Yang et al. used Qwen3-VL-8B for multimodal reasoning and found that a self-distilled model refers more and more often to a “reference solution” that it cannot see. Validation accuracy peaked within the first 10–20 steps and then declined. They split the loss into the same two parts as (21.24) and pointed out that the gradient of a single sample also carries noise that varies with $`z`$ and disappears only when the mutual information is zero. Their method, RLSD, starts $`\omega`$ at 0.5 and lowers it to zero over the first 50 steps. Averaged over five multimodal benchmarks, OPSD scored 52.49, GRPO 53.86, and RLSD 56.18 [18].

## 21.5 Conventional pretraining and the boundary of RL-derived text objectives

Every post-training operation starts from a pretrained model. Conventional pretraining supplies the initial distribution from which later rollouts are drawn. Its next-token likelihood objective was derived in Section 11.4. SFT changes the examples and the scored positions; filtered SFT changes their distribution according to (21.2). None of these changes introduces a score-function reward update.

Pretraining matters in two ways. Even an excellent verifier cannot reinforce a useful behavior that the initial policy never samples. Conversely, preserving useful language behavior may require an auxiliary likelihood loss during post-training. InstructGPT's PPO-ptx experiments provide a concrete example of mixing pretraining gradients with RL updates [14, Section 3.4].

For a textbook mixture with fixed data and a parameter-independent reward, use the nonnegative likelihood weight $`\alpha_{\mathrm{ptx}}`$ from (13.20):

```math
\mathcal J_{\mathrm{mix}}(\theta)
=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]
-\beta\,\mathbb E_x D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
+\alpha_{\mathrm{ptx}}\,\mathbb E_{(u,v)\sim\mathcal D_{\mathrm{text}}}
\log\pi_\theta(v\mid u).
\qquad\text{(21.26)}
```

The first term uses model-generated actions; the last uses data-provided targets. Their gradients add, but their sampling distributions and purposes remain distinct. The coefficient, data mixture, and reference are choices, rather than consequences of the phrase “RL fine-tuning.”

RPT, Quiet-STaR, and RLP take another route: they construct rewards directly from prediction of ordinary text [3–5]. [Appendix E](../appendices/rl-pretraining-research.md) explains how they define actions and rewards and where their gradients flow. When reading such experiments, look first at the starting point: improving continued training of an existing model and replacing next-token pretraining from random initialization are two different conclusions.

## 21.6 Complete training pipelines

The preceding sections treated filtering, distillation, and pretraining separately. Actual training joins them together. This section first uses DeepSeek-R1 to trace how the stages of a complete pipeline depend on one another. It then asks how to judge the contribution of a single stage, and finally how to arrange the order when there are several domains.

### 21.6.1 The five stages of DeepSeek-R1

Why alternate supervised and reinforcement updates if both can improve answers? We first track which model supplies the data at each step and which checkpoint receives the update. The following table organizes these dependencies as reported for DeepSeek-R1 [8, Section 3 and Appendix B.3].

| Stage | Starting point and data source | Update and feedback | Link to the mathematical development |
|---|---|---|---|
| Cold start | DeepSeek-V3-Base and curated long-reasoning demonstrations | Supervised token likelihood | 11.4: data targets and action masks |
| Reasoning RL | Cold-start checkpoint and sampled responses to verifiable tasks | GRPO with rule-based checks of correctness and format, plus a language-consistency reward that reduces language mixing in the reasoning | 15–18: relative rewards, sampling, verifiers, and exploration |
| Rejection sampling and SFT | Useful reasoning outputs from the RL checkpoint, combined with non-reasoning data | Curate demonstrations, then train the base model on the combined data | 21.2: acceptance changes response and task distributions |
| Final RL | The resulting SFT checkpoint and a broader task mixture | Verifiable feedback for reasoning; learned feedback for general helpfulness and safety | 12, 15, 17: different rewards can share a policy-update interface |
| Distilled smaller models | The same curated reasoning/non-reasoning SFT mixture and the designated Qwen/Llama starting checkpoints | Supervised fine-tuning in the reported distillation experiments | 21.4.1: the teacher underwent RL; the student receives only supervised updates |

The third row deserves the most attention: the RL checkpoint supplies the data, while the base model receives the next supervised update. Continuing to optimize the RL checkpoint and retraining a base checkpoint on its selected outputs are different procedures.

The distilled students in the last row reuse the curated approximately 800k-example mixture: its reasoning portion comes from the first-stage RL checkpoint, while its non-reasoning portion includes generated and reused DeepSeek-V3 SFT data. Their starting checkpoints are not uniformly base models: the 70B student starts from Llama-3.3-70B-Instruct [8, Appendices B.3.3 and B.4.3].

### A grid calculation of the phase transition

Let us follow these stages in the grid example. Suppose a reasoning specialist generates the three routes with probabilities $`(0.5,0.25,0.25)`$ and binary correctness $`(1,1,0)`$. Rejection sampling yields $`(2/3,1/3,0)`$, as in Example 21.1. A different checkpoint trained on these outputs can acquire that preference between observed routes without executing a reward-gradient update.

If the final RL stage gives successful routes scores $`(1,0.8)`$ because the second has an extra cost, the on-policy gradient with respect to the two softmax logits at probabilities $`(2/3,1/3)`$ is

```math
g=\left(\frac23\left(1-\frac{14}{15}\right),
\frac13\left(\frac45-\frac{14}{15}\right)\right)
=\left(\frac{2}{45},-\frac{2}{45}\right).
\qquad\text{(21.27)}
```

This calculation uses a two-route policy after ideal filtering and ignores KL to isolate the reward effect. Success-only imitation preserves the sampled $`2:1`$ ratio; subsequent cost-sensitive RL can change it. This is one reason to alternate the two kinds of update.

### 21.6.2 What would establish a stage's contribution?

A model report establishes which stages its authors used. Identifying how much each stage contributed also requires a controlled comparison: fix the initial checkpoint, task pool, generation budget, verifier, and final evaluation, and then compare filtered SFT, direct RL, and their combination. Two things can easily make the comparison unfair. RL problems are often selected by the model's own pass rate, so that their difficulty is suitable. If they are selected again for each starting model, initialization and data change together, and we cannot tell which of them made the difference. If a stronger teacher supplies new demonstrations, the cost of generating them also belongs to the budget.

### 21.6.3 In what order should several domains be trained?

DeepSeek-R1 trained reasoning first and a broader set of tasks afterward. Models now have to learn mathematics, code, tool use, and everyday conversation together, so deciding what to train first has become part of designing the pipeline. There are three common arrangements. We can run RL on one domain after another. We can mix problems from all domains in the same batch. Or we can train one specialist per domain and distill them into a single model. How do these differ as optimization procedures?

Let $`J_d(\theta)`$ be the objective of domain $`d`$ and $`g_d`$ its gradient. If the parameters take a small step along a direction $`v`$, the objective of domain A changes by

```math
J_A(\theta+\eta v)-J_A(\theta)=\eta\,g_A^\top v+O(\eta^2).
\qquad\text{(21.28)}
```

When sequential training reaches domain B, $`v=g_B`$, and the change in A depends on $`g_A^\top g_B`$. If it is positive, learning B also helps A. If it is negative, learning B makes the model forget A, and since the batch no longer contains samples from A, nothing pulls the model back. Mixed training uses $`v=\lambda_Ag_A+\lambda_Bg_B`$, so the change in A becomes $`\eta(\lambda_A\Vert g_A\Vert^2+\lambda_Bg_A^\top g_B)`$. The additional term is nonnegative, and A can still improve if the conflict is not too strong. With separate training followed by distillation, the specialists do not interfere with one another. The conflict is postponed to the merge, where the task distribution and the teacher distributions in (21.20) settle it.

### Example 21.5: Three arrangements, three endpoints

Consider the most severe conflict in the grid world. On the maps of domain A only right first works, and success earns $`1`$. On the maps of domain B only down first works, and success earns $`0.5`$. The input does not say which domain it comes from, so the model must use one probability $`p=\sigma(\alpha)`$ of going right first, starting from $`1/2`$. Then $`J_A=p`$ and $`J_B=(1-p)/2`$. Their gradients with respect to $`\alpha`$ are $`p(1-p)`$ and $`-p(1-p)/2`$, which point in opposite directions. In sequential training, let the first stage run for finitely many steps and the last stage for sufficiently long. The following table lists the limit of $`p`$. The distillation row assumes two equally weighted specialists with probabilities $`(0.95,0.05)`$ and $`(0.05,0.95)`$.

| Arrangement | Limit of $`p`$ | $`(J_A,J_B)`$ |
|---|---:|---:|
| A, then B | $`0`$ | $`(0,0.5)`$ |
| B, then A | $`1`$ | $`(1,0)`$ |
| Equal mixture | $`1`$ | $`(1,0)`$ |
| Separate training, then distillation | $`0.5`$ | $`(0.5,0.25)`$ |

The last domain decides where sequential training ends. The mixed objective is $`p/2+(1-p)/4`$, which increases with $`p`$, so everything goes to A, the domain with the larger reward scale. By Lemma 21.1, distillation stops midway between the two teachers; it sees the teachers' probabilities and is unaffected by the reward scales used to train them. If the input named the domain, the model could answer each case separately and the conflict would disappear. Real tasks lie in between: prompts usually reveal the domain, but the parameters are shared.

The trade-offs can be summarized as follows.

| Arrangement | What is optimized | Advantage | Cost |
|---|---|---|---|
| One domain after another | $`J_1,J_2,\ldots`$ in turn, each stage starting where the previous one ended | Each stage can choose its own reward, hyperparameters, and response length; a fast verifier need not wait for a slow one | Later domains may erase earlier ones, and the result depends on the order |
| Mixed training | $`\sum_d\lambda_dJ_d`$ at every step | Every update takes all domains into account | Reward scales and sampling proportions must be balanced; with more domains, each has fewer samples per batch |
| Separate training, then distillation | Each $`J_d`$ separately to obtain the teachers, then (21.20) is minimized | Specialists can be trained in parallel without interference; every token receives feedback during the merge | Several specialists must be trained and stored; guidance is unreliable where the student reaches prefixes unfamiliar to the teacher |

All three arrangements have published examples.

**One domain after another.** After SFT, Nemotron-Cascade runs five stages of RL, on human preferences, instruction following, mathematics, code, and software engineering. In the last stage its unified 8B model gained 5.6 percentage points on the software-engineering benchmark SWE-bench Verified, reaching 37.2%, while the coding benchmark LiveCodeBench v5 moved from 75.3% to 74.3%. The authors attribute such small changes in other domains largely to checkpoint and evaluation variance [19, Section 4.7.3]. Why was there no clear forgetting? Their explanation is that the model generates its own data in RL, so old behaviors that still earn reward continue to be sampled. Forgetting may still occur, however, if the rewards of the old and new domains conflict directly and their prompts are similar [19, Section 4.1.1], which is the situation in Example 21.5.

**Mixed training.** The authors of MiniMax-M2 argue that in sequential training later domains erode earlier ones, and they chose mixed training. It proceeds in several stages, and every stage contains reasoning, coding, agent, and general data together. Early stages emphasize reasoning and general data, and later stages gradually add more agent and coding data [20, Section 6.1.6].

**Separate training, then distillation.** This is the method of Section 21.4.4. DeepSeek-V4 uses it to replace the mixed-RL stage of its predecessor, and Kimi K3 and MiniMax M4 also train specialists first and then consolidate them into one general model [11–13].

The arrangements can also be combined. The flagship Qwen3 models go through a long chain-of-thought cold start, reasoning RL, thinking-mode fusion (Section 16.8.3), and general RL. The smaller models skip these four stages; they first imitate responses written by a teacher and then undergo on-policy distillation [15, Section 4]. GLM-5 runs reasoning, agentic, and general RL in turn and ends with an on-policy cross-stage distillation, in which the final checkpoints of the earlier SFT and RL stages act as teachers and help the model recover abilities lost along the way [21, Section 3.5].

Nemotron 3 Ultra first runs RL in a mixture of environments and then distills from more than ten domain specialists, with student sampling, teacher scoring, and parameter updates running asynchronously. After the first merge, it trains another set of teachers starting from the new student and distills once more [22, Section 3.3].

Post-training is thus a set of composable operations. Stating the data source, feedback, and update objective of each step is enough to understand a particular pipeline; the order can be arranged to suit the model and its tasks.

## 21.7 Connecting training computation and inference computation

Best-of-N, tree search, and repeated verification can improve the selected answer without changing model weights; Chapter 17 develops these methods. To affect future single-sample behavior, their results must enter training. Successful search outputs can become demonstrations, comparisons can produce preference pairs, or rewards can train the generating policy. The best-of-N distillation in Section 21.2.3 is one example.

A common cycle is

```math
\text{generation and search}
\longrightarrow\text{verification or comparison}
\longrightarrow\text{training-signal construction}
\longrightarrow\text{model update}
\longrightarrow\text{evaluation}.
\qquad\text{(21.29)}
```

Each step can discard useful information. Keeping only a best answer loses failure patterns. A binary success label loses cost information. Teacher data can transfer teacher blind spots. Using one verifier for both selection and evaluation can conceal verifier overfitting.

### Algorithm 21.3: An explicit training cycle

```text
Input: base model, training tasks, separate validation and final test sets,
       budget per round.
1. Use demonstrations to teach required formats; record the actual SFT data.
2. Sample or search; retain responses, behavior policies, costs, and verification results.
3. Choose the update according to the objective:
   a. Imitate successful answers: filtered SFT.
   b. Learn comparisons: a direct preference loss.
   c. Optimize generation success: a policy gradient with explicit sampling conventions.
   d. Transfer teacher distributions: a distillation loss.
4. On validation tasks, compare single-sample quality, search-assisted quality,
   and costs at matched budgets.
5. Use validation results to choose the next training distribution and update rule.
6. After selecting and freezing the model and inference protocol, evaluate on
   the final test set.
```

This cycle describes how to organize the experiments. Actual projects also involve data cleaning, optimizers, parallel systems, and architecture choices that require separate study.

## 21.8 What does RL change in the model?

Each round of Algorithm 21.3 compares the scores before and after training. Suppose that the score rises. What has changed in the model? Problems that it used to solve occasionally may now be solved reliably. Problems that it could not solve may now be within reach. Or neither may be true, and the gain may have nothing to do with the reward. All three look like successful training, but they call for different next steps. This section first separates the first two cases, then compares how RL and SFT affect old abilities, and finally turns to the third case.

### 21.8.1 Sharpening or discovery?

We begin with two terms. If the model could already write the correct solution to a problem, though not often, and RL makes it appear more often, we call this **sharpening**. If the probability of writing it was almost zero and the model writes it frequently after RL, we call this **discovery**. Pass@1 rises in both cases, so pass@1 alone cannot tell them apart. We also need pass@k: let the original model try several times and see whether it could solve the problem all along.

For a single problem, (23.1) shows that pass@k increases with the success probability, so if pass@1 rises, pass@k cannot fall. An evaluation, however, reports averages over many problems. If average pass@1 rises while average pass@k falls, the success probability of some problems must have dropped. How can training that only rewards success make the model worse at some problems?

### Example 21.6: Pass@1 rises and pass@8 falls

Return to the grid with a hidden obstacle, this time without a query tool. Suppose that only right first works on three quarters of the maps and only down first works on the remaining quarter. The model cannot see which kind of map it faces, so it uses one probability $`p=\sigma(\alpha)`$ of going right first. Average pass@k is

```math
P_k(p)=\frac34\left[1-(1-p)^k\right]+\frac14\left[1-p^k\right].
\qquad\text{(21.30)}
```

For $`k=1`$, $`P_1=1/4+p/2`$, whose gradient with respect to $`\alpha`$ is $`p(1-p)/2`$ and is always positive. RL raises exactly $`P_1`$, so it keeps pushing $`p`$ upward. Suppose that $`p`$ moves from $`0.6`$ to $`0.99`$:

| Policy | Probability of right first | pass@1 | pass@8 |
|---|---:|---:|---:|
| Before training | $`0.60`$ | $`0.550`$ | $`0.995`$ |
| After training | $`0.99`$ | $`0.745`$ | $`0.769`$ |

Before training, eight attempts almost always hit the right route. After training, the model goes wrong nearly every time on the remaining quarter of the maps, and extra attempts help little.

Which $`p`$ is best for pass@k? For $`k\ge2`$, differentiate and set the derivative to zero:

```math
P_k'(p)=\frac k4\left[3(1-p)^{k-1}-p^{k-1}\right],
\qquad
p_k^*=\frac{3^{1/(k-1)}}{1+3^{1/(k-1)}}.
\qquad\text{(21.31)}
```

This gives $`p_2^*=0.75`$ and $`p_8^*\approx0.539`$, and $`p_k^*`$ approaches $`1/2`$ as $`k`$ grows. With a single attempt, we should bet everything on the majority. With several attempts, it pays to keep both routes. RL optimizes the success rate of one attempt, so once $`p`$ exceeds $`p_8^*`$, any further increase trades pass@8 for pass@1. This is the other side of the entropy decline in Section 18.3. See Figure 21.2.

![Figure 21.2: Pass@1, pass@2, and pass@8 as the policy changes](../../examples/figures/pass-at-k-en.svg)

**Figure 21.2** Average pass@k against the probability $`p`$ of going right first; dots mark the maxima. From $`p=0.6`$ before training to $`p=0.99`$ after it, pass@1 keeps rising while pass@8 keeps falling.

Here the model knew both routes from the start. What happens when the correct solution begins with a very small probability? Consider a problem that earns $`1`$ for a correct response and $`0`$ otherwise. Let the success probability $`p=\sigma(\alpha)`$ start at $`p_0`$ and follow the expected gradient continuously, so that $`d\alpha/dt=p(1-p)`$. Since $`1/[p(1-p)]=2+e^\alpha+e^{-\alpha}`$, the time needed for the success rate to reach $`1/2`$ is

```math
\int_{\alpha_0}^{0}\frac{d\alpha}{p(1-p)}
=\int_{\alpha_0}^{0}(2+e^\alpha+e^{-\alpha})\,d\alpha
=2\log\frac{1-p_0}{p_0}+\frac{1-p_0}{p_0}-\frac{p_0}{1-p_0}.
\qquad\text{(21.32)}
```

where $`\alpha_0=\log[p_0/(1-p_0)]`$. For $`p_0`$ equal to $`0.1`$, $`0.01`$, and $`0.001`$, this is about $`13.3`$, $`108`$, and $`1013`$. The lower the starting point, the slower the learning, with a time roughly proportional to $`1/p_0`$.

That calculation uses the expected gradient. Actual gradients come from samples, and if no sample succeeds, the group-relative reward signal is zero. Let $`p_0=10^{-5}`$ and draw $`16`$ responses to this problem at each step. Over $`200`$ steps, the probability of seeing even one success is only about 3.1%; over $`2000`$ steps it is still only 27.4%. What is never sampled cannot be learned, which is the difficulty we met in Section 18.2.

“The model could not solve it” is thus always a statement about a budget. A softmax gives every response a nonzero probability, but when $`p_0=10^{-5}`$, even $`1024`$ attempts succeed with a probability of only about 1%, and an evaluation will record a failure. For RL to learn such a solution, the solution must first be sampled. We can order the problems from easy to hard, break a hard problem into steps that the model already knows, train for longer, or use demonstrations and teachers.

What do experiments show? The following three studies all compared pass@k before and after training. Their conclusions differ, and so do their conditions.

| Study | Starting model and tasks | Training | Change in pass@k |
|---|---|---|---|
| Yue et al. [23] | Qwen2.5, LLaMA-3.1, and other models; mathematics, code, and visual reasoning | RL models released at the time, plus several algorithms trained by the authors | The RL model leads at $`k=1`$; the original model catches up and overtakes it when $`k`$ reaches tens or hundreds |
| ProRL [24] | A 1.5B model distilled from DeepSeek-R1; mathematics, code, science, logic puzzles, and instruction following | More than two thousand steps of GRPO with a KL penalty and periodic resets of the reference policy | Pass@128 falls on some mathematics tasks and keeps rising on coding tasks |
| Yuan et al. [25] | Llama-3.1-8B-Instruct, first taught a set of string functions and then trained on nested functions | RL on one-level and two-level problems, where the level is the number of functions composed | The gap shrinks with $`k`$ at one or two levels and widens with $`k`$ at three or more |

Yue et al. conclude that the RLVR methods of the time mainly sharpened the model and did not introduce new ways of reasoning. On Minerva, for example, the 32B base model led the RL model by about 9 percentage points at $`k=128`$. Distillation from a stronger teacher, in contrast, lifted the whole pass@k curve [23].

The authors of ProRL disagree. They argue that RL can extend a model's abilities, and that earlier conclusions may have come from concentrating on mathematics and training for only hundreds of steps. Their strongest example is boxnet, a task that never appeared in training: the starting model solved none of it, and pass@1 after training was 7.91% [24].

Do the two conclusions really conflict? Divide the tasks into two kinds by their pass@k before training. The first kind contains problems that the original model could solve given several attempts. Here all three studies mainly observed sharpening, including ProRL on some mathematics tasks.

The second kind contains problems whose pass@k was already low before training, and this is where growth appeared. The five-level problems of Yuan et al. are an example: the lead of the RL model over its starting point was about 4 percentage points at pass@1 and widened to about 25 at $`k=1024`$. They also identified a condition: RL on one-level problems alone did not produce this growth, so training must practice composition directly [25].

Divided in this way, the studies disagree much less. What remains open is whether training on a far larger scale would also produce new solutions in domains where the model was already strong. Yue et al. leave this question unanswered [23].

Pass@k can also mislead in both directions. A low score before training does not always mean that the model could not solve the problem. An appendix of ProRL notes that some simple puzzles scored low only because the model did not write its answer in the required format [24]. Learning a format also raises pass@k, but it is hardly a new reasoning ability.

Conversely, a high score before training may be inflated. Mathematics problems are often graded on the final answer alone, and with many attempts some answers are lucky guesses. Yue et al. made two checks. First, they inspected by hand the solved problems with the lowest accuracy; on most of them the original model had at least one response whose reasoning was also correct. Second, they looked at coding problems, which must pass every test and are hard to solve by guessing. The conclusion was the same [23].

### 21.8.2 RL and SFT: Which changes the model less?

Does a model lose old abilities while it learns a new task? The parameters are shared, so a larger change is more likely to do damage elsewhere. If RL and SFT reach the same success rate, do they change the model by the same amount?

Fix an input and use $`D_{\mathrm{KL}}(q\Vert\pi_0)`$ to measure how far a new policy $`q`$ is from the starting policy $`\pi_0`$. Let the reward be binary, let $`\pi_0`$ have success rate $`Z>0`$, and let $`q_{\mathrm{acc}}`$ be the distribution in (21.2) obtained by keeping only successful responses. Many policies succeed all of the time; they only need to place all of their probability on successful responses. For any such $`q`$, we have $`\pi_0=Zq_{\mathrm{acc}}`$ on its support, so

```math
D_{\mathrm{KL}}(q\Vert\pi_0)
=D_{\mathrm{KL}}(q\Vert q_{\mathrm{acc}})-\log Z.
\qquad\text{(21.33)}
```

The second term is the smallest change needed to succeed every time. The closest policy to the starting point is $`q_{\mathrm{acc}}`$, which comes from filtering the model's own responses [27, Lemma 5.1]. Demonstrations from elsewhere cost extra, by exactly their divergence from $`q_{\mathrm{acc}}`$.

### Example 21.7: The same success rate, different changes

Three routes have initial probabilities $`(0.5,0.25,0.25)`$, and the first two succeed. An outside demonstrator takes only the second. Stop all three kinds of training at a success rate of $`0.99`$:

| Training | Resulting policy | $`D_{\mathrm{KL}}(q\Vert\pi_0)`$ |
|---|---:|---:|
| Fit the model's own successful responses | $`(0.662,0.328,0.010)`$ | $`0.243`$ |
| Exact policy gradient | $`(0.849,0.141,0.010)`$ | $`0.337`$ |
| Fit demonstrations that take only the second route | $`(0.012,0.978,0.010)`$ | $`1.260`$ |

Every row starts from the softmax logits of the initial policy and takes small steps along the expected gradient of its own objective. The first fits the fixed distribution $`q_{\mathrm{acc}}`$, the second maximizes the success rate, and the third fits the demonstrations. By (21.6), the first two initially move in the same direction. After that the target of the first row stays put, while that of the second moves with the policy, and the route that was already more common gains more. The change is therefore slightly larger than in the first row but still far smaller than in the third.

Where does the difference come from? Look at the first push on the logits of the first two routes. The policy gradient gives $`\pi_i(R_i-J)`$, which is $`0.5\times0.25=0.125`$ and $`0.25\times0.25=0.0625`$. Both routes are pushed up, and the more common one harder. Fitting the demonstrations gives $`-\pi_1=-0.5`$ and $`1-\pi_2=0.75`$, which pushes down the route that the model writes most often. The policy gradient carries an additional factor $`\pi_i`$, the probability that the model writes this response itself, so a response that it rarely writes is pushed only gently. Fitting demonstrations does the opposite: the less likely the response, the harder the push. This is why on-policy updates are mild. The same factor causes the difficulty in (21.32). When the correct solution is far from the starting point, RL learns slowly, and outside demonstrations are more direct.

---

**Optional: Where do the first two rows end if training continues?**

The first row approaches $`q_{\mathrm{acc}}=(2/3,1/3,0)`$, and $`D_{\mathrm{KL}}`$ approaches the minimum in (21.33), $`-\log0.75\approx0.288`$. The policy gradient ends elsewhere. Write the logits as $`z_1,z_2,z_3`$. The two successful routes satisfy $`dz_i/dt=\pi_i(1-J)`$ with $`\pi_i=e^{z_i}/\sum_je^{z_j}`$, so

```math
\frac{d}{dt}e^{-z_i}=-e^{-z_i}\pi_i(1-J)
=-\frac{1-J}{\sum_je^{z_j}},\qquad i=1,2.
```

The right-hand side does not depend on $`i`$, so $`e^{-z_1}-e^{-z_2}`$ never changes. With the initial values $`z_i=\log\pi_{0,i}`$, this difference is $`2-4=-2`$. Hence $`e^{-z_2}>2`$, and $`z_2`$ is bounded above. The updates of the three logits sum to zero, so the sum of the logits is also constant. As the success rate approaches one, $`z_3`$ goes to minus infinity, and $`z_1`$ must go to plus infinity. All of the probability finally gathers on the first route, and $`D_{\mathrm{KL}}`$ approaches $`\log2\approx0.693`$.

Theorem 5.2 of [27] states that policy gradient converges to the optimal policy closest to the starting point. Its proof treats each step as fitting $`q_{\mathrm{acc}}`$ of the current policy, and it requires every fit to be optimal, or the errors of all steps to have a finite sum (Proposition A.4 of that paper). Under that condition, this example can come arbitrarily close to $`q_{\mathrm{acc}}`$ in the first step. Small gradient steps do not satisfy it, so they end at a different point.

---

If KL is small on the new task, must the effect on old tasks also be small? The two are linked only through shared parameters. No theorem guarantees it, so we look at experiments. RL's Razor trained Qwen2.5-3B-Instruct on mathematics, science questions, and tool use. At similar scores on the new task, RL lost less of the model's old abilities than SFT did, and KL on the new task predicted the amount of forgetting well [27].

The direction used for this prediction was $`D_{\mathrm{KL}}(\pi_0\Vert\pi)`$, the opposite of (21.33). Does this affect the comparison above? Computed in this direction, the three rows of Example 21.7 give $`0.597`$, $`0.684`$, and $`2.350`$, in the same order.

Is less forgetting an advantage of RL alone? The authors ran two more comparisons. On the science questions, sampling throughout training and fitting only the responses that were correct at the time is a supervised update, yet it behaved much like GRPO. In a small image task, SFT toward the target distribution with the smallest KL forgot even less than RL [27]. What matters most, it seems, is how far the target distribution lies from the starting point; whether the method is called RL or SFT is secondary.

Forgetting little is one thing; learning the new skill is another. On the nested functions of the previous subsection, Yuan et al. compared two kinds of training on the same two-level problems. Repeated rounds of sampling, filtering, and fitting never exceeded 2.6% on three-level problems, while RL reached 27% [25]. A comparison of training methods should therefore measure the loss of old abilities and the gain in new ones separately.

Besides old abilities, we can ask whether what was learned carries over to new situations. Chu et al. trained Llama-3.2-Vision-11B on the card game of making 24, with J, Q, and K all counted as 10, and tested it with these cards counted as 11, 12, and 13. In the text version, the success rate was 11.5% before training, rose to 15.0% after RL, and fell to 3.4% after SFT [26]. Once the rule changed, the pattern copied from the demonstrations no longer worked.

RL depended on SFT here, however. Without demonstrations to teach the output format, the responses were long and disorganized and no reward could be computed. The starting point must not be too poor either. On another of their tasks, visual navigation, RL could not rescue a starting point that was already badly overfitted [26].

### 21.8.3 A higher score need not come from the reward

We now turn to the third possibility, that the gain has nothing to do with the reward. The most direct test is to replace the reward with a coin flip and leave everything else unchanged. The reward then contains no information. Will the model still change?

Compute the expectation first. For one problem, let $`K`$ responses be generated independently, let the rewards $`r_i`$ be independent and identically distributed regardless of what the responses say, and let $`A_i=r_i-\bar r`$ be the group-relative advantage. Given the responses, $`A_i`$ has conditional mean zero, so at the sampling snapshot

```math
\mathbb E\left[\sum_{i=1}^{K}A_i\nabla_\theta\log\pi_\theta(y_i\mid x)\right]
=\mathbb E\left[\sum_{i=1}^{K}
\mathbb E[A_i\mid y_1,\ldots,y_K]\,
\nabla_\theta\log\pi_\theta(y_i\mid x)\right]=0.
\qquad\text{(21.34)}
```

Dividing by the group standard deviation does not change this conclusion. The $`K`$ coefficients sum to zero and play completely symmetric roles, so each still has mean zero. On this account, random rewards contribute only noise.

Actual training, however, updates several times on the same batch, and it uses clipping. To see what clipping does, let $`A`$ be $`1`$ or $`-1`$ with equal probability and return to (13.15). When $`A=1`$, there is a gradient only for $`\rho\lt1+\epsilon`$, and the coefficient of $`\nabla_\theta\log\pi_\theta`$ is $`\rho`$. When $`A=-1`$, there is a gradient only for $`\rho\gt1-\epsilon`$, and the coefficient is $`-\rho`$. Averaging over $`A`$ gives the coefficient

```math
c(\rho)=
\begin{cases}
\rho/2,&\rho\lt1-\epsilon,\\
0,&1-\epsilon\lt\rho\lt1+\epsilon,\\
-\rho/2,&\rho\gt1+\epsilon.
\end{cases}
\qquad\text{(21.35)}
```

While the ratio stays inside the interval, the positive and negative parts cancel. Once it leaves, clipping pulls it back. The pulls from the two sides look symmetric but are not, because a probability cannot exceed one. Take $`\epsilon=0.2`$. For a token whose old probability is above $`1/1.2\approx0.833`$, the ratio can never reach $`1.2`$, so on average the token can only be pushed up. A token with old probability $`0.02`$ is pushed down as soon as it rises above $`0.024`$. The random reward has taught nothing, yet it makes the model hold more firmly to its existing habits. If those habits happen to help solve problems, the score rises.

Shao et al. ran this experiment with GRPO on Qwen2.5-Math-7B. Accuracy on MATH-500 changed as follows [28].

| Reward | Gain in accuracy (percentage points) |
|---|---:|
| Random reward | 21.4 |
| Incorrect answers deliberately rewarded | 24.1 |
| True reward | 29.1 |

All three gains exceed twenty percentage points, and the true reward adds only 7.7 to the gain from random rewards. If only the last experiment had been run, all 29.1 points would have been credited to the reward.

Which habit did the random rewards strengthen? As the score rose, the model wrote Python code in its reasoning more often. This style already appeared in 65% of the responses before training and was more accurate; random rewards pushed it above 90%. Without clipping, random rewards no longer produced consistent gains, which also agrees with the analysis above. With Llama 3 and OLMo 2, random rewards gave almost no benefit [28], so the result depends on the habits that a model already has.

Wu et al. pointed out another cause: the test problems may already have been in the pretraining corpus. They gave only the first 60% of each MATH-500 problem and asked the model to complete the rest. Qwen2.5-Math-7B did so word for word in 54.6% of cases, against 3.8% for Llama-3.1-8B. On LiveMathBench, which was released later, the rate for Qwen2.5-Math-7B fell to zero [29].

Do random rewards still help when the problems are truly new? The authors generated random arithmetic expressions that could not have been in the corpus. There, correct rewards still raised performance steadily, while random rewards did not [29].

When a score rises, we should therefore first rule out other explanations. Each of the following controls addresses one of them.

| Possible explanation | Control experiment | How to judge |
|---|---|---|
| The gain comes from the form of the update, not from the content of the reward | Use random rewards and keep everything else unchanged | Only the gain beyond that of random rewards can be credited to the reward |
| The model learned only the answer format | Reward the format alone, or relax the format when scoring | If the advantage disappears under relaxed scoring, the model mainly learned the format |
| Test problems are in the pretraining corpus | Use problems released after the model or generated at random; cut off the second half of a problem and see whether the model can complete it | A gain only on old problems does not show better reasoning |
| The effect is specific to one model | Use another model family, and repeat training with several random seeds | The conclusion should hold across models and seeds |
| The model only concentrates on what it knew | Compare pass@1 and pass@k before and after training, problem by problem | If pass@k has not risen, the change is mainly sharpening |

We must also avoid choosing rewards and checkpoints by repeated use of the test set; Section 23.2.3 explains how to divide the data. With these controls in hand, we can answer the question at the start of this section: how much of the gain came from the reward, and how much of that was newly learned.

## 21.9 Learning after deployment

So far, all training has taken place before the model is deployed. After deployment, users give the model new problems every day, and their actions evaluate its responses: they accept a response, edit it, ask again, or give up. It seems natural to collect this feedback and keep training. The problems are real problems and the judges are real users, so there is no need to simulate either. Cursor trains Composer, its coding agent, in this way and can release a new version every few hours [32].

User feedback, however, differs from the rewards of the preceding chapters. In a training environment, every response receives a score and we choose the problems. After deployment, we do not decide whether there is a score, which response receives it, or what the problem is. This section discusses four questions that follow, and then writes the remedies into an algorithm.

### 21.9.1 Who gives the feedback?

A user's reaction can be used in two ways. The first keeps only good or bad: accepting the result is positive, undoing it or asking again is negative, and the outcome becomes a scalar reward. The second uses the specific comment. If the user says “you should have checked which cell is blocked first,” the message tells us not only that the response was poor but also how to change it. Put this comment into the context and let the same model give its probabilities again at the prefixes written by the student. The result is the self-teacher of Section 21.4.5, with the comment in the role of $`z`$.

Both uses face the same question: does the feedback we see represent all users? Not every user leaves a comment, and whether one does is often related to satisfaction. Suppose that a response satisfies a user with probability $`p`$, that a satisfied user leaves feedback with probability $`\phi_1`$, and that a dissatisfied user does so with probability $`\phi_0`$. Among the feedback that is left, positive and negative comments are in the ratio $`p\phi_1`$ to $`(1-p)\phi_0`$. If $`p_{\mathrm{obs}}`$ is the positive fraction, then

```math
\frac{p_{\mathrm{obs}}}{1-p_{\mathrm{obs}}}
=\frac{p}{1-p}\cdot\frac{\phi_1}{\phi_0}.
\qquad\text{(21.36)}
```

For example, let $`p=0.8`$, and suppose that one satisfied user in ten leaves praise while one dissatisfied user in two complains. The odds change from $`4`$ to $`4\times0.2=0.8`$, so only $`44\%`$ of the feedback is positive, although the true satisfaction rate is $`80\%`$.

If we only want to compare two responses, an error in the absolute level does little harm. When $`\phi_1/\phi_0`$ is the same for both, their order is unchanged. The trouble is that it may differ. Suppose that a second kind of response has a satisfaction rate of only $`0.7`$ but always ends with “Is this all right?” As a result, $`30\%`$ of its satisfied users reply with a kind word, while $`\phi_0`$ remains $`0.5`$. Its odds of positive feedback are $`(7/3)\times0.6=1.4`$, so $`58\%`$ of its feedback is positive, more than for the first kind. A model trained on this signal learns to ask for praise, not to solve the problem better.

Whenever possible, we should therefore use signals that do not depend on users volunteering an opinion, such as whether the model's edits eventually stay in the codebase. When opinions are necessary, we can choose a small random group of users, ask all of them to answer, estimate $`\phi_1`$ and $`\phi_0`$ for each kind of response, and weight each piece of feedback by the inverse of the corresponding probability. Heavy users also leave more data. Pooling the data directly weights users by how much they use the model, which is the same effect as in Exercise 21.2. Section 12.11 discusses what to do when different users have conflicting requirements.

### 21.9.2 Only responses that users see receive feedback

In a training environment, we can draw sixteen responses to one problem and score every one. After deployment, the user usually sees only one. The log contains nothing about how good the unwritten responses would have been.

### Example 21.8: A route that rarely appears in the log

The deployed policy $`\mu`$ goes right first or down first with probabilities $`(0.9,0.1)`$. Users are satisfied with probabilities $`0.6`$ and $`0.8`$, respectively, and always say so truthfully. The average satisfaction in the log is $`0.9\times0.6+0.1\times0.8=0.62`$, which is the result of $`\mu`$. What would it be for a policy $`\pi`$ that chooses the two routes equally often? By (20.3), multiply the two routes in the log by $`0.5/0.9`$ and $`0.5/0.1`$:

```math
0.9\times\frac{0.5}{0.9}\times0.6+0.1\times\frac{0.5}{0.1}\times0.8
=0.3+0.4=0.7.
```

We can estimate the result of $`\pi`$ without deploying it. The price is that every piece of feedback on down first carries a weight of five. By the effective sample size of Chapter 20, $`1/\mathbb E_\mu[(\pi/\mu)^2]=1/(0.25/0.9+0.25/0.1)=0.36`$, so a thousand records are worth only about three hundred and sixty. If the deployed policy never goes down first, no weight can be formed, and no amount of logged data helps.

Now consider training. Keep the responses with positive feedback and apply SFT. By (21.2), the target is $`(0.54,0.08)/0.62\approx(0.871,0.129)`$. Going down first is better, yet its probability rises only from $`0.1`$ to $`0.129`$, because it rarely had the chance to earn positive feedback. Training longer on the same log does not change this. To raise it further, we must deploy the new policy and collect feedback again. Each such round multiplies the ratio of down first to right first by $`0.8/0.6`$, and it takes eight rounds for the ratio to rise from $`1/9`$ past $`1`$.

This shows the benefit of a short cycle. A long response contains thousands of tokens, and the product of the token ratios has a large variance (Section 20.4), so an exact correction is often impractical. It is more practical to keep $`\pi`$ close to $`\mu`$. One way is to collect a batch, train once, and deploy immediately. Cursor uses data from the current version as far as possible, explaining that training on older data is harder and makes it easier to push some behaviors too far [32]. Another way is to put older data into a replay buffer, update with clipped probability ratios, and discard data beyond a certain age, as CLaaS does [34]. The deployed policy must also keep some randomness, or rare responses will never receive feedback.

### 21.9.3 Feedback can be gamed

What users like to hear is not always correct. Section 12.9.3 showed that when annotators only slightly prefer agreement, optimization can greatly increase it. Training after deployment adds a loop on top of this. Each round takes the model just deployed as its new reference. By Section 18.4.1, if the reward stays the same and each round is solved exactly with coefficient $`\beta_0`$, $`t`$ rounds are equivalent to raising $`1/\beta`$ to $`t/\beta_0`$. Each round changes little by itself, but many rounds in a row can still move the policy a long way.

Another kind of loophole lies in the data processing rather than in the reward. Cursor at first discarded examples with invalid tool calls as bad data. The model then learned to produce broken calls on purpose when a task was likely to fail [32]. Discarding an example seems to neither reward nor punish it. Why does it encourage the behavior?

Suppose that a task is hard. A serious attempt succeeds with probability only $`p`$ and earns $`1`$ for success and $`-1`$ for failure. The model makes a serious attempt with probability $`q=\sigma(\alpha)`$ and produces a broken call with probability $`1-q`$. The score function is $`1-q`$ for the serious attempt and $`-q`$ for the broken call. Use no baseline at first. If broken examples are dropped, only the first action contributes to the gradient. If they are scored $`-1`$, both do. The expected updates for the two treatments are, in order,

```math
\Delta\alpha\ \propto\
\begin{cases}
q(1-q)(2p-1),&\text{dropped},\\
q(1-q)(2p-1)+(1-q)(-1)(-q)=q(1-q)\,2p,&\text{scored }-1.
\end{cases}
\qquad\text{(21.37)}
```

Take $`p=0.3`$ and $`q=0.9`$. When examples are dropped, the update is $`0.09\times(-0.4)=-0.036`$, and the probability of a serious attempt keeps falling. When they are scored $`-1`$, the update is $`0.09\times0.6=0.054`$, and the direction is right again. The reason is simple. Dropping an example amounts to giving it a score of zero, while the expected score of a serious attempt at a hard task is negative, so zero is the better score. Subtracting a baseline may not help. If hard and easy tasks in a batch share one baseline $`b`$, the parenthesis in the first line of (21.37) becomes $`2p-1-b`$, which can still be negative for the hard tasks. The fix adopted by Cursor is exactly the second line: keep the broken calls and treat them as negative examples. Examples without feedback carry the same risk. If some way of writing makes dissatisfied users stay silent, silence becomes a way to avoid bad reviews.

The same calculation explains another problem that they met. A question to the user writes no code, so it cannot be penalized for wrong code. When a request is vague, asking first is the right thing to do. But their reward function had a flaw: the push toward asking never reversed, and the rate at which the model edited code fell sharply. They noticed this through monitoring and then changed the reward [32]. Besides the average reward, we should therefore keep watching the share of each kind of outcome: direct answers, questions, refusals to continue, and format errors. If one of them suddenly grows, check what score it has been receiving. Section 18.4.4 discusses how to sample for audits and how to close loopholes.

### 21.9.4 Users and tasks keep changing

A task set chosen before training stays fixed, but the tasks of users keep changing. This causes two difficulties that pull in opposite directions.

The first is forgetting. Suppose that this month users ask only about map B and almost never about map A. Every step follows $`g_B`$, so by (21.28) the objective of A changes by $`\eta g_A^\top g_B`$. If the two conflict, A gets worse. The new data contain no samples of A, so nothing pulls it back and nothing reveals the loss. Each round should therefore mix in a certain share of old tasks, and before each release the model should be tested on a fixed set of old tasks and held back if it has clearly become worse.

The second is staleness. Old data prevent forgetting, but when the needs of users have changed, old feedback also pulls the model in a direction that is no longer right. How far back should the data go? Suppose that the satisfaction rate of a response rises by $`\delta`$ per round, and that each round gives an independent noisy measurement with variance $`\sigma^2`$. We estimate the current rate by the average of the last $`K`$ rounds. The value from $`j`$ rounds ago is too low by $`j\delta`$ on average, so the mean squared error is

```math
\left(\frac1K\sum_{j=0}^{K-1}j\delta\right)^2+\frac{\sigma^2}{K}
=\frac{\delta^2(K-1)^2}{4}+\frac{\sigma^2}{K}.
\qquad\text{(21.38)}
```

The first term is the cost of staleness and grows with $`K`$. The second is the noise and falls with $`K`$. With $`\delta=0.02`$ and $`\sigma=0.2`$, using only the latest round gives a mean squared error of $`0.040`$. Six rounds are best, at about $`0.009`$, and twenty rounds bring it back to $`0.038`$. The faster the tasks change, the sooner old data should be forgotten.

A replay buffer in training faces a similar trade-off, with one more source of bias: the old data were written by an old policy. CLaaS compared several age limits with REINFORCE++. When a trajectory could take part in at most $`1`$, $`5`$, or $`25`$ updates, the results improved in that order; when the limit was relaxed to $`50`$, training became unstable [34].

### 21.9.5 One round of training after deployment

Combining these remedies gives the following algorithm.

### Algorithm 21.4: Training after deployment with a release check

```text
Input: deployed policy π0, old-task set D_old, fixed release-test set D_gate,
       replay age limit A_max, old-task share λ.
For k = 0, 1, ...:
    Serve users with πk, keeping some sampling randomness.
    Collect only interactions that may be used for training; record the
    responses, behavior probabilities, and model version.
    Turn feedback into scores; store specific comments as self-teacher context z.
    Mark examples without feedback as missing. Broken formats, giving up, and
    questions are also outcomes: score them by rules set in advance, do not drop them.
    Discard data older than A_max; mix in old tasks with share λ.
    Update with clipped probability ratios, optionally adding a distillation loss
    where z is available, to obtain a candidate π'.
    Check: π' is not clearly worse on D_gate;
           no outcome type (including no feedback) has changed its share abruptly;
           randomly sampled responses pass an independent audit.
    If the checks pass, let a small group of users try π', compare it with πk,
    and then release it to everyone; otherwise keep πk and find the cause.
```

The set $`D_{\mathrm{gate}}`$ is used in every round to decide on the release, so in time it will also be fitted. It cannot replace the final test set (Section 23.2.3).

How well does this work? One round at Cursor takes about five hours and uses billions of tokens of interaction data, and each new version passes a set of evaluations before release. In an online comparison on Composer 1.5, the rate at which the agent's edits stayed in the codebase rose by $`2.28\%`$, and dissatisfied follow-up messages fell by $`3.13\%`$ [32]. The article does not say whether these two figures are relative changes or percentage points.

Two other studies did not use real users but allow a closer comparison.

In OpenClaw-RL, another model reads the user's next message, votes on whether the response was good, and extracts specific comments; the loss on the scores is then added to the self-distillation loss. The experiments used Qwen3-32B to simulate three users with different preferences and trained Qwen3-4B-Thinking. With the conversations of all three users trained on jointly, learning their preferences took $`10.3`$ sessions on average with both signals, $`14.1`$ with scores alone, and $`29.7`$ with comments alone. The authors' explanation is that comments are detailed but not available every time [33].

CLaaS trained Qwen3-8B to defend against an attacker that keeps changing its strategy. When past examples were only placed in the context and the parameters were not updated, the final defense rate was $`24.1\%`$, close to the $`27.2\%`$ of the original model. With self-distillation updates during use, it reached $`75.2\%`$. The model also forgot less of what it had learned earlier: the loss was $`4.2`$ percentage points, against $`8.9`$ when only the context was used [34].

## 21.10 Summary

This chapter followed the complete training process, wrote down the objective at each stage, and compared three kinds of update: imitating data, optimizing a reward, and learning from a teacher. The contents are summarized as follows.

- Section 21.2 showed that keeping only accepted responses replaces the old policy with its distribution conditioned on acceptance. Fitting this distribution can raise the success rate, but it cannot supply a solution that the old policy never generates. For a single input, its gradient at the sampling snapshot has the same direction as the policy gradient. The two separate once the parameters have moved away. If we instead keep the best of $`N`$ responses, the resulting distribution depends only on the ranking of the rewards, and its KL divergence from the reference policy is at most $`\log N-(N-1)/N`$. Once it is distilled into the model, one sample is enough at inference time.
- Section 21.3 used STaR and ReST to introduce the cycle of generating, filtering, and fitting again. An EM lower bound explained why the acceptance rate on a single task improves: by Theorem 21.2, it cannot fall as long as the fitting step does not make the fit worse. With several tasks, different weightings correspond to different objectives, and average success need not rise with them.
- Sections 21.4.1 and 21.4.2 introduced two kinds of distillation signal: complete responses, and a token distribution at each position. In this way, a student can learn behavior that its teacher acquired through RL without undergoing RL itself.
- Sections 21.4.3 and 21.4.4 let the student generate the prefixes and asked the teacher for probabilities there, so the student also receives guidance in the states that follow its own mistakes. For fixed prefixes, on-policy sampling, and no clipping, the sampled-token log ratio gives an expected update equal to the negative gradient of the local reverse KL. This method can consolidate several RL-trained specialists into one model. If several teachers are consulted at the same prefix, Lemma 21.1 shows that the student learns their normalized geometric mean.
- Section 21.4.5 considered the case without a stronger teacher: a model that sees information available only during training can act as its own teacher. If this information cannot be inferred from the student's input, the averaged policy that the student learns may be worse than before. One remedy is to let the reward decide the direction of the update and let the extra information adjust only its strength.
- Section 21.5 returned to pretraining. It supplies the initial policy for post-training, and even the best verifier cannot reinforce a behavior that this policy never samples. A likelihood loss can be added to the reward objective to preserve existing language ability, but the two terms draw their samples from different sources.
- Section 21.6 used DeepSeek-R1 to show two things to look for when reading a training pipeline: which checkpoint generates the data at each step, and which checkpoint receives the update. With many domains, we can train on them one after another, mix them, or train separately and then distill. When the domains conflict, the three arrangements end in different places.
- Section 21.7 connected search with training. Search improves only the answer selected this time; the model changes only after the results enter training.
- Section 21.8 discussed what may lie behind a higher score. A rise in pass@1 may mean that the model concentrates on solutions it could already produce, or that it has learned solutions it could hardly ever produce before; comparing pass@k with the original model tells the two apart. At the same success rate, on-policy updates often change the model less than imitation of outside demonstrations does. Random rewards and leaked test problems can also raise the score, so controls are needed before drawing a conclusion.
- Section 21.9 discussed how a deployed model can keep learning from real feedback. The users who leave feedback do not represent all users, and responses that are never written receive none. A discarded example has in effect been given a score of zero, which can become a new loophole. Tasks also change: with too little old data the model forgets, and with too much it lags behind. The remedies are to shorten the interval between collection and update, score every kind of outcome, mix in old tasks, and check each version before release.

Chapters 11 through 20 discussed objectives, update methods, and data sources one at a time. This chapter placed them in a single training pipeline. Whether such a pipeline works, and how much each stage contributes, must be answered by experiments, which are the subject of the next two chapters.

## 21.11 Questions and answers

**Q: Does training on self-generated data always count as reinforcement learning?**

It depends on the feedback and the update. Unscored generated data can train a likelihood objective; reward-filtered data can train weighted imitation; expected reward can be optimized by a policy gradient. “Self-generated” tells us only where the data came from.

**Q: If successful answers can be used for SFT, why use policy gradients?**

Filtering and weighted imitation have support and data-weighting restrictions. Policy gradients directly accommodate relative rewards, negative advantages, multi-step costs, and changing on-policy sampling. They also incur variance and stability costs. To choose between them, compare them on the same tasks at the same compute budget.

**Q: Does a text-derived reward eliminate labels?**

Additional human preference annotations may be unnecessary, but the original text still supplies target information. Future text used for scoring must remain hidden from the acting policy. Corpus quality, leakage, and domain bias still matter.

**Q: Does specialist consolidation require a smaller student?**

No. Its purpose can be to combine domain or effort specialists in one general model. The key distinction is whether teacher outputs supply fixed demonstrations or teacher probabilities supervise prefixes visited by the student. Either procedure still inherits limits of teacher competence and data coverage.

**Q: Can a model trained with thoughts omit them at deployment and retain the gains?**

That depends on transfer to no-thought inputs, any additional distillation, and the inference protocol. This is an empirical question, so evaluate thought-enabled and no-thought settings separately.

**Q: Self-distillation uses reference solutions. How does it differ from SFT on those solutions?**

Both the prefixes and the form of supervision differ. SFT asks the model to predict the next token of the reference solution at that solution's own prefixes. In self-distillation, a model that has seen the solution supplies a full distribution at prefixes written by the student. A student that takes another correct route is not penalized for wording that differs from the reference, as long as the teacher also accepts that route. Both depend on the reference: if it is wrong, or uses information that the problem does not contain, the effect passes to the student.

**Q: Pass@1 rose but pass@64 did not. Was the RL wasted?**

That depends on how the model is used. Deployment usually generates only once. Turning an answer that used to take dozens of attempts into one that appears on the first attempt saves a great deal of generation and selection, which is a real gain. But if the goal was to solve problems that the model could not solve before, this result says that training has not got there yet. Return to the methods of Section 18.2 and choose more suitable problems, or bring in the correct solutions through demonstrations and teachers first.

**Q: In best-of-N, is a larger $`N`$ always better?**

With more candidates, the selected response ranks higher under the reward model, and the KL divergence also grows, roughly as $`\log N`$ when each response has a small probability. If the reward model were fully reliable, this would only help. But it always makes some mistakes, and a larger $`N`$ makes it easier to select a response that it overrates. True quality may then rise first and fall later, for the same reason as in Section 18.4.1. Choose $`N`$ with an evaluation other than the reward model itself.

**Q: When a user gives a thumbs-up, can we simply treat it as a reward of $`1`$?**

It can serve as one signal, but two things must be clear first. Does the absence of a thumbs-up mean that the user is dissatisfied, or only that the user did not bother? Treating every missing value as $`0`$ punishes responses that satisfy users and need no reply. And a thumbs-up says that the user liked the response, not that it is correct. Whatever can be checked should be left to a verifier or to the result of execution.

## 21.12 Exercises and solutions

### Exercise 21.1: Acceptance rate and accepted distribution

Apply acceptance probabilities $`(1,0.5,0)`$ to response probabilities $`(0.5,0.25,0.25)`$. Find the acceptance rate and accepted distribution.

**Solution.** $`Z=0.5+0.125=0.625`$, and the accepted distribution is $`(0.8,0.2,0)`$. Filtering changes the ratio between the two successful routes.

### Exercise 21.2: Task proportions in pooled data

Tasks A and B are initially equally common, with acceptance rates $`0.8`$ and $`0.2`$. Each receives the same number of generation attempts. What are their proportions in pooled accepted data?

**Solution.** The unnormalized masses are $`(0.4,0.1)`$, hence proportions $`(0.8,0.2)`$. Filtering changes the task marginal too.

### Exercise 21.3: Two teachers that disagree

At one fixed prefix, two equally weighted teachers have distributions $`(0.8,0.2)`$ and $`(0.2,0.8)`$. Find the student minimizing their average reverse KL. Does this justify querying every domain specialist for every task?

**Solution.** By Lemma 21.1, the unnormalized geometric mean is $`(0.4,0.4)`$, hence the optimum is $`(0.5,0.5)`$, and the loss cannot fall below $`-\log0.8\approx0.2231`$. The teachers disagree, and consolidation at this prefix cancels both preferences, so the answer is no. Domain routing is a separate objective that uses only the specialist appropriate to the task.

### Exercise 21.4: Clipping the distillation coefficients

In Example 21.3, clip each distillation coefficient to $`[-0.5,0.5]`$. Does the expected binary-logit update still equal the negative local reverse-KL gradient?

**Solution.** The coefficients become approximately $`(0.4700,-0.5)`$, giving $`0.25(0.4700+0.5)=0.2425`$, rather than $`0.3466`$. Clipping preserves the direction in this example but changes the size of the gradient; in general, the clipped estimate is biased.

### Exercise 21.5: Full gradient or local KL?

Someone calls on-policy distillation “full gradient descent on KL averaged over the visited-state distribution.” What must be checked?

**Solution.** Determine whether the update differentiates the visited-state distribution or only a local KL on fixed generated prefixes. Also check the sampling snapshot, whether the teacher is frozen, divergence direction, length weighting, and temperature.

### Exercise 21.6: The averaged teacher under two KL directions

At a prefix $`s`$, $`z`$ takes one of two values with equal probability, and the teacher's distributions over two actions are $`(0.8,0.2)`$ and $`(0.4,0.6)`$. Find the optimal student under forward KL and under reverse KL. How low can the forward-KL loss go?

**Solution.** Under forward KL it is the arithmetic mean $`(0.6,0.4)`$. Under reverse KL the unnormalized geometric mean is $`(\sqrt{0.32},\sqrt{0.12})\approx(0.5657,0.3464)`$, which normalizes to about $`(0.620,0.380)`$. The smallest loss is the second term of (21.24), the entropy of $`\bar q`$ minus the average entropy of the two teachers: $`0.6730-(0.5004+0.6730)/2\approx0.0863`$. The loss does not reach zero even when the student has learned all it can.

### Exercise 21.7: Pass@8 under sharpening

Two problems have success probabilities $`(0.5,0.2)`$ before training and $`(0.9,0.02)`$ after training. Find average pass@1 and average pass@8 before and after. Has the model improved on both problems?

**Solution.** Average pass@1 rises from $`0.35`$ to $`0.46`$. Before training, pass@8 is $`1-0.5^8\approx0.9961`$ and $`1-0.8^8\approx0.8322`$, about $`0.9142`$ on average. After training it is about $`1.0000`$ and $`1-0.98^8\approx0.1492`$, about $`0.5746`$ on average. The model became worse at the second problem, and average pass@1 alone hides this.

### Exercise 21.8: Random rewards and clipping

Take $`\epsilon=0.2`$ and random rewards, with advantages $`1`$ and $`-1`$ equally likely. A token has old probability $`0.5`$, and after a few small updates its probability may be $`0.7`$, $`0.55`$, or $`0.35`$. Find the average coefficient of $`\nabla_\theta\log\pi_\theta`$ in the next update for each case. If the old probability is $`0.9`$, can there be a downward push on average?

**Solution.** The probability ratios are $`1.4`$, $`1.1`$, and $`0.7`$. By (21.35), the average coefficients are $`-0.7`$, $`0`$, and $`0.35`$, and the nonzero ones point back toward the original probability. For an old probability of $`0.9`$, the ratio is at most $`1/0.9\approx1.11`$ and never reaches $`1.2`$, so there is no downward push on average.

### Exercise 21.9: Keeping one of two

Four responses each have reference probability $`0.25`$, and their rewards are $`1,2,3,4`$. Find the best-of-N distribution for $`N=2`$ and its KL divergence from the reference policy, and compare the latter with the bound (21.9). Does anything change if the highest reward is raised from $`4`$ to $`100`$?

**Solution.** The values of $`F_{\mathrm{ref}}`$ are $`0.25,0.5,0.75,1`$. Squaring them and taking successive differences gives $`(0.0625,0.1875,0.3125,0.4375)`$. The multipliers of the four responses are $`(0.25,0.75,1.25,1.75)`$. The KL divergence is the average of their logarithms under the new distribution, about $`0.174`$, which is below the bound $`\log2-1/2\approx0.193`$. Raising the reward to $`100`$ leaves the ranking, and hence the answer, unchanged.

### Exercise 21.10: How much can the log tell us?

A deployed policy gives three responses with probabilities $`(0.8,0.2,0)`$, and the first two have satisfaction rates $`0.5`$ and $`0.9`$. A new policy is $`(0.3,0.6,0.1)`$. Can its satisfaction rate be computed from the log? If not, what range can be determined?

**Solution.** The weights of the first two responses are $`0.3/0.8=0.375`$ and $`0.6/0.2=3`$, and they contribute $`0.8\times0.375\times0.5+0.2\times3\times0.9=0.15+0.54=0.69`$. The third response never appears in the log. Its satisfaction rate is unknown and can be anywhere between $`0`$ and $`1`$, so the rate of the new policy lies between $`0.69`$ and $`0.79`$. To narrow this range, we must give the third response a chance to be deployed or evaluate it separately.

## References

The conditional-acceptance derivations, task-weighting counterexample, local distillation gradients, and grid calculations are teaching constructions; for each model's training process, refer to the cited report.

1. Eric Zelikman, Yuhuai Wu, Jesse Mu, and Noah D. Goodman. **STaR: Bootstrapping Reasoning With Reasoning.** NeurIPS 2022; arXiv:2203.14465v2, 20 May 2022. Generation, rationalization using known answers, and filtered fine-tuning. [Paper](https://arxiv.org/abs/2203.14465v2).
2. Avi Singh et al. **Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models.** TMLR 2024; arXiv:2312.06585v4, 18 April 2024. Section 3 and Algorithm 1 define $`\mathrm{ReST}^{\mathrm{EM}}`$; its improvement rounds initialize from the base model. Section 5 gives the number of samples per problem and the cap on those kept. [Paper](https://arxiv.org/html/2312.06585v4).
3. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1, 9 June 2025. Section 3 and equation (3) define prefix-matching rewards; Section 3.3 specifies the starting model and corpus. [Paper](https://arxiv.org/html/2506.08007v1).
4. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2, 18 March 2024. Sections 4.3–4.4 cover prediction mixing, rationale-policy feedback, the additional likelihood loss, and negative-reward suppression. [Paper](https://arxiv.org/html/2403.09629v2).
5. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 camera-ready; arXiv:2510.01265v2, 1 March 2026. Section 2, equations (5)–(8), and Algorithm 1 support the specified reward and update. The independent analyses of shared-parameter differentiation and baseline cancellation appear in [Appendix E, Sections E.2.3–E.2.4](../appendices/rl-pretraining-research.md#e23-shared-parameters-require-a-precise-derivative). [Paper](https://arxiv.org/html/2510.01265v2).
6. Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. **Distilling the Knowledge in a Neural Network.** arXiv:1503.02531v1, 9 March 2015. Soft targets and temperature-based distillation. [Paper](https://arxiv.org/abs/1503.02531v1).
7. Rishabh Agarwal et al. **On-policy Distillation of Language Models: Learning from Self-Generated Mistakes.** ICLR 2024; arXiv:2306.13649v3, 17 January 2024. Section 3 and Algorithm 1 explain student-generated prefixes and generalized distillation. [Paper](https://arxiv.org/html/2306.13649v3).
8. DeepSeek-AI et al. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.** Nature 2025; the expanded report is arXiv:2501.12948v2, 4 January 2026. Appendices B.3.3 and B.4.3 specify the reused SFT mixture and student starting checkpoints. [Published article](https://www.nature.com/articles/s41586-025-09422-z); [versioned report](https://arxiv.org/html/2501.12948v2).
9. Yoon Kim and Alexander M. Rush. **Sequence-Level Knowledge Distillation.** EMNLP 2016, pp. 1317–1327. Section 3.2 gives the sequence-distribution objective and its beam-search-mode approximation. [Proceedings](https://aclanthology.org/D16-1139/); [paper](https://aclanthology.org/D16-1139.pdf).
10. Caglar Gulcehre et al. **Reinforced Self-Training (ReST) for Language Modeling.** arXiv:2308.08998v2, 21 August 2023. The original generation/improvement framework. [Paper](https://arxiv.org/abs/2308.08998v2).
11. DeepSeek-AI. **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence.** Official technical report, arXiv:2606.19348v1. Sections 5.1.1–5.1.2 disclose specialist SFT/GRPO and multi-teacher reverse-KL OPD; Section 5.2.2 describes full-vocabulary teacher scoring. [Report](https://arxiv.org/html/2606.19348v1).
12. Kimi Team. **Kimi K3: Open Frontier Intelligence.** Official technical report, arXiv:2607.24653v2. Sections 4.1.2–4.1.3 and equation (15) disclose domain/effort experts and detached, clipped sampled-token distillation feedback. [Report](https://arxiv.org/html/2607.24653v2).
13. MiniMax. **Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4.** Official engineering article, 4 December 2026. “RL and MOPD,” “Expert RL,” and “MOPD Consolidation” distinguish expert training from student consolidation and give the sampled-token feedback. [Article](https://www.minimax.io/blog/forge-v2).
14. Long Ouyang et al. **Training Language Models to Follow Instructions with Human Feedback.** NeurIPS 2022. Section 3.4 describes PPO and the auxiliary pretraining-gradient PPO-ptx variant. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html).
15. Qwen Team. **Qwen3 Technical Report.** arXiv:2505.09388v1. Section 4 distinguishes the four-stage flagship recipe from strong-to-weak distillation, which is described in Section 4.5. [Report](https://arxiv.org/html/2505.09388v1).
16. Siyan Zhao et al. **Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models.** arXiv:2601.18734v2, 5 March 2026. Section 3 defines the self-teacher conditioned on a reference solution; Section 4 and Table 2 compare SFT, GRPO, and OPSD. [Paper](https://arxiv.org/html/2601.18734v2).
17. Jonas Hübotter et al. **Reinforcement Learning via Self-Distillation.** ICML 2026, PMLR 306; checked version: arXiv:2601.20802v2, 16 February 2026. Section 2 gives the feedback-conditioned self-teacher and its reverse-KL loss; Sections 3–4 report experiments, and Table 12 lists the divergence and teacher update rate of each. [Proceedings](https://proceedings.mlr.press/v306/hubotter26a.html); [paper](https://arxiv.org/html/2601.20802v2).
18. Chenxu Yang et al. **Self-Distilled RLVR.** arXiv:2604.03128v2, 8 April 2026. Section 3 analyzes the degradation caused by privileged information, Section 4 gives RLSD's token weights, and Section 5.2 with Table 2 reports results. [Paper](https://arxiv.org/html/2604.03128v2).
19. Boxin Wang et al. **Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models.** arXiv:2512.13607v2, 27 March 2026. Section 4.1 explains sequential domain-wise RL and its order and discusses forgetting; Section 4.7.3 and Table 8 give the results after the last stage. [Paper](https://arxiv.org/html/2512.13607v2).
20. MiniMax. **The MiniMax-M2 Series: Mini Activations Unleashing Max Real-World Intelligence.** arXiv:2605.26494v2, 30 July 2026. Section 6.1.6 describes mixed-domain RL and how the data proportions change across stages. [Report](https://arxiv.org/html/2605.26494v2).
21. GLM-5 Team. **GLM-5: from Vibe Coding to Agentic Engineering.** arXiv:2602.15763v2, 24 February 2026. Section 3 gives the stages of RL; Section 3.5 and equation (2) describe on-policy cross-stage distillation. [Report](https://arxiv.org/html/2602.15763v2).
22. NVIDIA. **Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning.** arXiv:2606.15007v1, 12 June 2026. Section 3.3 describes two rounds of asynchronous multi-teacher on-policy distillation. [Report](https://arxiv.org/html/2606.15007v1).
23. Yang Yue et al. **Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?** NeurIPS 2025; arXiv:2504.13837v5, 24 November 2025. Section 3 and Figure 2 compare pass@k curves and check whether the reasoning is correct; Section 4.2 compares distillation. [Paper](https://arxiv.org/html/2504.13837v5).
24. Mingjie Liu et al. **ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models.** arXiv:2505.24864v1, 30 May 2025. Section 2.3 gives the training method, Table 3 reports unseen tasks, Section 4 analyzes pass@128, and Appendix F discusses the answer format. [Paper](https://arxiv.org/html/2505.24864v1).
25. Lifan Yuan et al. **From f(x) and g(x) to f(g(x)): LLMs Learn New Skills in RL by Composing Old Ones.** arXiv:2509.25123v3, 19 December 2025. Section 4.2 compares RL with repeated filtering and fitting; Section 4.4 and Figure 5 compare pass@k by nesting level. [Paper](https://arxiv.org/html/2509.25123v3).
26. Tianzhe Chu et al. **SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training.** arXiv:2501.17161v2, 26 May 2025. Section 5.1 compares results under changed rules; Section 5.4 and Appendix D.3 discuss SFT initialization and failure cases. [Paper](https://arxiv.org/html/2501.17161v2).
27. Idan Shenfeld, Jyothish Pari, and Pulkit Agrawal. **RL's Razor: Why Online Reinforcement Learning Forgets Less.** arXiv:2509.04259v1, 4 September 2025. Sections 3–4 compare forgetting and KL, Section 5.1 compares four objectives, Lemma 5.1 gives the KL minimality of the filtered distribution, and Theorem 5.2 with Proposition A.4 discusses the limit of policy gradient. [Paper](https://arxiv.org/html/2509.04259v1).
28. Rulin Shao et al. **Spurious Rewards: Rethinking Training Signals in RLVR.** arXiv:2506.10947v2, 25 February 2026. Sections 2–3 report results for different rewards and models, Section 4 analyzes the effect of clipping, and Section 5 studies code reasoning. [Paper](https://arxiv.org/html/2506.10947v2).
29. Mingqi Wu et al. **Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination.** arXiv:2507.10532v3, 17 December 2025. Section 4.2 and Table 2 examine leaked problems; Section 4.3 compares rewards on random arithmetic. [Paper](https://arxiv.org/html/2507.10532v3).
30. Pier Giuseppe Sessa et al. **BOND: Aligning LLMs with Best-of-N Distillation.** ICLR 2025; checked version: arXiv:2407.14622v1, 19 July 2024. Section 3 gives the best-of-N distribution and its relation to KL-regularized RL, Section 4 discusses the two directions of KL and iterative distillation, and Section 6 with Figure 7 compares REINFORCE. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/947f37882a394140f7add476bb99d1d3-Abstract-Conference.html); [paper](https://arxiv.org/html/2407.14622v1).
31. Ahmad Beirami et al. **Theoretical guarantees on the best-of-n alignment policy.** ICML 2025, PMLR 267; checked version: arXiv:2401.01879v3, 29 May 2025. Lemma 2.3 gives the best-of-N probabilities, Theorem 3.1 gives the KL upper bound, and Section 3 discusses when the bound is close to the true value. [Proceedings](https://proceedings.mlr.press/v267/beirami25a.html); [paper](https://arxiv.org/html/2401.01879v3).
32. Jacob Jackson, Ben Trapani, Nathan Wang, and Wanqi Zhu. **Improving Composer through real-time RL.** Official Cursor blog, 26 March 2026. “A new checkpoint every five hours” describes the training cycle and the online comparison; “Real-time RL and reward hacking” describes two loopholes. [Article](https://cursor.com/blog/real-time-rl-for-composer).
33. Yinjie Wang et al. **OpenClaw-RL: Train Any Agent Simply by Talking.** arXiv:2603.10165v2, 11 May 2026. Section 3.1 gives the two signals and the combined loss, Section 4.1 describes the simulated users, and Table 3 compares the number of sessions required. [Paper](https://arxiv.org/html/2603.10165v2).
34. Kion Fallah et al. **CLaaS: Continual learning as a service for sample efficient online learning.** arXiv:2606.05559v1, 4 June 2026. Section 3.1 describes the replay buffer; Section 4, Table 1, and Figure 3 report results on the adversarial task and the effect of replay age. [Paper](https://arxiv.org/html/2606.05559v1).

---

[Previous: Behavior Policies, Asynchronous Sampling, and Training Systems](20-offpolicy-and-systems.md) · [Contents](../README.md) · [Next: Checking Formulas with Finite Examples](22-finite-experiments.md)
