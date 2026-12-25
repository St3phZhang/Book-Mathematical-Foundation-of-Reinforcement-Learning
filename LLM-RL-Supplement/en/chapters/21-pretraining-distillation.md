# Chapter 21: Pretraining, Self-Training, Reinforcement Learning, and Distillation

![Figure 21.1: Where we are in this book](../../examples/figures/map-21-en.svg)

**Figure 21.1** Where we are in this book.

This chapter builds on the likelihood and policy-gradient objectives in Chapter 11, the KL analysis in Chapter 12, and the group baselines in Chapter 15. We examine the complete training process by writing down the objective at each stage: when a model imitates data, when it optimizes its sampled behavior, when a student learns from a teacher, how RL-trained specialists are consolidated into one model, and how a model can teach itself with information available only during training. We close with a question: when the score rises, what has RL actually changed in the model? Research that constructs RL rewards from ordinary text is optional reading in Appendix E.

## 21.1 Motivating question: What does a training-stage name tell us?

The preceding chapters asked how to update an existing model with rewards, and Chapter 20 clarified which policy generated the data for the update. We now turn to the complete training process. Where does that existing model come from? And how can the abilities it acquires through RL be passed on to another model?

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

If $`Z(x)=0`$ for a task, filtering produces no examples for it. If accepted responses from all tasks are pooled directly, high-acceptance tasks can contribute more examples. Per-task quotas, reweighting, and additional exploration define different training distributions.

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

## 21.3 STaR and ReST: Feeding generated data into the next iteration

Once the model has been updated, we can generate, filter, and fit again with the new model. What does this repetition improve? We proceed in four steps: how STaR constructs its data, how ReST splits the cycle in two, how an EM lower bound explains improvement on a single task, and how several tasks should be weighted.

**STaR: Filtering reasoning trajectories.** STaR generates rationales and answers, retains trajectories with correct answers, and fine-tunes on them. For initially incorrect answers, its original procedure also attempts to generate a rationale while conditioning on the known correct answer. This rationalization step uses additional answer information and should be recorded explicitly [1].

**ReST: Separating generation from improvement.** ReST alternates a generation step and an improvement step [10], and $`\mathrm{ReST}^{\mathrm{EM}}`$ develops an expectation-maximization (EM) interpretation of this alternation [2]. We derive a simple conditional-acceptance version to make the normalization visible.

**The EM lower bound: What improves on a single task.** Let $`O=1`$ mean that a response is accepted, with probability $`a(x,y)`$. The quantity we want to raise is the log acceptance rate

```math
\log P_\theta(O=1\mid x)
=\log\sum_y\pi_\theta(y\mid x)a(x,y).
\qquad\text{(21.7)}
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
\qquad\text{(21.8)}
```

The two factors can now be optimized alternately. The E-step sets $`q`$ to the accepted posterior (21.2) under the old policy; the M-step fixes $`q`$ and maximizes $`\mathbb E_q\log\pi_\theta`$. The first is generation plus filtering, and the second is the supervised update. With binary acceptance, $`q`$ places mass only on accepted responses, so it does not average $`\log0`$; for finitely many accepted outcomes, a full-support softmax also avoids complications from changing support.

Why choose that posterior in the E-step? Denote the right-hand side of (21.8) by $`\mathcal B(\theta,q)`$ and the accepted posterior under the current policy by $`q_\theta`$. For compatible support and $`Z_\theta(x)>0`$,

```math
\log Z_\theta(x)-\mathcal B(\theta,q)
=\mathbb E_q\log\frac{q(y\mid x)}{q_\theta(y\mid x)}
=D_{\mathrm{KL}}(q\Vert q_\theta)\geq0.
```

The gap between the bound and the true objective is therefore a single KL divergence. Taking $`q=q_{\mathrm{old}}`$ makes the bound tight at the old policy. If we raise the bound from that point, the acceptance rate cannot fall.

**Theorem 21.1 (One round of EM does not lower the acceptance rate).** Fix an input $`x`$ and an acceptance function $`a`$, with finitely many possible responses. Suppose that $`Z_{\mathrm{old}}(x)>0`$, and let $`q_{\mathrm{old}}`$ be the accepted posterior of the old policy. If the new parameters $`\theta`$ satisfy $`\mathbb E_{q_{\mathrm{old}}}\log\pi_\theta\ge\mathbb E_{q_{\mathrm{old}}}\log\pi_{\mathrm{old}}`$, then $`Z_\theta(x)\ge Z_{\mathrm{old}}(x)`$.

The proof takes one line. With $`q_{\mathrm{old}}`$ fixed, $`\mathbb E_{q_{\mathrm{old}}}\log\pi_\theta`$ is the only part of $`\mathcal B`$ that depends on the parameters, so

```math
\log Z_\theta(x)\ \geq\ \mathcal B(\theta,q_{\mathrm{old}})
\ \geq\ \mathcal B(\theta_{\mathrm{old}},q_{\mathrm{old}})
=\log Z_{\mathrm{old}}(x).
```

The first inequality is (21.8), the second is the condition of the theorem, and the final equality holds because $`D_{\mathrm{KL}}(q_{\mathrm{old}}\Vert q_{\mathrm{old}})=0`$.

The theorem does not require the M-step to be solved to optimality; a fit no worse than that of the old policy is enough. But it concerns a single input and exact expectations. Real procedures use finite samples, imperfect filters, and parameters shared across tasks, so validation must still check whether an SFT iteration improves overall success.

**Task weighting: How to average several tasks.** For a fixed task distribution $`\mathcal D`$, averaging (21.7) gives an M-step of the form

```math
\max_\theta\ \mathbb E_{x\sim\mathcal D}\left[
\frac1{Z_{\mathrm{old}}(x)}
\mathbb E_{y\sim\pi_{\mathrm{old}}(\cdot\mid x)}
[a(x,y)\log\pi_\theta(y\mid x)]\right].
\qquad\text{(21.9)}
```

The outer objective is $`\mathbb E_x[\log Z_\theta(x)]`$, which differs from average success $`\mathbb E_x[Z_\theta(x)]`$. For a single task with $`Z>0`$, monotonicity of the logarithm makes the two equivalent; with several tasks and shared parameters, one can rise while the other falls. Suppose two equally weighted tasks change their success probabilities from $`(0.9,0.1)`$ to $`(0.5,0.25)`$. Average log success rises from $`\tfrac12\log0.09`$ to $`\tfrac12\log0.125`$, while average success falls from $`0.5`$ to $`0.375`$. These numbers compare the two objectives; they are not the result of an EM update.

Dropping $`1/Z_{\mathrm{old}}(x)`$ and directly pooling accepted examples produces an input marginal proportional to $`\mathcal D(x)Z_{\mathrm{old}}(x)`$, which is another task weighting. Which one $`\mathrm{ReST}^{\mathrm{EM}}`$'s reward-weighted training corresponds to depends on how it actually aggregates data.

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
\qquad\text{(21.10)}
```

At fixed $`x`$, this differs from $`D_{\mathrm{KL}}(\pi_T\Vert\pi_\theta)`$ only by the teacher entropy. Kim and Rush formulate this sequence-level distillation objective; their practical method uses a beam-search approximation to the teacher's mode [9]. Equation (21.10) describes the population objective or sampling version. Selecting a decoded mode is a further approximation with a different generated-data distribution.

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
\qquad\text{(21.11)}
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
\qquad\text{(21.12)}
```

Here $`B`$ is the number of student-generated responses, $`T_i`$ their valid lengths, and $`s_{i,t}`$ their prefixes. This convention gives equal weight to responses and averages positions within each response. General GKD also allows a mixture of student-generated sequences and fixed teacher-generated or ground-truth sequences; (21.12) corresponds to a student-data fraction of one.

During an update, the sampled prefixes are treated as fixed data and the local divergence is differentiated. This differentiation convention also applies to the mixture. “On-policy” thus describes where the prefixes came from; the update contains no REINFORCE term for their generation probability. The GKD paper explicitly distinguishes its update from backpropagating through the sampling process [7, Section 3.1].

If the objective is instead written as $`\mathbb E_{s\sim d_{\pi_\theta}}[D_s(\theta)]`$ and its complete derivative is desired, the parameter dependence of $`d_{\pi_\theta}`$ must also be handled. This is the same kind of question as Chapter 20's distinction between behavior and target distributions.

### 21.4.4 Consolidating RL-trained specialists with on-policy distillation

Suppose one specialist solves navigation tasks and another uses a query tool well. We want one student that can do both. Sampling only successful teacher responses supplies demonstrations, but gives little supervision at prefixes produced by the student's own mistakes. On-policy distillation (OPD) fills this gap: it lets the student act and asks the relevant teacher how it would distribute probability at those same prefixes.

Several published models use this approach. DeepSeek-V4 uses full-vocabulary reverse-KL distillation; Kimi K3 and MiniMax M4 use sampled-token teacher/student log ratios [11–13]. Their goals are related, while their estimators and implementations differ. Distillation here consolidates specialists into a general model; it need not reduce parameter count.

How are the full-vocabulary KL and the sampled-token log ratio connected? Fix a prefix $`s`$, a frozen teacher distribution $`q(a\mid s)`$, and a student $`p_\theta(a\mid s)`$ with compatible vocabulary and support. The local reverse-KL loss and its gradient are

```math
\begin{aligned}
\ell_s(\theta)&=\sum_a p_\theta(a\mid s)
\log\frac{p_\theta(a\mid s)}{q(a\mid s)},\\
\nabla_\theta\ell_s
&=\mathbb E_{a\sim p_\theta}
\left[\log\frac{p_\theta(a\mid s)}{q(a\mid s)}
\nabla_\theta\log p_\theta(a\mid s)\right].
\end{aligned}
\qquad\text{(21.13)}
```

The derivative initially contains an additional $`1`$ in the coefficient. It cancels because $`\sum_a\nabla_\theta p_\theta(a\mid s)=0`$. Therefore, at the sampling snapshot, ascending with detached coefficient

```math
a_{\mathrm{KD}}(s,a)=
\mathrm{sg}\!\left[
\log q(a\mid s)-\log p_{\mathrm{old}}(a\mid s)\right]
\qquad\text{(21.14)}
```

has the negative expected local-KL gradient. This result applies to a fixed prefix, on-policy sampling, and no clipping. As in Section 21.4.3, it does not differentiate the student's state-visitation distribution, and the token-local coefficient differs from the reward-to-go gradient of a full sequence objective.

### Example 21.2: Learning at a student's mistaken prefix

After an unnecessary query, let the student assign $`(0.5,0.5)`$ to “move toward the goal” and “query again,” while a teacher assigns $`(0.8,0.2)`$. The two coefficients are $`\log(1.6)\approx0.4700`$ and $`\log(0.4)\approx-0.9163`$. Let $`\alpha`$ be the student's binary logit. At $`p=1/2`$ the score functions of the two actions are $`1/2`$ and $`-1/2`$, so the expected ascent update is

```math
\mathbb E[a_{\mathrm{KD}}\nabla_\alpha\log p_\alpha]
=\frac14\log4\approx0.3466.
\qquad\text{(21.15)}
```

The student learns to stop repeating the query even though this prefix need not occur in the teacher's own demonstrations. If the teacher is unreliable at that prefix, the same mechanism transfers its error.

With several specialists, which one should be asked? Let $`d`$ denote a task domain and $`e`$ an optional effort level (Section 16.8). Select a teacher $`q_{d,e}`$ using the declared task mixture. At fixed prefixes, the objective is

```math
\mathcal L_{\mathrm{local}}(\theta)
=\mathbb E_{(d,e,x),\,s\sim d_{\pi_{\mathrm{old}}}}
\left[D_{\mathrm{KL}}\!\left(
\pi_\theta(\cdot\mid s,e)\Vert q_{d,e}(\cdot\mid s)
\right)\right].
\qquad\text{(21.16)}
```

Here $`d_{\pi_{\mathrm{old}}}`$ is a frozen prefix distribution with an explicitly chosen weighting over positions. Routing teachers by domain avoids requiring a coding specialist to supervise an unrelated task.

What does the student learn if we instead consult several teachers at the *same* prefix and average their reverse KLs? Consider two actions and two teachers with probabilities $`(0.9,0.1)`$ and $`(0.5,0.5)`$. For each action, multiply the two probabilities and take the square root. This gives $`(\sqrt{0.45},\sqrt{0.05})`$, which normalizes to exactly $`(0.75,0.25)`$. The following lemma shows that this is the optimal student. It differs from the arithmetic mean $`(0.7,0.3)`$.

**Lemma 21.1 (Reverse KL to several teachers).** Suppose that the action set is finite, that the teachers $`q_1,\ldots,q_M`$ give every action a positive probability, and that the weights $`\lambda_m\ge0`$ sum to one. Then for any distribution $`p`$,

```math
\sum_{m=1}^{M}\lambda_mD_{\mathrm{KL}}(p\Vert q_m)
=D_{\mathrm{KL}}(p\Vert\tilde q)-\log Z_{\mathrm g},
\qquad\text{(21.17)}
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

Taking the expectation under $`p`$ gives (21.17). On the right-hand side only $`D_{\mathrm{KL}}(p\Vert\tilde q)`$ involves the student; it is nonnegative and vanishes only at $`p=\tilde q`$. By the weighted arithmetic–geometric mean inequality, $`\prod_mq_m(a)^{\lambda_m}\le\sum_m\lambda_mq_m(a)`$. Summing over $`a`$ gives $`Z_{\mathrm g}\le1`$, with equality only when the teachers with positive weight agree everywhere.

The term $`-\log Z_{\mathrm g}`$ measures the disagreement among the teachers, and no amount of training the student reduces it. The geometric mean has another property: if a single teacher with positive weight makes an action very unlikely, the product is small and the student rarely chooses that action. The arithmetic mean keeps any action that at least one teacher favors; to match it, use forward KL, as in Section 21.4.5. Both operations combine output distributions, which is different from averaging model weights.

Putting these steps together, one round of on-policy distillation can run as follows:

```text
Freeze the current student snapshot and the chosen domain/effort teachers.
Sample tasks from the stated domain mixture.
Let the student generate actions and receive actual environment observations.
Query the assigned teacher at the same observable prefixes.
Compute full-vocabulary local KL, or detached sampled-token log-ratio signals.
If using clipping, stale-data correction, or token averaging, state those choices.
Update only the student on trainable action tokens; then refresh its snapshot.
Evaluate each domain, effort budget, and the consolidated model independently.
```

The unclipped calculation (21.13) is the mathematical reference. In practice, clipping is often used to limit extreme signals, which changes the gradient; local importance weights do not fully correct a changed distribution of prefixes. Teacher scoring also consumes compute, and access to only text continuations cannot supply arbitrary token distributions. Long trajectories may reach states outside the teacher's competence. Teacher selection, rollout freshness, horizon, masks, and independent evaluation are therefore part of the method, alongside the KL direction.

### 21.4.5 Teaching oneself: On-policy self-distillation

The teachers above were separately trained specialists. What if no stronger teacher is available? During training we often know something that will be missing at deployment: a reference solution, a program's error message, or the position of a blocked cell. Put such information $`z`$ into the context, and the same model usually answers better. **On-policy self-distillation** (OPSD) lets the model that has seen $`z`$ teach the model that has not [16].

The student is still $`p_\theta(a\mid s)`$, which sees only the problem and the prefix written so far. The teacher is the same model with $`z`$ added to its context, written $`q(a\mid s,z)`$, and its gradient is stopped during the update. The student generates the response. The teacher generates nothing; it only assigns probabilities again at each prefix that the student wrote. Following (21.14), the coefficient of a sampled token is

```math
a_{\mathrm{SD}}(s,a;z)=\mathrm{sg}\left[
\log q(a\mid s,z)-\log p_{\mathrm{old}}(a\mid s)\right].
\qquad\text{(21.18)}
```

What does this coefficient measure? If the model's conditional probabilities are mutually consistent, meaning that they all come from one joint distribution, Bayes' rule gives

```math
\log\frac{q(a\mid s,z)}{p_{\mathrm{old}}(a\mid s)}
=\log\frac{P(z\mid s,a)}{P(z\mid s)}.
\qquad\text{(21.19)}
```

The right-hand side asks whether writing $`a`$ makes $`z`$ more likely or less likely than before. If $`z`$ is a reference solution, tokens that agree with it receive positive coefficients and tokens that depart from it receive negative ones. A single score shared by the whole response cannot tell which step deserves the credit; here every token has its own feedback. The conditional probabilities of a real model need not be consistent, so this interpretation is only approximate; in Example 21.3 it fails.

Methods differ first of all in the choice of $`z`$. OPSD uses a reference solution [16]. SDPO uses feedback from the environment, such as an error message, or another response in the group that succeeded [17]. They also differ in the divergence and in the teacher's parameters. SDPO defines its loss as a reverse KL, whose gradient is exactly the update with coefficient (21.18), and uses it in the coding experiments; where only right-or-wrong scores and no written feedback are available, it switches to a Jensen–Shannon divergence. Its teacher is a moving average of the student's parameters, so it follows the student slowly [17]. OPSD's main experiments compute a Jensen–Shannon divergence over the full vocabulary and keep the teacher fixed at the initial model [16].

What does the student finally learn? It cannot see $`z`$, and one $`s`$ may go with different values of $`z`$. Average the teacher over $`z`$ and write $`\bar q(a\mid s)=\mathbb E_{z\mid s}[q(a\mid s,z)]`$. For a forward-KL loss, split $`\log(q/p_\theta)`$ into $`\log(q/\bar q)+\log(\bar q/p_\theta)`$ and take the expectation over $`z`$:

```math
\mathbb E_{z\mid s}D_{\mathrm{KL}}\bigl(q(\cdot\mid s,z)\Vert p_\theta\bigr)
=D_{\mathrm{KL}}\bigl(\bar q\Vert p_\theta\bigr)
+\mathbb E_{z\mid s}D_{\mathrm{KL}}\bigl(q(\cdot\mid s,z)\Vert\bar q\bigr).
\qquad\text{(21.20)}
```

The second term does not involve the student. With actions drawn from the teacher, it is the mutual information between the action and $`z`$ given $`s`$, and as long as the teacher is fixed, no amount of training the student reduces it. The best the student can do is make the first term zero, which means $`p_\theta=\bar q`$. With reverse KL, treat each value of $`z`$ as a separate teacher weighted by its probability. By Lemma 21.1, the student moves toward the normalized geometric mean of these teachers. If $`z`$ can be inferred from $`s`$, the mutual information is zero and the student can in principle match the teacher. If $`z`$ contains information absent from $`s`$, the averaged policy may be a poor one.

What happens to the student if the teacher satisfies (21.19)? Suppose that $`z`$ in training also follows that joint distribution. By the law of total probability, $`\bar q=\sum_zP(z\mid s)\,q(a\mid s,z)`$ then equals $`p_{\mathrm{old}}`$. Forward KL starts at its optimum and the student learns nothing; it can change the student only if the teacher, averaged over $`z`$, differs from it. Reverse KL behaves differently. Averaging the right-hand side of (21.19) over $`z`$ gives $`-D_{\mathrm{KL}}(P(z\mid s)\Vert P(z\mid s,a))\le0`$, so the more closely a token is tied to $`z`$, the lower its coefficient. Even with fully consistent probabilities, reverse KL therefore makes the student write fewer tokens that reveal $`z`$ and more that are unrelated to it.

### Example 21.3: The teacher need not query, but the student must

Return to the hidden obstacle of Chapter 19. One of the two middle cells is blocked, each with probability one half, and the student does not know which. It may go right first or down first and succeed half of the time, or it may query at a cost of 0.1 and then take the open route. Suppose that it always chooses correctly after a query, so querying has expected return $`0.9`$.

During training, tell the teacher which cell is blocked. The teacher naturally takes the open route directly; let its probabilities for the open route, the other route, and the query be $`(0.9,0.05,0.05)`$. The student starts from $`(0.2,0.2,0.6)`$ over right first, down first, and query. By (21.20), forward KL takes the arithmetic mean of the teacher probabilities over the two positions of the obstacle; by Lemma 21.1, reverse KL takes their normalized geometric mean. The results are as follows:

| Policy | Right first | Down first | Query | Expected return |
|---|---:|---:|---:|---:|
| Before self-distillation | $`0.200`$ | $`0.200`$ | $`0.600`$ | $`0.740`$ |
| Optimal student under forward KL | $`0.475`$ | $`0.475`$ | $`0.050`$ | $`0.520`$ |
| Optimal student under reverse KL | $`0.447`$ | $`0.447`$ | $`0.105`$ | $`0.542`$ |

The teacher's own expected return is $`0.9+0.05\times0.9=0.945`$, yet a student that copies it sees its return fall from $`0.74`$ to $`0.52`$. The teacher rarely queries because it already knows the answer. The student copies the absence of a query without knowing the answer. The coefficient of the query action is $`\log(0.05/0.6)\approx-2.48`$, negative wherever the obstacle is. Equation (21.19) indeed fails here: under that formula the ratio would average to one over the two positions of the obstacle, so it could not be below one for both.

How can $`z`$ be used without leading the student astray? One option is to let the reward decide the direction and let $`z`$ adjust only the strength. With $`A`$ the group-relative advantage computed from rewards, RLSD sets the coefficient of each token to [18]

```math
\widetilde A_t=A\left[1-\omega+\omega\,\mathrm{clip}\left(
\left(\frac{q(a_t\mid s_t,z)}{p_{\mathrm{old}}(a_t\mid s_t)}\right)^{\mathrm{sgn}(A)},
1-\epsilon_w,\,1+\epsilon_w\right)\right],
\qquad\text{(21.21)}
```

where $`0\le\omega\le1`$ and $`0\lt\epsilon_w\lt1`$. The bracket is always positive, so $`\widetilde A_t`$ has the same sign as $`A`$. Every token of a successful response is reinforced, those that agree with $`z`$ more and those that do not less. Every token of a failed response is suppressed, those that agree with $`z`$ more lightly. In Example 21.3, take $`\omega=0.5`$ and $`\epsilon_w=0.2`$, and consider a response that queries and then succeeds, with $`A=1`$. The ratio $`0.05/0.6`$ for the query is clipped to $`0.8`$ and the coefficient is $`0.9`$, so the query is still encouraged.

How well these methods work depends first of all on the model's ability. The OPSD authors compared several Qwen3 models on mathematics. At 4B and 8B the scores were close to GRPO's; at 1.7B they were slightly below. In one comparison at 4B, OPSD reached a similar score with one-eighth to one-twelfth as many generated tokens as GRPO [16]. With Qwen3-8B on LiveCodeBench v6, SDPO reached 48.8% against 41.2% for GRPO, but with Qwen2.5-1.5B it fell behind GRPO [17]. A model must be able to make use of $`z`$ before it can teach itself.

The kind of degradation in Example 21.3 has also appeared in training. Yang et al. used Qwen3-VL-8B for multimodal reasoning and found that a self-distilled model refers more and more often to a “reference solution” that it cannot see. Validation accuracy peaked within the first 10–20 steps and then declined. They split the loss into the same two parts as (21.20) and pointed out that the gradient of a single sample also carries noise that varies with $`z`$ and disappears only when the mutual information is zero. Their method, RLSD, starts $`\omega`$ at 0.5 and lowers it to zero over the first 50 steps. Averaged over five multimodal benchmarks, OPSD scored 52.49, GRPO 53.86, and RLSD 56.18 [18].

## 21.5 Conventional pretraining and the boundary of RL-derived text objectives

Every post-training operation starts from a pretrained model. Conventional pretraining supplies the initial distribution from which later rollouts are drawn. Its next-token likelihood objective was derived in Section 11.4. SFT changes the examples and the scored positions; filtered SFT changes their distribution according to (21.2). None of these changes introduces a score-function reward update.

Pretraining matters in two ways. Even an excellent verifier cannot reinforce a useful behavior that the initial policy never samples. Conversely, preserving useful language behavior may require an auxiliary likelihood loss during post-training. InstructGPT's PPO-ptx experiments provide a concrete example of mixing pretraining gradients with RL updates [14, Section 3.1].

For a textbook mixture with fixed data and a parameter-independent reward, use the nonnegative likelihood weight $`\alpha_{\mathrm{ptx}}`$ from (13.20):

```math
\mathcal J_{\mathrm{mix}}(\theta)
=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]
-\beta\,\mathbb E_x D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
+\alpha_{\mathrm{ptx}}\,\mathbb E_{(u,v)\sim\mathcal D_{\mathrm{text}}}
\log\pi_\theta(v\mid u).
\qquad\text{(21.22)}
```

The first term uses model-generated actions; the last uses data-provided targets. Their gradients add, but their sampling distributions and purposes remain distinct. The coefficient, data mixture, and reference are choices, rather than consequences of the phrase “RL fine-tuning.”

RPT, Quiet-STaR, and RLP take another route: they construct rewards directly from prediction of ordinary text [3–5]. [Appendix E](../appendices/rl-pretraining-research.md) explains how they define actions and rewards and where their gradients flow. When reading such experiments, look first at the starting point: improving continued training of an existing model and replacing next-token pretraining from random initialization are two different conclusions.

## 21.6 A disclosed end-to-end case: DeepSeek-R1

Why alternate supervised and reinforcement updates if both can improve answers? A disclosed pipeline lets us track which model supplies data and which checkpoint receives each update. The following table organizes these dependencies as reported for DeepSeek-R1 [8, Section 3 and Appendix B.3].

| Stage | Starting point and data source | Update and feedback | Link to the mathematical development |
|---|---|---|---|
| Cold start | DeepSeek-V3-Base and curated long-reasoning demonstrations | Supervised token likelihood | 11.4: data targets and action masks |
| Reasoning RL | Cold-start checkpoint and sampled responses to verifiable tasks | GRPO with rule-based correctness/format feedback and stated auxiliary rewards | 15–18: relative rewards, sampling, verifiers, and exploration |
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
\qquad\text{(21.23)}
```

This calculation uses a two-route policy after ideal filtering and ignores KL to isolate the reward effect. Success-only imitation preserves the sampled $`2:1`$ ratio; subsequent cost-sensitive RL can change it. This is one reason to alternate the two kinds of update.

### What would establish a stage's contribution?

A model report establishes which stages its authors used. Identifying how much each stage contributed also requires a controlled comparison: fix the initial checkpoint, task pool, generation budget, verifier, and final evaluation, and then compare filtered SFT, direct RL, and their combination. If task difficulty is re-filtered separately for each starting model, the intervention changes both initialization and data. If a stronger teacher supplies new demonstrations, their generation cost belongs to the pipeline budget.

### In what order should several domains be trained?

DeepSeek-R1 trained reasoning first and a broader set of tasks afterward. Models now have to learn mathematics, code, tool use, and everyday conversation together, so deciding what to train first has become part of designing the pipeline. There are three common arrangements. We can run RL on one domain after another. We can mix problems from all domains in the same batch. Or we can train one specialist per domain and distill them into a single model. How do these differ as optimization procedures?

Let $`J_d(\theta)`$ be the objective of domain $`d`$ and $`g_d`$ its gradient. If the parameters take a small step along a direction $`v`$, the objective of domain A changes by

```math
J_A(\theta+\eta v)-J_A(\theta)=\eta\,g_A^\top v+O(\eta^2).
\qquad\text{(21.24)}
```

When sequential training reaches domain B, $`v=g_B`$, and the change in A depends on $`g_A^\top g_B`$. If it is positive, learning B also helps A. If it is negative, learning B makes the model forget A, and since the batch no longer contains samples from A, nothing pulls the model back. Mixed training uses $`v=\lambda_Ag_A+\lambda_Bg_B`$, so the change in A becomes $`\eta(\lambda_A\Vert g_A\Vert^2+\lambda_Bg_A^\top g_B)`$. The additional term is nonnegative, and A can still improve if the conflict is not too strong. With separate training followed by distillation, the specialists do not interfere with one another. The conflict is postponed to the merge, where the task distribution and the teacher distributions in (21.16) settle it.

### Example 21.4: Three arrangements, three endpoints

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
| Separate training, then distillation | Each $`J_d`$ separately to obtain the teachers, then (21.16) is minimized | Specialists can be trained in parallel without interference; every token receives feedback during the merge | Several specialists must be trained and stored; guidance is unreliable where the student reaches prefixes unfamiliar to the teacher |

All three arrangements have published examples. Nemotron-Cascade is sequential: after SFT it runs five stages of RL, on human preferences, instruction following, mathematics, code, and software engineering. In the last stage its unified 8B model gained 5.6 percentage points on SWE-bench Verified, reaching 37.2%, while LiveCodeBench v5 moved from 75.3% to 74.3%; the authors attribute such small changes in other domains largely to checkpoint and evaluation variance [19, Section 4.7.3]. Their explanation is that the model generates its own data in RL, so old behaviors that still earn reward continue to be sampled. Forgetting may still occur, however, if the rewards of the old and new domains conflict directly and their prompts are similar [19, Section 4.1.1], which is the situation in Example 21.4. The authors of MiniMax-M2, by contrast, argue that in sequential training later domains erode earlier ones, and they chose mixed training. It proceeds in several stages, and every stage contains reasoning, coding, agent, and general data together. Early stages emphasize reasoning and general data, and later stages gradually add more agent and coding data [20, Section 6.1.6]. DeepSeek-V4 replaces its predecessor's final mixed-RL consolidation with multi-teacher OPD after specialist training; Kimi K3 and MiniMax M4 also disclose specialist-to-generalist OPD [11–13].

The arrangements can also be combined. Qwen3 proceeds through long-CoT cold start, reasoning RL, thinking-mode fusion, and general RL, with separate teacher-transfer paths for smaller models [15, Sections 4–5]. GLM-5 runs reasoning, agentic, and general RL in turn and ends with an on-policy cross-stage distillation, in which the final checkpoints of the earlier SFT and RL stages act as teachers and help the model recover abilities lost along the way [21, Section 3.5]. Nemotron 3 Ultra first runs RL in a mixture of environments and then distills from more than ten domain specialists, with student sampling, teacher scoring, and parameter updates running asynchronously. After the first merge, it trains another set of teachers starting from the new student and distills once more [22, Section 3.3].

Post-training is thus a set of composable operations. Stating the data source, feedback, and update objective of each step is enough to understand a particular pipeline; the order can be arranged to suit the model and its tasks.

## 21.7 Connecting training computation and inference computation

Best-of-N, tree search, and repeated verification can improve the selected answer without changing model weights; Chapter 17 develops these methods. To affect future single-sample behavior, their results must enter training. Successful search outputs can become demonstrations, comparisons can produce preference pairs, or rewards can train the generating policy.

A common cycle is

```math
\text{generation and search}
\longrightarrow\text{verification or comparison}
\longrightarrow\text{training-signal construction}
\longrightarrow\text{model update}
\longrightarrow\text{evaluation}.
\qquad\text{(21.25)}
```

Each step can discard useful information. Keeping only a best answer loses failure patterns. A binary success label loses cost information. Teacher data can transfer teacher blind spots. Using one verifier for both selection and evaluation can conceal verifier overfitting.

### Algorithm 21.2: An explicit training cycle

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

Each round of Algorithm 21.2 compares the scores before and after training. Suppose that the score rises. What has changed in the model? Problems that it used to solve occasionally may now be solved reliably. Problems that it could not solve may now be within reach. Or neither may be true, and the gain may have nothing to do with the reward. All three look like successful training, but they call for different next steps. This section first separates the first two cases, then compares how RL and SFT affect old abilities, and finally turns to the third case.

### 21.8.1 Sharpening or discovery?

We begin with two terms. If the model could already write the correct solution to a problem, though not often, and RL makes it appear more often, we call this **sharpening**. If the probability of writing it was almost zero and the model writes it frequently after RL, we call this **discovery**. Pass@1 rises in both cases, so pass@1 alone cannot tell them apart. We also need pass@k: let the original model try several times and see whether it could solve the problem all along.

For a single problem, (23.1) shows that pass@k increases with the success probability, so if pass@1 rises, pass@k cannot fall. An evaluation, however, reports averages over many problems. If average pass@1 rises while average pass@k falls, the success probability of some problems must have dropped. How can training that only rewards success make the model worse at some problems?

### Example 21.5: Pass@1 rises and pass@8 falls

Return to the grid with a hidden obstacle, this time without a query tool. Suppose that only right first works on three quarters of the maps and only down first works on the remaining quarter. The model cannot see which kind of map it faces, so it uses one probability $`p=\sigma(\alpha)`$ of going right first. Average pass@k is

```math
P_k(p)=\frac34\left[1-(1-p)^k\right]+\frac14\left[1-p^k\right].
\qquad\text{(21.26)}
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
\qquad\text{(21.27)}
```

This gives $`p_2^*=0.75`$ and $`p_8^*\approx0.539`$, and $`p_k^*`$ approaches $`1/2`$ as $`k`$ grows. With a single attempt, we should bet everything on the majority. With several attempts, it pays to keep both routes. RL optimizes the success rate of one attempt, so once $`p`$ exceeds $`p_8^*`$, any further increase trades pass@8 for pass@1. This is the other side of the entropy decline in Section 18.3.

Here the model knew both routes from the start. What happens when the correct solution begins with a very small probability? Consider a problem that earns $`1`$ for a correct response and $`0`$ otherwise. Let the success probability $`p=\sigma(\alpha)`$ start at $`p_0`$ and follow the expected gradient continuously, so that $`d\alpha/dt=p(1-p)`$. Since $`1/[p(1-p)]=2+e^\alpha+e^{-\alpha}`$, the time needed for the success rate to reach $`1/2`$ is

```math
\int_{\alpha_0}^{0}\frac{d\alpha}{p(1-p)}
=\int_{\alpha_0}^{0}(2+e^\alpha+e^{-\alpha})\,d\alpha
=2\log\frac{1-p_0}{p_0}+\frac{1-p_0}{p_0}-\frac{p_0}{1-p_0}.
\qquad\text{(21.28)}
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

Yue et al. conclude that the RLVR methods of the time mainly sharpened the model and did not introduce new ways of reasoning. On Minerva, for example, the 32B base model led the RL model by about 9 percentage points at $`k=128`$. Distillation from a stronger teacher, in contrast, lifted the whole pass@k curve [23]. The authors of ProRL argue that RL can extend a model's abilities, and that earlier conclusions may have come from concentrating on mathematics and training for only hundreds of steps. Their strongest example is boxnet, a task that never appeared in training: the starting model solved none of it, and pass@1 after training was 7.91% [24].

Once the conditions are set side by side, much of the disagreement disappears. On problems that the original model could solve given several attempts, all three studies mainly observed sharpening, including ProRL on some mathematics tasks. Growth appeared on tasks where pass@k was already low before training. The five-level problems of Yuan et al. are an example: the lead of the RL model over its starting point was about 4 percentage points at pass@1 and widened to about 25 at $`k=1024`$. They also identified a condition: RL on one-level problems alone did not produce this growth, so training must practice composition directly [25]. Would training on a far larger scale also produce new solutions in domains where the model was already strong? Yue et al. leave this question open [23].

Pass@k can mislead in both directions. A low score before training may have another cause. An appendix of ProRL notes that some simple puzzles scored low only because the model did not write its answer in the required format [24]. Learning a format also raises pass@k, but it is hardly a new reasoning ability. A high score before training may also be inflated: mathematics problems are often graded on the final answer alone, and with many attempts some answers are lucky guesses. Yue et al. therefore inspected by hand the solved problems with the lowest accuracy. On most of them the original model had at least one response whose reasoning was also correct. Coding problems must pass every test, which is hard to do by guessing, and they led to the same conclusion [23].

### 21.8.2 RL and SFT: Which changes the model less?

Does a model lose old abilities while it learns a new task? The parameters are shared, so a larger change is more likely to do damage elsewhere. If RL and SFT reach the same success rate, do they change the model by the same amount?

Fix an input and use $`D_{\mathrm{KL}}(q\Vert\pi_0)`$ to measure how far a new policy $`q`$ is from the starting policy $`\pi_0`$. Let the reward be binary, let $`\pi_0`$ have success rate $`Z>0`$, and let $`q_{\mathrm{acc}}`$ be the distribution in (21.2) obtained by keeping only successful responses. Many policies succeed all of the time; they only need to place all of their probability on successful responses. For any such $`q`$, we have $`\pi_0=Zq_{\mathrm{acc}}`$ on its support, so

```math
D_{\mathrm{KL}}(q\Vert\pi_0)
=D_{\mathrm{KL}}(q\Vert q_{\mathrm{acc}})-\log Z.
\qquad\text{(21.29)}
```

The second term is the smallest change needed to succeed every time. The closest policy to the starting point is $`q_{\mathrm{acc}}`$, which comes from filtering the model's own responses [27, Lemma 5.1]. Demonstrations from elsewhere cost extra, by exactly their divergence from $`q_{\mathrm{acc}}`$.

### Example 21.6: The same success rate, different changes

Three routes have initial probabilities $`(0.5,0.25,0.25)`$, and the first two succeed. An outside demonstrator takes only the second. Stop all three kinds of training at a success rate of $`0.99`$:

| Training | Resulting policy | $`D_{\mathrm{KL}}(q\Vert\pi_0)`$ |
|---|---:|---:|
| Fit the model's own successful responses | $`(0.662,0.328,0.010)`$ | $`0.243`$ |
| Exact policy gradient | $`(0.849,0.141,0.010)`$ | $`0.337`$ |
| Fit demonstrations that take only the second route | $`(0.012,0.978,0.010)`$ | $`1.260`$ |

Every row starts from the softmax logits of the initial policy and takes small steps along the expected gradient of its own objective. The first fits the fixed distribution $`q_{\mathrm{acc}}`$, the second maximizes the success rate, and the third fits the demonstrations. By (21.6), the first two initially move in the same direction. After that the target of the first row stays put, while that of the second moves with the policy, and the route that was already more common gains more. The change is therefore slightly larger than in the first row but still far smaller than in the third.

Where does the difference come from? Look at the first push on the logits of the first two routes. The policy gradient gives $`\pi_i(R_i-J)`$, which is $`0.5\times0.25=0.125`$ and $`0.25\times0.25=0.0625`$. Both routes are pushed up, and the more common one harder. Fitting the demonstrations gives $`-\pi_1=-0.5`$ and $`1-\pi_2=0.75`$, which pushes down the route that the model writes most often. The policy gradient carries an additional factor $`\pi_i`$, the probability that the model writes this response itself, so a response that it rarely writes is pushed only gently. Fitting demonstrations does the opposite: the less likely the response, the harder the push. This is why on-policy updates are mild. The same factor causes the difficulty in (21.28). When the correct solution is far from the starting point, RL learns slowly, and outside demonstrations are more direct.

---

**Optional: Where do the first two rows end if training continues?**

The first row approaches $`q_{\mathrm{acc}}=(2/3,1/3,0)`$, and $`D_{\mathrm{KL}}`$ approaches the minimum in (21.29), $`-\log0.75\approx0.288`$. The policy gradient ends elsewhere. Write the logits as $`z_1,z_2,z_3`$. The two successful routes satisfy $`dz_i/dt=\pi_i(1-J)`$ with $`\pi_i=e^{z_i}/\sum_je^{z_j}`$, so

```math
\frac{d}{dt}e^{-z_i}=-e^{-z_i}\pi_i(1-J)
=-\frac{1-J}{\sum_je^{z_j}},\qquad i=1,2.
```

The right-hand side does not depend on $`i`$, so $`e^{-z_1}-e^{-z_2}`$ never changes. With the initial values $`z_i=\log\pi_{0,i}`$, this difference is $`2-4=-2`$. Hence $`e^{-z_2}>2`$, and $`z_2`$ is bounded above. The updates of the three logits sum to zero, so the sum of the logits is also constant. As the success rate approaches one, $`z_3`$ goes to minus infinity, and $`z_1`$ must go to plus infinity. All of the probability finally gathers on the first route, and $`D_{\mathrm{KL}}`$ approaches $`\log2\approx0.693`$.

Theorem 5.2 of [27] states that policy gradient converges to the optimal policy closest to the starting point. Its proof treats each step as fitting $`q_{\mathrm{acc}}`$ of the current policy, and it requires every fit to be optimal, or the errors of all steps to have a finite sum (Proposition A.4 of that paper). Under that condition, this example can come arbitrarily close to $`q_{\mathrm{acc}}`$ in the first step. Small gradient steps do not satisfy it, so they end at a different point.

---

If KL is small on the new task, must the effect on old tasks also be small? The two are linked only through shared parameters. No theorem guarantees it, so we look at experiments. RL's Razor trained Qwen2.5-3B-Instruct on mathematics, science questions, and tool use. At similar scores on the new task, RL lost less of the model's old abilities than SFT did, and KL on the new task predicted the amount of forgetting well; the direction used for this prediction was $`D_{\mathrm{KL}}(\pi_0\Vert\pi)`$. Computed in this direction, the three rows of Example 21.6 give $`0.597`$, $`0.684`$, and $`2.350`$, in the same order. On the science questions, sampling throughout training and fitting only the responses that were correct at the time behaved much like GRPO. In a small image task, SFT toward the target distribution with the smallest KL forgot even less than RL [27]. What matters most, it seems, is how far the target distribution lies from the starting point; whether the method is called RL or SFT is secondary.

Forgetting little is one thing; learning the new skill is another. On the nested functions of the previous subsection, Yuan et al. compared two kinds of training on the same two-level problems. Repeated rounds of sampling, filtering, and fitting never exceeded 2.6% on three-level problems, while RL reached 27% [25]. A comparison of training methods should therefore measure the loss of old abilities and the gain in new ones separately.

Besides old abilities, we can ask whether what was learned carries over to new situations. Chu et al. trained Llama-3.2-Vision-11B on the card game of making 24, with J, Q, and K all counted as 10, and tested it with these cards counted as 11, 12, and 13. In the text version, the success rate started at 11.5%, rose to 15.0% after RL, and fell to 3.4% after SFT. RL depended on SFT here, however. Without demonstrations to teach the output format, the responses were long and disorganized and no reward could be computed. On another of their tasks, visual navigation, RL also could not rescue a starting point that was already badly overfitted [26].

### 21.8.3 A higher score need not come from the reward

We now turn to the third possibility, that the gain has nothing to do with the reward. The most direct test is to replace the reward with a coin flip and leave everything else unchanged. The reward then contains no information. Will the model still change?

Compute the expectation first. For one problem, let $`K`$ responses be generated independently, let the rewards $`r_i`$ be independent and identically distributed regardless of what the responses say, and let $`A_i=r_i-\bar r`$ be the group-relative advantage. Given the responses, $`A_i`$ has conditional mean zero, so at the sampling snapshot

```math
\mathbb E\left[\sum_{i=1}^{K}A_i\nabla_\theta\log\pi_\theta(y_i\mid x)\right]
=\mathbb E\left[\sum_{i=1}^{K}
\mathbb E[A_i\mid y_1,\ldots,y_K]\,
\nabla_\theta\log\pi_\theta(y_i\mid x)\right]=0.
\qquad\text{(21.30)}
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
\qquad\text{(21.31)}
```

While the ratio stays inside the interval, the positive and negative parts cancel. Once it leaves, clipping pulls it back. The pulls from the two sides look symmetric but are not, because a probability cannot exceed one. Take $`\epsilon=0.2`$. For a token whose old probability is above $`1/1.2\approx0.833`$, the ratio can never reach $`1.2`$, so on average the token can only be pushed up. A token with old probability $`0.02`$ is pushed down as soon as it rises above $`0.024`$. The random reward has taught nothing, yet it makes the model hold more firmly to its existing habits. If those habits happen to help solve problems, the score rises.

Shao et al. ran this experiment with GRPO on Qwen2.5-Math-7B. Accuracy on MATH-500 rose by 21.4 percentage points with random rewards, by 24.1 when incorrect answers were deliberately rewarded, and by 29.1 with true rewards. Without clipping, random rewards no longer produced consistent gains, in line with the analysis above. As the score rose, the model wrote Python code in its reasoning more often. This style already appeared in 65% of the responses before training and was more accurate; random rewards pushed it above 90%. With Llama 3 and OLMo 2, random rewards gave almost no benefit [28].

Wu et al. pointed out another cause: the test problems may already have been in the pretraining corpus. Given only the first 60% of each MATH-500 problem, Qwen2.5-Math-7B completed the rest word for word in 54.6% of cases, against 3.8% for Llama-3.1-8B. On LiveMathBench, which was released later, the rate for Qwen2.5-Math-7B fell to zero. The authors also generated random arithmetic expressions that could not have been in the corpus. There, correct rewards still raised performance steadily, while random rewards did not [29].

When a score rises, we should therefore first rule out other explanations. Each of the following controls addresses one of them.

| Possible explanation | Control experiment | How to judge |
|---|---|---|
| The gain comes from the form of the update, not from the content of the reward | Use random rewards and keep everything else unchanged | Only the gain beyond that of random rewards can be credited to the reward |
| The model learned only the answer format | Reward the format alone, or relax the format when scoring | If the advantage disappears under relaxed scoring, the model mainly learned the format |
| Test problems are in the pretraining corpus | Use problems released after the model or generated at random; cut off the second half of a problem and see whether the model can complete it | A gain only on old problems does not show better reasoning |
| The effect is specific to one model | Use another model family, and repeat training with several random seeds | The conclusion should hold across models and seeds |
| The model only concentrates on what it knew | Compare pass@1 and pass@k before and after training, problem by problem | If pass@k has not risen, the change is mainly sharpening |

We must also avoid choosing rewards and checkpoints by repeated use of the test set; Section 23.2.3 explains how to divide the data. With these controls in hand, we can answer the question at the start of this section: how much of the gain came from the reward, and how much of that was newly learned.

## 21.9 Summary

This chapter followed the complete training process, wrote down the objective at each stage, and compared three kinds of update: imitating data, optimizing a reward, and learning from a teacher. The contents are summarized as follows.

- Section 21.2 showed that keeping only accepted responses replaces the old policy with its distribution conditioned on acceptance. Fitting this distribution can raise the success rate, but it cannot supply a solution that the old policy never generates. For a single input, its gradient at the sampling snapshot has the same direction as the policy gradient. The two separate once the parameters have moved away.
- Section 21.3 used STaR and ReST to introduce the cycle of generating, filtering, and fitting again. An EM lower bound explained why the acceptance rate on a single task improves: by Theorem 21.1, it cannot fall as long as the fitting step does not make the fit worse. With several tasks, different weightings correspond to different objectives, and average success need not rise with them.
- Sections 21.4.1 and 21.4.2 introduced two kinds of distillation signal: complete responses, and a token distribution at each position. In this way, a student can learn behavior that its teacher acquired through RL without undergoing RL itself.
- Sections 21.4.3 and 21.4.4 let the student generate the prefixes and asked the teacher for probabilities there, so the student also receives guidance in the states that follow its own mistakes. For fixed prefixes, on-policy sampling, and no clipping, the sampled-token log ratio gives an expected update equal to the negative gradient of the local reverse KL. This method can consolidate several RL-trained specialists into one model. If several teachers are consulted at the same prefix, Lemma 21.1 shows that the student learns their normalized geometric mean.
- Section 21.4.5 considered the case without a stronger teacher: a model that sees information available only during training can act as its own teacher. If this information cannot be inferred from the student's input, the averaged policy that the student learns may be worse than before. One remedy is to let the reward decide the direction of the update and let the extra information adjust only its strength.
- Section 21.5 returned to pretraining. It supplies the initial policy for post-training, and even the best verifier cannot reinforce a behavior that this policy never samples. A likelihood loss can be added to the reward objective to preserve existing language ability, but the two terms draw their samples from different sources.
- Section 21.6 used DeepSeek-R1 to show two things to look for when reading a training pipeline: which checkpoint generates the data at each step, and which checkpoint receives the update. With many domains, we can train on them one after another, mix them, or train separately and then distill. When the domains conflict, the three arrangements end in different places.
- Section 21.7 connected search with training. Search improves only the answer selected this time; the model changes only after the results enter training.
- Section 21.8 discussed what may lie behind a higher score. A rise in pass@1 may mean that the model concentrates on solutions it could already produce, or that it has learned solutions it could hardly ever produce before; comparing pass@k with the original model tells the two apart. At the same success rate, on-policy updates often change the model less than imitation of outside demonstrations does. Random rewards and leaked test problems can also raise the score, so controls are needed before drawing a conclusion.

Chapters 11 through 20 discussed objectives, update methods, and data sources one at a time. This chapter placed them in a single training pipeline. Whether such a pipeline works, and how much each stage contributes, must be answered by experiments, which are the subject of the next two chapters.

## 21.10 Questions and answers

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

## 21.11 Exercises and solutions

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

In Example 21.2, clip each distillation coefficient to $`[-0.5,0.5]`$. Does the expected binary-logit update still equal the negative local reverse-KL gradient?

**Solution.** The coefficients become approximately $`(0.4700,-0.5)`$, giving $`0.25(0.4700+0.5)=0.2425`$, rather than $`0.3466`$. Clipping preserves the direction in this example but changes the size of the gradient; in general, the clipped estimate is biased.

### Exercise 21.5: Full gradient or local KL?

Someone calls on-policy distillation “full gradient descent on KL averaged over the visited-state distribution.” What must be checked?

**Solution.** Determine whether the update differentiates the visited-state distribution or only a local KL on fixed generated prefixes. Also check the sampling snapshot, whether the teacher is frozen, divergence direction, length weighting, and temperature.

### Exercise 21.6: The averaged teacher under two KL directions

At a prefix $`s`$, $`z`$ takes one of two values with equal probability, and the teacher's distributions over two actions are $`(0.8,0.2)`$ and $`(0.4,0.6)`$. Find the optimal student under forward KL and under reverse KL. How low can the forward-KL loss go?

**Solution.** Under forward KL it is the arithmetic mean $`(0.6,0.4)`$. Under reverse KL the unnormalized geometric mean is $`(\sqrt{0.32},\sqrt{0.12})\approx(0.5657,0.3464)`$, which normalizes to about $`(0.620,0.380)`$. The smallest loss is the second term of (21.20), the entropy of $`\bar q`$ minus the average entropy of the two teachers: $`0.6730-(0.5004+0.6730)/2\approx0.0863`$. The loss does not reach zero even when the student has learned all it can.

### Exercise 21.7: Pass@8 under sharpening

Two problems have success probabilities $`(0.5,0.2)`$ before training and $`(0.9,0.02)`$ after training. Find average pass@1 and average pass@8 before and after. Has the model improved on both problems?

**Solution.** Average pass@1 rises from $`0.35`$ to $`0.46`$. Before training, pass@8 is $`1-0.5^8\approx0.9961`$ and $`1-0.8^8\approx0.8322`$, about $`0.9142`$ on average. After training it is about $`1.0000`$ and $`1-0.98^8\approx0.1492`$, about $`0.5746`$ on average. The model became worse at the second problem, and average pass@1 alone hides this.

### Exercise 21.8: Random rewards and clipping

Take $`\epsilon=0.2`$ and random rewards, with advantages $`1`$ and $`-1`$ equally likely. A token has old probability $`0.5`$, and after a few small updates its probability may be $`0.7`$, $`0.55`$, or $`0.35`$. Find the average coefficient of $`\nabla_\theta\log\pi_\theta`$ in the next update for each case. If the old probability is $`0.9`$, can there be a downward push on average?

**Solution.** The probability ratios are $`1.4`$, $`1.1`$, and $`0.7`$. By (21.31), the average coefficients are $`-0.7`$, $`0`$, and $`0.35`$, and the nonzero ones point back toward the original probability. For an old probability of $`0.9`$, the ratio is at most $`1/0.9\approx1.11`$ and never reaches $`1.2`$, so there is no downward push on average.

## References

The conditional-acceptance derivations, task-weighting counterexample, local distillation gradients, and grid calculations are teaching constructions; for each model's training process, refer to the cited report.

1. Eric Zelikman, Yuhuai Wu, Jesse Mu, and Noah D. Goodman. **STaR: Bootstrapping Reasoning With Reasoning.** NeurIPS 2022; arXiv:2203.14465v2, 20 May 2022. Generation, rationalization using known answers, and filtered fine-tuning. [Paper](https://arxiv.org/abs/2203.14465v2).
2. Avi Singh et al. **Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models.** TMLR 2024; arXiv:2312.06585v4, 18 April 2024. Section 3 and Algorithm 1 define $`\mathrm{ReST}^{\mathrm{EM}}`$; its improvement rounds initialize from the base model. [Paper](https://arxiv.org/html/2312.06585v4).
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
14. Long Ouyang et al. **Training Language Models to Follow Instructions with Human Feedback.** NeurIPS 2022. Section 3.1 describes PPO and the auxiliary pretraining-gradient PPO-ptx variant. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html).
15. Qwen Team. **Qwen3 Technical Report.** arXiv:2505.09388v1. Sections 4–5 distinguish the four-stage flagship recipe from strong-to-weak distillation. [Report](https://arxiv.org/html/2505.09388v1).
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

---

[Previous: Behavior Policies, Asynchronous Sampling, and Training Systems](20-offpolicy-and-systems.md) · [Contents](../README.md) · [Next: Checking Formulas with Finite Examples](22-finite-experiments.md)
