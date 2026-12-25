# Chapter 21: Pretraining, Self-Training, Reinforcement Learning, and Distillation

> This chapter builds on the likelihood and policy-gradient objectives in Chapter 11, the KL analysis in Chapter 12, and the group baselines in Chapter 15. We examine the complete training process by writing down the objective at each stage: when a model imitates data, when it optimizes its sampled behavior, when a student learns from a teacher, how RL-trained specialists are consolidated into one model, and how a model can teach itself with information available only during training. Research that constructs RL rewards from ordinary text is optional reading in Appendix E.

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

Taking $`q=q_{\mathrm{old}}`$ makes the bound tight at the old policy. The M-step raises the bound from that point, so the log acceptance rate rises at least to the new value of the bound.

This argument requires each step to be exact enough, or at least to improve its objective. Real procedures use finite samples, imperfect filters, limited optimization, and parameters shared across tasks, so validation must still check whether an SFT iteration improves overall success.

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

Here $`d_{\pi_{\mathrm{old}}}`$ is a frozen prefix distribution with an explicitly chosen weighting over positions. Routing teachers by domain avoids requiring a coding specialist to supervise an unrelated task. Averaging reverse KLs to several teachers at the *same* prefix instead favors a normalized geometric combination of their probabilities; matching an arithmetic mixture defines a different objective. Both operations combine output distributions, which is different from averaging model weights.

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
\qquad\text{(21.17)}
```

What does this coefficient measure? If the model's conditional probabilities are mutually consistent, meaning that they all come from one joint distribution, Bayes' rule gives

```math
\log\frac{q(a\mid s,z)}{p_{\mathrm{old}}(a\mid s)}
=\log\frac{P(z\mid s,a)}{P(z\mid s)}.
\qquad\text{(21.18)}
```

The right-hand side asks whether writing $`a`$ makes $`z`$ more likely or less likely than before. If $`z`$ is a reference solution, tokens that agree with it receive positive coefficients and tokens that depart from it receive negative ones. A single score shared by the whole response cannot tell which step deserves the credit; here every token has its own feedback. The conditional probabilities of a real model need not be consistent, so this interpretation is only approximate; in Example 21.3 it fails.

Methods differ first of all in the choice of $`z`$. OPSD uses a reference solution [16]. SDPO uses feedback from the environment, such as an error message, or another response in the group that succeeded [17]. They also differ in the divergence and in the teacher's parameters. SDPO defines its loss as a reverse KL, whose gradient is exactly the update with coefficient (21.17), and uses it in the coding experiments; where only right-or-wrong scores and no written feedback are available, it switches to a Jensen–Shannon divergence. Its teacher is a moving average of the student's parameters, so it follows the student slowly [17]. OPSD's main experiments compute a Jensen–Shannon divergence over the full vocabulary and keep the teacher fixed at the initial model [16].

How well this works depends on the model's ability. The OPSD authors compared several Qwen3 models on mathematics. At 4B and 8B the scores were close to GRPO's; at 1.7B they were slightly below. In one comparison at 4B, OPSD reached a similar score with one-eighth to one-twelfth as many generated tokens as GRPO [16]. With Qwen3-8B on LiveCodeBench v6, SDPO reached 48.8% against 41.2% for GRPO, but with Qwen2.5-1.5B it fell behind GRPO [17]. A model must be able to make use of $`z`$ before it can teach itself.

What does the student finally learn? It cannot see $`z`$, and one $`s`$ may go with different values of $`z`$. Average the teacher over $`z`$ and write $`\bar q(a\mid s)=\mathbb E_{z\mid s}[q(a\mid s,z)]`$. For a forward-KL loss, split $`\log(q/p_\theta)`$ into $`\log(q/\bar q)+\log(\bar q/p_\theta)`$ and take the expectation over $`z`$:

```math
\mathbb E_{z\mid s}D_{\mathrm{KL}}\bigl(q(\cdot\mid s,z)\Vert p_\theta\bigr)
=D_{\mathrm{KL}}\bigl(\bar q\Vert p_\theta\bigr)
+\mathbb E_{z\mid s}D_{\mathrm{KL}}\bigl(q(\cdot\mid s,z)\Vert\bar q\bigr).
\qquad\text{(21.19)}
```

The second term does not involve the student. With actions drawn from the teacher, it is the mutual information between the action and $`z`$ given $`s`$, and as long as the teacher is fixed, no amount of training the student reduces it. The best the student can do is make the first term zero, which means $`p_\theta=\bar q`$. With reverse KL, the student instead moves toward the normalized geometric combination of the teachers, as with several teachers in Section 21.4.4. If $`z`$ can be inferred from $`s`$, the mutual information is zero and the student can in principle match the teacher. If $`z`$ contains information absent from $`s`$, the averaged policy may be a poor one.

What happens to the student if the teacher satisfies (21.18)? Suppose that $`z`$ in training also follows that joint distribution. By the law of total probability, $`\bar q=\sum_zP(z\mid s)\,q(a\mid s,z)`$ then equals $`p_{\mathrm{old}}`$. Forward KL starts at its optimum and the student learns nothing; it can change the student only if the teacher, averaged over $`z`$, differs from it. Reverse KL behaves differently. Averaging the right-hand side of (21.18) over $`z`$ gives $`-D_{\mathrm{KL}}(P(z\mid s)\Vert P(z\mid s,a))\le0`$, so the more closely a token is tied to $`z`$, the lower its coefficient. Even with fully consistent probabilities, reverse KL therefore makes the student write fewer tokens that reveal $`z`$ and more that are unrelated to it.

### Example 21.3: The teacher need not query, but the student must

Return to the hidden obstacle of Chapter 19. One of the two middle cells is blocked, each with probability one half, and the student does not know which. It may go right first or down first and succeed half of the time, or it may query at a cost of 0.1 and then take the open route. Suppose that it always chooses correctly after a query, so querying has expected return $`0.9`$.

During training, tell the teacher which cell is blocked. The teacher naturally takes the open route directly; let its probabilities for the open route, the other route, and the query be $`(0.9,0.05,0.05)`$. The student starts from $`(0.2,0.2,0.6)`$ over right first, down first, and query. By the results above, forward KL takes the arithmetic mean of the teacher probabilities over the two positions of the obstacle, and reverse KL takes their normalized geometric mean:

| Policy | Right first | Down first | Query | Expected return |
|---|---:|---:|---:|---:|
| Before self-distillation | $`0.200`$ | $`0.200`$ | $`0.600`$ | $`0.740`$ |
| Optimal student under forward KL | $`0.475`$ | $`0.475`$ | $`0.050`$ | $`0.520`$ |
| Optimal student under reverse KL | $`0.447`$ | $`0.447`$ | $`0.105`$ | $`0.542`$ |

The teacher's own expected return is $`0.9+0.05\times0.9=0.945`$, yet a student that copies it sees its return fall from $`0.74`$ to $`0.52`$. The teacher rarely queries because it already knows the answer. The student copies the absence of a query without knowing the answer. The coefficient of the query action is $`\log(0.05/0.6)\approx-2.48`$, negative wherever the obstacle is. Equation (21.18) indeed fails here: under that formula the ratio would average to one over the two positions of the obstacle, so it could not be below one for both.

A related effect has been observed in training. Yang et al. used Qwen3-VL-8B for multimodal reasoning and found that a self-distilled model refers more and more often to a “reference solution” that it cannot see. Validation accuracy peaked within the first 10–20 steps and then declined [18]. They split the loss into the same two parts as (21.19) and pointed out that the gradient of a single sample also carries noise that varies with $`z`$ and disappears only when the mutual information is zero.

How can $`z`$ be used without leading the student astray? One option is to let the reward decide the direction and let $`z`$ adjust only the strength. With $`A`$ the group-relative advantage computed from rewards, RLSD sets the coefficient of each token to [18]

```math
\widetilde A_t=A\left[1-\omega+\omega\,\mathrm{clip}\left(
\left(\frac{q(a_t\mid s_t,z)}{p_{\mathrm{old}}(a_t\mid s_t)}\right)^{\mathrm{sgn}(A)},
1-\epsilon_w,\,1+\epsilon_w\right)\right],
\qquad\text{(21.20)}
```

where $`0\le\omega\le1`$ and $`0\lt\epsilon_w\lt1`$. The bracket is always positive, so $`\widetilde A_t`$ has the same sign as $`A`$. Every token of a successful response is reinforced, those that agree with $`z`$ more and those that do not less. Every token of a failed response is suppressed, those that agree with $`z`$ more lightly. In Example 21.3, take $`\omega=0.5`$ and $`\epsilon_w=0.2`$, and consider a response that queries and then succeeds, with $`A=1`$. The ratio $`0.05/0.6`$ for the query is clipped to $`0.8`$ and the coefficient is $`0.9`$, so the query is still encouraged. The paper starts $`\omega`$ at 0.5 and lowers it to zero over the first 50 steps. Averaged over five multimodal benchmarks, OPSD scored 52.49, GRPO 53.86, and RLSD 56.18 [18].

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
\qquad\text{(21.21)}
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

If the final RL stage gives successful routes scores $`(1,0.8)`$ because the second has an extra cost, the on-policy gradient at probabilities $`(2/3,1/3)`$ is

```math
g=\left(\frac23\left(1-\frac{14}{15}\right),
\frac13\left(\frac45-\frac{14}{15}\right)\right)
=\left(\frac{2}{45},-\frac{2}{45}\right).
\qquad\text{(21.22)}
```

This calculation uses a two-route policy after ideal filtering and ignores KL to isolate the reward effect. Success-only imitation preserves the sampled $`2:1`$ ratio; subsequent cost-sensitive RL can change it. This is one reason to alternate the two kinds of update.

### What would establish a stage's contribution?

A model report establishes which stages its authors used. Identifying how much each stage contributed also requires a controlled comparison: fix the initial checkpoint, task pool, generation budget, verifier, and final evaluation, and then compare filtered SFT, direct RL, and their combination. If task difficulty is re-filtered separately for each starting model, the intervention changes both initialization and data. If a stronger teacher supplies new demonstrations, their generation cost belongs to the pipeline budget.

Other models arrange the stages differently. Qwen3 proceeds through long-CoT cold start, reasoning RL, thinking-mode fusion, and general RL, with separate teacher-transfer paths for smaller models [15, Sections 4–5]. DeepSeek-V4 replaces its predecessor's final mixed-RL consolidation with multi-teacher OPD after specialist training; Kimi K3 and MiniMax M4 also disclose specialist-to-generalist OPD [11–13]. Section 21.4 explains the distribution-matching principle behind that change.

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
\qquad\text{(21.23)}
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

## 21.8 Summary

This chapter followed the complete training process, wrote down the objective at each stage, and compared three kinds of update: imitating data, optimizing a reward, and learning from a teacher. The contents are summarized as follows.

- Section 21.2 showed that keeping only accepted responses replaces the old policy with its distribution conditioned on acceptance. Fitting this distribution can raise the success rate, but it cannot supply a solution that the old policy never generates. For a single input, its gradient at the sampling snapshot has the same direction as the policy gradient. The two separate once the parameters have moved away.
- Section 21.3 used STaR and ReST to introduce the cycle of generating, filtering, and fitting again. An EM lower bound explained why the acceptance rate on a single task improves. With several tasks, different weightings correspond to different objectives, and average success need not rise with them.
- Sections 21.4.1 and 21.4.2 introduced two kinds of distillation signal: complete responses, and a token distribution at each position. In this way, a student can learn behavior that its teacher acquired through RL without undergoing RL itself.
- Sections 21.4.3 and 21.4.4 let the student generate the prefixes and asked the teacher for probabilities there, so the student also receives guidance in the states that follow its own mistakes. For fixed prefixes, on-policy sampling, and no clipping, the sampled-token log ratio gives an expected update equal to the negative gradient of the local reverse KL. This method can consolidate several RL-trained specialists into one model.
- Section 21.4.5 considered the case without a stronger teacher: a model that sees information available only during training can act as its own teacher. If this information cannot be inferred from the student's input, the averaged policy that the student learns may be worse than before. One remedy is to let the reward decide the direction of the update and let the extra information adjust only its strength.
- Section 21.5 returned to pretraining. It supplies the initial policy for post-training, and even the best verifier cannot reinforce a behavior that this policy never samples. A likelihood loss can be added to the reward objective to preserve existing language ability, but the two terms draw their samples from different sources.
- Section 21.6 used DeepSeek-R1 to show two things to look for when reading a training pipeline: which checkpoint generates the data at each step, and which checkpoint receives the update.
- Section 21.7 connected search with training. Search improves only the answer selected this time; the model changes only after the results enter training.

Chapters 11 through 20 discussed objectives, update methods, and data sources one at a time. This chapter placed them in a single training pipeline. Whether such a pipeline works, and how much each stage contributes, must be answered by experiments, which are the subject of the next two chapters.

## 21.9 Questions and answers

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

## 21.10 Exercises and solutions

### Exercise 21.1: Acceptance rate and accepted distribution

Apply acceptance probabilities $`(1,0.5,0)`$ to response probabilities $`(0.5,0.25,0.25)`$. Find the acceptance rate and accepted distribution.

**Solution.** $`Z=0.5+0.125=0.625`$, and the accepted distribution is $`(0.8,0.2,0)`$. Filtering changes the ratio between the two successful routes.

### Exercise 21.2: Task proportions in pooled data

Tasks A and B are initially equally common, with acceptance rates $`0.8`$ and $`0.2`$. Each receives the same number of generation attempts. What are their proportions in pooled accepted data?

**Solution.** The unnormalized masses are $`(0.4,0.1)`$, hence proportions $`(0.8,0.2)`$. Filtering changes the task marginal too.

### Exercise 21.3: Two teachers that disagree

At one fixed prefix, two equally weighted teachers have distributions $`(0.8,0.2)`$ and $`(0.2,0.8)`$. Find the student minimizing their average reverse KL. Does this justify querying every domain specialist for every task?

**Solution.** The unnormalized geometric combination is $`(0.4,0.4)`$, hence the optimum is $`(0.5,0.5)`$. The teachers disagree, and consolidation at this prefix cancels both preferences, so the answer is no. Domain routing is a separate objective that uses only the specialist appropriate to the task.

### Exercise 21.4: Clipping the distillation coefficients

In Example 21.2, clip each distillation coefficient to $`[-0.5,0.5]`$. Does the expected binary-logit update still equal the negative local reverse-KL gradient?

**Solution.** The coefficients become approximately $`(0.4700,-0.5)`$, giving $`0.25(0.4700+0.5)=0.2425`$, rather than $`0.3466`$. Clipping preserves the direction in this example but changes the size of the gradient; in general, the clipped estimate is biased.

### Exercise 21.5: Full gradient or local KL?

Someone calls on-policy distillation “full gradient descent on KL averaged over the visited-state distribution.” What must be checked?

**Solution.** Determine whether the update differentiates the visited-state distribution or only a local KL on fixed generated prefixes. Also check the sampling snapshot, whether the teacher is frozen, divergence direction, length weighting, and temperature.

### Exercise 21.6: The averaged teacher under two KL directions

At a prefix $`s`$, $`z`$ takes one of two values with equal probability, and the teacher's distributions over two actions are $`(0.8,0.2)`$ and $`(0.4,0.6)`$. Find the optimal student under forward KL and under reverse KL. How low can the forward-KL loss go?

**Solution.** Under forward KL it is the arithmetic mean $`(0.6,0.4)`$. Under reverse KL the unnormalized geometric mean is $`(\sqrt{0.32},\sqrt{0.12})\approx(0.5657,0.3464)`$, which normalizes to about $`(0.620,0.380)`$. The smallest loss is the second term of (21.19), the entropy of $`\bar q`$ minus the average entropy of the two teachers: $`0.6730-(0.5004+0.6730)/2\approx0.0863`$. The loss does not reach zero even when the student has learned all it can.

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

---

[Previous: Behavior Policies, Asynchronous Sampling, and Training Systems](20-offpolicy-and-systems.md) · [Contents](../README.md) · [Next: Checking Formulas with Finite Examples](22-finite-experiments.md)
