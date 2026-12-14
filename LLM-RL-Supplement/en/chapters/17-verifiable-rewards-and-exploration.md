# Chapter 17. Verifiable Rewards, Process Supervision, and Exploration

> Chapters 15 and 16 explained how a group of responses can be used to update a policy. We now ask where the reward comes from, what it establishes, and how useful learning signals can be obtained when successful responses are rare. This chapter distinguishes task verifiers, outcome reward models, and process reward models; derives Monte Carlo process labels and potential-based reward shaping; and explains the relationship among sampling, search, and parameter training.

## 17.1 From how to update to what to optimize

In the four-cell navigation task, the model generates a command sequence and a verifier executes it. The reward is $`1`$ if the agent stops at the goal and $`0`$ otherwise. There is no need for a human to rank every response or for a reward network to be trained first. Executable task rules provide the feedback.

Training with this kind of feedback is commonly called **reinforcement learning with verifiable rewards**, or **RLVR**. The name identifies a source of rewards. It does not select a unique optimizer: the same verifier can be used with REINFORCE, PPO, RLOO, or GRPO. The DeepSeek-R1 report describes rule-based reasoning rewards and distinguishes accuracy rewards from format rewards [1]. A format reward establishes compliance with an output interface, not correctness of the underlying answer.

Let the task specification define the desired success indicator

```math
R_\star(x,y)\in\{0,1\}.
```

The training program returns

```math
R(x,y)=C(x,y),\qquad
J_C(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta}[C(x,y)].
\qquad\text{(17.1)}
```

If $`C=R_\star`$, increasing $`J_C`$ improves success under that specification. If they differ, a policy-gradient algorithm may accurately optimize $`J_C`$ without improving $`\mathbb E[R_\star]`$. Correct optimization and a correct reward specification are separate requirements.

Verification is always relative to a stated criterion. Its scope should therefore be explicit.

| Feedback source | What it directly checks | Boundary of the conclusion |
|---|---|---|
| Numerical or symbolic answer comparison | Whether the parsed answer matches a reference or satisfies a specified relation | Parsing, equivalent forms, and tolerances must be defined |
| Program unit tests | Whether a program passes the supplied inputs and assertions | Passing finitely many tests does not prove correctness on all inputs |
| A formal proof checker | Whether a proof term is accepted by the chosen formal system | The formal statement and assumptions must correspond to the original problem |
| A simulator or rule executor | Whether executed instructions satisfy the environmental goal | The transition rules and goal define the meaning of success |
| A learned reward model | A prediction of a label or preference score | Prediction errors remain; the score is generally not a certificate |

The important model recipes combine these sources according to the task. DeepSeek-R1 uses checkable reasoning rewards and later broad alignment feedback [1]; QwQ-32B similarly moves from mathematics/code verification to a general RL stage [9]. Qwen3's general RL combines rule-based checks with model-based feedback, with or without reference answers [10]. A learned judge used to score an open answer remains a prediction system even when the training code calls its output a reward.

This chapter therefore gives most attention to reward validity, sparse success and the supply of learnable tasks. Process rewards and search explain important alternatives and failure modes; their presence here does not assert that flagship reasoning models universally use a PRM or MCTS during training. We begin with a fully executable grid task, where a reward mismatch can be calculated exactly, and then consider settings that require statistical prediction.

## 17.2 A verifier error can reverse the gradient

Consider two complete responses, both including STOP:

```math
y_{\mathrm{good}}=\texttt{D R STOP},\qquad
y_{\mathrm{bad}}=\texttt{R D U STOP}.
```

The first ends at $`(1,1)`$ and succeeds. The second visits the goal, moves upward, and stops at $`(0,1)`$, so it fails.

Now introduce a defective verifier that accepts any command text containing the consecutive fragment **R D**. Then

```math
(R_\star(y_{\mathrm{good}}),R_\star(y_{\mathrm{bad}}))=(1,0),
\qquad
(C(y_{\mathrm{good}}),C(y_{\mathrm{bad}}))=(0,1).
```

For this example only, define a softmax over these two candidates with equal initial probabilities. From Chapter 15,

```math
\frac{\partial J}{\partial z_i}=\pi_i(R_i-J).
```

Using the actual task reward gives

```math
\nabla_zJ_\star=(1/4,-1/4),
```

whereas using the defective verifier gives

```math
\nabla_zJ_C=(-1/4,1/4).
\qquad\text{(17.2)}
```

The two gradients point in opposite directions. Larger sample groups, lower estimator variance, and improved clipping cannot repair this objective mismatch. They may make the incorrect objective easier to optimize.

The example explains why answer parsing and task execution need explicit rules. A grid verifier should parse the entire command sequence, specify the treatment of illegal tokens and text after STOP, execute the transitions, and finally inspect the terminal position. Checking a keyword or an intermediate visit defines a different task.

In more complex settings, a reward model may favor verbosity, tests may omit difficult inputs, or an answer extractor may ignore part of an output. Policy updates change the response distribution and can make previously rare verifier weaknesses more frequent. Controlled reward-model overoptimization experiments demonstrate a separation between proxy and reference-model scores [7]. Their reference score is itself supplied by a model; these experiments do not establish a universal law for all real task outcomes.

## 17.3 Outcome supervision and process supervision

### 17.3.1 What an outcome reward model observes

An **outcome-supervised reward model**, or **ORM**, is trained using labels attached to complete responses. It may read the prompt and the whole reasoning trace; the defining property is the source of its label.

For a binary label $`d\in\lbrace 0,1\rbrace`$, let

```math
p_\psi(x,y)=\sigma(r_\psi(x,y))
```

and minimize

```math
\mathcal L_{\mathrm{ORM}}(\psi)
=-\mathbb E\left[d\log p_\psi+(1-d)\log(1-p_\psi)\right].
\qquad\text{(17.3)}
```

The trained probability predicts the outcome label. If a task verifier is cheap and accurate, running it directly is often easier to interpret. A predictive model can be useful when verification is expensive, only some examples have reference answers, or a success estimate is needed before a response is complete.

### 17.3.2 A process label needs a definition of correctness

Divide a response into $`M`$ reasoning steps, with step $`m`$ ending at token $`t_m`$. A **process-supervised reward model**, or **PRM**, predicts

```math
p_{\psi,m}
=p_\psi(d_m=1\mid x,a_{1:t_m}).
\qquad\text{(17.4)}
```

A binary teaching version uses a stepwise cross-entropy loss:

```math
\mathcal L_{\mathrm{PRM}}(\psi)
=-\mathbb E\left[
\sum_{m=1}^M
\left(d_m\log p_{\psi,m}+(1-d_m)\log(1-p_{\psi,m})\right)
\right].
\qquad\text{(17.5)}
```

Real annotation schemes can include multiple labels, such as correct, incorrect, and uncertain. The number of steps also varies between responses. Averaging over steps and averaging over responses introduce the same weighting issues studied in Chapter 16.

A process label can mean at least three different things: the current statement is logically valid, the step makes useful progress, or the current prefix has a high probability of being completed successfully. These properties need not coincide. Repeating the problem may be logically valid but unhelpful. A mistaken prefix may later be recognized and corrected.

The label definition must therefore precede the PRM loss. *Let's Verify Step by Step* compares reward models trained with outcome and process supervision, using a fixed generator and reward-based candidate selection; it explicitly does not improve the generator with RL [2]. *Math-Shepherd* studies automatic process labels and separately evaluates reranking and process-reward PPO [3]. An observed gain should be assigned to the component that was actually changed.

### 17.3.3 From step scores to a response score

A sequence of step scores requires an aggregation rule before it can rank complete responses or act as a terminal reward. Possible rules include

```math
S_{\mathrm{sum}}=\sum_m p_{\psi,m},\qquad
S_{\mathrm{min}}=\min_m p_{\psi,m},\qquad
S_{\mathrm{prod}}=\prod_m p_{\psi,m}.
\qquad\text{(17.6)}
```

Suppose every step receives score $`0.9`$. A two-step response has scores

```math
(S_{\mathrm{sum}},S_{\mathrm{min}},S_{\mathrm{prod}})
=(1.8,0.9,0.81),
```

while a five-step response has

```math
(4.5,0.9,0.59049).
```

The sum rewards additional positively scored steps, the product decreases with more such factors, and the minimum emphasizes the weakest step. These rules express different preferences.

A product has a probability interpretation only under an appropriate conditional model. If factor $`m`$ is the probability that step $`m`$ is correct conditional on all earlier steps being correct, the chain rule gives the probability that all steps are correct. Multiplying arbitrary marginal step probabilities does not provide that guarantee. For reasoning that includes correction, all written steps being correct is also different from the final answer being correct.

Alternatively, set $`r_{t_m}=p_{\psi,m}`$ at each step boundary and zero elsewhere, then calculate reward-to-go. This provides denser feedback, but its task objective is now the accumulated step score. Agreement with final task success must be assessed separately.

### 17.3.4 Using a generative verifier

A generative verifier produces an analysis before a score. Its output can contain a rubric assessment, a proof criticism or a comparison of answers. DeepSeekMath-V2 trains a proof generator with a learned verifier and separately checks the quality of the verifier's criticism [11]. DeepSeek-V4 also documents rubric-guided generative reward modeling for hard-to-verify tasks [12]. Chapter 12 explains the feedback-model training; here we ask how the resulting signal enters a reasoning loop.

Write the verifier's analysis as $`z_j\sim g_\psi(\cdot\mid x,y,\mathcal I)`$, where $`\mathcal I`$ is the evaluation rubric, and let $`s(z_j)`$ extract its score. With $`M`$ analyses one possible terminal reward is

```math
\widehat R_\psi(x,y)=\frac1M\sum_{j=1}^M s(z_j).
```

This is an illustrative aggregation rule, not a reconstruction of either model's exact scoring code. Independent draws from the same fixed verifier reduce Monte Carlo variance by a factor of $`M`$ relative to one draw. They do not remove a shared misconception. A longer criticism also does not prove that the stated error exists.

For example, a critic may reject **D R STOP** because it incorrectly requires R to precede D. Repeating that criticism consistently produces a confident wrong reward; executing the grid supplies the corrective evidence. For natural-language proofs the analogous check is harder, motivating independent assessment of both the proof and the criticism. Reward-model calibration and downstream policy evaluation are separate tasks in Chapter 21.

A textual criticism can additionally become an observation for the next agent turn, or information available to a teacher during distillation. Those uses change the information flow, and require the explicit learning objectives of Chapters 18 and 20. Merely saving a criticism alongside a scalar reward does not give the policy token-level supervision.

## 17.4 Constructing process labels by sampling continuations

This optional derivation explains why a continuation-success label estimates the value of a prefix under a specified policy. It is useful for reading process-supervision research; it is not a required ingredient of outcome-reward training.

---

**Derivation: Soft and hard labels from a fixed continuation policy**

Human review of every reasoning step can be expensive. Suppose final outcomes are automatically verifiable. Fix a continuation policy $`\mu`$, independently generate $`m`$ continuations from prefix $`s`$, and record terminal success indicators

```math
Z_1,\ldots,Z_m\in\{0,1\}.
```

The success probability under this particular continuation policy is

```math
q^\mu(s)=\Pr_\mu(R_\star=1\mid s).
```

A **soft label** uses the observed success fraction:

```math
\widehat q(s)=\frac1m\sum_{j=1}^m Z_j,\qquad
\mathbb E[\widehat q(s)\mid s]=q^\mu(s),\qquad
\mathrm{Var}[\widehat q(s)\mid s]
=\frac{q^\mu(s)(1-q^\mu(s))}{m}.
\qquad\text{(17.7)}
```

Linearity of expectation gives the mean. Independence is additionally needed for the displayed variance:

```math
\mathrm{Var}\left(\frac1m\sum_j Z_j\;\middle|\;s\right)
=\frac1{m^2}\sum_j\mathrm{Var}(Z_j\mid s)
=\frac{q^\mu(s)(1-q^\mu(s))}{m}.
```

With correlated continuations, the first equality includes the additional term

```math
\frac{2}{m^2}\sum_{j\lt k}\mathrm{Cov}(Z_j,Z_k\mid s).
```

Copying one continuation four times produces four records but retains the variance of one observation. Cached copies or shared random outcomes are not independent evidence.

These identities also assume a fixed continuation policy and accurate terminal labels. A **hard label** can instead indicate whether any continuation succeeds:

```math
d_{\mathrm{hard}}(s)=\mathbb1\left\{\sum_jZ_j>0\right\},
\qquad
\mathbb E[d_{\mathrm{hard}}(s)\mid s]
=1-(1-q^\mu(s))^m.
\qquad\text{(17.8)}
```

The hard label's distribution depends on both the continuation policy and the sample budget. For outcomes $`(1,1,0,0)`$, the soft label is $`1/2`$ and the hard label is $`1`$. If the true continuation success probability is $`0.1`$, the probability of a positive hard label is $`0.3439`$ with four trials and approximately $`0.8147`$ with sixteen.

Math-Shepherd uses these soft and hard estimation ideas [3]. In RL terms, a soft label estimates the value of the prefix under a particular continuation policy. With binary terminal rewards and $`\gamma=1`$, $`q^\mu(s)=V^\mu(s)`$. It does not directly certify the logical validity of the latest step: a weak continuation policy may fail from a correct prefix, while a stronger policy may repair an incorrect one.

As the policy changes, old process labels continue to describe the continuation policy that generated them. They may remain useful training data, but are not exact values of the new policy. Recording the completer version, refreshing data when appropriate, and checking labels against independently assessed steps make their meaning clearer.

---

A prefix value is an estimate of the remaining outcome, so using it as an immediate reward requires another decision. For example, let a fixed completer always finish the grid task successfully from each nonterminal prefix under consideration. Then every continuation label equals $`1`$, even if a prefix contains redundant boundary moves. Giving a reward of $`1`$ after every movement assigns total learned reward $`2`$ to **R D STOP** and $`4`$ to **R U D D STOP**, although both earn the same terminal success reward. The second response stays in place on U and on its final D. Perfect value labels have still introduced a length preference. The next section derives a way to use differences of a potential while preserving the original objective.

## 17.5 When does dense feedback preserve the objective?

A terminal reward arrives only after the response is finished. Dense feedback can help credit assignment, but arbitrary intermediate scores can change the optimal policy.

One reward transformation admits a direct analysis. For a fixed state potential $`\Phi(s)`$, define

```math
r'_t=r_t+\gamma\Phi(s_{t+1})-\Phi(s_t).
\qquad\text{(17.9)}
```

The discounted return along a trajectory of length $`T`$ is

```math
\begin{aligned}
G'_1
&=\sum_{t=1}^T\gamma^{t-1}r'_t\\
&=G_1+
\sum_{t=1}^T\left[\gamma^t\Phi(s_{t+1})
-\gamma^{t-1}\Phi(s_t)\right]\\
&=G_1-\Phi(s_1)+\gamma^T\Phi(s_{T+1}).
\end{aligned}
\qquad\text{(17.10)}
```

The intermediate terms cancel. If every terminal state has $`\Phi(s_{T+1})=0`$, all returns from the same initial state change by the action-independent constant $`-\Phi(s_1)`$. Their ranking is preserved. This is the mechanism of potential-based reward shaping [4]. In a finite-horizon task, remaining time can be included in the state when defining the potential.

The same cancellation from an intermediate state gives $`G'_t=G_t-\Phi(s_t)`$ under the zero-terminal-potential convention. At a fixed prefix, this subtracts an action-independent baseline from the return. This connects objective-preserving shaping with the baseline identity in Chapter 15. It does not make arbitrary clipped or normalized implementations identical.

### Worked example: Distance and the terminal boundary

In the four-cell grid, define the potential of a nonterminal state as the negative Manhattan distance to the goal. Define the potential of every state after STOP as zero. Let $`\gamma=1`$, and give task reward $`1`$ only when the response ends successfully.

For **R D STOP**, the potential sequence is

```math
(-2,-1,0,0).
```

The original rewards are $`(0,0,1)`$, so the shaped rewards are

```math
(0+1,\ 0+1,\ 1+0)=(1,1,1).
```

For **R STOP**, the potential sequence is

```math
(-2,-1,0).
```

The original rewards are $`(0,0)`$ and the shaped rewards are $`(1,1)`$. Thus the two returns change from $`(1,0)`$ to $`(3,2)`$, preserving their difference of $`1`$.

A positive shaping reward at unsuccessful termination is consistent with the construction. The entire trajectory return determines the objective.

If the failed terminal state incorrectly retains potential $`-1`$, its terminal contribution is no longer the same as that of successful termination. The preceding invariance argument no longer applies. This boundary condition includes any outcome that the task defines as terminal, such as budget exhaustion; an external collection truncation requires separate treatment.

For an external collection cut after $`k`$ actions while the task continues, keep the continuing state's potential. Under a fixed continuation policy, the shaped value is $`V'(s)=V(s)-\Phi(s)`$. Bootstrap with this shaped value:

```math
\begin{aligned}
\sum_{t=1}^{k}\gamma^{t-1}r'_t
+\gamma^k\bigl[V(s_{k+1})-\Phi(s_{k+1})\bigr]
&=\sum_{t=1}^{k}\gamma^{t-1}r_t
+\gamma^kV(s_{k+1})-\Phi(s_1).
\end{aligned}
```

The potential at the cut cancels against the bootstrap adjustment. Using the unshaped $`V(s_{k+1})`$ with shaped rewards would leave an extra $`\gamma^k\Phi(s_{k+1})`$ term. For example, cut **R D STOP** after R, with $`\gamma=1`$ and a continuation that certainly succeeds. Then $`V=1`$, $`\Phi=-1`$, and $`V'=2`$ at the cut. The first shaped reward is 1, giving target $`1+2=3`$, consistent with the full shaped return. A task that actually ends at this point instead uses its declared terminal reward and zero terminal potential.

Arbitrary PRM scores usually do not have the difference form in (17.9). Even valid shaping can interact with estimation error, clipping, finite samples, and step sizes. Preserving policy rankings does not mean that every parameter update is identical. If a learned value model provides the potential, freeze it during the update and handle terminal and truncated boundaries consistently.

## 17.6 Exploration with sparse success rewards

### 17.6.1 Finding a success and obtaining a mixed group

For a fixed prompt, suppose each independent response succeeds with probability $`p`$. The probability of finding at least one success in $`K`$ trials is

```math
P_{\mathrm{success}}=1-(1-p)^K.
\qquad\text{(17.11)}
```

This follows by taking the complement of the all-failure event. Shared search trees, deduplication, and adaptive changes to the sampling policy can violate the independent-identically-distributed assumption and require analysis of the actual joint distribution.

For a binary-reward group, the probability of observing both success and failure is

```math
P_{\mathrm{mixed}}=1-p^K-(1-p)^K.
\qquad\text{(17.12)}
```

For $`K\ge1`$, the all-success and all-failure events are disjoint. In particular, $`K=1`$ always gives zero probability of a mixed group; a within-prompt binary comparison requires at least two responses.

Equations (17.11) and (17.12) answer different questions. With $`p=0.5`$ and $`K=2`$, at least one response succeeds with probability $`0.75`$, but a mixed group occurs with probability $`0.5`$. An all-success group completes the task even though its group-relative task coefficients vanish.

When success is rare, larger groups improve discovery probability at additional generation and verification cost. With $`p=0.001`$ and $`K=32`$, the probability of any success is only about 3.15%. Most such groups provide no positive terminal example.

Failure to observe success in finitely many trials does not prove that every successful response has probability zero. Conversely, a nonzero probability can be too small to be useful within an available budget. Pretraining, supervised examples, curricula, prompts, and sampling rules all affect the trajectories that are practically accessible.

### 17.6.2 Temperature changes the behavior distribution

For logits $`z_a(s)`$, temperature sampling produces

```math
\mu_\tau(a\mid s)=
\frac{\exp(z_a(s)/\tau)}{\sum_b\exp(z_b(s)/\tau)}.
\qquad\text{(17.13)}
```

A larger temperature increases the sampling opportunity for some low-probability actions, but may also produce more invalid responses. Task success is not guaranteed to improve. Top $`p`$ or top $`k`$ filtering can additionally give some actions probability zero.

Training should record the actual behavior distribution. If responses are sampled from $`\mu_\tau`$ but untransformed $`\pi_{\mathrm{old}}`$ probabilities are used as the exact sampling probabilities, the claimed importance ratio is incorrect. If behavior excludes actions that remain possible under the target policy, observed samples alone cannot provide an unbiased importance estimate over the full target support. Chapter 19 develops this issue.

Entropy regularization can encourage a more dispersed action distribution. For a finite action set, its conditional value is

```math
H(\pi_\theta(\cdot\mid s))
=-\sum_a\pi_\theta(a\mid s)\log\pi_\theta(a\mid s).
```

High entropy measures dispersion, not the usefulness of the actions receiving probability. It can increase by assigning probability to meaningless tokens. Exploration should therefore be evaluated through valid trajectories, successful-task coverage, and computational cost.

### 17.6.3 Curricula and task coverage

The prompt distribution determines whether a group contains a useful comparison. The initial Qwen3 report selects reasoning tasks that are learnable, difficult and diverse [10]. Seed1.5-Thinking uses configurable logic-task generators and adjusts difficulty during training [13]. DeepSeek-V3.2 expands agent training through synthetic tasks and environments [14]. These reports motivate teaching task supply as a training decision alongside the optimizer; no particular curriculum acronym is required.

Consider extending the grid exercises to three difficulty bands: a one-move goal, the original two-move goal, and a larger grid with detours. Keep a fixed target evaluation set with all three bands. Suppose pilot rollouts estimate the current success probabilities as follows. For four independent responses per prompt, equation (17.12) gives:

| Band | Estimated success probability | Estimated mixed-group probability | Immediate teaching use |
|---|---:|---:|---|
| One-move goal | $`0.80`$ | $`0.5888`$ | Retain some tasks to preserve basic behavior |
| Two-move goal | $`0.30`$ | $`0.7518`$ | Many opportunities to compare success and failure |
| Larger grid with detours | $`0.01`$ | $`0.0394`$ | Most groups fail; explore, simplify or supply better initialization |

These are illustrative estimates, not properties of grid size. A curriculum can give the middle band more training probability while retaining coverage of the others. Let $`d_k`$ be an adaptive distribution after pilot round $`k`$, let $`d_{\mathrm{target}}`$ be the fixed target distribution, and choose $`0\lt\eta\lt1`$. Sample training tasks from

```math
q_k=(1-\eta)d_k+\eta d_{\mathrm{target}}.
```

The mixture gives every target task with nonzero target probability continued sampling opportunity. It does not make the gradient under $`q_k`$ equal to the target-distribution gradient. If optimizing that fixed target expectation is essential, importance weighting would additionally require known probabilities, common support and manageable variance. In many curricula the changing training distribution is intentional; fixed evaluation then measures whether the training choice transfers.

### Algorithm 17.1. A budgeted task curriculum

~~~text
Input: validated task generators by difficulty, fixed evaluation distribution,
       per-round generation budget, coverage mixture weight η

Repeat:
    Freeze the rollout policy for this round.
    Spend a bounded pilot budget on each difficulty band.
    Estimate success, mixed-group rate, invalid outputs, and evaluation cost.
    Increase adaptive mass on learnable bands with useful reward variation.
    Keep an explicit coverage floor through the target-distribution mixture.
    Generate and validate new tasks within the remaining budget.
    Collect complete response groups and apply the chosen RL update.
    Log task probabilities, difficulty, all rollout cost, and policy version.
    Evaluate the unchanged target set at fixed decoding budgets.
~~~

The thresholds and mixture above are a teaching construction, not a vendor's undisclosed scheduler. Pilot estimates can be noisy, so a single empty group should not cause permanent exclusion. Task validity, diversity and held-out evaluation are needed to detect a generator that makes easier but less useful problems. Costs include unsuccessful pilots and rejected tasks.

Dynamic sampling in Chapter 16 retains mixed groups from the current task source; a curriculum changes that source or its difficulty. Neither creates a successful trajectory for a task with genuinely zero success probability under the behavior policy. In that case, a stronger base policy, cold-start examples, a useful decomposition or richer feedback is needed. Chapter 20 explains how verified demonstrations and teacher trajectories provide such initialization, while Chapter 18 extends the task distribution to interactive environments.

## 17.7 Inference-time selection and tree search

**Best-of-N** generates $`N`$ complete responses and selects the highest-scoring one using a verifier or reward model. Its budget is spent generating and comparing candidates. With an accurate binary verifier, the probability that a correct candidate exists follows (17.11). With an imperfect scorer, the presence of a correct candidate does not guarantee its selection.

**Tree search** shares prefixes and uses intermediate evaluations to decide which branches receive additional computation. It therefore needs either an evaluation of an unfinished response or further completions from that prefix. The following educational version uses a PUCT selection rule adapted from the search method in AlphaGo Zero [5].

---

**Further discussion: Selection, expansion, evaluation, and backup in MCTS**

Let a state $`s`$ be a token prefix and an action $`a`$ be the next token. A full reasoning step can also be treated as an action, provided the candidate-step generation process and prior probabilities are specified. During search, policy and value-model parameters are fixed; only tree statistics change.

For each edge $`(s,a)`$, store

```math
P(s,a)=\pi_\theta(a\mid s),\qquad
N(s,a)=\text{visit count},
```

```math
W(s,a)=\text{sum of evaluations backed up through the edge},\qquad
Q(s,a)=\frac{W(s,a)}{N(s,a)}.
```

Set $`Q=0`$ for an unvisited edge. One simulation consists of four steps.

**1. Selection.** Starting from the root, repeatedly choose an action maximizing

```math
a^*=\arg\max_a\left[
Q(s,a)+c_{\mathrm{puct}}P(s,a)
\frac{\sqrt{\sum_bN(s,b)}}{1+N(s,a)}
\right],
\qquad\text{(17.14)}
```

until reaching an unexpanded or terminal node. The constant $`c_{\mathrm{puct}}>0`$ controls exploration. At any expanded node whose outgoing visit counts are all zero, choose a first edge with the largest prior probability, using a fixed rule to break ties. This convention applies both to the root and to newly expanded internal nodes.

**2. Expansion.** At a nonterminal leaf, create candidate actions and their priors. A language-model vocabulary can be large, so a practical search may expand only a subset. This restricts the branches available in that search.

**3. Evaluation.** At a terminal leaf, use the task verifier to obtain $`v`$. Otherwise, use $`V_\phi(s)`$ or the average terminal reward from additional completions. All evaluations must use a consistent scale.

**4. Backup.** Along the visited path, update each edge by

```math
N\leftarrow N+1,\qquad W\leftarrow W+v,\qquad Q\leftarrow W/N.
\qquad\text{(17.15)}
```

This is a single-agent, terminal-reward example with $`\gamma=1`$. The same outcome value is used at every depth. Alternating the sign, as in a two-player zero-sum game, would be inappropriate here.

**A numerical selection and backup.** Suppose the root has candidate actions R and D, with

```math
P_R=0.7,\quad P_D=0.3,\quad
N_R=9,\quad N_D=1,\quad
Q_R=0.5,\quad Q_D=0.6,
```

and $`c_{\mathrm{puct}}=1`$. Their selection scores are

```math
0.5+0.7\frac{\sqrt{10}}{10}\approx0.7214
```

and

```math
0.6+0.3\frac{\sqrt{10}}2\approx1.0743.
```

The next simulation therefore chooses D. If its backed-up value is $`v=1`$, then $`W_D`$ changes from $`0.6`$ to $`1.6`$ and $`N_D`$ from $`1`$ to $`2`$, giving $`Q_D=0.8`$. The tree's estimate changes; the policy parameter $`\theta`$ does not.

After the simulation budget is exhausted, one common decision rule chooses the root action with the most visits. Another samples according to

```math
\pi_{\mathrm{search}}(a\mid s)\propto
N(s,a)^{1/\tau_{\mathrm{search}}}.
```

The search distribution generally differs from the original model distribution. Visit counts, original policy probabilities, and neural-network parameters are distinct quantities.

---

MCTS can concentrate computation on promising prefixes, but can also repeatedly pursue branches that a value model overestimates. Branching factor, prefix-evaluation cost, recoverable mistakes, and step boundaries all matter. Whether search improves on best-of-N at equal cost is an empirical question.

Neither best-of-N nor MCTS automatically updates a fixed model's weights. Training begins when selected responses are used for SFT, or when search trajectories, outcomes, and distributions are used in a specified RL update. Search data follow an altered behavior distribution and should not be presented as independent samples from the unmodified model. Chapter 20 examines the resulting filtering and distillation loops.

## 17.8 A complete RLVR training interface

The essential interface connects generation, verification, signal construction, and updating. The following example uses terminal binary rewards and grouped sampling without prescribing a unique optimizer.

~~~text
Input: training distribution D, policy πθ, precisely specified verifier C,
       group size K, generation budget, optimizer objective,
       independent evaluation tasks

Repeat:
    Freeze the sampling snapshot πold.
    Specify temperature, truncation rules, and actual behavior distribution μ.
    Sample tasks x from D.

    For each x:
        Generate K responses using μ.
        Store sampling probabilities, termination flags, and lengths.
        Parse each full response and run C.
        Store outcomes and inspectable verification records.
        Construct returns, baselines, or group-relative coefficients
        using the chosen optimizer.
        If a PRM is used, specify whether it provides a terminal score,
        step rewards, or a potential.

    Freeze the rewards, coefficients, and sampling probabilities used
    in this update.
    Update θ using the defined ratios, clipping, and normalization.
    Periodically evaluate independent tasks under fixed decoding budgets.
    Compare task success, training reward, length, and verifier failures.

Output: trained policy and an explicit inference sampling/search configuration
~~~

Reaching a generation limit differs from generating EOS. Depending on the task, the former is a failure, an unfinished attempt, or an external truncation. Masks should implement the declared rule. A group with zero task reward may still contribute through KL, entropy, or process-reward terms.

Evaluation should distinguish single-response success, the existence of a correct candidate within a fixed budget, and the probability that the actual scorer selects a correct answer. Changing the number of candidates changes the compute budget of the latter two measurements. Chapter 21 derives the finite-sample pass@k estimator used in code-generation evaluation [6].

An increase in single-response accuracy is also distinct from greater coverage at a large sampling budget. Studies of RLVR have compared both measurements before and after training [8]. Their conclusions depend on the models, tasks, and budgets tested and do not prove a universal claim that RL can never produce new capabilities.

## 17.9 Questions and answers

**Question 1. Is a reference answer enough to enable RLVR?**

A usable setup also needs answer extraction, an equivalence criterion, and a learning signal that can be observed within the sampling budget. If every generated response fails, the reward may be well defined but still offer little guidance. Curricula, continuation feedback, and exploration address this additional difficulty.

**Question 2. Is process feedback always preferable to outcome feedback?**

Denser feedback can locate errors more precisely, but may introduce ambiguous step definitions, annotation noise, and length preferences. A comparison should control the data and compute budget and state where the PRM is used.

**Question 3. Is maximum-likelihood training on correct filtered responses a policy-gradient method?**

It is a way to use generated data, but its loss is not automatically REINFORCE or PPO. The relationship depends on selection probabilities, sample weights, and gradient formulas. Chapter 20 develops this connection.

**Question 4. Does backing up values in MCTS train the value network?**

No. Equation (17.15) modifies tree statistics. Training $`V_\phi`$ additionally requires targets, a loss, and an optimization step on $`\phi`$.

## 17.10 Exercises and solutions

### Exercise 17.1. Verifier acceptance and the actual objective

Let the true success probability be $`p`$. A verifier accepts successful responses with probability $`\alpha`$ and failed responses with probability $`\eta`$. Assume these conditional probabilities remain fixed as the policy changes. Calculate the expected verifier reward and determine when improving it agrees with improving true success.

**Solution.**

```math
\mathbb E[C]=\alpha p+\eta(1-p)
=\eta+(\alpha-\eta)p.
```

It increases with $`p`$ when $`\alpha>\eta`$, is uninformative about $`p`$ when they are equal, and decreases with $`p`$ when $`\alpha\lt\eta`$. In practice, policy changes can alter the composition of both successful and failed responses, so the fixed-rate assumption must be checked.

### Exercise 17.2. Interpreting a hard process label

A fixed continuation policy succeeds from a prefix with probability $`q=0.2`$. Generate five independent continuations. Calculate the soft label's mean and variance and the probability that the hard label is $`1`$.

**Solution.** The soft mean is $`0.2`$ and its variance is $`0.2\times0.8/5=0.032`$. The probability of a positive hard label is $`1-0.8^5=0.67232`$. The hard label's expectation does not estimate $`q`$ itself.

### Exercise 17.3. The terminal potential

Two trajectories start from the same state, have length $`3`$, and have original returns $`1`$ and $`0`$. Let $`\gamma=1`$, initial potential $`0`$, and terminal potentials $`0`$ and $`2`$. Calculate the shaped returns.

**Solution.** Equation (17.10) gives returns $`1`$ and $`2`$, reversing their ranking. The potential-difference form alone is insufficient; the terminal boundary is part of the invariance conditions.

### Exercise 17.4. Discovery and mixed-group probabilities

For $`p=0.1`$ and $`K=4`$, compare the probability of at least one success with the probability of a mixed group.

**Solution.** They are $`1-0.9^4=0.3439`$ and $`1-0.1^4-0.9^4=0.3438`$. Their difference, $`0.0001`$, is the probability that all four responses succeed.

### Exercise 17.5. Search and parameter learning

Run MCTS twice on the same fixed model, using more simulations in the second run, and observe higher task success. Does this show that the model's single-response policy has improved? What changes if the selected search responses are used for SFT before single-response accuracy is measured again?

**Solution.** The first comparison concerns the fixed model and its search system at different budgets. It establishes no change in weights or the original policy. The second procedure includes parameter training and can test whether the resulting single-response policy improves. It still requires fixed decoding conditions and independent evaluation tasks.

## References

1. DeepSeek-AI et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature, 2025, “DeepSeek-R1” and Methods “Reward design”. Rule-based reasoning rewards, broad alignment and staged training. [Published paper](https://www.nature.com/articles/s41586-025-09422-z).
2. Lightman et al. *Let's Verify Step by Step*. ICLR 2024. The fixed-generator, reward-model comparison is distinct from policy RL. [Published paper](https://openreview.net/forum?id=v8L0pN6EOi); [versioned technical text](https://arxiv.org/html/2305.20050v1).
3. Wang et al. *Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations*. ACL 2024, pp. 9426–9439, DOI: 10.18653/v1/2024.acl-long.510. [Published paper](https://aclanthology.org/2024.acl-long.510/). The automatic-label definitions and the separate reranking and process-PPO procedures were also checked against arXiv:2312.08935v2, 28 December 2023, Sections 3.3–3.5: [versioned preprint](https://arxiv.org/html/2312.08935v2). These links identify versions of the same work.
4. Ng, A. Y., Harada, D., and Russell, S. *Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping*. ICML, 1999. [Author-hosted paper](https://aima.cs.berkeley.edu/~russell/papers/icml99-shaping.pdf). The finite-horizon calculation here explicitly supplies the terminal conditions.
5. Silver et al. *Mastering the Game of Go without Human Knowledge*. Nature **550**, 354–359, 2017. [DOI](https://doi.org/10.1038/nature24270) and [accessible paper copy](https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf). The Methods section describes PUCT and backup. Our text-prefix example is a single-agent adaptation, not the complete Go training procedure.
6. Chen et al. *Evaluating Large Language Models Trained on Code*. arXiv:2107.03374v2, 2021, Section 2.1 and Appendix A. Source of the pass@k estimator developed in Chapter 21. [Versioned paper](https://arxiv.org/html/2107.03374v2).
7. Gao, L., Schulman, J., and Hilton, J. *Scaling Laws for Reward Model Overoptimization*. ICML 2023. Controlled proxy- and reference-model experiments using PPO and best-of-N. [Published paper](https://proceedings.mlr.press/v202/gao23h.html).
8. Yue et al. *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*. arXiv:2504.13837v4, 23 October 2025. Empirical comparisons of reasoning coverage at different sampling budgets. [Versioned paper](https://arxiv.org/html/2504.13837v4).

9. Qwen Team. *QwQ-32B: Embracing the Power of Reinforcement Learning*. 6 March 2025, “Reinforcement Learning”. Verifiable reasoning feedback followed by general RL; the article does not specify its optimizer. [Official article](https://qwenlm.github.io/blog/qwq-32b/).
10. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1, 2025, Sections 4.1–4.4. Learnable reasoning-task selection and general reward sources. [Official technical report](https://arxiv.org/html/2505.09388v1).
11. Shao et al. *DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning*. arXiv:2511.22570v1, 2025, Sections 2.1–2.3. Verifier, meta-verification and proof-generation training. [Original paper](https://arxiv.org/html/2511.22570v1).
12. DeepSeek-AI. *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. arXiv:2606.19348v1, 2026, Section 5.1.1, “Generative Reward Model”. Actual rubric-guided generative-feedback use. [Official technical report](https://arxiv.org/html/2606.19348v1).
13. ByteDance Seed. *Seed1.5-Thinking: Advancing Superb Reasoning Models with Reinforcement Learning*. arXiv:2504.13914v3, 2025, Section 2.1.1, “Logical Puzzle Data”. Configurable tasks and difficulty adjustment. [Official technical report](https://arxiv.org/html/2504.13914v3).
14. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.2.3. Agent-task synthesis as a source of RL experience. [Official technical report](https://arxiv.org/html/2512.02556v1).

The four-cell verifier counterexample, process-label probability calculations, shaping example, and PUCT arithmetic are independent teaching examples. Binary ORM/PRM losses and the single-agent search procedure are explicitly simplified models. The curriculum, mixture and generative-verifier averaging example are also teaching constructions, with their assumptions stated explicitly. The cited sources were checked on 14 December 2026 (Australia/Sydney).

---

[Previous: Objectives and Stability for Long Responses](16-stable-reasoning-optimization.md) · [Contents](../README.md) · [Next: Reinforcement Learning for Multi-turn Tool Agents](18-multiturn-agent-rl.md)
