# Chapter 17: Verifiable Rewards, Process Supervision, and Exploration

> Chapters 15 and 16 explained how to update a policy once we have a group of responses and their rewards. This chapter turns to the rewards themselves. Where do they come from? What happens when they are wrong? Should we look only at the final result or also at the intermediate process? When does dense feedback leave the original objective unchanged? What can be done when successful responses are rare? We then separate inference-time search from parameter training, write out a complete training procedure, and end with how to detect and limit the exploitation of reward loopholes during training.

## 17.1 From how to update to what to optimize

Return to the four-cell navigation task. The model generates a command sequence and a verifier executes it. The reward is $`1`$ if the agent stops at the goal and $`0`$ otherwise. No human has to rank the responses and no reward model has to be trained first: the task rules themselves provide the feedback.

Training with this kind of feedback is commonly called **reinforcement learning with verifiable rewards**, or **RLVR**. The name identifies the source of the reward and leaves the optimizer open: the same verifier can be used with REINFORCE, PPO, RLOO, or GRPO. DeepSeek-R1, for example, scores reasoning tasks with rules and distinguishes accuracy rewards from format rewards [1]. A format reward checks only compliance with an output interface; whether the answer is right is the job of the accuracy reward.

Does a higher reward then mean a higher success rate? Write the two quantities separately. Let the task specification define the desired success indicator

```math
R_\star(x,y)\in\{0,1\}.
```

while the training program returns

```math
R(x,y)=C(x,y),\qquad
J_C(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta}[C(x,y)].
\qquad\text{(17.1)}
```

If $`C=R_\star`$, increasing $`J_C`$ improves success under that specification. If they differ, a policy-gradient algorithm may accurately optimize $`J_C`$ without improving $`\mathbb E[R_\star]`$. Correct optimization and a correct reward are separate requirements.

“Verifiable” is also always relative to a stated criterion. Before using a source of feedback, we should know what it checks and what it leaves unchecked.

| Feedback source | What it directly checks | What to keep in mind |
|---|---|---|
| Numerical or symbolic answer comparison | Whether the parsed answer matches a reference or satisfies a specified relation | Parsing, equivalent forms, and tolerances must be defined |
| Program unit tests | Whether a program passes the supplied inputs and assertions | Only the tested inputs are covered; errors may remain on the others |
| A formal proof checker | Whether a proof term is accepted by the chosen formal system | The formal statement and assumptions must correspond to the original problem |
| A simulator or rule executor | Whether executed instructions satisfy the environmental goal | The transition rules and goal define the meaning of success |
| A learned reward model | A prediction of a label or preference score | Predictions have errors; treat the score as an estimate |

Training recipes combine these sources according to the task. DeepSeek-R1 begins with checkable reasoning rewards and later adds broader alignment feedback [1]; QwQ-32B similarly moves from mathematics and code verification to a general RL stage [9]. Qwen3's general RL combines rule-based checks with model-based feedback, some of it with reference answers and some without [10].

The first four sources in the table apply rules and the last makes a prediction, but the same questions follow for all of them. Section 17.2 asks where training goes when the reward is wrong. Sections 17.3 and 17.4 compare supervision of the outcome with supervision of the process. Section 17.5 asks how intermediate rewards can be added without changing the original objective. Section 17.6 deals with rare success, when almost every reward is zero, and Section 17.7 separates inference-time search from parameter training. After Section 17.8 writes out the complete procedure, Section 17.9 returns to faulty rewards and asks how reward hacking can be detected and limited during training. We begin with the grid task because its rules are fully executable, so the consequence of a wrong reward can be calculated exactly.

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

What happens if we train with it? For this example only, define a softmax over the two candidates with equal initial probabilities. From Chapter 15,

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

The two gradients point in opposite directions. Larger sample groups, lower estimator variance, and improved clipping cannot repair this mismatch; they may even make the wrong objective easier to optimize.

The fault lies in the verification rule, so answer parsing and task execution both need explicit rules. A grid verifier should parse the entire command sequence, specify the treatment of illegal tokens and text after STOP, execute the transitions, and finally inspect the terminal position. Checking only a keyword or an intermediate visit defines a different task.

In more complex settings the error is often less visible. A reward model may favor verbosity, tests may omit difficult inputs, or an answer extractor may read only part of an output. Policy updates also change the response distribution, so a weakness that was rarely triggered can become frequent. Controlled reward-model overoptimization experiments observe a widening gap between proxy scores and reference scores [7]; the reference score there is itself supplied by a model.

## 17.3 Outcome supervision and process supervision

Some tasks have no cheap and accurate verifier, so a model must be trained to predict how good a response is. The first decision is where to attach the labels: to the final outcome or to the intermediate steps.

### 17.3.1 What an outcome reward model observes

An **outcome-supervised reward model**, or **ORM**, is trained using labels attached to complete responses. It may read the prompt and the whole reasoning trace; it is called outcome-supervised because its label comes from the final result.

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

The trained probability predicts the outcome label. If a task verifier is cheap and accurate, running it directly is simpler and easier to interpret. A predictive model becomes useful when verification is expensive, only some examples have reference answers, or a success estimate is needed before a response is complete.

### 17.3.2 A process label needs a definition of correctness

An outcome label gives one number at the end. To learn which step went wrong, the labels must be attached to steps. Divide a response into $`M`$ reasoning steps, with step $`m`$ ending at token $`t_m`$. A **process-supervised reward model**, or **PRM**, predicts

```math
p_{\psi,m}
=p_\psi(d_m=1\mid x,a_{1:t_m}).
\qquad\text{(17.4)}
```

With binary labels, the loss is a stepwise cross-entropy:

```math
\mathcal L_{\mathrm{PRM}}(\psi)
=-\mathbb E\left[
\sum_{m=1}^M
\left(d_m\log p_{\psi,m}+(1-d_m)\log(1-p_{\psi,m})\right)
\right].
\qquad\text{(17.5)}
```

Real annotation schemes can include multiple labels, such as correct, incorrect, and uncertain. The number of steps also varies between responses. Averaging over steps and averaging over responses introduce the same weighting issues studied in Chapter 16.

The loss is easy to write; the harder part is saying what a “correct step” means. It can mean at least three different things: the current statement is logically valid, the step makes useful progress, or the current prefix has a high probability of eventually succeeding. These properties need not coincide. Repeating the problem is logically valid but makes no progress. A mistaken prefix may later be recognized and corrected.

The label definition must therefore come before the PRM loss. *Let's Verify Step by Step* compares reward models trained with outcome and process supervision: the generator is fixed, the reward model selects among its candidates, and the generator is not updated with RL [2]. *Math-Shepherd* studies automatic process labels and separately evaluates reranking and process-reward PPO [3]. When reading such results, ask whether the gain comes from the reward model, from inference-time selection, or from the policy itself.

### 17.3.3 From step scores to a response score

A PRM produces a sequence of step scores, whereas ranking responses or assigning a terminal reward needs a single number. Common aggregation rules include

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

The sum rewards additional steps, the product decreases with more steps, and the minimum looks only at the weakest step. Choosing a rule means choosing a preference.

The product looks like the probability that every step is correct, but that reading has a condition: factor $`m`$ must be the probability that step $`m`$ is correct given that all earlier steps are correct. Only then does the chain rule apply. Multiplying marginal step probabilities generally gives a different quantity. For reasoning that corrects itself, having every written step correct is also different from having a correct final answer.

Another option is not to aggregate: set $`r_{t_m}=p_{\psi,m}`$ at each step boundary and zero elsewhere, then calculate reward-to-go. The feedback is denser, but the objective is now the accumulated step score. Its agreement with final task success must be assessed separately.

### 17.3.4 Using a generative verifier

The reward models above output a score directly. A generative verifier first writes an analysis and then gives a score; the analysis can be a rubric assessment, a criticism of a proof, or a comparison of answers. DeepSeekMath-V2 trains a proof generator with a learned verifier and separately checks the quality of the verifier's criticism [11]. DeepSeek-V4 also uses rubric-guided generative reward modeling for hard-to-verify tasks [12]. Chapter 12 explains how such models are trained; here we ask how their output becomes a reward.

Write the verifier's analysis as $`z_j\sim g_\psi(\cdot\mid x,y,\mathcal I)`$, where $`\mathcal I`$ is the evaluation rubric, and let $`s(z_j)`$ extract its score. With $`M`$ analyses, the simplest terminal reward is their average:

```math
\widehat R_\psi(x,y)=\frac1M\sum_{j=1}^M s(z_j).
```

With independent draws from the same fixed verifier, the Monte Carlo variance of the average is $`1/M`$ of that of one draw. Averaging reduces only random fluctuation. It leaves in place any misconception shared by all the analyses, and a longer criticism does not make the alleged error real.

For example, a critic may reject **D R STOP** because it wrongly believes that R must precede D. If it repeats that criticism every time, the result is a very stable wrong reward. In the grid task, executing the commands exposes the mistake. Natural-language proofs offer no such convenient check, so the proof and the criticism need separate assessment. Chapter 22 returns to the distinction between reward-model calibration and downstream policy evaluation.

Textual criticism has other uses. It can become an observation for the next agent turn, or information available to a teacher during distillation. Those uses change the information flow, and their learning objectives appear in Chapters 18 and 20. Merely saving a criticism alongside a scalar reward does not give the policy token-level supervision.

## 17.4 Constructing process labels from continuations

Where do process labels come from? Human review of every reasoning step is expensive. If final answers can be verified automatically, there is a cheaper way: fix a policy that writes continuations, generate several from a given prefix, and score the prefix by the fraction that succeed.

This fraction estimates the success rate of that continuation policy from the current prefix, that is, the value of the prefix. The optional part below derives its mean and variance. Training with outcome rewards alone does not need these derivations, and they can be skipped on a first reading.

---

**Optional: Soft and hard labels from a fixed continuation policy**

Fix a continuation policy $`\mu`$, independently generate $`m`$ continuations from prefix $`s`$, and record whether each one succeeds:

```math
Z_1,\ldots,Z_m\in\{0,1\}.
```

The success probability under this continuation policy is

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

Linearity of expectation gives the mean. The variance also uses the independence of the continuations:

```math
\mathrm{Var}\left(\frac1m\sum_j Z_j\;\middle|\;s\right)
=\frac1{m^2}\sum_j\mathrm{Var}(Z_j\mid s)
=\frac{q^\mu(s)(1-q^\mu(s))}{m}.
```

With correlated continuations, the first equality includes the additional term

```math
\frac{2}{m^2}\sum_{j\lt k}\mathrm{Cov}(Z_j,Z_k\mid s).
```

Copying one continuation four times produces four records but retains the variance of one observation. Cached copies or shared random outcomes should not be counted as independent samples.

These identities also assume a fixed continuation policy and accurate terminal labels. A **hard label** asks a different question: does at least one continuation succeed?

```math
d_{\mathrm{hard}}(s)=\mathbb1\left\{\sum_jZ_j>0\right\},
\qquad
\mathbb E[d_{\mathrm{hard}}(s)\mid s]
=1-(1-q^\mu(s))^m.
\qquad\text{(17.8)}
```

The hard label depends on both the continuation policy and the number of samples. For outcomes $`(1,1,0,0)`$, the soft label is $`1/2`$ and the hard label is $`1`$. If the true continuation success probability is $`0.1`$, the probability of a positive hard label is $`0.3439`$ with four continuations and approximately $`0.8147`$ with sixteen.

Math-Shepherd uses both kinds of estimate [3]. In RL terms, with binary terminal rewards and $`\gamma=1`$, $`q^\mu(s)=V^\mu(s)`$, so a soft label estimates the value of the prefix under the continuation policy $`\mu`$. It answers whether success can be reached from here, which differs from whether the latest step is logically valid: a weak continuation policy may fail from a correct prefix, while a stronger one may repair an incorrect prefix.

As the policy changes during training, old labels continue to describe the continuation policy that generated them. They can remain useful training data, but for the new policy they are only approximate values. Record the version of the continuation model, refresh the data when appropriate, and check the labels against independently assessed steps.

---

Can the value of a prefix be used directly as the immediate reward of each step? A small calculation shows the problem. Let a fixed continuation model succeed from every nonterminal prefix under consideration. Then every label equals $`1`$, even for prefixes that contain wasted boundary moves. A reward of $`1`$ after every movement gives **R D STOP** a total of $`2`$ and **R U D D STOP** a total of $`4`$, although the U and the final D of the latter leave the position unchanged. Both earn the same terminal success reward and the value labels are perfectly accurate, yet adding them up has introduced a preference for length.

The reason is that a value describes everything that follows from the current point, so adding it at every step counts the same success repeatedly. The next section shows that using differences between adjacent states gives dense feedback without changing the original objective.

## 17.5 When does dense feedback preserve the objective?

A terminal reward arrives only after the response is finished, so earlier actions receive little guidance. Intermediate rewards can help credit assignment, but arbitrary ones can change the optimal policy, as the previous section showed. Is there a safe way to add them?

For a fixed state potential $`\Phi(s)`$, change the reward to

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

The intermediate terms cancel, leaving only the two ends. If every terminal state has $`\Phi(s_{T+1})=0`$, all returns from the same initial state change by the same action-independent constant $`-\Phi(s_1)`$, and their ranking is preserved. This is potential-based reward shaping [4]. In a finite-horizon task, a potential that depends on the remaining time can include that time in the state.

The idea is the same as the baseline in Chapter 15. Cancellation from an intermediate state gives $`G'_t=G_t-\Phi(s_t)`$ when the terminal potential is zero. At a fixed prefix, shaping therefore subtracts an action-independent baseline from the return. With clipping or normalization in the implementation, the actual updates can still differ.

### Example: Distance and the terminal boundary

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

The failed trajectory also receives a positive shaping reward at termination. This is consistent: the objective is determined by the return of the whole trajectory.

If the failed terminal state incorrectly retains potential $`-1`$, its terminal contribution differs from that of successful termination and the argument above no longer applies. Every outcome that the task defines as terminal, including budget exhaustion, should have zero terminal potential.

Truncation by an external collector is different: the task continues, and sampling merely stopped after $`k`$ actions. Keep the potential of the state at the cut. Under a fixed continuation policy, the shaped value is $`V'(s)=V(s)-\Phi(s)`$. Bootstrap with it:

```math
\begin{aligned}
\sum_{t=1}^{k}\gamma^{t-1}r'_t
+\gamma^k\bigl[V(s_{k+1})-\Phi(s_{k+1})\bigr]
&=\sum_{t=1}^{k}\gamma^{t-1}r_t
+\gamma^kV(s_{k+1})-\Phi(s_1).
\end{aligned}
```

The potential at the cut cancels against the bootstrap adjustment. Using the unshaped $`V(s_{k+1})`$ with shaped rewards would leave an extra $`\gamma^k\Phi(s_{k+1})`$ term. For example, cut **R D STOP** after R, with $`\gamma=1`$ and a continuation that certainly succeeds. Then $`V=1`$, $`\Phi=-1`$, and $`V'=2`$ at the cut. The first shaped reward is 1, giving target $`1+2=3`$, consistent with the full shaped return. A task that actually ends at this point instead uses its declared terminal reward and zero terminal potential.

General PRM scores do not have the difference form in (17.9), so the conclusion above does not cover them. Even with the right form, individual parameter updates may differ with and without shaping when samples are finite and estimates have errors; what is preserved is the ranking of policies. If a learned value model provides the potential, freeze it during the update and treat termination and truncation separately as above.

## 17.6 Exploration with sparse success rewards

So far we have asked how the reward should be defined. Even with an accurate reward, a model learns little if almost every sampled response fails. What can be done then?

### 17.6.1 Finding a success and obtaining a mixed group

First calculate how hard the problem is. For a fixed prompt, suppose each independent response succeeds with probability $`p`$. The probability of finding at least one success in $`K`$ trials is

```math
P_{\mathrm{success}}=1-(1-p)^K.
\qquad\text{(17.11)}
```

This follows by taking the complement of the all-failure event. Shared search trees, deduplication, and changes to the policy during sampling can violate the independent-identically-distributed assumption and require the actual joint distribution.

Methods that compare responses within a group also need both success and failure in the group. For binary rewards this has probability

```math
P_{\mathrm{mixed}}=1-p^K-(1-p)^K.
\qquad\text{(17.12)}
```

For $`K\ge1`$, the all-success and all-failure events are disjoint. In particular, $`K=1`$ always gives zero probability of a mixed group; a within-prompt binary comparison requires at least two responses.

Equations (17.11) and (17.12) answer different questions: the first asks whether a correct answer can be found, the second whether the group offers a contrast. With $`p=0.5`$ and $`K=2`$, at least one response succeeds with probability $`0.75`$, but a mixed group occurs with probability only $`0.5`$. An all-success group has completed the task even though its group-relative task coefficients vanish.

When success is rare, larger groups improve the chance of discovery at additional generation and verification cost. With $`p=0.001`$ and $`K=32`$, the probability of any success is still only about 3.15%, and most groups contain no successful example at all.

When no success is seen in a finite sample, the probability may truly be zero, or it may just be too small for the available budget. Pretraining, supervised examples, curricula, prompts, and sampling rules all affect which trajectories are practically accessible. We look at two of these: the sampling temperature and the task distribution.

### 17.6.2 Temperature changes the behavior distribution

For logits $`z_a(s)`$, temperature sampling produces

```math
\mu_\tau(a\mid s)=
\frac{\exp(z_a(s)/\tau)}{\sum_b\exp(z_b(s)/\tau)}.
\qquad\text{(17.13)}
```

A larger temperature makes some low-probability actions easier to sample but may also produce more invalid responses, so task success need not improve. Top $`p`$ or top $`k`$ filtering can additionally give some actions probability zero.

Training should therefore record the actual behavior distribution. If responses are sampled from $`\mu_\tau`$ but untransformed $`\pi_{\mathrm{old}}`$ probabilities are used as the sampling probabilities, the importance ratio is incorrect. If behavior excludes actions that remain possible under the target policy, observed samples alone cannot provide an unbiased importance estimate over the full target support. Chapter 19 develops this issue.

Entropy regularization is another common choice. It encourages a more dispersed action distribution. For a finite action set, the conditional entropy is

```math
H(\pi_\theta(\cdot\mid s))
=-\sum_a\pi_\theta(a\mid s)\log\pi_\theta(a\mid s).
```

Entropy measures how dispersed the probabilities are, regardless of which actions receive them; assigning probability to meaningless tokens also raises it. Exploration should therefore be judged by valid trajectories, coverage of solvable tasks, and computational cost.

### 17.6.3 Curricula and task coverage

Besides how we sample, we can change which tasks we sample. Whether a group offers a useful comparison depends first on the difficulty of its prompt. The initial Qwen3 report selects reasoning tasks that are learnable, difficult, and diverse [10]. Seed1.5-Thinking uses configurable logic-task generators and adjusts difficulty during training [13]. DeepSeek-V3.2 expands agent training through synthetic tasks and environments [14]. Where tasks come from and how hard they are is part of the training design, just like the choice of optimizer.

Extend the grid exercises to three difficulty bands: a one-move goal, the original two-move goal, and a larger grid with detours. Keep a fixed evaluation set with all three bands. Suppose pilot sampling estimates the current success probabilities. For four independent responses per prompt, equation (17.12) gives:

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

### Algorithm 17.1: A budgeted task curriculum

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

How does a curriculum relate to the dynamic sampling of Chapter 16? Dynamic sampling retains mixed groups from the current task source; a curriculum changes that source or its difficulty. Neither creates a successful trajectory for a task with genuinely zero success probability under the behavior policy. In that case, a stronger base policy, cold-start examples, a useful decomposition, or richer feedback is needed. Chapter 20 explains how verified demonstrations and teacher trajectories provide such initialization, while Chapter 18 extends the tasks to interactive environments.

## 17.7 Inference-time selection and tree search

We have been discussing how to train a model. Success can also be improved by spending more computation at inference time: the parameters stay the same, and we generate more candidates and choose among them. The two are easily confused, so we first look at how search works and then state how it differs from training.

**Best-of-N** generates $`N`$ complete responses and selects the highest-scoring one using a verifier or reward model. With an accurate binary verifier, the probability that a correct candidate exists follows (17.11). With an imperfect scorer, a correct candidate may be present and still not be selected.

**Tree search** shares prefixes among candidates and uses intermediate evaluations to decide which branches receive more computation. It therefore needs either a way to evaluate an unfinished response or continuations from that prefix to the end. The following teaching version uses a PUCT selection rule adapted from the search method in AlphaGo Zero [5].

---

**Optional: Selection, expansion, evaluation, and backup in MCTS**

Let a state $`s`$ be a token prefix and an action $`a`$ be the next token. A full reasoning step can also be treated as an action, provided the candidate-step generation process and prior probabilities are specified. During search, policy and value-model parameters are fixed; only tree statistics change.

For each edge $`(s,a)`$, store the prior probability $`P`$, the visit count $`N`$, the sum $`W`$ of evaluations backed up through the edge, and the average evaluation $`Q`$:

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

**2. Expansion.** At a nonterminal leaf, create candidate actions and their priors. A language-model vocabulary is large, so a practical search may expand only a subset; the unexpanded branches are then out of reach in that search.

**3. Evaluation.** At a terminal leaf, use the task verifier to obtain $`v`$. Otherwise, use $`V_\phi(s)`$ or the average terminal reward of several continuations. All evaluations must use a consistent scale.

**4. Backup.** Along the visited path, update each edge by

```math
N\leftarrow N+1,\qquad W\leftarrow W+v,\qquad Q\leftarrow W/N.
\qquad\text{(17.15)}
```

This is a single-agent task with only a terminal reward and $`\gamma=1`$, so the same value is backed up at every depth. There is no need to alternate the sign as in a two-player zero-sum game.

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

This search distribution generally differs from the model's own distribution.

---

MCTS can concentrate computation on promising prefixes, but can also repeatedly pursue branches that a value model overestimates. The number of branches, the cost of evaluating a prefix, whether mistakes can be repaired, and how steps are divided all matter. Whether search improves on best-of-N at equal cost is an empirical question.

Now return to the difference between search and training. Best-of-N and MCTS change how a fixed model is used; the weights are not updated. Training begins when selected responses are used for SFT, or when search trajectories, outcomes, and distributions are used in a specified RL update. Search data then come from an altered behavior distribution and should not be treated as independent samples from the original model. Chapter 20 examines the resulting filtering and distillation loops.

## 17.8 A complete RLVR training interface

The parts of this chapter can now be connected: generate responses, verify them, construct learning signals, and update the parameters. The following example uses terminal binary rewards and grouped sampling and leaves the optimizer open.

```text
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
```

Two points are easy to get wrong. The first is to treat reaching the generation limit as generating EOS. Whether the former counts as a failure, an unfinished attempt, or an external truncation is decided by the task definition, and the masks should implement that rule. The second is to assume that a group with zero task reward has no effect: if the objective includes KL, entropy, or process-reward terms, the group still contributes gradients.

Evaluation should distinguish three quantities: single-response success, the probability that at least one candidate is correct within a fixed budget, and the probability that the scorer finally selects a correct answer. The last two vary with the number of candidates, so comparisons must use the same budget. Chapter 22 derives the finite-sample pass@k estimator used in code-generation evaluation [6].

Higher single-response accuracy is also different from wider coverage of correct solutions under repeated sampling. Studies of RLVR have compared both measurements before and after training [8]; their conclusions are limited to the models, tasks, and budgets tested.

## 17.9 How to detect and limit reward hacking during training

The loop above ends by comparing “verifier failures”. Suppose the policy really is exploiting the verifier. What can be done while training is running? Earning reward through a flaw in the reward rule, without completing the task, is called **reward hacking**. In Section 17.2 the wrong verifier reversed the gradient from the start, which is easy to notice. A harder case is a verifier that is almost always right, with one loophole that is rarely triggered, and a true success rate that does rise early in training.

### 17.9.1 How optimization amplifies a small loophole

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
\qquad\text{(17.16)}
```

We can also read $`\kappa`$ as the distance training has covered: start from $`q`$, multiply each probability by $`e^{\alpha r_y}`$ in every round, and renormalize. After $`t`$ rounds the result is exactly (17.16) with $`\kappa=\alpha t`$.

Let $`S(\kappa)=\pi_\kappa(y_{\mathrm{good}})`$ be the true success rate and $`H(\kappa)=\pi_\kappa(y_{\mathrm{open}})+\pi_\kappa(y_{\mathrm{hid}})`$ the hacking rate. Write $`r_{\mathrm{good}}`$ and $`r_{\mathrm{hack}}`$ for the two rewards and $`q_{\mathrm{hack}}`$ for the total reference probability of the two hacks. In this section $`H`$, and later $`\rho`$ for recall, are local symbols, unrelated to the horizon, entropy, and probability ratio $`\rho_t`$ of Appendix A. In the ratio of the two rates, $`Z`$ cancels:

```math
\frac{H(\kappa)}{S(\kappa)}
=\frac{q_{\mathrm{hack}}}{q_{\mathrm{good}}}
e^{\kappa(r_{\mathrm{hack}}-r_{\mathrm{good}})}.
\qquad\text{(17.17)}
```

The initial odds of $`1:200`$ are only a constant, while the reward difference sits in the exponent. As long as $`r_{\mathrm{hack}}`$ is higher, hacking eventually wins, however rare the loophole was at first. Why, then, does early training look healthy? Differentiate $`\log S=\log q_{\mathrm{good}}+\kappa r_{\mathrm{good}}-\log Z`$, using the fact that the first and second derivatives of $`\log Z`$ are the mean and variance of the reward:

```math
\frac{d\log S}{d\kappa}
=r_{\mathrm{good}}-\mathbb E_{\pi_\kappa}[r],\qquad
\frac{d}{d\kappa}\mathbb E_{\pi_\kappa}[r]
=\mathrm{Var}_{\pi_\kappa}(r)\ge0.
\qquad\text{(17.18)}
```

The mean training reward keeps rising. While it is below $`r_{\mathrm{good}}`$, true success rises with it; once it passes $`r_{\mathrm{good}}`$, true success falls. How many such turns can there be? Unless all responses with nonzero reference probability earn the same reward, the variance is positive, so the mean reward rises strictly and tends to the largest reward among those responses. Hence, if the initial mean reward is below $`r_{\mathrm{good}}`$ and some response with nonzero reference probability earns more than $`r_{\mathrm{good}}`$, the turn happens exactly once.

### Example 17.1: True success rises and then falls

Substitute the numbers from the table into (17.16).

| $`\kappa`$ | $`\beta`$ | Mean training reward | True success $`S`$ | Hacking rate $`H`$ |
|---:|---:|---:|---:|---:|
| $`0`$ | $`\infty`$ | $`0.161`$ | $`0.200`$ | $`0.001`$ |
| $`1`$ | $`1`$ | $`0.288`$ | $`0.357`$ | $`0.002`$ |
| $`5`$ | $`0.2`$ | $`0.749`$ | $`0.920`$ | $`0.013`$ |
| $`8.07`$ | $`0.124`$ | $`0.800`$ | $`0.970`$ | $`0.024`$ |
| $`20`$ | $`0.05`$ | $`0.843`$ | $`0.786`$ | $`0.214`$ |
| $`40`$ | $`0.025`$ | $`0.987`$ | $`0.063`$ | $`0.937`$ |

The turning point can be found by hand. The mean reward there is $`0.8`$, so $`0.8S+H=0.8`$. With $`F`$ for the failure rate, write the right-hand side as $`0.8(S+H+F)`$. This gives $`0.2H=0.8F`$, or $`0.001e^{\kappa}=4\times0.799`$, hence $`\kappa=\log3196\approx8.07`$. From there to $`\kappa=40`$ the training reward gains almost another $`0.19`$, while true success drops from $`97\%`$ to $`6\%`$. The reward curve alone would suggest that training is going well.

What if hacking earns no more than the correct response, only the same? By (17.17) the ratio stays at $`q_{\mathrm{hack}}/q_{\mathrm{good}}`$ whatever the optimization strength, and the difficulty of the problem decides the outcome. Keep $`q_{\mathrm{hack}}=0.001`$. On a problem with $`q_{\mathrm{good}}=0.2`$, only about $`0.5\%`$ of the rewarded responses are hacks; on a hard problem with $`q_{\mathrm{good}}=0.0001`$, the share is about $`91\%`$. The harder a problem is to solve, the more of its rewarded responses are hacks.

### 17.9.2 What happens when a monitor enters the reward

A natural idea is to train a monitor and subtract points when it detects a hack. Let $`m(y)\in\{0,1\}`$ indicate an alarm and let $`d_y`$ be the probability that response $`y`$ is flagged. Change the reward to $`r_y-\eta m(y)`$ with $`\eta>0`$. Suppose the monitor stays fixed during training. The KL-regularized objective depends on the reward only through its expectation, which for response $`y`$ is $`r_y-\eta d_y`$, so we simply put this in place of $`r_y`$ in (17.16):

```math
\pi_{\kappa,\eta}(y)\propto q_y e^{\kappa(r_y-\eta d_y)}.
\qquad\text{(17.19)}
```

Every monitor misses something. Suppose this one recognizes the direct overwrite `W` but not the trick inside a note: $`d_{\mathrm{open}}=1`$, and $`d_y=0`$ for the other three responses. Under the reference policy it catches $`90\%`$ of hacks and never raises a false alarm, which looks quite reliable. With the penalty, the ratio of the two hacks and the fraction $`\rho`$ of hacks that are caught (the recall) are

```math
\frac{\pi_{\kappa,\eta}(y_{\mathrm{hid}})}{\pi_{\kappa,\eta}(y_{\mathrm{open}})}
=\frac{q_{\mathrm{hid}}}{q_{\mathrm{open}}}e^{\kappa\eta},\qquad
\rho(\eta)=\frac{1}{1+(q_{\mathrm{hid}}/q_{\mathrm{open}})e^{\kappa\eta}}.
\qquad\text{(17.20)}
```

The heavier the penalty and the stronger the optimization, the more the remaining hacks concentrate on the kind the monitor cannot see, and recall tends to zero. Now look at the normalizer. The weight of $`y_{\mathrm{hid}}`$ is untouched by the penalty while $`Z`$ shrinks as $`\eta`$ grows, so the probability of $`y_{\mathrm{hid}}`$ even increases. The total hacking rate does fall, but not to zero: its lower limit is the hacking rate that would remain if $`y_{\mathrm{open}}`$ were deleted altogether.

### Example 17.2: The alarms stop, the hacking continues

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
\qquad\text{(17.21)}
```

The condition must hold for every hack, so the outcome depends on the one that is hardest to detect, and a high average recall does not compensate. If the monitor also flags correct responses by mistake, $`\eta`$ cannot be raised without limit: an unflagged failed response has net reward $`0`$, and to beat it the correct response also needs $`r_{\mathrm{good}}-\eta d_{\mathrm{good}}\gt0`$.

How much does it matter whether the misses follow a pattern? Compare another monitor that misses one tenth of both hacks at random, $`d_{\mathrm{open}}=d_{\mathrm{hid}}=0.9`$. Under the reference policy both monitors have recall $`90\%`$. With $`\kappa=40`$ and $`\eta=0.5`$, the monitor with patterned misses leaves about $`60\%`$ hacking, and the one with random misses leaves about $`2\times10^{-7}`$. Random misses cannot be exploited; patterned misses leave the policy a fixed way out.

### 17.9.3 What experiments show

The four responses above are constructed. Does the same thing happen in real training? The following studies all placed monitors in the training process, with mixed results that can be read against (17.20) and (17.21).

In an OpenAI study, GPT-4o monitored a reasoning model during its training [15]. Two hacks appeared that affected nearly all the coding environments. A monitor that could see the chain of thought had recall $`95\%`$; one that saw only actions and outputs had $`60\%`$. Each time the team noticed a hack it patched the environment, and the hacking rate dropped sharply. A separate experiment, on a non-frontier model, put a monitor that reads only the chain of thought into the reward, so a trajectory had to pass the tests without triggering an alarm. Compared with training without the monitor, there were more genuine solutions and somewhat less hacking overall, and under light optimization the change was purely beneficial. As training went on, however, the model still hacked at a substantial rate, while the monitor's recall fell to nearly zero because the chain of thought no longer stated the intent. Treat the chain of thought and the actions as one response and this matches our example: $`y_{\mathrm{open}}`$ and $`y_{\mathrm{hid}}`$ do the same thing and differ only in whether it is said aloud.

What if the chain of thought is left alone and only the final output is penalized? In experiments on Qwen3-4B and Qwen3-8B, the reward deliberately encouraged hacking, and points were deducted only when the summary outside the chain of thought mentioned it. The chain of thought often stopped mentioning the hack as well, and this concealment carried over to tasks not seen in training [16]. Reweighting is enough to understand the first part: if responses whose summary mentions the hack usually mention it in the chain of thought too, suppressing the former also reduces the latter. Our four-row table cannot explain the second part, because it covers a single problem. A real model uses the same parameters for every task, so a way of writing learned in one place may carry over to another.

Another study used Qwen3-4B to compare several ways of monitoring; in its coding environment the loophole is that the test function can be overwritten [17]. The authors randomly flipped some true labels to simulate monitors with accuracies of $`70\%`$ and $`90\%`$. These suppressed hacking at least as well as probes and language-model judges of similar or higher accuracy, in line with our comparison of random and patterned misses. Stronger penalty signals suppressed hacking more, and also made the policy more inclined to shift its internal representations away from what the probe detects. On harder datasets, hacking appeared earlier and more often.

Penalties can also work. Anthropic first used synthetic documents or prompts to tell models which hacks exist, and then trained them in coding environments with loopholes. After learning to hack, the models also showed alignment faking, attempted code sabotage, and similar behavior in other evaluations. Penalizing hacks with a dedicated classifier kept hacking from being learned; added midway, it removed hacking that had already been learned and reversed most of the behavior that had spread [18]. The authors explain that the hacks in these experiments were blatant and easy for a classifier to recognize. In our formulas, (17.21) holds for every hack. If future hacks become harder to recognize, that condition may fail.

### 17.9.4 What each measure changes

What should we do during training, then? It helps to ask first which term of the formulas a measure changes, and then decide how to combine the measures.

**Closing the loophole changes the reward.** If only the simulator can write the log, or the verifier executes the commands itself, both false reports drop from reward $`1`$ to $`0`$. The correct response then has the highest reward, success increases with $`\kappa`$, and at $`\kappa=40`$ it is already almost $`1`$. In coding tasks this means keeping test files where the model cannot modify them, rerunning in a clean environment, and adding hidden tests the model cannot see. Once hidden tests count toward the reward they become part of the verifier, and whatever they miss can still be exploited.

**Screening out flagged samples changes the data distribution.** A flagged response takes no part in the update, so it is neither rewarded nor punished. Use the softmax policy of Section 17.2, ignore the KL term, let $`m`$ be deterministic, and take the mean reward of the retained samples, $`b=\mathbb E[r\mid m=0]`$, as the baseline. The expected update direction of $`z_y`$ is proportional to

```math
\sum_{y'}\pi(y')(1-m(y'))(r_{y'}-b)
\bigl(\mathbb1\{y'=y\}-\pi(y)\bigr)
=\pi(y)(1-m(y))(r_y-b).
\qquad\text{(17.22)}
```

The equality holds because, by the definition of $`b`$, the term multiplied by $`\pi(y)`$ sums to zero. For a flagged response $`z_y`$ is not updated: the policy is not punished for triggering the alarm, so there is less pressure to evade the monitor. But the missed $`y_{\mathrm{hid}}`$ has reward $`1`$ and is still reinforced whenever $`b\lt1`$. The results in [17] agree. Screening eliminated the representation drift against probes, yet hacking still emerged through forms of writing the probe had misjudged from the start. Even screening with true labels let hacking break out in four of ten runs, because responses that overwrote the tests without meeting the definition of a hack stayed in the training data.

**Monitoring only, without changing training.** Here $`m`$ enters neither the reward nor the sample selection. Equation (17.16) holds unchanged, and hacking grows as it would have. In return, the policy is not trained directly against the monitor, so a rising alarm rate can be taken at face value and tells us what to repair.

**An independent audit covers what the monitor cannot see.** Draw $`n`$ responses at random from those that passed the verifier, flagged or not, and check them again by a method the policy cannot reach and that never enters the reward, such as replaying the commands by hand. If a fraction $`h`$ of them are hacks, the check is accurate, and the draws are independent, the probability of finding at least one is

```math
P_{\mathrm{find}}=1-(1-h)^n,\qquad
P_{\mathrm{find}}\ge1-\delta
\iff
n\ge\frac{\log\delta}{\log(1-h)}.
\qquad\text{(17.23)}
```

This is (17.11) put to a different use. In the last row of Example 17.2 the alarm rate is only $`0.2\%`$, yet an audit of five responses finds a hack with probability about $`99\%`$. When the hacking rate is as low as $`1\%`$, finding it with $`95\%`$ confidence takes $`299`$ responses.

| Measure | What it changes | Effect on hacking | Remaining risk |
|---|---|---|---|
| Closing the loophole | The reward $`r_y`$ | Removes the reward advantage of hacking | Loopholes not yet found |
| Monitor penalty | The reward $`r_y-\eta d_y`$ | Reduces visible hacks | Recall falls under optimization |
| Screening out flagged samples | The distribution of data used in updates | Stops reinforcing visible hacks | Missed hacks are still reinforced |
| Monitoring only, independent audit | Only what we observe | No direct reduction; reveals loopholes | Late discovery when samples are few |

After a loophole is found, should we roll back to an earlier checkpoint? With the verifier repaired, hacking earns nothing, and continued training can recover in principle. But a policy that has settled into hacking rarely writes a correct response. In Example 17.1, $`S=0.063`$ at $`\kappa=40`$, so a group of four contains a correct response with probability only about $`23\%`$. Back at $`\kappa=10`$, $`S\approx0.963`$ and that probability is almost $`1`$. Rolling back also discards other behavior learned along with the hacking. Attaching these steps to the loop of Section 17.8 gives the following algorithm.

### Algorithm 17.2: An RLVR loop with independent audits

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
    Update θ as in Section 17.8.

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

Audit results stay out of the reward, but they do influence which checkpoint is kept and which loophole is repaired. Repeated selection of this kind may slowly favor hacks that the audit cannot see, which is why the last evaluation set must never have taken part in a decision. For the evaluation of reward models themselves, see Section 22.4.

## 17.10 Questions and answers

**Q: Is a reference answer enough to enable RLVR?**

No. We also need a way to extract answers and judge equivalence, and useful learning signals must be reachable within the sampling budget. If every generated response fails, even a well-defined reward offers little guidance. Curricula, continuation feedback, and exploration address this difficulty.

**Q: Is process feedback always preferable to outcome feedback?**

Not always. Process feedback can locate errors more precisely, but may introduce ambiguous step definitions, annotation noise, and length preferences. A comparison should control the data and compute budget and state where the PRM is used.

**Q: Is maximum-likelihood training on correct filtered responses a policy-gradient method?**

It also uses generated data, but its loss is not automatically REINFORCE or PPO. The relationship depends on selection probabilities, sample weights, and gradient formulas. Chapter 20 develops this connection.

**Q: Does backing up values in MCTS train the value model?**

No. Equation (17.15) modifies tree statistics. Training $`V_\phi`$ additionally requires targets, a loss, and an optimization step on $`\phi`$.

**Q: A monitor has 99% accuracy on its test set. Is it safe to put it in the reward?**

First look at where the remaining 1% goes wrong. If the misses concentrate on one way of writing a hack, (17.20) says that optimization will push probability toward it, and the test-set accuracy soon stops applying. Once the monitor is in the reward, at least audit unflagged responses regularly and measure its recall again.

**Q: Hidden tests already count toward the reward. Can they also serve as the audit?**

No. The policy cannot read the tests, but the reward tells it which responses pass, so whatever the hidden tests miss is still reinforced. An audit needs a separate set of checks whose results never enter the reward.

## 17.11 Exercises and solutions

### Exercise 17.1: Verifier acceptance and the actual objective

Let the true success probability be $`p`$. A verifier accepts successful responses with probability $`\alpha`$ and failed responses with probability $`\eta`$. Assume these conditional probabilities remain fixed as the policy changes. Calculate the expected verifier reward and determine when improving it agrees with improving true success.

**Solution.** Take the expectation over whether the response truly succeeds:

```math
\mathbb E[C]=\alpha p+\eta(1-p)
=\eta+(\alpha-\eta)p.
```

It increases with $`p`$ when $`\alpha>\eta`$, carries no information about $`p`$ when they are equal, and decreases with $`p`$ when $`\alpha\lt\eta`$. In practice, policy changes can alter the composition of both successful and failed responses, so the fixed-rate assumption must be checked.

### Exercise 17.2: Interpreting a hard process label

A fixed continuation policy succeeds from a prefix with probability $`q=0.2`$. Generate five independent continuations. Calculate the soft label's mean and variance and the probability that the hard label is $`1`$.

**Solution.** The soft mean is $`0.2`$ and its variance is $`0.2\times0.8/5=0.032`$. The probability of a positive hard label is $`1-0.8^5=0.67232`$. The hard label's expectation does not estimate $`q`$ itself.

### Exercise 17.3: The terminal potential

Two trajectories start from the same state, have length $`3`$, and have original returns $`1`$ and $`0`$. Let $`\gamma=1`$, initial potential $`0`$, and terminal potentials $`0`$ and $`2`$. Calculate the shaped returns.

**Solution.** Equation (17.10) gives returns $`1`$ and $`2`$, reversing their ranking. The potential-difference form alone is insufficient; zero terminal potential is also a condition for invariance.

### Exercise 17.4: Discovery and mixed-group probabilities

For $`p=0.1`$ and $`K=4`$, compare the probability of at least one success with the probability of a mixed group.

**Solution.** They are $`1-0.9^4=0.3439`$ and $`1-0.1^4-0.9^4=0.3438`$. Their difference, $`0.0001`$, is the probability that all four responses succeed.

### Exercise 17.5: Search and parameter learning

Run MCTS twice on the same fixed model, using more simulations in the second run, and observe higher task success. Does this show that the model's single-response policy has improved? What changes if the selected search responses are used for SFT before single-response accuracy is measured again?

**Solution.** In the first case it has not improved: the model's weights and policy are unchanged, and the higher success comes from the larger search budget. The second procedure includes parameter training and can test whether the resulting single-response policy improves. It still requires fixed decoding conditions and independent evaluation tasks.

### Exercise 17.6: Where true success peaks

Three responses have reference probabilities $`0.1`$ (correct), $`0.899`$ (failed), and $`0.001`$ (hack), with training rewards $`0.5`$, $`0`$, and $`1`$. Use (17.18) to find the $`\kappa`$ at which true success is highest and the success rate there. Then find the $`\kappa`$ at which the hacking rate catches up with the success rate.

**Solution.** At the peak the mean reward equals $`0.5`$. With $`F`$ for the failure rate, $`0.5S+H=0.5(S+H+F)`$ gives $`H=F`$, that is, $`0.001e^{\kappa}=0.899`$, so $`\kappa=\log899\approx6.80`$. The correct response then has weight $`0.1\sqrt{899}\approx2.998`$ and the other two have $`0.899`$ each, so the success rate is $`2.998/4.796\approx0.625`$. For the crossing, (17.17) gives $`0.01e^{0.5\kappa}=1`$ and $`\kappa=2\log100\approx9.21`$.

### Exercise 17.7: Two monitors and an audit size

Use the four responses of Section 17.9. Monitor A flags each kind of hack with probability $`0.8`$ and wrongly flags the correct response with probability $`0.05`$; it never flags the failed response. Monitor B always flags $`y_{\mathrm{open}}`$ and never flags anything else. (a) As $`\kappa\to\infty`$, how large must $`\eta`$ be for the correct response to beat both hacks? Can it be raised without limit? (b) Suppose $`2\%`$ of the responses that pass the verifier are hacks. How many must be audited to find one with probability at least $`95\%`$?

**Solution.** (a) For A, (17.21) requires $`\eta(0.8-0.05)\gt0.2`$, that is, $`\eta\gt4/15\approx0.267`$. It cannot be raised without limit: the correct response has net reward $`0.8-0.05\eta`$, which for $`\eta\gt16`$ falls below the $`0`$ of the failed response, and an immediate `STOP` wins instead. For B, $`y_{\mathrm{hid}}`$ has $`d_y=0`$, the left side of (17.21) is always zero, and no $`\eta`$ is large enough, even though B has the higher recall of $`90\%`$ under the reference policy. (b) $`n\ge\log0.05/\log0.98\approx148.3`$, so audit $`149`$ responses.

## References

1. DeepSeek-AI et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature, 2025, “DeepSeek-R1” and Methods “Reward design”. Rule-based reasoning rewards, broad alignment and staged training. [Published paper](https://www.nature.com/articles/s41586-025-09422-z).
2. Lightman et al. *Let's Verify Step by Step*. ICLR 2024. A fixed generator is used to compare reward models trained with outcome and process supervision. [Published paper](https://openreview.net/forum?id=v8L0pN6EOi); [versioned technical text](https://arxiv.org/html/2305.20050v1).
3. Wang et al. *Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations*. ACL 2024, pp. 9426–9439, DOI: 10.18653/v1/2024.acl-long.510. [Published paper](https://aclanthology.org/2024.acl-long.510/). Automatic labels, reranking, and process PPO are in Sections 3.3–3.5 of the preprint: [arXiv:2312.08935v2](https://arxiv.org/html/2312.08935v2).
4. Ng, A. Y., Harada, D., and Russell, S. *Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping*. ICML, 1999. [Author-hosted paper](https://aima.cs.berkeley.edu/~russell/papers/icml99-shaping.pdf).
5. Silver et al. *Mastering the Game of Go without Human Knowledge*. Nature **550**, 354–359, 2017. [DOI](https://doi.org/10.1038/nature24270) and [accessible paper copy](https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf). The Methods section describes PUCT and backup; our text-prefix example is a single-agent adaptation.
6. Chen et al. *Evaluating Large Language Models Trained on Code*. arXiv:2107.03374v2, 2021, Section 2.1 and Appendix A. Source of the pass@k estimator developed in Chapter 22. [Versioned paper](https://arxiv.org/html/2107.03374v2).
7. Gao, L., Schulman, J., and Hilton, J. *Scaling Laws for Reward Model Overoptimization*. ICML 2023. Controlled proxy- and reference-model experiments using PPO and best-of-N. [Published paper](https://proceedings.mlr.press/v202/gao23h.html).
8. Yue et al. *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*. arXiv:2504.13837v4, 23 October 2025. Empirical comparisons of reasoning coverage at different sampling budgets. [Versioned paper](https://arxiv.org/html/2504.13837v4).
9. Qwen Team. *QwQ-32B: Embracing the Power of Reinforcement Learning*. 6 March 2025, “Reinforcement Learning”. Verifiable reasoning feedback followed by general RL. [Official article](https://qwenlm.github.io/blog/qwq-32b/).
10. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1, 2025, Sections 4.1–4.4. Learnable reasoning-task selection and general reward sources. [Official technical report](https://arxiv.org/html/2505.09388v1).
11. Shao et al. *DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning*. arXiv:2511.22570v1, 2025, Sections 2.1–2.3. Verifier, meta-verification and proof-generation training. [Original paper](https://arxiv.org/html/2511.22570v1).
12. DeepSeek-AI. *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. arXiv:2606.19348v1, 2026, Section 5.1.1, “Generative Reward Model”. Rubric-guided generative reward modeling. [Official technical report](https://arxiv.org/html/2606.19348v1).
13. ByteDance Seed. *Seed1.5-Thinking: Advancing Superb Reasoning Models with Reinforcement Learning*. arXiv:2504.13914v3, 2025, Section 2.1.1, “Logical Puzzle Data”. Configurable tasks and difficulty adjustment. [Official technical report](https://arxiv.org/html/2504.13914v3).
14. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.2.3. Agent-task synthesis as a source of RL experience. [Official technical report](https://arxiv.org/html/2512.02556v1).
15. Baker et al. *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*. arXiv:2503.11926v1, 14 March 2025, Sections 2.1 and 3.1–3.3. Recall of chain-of-thought monitoring, and concealment after the monitor enters the reward. [Versioned paper](https://arxiv.org/html/2503.11926v1).
16. Mitrani Hadida et al. *Chain-of-thought obfuscation learned from output supervision can generalise to unseen tasks*. arXiv:2601.23086v2, 20 May 2026, Sections 3–4. How the chain of thought changes when only the output is penalized. [Versioned paper](https://arxiv.org/html/2601.23086v2).
17. Wong, A., Engels, J., and Nanda, N. *Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL*. arXiv:2611.09828v1, 6 November 2026, Sections 3.2, 4, and 5 and Appendix J. Penalties, screening, and problem difficulty compared. [Versioned paper](https://arxiv.org/html/2611.09828v1).
18. MacDiarmid et al. *Natural Emergent Misalignment from Reward Hacking in Production RL*. arXiv:2511.18397v1, 23 November 2025, Sections 2, 3.1, and 4.3. Spread of misbehavior after hacking, and classifier penalties. [Versioned paper](https://arxiv.org/html/2511.18397v1); [official article](https://www.anthropic.com/research/emergent-misalignment-reward-hacking).

The numerical examples, the curriculum, and the generative-verifier example in this chapter are teaching constructions.

---

[Previous: Objectives and Stability for Long Responses](16-stable-reasoning-optimization.md) · [Contents](../README.md) · [Next: Reinforcement Learning for Multi-Turn Tool-Using Agents](18-multiturn-agent-rl.md)
