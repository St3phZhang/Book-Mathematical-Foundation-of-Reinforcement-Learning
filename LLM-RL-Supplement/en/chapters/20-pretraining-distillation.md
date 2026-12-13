# Chapter 20 Pretraining, Self-Training, Reinforcement Learning, and Distillation

> This chapter builds on the likelihood and policy-gradient objectives in Chapter 11, the KL analysis in Chapter 12, and the group baselines in Chapter 15. We examine the complete training process by writing down the objective at each stage: when a model imitates data, when it optimizes its sampled behavior, when a student learns from a teacher, and when reinforcement learning is applied to ordinary text prediction.

## 20.1 Motivating question: What does a training-stage name tell us?

Consider three operations. We can keep successful routes and apply supervised fine-tuning. We can sample routes and use success rewards in a policy gradient. We can also generate a thought and score whether it helps predict the next piece of text. All three may appear in one language-model project, but their optimization variables and gradient paths differ.

Two descriptions are useful. A project has stages such as pretraining, continued pretraining, SFT, post-training, and distillation. Its mathematical updates may use maximum likelihood, reward-weighted likelihood, preference losses, policy gradients, or distribution matching. One stage can combine several mechanisms, and one mechanism can appear at several stages.

Initialization is another separate choice. Training from random parameters, continuing an existing base model, and starting from a model that already reasons well are different experiments. Work on RL signals derived from ordinary text demonstrates particular combinations of initialization, data, budget, and evaluation. Those conditions determine the scope of its conclusions. [3–5]

## 20.2 How filtering creates a new training distribution

### 20.2.1 The acceptance function

Fix an input $x$. Generate $y$ using $\pi_{\mathrm{old}}$, and accept it with probability $a(x,y)\in[0,1]$. The acceptance rate is

$$
Z(x)=\sum_y\pi_{\mathrm{old}}(y\mid x)a(x,y).
\tag{20.1}
$$

If $Z(x)>0$, the conditional distribution of accepted responses is

$$
q(y\mid x,\mathrm{accept})=
\frac{\pi_{\mathrm{old}}(y\mid x)a(x,y)}{Z(x)}.
\tag{20.2}
$$

This is the conditional-probability formula. The numerator is the probability of generating $y$ and accepting it; the denominator is the probability of acceptance. For a binary correctness verifier, one can take $a(x,y)=R(x,y)$.

Now apply SFT to accepted responses. Use the sum of token log probabilities for each complete response, without an additional response-length divisor. The ideal population loss is

$$
\mathcal L_{\mathrm{accepted}}(\theta)
=-\mathbb E_{y\sim q}\log\pi_\theta(y\mid x)
=H(q)+D_{\mathrm{KL}}(q\Vert\pi_\theta).
\tag{20.3}
$$

With adequate model capacity and exact optimization, the new policy approaches $q$. If acceptance means true binary success, $q$ assigns mass only to successful responses. This explains the improvement in the ideal filtering problem. A general acceptance function need not have this property: one that rewards formatting while overlooking correctness may reduce actual success.

The accepted distribution also inherits the old policy's support restriction. A solution that the old policy never generates cannot appear through filtering alone.

### Example 20.1: Conditioning the grid policy on success

Use the three Chapter 11 responses, with old probabilities $(0.5,0.25,0.25)$ and binary rewards $(1,1,0)$. The acceptance rate is $Z=0.75$, giving

$$
q=(2/3,\ 1/3,\ 0).
\tag{20.4}
$$

Exact imitation would raise success to one while retaining the original $2:1$ ratio between the two successful routes. A success label supplies no preference between them. A finite-logit softmax can approach, but cannot attain, the exact zero in (20.4).

If $Z(x)=0$ for a task, filtering produces no examples for it. If accepted responses from all tasks are pooled directly, high-acceptance tasks can contribute more examples. Per-task quotas, reweighting, and additional exploration define different training distributions.

### 20.2.2 The local connection to policy gradients

For a fixed input, write $J(\theta)=\mathbb E_{y\sim\pi_\theta}[R(x,y)]$. Freeze a sampling snapshot and define

$$
F(\theta;\theta_{\mathrm{old}})
=\mathbb E_{y\sim\pi_{\mathrm{old}}}
[R(x,y)\log\pi_\theta(y\mid x)].
\tag{20.5}
$$

When $a=R$ is a valid acceptance probability and $Z(x)>0$,

$$
F(\theta;\theta_{\mathrm{old}})
=Z(x)\mathbb E_q\log\pi_\theta(y\mid x)
=-Z(x)\mathcal L_{\mathrm{accepted}}(\theta).
$$

The snapshot determines $Z(x)$, so it is constant during this update. Minimizing the accepted-data loss maximizes $F/Z(x)$. For one input this is a fixed scale. Averaging individually normalized losses equally across inputs introduces task-dependent weights $1/Z(x)$.

At $\theta=\theta_{\mathrm{old}}$, with a parameter-independent reward,

$$
\left.\nabla_\theta F\right|_{\theta_{\mathrm{old}}}
=\mathbb E_{\pi_{\mathrm{old}}}[R\nabla_\theta\log\pi_\theta]
=\left.\nabla_\theta J\right|_{\theta_{\mathrm{old}}}.
\tag{20.6}
$$

This equality holds at the sampling snapshot. After several epochs on fixed samples, the sampling distribution has not followed the new parameters. The equality cannot be extended automatically to the entire optimization trajectory.

## 20.3 STaR and ReST: Feeding generated data into the next iteration

STaR generates rationales and answers, retains trajectories with correct answers, and fine-tunes on them. For initially incorrect answers, its original procedure also attempts to generate a rationale while conditioning on the known correct answer. This rationalization step uses additional answer information and should be recorded explicitly. [1]

ReST separates generation from improvement. [10] ReST$^{\mathrm{EM}}$ develops an expectation-maximization interpretation of this alternating structure. [2] We derive a simple conditional-acceptance version to make the normalization visible.

Let $O=1$ mean that a response is accepted, with probability $a(x,y)$. Consider

$$
\log P_\theta(O=1\mid x)
=\log\sum_y\pi_\theta(y\mid x)a(x,y).
\tag{20.7}
$$

For a distribution $q(y\mid x)$ covering the relevant accepted support, Jensen's inequality gives

$$
\begin{aligned}
\log P_\theta(O=1\mid x)
&=\log\mathbb E_q\left[
\frac{\pi_\theta(y\mid x)a(x,y)}{q(y\mid x)}\right]\\
&\geq\mathbb E_q\left[
\log\pi_\theta(y\mid x)+\log a(x,y)-\log q(y\mid x)\right].
\end{aligned}
\tag{20.8}
$$

With binary acceptance, $q$ places mass only on accepted responses, so it does not average $\log0$. The E-step sets $q$ to the accepted posterior (20.2) under the old policy. The M-step fixes $q$ and maximizes $\mathbb E_q\log\pi_\theta$. Thus, generation, filtering, and supervised updating arise from the bound. With changing support, the bound remains useful but the displayed equality requires care; the full-support softmax setting avoids that issue on finite accepted outcomes.

An ideal EM improvement argument requires appropriately exact or improving steps. Real procedures use finite samples, imperfect filters, limited optimization, and shared parameters. Their task weights also depend on data aggregation. These differences prevent an unconditional claim that every SFT iteration improves global success.

For a fixed task distribution $\mathcal D$, averaging (20.7) gives an M-step of the form

$$
\max_\theta\ \mathbb E_{x\sim\mathcal D}\left[
\frac1{Z_{\mathrm{old}}(x)}
\mathbb E_{y\sim\pi_{\mathrm{old}}(\cdot\mid x)}
[a(x,y)\log\pi_\theta(y\mid x)]\right].
\tag{20.8a}
$$

The outer objective is $\mathbb E_x[\log Z_\theta(x)]$, which differs from average success $\mathbb E_x[Z_\theta(x)]$. Suppose two equally weighted tasks change their success probabilities from $(0.9,0.1)$ to $(0.5,0.25)$. Average log success rises from $\tfrac12\log0.09$ to $\tfrac12\log0.125$, while average success falls from $0.5$ to $0.375$. This example compares objectives; it does not claim that an EM update must follow that path. For a single task with $Z>0$, monotonicity of the logarithm makes the two objectives equivalent. Shared parameters and multiple tasks require the distinction.

Directly pooling accepted examples produces an input marginal proportional to $\mathcal D(x)Z_{\mathrm{old}}(x)$. This is another weighting scheme. Agreement of a single-task optimum does not justify dropping these task weights. ReST$^{\mathrm{EM}}$'s reward-weighted training should be interpreted using its actual data aggregation, rather than identified unconditionally with fixed-task-weight conditional EM.

The paper also makes a specific initialization choice: each improvement round fine-tunes the base pretrained model to limit task-specific overfitting. [2, Section 3] The following teaching algorithm permits either that choice or continued updates from the preceding round.

### Algorithm 20.1: Generate, filter, and retrain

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

The initialization can be the previous model or a fixed base model. These choices produce different optimization paths and should be reported as experimental settings. Validation results may guide the iteration count and other choices. Keep a separate final test set for evaluating the selected procedure after these choices are fixed; Section 21.7.3 explains the distinction.

## 20.4 Distillation: Learning a teacher's behavior

### 20.4.1 Distilling complete responses

Let $\pi_T$ be a teacher and $\pi_\theta$ a student. Sampling complete responses from the teacher and training the student to imitate them gives

$$
\mathcal L_{\mathrm{seqKD}}
=-\mathbb E_x\mathbb E_{y\sim\pi_T(\cdot\mid x)}
\log\pi_\theta(y\mid x).
\tag{20.9}
$$

At fixed $x$, this differs from $D_{\mathrm{KL}}(\pi_T\Vert\pi_\theta)$ only by the teacher entropy. Kim and Rush formulate this sequence-level distillation objective; their practical method uses a beam-search approximation to the teacher's mode. [9] Equation (20.9) describes the population objective or sampling version. Selecting a decoded mode is a further approximation with a different generated-data distribution.

Teacher responses can include reasoning, tool calls, or verified answers. If they are filtered, the student fits the teacher's accepted conditional distribution. A student can therefore learn behavior acquired by an RL-trained teacher while receiving only supervised updates itself. The DeepSeek-R1 distillation experiments illustrate this distinction. [8] A student's reasoning ability does not establish that it underwent the teacher's RL procedure.

### 20.4.2 Distilling token distributions

When teacher and student share an action vocabulary and the teacher distribution is available at a prefix $s$, a token-level objective is

$$
D_{\mathrm{KL}}(\pi_T(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s))
=\sum_a\pi_T(a\mid s)
\log\frac{\pi_T(a\mid s)}{\pi_\theta(a\mid s)}.
\tag{20.10}
$$

The teacher supplies information about several possible tokens rather than only one discrete label. Temperature distillation scales the logits before forming these distributions. The teacher and student temperatures and the loss-scaling convention must be stated. [6]

Reversing the direction to $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T)$ weights discrepancies under the student's distribution. With limited student capacity or a multimodal teacher, the two directions can yield different solutions. Always identify the two distributions explicitly when using the terms forward and reverse KL.

<details>
<summary>Further discussion: When does token matching equal sequence matching?</summary>

Using the autoregressive factorization from Chapter 11,

$$
\begin{aligned}
D_{\mathrm{KL}}(\pi_T(y\mid x)\Vert\pi_\theta(y\mid x))
&=\mathbb E_{y\sim\pi_T}\sum_{t=1}^{T}
\log\frac{\pi_T(a_t\mid s_t)}{\pi_\theta(a_t\mid s_t)}\\
&=\sum_t\mathbb E_{s_t\text{ reached under }\pi_T}
D_{\mathrm{KL}}(\pi_T(\cdot\mid s_t)\Vert\pi_\theta(\cdot\mid s_t)).
\end{aligned}
$$

The final expectation uses the teacher's unnormalized probability of reaching a nonterminated prefix at step $t$, as in Appendix A. It includes an actually generated EOS and uses a common ending convention. This identity follows directly by conditioning each term on its prefix. It requires matching support and uses a sum over positions. Averaging each response by its random length, using student prefixes, or selecting only a teacher's beam-search output changes this expression. These choices may be useful, but their objectives should be named separately.

</details>

### 20.4.3 On-policy distillation: Sampling and differentiation

A deployed student encounters its own prefixes. Teacher-only prefix data may not cover states reached after the student's mistakes. GKD lets a student generate responses and queries the teacher at those prefixes. [7]

A teaching expression for the fully student-generated case is

$$
\widehat{\mathcal L}_{\mathrm{GKD}}
=\frac1B\sum_{i=1}^{B}\frac1{T_i}\sum_{t=1}^{T_i}
D\bigl(\pi_T(\cdot\mid s_{i,t}),\pi_\theta(\cdot\mid s_{i,t})\bigr).
\tag{20.11}
$$

Here $B$ is the number of student-generated responses, $T_i$ their valid lengths, and $s_{i,t}$ their prefixes. This convention gives equal weight to responses and averages positions within each response. General GKD also allows a mixture of student-generated sequences and fixed teacher-generated or ground-truth sequences; (20.11) uses a student-data fraction of one. During an update, the sampled prefixes are treated as fixed data and the local divergence is differentiated. This differentiation convention also applies to the mixture. “On-policy” describes where the prefixes came from. It does not automatically introduce a REINFORCE term for their generation probability. The GKD paper explicitly distinguishes its update from backpropagating through the sampling process. [7, Section 3.1]

If the objective is instead written as $\mathbb E_{s\sim d_{\pi_\theta}}[D_s(\theta)]$ and its complete derivative is desired, the parameter dependence of $d_{\pi_\theta}$ must also be handled. Fixed-prefix updates follow a different differentiation convention. Chapter 19's distinction between behavior and target distributions remains relevant.

## 20.5 Constructing reinforcement-learning tasks from ordinary text

### 20.5.1 Reasoning before prediction

Chapter 11 gives the conventional next-token prediction objective. Now take a text prefix $u$ and its observed next token $v$. Ask the model to generate a thought $c$ and then a prediction $\hat v$. Treat $(c,\hat v)$ as an action sequence and define

$$
J_{\mathrm{match}}(\theta)
=\mathbb E_{(u,v)\sim\mathcal D}
\mathbb E_{(c,\hat v)\sim\pi_\theta(\cdot\mid u)}
[\mathbf1\{\hat v=v\}].
\tag{20.12}
$$

The data provide a verifiable label, while the model provides sampled actions. The binary example in Chapter 11 shows that maximizing this match reward differs from fitting the full next-token distribution by cross-entropy.

### 20.5.2 RPT and prefix-matching rewards

Reinforcement Pre-Training, or RPT, turns text prefixes into reasoning tasks and checks predictions against the observed continuation. [3] Its actual prediction rule is more detailed than the single-token idealization (20.12). A prediction can span several tokens, so it compares byte prefixes and requires the predicted length to end at a ground-truth token boundary.

Let $b_{\mathrm{gt}}$ be the true continuation bytes, $b_{\mathrm{pred}}$ the predicted bytes, $\ell$ their predicted length, and $\mathcal B$ the valid ground-truth token-boundary lengths. Then

$$
R_{\mathrm{RPT}}
=\mathbf1\{b_{\mathrm{pred}}=b_{\mathrm{gt}}[1:\ell],\ \ell\in\mathcal B\}.
\tag{20.13}
$$

Answer extraction, boundaries, and formatting rules therefore affect the reward. The training can use the GRPO machinery already developed in earlier chapters.

The v1 experiments initialize from DeepSeek-R1-Distill-Qwen-14B, use OmniMATH text, and filter positions for prediction difficulty. [3, Section 3.3] They support conclusions about this objective under that initialization and corpus. They do not establish that general pretraining from random initialization can be replaced in all settings.

### 20.5.3 The observed next token and a plausible next token

A corpus supplies one observed continuation at a position. Another continuation may be plausible and still receive zero matching reward. The distinction follows from the objective. Probability calibration requires cross-entropy or distributional evaluation; exact guessing requires match accuracy; reasoning transfer requires separate downstream tasks.

The true continuation $v$ must also remain unavailable to the thought-generating policy. The scorer can read it. Giving it to the policy in advance changes the information available and leaks the target.

## 20.6 Replacing binary matching with predictive improvement

### 20.6.1 A log-likelihood-ratio reward

Binary matches can be sparse. Alternatively, ask whether a thought improves prediction of the observed continuation. Let $p_\omega(v\mid u,c)$ be a thought-conditioned predictor and $p_{\bar\omega}(v\mid u)$ a no-thought baseline. Define

$$
R_{\mathrm{gain}}(u,v,c)
=\log p_\omega(v\mid u,c)-\log p_{\bar\omega}(v\mid u).
\tag{20.14}
$$

First freeze both predictors and optimize only the thought policy $\pi_\theta(c\mid u)$. The gradient is

$$
\nabla_\theta J
=\mathbb E[R_{\mathrm{gain}}\nabla_\theta\log\pi_\theta(c\mid u)].
\tag{20.15}
$$

At fixed $u,c$, expectation over $p_{\mathrm{data}}(v\mid u)$ gives

$$
\begin{aligned}
\mathbb E_v[R_{\mathrm{gain}}]
&=\sum_vp_{\mathrm{data}}(v\mid u)
\log\frac{p_\omega(v\mid u,c)}{p_{\bar\omega}(v\mid u)}\\
&=H(p_{\mathrm{data}},p_{\bar\omega})
-H(p_{\mathrm{data}},p_\omega(\cdot\mid u,c)).
\end{aligned}
\tag{20.16}
$$

The expected score is the reduction in cross-entropy relative to the baseline. This is a scoring identity. A positive score on one sample says that the predictor assigns that sample more probability; it does not prove the thought's semantic correctness.

### Example 20.2: Two thoughts with opposite predictive effects

Suppose the next command in a navigation record is `D`. Its probability without a thought is $0.25$. Thought $c_1$ changes it to $0.5$, and thought $c_2$ changes it to $0.125$. Therefore,

$$
R_1=\log2\approx0.6931,\qquad
R_2=-\log2\approx-0.6931.
\tag{20.17}
$$

If the thoughts are equally likely, mean reward is zero. With $P(c_1)=\sigma(\alpha)$, the derivative at probability $1/2$ is

$$
\frac{\partial J}{\partial\alpha}
=\frac14(R_1-R_2)=\frac12\log2\approx0.3466.
\tag{20.18}
$$

An ascent step increases the first thought's probability. The calculation concerns the specified prediction score; it provides no general guarantee that probability-improving explanations are truthful.

### 20.6.2 Quiet-STaR and RLP

Quiet-STaR generates internal thoughts at text positions and obtains REINFORCE feedback from prediction of subsequent observed tokens. Its implementation includes parallel thought generation and a prediction-mixing head. [4] Text therefore supplies feedback without requiring a human-written rationale at every training position.

Quiet-STaR also includes a negative-log-likelihood loss for predicting observed text. That term trains the prediction/mixing components and supplies a next-token signal to the base model, alongside the REINFORCE update for rationale generation. Its v2 procedure suppresses negative rewards in the latter term as a stability heuristic; the paper explicitly notes possible bias. [4, Section 4.4.3] The method thus combines learning which thoughts to generate with learning to predict from them. The frozen-predictor derivation above isolates only the first mechanism.

RLP, *Reinforcement as a Pretraining Objective*, v2 compares a thought-conditioned predictor with a no-thought EMA teacher using a reward of the form (20.14). It shares network parameters between thought generation and prediction, while stopping the reward-scoring gradient in the policy update. [5, Section 2]

**Version-specific reading.** Section 2.4 and Algorithm 1 of v2 specify no additional standard NTP loss; policy updates act on generated thought tokens. The introduction also mentions interleaving with likelihood training, which conflicts with that explicit description. Here we follow the stated method and algorithm and do not infer an unreported training configuration. The inconsistency remains a limitation of the source, rather than evidence for an unspecified mixed objective.

Its corrected group advantage is

$$
\widehat A_i=\frac{K}{K-1}(R_i-\bar R),
\qquad\bar R=\frac1K\sum_jR_j.
\tag{20.19}
$$

This equals the leave-one-out advantage. The update also uses token ratios, clipping, and thought-length normalization. Unbiasedness of the baseline component does not establish unbiasedness of the entire clipped, normalized procedure with a changing scorer.

### 20.6.3 Shared parameters require a precise derivative

If the scorer also uses current parameters, the reward is $R_\theta(c)$. The full derivative is

$$
\nabla_\theta\mathbb E_{c\sim\pi_\theta}[R_\theta(c)]
=\mathbb E[R_\theta(c)\nabla_\theta\log\pi_\theta(c)]
+\mathbb E[\nabla_\theta R_\theta(c)].
\tag{20.20}
$$

Detaching the reward retains only the first term. One interpretation freezes the scored rewards for an update and optimizes behavior against them. When shared network parameters later change, the scorer may change too. This can be an intentional algorithm, but its update is not the full derivative in (20.20).

The cross-entropy identity (20.16), the policy-gradient property for a frozen reward, and the stability of a shared-network implementation are separate statements. Approximate finite-step optimization, clipping, function approximation, and a moving scorer do not inherit a monotonic-improvement guarantee from that identity. The derivative distinction here is our independent analysis of the stated objective; it should not be attributed to a stronger theorem in [5].

### 20.6.4 What group centering removes

For one prefix, suppose the baseline score $B=\log p_{\bar\omega}(v\mid u)$ is identical for all sampled thoughts. Let their conditioned scores be $S_i$. Since $R_i=S_i-B$,

$$
R_i-\bar R=(S_i-B)-(\bar S-B)=S_i-\bar S.
\tag{20.21}
$$

Thus, the common baseline cancels from a purely group-centered policy coefficient. It may still support reporting absolute improvement or an additional filtering or scaling step. To claim that it changes the centered coefficient, one must identify such an additional operation. This conclusion is an algebraic analysis of the objective.

<details>
<summary>Further discussion: Expected log probability and log expected probability</summary>

For fixed $u,v$, define the marginal predictor

$$
\widetilde p(v\mid u)=\mathbb E_{c\sim\pi}[p_\omega(v\mid u,c)].
$$

Concavity of the logarithm gives

$$
\mathbb E_c\log p_\omega(v\mid u,c)
\leq\log\widetilde p(v\mid u).
$$

Equality holds when all thoughts with positive probability assign the same probability to this $v$. Optimizing the expected sampled-thought log score can therefore be viewed as optimizing a lower bound on the marginal log score. An increase of a lower bound does not by itself imply that every finite update increases its upper-bounded quantity, especially when the scorer also changes.

</details>

## 20.7 Connecting training computation and inference computation

Best-of-$N$, tree search, and repeated verification can improve the selected answer without changing model weights; Chapter 17 develops these methods. To affect future single-sample behavior, their results must enter training. Successful search outputs can become demonstrations, comparisons can produce preference pairs, or rewards can train the generating policy.

A common cycle is

$$
\text{generation and search}
\longrightarrow\text{verification or comparison}
\longrightarrow\text{training-signal construction}
\longrightarrow\text{model update}
\longrightarrow\text{evaluation}.
\tag{20.22}
$$

Each step can discard useful information. Keeping only a best answer loses failure patterns. A binary success label loses cost information. Teacher data can transfer teacher blind spots. Using one verifier for both selection and evaluation can conceal verifier overfitting.

### Algorithm 20.2: An explicit training cycle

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

This is the textbook's experimental organization, not the full recipe of any particular paper or commercial model. Actual projects also involve data cleaning, optimizers, parallel systems, and architecture choices that require separate study.

## 20.8 Questions and answers

**Does training on self-generated data always count as reinforcement learning?**

Identify the feedback and update. Unscored generated data can train a likelihood objective; reward-filtered data can train weighted imitation; expected reward can be optimized by a policy gradient. Self-generation identifies the data source alone.

**If successful answers can be used for SFT, why use policy gradients?**

Filtering and weighted imitation have support and data-weighting restrictions. Policy gradients directly accommodate relative rewards, negative advantages, multi-step costs, and changing on-policy sampling. They also incur variance and stability costs. The appropriate choice depends on matched task and compute comparisons.

**Does a text-derived reward eliminate labels?**

Additional human preference annotations may be unnecessary, but the original text still supplies target information. Future text used for scoring must remain hidden from the acting policy. Corpus quality, leakage, and domain bias still matter.

**Have RPT or RLP established that ordinary pretraining can always be removed?**

The cited work studies particular initial models, data, and budgets. Its results do not establish replacement at every scale or on every corpus. Full-pipeline comparisons must also count the computation already invested in the starting model.

**Can a model trained with thoughts omit them at deployment and retain the gains?**

That depends on transfer to no-thought inputs, any additional distillation, and the inference protocol. Evaluate thought-enabled and no-thought settings separately; the training objective alone does not answer this empirical question.

## 20.9 Exercises and solutions

**Exercise 20.1.** Apply acceptance probabilities $(1,0.5,0)$ to response probabilities $(0.5,0.25,0.25)$. Find the acceptance rate and accepted distribution.

**Solution.** $Z=0.5+0.125=0.625$, and the accepted distribution is $(0.8,0.2,0)$. Filtering changes the ratio between the two successful routes.

**Exercise 20.2.** Tasks A and B are initially equally common, with acceptance rates $0.8$ and $0.2$. Each receives the same number of generation attempts. What are their proportions in pooled accepted data?

**Solution.** The unnormalized masses are $(0.4,0.1)$, hence proportions $(0.8,0.2)$. Filtering changes the task marginal too.

**Exercise 20.3.** Thought-conditioned log scores are $(-1,-2,-3)$. Compare centered advantages when the common no-thought baseline is $-1.5$ versus $-2.5$.

**Solution.** Both give $(1,0,-1)$. Absolute improvements differ while within-group differences agree. Filtering for positive absolute improvement would produce different retained data.

**Exercise 20.4.** Two equally likely thoughts assign probabilities $0.8$ and $0.2$ to a target. Compute expected log probability and the logarithm of marginal probability.

**Solution.** The former is $\tfrac12\log0.8+\tfrac12\log0.2=\log0.4\approx-0.9163$. The latter is $\log0.5\approx-0.6931$, as required by Jensen's inequality.

**Exercise 20.5.** Someone calls on-policy distillation “full gradient descent on KL averaged over the visited-state distribution.” What must be checked?

**Solution.** Determine whether the update differentiates the visited-state distribution or only a local KL on fixed generated prefixes. Also check the sampling snapshot, whether the teacher is frozen, divergence direction, length weighting, and temperature.

## References

The conditional-acceptance derivations, task-weighting counterexample, grid calculations, gradient-path analysis, and common-baseline cancellation are independent teaching analyses. The explicit RLP method is read from its v2 Section 2.4 and Algorithm 1; the conflicting introductory wording is retained as an unresolved source limitation. Sources were checked on 2026-12-13.

1. Eric Zelikman, Yuhuai Wu, Jesse Mu, and Noah D. Goodman. **STaR: Bootstrapping Reasoning With Reasoning.** NeurIPS 2022; arXiv:2203.14465v2, 20 May 2022. Generation, rationalization using known answers, and filtered fine-tuning. [Paper](https://arxiv.org/abs/2203.14465v2).
2. Avi Singh et al. **Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models.** TMLR 2024; arXiv:2312.06585v4, 18 April 2024. Section 3 and Algorithm 1 define ReST$^{\mathrm{EM}}$; its improvement rounds initialize from the base model. [Paper](https://arxiv.org/html/2312.06585v4).
3. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1, 9 June 2025. Section 3 and equation (3) define prefix-matching rewards; Section 3.3 specifies the starting model and corpus. [Paper](https://arxiv.org/html/2506.08007v1).
4. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2, 18 March 2024. Sections 4.3–4.4 cover prediction mixing, rationale-policy feedback, the additional likelihood loss, and negative-reward suppression. [Paper](https://arxiv.org/html/2403.09629v2).
5. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 camera-ready; arXiv:2510.01265v2, 1 March 2026. Section 2, equations (5)–(8), and Algorithm 1 support the specified reward and update; this chapter separately analyzes shared-parameter differentiation and baseline cancellation. [Paper](https://arxiv.org/html/2510.01265v2).
6. Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. **Distilling the Knowledge in a Neural Network.** arXiv:1503.02531v1, 9 March 2015. Soft targets and temperature-based distillation. [Paper](https://arxiv.org/abs/1503.02531v1).
7. Rishabh Agarwal et al. **On-policy Distillation of Language Models: Learning from Self-Generated Mistakes.** ICLR 2024; arXiv:2306.13649v3, 17 January 2024. Section 3 and Algorithm 1 explain student-generated prefixes and generalized distillation. [Paper](https://arxiv.org/html/2306.13649v3).
8. DeepSeek-AI et al. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.** arXiv:2501.12948v2, 4 January 2026. Distillation and Appendix B.4.3 distinguish student supervised training from teacher RL. [Paper](https://arxiv.org/html/2501.12948v2).
9. Yoon Kim and Alexander M. Rush. **Sequence-Level Knowledge Distillation.** EMNLP 2016, pp. 1317–1327. Section 3.2 gives the sequence-distribution objective and its beam-search-mode approximation. [Proceedings](https://aclanthology.org/D16-1139/); [paper](https://aclanthology.org/D16-1139.pdf).
10. Caglar Gulcehre et al. **Reinforced Self-Training (ReST) for Language Modeling.** arXiv:2308.08998v2, 21 August 2023. The original generation/improvement framework. [Paper](https://arxiv.org/abs/2308.08998v2).

---

[Previous: Behavior Policies, Asynchronous Sampling, and Training Systems](19-offpolicy-and-systems.md) · [Contents](../README.md) · [Next: Experiments and Evaluation](21-experiments-and-evaluation.md)
