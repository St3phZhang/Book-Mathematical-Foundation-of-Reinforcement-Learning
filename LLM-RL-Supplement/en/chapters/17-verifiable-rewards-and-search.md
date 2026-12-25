# Chapter 17: Verifiable Rewards, Process Supervision, and Search

![Figure 17.1: Where we are in this book](../../examples/figures/map-17-en.svg)

**Figure 17.1** Where we are in this book.

Chapters 15 and 16 explained how to update a policy once we have a group of responses and their rewards. This chapter turns to the rewards themselves. Where do they come from? What happens when they are wrong? Should we look only at the final result or also at the intermediate process? How can a response be scored when there is no reference answer? When does dense feedback leave the original objective unchanged? We then separate inference-time search from parameter training and finish with a complete training procedure.

On a first reading, Sections 17.1, 17.2, 17.3.1–17.3.3, 17.5, and 17.7 are enough; Sections 17.3.4, 17.3.5, 17.4, and 17.6 can wait and are not needed for the later chapters.

## 17.1 From how to update to what to optimize

Return to the word problem of the preceding chapters: Ming has 3 pens and buys 4 more; how many pens are there? The model writes the expression and then the answer, and a verifier evaluates whatever follows the last equals sign. The reward is $`1`$ if the value is 7 and $`0`$ otherwise, including when there is no equals sign. No human has to rank the responses and no reward model has to be trained first: the rule that checks the answer provides the feedback.

Training with this kind of feedback is commonly called **reinforcement learning with verifiable rewards**, or **RLVR**. The name identifies the source of the reward and leaves the optimizer open: the same verifier can be used with REINFORCE, PPO, RLOO, or GRPO. DeepSeek-R1, for example, scores reasoning tasks with rules and distinguishes accuracy rewards from format rewards [1]. A format reward checks only compliance with an output interface; whether the answer is right is the job of the accuracy reward.

Does a higher reward then mean a higher success rate? Write the two quantities separately. Let the task specification define the desired success indicator

```math
R_\star(x,y)\in\{0,1\},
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

A formal proof checker is an especially clean verifier. Once a proof is written in a formal language such as Lean, a program can check every step by fixed logical rules. As long as the checker has no defect, acceptance shows that the statement written in Lean holds under the given assumptions; no reference answer is needed, and no input is left untested. Whether that statement faithfully expresses the original problem is not something the checker examines, and it must be ensured when the problem is written. DeepSeek-Prover-V2 was trained to prove theorems with GRPO, and its main reward is 1 if the proof is accepted and 0 otherwise [18]. The checking program itself may still have loopholes. The authors once reported that their 7B model had solved 13 problems that the 671B model had not. The cause turned out to be a defect in Lean 4.9.0: in some cases the program gave no sign that a proof was unfinished, and the 7B model had exploited this [18].

Training recipes combine these sources according to the task. DeepSeek-R1 and QwQ-32B both begin with tasks that can be checked, such as mathematics and code, and later add broader feedback [1, 9]; the general stage of Qwen3 combines rule-based checks with scores from judge models [10].

The first four sources in the table apply rules and the last makes a prediction, but the same questions follow for all of them. Section 17.2 asks where training goes when the reward is wrong. Sections 17.3 and 17.4 compare supervision of the outcome with supervision of the process; Section 17.3.5 discusses how to score a response item by item when there is no reference answer. Section 17.5 asks how intermediate rewards can be added without changing the original objective. Section 17.6 separates inference-time search from parameter training, and Section 17.7 writes out the complete procedure. Rare success, premature concentration, and exploited rewards appear only once the procedure is running; Chapter 18 takes them up.

We begin with the word problem because a rule can settle completely whether its answer is right, so the consequence of a wrong reward can be calculated exactly.

## 17.2 A verifier error can reverse the gradient

Consider two complete responses, both ending with `EOS`:

```math
y_{\mathrm{good}}=\texttt{4+3 =7 EOS},\qquad
y_{\mathrm{bad}}=\texttt{3+4 =7 +1 EOS}.
```

The first writes 4 before 3, the reverse of the order in the problem, but its result is 7, so it is correct. The second has already reached 7 and then adds 1 more at the end. What follows its last equals sign is `7 +1`, which is 8, so it is wrong.

Now introduce a defective verifier that matches strings against a reference solution and accepts any response containing the consecutive fragment `3+4 =7`. Then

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

The fault lies in the verification rule, so answer parsing and task execution both need explicit rules. An arithmetic verifier should parse the entire response, specify the treatment of unrecognized tokens and text after `EOS`, evaluate the expression after the last equals sign, and finally compare its value with the correct answer. Matching only a fragment, or checking only whether a 7 appears somewhere, defines a different task.

In more complex settings the error is often less visible. A reward model may favor verbosity, tests may omit difficult inputs, or an answer extractor may read only part of an output. Policy updates also change the response distribution, so a weakness that was rarely triggered can become frequent; Section 18.4 calculates how. Controlled reward-model overoptimization experiments observe a widening gap between proxy scores and reference scores [7]; the reference score there is itself supplied by a model.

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

The reward models above output a score directly. A generative verifier first writes an analysis and then gives a score; the analysis can be a rubric assessment, a criticism of a proof, or a comparison of answers. DeepSeekMath-V2 trains a proof generator with a learned verifier and separately checks the quality of the verifier's criticism [11]. Section 12.7.2 explains how such models are trained; here we ask how their output becomes a reward.

Write the verifier's analysis as $`z_j\sim g_\psi(\cdot\mid x,y,\mathcal I)`$, where $`\mathcal I`$ is the evaluation rubric, and let $`s(z_j)`$ extract its score. With $`M`$ analyses, the simplest terminal reward is their average:

```math
\widehat R_\psi(x,y)=\frac1M\sum_{j=1}^M s(z_j).
```

With independent draws from the same fixed verifier, the Monte Carlo variance of the average is $`1/M`$ of that of one draw. Averaging reduces only random fluctuation. It leaves in place any misconception shared by all the analyses, and a longer criticism does not make the alleged error real.

For example, a critic may reject `4+3 =7 EOS` because it wrongly believes that 3 must come before 4. If it repeats that criticism every time, the result is a very stable wrong reward. In the word problem, checking the answer with a program exposes the mistake. Natural-language proofs offer no such convenient check, so the proof and the criticism need separate assessment. Chapter 23 returns to the distinction between reward-model calibration and downstream policy evaluation.

Textual criticism has other uses. It can become an observation for the next agent turn, or information available to a teacher during distillation. Those uses change the information flow, and their learning objectives appear in Chapters 19 and 21. Merely saving a criticism alongside a scalar reward does not give the policy token-level supervision.

### 17.3.5 Rubric rewards

A mathematical answer can be compared with a reference, and a program can be tested. What if the model is asked to explain a solution to a primary-school pupil? The final answer can still be checked, but for how clear the explanation is there is neither a reference answer nor a test to run. We could ask a judge model for an overall score from 1 to 10, but nobody can say what a “7” rewards or penalizes, and another judge may well give a different number.

A clearer method is to take “well written” apart first. For each problem, list several criteria that can be answered with yes or no, called a **rubric**. A judge model decides them one by one, and the decisions are combined into a single number.

**Where do the criteria come from?** Experts can write them, or a large model can generate them for each problem from a reference answer, with human spot checks. *Rubrics as Rewards* takes the second route and generates 7 to 20 criteria per problem [13]. A good criterion asks about one thing only and can be decided from the problem and the response alone; together, the criteria should cover the main aspects we care about. “States how every step is computed and why” asks about two things and should be split. Criteria also differ in importance, and the ones that must be satisfied should be marked. Something undesirable can be phrased positively, as in “does not invent conditions that are not in the problem”, so that satisfying a criterion is always good.

For an explanation of our word problem, four criteria will do: (i) the answer is correct, which is required and has weight $`2`$; (ii) the given quantities are stated; (iii) how each step is computed is explained in words; (iv) the unit is stated. The last three have weight $`1`$ each. A program can check (i), and the judge model decides the others.

**How are they combined?** Let $`g_k(x,y)\in\{0,1\}`$ indicate whether criterion $`k`$ is satisfied, and let $`w_k>0`$ be its weight. The most direct choice is a weighted average:

```math
R_{\mathrm{avg}}(x,y)=\frac{\sum_kw_kg_k(x,y)}{\sum_kw_k}.
\qquad\text{(17.7)}
```

Dividing by the total weight keeps the reward between $`0`$ and $`1`$ for problems with different numbers of criteria. Another choice gives the required criteria a veto. Let $`\mathcal E`$ be the set of these criteria. If any of them fails, the reward is zero:

```math
R_{\mathrm{veto}}(x,y)=\Bigl[\prod_{k\in\mathcal E}g_k(x,y)\Bigr]R_{\mathrm{avg}}(x,y).
\qquad\text{(17.8)}
```

### Example 17.1: Weighted average and veto

The expressions and answers in three responses, and the decision on each criterion, are as follows.

| Response | Expression and answer | (i) | (ii) | (iii) | (iv) | $`R_{\mathrm{avg}}`$ | $`R_{\mathrm{veto}}`$ |
|---|---|---:|---:|---:|---:|---:|---:|
| A: correct, fairly complete explanation, unit missing | `4+3 =7` | $`1`$ | $`1`$ | $`1`$ | $`0`$ | $`0.8`$ | $`0.8`$ |
| B: wrong answer, very complete explanation | `3+4 =8` | $`0`$ | $`1`$ | $`1`$ | $`1`$ | $`0.6`$ | $`0`$ |
| C: correct, no explanation | `4+3 =7` | $`1`$ | $`0`$ | $`0`$ | $`0`$ | $`0.4`$ | $`0.4`$ |

Under the weighted average, B beats the correct response C although its answer is wrong. Treat the three responses as one group and subtract the group mean. The coefficients are $`(0.2,0,-0.2)`$: the correct C is pushed down while the wrong B is left alone. With the veto they are $`(0.4,-0.4,0)`$, and B is the one pushed down.

The order can also be repaired without a veto, by giving the required criterion enough weight. Let its weight be $`w_1`$ and let the other weights sum to $`w_{\mathrm{rest}}`$. A response that satisfies it scores at least $`w_1/(w_1+w_{\mathrm{rest}})`$, and one that does not scores at most $`w_{\mathrm{rest}}/(w_1+w_{\mathrm{rest}})`$. The first is always higher only if $`w_1>w_{\mathrm{rest}}`$. Here $`2\lt3`$, which explains the wrong order.

Why not use a veto everywhere? It has two costs. First, if almost no response satisfies the required criteria, a whole group receives zero and nothing is learned, which is the sparse reward of Section 18.2. Second, it amplifies the judge's mistakes. Suppose the judge wrongly rejects criterion (i) of A with probability $`0.1`$. The expected loss is $`0.1\times0.4=0.04`$ under the weighted average and $`0.1\times0.8=0.08`$ under the veto. A veto should therefore be reserved for a few criteria that are both essential and easy to decide, preferably by a program, as with (i) here. If the rubric reward is added to other rewards, Section 15.5.3 discusses how to normalize them.

**How will training exploit a rubric?** However finely the reward is divided, it is still a proxy for the goal. The trouble can lie in two places: the rubric fails to ask about some aspect, or the judge decides wrongly. Take the first case. Suppose we train with a KL penalty. By (12.7), the optimal policy is proportional to $`\pi_{\mathrm{ref}}(y)e^{\kappa R(y)}`$, where $`\kappa=1/\beta`$ and a larger value means stronger optimization. Let $`U(y)`$ be any property of a response, whether or not the rubric asks about it. How does its mean change as optimization becomes stronger? Differentiate with respect to $`\kappa`$:

```math
\begin{aligned}
\frac{d\pi_\kappa(y)}{d\kappa}
&=\pi_\kappa(y)\bigl(R(y)-\mathbb E_{\pi_\kappa}[R]\bigr),\\
\frac{d}{d\kappa}\mathbb E_{\pi_\kappa}[U]
&=\sum_y\pi_\kappa(y)\bigl(R(y)-\mathbb E_{\pi_\kappa}[R]\bigr)U(y)
=\mathrm{Cov}_{\pi_\kappa}(U,R).
\end{aligned}
\qquad\text{(17.9)}
```

An aspect the rubric leaves out changes too, at a rate equal to its covariance with the rubric score under the current policy. It improves along with the score if the two are positively correlated and deteriorates if they are negatively correlated. Only when they are uncorrelated does it stay put for the moment.

### Example 17.2: An aspect the rubric leaves out

Consider two aspects of the explanation: $`a=1`$ means that every step is covered, and $`b=1`$ means that nothing written is wrong. The rubric asks only whether the steps are covered, so the reward is $`a`$. Writing more leaves more room for error, so let $`(a,b)`$ take the values $`(0,0),(0,1),(1,0),(1,1)`$ under the reference policy with probabilities $`0.1,0.5,0.3,0.1`$. The covariance of the two is then $`0.1-0.4\times0.6=-0.14`$. Let the true quality be $`a+3b`$: a wrong statement is much worse than an omission.

The reward depends only on $`a`$, so optimization merely moves probability between the responses with $`a=0`$ and those with $`a=1`$; the proportions within each kind stay the same. Those without errors make up $`1/4`$ when $`a=1`$ and $`5/6`$ when $`a=0`$. With $`p_a`$ for the probability of $`a=1`$,

```math
\mathbb E[b]=0.25p_a+\tfrac56(1-p_a)=\tfrac56-\tfrac7{12}p_a,\qquad
\mathbb E[a+3b]=2.5-0.75p_a.
```

The higher $`p_a`$ is, the lower the true quality. Substituting $`p_a=0.4e^\kappa/(0.4e^\kappa+0.6)`$ gives:

| $`\kappa`$ | Rubric score $`p_a`$ | Fraction without errors $`\mathbb E[b]`$ | True quality |
|---:|---:|---:|---:|
| $`0`$ | $`0.400`$ | $`0.600`$ | $`2.200`$ |
| $`1`$ | $`0.644`$ | $`0.457`$ | $`2.017`$ |
| $`2`$ | $`0.831`$ | $`0.348`$ | $`1.877`$ |
| $`4`$ | $`0.973`$ | $`0.266`$ | $`1.770`$ |

The rubric score is nearly perfect, while the explanations contain more and more errors. The judge decided every criterion correctly here, so a stronger judge would not help. The missing criterion, whether what is written is free of errors, has to be added.

Now let the judge be wrong. Suppose a criterion requires both the calculation and the reason for it, and the reference policy writes both, only the calculation, or neither with probabilities $`0.1,0.4,0.5`$. A weak judge accepts the criterion as soon as it sees the calculation, so the first two kinds score $`1`$. A strong judge gives $`1`$ only to the first. In training with the weak judge the first two kinds earn the same reward, so their ratio stays at $`1:4`$. As optimization becomes stronger, the mean score from the weak judge rises from $`0.5`$ toward $`1`$, but the mean score from the strong judge rises only from $`0.1`$ to $`0.2`$. Four of every five points gained are awarded by mistake.

The two problems are also detected differently. Let a stronger judge that takes no part in the reward score the responses again with the same rubric. If the two curves separate, the training judge is making mistakes. Then let it compare overall quality without seeing the rubric. If the rubric score rises while the overall assessment falls, the rubric is missing something. In the first case, split the ambiguous criteria or use a stronger judge. In the second, add criteria, especially ones that check for errors and verbosity.

**Experiments in the literature.** Both problems appeared in one study [14]. The authors trained a 7B model on medical problems with rubrics, and a judge model decided the criteria one by one. They first used a weak judge, GPT-4o-mini. The training score kept rising. When three stronger judges scored the responses again with the same rubric, and only criteria that all three accepted were counted, the score rose much less. Among the criteria newly judged as satisfied in training, the fraction that all three rejected grew from 39% to 65%. Here the judge was making mistakes.

With a stronger judge, GPT-OSS-120B, this fraction stayed between 15% and 21%. Yet when the responses before and after training were compared directly, without the rubric, those from before training were preferred most of the time. On a seven-point scale, the responses after training were 1.07 higher in completeness, 2.91 lower in conciseness, and 0.85 lower in factual correctness. The judge was now strong enough, and what became worse was exactly what the rubric did not ask about. Here the rubric had omissions.

**Use in training large models.** The simplest way to combine the criteria is to give the judge the whole rubric and let it arrive at one score; in the experiments of *Rubrics as Rewards*, this worked better than a weighted average with fixed weights [13]. DeepSeek-V4 also uses a rubric-guided generative reward model for tasks that are hard to verify [12]. In Kimi K3, the judge first writes a rubric and then uses it to compare the responses in a group in pairs, and wins and losses determine the reward; to keep responses from growing longer and longer, one that exceeds its length budget loses automatically [15]. Such a reward depends on the other responses in the group. Section 15.5.4 explains what it optimizes.

Rubrics can also be combined with executable checks. On some coding tasks, all the responses in a group often pass the tests, and the tests alone then give no signal (Section 15.6). For a subset of tasks with high pass rates, MiMo-V2.6 multiplies the test result by two rubric scores, one for the quality of the implementation and one for the way the problem was solved [19]. A response that fails the tests still receives zero, as if the tests held the veto of (17.8). When all responses pass, the rubric scores can still tell better from worse.

## 17.4 Constructing process labels from continuations

Where do process labels come from? Human review of every reasoning step is expensive. If final answers can be verified automatically, there is a cheaper way: fix a policy that writes continuations, generate several from a given prefix, and score the prefix by the fraction that succeed.

This fraction estimates the success rate of that continuation policy from the current prefix, that is, the value of the prefix. The optional part below derives its mean and variance. Training with outcome rewards alone does not need these derivations.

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
\qquad\text{(17.10)}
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
d_{\mathrm{hard}}(s)=\mathbf1\left\{\sum_jZ_j>0\right\},
\qquad
\mathbb E[d_{\mathrm{hard}}(s)\mid s]
=1-(1-q^\mu(s))^m.
\qquad\text{(17.11)}
```

The hard label depends on both the continuation policy and the number of samples. For outcomes $`(1,1,0,0)`$, the soft label is $`1/2`$ and the hard label is $`1`$. If the true continuation success probability is $`0.1`$, the probability of a positive hard label is $`0.3439`$ with four continuations and approximately $`0.8147`$ with sixteen.

Math-Shepherd compares the two kinds of estimate and trains its reward model on hard labels, which are easier to implement [3]. The authors annotated 160 steps by hand for comparison. With four continuations from each prefix, hard labels were 86% accurate; with more, the accuracy fell, which they attribute to more steps being wrongly marked as positive. Soft labels, in contrast, came closer and closer to the human annotations as continuations were added [3]. This agrees with the formulas above. By (17.10), the variance of a soft label decreases as $`m`$ grows; by (17.11), the larger $`m`$ is, the more easily a prefix with a very small success probability receives the hard label $`1`$.

In RL terms, with binary terminal rewards and $`\gamma=1`$, $`q^\mu(s)=V^\mu(s)`$, so a soft label estimates the value of the prefix under the continuation policy $`\mu`$. It answers whether success can be reached from here, which differs from whether the latest step is logically valid: a weak continuation policy may fail from a correct prefix, while a stronger one may repair an incorrect prefix.

As the policy changes during training, old labels continue to describe the continuation policy that generated them. They can remain useful training data, but for the new policy they are only approximate values, so from time to time the labels should be refreshed with continuations from a more recent policy.

---

Can the value of a prefix be used directly as the immediate reward of each step? A small calculation shows the problem. Let a fixed continuation model succeed from every nonterminal prefix under consideration. Then every label equals $`1`$, even for prefixes that end in a few superfluous `+0` tokens. A reward of $`1`$ for every token before `EOS` gives `3+4 =7 EOS` a total of $`2`$ and `3+4 =7 +0 +0 EOS` a total of $`4`$, although the two `+0` tokens of the latter compute nothing. Both earn the same terminal success reward and the value labels are perfectly accurate, yet adding them up has introduced a preference for length.

The reason is that a value describes everything that follows from the current point, so adding it at every step counts the same success repeatedly. Section 17.5 shows that using differences between adjacent states gives dense feedback without changing the original objective. Before that, we look at another method that needs no process labels.

### 17.4.1 Implicit process rewards

Scoring by continuation requires several extra generations from every prefix, which becomes expensive for long responses. Can we train a reward model with response-level labels only and then read the reward of each token directly from it?

The outcome reward model of Section 17.3.1 gives the whole response one score and leaves the form of the score open. We now give $`r_\psi`$ a special form. Take a language model $`\pi_\psi`$ to be trained and a frozen reference model $`\pi_{\mathrm{ref}}`$, and suppose that both can generate the same responses, that is, the same responses have positive probability under each. Let the score of a response be the log ratio of its probabilities under the two models, multiplied by a coefficient $`\beta>0`$. Since the probability of a response is the product of its token probabilities, the score splits into a sum over tokens:

```math
r_\psi(x,y)=\beta\log\frac{\pi_\psi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
=\sum_{t=1}^{T}r_{\psi,t},
\qquad
r_{\psi,t}=\beta\log\frac{\pi_\psi(a_t\mid s_t)}{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(17.12)}
```

Training is the same as before: use $`r_\psi(x,y)`$ as the score in (17.3) and update $`\psi`$ with response-level labels. After training, the reward $`r_{\psi,t}`$ of every token is available at once, with no steps to label and none to delimit. It is called an **implicit process reward**.

Here is an example. Suppose that the reference model generates `3+4 =7 EOS`, `4+3 =7 EOS`, and `3+4 EOS` with probabilities $`0.5,0.25,0.25`$, and that at some point in training $`\pi_\psi`$ gives them probabilities $`0.6,0.3,0.1`$. Let $`\beta=1`$. The probability that the first token is `3+4`, for instance, changes from $`0.75`$ to $`0.7`$, so its reward is $`\log(0.7/0.75)\approx-0.069`$. Computing the others in the same way gives:

| Response | Token 1 | Token 2 | Token 3 | Score of the response |
|---|---:|---:|---:|---:|
| `3+4 =7 EOS`, success | $`-0.069`$ | $`0.251`$ | $`0`$ | $`0.182`$ |
| `4+3 =7 EOS`, success | $`0.182`$ | $`0`$ | $`0`$ | $`0.182`$ |
| `3+4 EOS`, failure | $`-0.069`$ | $`-0.847`$ |  | $`-0.916`$ |

The label says only that the third response failed. The token rewards nevertheless put almost all of the blame on the premature `EOS`, which stops before any result is written, while the `3+4` that it shares with a successful response is penalized only slightly.

**What do these numbers mean?** Add up the rewards of the tokens already in the prefix and write $`\Phi_\psi(s_t)=\sum_{i\lt t}r_{\psi,i}`$. Let the reference model continue from $`s_t`$ to the end, and take the average of the exponential of the final score:

```math
\begin{aligned}
\mathbb E_{y\sim\pi_{\mathrm{ref}}}\left[e^{r_\psi(x,y)/\beta}\,\middle|\,s_t\right]
&=e^{\Phi_\psi(s_t)/\beta}
\sum_{a_{t:T}}\pi_{\mathrm{ref}}(a_{t:T}\mid s_t)
\frac{\pi_\psi(a_{t:T}\mid s_t)}{\pi_{\mathrm{ref}}(a_{t:T}\mid s_t)}\\
&=e^{\Phi_\psi(s_t)/\beta}.
\end{aligned}
\qquad\text{(17.13)}
```

The second step holds because the probabilities of all continuations under $`\pi_\psi`$ sum to one. Taking logarithms, we see that the prefix score $`\Phi_\psi(s_t)`$ is a kind of average of the final score when the reference model continues from here, with the exponential taken before averaging. In the example, after `3+4` is written,

```math
\frac23e^{0.182}+\frac13e^{-0.916}\approx\frac23(1.2)+\frac13(0.4)\approx0.933,
\qquad \log0.933\approx-0.069,
```

which is exactly the reward of `3+4` in the table. This resembles a continuation label: the continuation policy is $`\pi_{\mathrm{ref}}`$ and an exponential average replaces the ordinary one, but no continuation has to be generated. The reward $`r_{\psi,t}`$ is the change in the prefix score caused by writing token $`t`$.

Equation (17.13) tells us one more thing at $`t=1`$. Since $`\Phi_\psi(s_1)=0`$, the average of $`e^{r_\psi/\beta}`$ under the reference model always equals $`1`$, so the responses to one problem cannot all score high. These scores express only which responses to the same problem are better, and they should be compared within a group.

If these token rewards are added to the terminal reward, does the original objective survive? The result of the next section gives the answer.

## 17.5 When does dense feedback preserve the objective?

A terminal reward arrives only after the response is finished, so earlier actions receive little guidance. Intermediate rewards can help credit assignment, but arbitrary ones can change the optimal policy. If every token earns $`1`$, for instance, a response padded with a few `+0` tokens scores higher. Is there a safe way to add them?

For a fixed state potential $`\Phi(s)`$, change the reward to

```math
r'_t=r_t+\gamma\Phi(s_{t+1})-\Phi(s_t).
\qquad\text{(17.14)}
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
\qquad\text{(17.15)}
```

The intermediate terms cancel, leaving only the two ends. If the potential is zero at terminal states, the return changes only by $`-\Phi(s_1)`$, which does not depend on the actions. This gives the following result, known as potential-based reward shaping [4].

**Theorem 17.1 (Invariance under potential-based shaping).** Suppose that the value functions of the original task are well defined and finite, that the potential $`\Phi`$ is fixed and bounded, that every trajectory terminates after finitely many steps, that $`\Phi=0`$ at every terminal state, and that rewards are shaped by (17.14) with the same discount factor $`\gamma`$ as the original task. Then the discounted returns of all trajectories from the same initial state change by the same constant $`-\Phi(s_1)`$. For any policy $`\pi`$, nonterminal state $`s`$, and action $`a`$,

```math
V'^{\pi}(s)=V^\pi(s)-\Phi(s),\qquad
Q'^{\pi}(s,a)=Q^\pi(s,a)-\Phi(s),\qquad
A'^{\pi}(s,a)=A^\pi(s,a).
```

The ranking of policies is therefore unchanged, and so are the optimal policies.

The proof is short. The first claim is (17.15) with $`\Phi(s_{T+1})=0`$. The same cancellation starting from step $`t`$ gives $`G'_t=G_t-\Phi(s_t)`$. Taking the conditional expectation given $`s_t=s`$ yields $`V'^{\pi}`$, and conditioning also on $`a_t=a`$ yields $`Q'^{\pi}`$. In their difference $`\Phi(s)`$ cancels, so the advantage is unchanged. Finally, the distribution of initial states does not depend on the policy, so the same number $`\mathbb E[\Phi(s_1)]`$ is subtracted from the objective of every policy, and their order stays the same.

In a finite-horizon task, a potential that depends on the remaining time can include that time in the state.

The idea is the same as the baseline in Chapter 15: at a fixed prefix, shaping subtracts an action-independent baseline from the return. With clipping or normalization in the implementation, the actual updates can still differ.

### Example 17.3: Steps left to the answer and the terminal boundary

Stay with the word problem. Define the potential of a nonterminal state as minus the number of steps left before the result is written: $`-2`$ when nothing has been written, $`-1`$ after the expression, and $`0`$ after the result. Define the potential of every state after `EOS` as zero. Let $`\gamma=1`$, and give task reward $`1`$ only when the response ends with the correct answer.

For `3+4 =7 EOS`, the potential sequence is

```math
(-2,-1,0,0).
```

The original rewards are $`(0,0,1)`$, so the shaped rewards are

```math
(0+1,\ 0+1,\ 1+0)=(1,1,1).
```

For `3+4 EOS`, the potential sequence is

```math
(-2,-1,0).
```

The original rewards are $`(0,0)`$ and the shaped rewards are $`(1,1)`$. Thus the two returns change from $`(1,0)`$ to $`(3,2)`$, preserving their difference of $`1`$.

The failed trajectory also receives a positive shaping reward at termination. This is consistent: the objective is determined by the return of the whole trajectory.

If the failed terminal state incorrectly retains potential $`-1`$, its terminal contribution differs from that of successful termination and the condition of Theorem 17.1 no longer holds. Every outcome that the task defines as terminal, including budget exhaustion, should have zero terminal potential.

Truncation by an external collector is different: the task continues, and sampling merely stopped after $`k`$ actions. Keep the potential of the state at the cut. Under a fixed continuation policy, the shaped value is $`V'(s)=V(s)-\Phi(s)`$. Bootstrap with it:

```math
\begin{aligned}
\sum_{t=1}^{k}\gamma^{t-1}r'_t
+\gamma^k\bigl[V(s_{k+1})-\Phi(s_{k+1})\bigr]
&=\sum_{t=1}^{k}\gamma^{t-1}r_t
+\gamma^kV(s_{k+1})-\Phi(s_1).
\end{aligned}
```

The potential at the cut cancels against the bootstrap adjustment. Using the unshaped $`V(s_{k+1})`$ with shaped rewards would leave an extra $`\gamma^k\Phi(s_{k+1})`$ term. For example, cut `3+4 =7 EOS` after `3+4`, with $`\gamma=1`$ and a continuation that certainly succeeds. Then $`V=1`$, $`\Phi=-1`$, and $`V'=2`$ at the cut. The first shaped reward is 1, giving target $`1+2=3`$, consistent with the full shaped return. A task that actually ends at this point instead uses its declared terminal reward and zero terminal potential.

General PRM scores do not have the difference form in (17.14), so Theorem 17.1 does not cover them. Even with the right form, individual parameter updates may differ with and without shaping when samples are finite and estimates have errors; what is preserved is the ranking of policies. If a learned value model provides the potential, freeze it during the update and treat termination and truncation separately as above.

---

**Optional: Do implicit process rewards change the objective?**

This part continues Section 17.4.1. The rewards $`r_{\psi,t}`$ defined there have exactly the difference form: with $`\gamma=1`$ and $`\Phi=\Phi_\psi`$, we have $`r_{\psi,t}=\Phi_\psi(s_{t+1})-\Phi_\psi(s_t)`$ and $`\Phi_\psi(s_1)=0`$. What fails is the terminal condition. When the response is complete, the prefix score equals the score $`r_\psi(x,y)`$ of the whole response, which is generally not zero. By (17.15),

```math
G'_1=R(x,y)+r_\psi(x,y).
```

Adding these rewards therefore changes the objective from the success rate to the success rate plus the average score of the reward model. If, for each problem, all successful responses have the same score and all failed ones share a lower score, the best responses are still the same. If the reward model favors a particular way of writing, the policy will drift toward it.

To leave the objective completely unchanged, set the terminal potential to zero, that is, subtract $`r_\psi(x,y)`$ once more at the last token. For `3+4 EOS`, the shaping rewards change from $`(-0.069,-0.847)`$ to $`(-0.069,0.069)`$, whose sum is zero. The return from step $`t`$ is then $`R(x,y)-\Phi_\psi(s_t)`$, and the prefix score serves only as a baseline.

PRIME compared the two uses in experiments: adding the scores to the reward worked much better than using them only as a baseline [17]. This does not conflict with Theorem 17.1, which guarantees an unchanged objective and says nothing about which version learns faster.

Because the objective has changed, the reward model must keep up with the policy. In every iteration, PRIME therefore updates $`\pi_\psi`$ on fresh responses from the current policy with labels from the verifier, and it subtracts a leave-one-out baseline from the process and terminal rewards separately before adding them. The authors fine-tuned Qwen2.5-Math-7B-Base with SFT and then trained it with PRIME. The method was about 2.5 times as sample-efficient as RLOO with terminal rewards only, and its final training reward was 6.9% higher [17].

---

## 17.6 Inference-time selection and tree search

We have been discussing how to train a model. Success can also be improved by spending more computation at inference time: the parameters stay the same, and we generate more candidates and choose among them. The two are easily confused, so we first look at how search works and then state how it differs from training.

**Best-of-N** generates $`N`$ complete responses and selects the highest-scoring one using a verifier or reward model. With an accurate binary verifier, the probability that at least one candidate is correct rises with $`N`$, as given by (18.1). With an imperfect scorer, a correct candidate may be present and still not be selected.

**Tree search** shares prefixes among candidates and uses intermediate evaluations to decide which branches receive more computation. It therefore needs either a way to evaluate an unfinished response or continuations from that prefix to the end. The following teaching version uses a PUCT selection rule adapted from the search method in AlphaGo Zero [5].

---

**Optional: Selection, expansion, evaluation, and backup in MCTS**

Let a state $`s`$ be a token prefix and an action $`a`$ be the next token. A full reasoning step can also be treated as an action; we must then also decide how candidate steps are generated and what prior probabilities they receive. During search, policy and value-model parameters are fixed; only tree statistics change.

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
\qquad\text{(17.16)}
```

until reaching an unexpanded or terminal node. The constant $`c_{\mathrm{puct}}>0`$ controls exploration. At any expanded node whose outgoing visit counts are all zero, choose a first edge with the largest prior probability, using a fixed rule to break ties. This convention applies both to the root and to newly expanded internal nodes.

**2. Expansion.** At a nonterminal leaf, create candidate actions and their priors. A language-model vocabulary is large, so a practical search may expand only a subset; the unexpanded branches are then out of reach in that search.

**3. Evaluation.** At a terminal leaf, use the task verifier to obtain $`v`$. Otherwise, use $`V_\phi(s)`$ or the average terminal reward of several continuations. All evaluations must use a consistent scale.

**4. Backup.** Along the visited path, update each edge by

```math
N\leftarrow N+1,\qquad W\leftarrow W+v,\qquad Q\leftarrow W/N.
\qquad\text{(17.17)}
```

This is a single-agent task with only a terminal reward and $`\gamma=1`$, so the same value is backed up at every depth. There is no need to alternate the sign as in a two-player zero-sum game.

**A numerical selection and backup.** Suppose the root has candidate actions `3+4` and `4+3`, with

```math
P_{\texttt{3+4}}=0.7,\quad P_{\texttt{4+3}}=0.3,\quad
N_{\texttt{3+4}}=9,\quad N_{\texttt{4+3}}=1,\quad
Q_{\texttt{3+4}}=0.5,\quad Q_{\texttt{4+3}}=0.6,
```

and $`c_{\mathrm{puct}}=1`$. Their selection scores are

```math
0.5+0.7\frac{\sqrt{10}}{10}\approx0.7214
```

and

```math
0.6+0.3\frac{\sqrt{10}}2\approx1.0743.
```

The next simulation therefore chooses `4+3`. If its backed-up value is $`v=1`$, then $`W_{\texttt{4+3}}`$ changes from $`0.6`$ to $`1.6`$ and $`N_{\texttt{4+3}}`$ from $`1`$ to $`2`$, giving $`Q_{\texttt{4+3}}=0.8`$. The tree's estimate changes; the policy parameter $`\theta`$ does not.

After the simulation budget is exhausted, one common decision rule chooses the root action with the most visits. Another samples according to

```math
\pi_{\mathrm{search}}(a\mid s)\propto
N(s,a)^{1/\tau_{\mathrm{search}}}.
```

This search distribution generally differs from the model's own distribution.

---

MCTS can concentrate computation on promising prefixes, but can also repeatedly pursue branches that a value model overestimates. The number of branches, the cost of evaluating a prefix, whether mistakes can be repaired, and how steps are divided all matter. Whether search improves on best-of-N at equal cost is an empirical question.

Now return to the difference between search and training. Best-of-N and MCTS change how a fixed model is used; the weights are not updated. Training begins when selected responses are used for SFT, or when search trajectories, outcomes, and distributions are used in a specified RL update. Search data then come from an altered behavior distribution and should not be treated as independent samples from the original model. Chapter 21 examines the resulting filtering and distillation loops.

## 17.7 A complete RLVR training interface

The parts of this chapter can now be connected: generate responses, verify them, construct learning signals, and update the parameters. Algorithm 17.1 uses terminal binary rewards and grouped sampling and leaves the optimizer open.

### Algorithm 17.1: An RLVR training loop with terminal rewards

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

Evaluation should distinguish three quantities: single-response success, the probability that at least one candidate is correct within a fixed budget, and the probability that the scorer finally selects a correct answer. The last two vary with the number of candidates, so comparisons must use the same budget. Chapter 23 derives the finite-sample pass@k estimator used in code-generation evaluation [6].

Higher single-response accuracy is also different from solving more problems under repeated sampling. Yue et al. compared models before and after RLVR [8]. With one attempt per problem, the trained model is more accurate; as the number of attempts $`k`$ grows, the pass@k of the base model catches up and then overtakes it. On the mathematics benchmark Minerva, for example, a 32B model at $`k=128`$ scored about 9 percentage points higher before training than after. Training concentrates probability on solutions that already succeed often, so for problems that used to be solved only occasionally, a correct answer may become harder to reach. The comparison mainly used models that were public at the time, on mathematics, code, and visual reasoning; whether longer training or other tasks change the conclusion is discussed in detail in Section 21.8.

---

**Optional: When the problem contains an image**

Draw the word problem as a picture that shows the 3 original pens and the 4 new ones, and let the text ask only “How many pens are there?” Do the formulas above change? The input is now an image $`I`$ and a text $`q`$. The response $`y`$ is still a token sequence whose probabilities multiply, so

```math
\nabla_\theta\log\pi_\theta(y\mid I,q)
=\sum_{t=1}^T\nabla_\theta\log\pi_\theta(a_t\mid I,q,a_{1:t-1}).
```

The image appears only in the condition. It is given and is not an action of the policy, so it has no log-probability term of its own and does not enter the loss. If the encoder that processes the image is trained too, its parameters are part of $`\theta`$, and gradients flow back to it through the conditioning input. The formulas of REINFORCE, PPO, and GRPO need no change.

What must be replaced is the verifier. When the question is how many pens there are, checking the final answer still suffices. If the problem says “draw a box around the new pens”, the response is a rectangle and must be compared with an annotated one. A common measure is **intersection over union** (IoU), the area of the intersection divided by the area of the union. Suppose the annotated box spans horizontal coordinates $`0`$ to $`2`$, the response spans $`1`$ to $`3`$, and both span vertical coordinates $`0`$ to $`2`$. The intersection has area $`2`$ and the union $`4+4-2=6`$, so the IoU is $`1/3`$. It can serve directly as the reward, or success can be declared only above a threshold. A verifier that checks only the final answer also gains a new blind spot: the model may misread the image and still happen to answer correctly.

Qwen3-VL was trained in this way [16]. Its reasoning stage mixes text tasks with multimodal ones, including mathematics, code, logic, visual grounding, and visual puzzles, each of which can be verified by rules or a code executor; the general stage that follows adds feedback from judge models. When the model was trained to call tools while examining an image, the developers also found that it degenerated into making a single tool call whatever the problem required. They added a reward that compares the actual number of calls with a number estimated in advance.

---

## 17.8 Summary

This chapter discussed where rewards come from, how to check them, and how they enter training. The contents are summarized as follows.

- Section 17.1 introduced reinforcement learning with verifiable rewards (RLVR). The name refers to the source of the reward and leaves the optimizer open. Before using a source of feedback, we should know what it checks and what it does not. A formal proof checker, which checks a proof step by step, is an especially clean verifier.
- Section 17.2 used two responses to show that a defective verifier can reverse the gradient completely. More samples or lower variance do not help in that case; the verification rule itself must be repaired.
- Section 17.3 compared outcome supervision with process supervision, which differ in where the labels are attached. Before a process reward model is trained, the meaning of a “correct step” must be defined. Different rules for combining step scores into one number introduce different preferences. The scores of a generative verifier can be averaged to reduce random fluctuation, but errors shared by all the analyses remain.
- Section 17.3.5 discussed tasks without a reference answer. The requirements are divided into criteria that can be decided one by one and then combined into a reward. A weighted average may let a response win without meeting an essential requirement. A veto avoids this, but makes the reward sparser and amplifies wrong decisions. An aspect the rubric leaves out changes too, improving if it is positively correlated with the rubric score and deteriorating if negatively, so checks by a judge outside the reward are needed.
- Section 17.4 constructed process labels automatically from continuations. A soft label estimates the value of a prefix under a fixed continuation policy. Whether the latest step is logically valid is a separate question, and the labels cannot be added up step by step as immediate rewards. Section 17.4.1 wrote the score of a response as the log probability ratio of two language models. Training with response-level labels alone then yields an implicit process reward for every token.
- Section 17.5 introduced potential-based reward shaping. Adding the difference between the potentials of adjacent states gives dense feedback. By Theorem 17.1, as long as the potential is fixed and is zero at terminal states, the advantage function, the ranking of policies, and the optimal policies are all unchanged. Implicit process rewards have the difference form but are not zero at the terminal state, so adding them to the reward changes the objective.
- Section 17.6 discussed best-of-N and MCTS. Both change how a fixed model is used without updating its parameters, so gains from search should be kept separate from gains from training.
- Section 17.7 connected these parts into a complete RLVR training procedure (Algorithm 17.1). It also pointed out that evaluation should distinguish single-response success, the probability that at least one candidate is correct, and the probability that the scorer selects a correct answer. A model that is more accurate in one attempt may still fall behind its untrained version when many attempts are allowed. When a problem contains an image, the update formulas stay the same; what changes is the conditioning input and the verifier.

The update methods in Chapters 15 and 16 start from given rewards. This chapter explained how those rewards are obtained and when they can be trusted. Even with well-designed rewards, a long training run may stall or go astray, which is the subject of Chapter 18.

## 17.9 Questions and answers

**Q: Is a reference answer enough to enable RLVR?**

No. We also need a way to extract answers and judge equivalence, and useful learning signals must be reachable within the sampling budget. If every generated response fails, even a well-defined reward offers little guidance. The continuation feedback of Section 17.4 and the curricula of Section 18.2 address this difficulty.

**Q: Is process feedback always preferable to outcome feedback?**

Not always. Process feedback can locate errors more precisely, but may introduce ambiguous step definitions, annotation noise, and length preferences. A comparison should give both the same data and compute; otherwise we cannot tell whether a difference comes from the kind of feedback or from the budget.

**Q: Can implicit process rewards show which step is logically wrong?**

Not directly. They come from labels on whole responses only. The reward $`r_{\psi,t}`$ says whether, after this token is written, the prospects improve or worsen when the reference model continues. This is close to the third meaning in Section 17.3.2, the chance of success from the current prefix. A wrong step that is often corrected later need not receive a low reward.

**Q: Is a rubric better the more criteria it has and the finer they are?**

Not necessarily. Splitting a requirement makes each criterion easier to decide and covers more aspects. In a weighted average, however, more criteria leave a smaller share for the essential one, which is how B beats C in Example 17.1. If all the new criteria ask whether something is mentioned, responses will also grow longer. When adding criteria, check the weight or the veto of the essential ones, and include criteria that look for errors and verbosity.

**Q: Is maximum-likelihood training on correct filtered responses a policy-gradient method?**

It also uses generated data, but its loss is not automatically REINFORCE or PPO. The relationship depends on selection probabilities, sample weights, and gradient formulas. Chapter 21 develops this connection.

**Q: Does backing up values in MCTS train the value model?**

No. Equation (17.17) modifies tree statistics. Training $`V_\phi`$ additionally requires targets, a loss, and an optimization step on $`\phi`$.

## 17.10 Exercises and solutions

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

**Solution.** Equation (17.15) gives returns $`1`$ and $`2`$, reversing their ranking. The condition of zero terminal potential in Theorem 17.1 therefore cannot be dropped; the potential-difference form alone is not enough.

### Exercise 17.4: Search and parameter learning

Run MCTS twice on the same fixed model, using more simulations in the second run, and observe higher task success. Does this show that the model's single-response policy has improved? What changes if the selected search responses are used for SFT before single-response accuracy is measured again?

**Solution.** In the first case it has not improved: the model's weights and policy are unchanged, and the higher success comes from the larger search budget. The second procedure includes parameter training and can test whether the resulting single-response policy improves. It still requires fixed decoding conditions and independent evaluation tasks.

### Exercise 17.5: A loophole in a rubric

(a) A rubric has four criteria. The first is required and has weight $`w`$; the other three have weight $`1`$ each. With scores given by (17.7), how large must $`w`$ be to guarantee that a response failing the first criterion always scores lower than one satisfying it? (b) Let $`a,b\in\{0,1\}`$ be two aspects of a response, with a rubric that asks only about $`a`$. Under the reference policy, $`b=1`$ has probability $`0.5`$ when $`a=1`$ and $`0.9`$ when $`a=0`$. The true quality is $`a+\lambda b`$ with $`\lambda>0`$. For which $`\lambda`$ does the true quality fall as the rubric score rises? (c) Add a criterion of equal weight that checks $`b`$. On which responses does the policy concentrate under strong optimization?

**Solution.** (a) A response that satisfies the first criterion scores at least $`w/(w+3)`$, and one that does not scores at most $`3/(w+3)`$, so $`w>3`$ is required. (b) The reward depends only on $`a`$, so optimization leaves the conditional probability of $`b`$ given $`a`$ unchanged. With $`p_a`$ for the probability of $`a=1`$,

```math
\mathbb E[a+\lambda b]=p_a+\lambda\bigl(0.5p_a+0.9(1-p_a)\bigr)
=0.9\lambda+(1-0.4\lambda)p_a.
```

When the coefficient $`1-0.4\lambda`$ is negative, that is, when $`\lambda>2.5`$, the true quality falls as $`p_a`$ rises. (c) The reward becomes $`(a+b)/2`$, which is largest for responses with $`a=b=1`$. These have positive probability under the reference policy, so the policy concentrates on them under strong optimization, and the true quality is then also the highest possible.

### Exercise 17.6: A reward model that favors one way of writing

Continue the example of Section 17.4.1 with $`\beta=1`$, but let $`\pi_\psi`$ give `3+4 =7 EOS`, `4+3 =7 EOS`, and `3+4 EOS` the probabilities $`0.45,0.45,0.10`$. (a) Calculate the token rewards of the first two responses. (b) The terminal reward for success is $`1`$. After all token rewards are added, what is the return of each of the three responses, and which one will the policy favor? (c) What happens if the terminal potential is set to zero?

**Solution.** (a) Under $`\pi_\psi`$, the first token is `3+4` with probability $`0.55`$, and `=7` follows it with probability $`0.45/0.55`$. The rewards of `3+4 =7 EOS` are therefore $`\log(0.55/0.75)\approx-0.310`$, $`\log\frac{0.45/0.55}{2/3}\approx0.205`$, and $`0`$, with sum about $`-0.105`$. Those of `4+3 =7 EOS` are $`\log(0.45/0.25)\approx0.588`$, $`0`$, and $`0`$. (b) The three returns are about $`0.895`$, $`1.588`$, and $`-0.916`$. The first two responses both succeed, and each originally had return $`1`$. The policy will now favor `4+3 =7 EOS`, a preference that comes from the reward model and has nothing to do with the task. (c) The shaping rewards of every response sum to zero, so the returns are again $`1,1,0`$, and the two successful responses are equal.

## References

1. DeepSeek-AI et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature, 2025, “DeepSeek-R1” and Methods “Reward design”. Rule-based reasoning rewards, broad alignment and staged training. [Published paper](https://www.nature.com/articles/s41586-025-09422-z).
2. Lightman et al. *Let's Verify Step by Step*. ICLR 2024. A fixed generator is used to compare reward models trained with outcome and process supervision. [Published paper](https://openreview.net/forum?id=v8L0pN6EOi); [versioned technical text](https://arxiv.org/html/2305.20050v1).
3. Wang et al. *Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations*. ACL 2024, pp. 9426–9439, DOI: 10.18653/v1/2024.acl-long.510. [Published paper](https://aclanthology.org/2024.acl-long.510/). Automatic labels, reranking, and process PPO are in Sections 3.3–3.5 of the preprint, and the analysis of label quality is in Section 5.2: [arXiv:2312.08935v2](https://arxiv.org/html/2312.08935v2).
4. Ng, A. Y., Harada, D., and Russell, S. *Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping*. ICML, 1999. [Author-hosted paper](https://aima.cs.berkeley.edu/~russell/papers/icml99-shaping.pdf).
5. Silver et al. *Mastering the Game of Go without Human Knowledge*. Nature **550**, 354–359, 2017. [DOI](https://doi.org/10.1038/nature24270) and [accessible paper copy](https://ai6034.mit.edu/wiki/images/Nature24270_AlphaGoZero.pdf). The Methods section describes PUCT and backup; our text-prefix example is a single-agent adaptation.
6. Chen et al. *Evaluating Large Language Models Trained on Code*. arXiv:2107.03374v2, 2021, Section 2.1 and Appendix A. Source of the pass@k estimator developed in Chapter 23. [Versioned paper](https://arxiv.org/html/2107.03374v2).
7. Gao, L., Schulman, J., and Hilton, J. *Scaling Laws for Reward Model Overoptimization*. ICML 2023. Controlled proxy- and reference-model experiments using PPO and best-of-N. [Published paper](https://proceedings.mlr.press/v202/gao23h.html).
8. Yue et al. *Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?*. arXiv:2504.13837v5, 24 November 2025. Empirical comparisons of reasoning coverage at different sampling budgets. [Versioned paper](https://arxiv.org/html/2504.13837v5).
9. Qwen Team. *QwQ-32B: Embracing the Power of Reinforcement Learning*. 6 March 2025, “Reinforcement Learning”. Verifiable reasoning feedback followed by general RL. [Official article](https://qwenlm.github.io/blog/qwq-32b/).
10. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1, 2025, Sections 4.1–4.4. Learnable reasoning-task selection and general reward sources. [Official technical report](https://arxiv.org/html/2505.09388v1).
11. Shao et al. *DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning*. arXiv:2511.22570v1, 2025, Sections 2.1–2.3. Verifier, meta-verification and proof-generation training. [Original paper](https://arxiv.org/html/2511.22570v1).
12. DeepSeek-AI. *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*. arXiv:2606.19348v1, 2026, Section 5.1.1, “Generative Reward Model”. Rubric-guided generative reward modeling. [Official technical report](https://arxiv.org/html/2606.19348v1).
13. Gunjal et al. *Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains*. arXiv:2507.17746v2, 2025, Sections 2.2, 3.2, 4, and 5. Rubrics generated per problem, and aggregation by weighted sum or by an overall judgment. With Qwen2.5-7B, the relative gains over a direct overall score were up to 31% on the medical benchmark HealthBench and 7% on the science benchmark GPQA-Diamond; the same judge, GPT-4o-mini, supplied both the HealthBench scores and the training rewards. [Versioned paper](https://arxiv.org/abs/2507.17746v2).
14. Mahmoud et al. *Reward Hacking in Rubric-Based Reinforcement Learning*. arXiv:2605.12474v1, 2026, Sections 2–4 and Table 11. Experiments with Qwen2.5-7B: wrong credit under weak judges, and hacking caused by omissions in the rubric. [Versioned paper](https://arxiv.org/abs/2605.12474v1).
15. Kimi Team. *Kimi K3: Open Frontier Intelligence*. arXiv:2607.24653v2, 2026, Section 4.1.2, “Agentic Generative Reward Model”. Rewards from rubric-based pairwise comparison within a group. [Versioned paper](https://arxiv.org/abs/2607.24653v2).
16. Bai et al. *Qwen3-VL Technical Report*. arXiv:2511.21631v2, 2025, Sections 4.4 and 4.5. Verifiable rewards for multimodal tasks and the tool-calling reward. [Versioned paper](https://arxiv.org/abs/2511.21631v2).
17. Cui et al. *Process Reinforcement through Implicit Rewards*. arXiv:2502.01456v2, 26 September 2025, Sections 3.1, 3.2, 4.3, 5.4, and Appendix C. Implicit process rewards, online updates, and a comparison of their use as rewards and as a baseline. Appendix C views the process rewards as potential-based shaping and concludes that the optimal policy is unchanged; by the calculation in Section 17.5, that also requires zero potential at the terminal state. [Versioned paper](https://arxiv.org/html/2502.01456v2).
18. Ren et al. *DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition*. arXiv:2504.21801v2, 18 July 2025, Section 2.3 and “Reward Hacking in Reinforcement Learning” in Section 3.2. Rewards from the Lean checker, and exploitation of a defect in the checker. [Official technical report](https://arxiv.org/html/2504.21801v2).
19. Xiaomi LLM-Core Team. *MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement*. arXiv:2610.11959v1, 8 October 2026, Section 4.3.1, Equation (2). Rewards that multiply the test result by rubric scores. [Official technical report](https://arxiv.org/html/2610.11959v1).

The numerical examples and the generative-verifier example in this chapter are teaching constructions.

---

[Previous: Objectives and Stability for Long Responses](16-stable-reasoning-optimization.md) · [Contents](../README.md) · [Next: Exploration, Entropy, and Reward Hacking](18-exploration-entropy-and-reward-hacking.md)
