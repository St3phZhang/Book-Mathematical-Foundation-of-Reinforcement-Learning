# Chapter 11 From Language Modeling to Sequential Decision-Making

> This chapter builds on the states, actions, and trajectories introduced in Chapter 1 of the original book and the policy gradient methods in Chapter 9. We will learn how to describe language generation as a decision problem, distinguish a target token supplied by a dataset from an action sampled by a policy, and identify the objectives used in pretraining, supervised fine-tuning, preference learning, and reinforcement learning.

## 11.1 Motivating example: Why does one model need several training methods?

Consider a task in which a model must describe a route from the upper-left corner of a small grid to the lower-right corner. It may produce either of two successful routes, or it may stop before reaching the goal. We would like the model to understand the task, produce valid commands, and choose a preferred route when several routes are valid.

These requirements lead to different learning signals. Reading route descriptions can teach the relationship between commands and the environment. Following demonstrations can teach an answer format. Comparing two routes can express a preference. Executing a generated route can provide a success or failure reward. All these procedures may update a neural network by gradient descent, but they use different data distributions, objectives, and gradient estimates.

The original book has already explained how to optimize a parameterized policy. We now apply that idea to language generation. The next-token distribution becomes a policy, and a response becomes a sequence of actions. Our first task is to identify the random variables in each training procedure. The Llama 3, InstructGPT, and DeepSeek-R1 reports provide concrete examples of training pipelines; their stages and ordering differ.[1–3] We will use these reports to locate the methods, while deriving the mathematical ideas in a small problem that can be checked by hand.

## 11.2 A text-based grid world

### 11.2.1 Environment, commands, and responses

We introduce a four-cell navigation task that will be used throughout this supplement. Coordinates are written as row and column. Rows increase downward, and columns increase to the right.

| Coordinate | Meaning |
|---|---|
| $`(0,0)`$ | Start $`S`$ |
| $`(0,1)`$ | Upper-right cell |
| $`(1,0)`$ | Lower-left cell |
| $`(1,1)`$ | Goal $`G`$ |

The commands `R`, `D`, `L`, and `U` move right, down, left, and up. An attempted move outside the grid leaves the position unchanged. The token `STOP` terminates the response and serves as the end-of-sequence token, or EOS, in this example. After generation ends, a verifier executes the command sequence. The reward is 1 if the final position is the goal and 0 otherwise.

For now, the model generates the entire response before receiving feedback. In [Chapter 18](18-multiturn-agent-rl.md), it will instead take an action, receive an observation, and then decide what to do next.

To keep the calculations small, first restrict the response space to three possibilities.

| Response | Command sequence | Length $`T`$, including `STOP` | Reward $`R(x,y)`$ |
|---|---|---:|---:|
| $`y_A`$ | `R D STOP` | 3 | 1 |
| $`y_B`$ | `D R STOP` | 3 | 1 |
| $`y_C`$ | `R STOP` | 2 | 0 |

This restriction defines a finite teaching problem. A real language model has a much larger vocabulary and response space. The three probabilities below are a complete distribution only for the restricted problem.

### 11.2.2 From response probabilities to token probabilities

Suppose the response probabilities are

```math
\pi(y_A\mid x)=\frac12,\qquad
\pi(y_B\mid x)=\frac14,\qquad
\pi(y_C\mid x)=\frac14.
\qquad\text{(11.1)}
```

We can recover the token policy by adding the probabilities of leaves that share a prefix and then conditioning. For example,

```math
P(R)=P(y_A)+P(y_C)=\tfrac34,\qquad
P(D\mid R)=\frac{P(y_A)}{P(y_A)+P(y_C)}=\tfrac23.
```

Applying the same rule at the remaining prefixes gives the following token policy.

| Existing prefix | Distribution of the next token |
|---|---|
| Empty prefix | $`P(R)=3/4,\ P(D)=1/4`$ |
| `R` | $`P(D)=2/3,\ P(STOP)=1/3`$ |
| `D` | $`P(R)=1`$ |
| `R D` or `D R` | $`P(STOP)=1`$ |

For example, $`P(y_A)=(3/4)(2/3)(1)=1/2`$. A response probability is the product of the conditional probabilities along its path. A probability at a single position is therefore insufficient to determine how likely the complete response is.

```mermaid
flowchart TD
    S["Empty prefix"] -->|"R: 3/4"| R["R"]
    S -->|"D: 1/4"| D["D"]
    R -->|"D: 2/3"| A["R D STOP: reward 1"]
    R -->|"STOP: 1/3"| C["R STOP: reward 0"]
    D -->|"R: 1"| B["D R STOP: reward 1"]
```

The leaves include the final `STOP` action, which has probability 1 on the two successful paths. We will continue to include termination tokens explicitly in the formulas.

## 11.3 A language model as a decision process

Let an input be sampled as $`x\sim\mathcal D`$, and let the generated response be $`y=(a_1,\ldots,a_T)`$. At step $`t`$, define

```math
s_t=(x,a_1,\ldots,a_{t-1}),\qquad
a_t\sim\pi_\theta(\cdot\mid s_t).
\qquad\text{(11.2)}
```

An action is a token. The state contains the input and the tokens generated so far. In this single-turn problem, there is no external feedback during generation, so the transition is deterministic: append the new token to the prefix. A Transformer may represent the policy, but the policy gradient derivation does not depend on its internal architecture.

Given an input, the response probability and its logarithm are

```math
\pi_\theta(y\mid x)
=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),\qquad
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t).
\qquad\text{(11.3)}
```

Assume at most $`H`$ actions can be generated. A response that produces EOS ends immediately. A prefix that reaches $`H`$ without EOS is recorded as a separate, truncated outcome. In both cases, (11.3) multiplies only the probabilities of actions that were actually sampled. The truncation flag is determined by the budget rule; we must not invent an additional EOS action and multiply by its probability. EOS-terminated and truncated outcomes together form a finite sample space whose probabilities sum to 1. An unbounded-length model would require additional conditions, such as almost-sure termination.

If the task gives a reward only when the response is complete, write

```math
r_t=0\quad(t\lt T),\qquad r_T=R(x,y),\qquad
G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k.
\qquad\text{(11.4)}
```

Throughout this supplement, $`r_t`$ denotes the reward received **after** action $`a_t`$. The original book often writes that reward as $`r_{t+1}`$; this is only an index shift. In our finite-horizon example, the objective is final success, and we take $`\gamma=1`$. Every generated position then has the same return $`R(x,y)`$. Long responses create difficulties in sampling and credit assignment. Introducing $`\gamma\lt1`$ also changes the objective and should be justified separately.

**Response-level and token-level descriptions.** We can also treat the entire response $`y`$ as one action in a contextual bandit. This description is useful for DPO, group baselines, and response-level KL divergence. The token-level description retains prefixes, stopping decisions, intermediate values, and process rewards. When both describe the same response distribution and terminal objective, they are consistent. Length normalization, local clipping, and other approximations can make their implemented update rules differ.

## 11.4 The objectives of conventional pretraining and supervised fine-tuning

Sections 11.4–11.5 answer two questions in sequence: which data distribution likelihood training fits, and how sampled reward defines a policy gradient. Establishing the pretraining/SFT objective first lets us compare both the training signal and the source of the samples.

### 11.4.1 The dataset supplies the next token

Let a text sequence in the corpus be $`z=(z_1,\ldots,z_N)`$. Conventional autoregressive pretraining minimizes the negative log-likelihood

```math
\mathcal L_{\mathrm{NTP}}(\theta)
=-\mathbb E_{z\sim\mathcal D_{\mathrm{text}}}
\left[\sum_{t=1}^{N}\log\pi_\theta(z_t\mid z_{\lt t})\right].
\qquad\text{(11.5)}
```

Both the prefix and the target token come from the dataset. Predicting the next token from the recorded prefix is called *teacher forcing*. If the model predicts an incorrect token at one position, that prediction does not automatically replace the dataset token in subsequent training prefixes.

For a fixed prefix $`s`$, let $`p_{\mathrm{data}}(a\mid s)`$ be the data distribution. Its cross-entropy with the model satisfies

```math
\begin{aligned}
H(p_{\mathrm{data}},\pi_\theta)
&=-\sum_a p_{\mathrm{data}}(a\mid s)\log\pi_\theta(a\mid s)\\
&=H(p_{\mathrm{data}})
+D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert\pi_\theta).
\end{aligned}
\qquad\text{(11.6)}
```

The entropy of the data distribution does not depend on $`\theta`$. Thus, with a sufficiently expressive model and successful optimization, minimizing cross-entropy fits the data's conditional distribution. In Chapter 12, we will compare this KL direction with the regularizer used in policy optimization.

### 11.4.2 Supervised fine-tuning changes the data and the scored positions

Supervised fine-tuning, or SFT, uses an input and a demonstrated response $`(x,y^*)`$. A common objective is

```math
\mathcal L_{\mathrm{SFT}}(\theta)
=-\mathbb E_{(x,y^*)\sim\mathcal D_{\mathrm{demo}}}
\sum_t m_t\log\pi_\theta(y_t^*\mid x,y_{\lt t}^*).
\qquad\text{(11.7)}
```

The mask $`m_t`$ specifies whether a position contributes to the loss. For example, a training procedure may score assistant responses while excluding user inputs, padding, and selected template positions. The mask is part of the training objective and must be specified together with the data format.

Conventional pretraining and SFT both use maximum likelihood. They differ in their data sources, task distributions, formatting, and loss masks. The use of Adam, SGD, or backpropagation does not determine whether a training procedure is reinforcement learning. To make that distinction, we must inspect its objective and sampling process.

### 11.4.3 A counterexample: Matching a sampled label is not maximum likelihood

Suppose that, after one fixed prefix, the dataset contains token $`A`$ with probability $`0.7`$ and token $`B`$ with probability $`0.3`$. Let the model assign probability $`p`$ to $`A`$.

Maximum likelihood solves

```math
\min_p\ -0.7\log p-0.3\log(1-p).
\qquad\text{(11.8)}
```

For $`0\lt p\lt1`$, the derivative is

```math
-\frac{0.7}{p}+\frac{0.3}{1-p}
=\frac{p-0.7}{p(1-p)}.
```

It is negative below $`0.7`$ and positive above $`0.7`$, so the unique minimum is $`p=0.7`$. Now define a different experiment. The model samples a token, the dataset independently supplies a token, and the model receives reward 1 if the two match. The expected reward is

```math
J_{\mathrm{match}}(p)=0.7p+0.3(1-p)=0.3+0.4p.
\qquad\text{(11.9)}
```

This objective is maximized at $`p=1`$. It rewards always selecting the more frequent token, whereas cross-entropy fits the entire conditional distribution.

This example shows that the source of the data does not determine the objective. We next derive an update whose expectation is taken over the model’s own sampled responses. The training-stage map in Section 11.6 locates the related pretraining questions.

## 11.5 Deriving a policy gradient from response rewards

We now let the model generate its own responses and maximize

```math
J(\theta)=\mathbb E_{x\sim\mathcal D}
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[R(x,y)].
\qquad\text{(11.10)}
```

Assume first that the reward function does not depend on $`\theta`$, the response space is finite, and all probabilities whose logarithms we differentiate are positive. For one fixed input,

```math
\begin{aligned}
\nabla_\theta J_x
&=\nabla_\theta\sum_y\pi_\theta(y\mid x)R(x,y)\\
&=\sum_y\nabla_\theta\pi_\theta(y\mid x)R(x,y)\\
&=\sum_y\pi_\theta(y\mid x)
\nabla_\theta\log\pi_\theta(y\mid x)R(x,y)\\
&=\mathbb E_{y\sim\pi_\theta}
\left[R(x,y)\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
\qquad\text{(11.11)}
```

The third line uses $`\nabla p=p\nabla\log p`$, and the last line uses (11.3). This is the REINFORCE construction from Chapter 9 of the original book, applied to language generation.[4] The reward need not be differentiable. Successful navigation or passing a program test can supply a discrete reward; the differentiated quantity is the policy probability.

For $`B`$ independent input-response samples, an estimator is

```math
\widehat g=\frac1B\sum_{i=1}^{B}
R(x_i,y_i)\sum_{t=1}^{T_i}\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t}).
\qquad\text{(11.12)}
```

An automatic differentiation system can obtain this update by minimizing

```math
\widehat{\mathcal L}_{\mathrm{PG}}
=-\frac1B\sum_i\mathrm{sg}[R(x_i,y_i)]
\sum_t\log\pi_\theta(a_{i,t}\mid s_{i,t}),
\qquad\text{(11.13)}
```

where $`\mathrm{sg}`$ means *stop gradient*: retain the numerical value, but do not differentiate through its computation. For the fixed sampled responses,
$`\nabla_\theta\widehat{\mathcal L}_{\mathrm{PG}}=-\widehat g`$. Gradient descent on this sample loss therefore performs a stochastic ascent step on expected reward. The numerical sample loss is an expression for constructing the update; it is not itself the expected return $`J`$.

A reward can explicitly depend on the policy parameters, as happens when it contains a current-policy log probability in a KL penalty. We must then check the total derivative. We cannot assume that stopping the gradient through every parameter-dependent reward is valid. Chapter 12 will examine the relevant cancellation.

### Example 11.1: Update directions for three responses

Assign logits $`\theta_A,\theta_B,\theta_C`$ to the three responses, and use a softmax to obtain (11.1). The derivative of a softmax probability is

```math
\frac{\partial\pi_j}{\partial\theta_i}
=\pi_j(\mathbf1\{i=j\}-\pi_i).
```

Substituting into $`J=\sum_j\pi_jR_j`$ gives

```math
\frac{\partial J}{\partial\theta_i}
=\sum_jR_j\pi_j(\mathbf1\{i=j\}-\pi_i)
=\pi_iR_i-\pi_i\sum_j\pi_jR_j
=\pi_i(R_i-J).
\qquad\text{(11.14)}
```

Here $`J=0.5+0.25=0.75`$, so

```math
\nabla_\theta J=(0.125,\ 0.0625,\ -0.1875).
\qquad\text{(11.15)}
```

The logits of both successful responses increase, while the logit of the failed response decreases. The components sum to zero. This agrees with the fact that adding the same constant to all softmax logits leaves the probabilities unchanged.

Now parameterize the token policy instead. Let $`p`$ be the probability of choosing `R` at the first position and $`q`$ the probability of choosing `D` after prefix `R`. All other actions remain deterministic. The three leaf probabilities are $`\pi(y_A)=pq`$, $`\pi(y_B)=1-p`$, and $`\pi(y_C)=p(1-q)`$. Since only $`y_A`$ and $`y_B`$ receive reward 1,

```math
J(p,q)=pq+(1-p)=1-p(1-q).
\qquad\text{(11.16)}
```

Take $`p=3/4`$, $`q=2/3`$, with $`p=\sigma(\alpha)`$ and $`q=\sigma(\eta)`$. Here $`\sigma(z)=1/(1+e^{-z})`$ maps an unconstrained logit to a probability and satisfies $`\sigma'(z)=\sigma(z)(1-\sigma(z))`$. The chain rule therefore gives

```math
\frac{\partial J}{\partial\alpha}
=-p(1-p)(1-q)=-\frac1{16},\qquad
\frac{\partial J}{\partial\eta}
=pq(1-q)=\frac16.
\qquad\text{(11.17)}
```

Under the present policy, choosing `D` first always succeeds. The update therefore reduces the first-step probability of `R`, while also increasing the probability of continuing with `D` after `R`. Both changes improve expected success. Different parameterizations have different coordinate gradients, so the individual entries of (11.15) and (11.17) should not be compared directly.

## 11.6 Locating the stages of a training pipeline

To understand a training pipeline, ask four questions: Where do the data come from? What feedback is available? Which objective is optimized? How are samples generated and parameters updated?

| Stage or method | Typical data or feedback | Main objective | Relationship to RL |
|---|---|---|---|
| Conventional and continued pretraining | Next tokens in raw text | Cross-entropy or maximum likelihood | Usually self-supervised learning |
| SFT and cold-start demonstrations | Instructions and high-quality responses | Negative log-likelihood of response tokens | Usually supervised learning |
| Reward modeling | Human or AI comparisons | Predict comparison outcomes | Trains a possible feedback model for RL |
| PPO-based RLHF | Policy-generated responses scored by a reward model | Regularized expected reward | Direct policy optimization |
| Direct preference optimization | Preferred and dispreferred responses | Fit policy-relative preference scores | Connected to regularized reward maximization; original offline DPO has no rollout-and-policy-gradient loop |
| RL with verifiable rewards, or RLVR | Generated responses scored by a verifier | Expected task reward | A reward category; the policy optimizer is a separate choice |
| Tool use and multi-turn agent RL | Actions, observations, and trajectory rewards | Expected interaction return | Requires histories and credit assignment across turns |
| Filtering, self-training, and distillation | Selected responses or teacher distributions | Weighted likelihood or distribution matching | Can alternate with RL; each update has its own objective |

These mechanisms are combined in different orders. A comparison of documented recipes makes the distinction concrete.

| Documented model | Post-training arrangement relevant here | What the example teaches |
|---|---|---|
| InstructGPT | Demonstration SFT → comparison reward model → PPO, with a pretraining-likelihood mixture in PPO-ptx [2] | Learning the evaluator and optimizing the policy are separate steps |
| Llama 3 | Repeated reward-ranked selection, SFT, and DPO on refreshed data [1] | DPO can coexist with a reward model used elsewhere in the pipeline |
| Llama 4 | Lightweight SFT → online RL → lightweight DPO [5] | Preference fitting and online reward optimization can serve different stages |
| DeepSeek-R1 | Cold-start SFT, reasoning RL, selected-data SFT, and a later mixed-task RL stage [3] | Successful RL outputs can become the next stage's supervised data |

The R1-Zero experiment omits the cold-start SFT stage; that does not make it a universal prescription for starting every RL run.[3] Chapter 20 reconstructs the R1 data and checkpoint dependencies in detail. Here we only locate the mathematical interfaces.

Actual adoption and mathematical transparency are different questions. Llama 4's official description establishes that online RL is used, but does not identify its optimizer.[5] The same caution applies when a closed-model report says “reasoning RL.” We will derive methods where the necessary details are public and avoid assigning undisclosed implementations to a familiar algorithm name.

```mermaid
flowchart TD
    A["Text and pretraining"] --> B["Base model"]
    B --> C["SFT or cold start"]
    C --> D["Preference data"]
    D --> E["Reward modeling and PPO"]
    D --> J["Direct preference optimization"]
    C --> F["Verifiable tasks and environments"]
    B --> F
    F --> G["RLVR or multi-turn policy optimization"]
    E --> H["Evaluation and data selection"]
    J --> H
    G --> H
    H --> I["Distillation or another training round"]
    I --> C
```

An edge indicates one possible data or model dependency. The main path uses conventional pretraining as its starting point. RL objectives for raw-text continued training remain a research boundary introduced briefly in Chapter 20 and developed optionally in Appendix E; they are not a required additional stage in this map.

## 11.7 From equations to training tensors

### 11.7.1 Which tokens are actions?

Prompt tokens condition the policy, but the user or dataset supplies them. They do not automatically belong in the log probability of the model's response actions. Similarly, tool outputs in a multi-turn task are supplied by the environment. A policy gradient sums over actions actually generated by the model. A token's presence in a training tensor does not establish that it was a policy action.

EOS is also a generated decision. Removing it from a response probability can discard a learning signal about when to stop. Padding aligns tensors and does not represent an action, so it must be excluded.

### 11.7.2 What changes when a sum becomes an average?

For one response, (11.11) contains the **sum** of the action log-probability gradients. Replacing that sum with an average within each response gives

```math
\frac1B\sum_i R_i\frac1{T_i}
\sum_t\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
\qquad\text{(11.18)}
```

For a fixed response space and a parameter-independent terminal reward, this is the score-function estimator for the objective $`\mathbb E[R(x,y)/T(y)]`$. It generally differs from (11.12). Each position in a longer response receives a smaller coefficient.

Another common choice divides by the total number of valid tokens in the batch. For one fixed batch, this multiplies the unnormalized gradient by a shared scalar. Across batches, that scalar varies with the random response lengths. It can therefore affect the effective step size and the statistical weighting of samples. Chapter 16 will examine these choices in reasoning optimization.

### Algorithm 11.1: Basic response-level REINFORCE

```text
Inputs: prompt distribution D, policy πθ, reward R, finite generation budget H.
Goal: increase E[R(x,y)], without a KL penalty or a value model.

Repeat:
    Sample a batch of prompts x from D.
    Generate responses y with the current policy πθ.
    Record all generated tokens and their termination status.
    Evaluate R(x,y) for each response.
    Compute log πθ(a_t | x,a_<t) at generated positions.
    Exclude prompt and padding positions.
    L ← -mean_over_responses[
             stop_gradient(R) × sum_over_generated_positions(log πθ)
         ].
    Take one gradient-descent step on θ, then discard these trajectories.
```

The generation policy must match the policy at which the gradient is evaluated. Caching trajectories, updating repeatedly on the same responses, or changing the sampling distribution through temperature or top $`p`$ sampling requires further analysis. Chapters 13 and 19 respectively address local policy updates and behavior-policy corrections.

## 11.8 Questions and answers

**Q1. Pretraining also favors correct tokens. Why is it usually not called RL?**

Maximum likelihood can be given various reward or control interpretations, but the actual training rule still matters. Conventional next-token prediction evaluates dataset-provided prefixes and labels and differentiates cross-entropy. In (11.10), the expectation is over responses sampled by the policy. Equations (11.8) and (11.9) demonstrate that the resulting objectives can have different optima.

**Q2. Generation is sequential. Does every language model training method therefore optimize an MDP objective?**

The generation process can be modeled as sequential decision-making, while training may still use imitation, preference classification, or another criterion. The model's representation and its training objective should be described separately.

**Q3. If only the final answer is scored, do earlier tokens receive no gradient?**

Equation (11.11) differentiates the log probability of the entire response. Every policy-generated token can receive a learning signal. The difficulty is variance and credit assignment: a single terminal score does not identify each token's contribution.

**Q4. Is the full text prefix always the complete state of an agent?**

It is sufficient for the generation problem defined in this chapter. A tool environment may contain hidden state, and a context window may omit part of the history. Chapter 18 distinguishes the environment state from the agent's visible history.

## 11.9 Exercises and solution outlines

**Exercise 11.1.** Replace the probabilities in (11.1) with $`(0.2,0.5,0.3)`$. Construct consistent prefix probabilities and calculate the success rate.

**Solution outline.** At the first position, $`P(R)=0.5`$ and $`P(D)=0.5`$. After `R`, $`P(D)=0.2/0.5=0.4`$ and $`P(STOP)=0.6`$. The remaining actions stay deterministic. The success rate is $`0.2+0.5=0.7`$.

**Exercise 11.2.** Prove (11.14) for softmax probabilities. Explain why the three gradient components sum to zero.

**Solution outline.** Substitute
$`\partial\pi_j/\partial\theta_i=\pi_j(\mathbf1\lbrace i=j\rbrace -\pi_i)`$
into the derivative of $`J=\sum_j\pi_jR_j`$. This gives $`\pi_i(R_i-J)`$. Summing over $`i`$ yields $`J-J\sum_i\pi_i=0`$.

**Exercise 11.3.** Two responses have reward 1 and lengths 2 and 10. If a position in each has the same score-function gradient, how do the coefficients at those positions compare under per-response length averaging? Does this establish that the shorter response's total probability must increase more?

**Solution outline.** The coefficients differ by a factor of 5. This does not determine the changes in complete response probabilities. The number of positions, the directions of their score-function gradients, and parameter sharing also affect the update.

**Exercise 11.4.** Replace the data probabilities in (11.9) with $`(q,1-q)`$. Find the optimum $`p`$ for cross-entropy and for the matching reward.

**Solution outline.** Cross-entropy is minimized at $`p=q`$. The matching reward is
$`1-q+p(2q-1)`$, so its optimum is $`p=1`$ if $`q>1/2`$ and $`p=0`$ if $`q\lt1/2`$. Every $`p`$ is optimal when $`q=1/2`$. In particular, the matching reward does not uniquely reward reporting the true distribution: it is not a strictly proper scoring rule.

## References

1. Grattafiori et al. *The Llama 3 Herd of Models*. 2024; checked version: arXiv v3, 23 November 2024. Sections 3–4 describe pretraining and post-training. [Paper](https://arxiv.org/abs/2407.21783v3).
2. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022; checked version: arXiv v1, 4 March 2022. Section 3 and Figure 2 describe the demonstration, reward-model, and policy-optimization stages. [Paper](https://arxiv.org/abs/2203.02155v1).
3. DeepSeek-AI et al. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. First released in 2025; checked version: arXiv v2, 4 January 2026. Used for the distinction between R1-Zero, cold-start R1, and distillation. [Paper](https://arxiv.org/abs/2501.12948v2).
4. Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. *Machine Learning* 8, 229–256, 1992. The original REINFORCE paper. [Published article](https://doi.org/10.1007/BF00992696).
5. Meta. *The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation*. 2025. “Post-training our new models” documents the lightweight SFT, online RL, and lightweight DPO sequence; it does not disclose a named RL optimizer. [Official article](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).

The grid, probability tables, and numerical derivations in this chapter are original teaching constructions for this supplement. They are not reported results of large language model training.

---

[Contents](../README.md) · [Next: Reward Modeling and KL Regularization](12-reward-and-kl.md)
