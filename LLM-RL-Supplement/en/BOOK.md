# Reinforcement Learning for Language Models: Mathematical Principles and Algorithms

An independent supplement to *Mathematical Foundations of Reinforcement Learning*, Chapters 11–21.

English edition. Independently written with AI assistance; not an official continuation written or endorsed by the original author. Preparation and review dates are recorded in the accompanying review log.

[Chapter files and shared code](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/main/LLM-RL-Supplement/en) · Repository revision `main`.

This reading edition includes every chapter, worked exercises, notation, an algorithm map, a source guide, and reproducibility notes. Chapter-local reference numbers restart in each chapter.

<a id="contents"></a>

## Contents

- [Chapter 11 From Language Modeling to Sequential Decision-Making](#chapter-11)
- [Chapter 12 From Preferences to Rewards and KL Regularization](#chapter-12)
- [Chapter 13 From Advantage Estimation to PPO and RLHF](#chapter-13)
- [Chapter 14 Direct Preference Optimization in Training Pipelines](#chapter-14)
- [Chapter 15. From REINFORCE to RLOO and GRPO](#chapter-15)
- [Chapter 16. Objectives and Stability for Long Responses](#chapter-16)
- [Chapter 17. Verifiable Rewards, Process Supervision, and Exploration](#chapter-17)
- [Chapter 18 Reinforcement Learning for Multi-Turn Tool-Using Agents](#chapter-18)
- [Chapter 19 Behavior Policies, Asynchronous Sampling, and Training Systems](#chapter-19)
- [Chapter 20 Pretraining, Self-Training, Reinforcement Learning, and Distillation](#chapter-20)
- [Chapter 21 From Hand Calculations to Credible Experimental Conclusions](#chapter-21)
- [Appendix A: Notation and terminology](#notation)
- [Appendix B: Training mechanisms and a guide to reading implementations](#algorithms)
- [Appendix C: Sources and the scope of the evidence](#sources)
- [Appendix D: Validation and reproducibility](#validation)
- [Appendix E: Optional research extension — RL objectives derived from ordinary text](#research-extension)

---

<a id="chapter-11"></a>

<a id="chapter-11--chapter-11-from-language-modeling-to-sequential-decision-making"></a>

# Chapter 11 From Language Modeling to Sequential Decision-Making

> This chapter builds on the states, actions, and trajectories introduced in Chapter 1 of the original book and the policy gradient methods in Chapter 9. We will learn how to describe language generation as a decision problem, distinguish a target token supplied by a dataset from an action sampled by a policy, and identify the objectives used in pretraining, supervised fine-tuning, preference learning, and reinforcement learning.

<a id="chapter-11--111-motivating-example-why-does-one-model-need-several-training-methods"></a>

## 11.1 Motivating example: Why does one model need several training methods?

Consider a task in which a model must describe a route from the upper-left corner of a small grid to the lower-right corner. It may produce either of two successful routes, or it may stop before reaching the goal. We would like the model to understand the task, produce valid commands, and choose a preferred route when several routes are valid.

These requirements lead to different learning signals. Reading route descriptions can teach the relationship between commands and the environment. Following demonstrations can teach an answer format. Comparing two routes can express a preference. Executing a generated route can provide a success or failure reward. All these procedures may update a neural network by gradient descent, but they use different data distributions, objectives, and gradient estimates.

The original book has already explained how to optimize a parameterized policy. We now apply that idea to language generation. The next-token distribution becomes a policy, and a response becomes a sequence of actions. Our first task is to identify the random variables in each training procedure. The Llama 3, InstructGPT, and DeepSeek-R1 reports provide concrete examples of training pipelines; their stages and ordering differ.[1–3] We will use these reports to locate the methods, while deriving the mathematical ideas in a small problem that can be checked by hand.

<a id="chapter-11--112-a-text-based-grid-world"></a>

## 11.2 A text-based grid world

<a id="chapter-11--1121-environment-commands-and-responses"></a>

### 11.2.1 Environment, commands, and responses

We introduce a four-cell navigation task that will be used throughout this supplement. Coordinates are written as row and column. Rows increase downward, and columns increase to the right.

| Coordinate | Meaning |
|---|---|
| $`(0,0)`$ | Start $`S`$ |
| $`(0,1)`$ | Upper-right cell |
| $`(1,0)`$ | Lower-left cell |
| $`(1,1)`$ | Goal $`G`$ |

The commands `R`, `D`, `L`, and `U` move right, down, left, and up. An attempted move outside the grid leaves the position unchanged. The token `STOP` terminates the response and serves as the end-of-sequence token, or EOS, in this example. After generation ends, a verifier executes the command sequence. The reward is 1 if the final position is the goal and 0 otherwise.

For now, the model generates the entire response before receiving feedback. In [Chapter 18](#chapter-18), it will instead take an action, receive an observation, and then decide what to do next.

To keep the calculations small, first restrict the response space to three possibilities.

| Response | Command sequence | Length $`T`$, including `STOP` | Reward $`R(x,y)`$ |
|---|---|---:|---:|
| $`y_A`$ | `R D STOP` | 3 | 1 |
| $`y_B`$ | `D R STOP` | 3 | 1 |
| $`y_C`$ | `R STOP` | 2 | 0 |

This restriction defines a finite teaching problem. A real language model has a much larger vocabulary and response space. The three probabilities below are a complete distribution only for the restricted problem.

<a id="chapter-11--1122-from-response-probabilities-to-token-probabilities"></a>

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

<a id="chapter-11--113-a-language-model-as-a-decision-process"></a>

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

<a id="chapter-11--114-the-objectives-of-conventional-pretraining-and-supervised-fine-tuning"></a>

## 11.4 The objectives of conventional pretraining and supervised fine-tuning

Sections 11.4–11.5 answer two questions in sequence: which data distribution likelihood training fits, and how sampled reward defines a policy gradient. Establishing the pretraining/SFT objective first lets us compare both the training signal and the source of the samples.

<a id="chapter-11--1141-the-dataset-supplies-the-next-token"></a>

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

<a id="chapter-11--1142-supervised-fine-tuning-changes-the-data-and-the-scored-positions"></a>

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

<a id="chapter-11--1143-a-counterexample-matching-a-sampled-label-is-not-maximum-likelihood"></a>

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

<a id="chapter-11--115-deriving-a-policy-gradient-from-response-rewards"></a>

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

<a id="chapter-11--example-111-update-directions-for-three-responses"></a>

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

<a id="chapter-11--116-locating-the-stages-of-a-training-pipeline"></a>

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

<a id="chapter-11--117-from-equations-to-training-tensors"></a>

## 11.7 From equations to training tensors

<a id="chapter-11--1171-which-tokens-are-actions"></a>

### 11.7.1 Which tokens are actions?

Prompt tokens condition the policy, but the user or dataset supplies them. They do not automatically belong in the log probability of the model's response actions. Similarly, tool outputs in a multi-turn task are supplied by the environment. A policy gradient sums over actions actually generated by the model. A token's presence in a training tensor does not establish that it was a policy action.

EOS is also a generated decision. Removing it from a response probability can discard a learning signal about when to stop. Padding aligns tensors and does not represent an action, so it must be excluded.

<a id="chapter-11--1172-what-changes-when-a-sum-becomes-an-average"></a>

### 11.7.2 What changes when a sum becomes an average?

For one response, (11.11) contains the **sum** of the action log-probability gradients. Replacing that sum with an average within each response gives

```math
\frac1B\sum_i R_i\frac1{T_i}
\sum_t\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
\qquad\text{(11.18)}
```

For a fixed response space and a parameter-independent terminal reward, this is the score-function estimator for the objective $`\mathbb E[R(x,y)/T(y)]`$. It generally differs from (11.12). Each position in a longer response receives a smaller coefficient.

Another common choice divides by the total number of valid tokens in the batch. For one fixed batch, this multiplies the unnormalized gradient by a shared scalar. Across batches, that scalar varies with the random response lengths. It can therefore affect the effective step size and the statistical weighting of samples. Chapter 16 will examine these choices in reasoning optimization.

<a id="chapter-11--algorithm-111-basic-response-level-reinforce"></a>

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

<a id="chapter-11--118-questions-and-answers"></a>

## 11.8 Questions and answers

**Q1. Pretraining also favors correct tokens. Why is it usually not called RL?**

Maximum likelihood can be given various reward or control interpretations, but the actual training rule still matters. Conventional next-token prediction evaluates dataset-provided prefixes and labels and differentiates cross-entropy. In (11.10), the expectation is over responses sampled by the policy. Equations (11.8) and (11.9) demonstrate that the resulting objectives can have different optima.

**Q2. Generation is sequential. Does every language model training method therefore optimize an MDP objective?**

The generation process can be modeled as sequential decision-making, while training may still use imitation, preference classification, or another criterion. The model's representation and its training objective should be described separately.

**Q3. If only the final answer is scored, do earlier tokens receive no gradient?**

Equation (11.11) differentiates the log probability of the entire response. Every policy-generated token can receive a learning signal. The difficulty is variance and credit assignment: a single terminal score does not identify each token's contribution.

**Q4. Is the full text prefix always the complete state of an agent?**

It is sufficient for the generation problem defined in this chapter. A tool environment may contain hidden state, and a context window may omit part of the history. Chapter 18 distinguishes the environment state from the agent's visible history.

<a id="chapter-11--119-exercises-and-solution-outlines"></a>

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

<a id="chapter-11--references"></a>

## References

1. Grattafiori et al. *The Llama 3 Herd of Models*. 2024; checked version: arXiv v3, 23 November 2024. Sections 3–4 describe pretraining and post-training. [Paper](https://arxiv.org/abs/2407.21783v3).
2. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022; checked version: arXiv v1, 4 March 2022. Section 3 and Figure 2 describe the demonstration, reward-model, and policy-optimization stages. [Paper](https://arxiv.org/abs/2203.02155v1).
3. DeepSeek-AI et al. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. First released in 2025; checked version: arXiv v2, 4 January 2026. Used for the distinction between R1-Zero, cold-start R1, and distillation. [Paper](https://arxiv.org/abs/2501.12948v2).
4. Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. *Machine Learning* 8, 229–256, 1992. The original REINFORCE paper. [Published article](https://doi.org/10.1007/BF00992696).
5. Meta. *The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation*. 2025. “Post-training our new models” documents the lightweight SFT, online RL, and lightweight DPO sequence; it does not disclose a named RL optimizer. [Official article](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).

The grid, probability tables, and numerical derivations in this chapter are original teaching constructions for this supplement. They are not reported results of large language model training.

---

[Contents](#contents) · [Next: Reward Modeling and KL Regularization](#chapter-12)

---

<a id="chapter-12"></a>

<a id="chapter-12--chapter-12-from-preferences-to-rewards-and-kl-regularization"></a>

# Chapter 12 From Preferences to Rewards and KL Regularization

> This chapter builds on the policy representation in Chapter 11 and the value functions and Bellman equations in Chapters 2–3 of the original book. We will turn response comparisons into a trainable reward model, explain the role of a reference policy, derive the optimal KL-regularized response distribution, and connect that result to token-by-token decisions.

<a id="chapter-12--121-why-do-we-need-another-evaluation-criterion"></a>

## 12.1 Why do we need another evaluation criterion?

Chapter 11 expressed a response probability as

```math
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\qquad s_t=(x,a_{\lt t}).
```

In supervised fine-tuning, a target response is supplied and its probability is increased. A task may provide a different kind of information: both responses are valid, but one is preferred. In the four-cell navigation task, both `R D STOP` and `D R STOP` reach the goal. A user may prefer the first because of a route constraint. Such a comparison does not specify a unique correct token at every position.

We retain the three responses but introduce a new reward.

| Response | Commands | Basic task success | Route-preference reward in this chapter |
|---|---|---:|---:|
| $`y_A`$ | `R D STOP` | 1 | 2 |
| $`y_B`$ | `D R STOP` | 1 | 1 |
| $`y_C`$ | `R STOP` | 0 | 0 |

The final column defines the teaching reward $`R=(2,1,0)`$, replacing the success reward $`(1,1,0)`$ from Chapter 11. This change lets us distinguish task completion from a preferred way of completing the task. The numerical results below apply to this finite candidate set.

We will answer two questions.

1. Can response comparisons be used to learn a scalar function $`r_\psi(x,y)`$ that describes preferences?
2. Once that function is learned, should the policy increase the probabilities of high-scoring responses without restriction?

The first question leads to reward modeling. The second leads to KL regularization. An RLHF pipeline connects both components to policy optimization; InstructGPT provides a documented example.[1]

The separation has an earlier foundation: Christiano et al. learned rewards from comparisons of behavior segments, and Stiennon et al. applied the comparison–reward–policy sequence to language summarization.[3,14] These examples establish the source of the learning signal. They do not identify human preference with an error-free task reward.

<a id="chapter-12--122-the-bradleyterry-preference-model"></a>

## 12.2 The Bradley–Terry preference model

<a id="chapter-12--1221-from-a-score-difference-to-a-comparison-probability"></a>

### 12.2.1 From a score difference to a comparison probability

Let $`y_1`$ and $`y_2`$ be responses to the same input $`x`$. A common model assumes that the log odds of preferring $`y_1`$ equal the difference between the response scores:

```math
\log\frac{P(y_1\succ y_2\mid x)}{1-P(y_1\succ y_2\mid x)}
=r_\psi(x,y_1)-r_\psi(x,y_2).
\qquad\text{(12.1)}
```

Here $`y_1\succ y_2`$ means that the annotator prefers $`y_1`$. Write the probability as $`p`$ and the score difference as $`d`$. Then

```math
\frac{p}{1-p}=e^d,\qquad
p=\frac{e^d}{1+e^d}=\sigma(d),
```

where $`\sigma(d)=1/(1+e^{-d})`$. Hence

```math
P_\psi(y_1\succ y_2\mid x)
=\sigma\big(r_\psi(x,y_1)-r_\psi(x,y_2)\big).
\qquad\text{(12.2)}
```

This is the Bradley–Terry model applied to response comparisons.[6] In its classical positive-strength parameterization, assigning strength $`w_i=e^{r_i}`$ gives $`P(i\succ j)=w_i/(w_i+w_j)`$, which is the same formula.

Equation (12.2) is a statistical assumption, not a definition of human preference. It allows different annotators to disagree and repeated comparisons to produce different outcomes. For scores $`(2,1,0)`$,

```math
P(y_A\succ y_B)=\sigma(1)\approx0.7311,\qquad
P(y_A\succ y_C)=\sigma(2)\approx0.8808.
```

A higher-scoring response need not win every comparison. A larger score difference makes its modeled probability of winning closer to 1.

<a id="chapter-12--1222-from-maximum-likelihood-to-a-training-loss"></a>

### 12.2.2 From maximum likelihood to a training loss

Represent a comparison as $`(x,y_w,y_l)`$, where $`y_w`$ is the preferred response and $`y_l`$ is the dispreferred response. Under independent observations, the likelihood is the product of their comparison probabilities. Taking the negative logarithm and dividing by the number of observations gives

```math
L_{\mathrm{RM}}(\psi)
=-\frac1N\sum_{i=1}^{N}
\log\sigma\big(r_\psi(x_i,y_{w,i})-r_\psi(x_i,y_{l,i})\big).
\qquad\text{(12.3)}
```

This is a supervised learning loss. Training a reward model does not itself require a policy gradient. A differentiable $`r_\psi`$ can be trained using the stochastic gradient methods introduced in Chapter 6 of the original book.

For a single comparison, let $`d=r_\psi(x,y_w)-r_\psi(x,y_l)`$. Then

```math
\ell(d)=\log(1+e^{-d}),\qquad
\frac{d\ell}{dd}=\sigma(d)-1.
\qquad\text{(12.4)}
```

If $`d`$ is small or negative, the model has not explained the comparison well, and the update strongly increases the score difference. If $`d`$ is already large, the gradient from the same observation becomes smaller. Implementations can evaluate the loss as `softplus(-d)` to avoid directly exponentiating large numbers.

**Example 12.1: Inferring a score difference from repeated comparisons.** Suppose $`y_A`$ wins 8 of 10 comparisons with $`y_B`$. With $`p=\sigma(d)`$, the empirical negative log-likelihood is

```math
\ell(d)=-8\log\sigma(d)-2\log(1-\sigma(d)).
```

Its derivative is $`10\sigma(d)-8`$. The optimum therefore satisfies

```math
\sigma(d^*)=0.8,\qquad
d^*=\log\frac{0.8}{0.2}=\log4\approx1.3863.
```

If $`y_A`$ wins all 10 comparisons, the unregularized likelihood keeps improving as $`d\to+\infty`$, and no finite optimal difference exists. A unanimous finite dataset does not establish that the underlying score difference is infinite. Finite sampling and overfitting must still be considered.

<a id="chapter-12--1223-what-can-comparison-data-identify"></a>

### 12.2.3 What can comparison data identify?

For any function $`c(x)`$ of the input alone, replacing the reward with

```math
\widetilde r_\psi(x,y)=r_\psi(x,y)+c(x)
```

leaves every within-input score difference unchanged. Preference data therefore do not identify an absolute reward origin. If the graph of compared responses is disconnected, the relative offsets of different connected components are also unidentified.

The reward scale is different. With the sigmoid temperature fixed at 1, multiplying scores by a constant generally changes comparison probabilities. If instead we write $`\sigma((r_1-r_2)/\tau)`$ and learn $`\tau`$ as well, score scale and temperature become confounded.

A scalar score also cannot represent all possible preferences. Suppose the true pairwise probabilities satisfy

```math
P(A\succ B)>\tfrac12,\qquad
P(B\succ C)>\tfrac12,\qquad
P(C\succ A)>\tfrac12.
```

Equation (12.2) would require $`r_A>r_B`$, $`r_B>r_C`$, and $`r_C>r_A`$, a contradiction. A larger reward network does not remove this restriction. Conflicting groups of annotators, changing evaluation criteria, or cyclic preferences may require a richer feedback model.

<a id="chapter-12--123-reward-models-and-value-models"></a>

## 12.3 Reward models and value models

A critic also outputs a number, but it answers a different question from a reward model.

| Object | Input and output | Question it answers | Typical training signal |
|---|---|---|---|
| Reward model $`r_\psi(x,y)`$ | Input and completed response $`\to`$ score | How well does this response satisfy the evaluation criterion? | Human or AI comparisons and ratings |
| Value model $`V_\phi(s_t)`$ | Current prefix $`\to`$ expected remaining return | How much return is expected if the policy continues from this prefix? | Rollout returns or TD targets |
| Policy $`\pi_\theta(a_t\mid s_t)`$ | Current prefix $`\to`$ token distribution | Which action should be taken next? | Policy optimization objective |

A reward model may remain frozen during a round of policy training. A value model generally has to follow changes in the policy: the expected return from the same prefix can improve as the policy improves. A model that ranks completed responses accurately is not automatically an accurate value estimator for incomplete prefixes.

We consistently use $`\theta`$ for policy parameters, $`\psi`$ for reward-model parameters, and $`\phi`$ for value-model parameters.

<a id="chapter-12--124-why-add-a-kl-penalty"></a>

## 12.4 Why add a KL penalty?

If we maximize only $`\mathbb E_{y\sim\pi}[r_\psi(x,y)]`$, an optimal distribution over a finite response set places all its probability on highest-scoring responses. For real language tasks, a learned reward is only an approximation on limited data. Optimization can concentrate probability on its errors. Empirical reward-overoptimization studies illustrate this failure mode; their particular scaling laws depend on the experimental setting.[8]

One approach is to fix a reference policy $`\pi_{\mathrm{ref}}`$ and optimize

```math
J_\beta(\pi)
=\mathbb E_{x\sim\mathcal D}\left[
\mathbb E_{y\sim\pi(\cdot\mid x)}R(x,y)
-\beta D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\big)
\right],\quad\beta>0.
\qquad\text{(12.5)}
```

The reward $`R`$ may be a frozen reward model or a verifier. The direction of KL is specified by the formula: the expectation is under the current policy, and the denominator is the reference policy.

For a fixed input,

```math
D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})
=\sum_y\pi(y\mid x)\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
```

A response with zero reference probability and positive current probability gives infinite KL. We must therefore specify the support. For the derivation below, assume a finite response set, strictly positive reference probabilities, and finite rewards. In an infinite response space, additional conditions, including a finite partition function, are needed.

Equation (12.5) can also be obtained as a Lagrangian for maximizing reward subject to a KL constraint. Choosing a fixed $`\beta`$, however, does not by itself solve the dual problem for a prescribed constraint threshold.

<a id="chapter-12--1241-deriving-the-optimal-policy"></a>

### 12.4.1 Deriving the optimal policy

Suppress $`x`$ temporarily and write $`p_y=\pi(y\mid x)`$ and $`q_y=\pi_{\mathrm{ref}}(y\mid x)`$. We seek

```math
\max_{p_y\ge0,\ \sum_y p_y=1}
\left[\sum_y p_yR_y-\beta\sum_y p_y\log\frac{p_y}{q_y}\right].
\qquad\text{(12.6)}
```

Introduce a multiplier $`\alpha`$ for the normalization constraint:

```math
\mathcal F(p,\alpha)=\sum_y p_yR_y
-\beta\sum_y p_y\log\frac{p_y}{q_y}
+\alpha\left(\sum_y p_y-1\right).
```

At an interior stationary point,

```math
R_y-\beta\left(\log\frac{p_y}{q_y}+1\right)+\alpha=0.
```

Rearranging gives $`p_y=q_y\exp(R_y/\beta)\exp(\alpha/\beta-1)`$. The last factor is shared by all responses. Normalization therefore yields

```math
\boxed{
\pi^*(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)\exp(R(x,y)/\beta)}{Z(x)},
\quad
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp(R(x,y)/\beta).
}
\qquad\text{(12.7)}
```

Our assumptions make every probability in (12.7) positive, consistent with the interior calculation. The optional argument below proves global optimality, including comparison with boundary distributions. This result concerns optimization over all response distributions.[2] A restricted neural-network family may not represent $`\pi^*`$ exactly, and gradient optimization need not find the best member of that family.

---

**Optional: Proving global optimality using nonnegative KL divergence**

Equation (12.7) implies $`\log\pi^*(y)=\log q_y+R_y/\beta-\log Z`$. Thus,

```math
\begin{aligned}
\beta D_{\mathrm{KL}}(p\|p^*)
&=\beta\sum_y p_y\log\frac{p_y}{q_y}
-\sum_y p_yR_y+\beta\log Z,\\
J_\beta(p)&=\beta\log Z-\beta D_{\mathrm{KL}}(p\|p^*).
\end{aligned}
```

KL divergence is nonnegative and, under the stated finite-support assumptions, vanishes only when $`p=p^*`$. Hence (12.7) is the unique optimum, and the optimal objective value is $`\beta\log Z`$.

---

<a id="chapter-12--1242-a-numerical-calculation"></a>

### 12.4.2 A numerical calculation

Take reference probabilities $`(0.5,0.25,0.25)`$, rewards $`(2,1,0)`$, and $`\beta=1`$. The unnormalized weights are

```math
(0.5e^2,\ 0.25e,\ 0.25)
\approx(3.694528,\ 0.679570,\ 0.250000).
```

Their sum is $`Z\approx4.624099`$, giving

```math
\pi^*\approx(0.798973,\ 0.146963,\ 0.054065).
```

Further calculation gives

```math
\mathbb E_{\pi^*}R\approx1.744908,\quad
D_{\mathrm{KL}}(\pi^*\|\pi_{\mathrm{ref}})\approx0.213627,\quad
J_1(\pi^*)\approx1.531281=\log Z.
```

The reference policy's objective is $`0.5\times2+0.25\times1=1.25`$. A policy concentrated entirely on $`y_A`$ obtains reward 2, but its KL is $`\log2`$, so its regularized objective is about $`1.306853`$. This is lower than $`1.531281`$. The optimum balances reward and the cost of changing the distribution.

Three properties follow directly from (12.7).

1. Adding the same $`c(x)`$ to all rewards multiplies every numerator and $`Z(x)`$ by $`e^{c(x)/\beta}`$, leaving the policy unchanged.
2. Multiplying both rewards and $`\beta`$ by the same positive constant leaves the policy unchanged. Reward normalization and the KL coefficient must therefore be interpreted together.
3. As $`\beta\to\infty`$, the policy approaches the reference. As $`\beta\to0^+`$, probability concentrates on maximum-reward responses. If several responses tie, their limiting relative probabilities follow the reference distribution.

<a id="chapter-12--125-from-response-level-kl-to-token-level-penalties"></a>

## 12.5 From response-level KL to token-level penalties

Autoregressive factorization gives

```math
\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
=\sum_{t=1}^{T}
\log\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(12.8)}
```

Denote the term indexed by $`t`$ by $`k_t`$. Taking expectation over current-policy responses yields the KL chain rule:

```math
\begin{aligned}
D_{\mathrm{KL}}\big(\pi_\theta(y\mid x)\|\pi_{\mathrm{ref}}(y\mid x)\big)
&=\mathbb E_{y\sim\pi_\theta}\left[\sum_t k_t\right]\\
&=\sum_{t=1}^{H}\sum_s d_{\theta,t}(s\mid x)
D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)\big).
\end{aligned}
\qquad\text{(12.9)}
```

Here $`d_{\theta,t}(s\mid x)=P_{\pi_\theta}(T\ge t,s_t=s\mid x)`$ is the probability that generation is still active and its prefix is $`s`$. Its sum over $`s`$ is $`P(T\ge t\mid x)`$, which may be smaller than 1. Equation (12.9) uses a finite horizon, includes generated EOS actions, and treats all post-termination terms as zero. Both policies use the same deterministic budget rule for truncation.

The prefix weights are induced by the current policy. Averaging uncorrected samples from a different behavior policy generally does not give an unbiased estimate of current-policy response KL.

**Checking the chain rule on the grid.** Keep the reference distribution $`(0.5,0.25,0.25)`$ and consider a current policy $`(0.6,0.25,0.15)`$. Both choose `R` first with probability $`0.75`$, so the root KL is zero. After `R`, the current probabilities of `D` and `STOP` are $`(0.8,0.2)`$, while the reference probabilities are $`(2/3,1/3)`$. All other decisions are deterministic. Consequently,

```math
D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})
=0.75\left[0.8\log\frac{0.8}{2/3}
+0.2\log\frac{0.2}{1/3}\right]
\approx0.032769.
```

The direct response calculation is $`0.6\log(0.6/0.5)+0.25\log1+0.15\log(0.15/0.25)`$, with the same value. The factor $`0.75`$ is necessary: the conditional KL at prefix `R` is paid only when that prefix is reached. Chapters 13 and 14 will examine this same candidate policy using different update objectives.

**A sample can be negative.** If a sampled token has lower current probability than reference probability, then $`k_t\lt0`$. This does not violate nonnegativity of KL, which is a property of the correctly weighted expectation.

For a terminal task reward, define

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}R(x,y)-\beta k_t.
\qquad\text{(12.10)}
```

With $`\gamma=1`$, the trajectory return is $`R(x,y)-\beta\sum_tk_t`$. Chapter 13 uses these stepwise rewards to estimate advantages. This penalty changes the optimization objective; it does not guarantee that the reward model remains reliable.

---

**Optional: Differentiating an objective whose sampled reward depends on the policy**

Fix $`x`$, the task reward $`R`$, and the reference policy. Let
$`k_\theta(y)=\log(\pi_\theta(y)/\pi_{\mathrm{ref}}(y))`$. Differentiating both the sampling distribution and the integrand gives

```math
\begin{aligned}
\nabla_\theta J_\beta
&=\mathbb E_{\pi_\theta}\left[
\nabla_\theta\log\pi_\theta(y)
\big(R(y)-\beta k_\theta(y)\big)
-\beta\nabla_\theta\log\pi_\theta(y)
\right]\\
&=\mathbb E_{\pi_\theta}\left[
\nabla_\theta\log\pi_\theta(y)
\big(R(y)-\beta k_\theta(y)\big)
\right].
\end{aligned}
```

The last equality uses
$`\mathbb E_{\pi_\theta}\nabla\log\pi_\theta =\nabla\sum_y\pi_\theta(y)=0`$.
Consequently, under matched on-policy sampling, a score-function estimator may stop gradients through the sampled regularized return and still estimate this gradient.

The cancellation relies on a frozen task reward and reference policy, the correct expectation distribution, and valid differentiation. It does not justify stopping gradients through arbitrary parameter-dependent rewards. Repeated optimization on a fixed batch of old responses requires the local surrogate introduced in Chapter 13.

---

<a id="chapter-12--126-kl-regularized-bellman-equations"></a>

## 12.6 KL-regularized Bellman equations

Equation (12.7) is simple, but enumerating all responses is infeasible for a real language model. As in Chapters 2–3 of the original book, we can separate the current action from subsequent value.

Consider a finite horizon, include remaining time in the state, and assign value zero to terminal states. Define

```math
Q^*(s,a)=r^{\mathrm{task}}(s,a)+\mathbb E_{s'\mid s,a}[V^*(s')].
\qquad\text{(12.11)}
```

At state $`s`$, the optimal value solves

```math
V^*(s)=\max_{p(\cdot)}\left\{
\sum_a p(a)Q^*(s,a)
-\beta\sum_a p(a)\log\frac{p(a)}{\pi_{\mathrm{ref}}(a\mid s)}
\right\}.
```

This has the same form as (12.6). Replacing responses with actions and rewards with action values gives

```math
\boxed{
V^*(s)=\beta\log\sum_a\pi_{\mathrm{ref}}(a\mid s)e^{Q^*(s,a)/\beta},
\quad
\pi^*(a\mid s)=\pi_{\mathrm{ref}}(a\mid s)e^{(Q^*(s,a)-V^*(s))/\beta}.
}
\qquad\text{(12.12)}
```

Equations (12.11)–(12.12) are the soft Bellman optimality equations for this setting.[7] The ordinary Bellman optimality equation takes the largest action value. KL regularization replaces that maximum with a reference-weighted log-sum-exp. The finite-horizon, undiscounted derivation here is the supplement's specialization of the regularized dynamic-programming principle.

**Example 12.2: Recovering the same optimal distribution on the prefix tree.** The response-level reference probabilities are $`(0.5,0.25,0.25)`$. Thus the first-step reference probabilities are $`0.75`$ for `R` and $`0.25`$ for `D`. After `R`, the reference probabilities of `D` and `STOP` are $`2/3`$ and $`1/3`$. All other continuations are deterministic.

Let $`\beta=1`$. After prefix `R`, continuing with `D` eventually receives reward 2, while stopping receives 0. Hence

```math
V^*(R)=\log\left(\tfrac23e^2+\tfrac13e^0\right)\approx1.660011.
```

After prefix `D`, the only path reaches $`y_B`$, so $`V^*(D)=1`$. At the root,

```math
\pi^*(R)=
\frac{0.75e^{1.660011}}{0.75e^{1.660011}+0.25e^1}
\approx0.853037.
```

Furthermore, $`\pi^*(D\mid R)\approx0.936621`$. Therefore,

```math
\pi^*(y_A)=0.853037\times0.936621\approx0.798973,
```

which agrees with the response-level solution (12.7).

This tree has deterministic prefix transitions. An agent interacting with a stochastic environment cannot choose the environment's transition probabilities. It is therefore generally invalid to treat arbitrary complete environment trajectories as freely selectable responses and apply (12.7) to them. Chapter 18 develops the appropriate interaction model.

<a id="chapter-12--127-what-changes-when-feedback-comes-from-ai"></a>

## 12.7 What changes when feedback comes from AI?

The H in RLHF identifies human feedback. If another model supplies the comparisons, the same loss (12.3) can train a reward model, and the same objective (12.5) can train the policy. This is one form of reinforcement learning from AI feedback, or RLAIF.

<a id="chapter-12--1271-documented-training-uses"></a>

### 12.7.1 Documented training uses

Constitutional AI first constructs principle-guided revisions for supervised learning, then uses AI comparisons to train a preference model for RL.[4] Anthropic explicitly documents its use in Claude.[12] The original recipe also includes human helpfulness comparisons; replacing harmlessness labels does not eliminate human choices about the constitution or the remaining feedback.

OpenAI's deliberative alignment gives another concrete use: synthetic examples teach specification-aware reasoning through SFT, and a specification-informed reward model then guides RL for the o-series.[11] The supervised update increases likelihood of supplied reasoning-and-answer examples; the RL update evaluates the policy's own samples. A specification influences both data and reward, while these remain different learning rules.

Gemini 2.5 documents human-preference reward models together with a prompted Critic that grades against rubrics, and also uses verifiable and generative model rewards.[10] Here *Critic* denotes an evaluator of responses, not necessarily the value function in Section 12.3. Such a generative evaluator can produce a verdict directly or supply comparisons for a learned reward model or DPO.[5] Its use does not identify the policy optimizer.

<a id="chapter-12--1272-from-a-generated-judgment-to-a-reward"></a>

### 12.7.2 From a generated judgment to a reward

Consider a new teaching objective for the grid: reach the goal and explain the route clearly. Let $`e`$ be an execution record produced by the grid simulator, and let $`u`$ state the explanation rubric. An evaluator sees $`(x,y,e,u)`$ and may generate an assessment $`c`$ followed by a binary verdict $`v`$. A bounded score is

```math
p_\psi(x,y,e,u)
=\sum_c q_\psi(c\mid x,y,e,u)
q_\psi(v=\mathrm{yes}\mid x,y,e,u,c).
\qquad\text{(12.13)}
```

This is the evaluator's probability of a positive verdict, marginalizing its generated assessment. It is not automatically the probability that the answer is truly good. Sampling several assessments and averaging their conditional verdict probabilities estimates this quantity; averaging sampled binary verdicts is another estimator. Both add evaluation cost, and correlated systematic errors survive averaging.

For this example only, choose

```math
R_{\mathrm{mix}}(x,y)=R_{\mathrm{exec}}(x,y)+0.25p_\psi(x,y,e,u).
\qquad\text{(12.14)}
```

This formula and its coefficients are our teaching design, not Gemini's undisclosed mixing rule.

| Response action | Independent execution reward | Evaluator's explanation score | Mixed reward |
|---|---:|---:|---:|
| $`y_A`$: `R D STOP`, with a clear explanation | 1 | 0.8 | 1.20 |
| $`y_B`$: `D R STOP`, with a less clear explanation | 1 | 0.6 | 1.15 |
| $`y_C`$: `R STOP`, with a persuasive but false success claim | 0 | 0.9 | 0.225 |

The erroneous judgment on $`y_C`$ demonstrates why evaluator output and execution evidence remain separate. Under the stated score ranges, the explanation term cannot outweigh one unit of execution success. This protection depends on a correct execution check and on the chosen weighting. It does not prove general reward reliability.

There are two different training interfaces. Freeze the evaluator and use $`R_{\mathrm{mix}}`$ as a terminal reward in (12.5), or compare candidates under a declared rule and store a preference pair for (12.3) or Chapter 14. A scalar score is not automatically a calibrated Bradley–Terry logit, and converting scores into hard pairs discards uncertainty. Ties and invalid judgments need explicit handling. The environment record must be supplied by the checker; a response's own claim of passing a test is not equivalent evidence.

<a id="chapter-12--1273-conditions-and-limits"></a>

### 12.7.3 Conditions and limits

The judge sees only the evidence supplied to it. A coherent assessment cannot establish a hidden fact, run an omitted test, or prove every intermediate reasoning step. AI judgments can also depend on presentation order and verbosity.[5,9] Useful controls include reversing pair order, checking current-policy outputs with independent humans or program tests, and tracking judge errors separately from policy reward. Chapter 21 develops the evaluation loop.

A documented implementation need not deserve its own method chapter. Gemma 3 reports RL based on improved BOND, WARM, and WARP, with human, code-execution, and mathematics feedback.[13] WARM concerns averaging reward-model weights, whereas WARP concerns rewarded policy weights; these are different objects from averaging verdicts in (12.13). The report establishes their role in that recipe without disclosing all modifications. We retain this as a representative use of feedback and training composition. Chapter 20 explains the shared selection and distillation principles without reproducing three additional algorithms.

<a id="chapter-12--128-algorithm-constructing-rewards-from-comparisons"></a>

## 12.8 Algorithm: Constructing rewards from comparisons

The following algorithm covers reward-model training and regularized rollout rewards. Policy optimization is deferred to the next chapter.

```text
Algorithm 12.1  Preference data and KL-regularized rewards

Inputs: preference data D_pref, reward parameters ψ,
        reference policy π_ref, coefficient β > 0.
Goal: obtain a frozen response reward and stepwise rollout rewards.

1. Train the reward model:
     a. Sample a batch (x, y_w, y_l) from D_pref.
     b. d ← r_ψ(x, y_w) - r_ψ(x, y_l).
     c. L_RM ← mean(softplus(-d)).
     d. ψ ← ψ - α_R ∇_ψ L_RM.
2. Check held-out comparison error, select a checkpoint,
   and freeze ψ and π_ref.
3. For a rollout round, freeze π_old and generate responses y:
     a. R ← r_ψ(x, y).
     b. At each generated position,
          k_t ← log π_old(a_t | s_t) - log π_ref(a_t | s_t).
     c. r_t_reg ← -β k_t; add R at the final generated position.
     d. Store tokens, termination positions, old log probabilities,
        and regularized rewards.
4. Pass the stored data to a policy optimizer.
   Keep old rewards and old log probabilities detached.
```

Step 3 computes this round's rewards using the sampling snapshot $`\pi_{\mathrm{old}}`$. The current policy equals that snapshot at the first update. Subsequent minibatch updates use a local approximation and require control of policy change. The old policy and the reference policy have different roles, even when they happen to be numerically equal initially.

<a id="chapter-12--129-questions-and-answers"></a>

## 12.9 Questions and answers

**Does 90% reward-model accuracy justify unlimited optimization?**

That accuracy describes a particular comparison distribution. As the policy changes, its outputs can expose different errors, and optimization may concentrate on the remaining mistakes. Evaluate reward reliability on current-policy outputs as well as independent task performance.

**Why not simply choose the highest-scoring response?**

Choosing the best among generated candidates is an inference-time selection procedure. Policy training changes the distribution of future generations. Their sampling costs and learning effects differ. Equation (12.5) also explicitly assigns a cost to distribution change.

**Must the reference policy be an SFT model?**

The derivation requires a fixed probability distribution satisfying the stated support conditions. An SFT checkpoint is one useful choice, not a mathematical requirement. Changing the reference changes the objective.

**Does a larger $`\beta`$ always prevent capability loss?**

No such guarantee follows. A larger $`\beta`$ favors staying closer to the reference and may also limit task improvement. Rewards, prompts, model capacity, and optimization jointly determine the outcome.

<a id="chapter-12--1210-exercises-and-solution-outlines"></a>

## 12.10 Exercises and solution outlines

<a id="chapter-12--exercise-121-the-reward-origin"></a>

### Exercise 12.1: The reward origin

Add 100 to all three rewards for the same input. How do comparison probabilities and (12.7) change? Would the conclusion hold if only $`y_A`$ and $`y_B`$ received the increase?

**Solution outline.** A common shift leaves all score differences and comparison probabilities unchanged. All unnormalized policy weights acquire the same factor $`e^{100/\beta}`$, which normalization cancels. Expected reward and the regularized objective increase by 100. Shifting only $`y_A`$ and $`y_B`$ preserves their mutual comparison but changes their differences from $`y_C`$ and changes the optimal full distribution.

<a id="chapter-12--exercise-122-tied-maximum-rewards"></a>

### Exercise 12.2: Tied maximum rewards

Restore rewards $`(1,1,0)`$ and retain reference probabilities $`(0.5,0.25,0.25)`$. Find the limiting optimal distribution as $`\beta\to0^+`$.

**Solution outline.** The highest-reward set is $`\lbrace y_A,y_B\rbrace`$. Their reference probabilities are in ratio $`2:1`$, so the limit is $`(2/3,1/3,0)`$. A tie does not imply a uniform limit.

<a id="chapter-12--exercise-123-a-negative-kl-sample"></a>

### Exercise 12.3: A negative KL sample

A sampled token has current probability $`0.2`$ and reference probability $`0.4`$. Compute $`k_t`$. Does the result show an implementation error?

**Solution outline.** $`k_t=\log0.5\approx-0.6931`$. A sampled log ratio can be negative. To check KL, examine the sampling distribution, the full-vocabulary conditional KL, or an adequate sample estimate under the correct distribution.

<a id="chapter-12--exercise-124-reward-scaling"></a>

### Exercise 12.4: Reward scaling

Replace $`R`$ by $`3R`$. How should $`\beta`$ change to preserve the optimum in (12.7)?

**Solution outline.** Replace $`\beta`$ by $`3\beta`$, keeping $`R/\beta`$ unchanged. Scaling only the reward changes the effective strength of regularization.

<a id="chapter-12--exercise-125-the-reference-distribution-in-a-soft-bellman-equation"></a>

### Exercise 12.5: The reference distribution in a soft Bellman equation

A state has two actions with reference probabilities $`1/2`$, action values $`Q^*=(0,\log3)`$, and $`\beta=1`$. Find the optimal action probabilities and state value.

**Solution outline.** The unnormalized weights are $`(1/2,3/2)`$, so the policy is $`(1/4,3/4)`$ and $`V^*=\log2`$. The regularized state value includes the KL cost and is not simply the expected action value.

<a id="chapter-12--references"></a>

## References

1. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022; checked version: arXiv v1, 2022. Sections 3.1 and 3.5, equations (1)–(2): reward modeling and PPO-based training. [Paper](https://arxiv.org/html/2203.02155v1).
2. Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023; checked version: arXiv v3, 2024. Sections 3–4 and Appendix A.1: the preference model and KL-regularized optimum. [Paper](https://arxiv.org/html/2305.18290v3).
3. Christiano et al. *Deep Reinforcement Learning from Human Preferences*. NeurIPS 2017. The comparison-based reward-learning foundation. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/d5e2c0adad503c91f91df240d0cd4e49-Abstract.html).
4. Bai et al. *Constitutional AI: Harmlessness from AI Feedback*. 2022; checked version: arXiv v1. Sections 1.2, 3, and 4 distinguish supervised revision from AI-feedback RL. [Paper](https://arxiv.org/html/2212.08073v1).
5. Lee et al. *RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback*. First released in 2023; checked version: arXiv v3, 2024. Sections 2.1–2.2 distinguish labeling bias, canonical RLAIF, and direct RLAIF. [Paper](https://arxiv.org/html/2309.00267v3).
6. Bradley, R. A., and Terry, M. E. *Rank Analysis of Incomplete Block Designs: I. The Method of Paired Comparisons*. *Biometrika* 39(3–4), 324–345, 1952. Original paired-comparison model. [Published article](https://doi.org/10.1093/biomet/39.3-4.324).
7. Geist, M., Scherrer, B., and Pietquin, O. *A Theory of Regularized Markov Decision Processes*. ICML 2019, PMLR 97, 2160–2169. Foundational treatment of regularized Bellman operators. [Proceedings](https://proceedings.mlr.press/v97/geist19a.html).
8. Gao, L., Schulman, J., and Hilton, J. *Scaling Laws for Reward Model Overoptimization*. ICML 2023, PMLR 202, 10835–10866. Empirical analysis using a synthetic gold-reward/proxy-reward setup; used here for the failure mode, not a universal quantitative law. [Proceedings](https://proceedings.mlr.press/v202/gao23h.html).
9. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*. NeurIPS 2023 Datasets and Benchmarks. Primary study of position, verbosity, and other judging biases. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html).
10. Gemini Team. *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities*. 2025; checked version: arXiv v1. Sections 2.4–2.5 and 5.3 document verifiable/generative rewards and human-plus-rubric-Critic feedback. [Official report](https://arxiv.org/html/2507.06261v1).
11. Guan et al. *Deliberative Alignment: Reasoning Enables Safer Language Models*. 2024; checked version: arXiv v2, January 2025. The method and official explanation explicitly connect synthetic SFT and specification-informed RL to o-series models. [Paper](https://arxiv.org/abs/2412.16339v2) · [Official explanation](https://openai.com/index/deliberative-alignment/).
12. Anthropic. *Claude's constitution*. 9 May 2023. “What is Constitutional AI?” connects the supervised and AI-feedback RL procedure to deployed Claude. [Official article](https://www.anthropic.com/news/claudes-constitution). The [2026 update](https://www.anthropic.com/news/claude-new-constitution) documents continued use of constitutional synthetic data without specifying a policy optimizer.
13. Gemma Team. *Gemma 3 Technical Report*. 2025; checked version: arXiv v1. Section 3 names improved BOND/WARM/WARP in the deployed training recipe and identifies its reward sources; bibliography gives the original methods. [Official report](https://arxiv.org/html/2503.19786v1).
14. Stiennon et al. *Learning to summarize from human feedback*. NeurIPS 2020; checked version: arXiv v3, February 2022. Human summary comparisons, reward learning, and policy training. [Paper](https://arxiv.org/abs/2009.01325v3).

All grid values, finite-support proofs, and worked numerical calculations are teaching constructions of this supplement. Published empirical findings are identified separately from these derivations.

---

[Previous: Language Models as Policies](#chapter-11) · [Contents](#contents) · [Next: PPO and RLHF](#chapter-13)

---

<a id="chapter-13"></a>

<a id="chapter-13--chapter-13-from-advantage-estimation-to-ppo-and-rlhf"></a>

# Chapter 13 From Advantage Estimation to PPO and RLHF

> This chapter builds on policy gradients in Chapter 9 of the original book, actor–critic methods in Chapter 10, and KL-regularized rewards in Chapter 12 of this supplement. We will derive generalized advantage estimation, distinguish exact importance sampling from a local surrogate, explain trust-region and clipped updates, and assemble these components into a complete round of language model RLHF.

<a id="chapter-13--131-three-separate-problems"></a>

## 13.1 Three separate problems

A policy gradient must be estimated from samples. For a language model, a response may be long, and generating it may cost more than a training forward pass. Three questions arise.

1. How can one final reward provide an update signal at each token?
2. Can the same batch of responses support several parameter updates?
3. How can we reduce the risk of a large, harmful update?

We will introduce advantage estimation, a surrogate evaluated on old-policy data, and trust-region or clipping mechanisms in that order. GAE, TRPO, and PPO address different parts of this problem and can be combined with other components.[1–3]

Our default setting is a finite horizon with $`\gamma=1`$. A generation state is $`s_t=(x,a_{\lt t})`$. Freeze the reward model $`r_\psi`$ and reference policy $`\pi_{\mathrm{ref}}`$, and construct the regularized reward

```math
r_t^{\mathrm{reg}}
=\mathbf1\{t=T\}r_\psi(x,y)
-\beta\log\frac{\pi_{\mathrm{old}}(a_t\mid s_t)}
{\pi_{\mathrm{ref}}(a_t\mid s_t)}.
\qquad\text{(13.1)}
```

The policy $`\pi_{\mathrm{old}}`$ is a snapshot taken before this round of sampling. Initially, we assume responses are actually sampled from this distribution. Chapter 19 treats changes caused by temperature, top $`p`$ sampling, and asynchronous policy versions.

<a id="chapter-13--132-policy-gradients-and-advantages"></a>

## 13.2 Policy gradients and advantages

For a terminal task reward that does not explicitly depend on the policy parameters,

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,y\sim\pi_\theta}[R(x,y)].
```

Expanding over a finite response space gives

```math
\begin{aligned}
\nabla_\theta J
&=\mathbb E_x\sum_y\nabla_\theta\pi_\theta(y\mid x)R(x,y)\\
&=\mathbb E_{x,y}\left[R(x,y)\nabla_\theta\log\pi_\theta(y\mid x)\right]\\
&=\mathbb E_{x,y}\left[\sum_{t=1}^{T}
R(x,y)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
\qquad\text{(13.2)}
```

For general stepwise rewards, action $`a_t`$ cannot change rewards already received. Conditional expectation removes the product of past rewards with the current score function, giving the reward-to-go form

```math
\nabla_\theta J
=\mathbb E\left[\sum_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)G_t\right],
\qquad G_t=\sum_{k=t}^{T}r_k.
\qquad\text{(13.3)}
```

There is no discount in (13.3). If the objective is instead
$`J=\mathbb E[\sum_t\gamma^{t-1}r_t]`$, the corresponding expansion includes an outer factor $`\gamma^{t-1}`$ multiplying the gradient term at time $`t`$. Some presentations absorb this factor into the state-visitation measure. Adding discount only inside $`G_t`$ does not establish the gradient of the same start-state objective.

For a fixed state, any action-independent baseline $`b(s)`$ satisfies

```math
\begin{aligned}
\mathbb E_{a\sim\pi_\theta(\cdot\mid s)}
[b(s)\nabla_\theta\log\pi_\theta(a\mid s)]
&=b(s)\sum_a\nabla_\theta\pi_\theta(a\mid s)\\
&=b(s)\nabla_\theta1=0.
\end{aligned}
```

We may therefore replace $`G_t`$ with $`G_t-b(s_t)`$ without changing the expected policy gradient. Taking the baseline to be the state value leads to

```math
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
```

An advantage compares the selected action with the average performance at its state. We need an estimator of this quantity, and its design affects bias, variance, and computational cost.

Chapter 12 checked the total derivative when a KL reward explicitly depends on policy parameters. With a frozen task reward and reference policy, an on-policy score-function estimate can use a detached regularized return at the current policy point. Here we freeze rewards computed from $`\pi_{\mathrm{old}}`$ and perform several updates around that point. This is a local optimization construction.

<a id="chapter-13--133-generalized-advantage-estimation"></a>

## 13.3 Generalized advantage estimation

<a id="chapter-13--1331-one-step-and-multistep-estimators"></a>

### 13.3.1 One-step and multistep estimators

The rewards $`r_t^{\mathrm{reg}}`$ in this subsection are those already constructed from the frozen old policy in (13.1). To keep the discount explicit, define

```math
G_t^\gamma=\sum_{k=t}^{T}\gamma^{k-t}r_k^{\mathrm{reg}}.
```

Let $`V_{\phi_{\mathrm{old}}}`$ be the value model saved during sampling, abbreviated as $`V_{\mathrm{old}}`$. It estimates $`\mathbb E_{\pi_{\mathrm{old}}}[G_t^\gamma\mid s_t]`$ for these same rewards and discount. The main examples use $`\gamma=1`$. Its one-step TD residual is

```math
\delta_t
=r_t^{\mathrm{reg}}+\gamma V_{\mathrm{old}}(s_{t+1})
-V_{\mathrm{old}}(s_t).
\qquad\text{(13.4)}
```

After true termination, set $`V_{\mathrm{old}}(s_{T+1})=0`$. If $`V_{\mathrm{old}}`$ equals the true old-policy value, the conditional expectation of $`\delta_t`$ given $`(s_t,a_t)`$ is the old-policy advantage. An inaccurate value function can introduce error into this estimate.

An $`n`$-step estimator is

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l r_{t+l}^{\mathrm{reg}}
+\gamma^nV_{\mathrm{old}}(s_{t+n})-V_{\mathrm{old}}(s_t).
\qquad\text{(13.5)}
```

Adding consecutive TD residuals causes the intermediate value terms to cancel:

```math
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.
\qquad\text{(13.6)}
```

Short estimators rely more heavily on the value model. Longer estimators use more observed rewards but are exposed to more future randomness. Generalized advantage estimation, or GAE, combines these estimators using $`\lambda\in[0,1]`$.[1]

<a id="chapter-13--1332-from-a-mixture-of-estimators-to-a-backward-recursion"></a>

### 13.3.2 From a mixture of estimators to a backward recursion

Suppose $`H_t=T-t+1`$ actions remain before termination. Assign weight $`(1-\lambda)\lambda^{n-1}`$ to the $`n`$-step estimator for $`n\lt H_t`$, and weight $`\lambda^{H_t-1}`$ to the final $`H_t`$-step estimator. These weights sum to 1. Substituting (13.6), the total coefficient of $`\delta_{t+l}`$ is

```math
\gamma^l\left[
(1-\lambda)\sum_{n=l+1}^{H_t-1}\lambda^{n-1}
+\lambda^{H_t-1}
\right]
=(\gamma\lambda)^l.
```

Thus,

```math
\boxed{
\widehat A_t^{\mathrm{GAE}}
=\sum_{l=0}^{T-t}(\gamma\lambda)^l\delta_{t+l},
\qquad
\widehat A_t^{\mathrm{GAE}}
=\delta_t+\gamma\lambda\widehat A_{t+1}^{\mathrm{GAE}}.
}
\qquad\text{(13.7)}
```

The recursion computes all advantages in linear time by traversing the trajectory backward. Initialize $`\widehat A_{T+1}=0`$. Reset it between responses; two adjacent batch entries are not one trajectory.

At the endpoints, $`\lambda=0`$ retains only the one-step TD residual, while $`\lambda=1`$ gives $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$ on a complete terminated trajectory. Intermediate values mix different estimator lengths.

The usual interpretation is a bias–variance tradeoff, but two kinds of bias must be distinguished. With $`\lambda=1`$, an inaccurate baseline means $`G_t^\gamma-V_{\mathrm{old}}(s_t)`$ need not be an unbiased numerical estimate of the true advantage. Nevertheless, the baseline is action-independent at the current state, so it does not bias the on-policy policy-gradient estimate when the time weights described in Section 13.2 are used. When $`\lambda\lt1`$, errors at subsequent states can enter the expected gradient because those states depend on the current action. With an exact value function and matched sampling, every $`\lambda`$ has the correct conditional advantage expectation. No single $`\lambda`$ is best for every task.

---

**Optional: Where value error enters GAE**

Let $`e(s)=V_{\mathrm{old}}(s)-V^{\pi_{\mathrm{old}}}(s)`$, with terminal error zero. Comparing GAE formed from the approximate and exact value functions gives

```math
\widehat A_t[V_{\mathrm{old}}]
-\widehat A_t[V^{\pi_{\mathrm{old}}}]
=-e(s_t)+\gamma(1-\lambda)
\sum_{l=1}^{H_t-1}(\gamma\lambda)^{l-1}e(s_{t+l}).
```

The identity follows by collecting the value-error terms in consecutive TD residuals. The first term depends only on the current state and vanishes in expectation after multiplication by the current score function. Later terms depend on states visited after the current action, so the same cancellation generally does not apply. They all disappear when $`\lambda=1`$.

For a segment truncated at a system boundary with nonzero continuation-value error, retain the boundary term
$`\gamma(\gamma\lambda)^{H_t-1}e(s_{t+H_t})`$.
This explains why termination semantics and bootstrap accuracy affect bias.

---

<a id="chapter-13--1333-computing-advantages-for-three-tokens"></a>

### 13.3.3 Computing advantages for three tokens

Consider `R D STOP`, with terminal task reward 2. Suppose $`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$ this round, making its sampled KL penalties zero. The stepwise rewards are $`(0,0,2)`$. Choose the illustrative value predictions

```math
V_{\mathrm{old}}(s_1)=1.2,\qquad
V_{\mathrm{old}}(s_2)=1.5,\qquad
V_{\mathrm{old}}(s_3)=1.8,\qquad
V_{\mathrm{old}}(s_4)=0.
```

With $`\gamma=1`$, the residuals are

```math
\delta_1=0.3,\qquad\delta_2=0.3,\qquad\delta_3=0.2.
```

For $`\lambda=0.5`$, compute backward:

```math
\widehat A_3=0.2,\qquad
\widehat A_2=0.3+0.5\times0.2=0.4,\qquad
\widehat A_1=0.3+0.5\times0.4=0.5.
```

A corresponding value-learning target is

```math
\widehat V_t
=\mathrm{sg}\left(\widehat A_t+V_{\mathrm{old}}(s_t)\right),
\qquad\text{(13.8)}
```

Here $`\mathrm{sg}`$ denotes stop gradient: its numerical value is retained, while the regression target is held fixed when updating the critic. The resulting targets are $`(1.7,1.9,2.0)`$. If $`\lambda=1`$, the advantages are $`(0.8,0.5,0.2)`$, and all three value targets equal the observed return 2. If $`\lambda=0`$, the advantages are simply $`(0.3,0.3,0.2)`$.

**How a value error changes the expected update.** Return to the entire grid tree with old response probabilities $`(0.5,0.25,0.25)`$ and rewards $`(2,1,0)`$; keep $`\gamma=1`$ and $`\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}`$. At the root let $`p=\sigma(\alpha)=0.75`$ denote the probability of `R`. The `R` branch contains the responses with probabilities 0.5 and 0.25 and rewards 2 and 0, respectively; the `D` branch contains the response with probability 0.25 and reward 1. Thus the true continuation values are $`V^\pi(R)=(0.5\times2+0.25\times0)/0.75=4/3`$ and $`V^\pi(D)=1`$, so

```math
\frac{\partial J}{\partial\alpha}
=p(1-p)\left(\tfrac43-1\right)=0.0625.
```

Now use a critic with $`V_{\mathrm{old}}(s_1)=1.25`$, $`V_{\mathrm{old}}(R)=2`$, and $`V_{\mathrm{old}}(D)=1`$. The first-step TD residual is $`0.75`$ after `R` and $`-0.25`$ after `D`. Its expected score-weighted update is

```math
0.75(1-0.75)(0.75)
+0.25(-0.75)(-0.25)=0.1875.
```

Thus $`\lambda=0`$ overestimates this gradient even with unlimited rollout samples. With $`\lambda=1`$ and complete trajectories, the subsequent value terms telescope away and the expectation returns to $`0.0625`$. This example isolates bootstrap bias; it does not compare the estimators' variances.

**Termination and truncation.** A genuine terminal EOS leaves no future reward, so the successor value is zero. If a system merely cuts a segment from an environment trajectory that will continue, the boundary generally requires bootstrapping. If the task itself defines reaching the length budget as terminal and assigns a score there, follow that task definition. A single unexplained `done` flag cannot resolve these different cases.

<a id="chapter-13--134-why-save-an-old-policy"></a>

## 13.4 Why save an old policy?

Suppose responses were generated by $`\pi_{\mathrm{old}}`$, but the current parameters have changed to $`\theta`$. Define the token probability ratio

```math
\rho_t(\theta)=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\mathrm{old}}(a_t\mid s_t)}.
\qquad\text{(13.9)}
```

The exact importance-sampling ratio for an entire response is

```math
w(y)=\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{old}}(y\mid x)}
=\prod_t\rho_t(\theta).
```

Under support coverage and integrability,
$`\mathbb E_{\pi_\theta}f=\mathbb E_{\pi_{\mathrm{old}}}[wf]`$.
The product of many ratios can have high variance.

PPO uses a different object: a local surrogate,

```math
L^{\mathrm{sur}}(\theta)
=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_{\mathrm{old}}(\cdot\mid x)}
\left[\sum_t\rho_t(\theta)\widehat A_t\right].
\qquad\text{(13.10)}
```

The advantages are fixed during optimization. Differentiating at $`\theta=\theta_{\mathrm{old}}`$, where $`\rho_t=1`$, gives

```math
\left.\nabla_\theta L^{\mathrm{sur}}\right|_{\theta_{\mathrm{old}}}
=\mathbb E_{\pi_{\mathrm{old}}}\left[
\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t)\widehat A_t
\right]_{\theta_{\mathrm{old}}}.
\qquad\text{(13.11)}
```

The surrogate therefore has the desired advantage-weighted gradient at the sampling point, subject to the accuracy conditions for the advantage estimator.

Why is it only local? Equation (13.10) retains the old-policy distribution of prefixes. A token ratio corrects the action distribution **given that prefix**, not the probability of having reached the prefix.

We can see the missing change through an exact identity. For fixed, parameter-independent rewards, exact old-policy advantages, and complete finite-horizon trajectories,

```math
J(\pi)-J(\pi_{\mathrm{old}})
=\mathbb E_{\tau\sim\pi}\sum_t A^{\pi_{\mathrm{old}}}(s_t,a_t).
```

To verify it, substitute the old-policy Bellman definition of the advantage and take expectations:

```math
\begin{aligned}
\mathbb E_{\tau\sim\pi}\sum_t A^{\pi_{\mathrm{old}}}(s_t,a_t)
&=\mathbb E_{\tau\sim\pi}\sum_t
\left[r_t+V^{\pi_{\mathrm{old}}}(s_{t+1})-V^{\pi_{\mathrm{old}}}(s_t)\right]\\
&=J(\pi)-\mathbb E_{s_1}V^{\pi_{\mathrm{old}}}(s_1)
=J(\pi)-J(\pi_{\mathrm{old}}).
\end{aligned}
```

The terminal value is zero, and both policies use the same initial-state distribution. Replacing the **new** visitation distribution in this identity by the old one gives a local surrogate of the form (13.10). The identity is presented here for a fixed reward; the old-policy KL rewards in (13.1) are frozen for the local update and are not the new policy's exact regularized objective.

Thus, away from the old policy, (13.10) generally differs from true return and from exact trajectory importance sampling. Larger updates require greater care.

<a id="chapter-13--135-trust-regions-and-trpo"></a>

## 13.5 Trust regions and TRPO

Trust Region Policy Optimization, or TRPO, improves a surrogate while limiting policy change. A practical formulation is

```math
\max_\theta L^{\mathrm{sur}}(\theta),\qquad
\mathbb E_{s\sim d_{\mathrm{old}}}
D_{\mathrm{KL}}\big(
\pi_{\mathrm{old}}(\cdot\mid s)\|
\pi_\theta(\cdot\mid s)
\big)
\le\eta_{\mathrm{KL}}.
\qquad\text{(13.12)}
```

Here $`d_{\mathrm{old}}`$ is a specified old-policy state-visitation distribution, with time included in the finite-horizon state, and $`\eta_{\mathrm{KL}}`$ is the allowed average KL change. The new policy is the denominator of this KL. This is a local update constraint, distinct from Chapter 12's objective penalty relative to a fixed reference policy.[2]

Near the old parameters, let $`\Delta=\theta-\theta_{\mathrm{old}}`$. A first-order objective approximation and second-order KL approximation give

```math
\max_\Delta g^\top\Delta,\qquad
\tfrac12\Delta^\top F\Delta\le\eta_{\mathrm{KL}},
\qquad\text{(13.13)}
```

where $`g`$ is the surrogate gradient. Why does the KL approximation start at second order? At identical policies, KL is zero and minimized, so its first derivative vanishes.

Let
$`u(s,a)=\left.\nabla_\theta\log\pi_\theta(a\mid s)\right\rvert_{\theta_{\mathrm{old}}}`$.
Under fixed finite support and valid interchange of differentiation and summation,

```math
F=\mathbb E_{s\sim d_{\mathrm{old}},a\sim\pi_{\mathrm{old}}}
[u(s,a)u(s,a)^\top].
```

This is the Fisher information matrix. The quadratic form measures the local distribution change caused by a parameter step. If $`F`$ is invertible and $`g\ne0`$, introduce a multiplier $`\kappa>0`$. Differentiating $`g^\top\Delta-\kappa(\tfrac12\Delta^\top F\Delta-\eta_{\mathrm{KL}})`$ gives

```math
g-\kappa F\Delta=0,\qquad
\Delta=\kappa^{-1}F^{-1}g.
```

The nonzero linear objective uses the full quadratic budget, so $`\tfrac{1}{2\kappa^2}g^\top F^{-1}g=\eta_{\mathrm{KL}}`$. Solving for $`\kappa`$ gives

```math
\Delta^*
=\sqrt{\frac{2\eta_{\mathrm{KL}}}{g^\top F^{-1}g}}\,F^{-1}g.
\qquad\text{(13.14)}
```

For a two-action prefix, write the first-action probability as $`p=\sigma(\theta)`$. The action score functions are $`1-p`$ and $`-p`$, so

```math
F=p(1-p)^2+(1-p)p^2=p(1-p).
```

At $`p=1/2`$, if only the first action receives reward 1, then $`g=p(1-p)=1/4`$. With $`\eta_{\mathrm{KL}}=0.005`$, (13.14) gives $`\Delta^*=0.2`$ and a new probability of approximately $`0.5498`$. The KL between these two Bernoulli distributions can be computed directly to check the local approximation.

If $`g=0`$, the local linear model supplies no improvement direction; choose $`\Delta=0`$ rather than evaluate (13.14) with a zero denominator. Neural-network parameter redundancy can also make $`F`$ singular. Practical algorithms use Fisher-vector products, approximate linear solves such as conjugate gradients, damping, and line searches, rather than explicitly forming a large inverse.

TRPO's theoretical improvement analysis motivates constrained updates. The practical use of average constraints, finite samples, and approximate solves differs from the ideal assumptions in that analysis. It does not guarantee that every implemented update improves true return.

<a id="chapter-13--136-the-clipped-ppo-objective"></a>

## 13.6 The clipped PPO objective

PPO-Clip uses an objective suitable for first-order optimization.[3] For a sample, define

```math
\ell_t^{\mathrm{clip}}(\theta)
=\min\left(
\rho_t(\theta)\widehat A_t,\,
\mathrm{clip}(\rho_t(\theta),1-\epsilon,1+\epsilon)\widehat A_t
\right).
\qquad\text{(13.15)}
```

We maximize a specified aggregation of these terms. To match the finite-horizon response objective, our default is to sum token terms within each response and average across responses:

```math
L^{\mathrm{clip}}(\theta)
=\frac1B\sum_{i=1}^{B}\sum_{t=1}^{T_i}
\ell_{i,t}^{\mathrm{clip}}(\theta).
\qquad\text{(13.16)}
```

Normalization is part of the update definition. Dividing each response by its own length changes relative weights across lengths. Dividing the full batch by its total token count rather than its response count changes only a common scale within that fixed batch, but the scale varies across batches and changes the relative strength of other losses. Chapter 16 studies these effects.

<a id="chapter-13--1361-why-use-both-clipping-and-a-minimum"></a>

### 13.6.1 Why use both clipping and a minimum?

Hold $`A`$ fixed and view (13.15) as a function of $`\rho`$. If $`A>0`$,

```math
\ell^{\mathrm{clip}}(\rho)=
\begin{cases}
\rho A,&\rho\le1+\epsilon,\\
(1+\epsilon)A,&\rho>1+\epsilon.
\end{cases}
\qquad\text{(13.17)}
```

Increasing a good action's probability improves this sample term until the upper threshold is reached. Beyond the threshold, the term supplies no additional benefit for increasing it.

If $`A\lt0`$,

```math
\ell^{\mathrm{clip}}(\rho)=
\begin{cases}
(1-\epsilon)A,&\rho\lt1-\epsilon,\\
\rho A,&\rho\ge1-\epsilon.
\end{cases}
\qquad\text{(13.18)}
```

Reducing a bad action's probability improves the term until the lower threshold is reached. However, increasing the bad action's probability remains penalized even when the ratio exceeds the upper threshold.

For $`\epsilon=0.2`$:

| Advantage $`A`$ | Ratio $`\rho`$ | Unclipped term $`\rho A`$ | Clipped objective | Interpretation |
|---:|---:|---:|---:|---|
| 2 | 1.4 | 2.8 | 2.4 | Further increase of a good action receives no extra benefit |
| 2 | 0.6 | 1.2 | 1.2 | Reducing a good action remains unfavorable |
| -2 | 0.6 | -1.2 | -1.6 | Further decrease of a bad action receives no extra benefit |
| -2 | 1.4 | -2.8 | -2.8 | Increasing a bad action remains penalized |

Using only $`\mathrm{clip}(\rho)A`$ would also remove some penalties in unfavorable directions. The minimum preserves those penalties.

<a id="chapter-13--1362-what-clipping-does-not-guarantee"></a>

### 13.6.2 What clipping does not guarantee

Each clipped sample term is no larger than its corresponding unclipped term. This is a lower bound on that surrogate term, not a global lower bound on true return.

PPO also does not project every probability ratio into $`[1-\epsilon,1+\epsilon]`$. Parameters are shared across samples. Even when one sample's own gradient becomes zero, other updates can change its probability. Probabilities of unobserved actions can change as well. Implementations may therefore monitor KL relative to the old policy and stop a round early when the observed change becomes too large.

<a id="chapter-13--137-a-response-level-ppo-calculation"></a>

## 13.7 A response-level PPO calculation

To inspect the objective directly, temporarily treat each complete response as one contextual-bandit action. Let

```math
\pi_{\mathrm{old}}=\pi_{\mathrm{ref}}=(0.5,0.25,0.25),
\qquad R=(2,1,0).
```

The old mean reward is 1.25, so exact advantages are $`(0.75,-0.25,-1.25)`$. Consider the candidate policy $`(0.6,0.25,0.15)`$, whose ratios are $`(1.2,1,0.6)`$.

For $`\epsilon=0.2`$,

```math
\begin{aligned}
\ell_A&=\min(1.2\times0.75,1.2\times0.75)=0.9,\\
\ell_B&=\min(1\times(-0.25),1\times(-0.25))=-0.25,\\
\ell_C&=\min(0.6\times(-1.25),0.8\times(-1.25))=-1.
\end{aligned}
```

Taking expectation under the old policy gives

```math
L^{\mathrm{clip}}
=0.5\times0.9+0.25\times(-0.25)+0.25\times(-1)
=0.1375.
```

The unclipped surrogate is $`0.2`$. Their difference comes from $`y_C`$: its probability has already fallen enough that its clipped term does not reward further reduction.

Because this example is enumerable, we can additionally inspect the true regularized objective. With $`\beta=1`$, the new mean reward is $`1.45`$, the KL is approximately $`0.032769`$, and the objective is approximately $`1.417231`$, exceeding the old value $`1.25`$. This verifies the particular candidate change. It is not a guarantee about arbitrary PPO updates.

<a id="chapter-13--138-combining-the-components-in-rlhf"></a>

## 13.8 Combining the components in RLHF

PPO is included because of both its role in understanding controlled policy updates and its documented use in important models. InstructGPT uses it after demonstration and reward-model training.[4] Llama 2-Chat later combines PPO with rejection-sampling fine-tuning.[5] The latter first selects high-reward responses for supervised updates, then improves the resulting policy with PPO; Chapter 20 explains the selected-data distribution. A complete training recipe therefore contains more than the optimizer in this chapter.

GAE and the short TRPO derivation supply the estimator and local-update reasoning needed to understand PPO. Their inclusion does not assert that every modern language model trains with a learned critic or a TRPO solver. Conversely, a report that discloses reasoning RL without an update equation does not establish that it uses PPO. OpenAI's o1 announcement is one such high-level disclosure.[6]

The following five roles should be distinguished. They need not correspond to five separate large models resident in memory at the same time.

| Role | Updated within this round? | Purpose |
|---|---|---|
| Current policy $`\pi_\theta`$ | Yes | Computes current log probabilities and receives policy updates |
| Old policy $`\pi_{\mathrm{old}}`$ | No | Generates rollouts and supplies ratio denominators |
| Reference policy $`\pi_{\mathrm{ref}}`$ | No | Defines the regularization cost |
| Reward model $`r_\psi`$ | Usually no | Scores completed responses |
| Value model $`V_\phi`$ | Yes | Predicts remaining return and supports advantage estimation |

Old-policy log probabilities and old value predictions can be stored as tensors for the sampled data. A frozen old-model copy is not required for every later use of those quantities. Even if the reference and old policies coincide in the first round, they generally separate in later rounds.

A value loss is

```math
L_V(\phi)=\frac{1}{2B}\sum_{i,t}
\left(V_\phi(s_{i,t})-\widehat V_{i,t}\right)^2,
\qquad \widehat V_{i,t}\text{ is detached}.
\qquad\text{(13.19)}
```

The policy loss for minimization is $`L_\pi=-L^{\mathrm{clip}}`$. Entropy bonuses, value clipping, reward normalization, and auxiliary supervised losses are additional choices; none is automatically contained in (13.15). If policy and value models share parameters, the value loss also affects the policy through those shared parameters.

InstructGPT also studied PPO-ptx, which mixes pretraining language-model gradients into post-training.[4] In our notation,

```math
J_{\mathrm{total}}(\theta)
=J_\beta(\theta)+\alpha_{\mathrm{ptx}}
\mathbb E_{z\sim\mathcal D_{\mathrm{pretrain}}}[\log\pi_\theta(z)],
\qquad \alpha_{\mathrm{ptx}}\ge0.
\qquad\text{(13.20)}
```

The second term is still maximum likelihood on pretraining data. Combining it with an RL objective does not change the mathematical nature of that term. We use $`\alpha_{\mathrm{ptx}}`$ to distinguish its weight from the discount factor $`\gamma`$.

<a id="chapter-13--algorithm-131-a-teaching-implementation-of-ppo-rlhf"></a>

### Algorithm 13.1: A teaching implementation of PPO-RLHF

```text
Inputs: initial policy πθ, value model Vφ, frozen reward model rψ,
        fixed reference π_ref, prompt distribution D,
        coefficients β, ε, λ, and learning rates.
Assumptions: finite horizon, γ = 1, rollout behavior equals π_old.
Goal: improve the KL-regularized expected reward of Chapter 12.

Repeat for several rollout rounds:
  1. Save π_old ← πθ and V_old ← Vφ.
  2. Sample prompts and generate complete responses with π_old.
     Record EOS and task-termination positions.
  3. Store old log probabilities, reference log probabilities,
     and old value predictions at response positions.
  4. Score each response and form regularized rewards using (13.1).
  5. Compute TD residuals and GAE backward within each response.
     Store A_hat and V_target = A_hat + V_old; detach both.
  6. Perform a limited number of minibatch updates:
       a. Compute current log probabilities on the stored prefixes.
       b. ρ ← exp(logp_current - logp_old).
       c. Compute (13.15) with explicit masks and aggregation.
       d. Minimize Lπ = -L_clip to update θ.
       e. Minimize LV to update φ.
       f. Monitor old-policy KL, clipping fractions, and numerical
          behavior; stop this round under predefined conditions.
  7. Discard old data or handle them under an explicit off-policy rule.
     Sample new responses for the next round.

Output: the trained policy and training records.
```

Prompt tokens, padding, and tool observations are not response actions for this loss. Generated EOS is a stopping action and should be handled consistently with the task definition. This algorithm fixes particular aggregation, reward, and masking conventions for teaching; it is not a claim about every framework's defaults.

<a id="chapter-13--139-questions-and-answers"></a>

## 13.9 Questions and answers

**Is PPO the same as RLHF?**

PPO is a policy optimization algorithm. RLHF describes learning from objectives constructed using human feedback. RLHF can use other optimizers, and PPO can optimize program-verification rewards or other nonhuman signals.

**Why does PPO use a critic when REINFORCE need not?**

A critic supplies a value baseline and bootstrap estimates, trading extra computation and approximation error for potentially lower variance. The clipping formula itself only needs advantage estimates. They need not come from a separate critic. Chapter 15 discusses alternatives without a trained value model.

**Is reducing $`\epsilon`$ equivalent to increasing $`\beta`$?**

No. The clipping parameter controls a local update relative to the old policy, while $`\beta`$ defines the objective relative to a fixed reference. Many small updates can accumulate into a large departure from that reference.

**Why not replace old log probabilities with current ones after every update?**

That would change the ratio denominator so that it no longer describes the distribution that generated the batch. Recomputing probabilities with the unchanged old checkpoint is valid, but usually unnecessary when its values have been cached. What must remain fixed is the sampling distribution represented by the denominator.

**Can the reward model and critic start from the same weights?**

That is an initialization choice. Their subsequent objectives and roles remain different: one evaluates completed responses, while the other estimates remaining return under the evolving policy.

<a id="chapter-13--1310-exercises-and-solution-outlines"></a>

## 13.10 Exercises and solution outlines

<a id="chapter-13--exercise-131-the-endpoints-of-gae"></a>

### Exercise 13.1: The endpoints of GAE

Using the rewards and values in Section 13.3.3, compute the advantages for $`\lambda=0`$ and $`\lambda=1`$ and explain their difference.

**Solution outline.** At $`\lambda=0`$, the result is $`(0.3,0.3,0.2)`$. At $`\lambda=1`$, it is $`(0.8,0.5,0.2)`$. The latter subtracts the current value from the observed return; the former uses one reward and a next-state value estimate.

<a id="chapter-13--exercise-132-clipping-directions"></a>

### Exercise 13.2: Clipping directions

Let $`A=-3`$ and $`\epsilon=0.2`$. Compute the clipped objective at $`\rho=0.5`$ and $`\rho=1.5`$.

**Solution outline.** The first value is $`\min(-1.5,-2.4)=-2.4`$; the second is $`\min(-4.5,-3.6)=-4.5`$. Increasing a bad action remains penalized beyond the upper clipping threshold.

<a id="chapter-13--exercise-133-token-ratios-and-response-ratios"></a>

### Exercise 13.3: Token ratios and response ratios

A three-token response has ratios $`1.1`$, $`0.9`$, and $`1.2`$. Find the exact response importance weight. Can the average ratio replace it?

**Solution outline.** The exact weight is $`1.1\times0.9\times1.2=1.188`$. The average is approximately $`1.0667`$. They are different quantities, and the average does not satisfy the exact importance-sampling identity in general.

<a id="chapter-13--exercise-134-the-surrogate-gradient-at-the-old-policy"></a>

### Exercise 13.4: The surrogate gradient at the old policy

Prove
$`\nabla_\theta\rho_t(\theta)=\rho_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)`$
and use it to explain (13.11).

**Solution outline.** The denominator is constant during differentiation. At the old parameters, $`\rho_t=1`$, giving the advantage-weighted score function. The advantage must be detached in this calculation.

<a id="chapter-13--exercise-135-two-roles-for-kl"></a>

### Exercise 13.5: Two roles for KL

A model changes little relative to the preceding round but has moved far from its initial SFT checkpoint. Does this contradict PPO clipping?

**Solution outline.** No. Local changes can accumulate, and clipping itself is not a hard bound on every round's KL. The fixed-reference regularizer and independent quality metrics must also be monitored.

<a id="chapter-13--references"></a>

## References

1. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation*. First released in 2015; ICLR 2016; checked version: arXiv v6, 20 October 2018. Section 3: multistep estimators, GAE, and its accuracy conditions. [Paper](https://arxiv.org/html/1506.02438v6).
2. Schulman et al. *Trust Region Policy Optimization*. ICML 2015; checked version: arXiv v5, 20 April 2017. Sections 3–6 and Appendix C: performance bounds, surrogates, practical constraints, and approximate updates. [Paper](https://arxiv.org/html/1502.05477v5).
3. Schulman et al. *Proximal Policy Optimization Algorithms*. 2017; checked version: arXiv v2, 28 August 2017. Sections 2–5, equations (6)–(9), and Algorithm 1. The PDF is the usable full-text source; this version's experimental HTML does not contain the main paper. [Paper](https://arxiv.org/pdf/1707.06347v2).
4. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022; checked version: arXiv v1. Section 3.5, equation (2), and Appendix C.4: PPO-based language model training and PPO-ptx. [Paper](https://arxiv.org/html/2203.02155v1).
5. Touvron et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. 2023; checked version: arXiv v2. Section 3.2.3 documents iterative rejection-sampling fine-tuning and its later combination with PPO. [Report](https://arxiv.org/html/2307.09288v2).
6. OpenAI. *Learning to reason with LLMs*. 12 September 2024. Documents large-scale reasoning RL for o1 without identifying the policy optimizer. [Official article](https://openai.com/index/learning-to-reason-with-llms/).

The finite-horizon GAE expansion, value-error decomposition, Bernoulli trust-region calculation, and three-response PPO example are worked derivations for this supplement. Their numerical values are teaching choices, not reported large-model experiments.

---

[Previous: Rewards and KL Regularization](#chapter-12) · [Contents](#contents) · [Next: Direct Preference Optimization](#chapter-14)

---

<a id="chapter-14"></a>

<a id="chapter-14--chapter-14-direct-preference-optimization-in-training-pipelines"></a>

# Chapter 14 Direct Preference Optimization in Training Pipelines

> This chapter builds on preference rewards and KL regularization in Chapter 12 and the RLHF procedure in Chapter 13. We will derive DPO from a specified optimization problem, distinguish offline preference fitting from online policy gradients, and examine how an actual training recipe combines preference fitting, supervised anchoring, and refreshed data. Nearby research objectives are brief optional comparisons.

<a id="chapter-14--141-can-comparisons-update-a-policy-directly"></a>

## 14.1 Can comparisons update a policy directly?

The previous chapter first fitted a reward model, then generated responses, and finally updated a policy using their rewards. Now suppose we already have comparison data

```math
D_{\mathrm{pref}}
=\{(x_i,y_{w,i},y_{l,i})\}_{i=1}^{N}.
```

Can these comparisons directly determine how to adjust response probabilities?

There are two steps to answering this question. First, relate a reward function to its ideal policy. Second, rewrite the reward-fitting problem as a policy-fitting problem. Chapter 12 supplies the closed-form relation needed for the first step. Direct Preference Optimization, or DPO, substitutes this relation into a preference likelihood and obtains a loss that directly trains the language model.[1]

The main argument is developed in Sections 14.2–14.4 and connected to a documented model recipe in Sections 14.7–14.8. Sections 14.5–14.6 offer optional comparisons of preference assumptions and score definitions. DPO and its data loop carry the main teaching emphasis.

We begin with original DPO on a fixed dataset and with a fixed reference policy. Its training loss only requires log probabilities of given responses. Candidate generation and preference collection still have costs; they can take place before this optimization phase.

<a id="chapter-14--142-deriving-dpo-from-the-regularized-optimum"></a>

## 14.2 Deriving DPO from the regularized optimum

<a id="chapter-14--1421-the-relation-between-a-reward-and-its-optimal-policy"></a>

### 14.2.1 The relation between a reward and its optimal policy

Fix an input $`x`$, a reward $`R`$, a reference policy $`\pi_{\mathrm{ref}}`$, and $`\beta>0`$. Chapter 12 considered

```math
\max_\pi\left\{
\mathbb E_{y\sim\pi}[R(x,y)]
-\beta D_{\mathrm{KL}}\big(
\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)
\big)
\right\}.
\qquad\text{(14.1)}
```

For a finite response space with positive reference probabilities and finite rewards,

```math
\pi^*(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{R(x,y)/\beta}}{Z(x)}.
```

Take logarithms and solve for the reward:

```math
R(x,y)
=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
\qquad\text{(14.2)}
```

For two responses to the same input, subtraction cancels the partition-function term:

```math
R(x,y_w)-R(x,y_l)
=\beta\left[
\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right].
\qquad\text{(14.3)}
```

The shared input is essential. Responses to different inputs generally have different partition functions, so arbitrary cross-input pairing does not permit this cancellation.

<a id="chapter-14--1422-substituting-into-the-preference-likelihood"></a>

### 14.2.2 Substituting into the preference likelihood

For the trainable policy $`\pi_\theta`$, define

```math
u_\theta(x,y)
=\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
\qquad
h_\theta(x,y_w,y_l)
=u_\theta(x,y_w)-u_\theta(x,y_l).
\qquad\text{(14.4)}
```

We are not assuming that the current model already equals an unknown optimum. Instead, $`\beta\log(\pi_\theta/\pi_{\mathrm{ref}})`$ parameterizes a family of reward scores. Every strictly positive policy gives such a score function, and every finite reward gives a corresponding optimal policy through (14.2), up to an input-dependent reward offset. Preference fitting selects a member of this family.

Using this policy parameterization for the reward difference makes the Bradley–Terry comparison probability $`\sigma(\beta h_\theta)`$. Negative log-likelihood therefore gives

```math
\boxed{
L_{\mathrm{DPO}}(\theta)
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D_{\mathrm{pref}}}
\left[\log\sigma\big(\beta h_\theta(x,y_w,y_l)\big)\right].
}
\qquad\text{(14.5)}
```

The loss does not require evaluating $`Z(x)`$ or fitting a separate reward network. The current policy's implicit reward may be written

```math
\widehat r_\theta(x,y)
=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
\qquad\text{(14.6)}
```

For this score,
$`\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{\widehat r_\theta(x,y)/\beta}=1`$.
Its associated regularized optimum is therefore exactly $`\pi_\theta`$. This is a parameterization identity. It does not establish that the current scores have recovered true human utility.

<a id="chapter-14--1423-what-does-equivalence-require"></a>

### 14.2.3 What does equivalence require?

The derivation connects two optimization formulations. It does not make all finite-sample training procedures equivalent. Recovering the ideal regularized policy from population preference fitting requires conditions such as:

- The preference distribution is representable by scalar reward differences under the assumed Bradley–Terry model.
- The reference policy covers the relevant response space, so the required probability ratios exist.
- Comparisons identify the relevant score differences; in a finite response set, adequate connectivity of the comparison graph is needed.
- The policy family can represent the target distribution, and optimization reaches an appropriate solution.
- Statistical error is controlled; population conclusions do not remove finite-sample noise.

To see why these conditions recover the desired policy, fix a pair $`y_1,y_2`$ whose true preference probability is $`q\in(0,1)`$, and write $`h=u_\theta(x,y_1)-u_\theta(x,y_2)`$. Averaging over both possible labels gives

```math
C(h)=-q\log\sigma(\beta h)
-(1-q)\log(1-\sigma(\beta h)),\qquad
C'(h)=\beta[\sigma(\beta h)-q].
```

Its minimum satisfies $`\beta h=\log(q/(1-q))`$. Under Bradley–Terry this equals $`R(x,y_1)-R(x,y_2)`$. A connected comparison graph propagates these differences to all responses, giving $`\beta u_\theta(x,y)=R(x,y)+c(x)`$. Normalizing the resulting policy recovers (12.7). A disconnected graph leaves a separate undetermined offset for each component. This explains the role of coverage without assuming that every possible pair must be observed.

Under these conditions, the population DPO objective can recover the policy associated with (14.1). Actual DPO and a procedure that first fits a neural reward model and then runs finitely many PPO updates have different parameterizations, data distributions, approximation errors, and optimization paths. Their numerical training losses are also different functions.

<a id="chapter-14--143-what-does-the-dpo-gradient-change"></a>

## 14.3 What does the DPO gradient change?

For one pair, let $`z=\beta h_\theta`$. Then

```math
\ell_{\mathrm{DPO}}=-\log\sigma(z),\qquad
\frac{d\ell}{dz}=-\sigma(-z).
```

Because the reference policy is frozen,

```math
\nabla_\theta\ell_{\mathrm{DPO}}
=-\beta\sigma(-\beta h_\theta)
\left[
\nabla_\theta\log\pi_\theta(y_w\mid x)
-\nabla_\theta\log\pi_\theta(y_l\mid x)
\right].
\qquad\text{(14.7)}
```

A pair whose ordering is poorly explained receives a larger coefficient. A pair with a large positive margin receives a smaller one. The update favors an increase in the preferred response's log ratio relative to the dispreferred response's log ratio.

The complete response log probability is still a sum:

```math
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t).
\qquad\text{(14.8)}
```

The original DPO derivation does not permit silently replacing this sum with an average token log probability. Some later methods deliberately normalize by length; that changes the objective.

<a id="chapter-14--1431-a-preference-pair-that-can-be-checked-by-hand"></a>

### 14.3.1 A preference pair that can be checked by hand

Use reference probabilities $`(0.5,0.25,0.25)`$ and a comparison $`y_A\succ y_C`$. When the current policy equals the reference, $`h_\theta=0`$ and the loss is $`\log2\approx0.693147`$.

Now consider the policy $`(0.6,0.25,0.15)`$ with $`\beta=1`$. Then

```math
h_\theta
=\log\frac{0.6}{0.5}-\log\frac{0.15}{0.25}
=\log2.
```

The modeled comparison probability is $`\sigma(\log2)=2/3`$, and the loss is

```math
-\log(2/3)\approx0.405465.
```

The partial derivatives with respect to the two response log probabilities are $`-1/3`$ and $`+1/3`$. Gradient descent pushes the relative margin upward along directions allowed by the parameterization.

**A relative margin does not determine absolute probabilities.** Consider another policy, $`(0.4,0.5,0.1)`$. It also satisfies

```math
\log\frac{0.4}{0.5}-\log\frac{0.1}{0.25}=\log2.
```

Its loss on this pair is identical, yet the preferred response probability has fallen from $`0.5`$ to $`0.4`$. The unpaired response has gained probability.

This example shows that one preference margin does not uniquely determine the full distribution. It does not claim that every DPO gradient step follows that particular trajectory. Parameter sharing, other prompts, unobserved responses, and data coverage jointly determine the eventual behavior.

<a id="chapter-14--1432-two-roles-for-beta"></a>

### 14.3.2 Two roles for $`\beta`$

In the ideal closed-form relation, $`\beta`$ controls the reward–reference-KL tradeoff. In finite-sample optimization, it also controls the sigmoid's input and the local gradient scale. Increasing it changes when a sample saturates. The presence of $`\beta`$ in front of (14.7) alone does not establish a monotone relationship between $`\beta`$ and the final model's distance from the reference.

For a calculation, restrict attention to two routes with a uniform reference. Suppose repeated comparisons prefer the first route with probability $`q=0.8`$. Write its policy probability as $`p=\sigma(\theta)`$, so the log-ratio difference is $`h=\theta`$. The population loss in Section 14.2.3 has

```math
\theta^*=\frac{\log4}{\beta},\qquad
p^*=\sigma\!\left(\frac{\log4}{\beta}\right),\qquad
-C'(0)=0.3\beta.
```

| $`\beta`$ | Initial update $`-C'(0)`$ | Optimal first-route probability $`p^*`$ |
|---:|---:|---:|
| 0.5 | 0.15 | $`16/17\approx0.9412`$ |
| 1 | 0.30 | $`0.8`$ |
| 2 | 0.60 | $`2/3\approx0.6667`$ |

At the reference, a larger coefficient gives a larger first gradient step at a fixed learning rate. Its population optimum is nevertheless closer to the uniform reference. The gradient at one point and the location of the optimum answer different questions.

<a id="chapter-14--144-algorithm-and-implementation-boundaries"></a>

## 14.4 Algorithm and implementation boundaries

```text
Algorithm 14.1  Original DPO on a fixed preference dataset

Inputs: preference data D_pref, trainable policy πθ,
        frozen reference policy π_ref, coefficient β > 0.
Goal: minimize the empirical version of (14.5).

1. Optionally precompute reference response log probabilities,
   using the same tokenizer and templates as training.
2. Repeat over training batches:
     a. Read (x, y_w, y_l).
     b. Use teacher forcing to compute the current conditional
        log probability of each response.
        Sum response positions, include EOS consistently,
        and exclude padding.
     c. u_w ← logπθ(y_w|x) - logπ_ref(y_w|x).
        u_l ← logπθ(y_l|x) - logπ_ref(y_l|x).
     d. L ← mean(softplus(-β(u_w-u_l))).
     e. θ ← θ - α∇θL.
        Reference probabilities and dataset entries are detached.
3. Select checkpoints using independent generation and evaluation,
   not training preference accuracy alone.
```

Teacher forcing here means evaluating each next-token probability on the supplied response prefix. It does not require generating the response again. A changed chat template, truncation rule, or EOS convention can change the event whose probability is computed, even when the displayed text appears unchanged.

The loss has both modeling and optimization limitations. Cyclic preferences violate the scalar Bradley–Terry assumption. Deterministic separable comparisons may encourage continually increasing log-ratio margins. Fixed data do not directly evaluate new responses generated later in training. Preference classification and generation quality must be assessed separately.[2,8]

<a id="chapter-14--145-optional-theoretical-comparison-a-finite-target-margin"></a>

## 14.5 Optional theoretical comparison: A finite target margin

DPO's logistic likelihood is a modeling choice. Identity Preference Optimization (IPO) provides a short comparison in which the target is winning against responses from a behavior distribution $`\mu`$.[2] It is included to clarify assumptions, not as an additional required recipe used by the important models studied here.

For a fixed input, define

```math
g(y)=\mathbb E_{y'\sim\mu}[P(y\succ y'\mid x)].
\qquad\text{(14.9)}
```

Optimize the bounded preference score with reference regularization:

```math
\max_\pi\left\{\mathbb E_{y\sim\pi}g(y)
-\tau_{\mathrm{IPO}}D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\right\},
\qquad \tau_{\mathrm{IPO}}>0.
\qquad\text{(14.10)}
```

Chapter 12 then gives the optimal log-ratio difference

```math
\log\frac{\pi^*(y)/\pi_{\mathrm{ref}}(y)}
{\pi^*(y')/\pi_{\mathrm{ref}}(y')}
=\frac{g(y)-g(y')}{\tau_{\mathrm{IPO}}}.
\qquad\text{(14.11)}
```

For independently sampled candidates from the same $`\mu`$ and complementary preferences under pair reversal, the population fitting problem yields

```math
L_{\mathrm{IPO}}(\theta)
=\mathbb E\left(h_\theta(x,y_w,y_l)-\frac{1}{2\tau_{\mathrm{IPO}}}\right)^2.
\qquad\text{(14.12)}
```

Write $`\tau=\tau_{\mathrm{IPO}}`$. The factor $`1/2`$ follows by treating an observed comparison and its reverse together: their labels are 1 and 0, while their log-ratio differences are $`h`$ and $`-h`$. Thus $`\tfrac12[(h-1/\tau)^2+(-h)^2]=(h-1/(2\tau))^2+1/(4\tau^2)`$.

Why does this sampled loss fit (14.11)? Let $`f(y)=u_\theta(x,y)`$, so $`h(y,y')=f(y)-f(y')`$, and let $`I`$ indicate that $`y`$ wins. For $`y,y'\overset{\mathrm{iid}}\sim\mu`$ and complementary comparison probabilities,

```math
\mathbb E[hI]
=2\,\mathrm{Cov}_\mu(f,g)
=\mathbb E[h(g(y)-g(y'))].
```

Consequently, the squared losses with targets $`I/\tau_{\mathrm{IPO}}`$ and $`(g(y)-g(y'))/\tau_{\mathrm{IPO}}`$ have the same parameter-dependent cross-term; their difference is constant in the policy. This is an identity after averaging over candidate pairs, not an equality of the two targets for each pair. Recovering the entire ideal policy additionally requires matched support of $`\mu`$ and $`\pi_{\mathrm{ref}}`$, representability, and adequate optimization. Arbitrary pair filtering need not preserve the population argument.[2]

For one deterministic preference pair, DPO keeps favoring larger margins, whereas (14.12) has a finite minimum. With two responses, a uniform reference, and $`\tau_{\mathrm{IPO}}=0.5`$, the target margin is 1 and the preferred response probability is $`\sigma(1)\approx0.7311`$. This controls that fitted pair; it is not a universal bound on policy change or unobserved responses.

<a id="chapter-14--146-optional-alternatives-feedback-type-and-response-scores"></a>

## 14.6 Optional alternatives: Feedback type and response scores

The following alternatives illustrate changes of information or objective. The adoption audit did not establish these exact algorithms as core recipes of the model families used in this book. Their original papers support the definitions, not a claim of widespread deployment.[3–5] Readers can proceed to Section 14.7 after understanding the distinctions in the table.

| Research example | Question it changes | Main limitation to inspect |
|---|---|---|
| KTO | Can an individual response be approved or disapproved without a same-input pair? | Class imbalance, saturation and reference-point estimation |
| ORPO | Can supervised learning be combined with a comparison based on normalized response scores? | Meaning of the score and the supervised-token mask |
| SimPO | Can normalized log probabilities be compared with a target margin, without a reference policy? | Length weighting, score scale and remaining length effects |

These distinctions are useful without a second set of implementation recipes. KTO uses a bounded sigmoid utility rather than DPO's log likelihood; its practical reference-point estimate and class balance matter. ORPO combines chosen-response fitting with an odds comparison of normalized scores. SimPO compares average token log probabilities with a margin. None is specified merely by deleting DPO's reference term.[3–5]

Length normalization is the shared issue worth retaining. Define $`\overline\ell(y)=T^{-1}\log\pi_\theta(y\mid x)`$. Its exponential is a geometric mean of token probabilities, not a normalized complete-response distribution. Total log probabilities $`-3`$ over three tokens and $`-2.4`$ over two tokens rank the shorter response higher; their averages $`-1`$ and $`-1.2`$ reverse that ranking. The original papers contain the variant-specific losses; this chapter retains the general lesson that changing a response score changes the objective.

<a id="chapter-14--147-a-deployed-dpo-recipe-selection-anchoring-and-fresh-data"></a>

## 14.7 A deployed DPO recipe: Selection, anchoring, and fresh data

Llama 3 provides a concrete implementation of the central idea. Its recipe alternates reward-ranked response selection, SFT, and DPO, refreshing data across six rounds. During DPO, it masks formatting tokens and adds a chosen-response negative log-likelihood term.[9] This illustrates why the original objective and a production recipe must be described separately.

Let $`M_t`$ be the declared response mask and write $`\ell_M(y)=\sum_t M_t\log\pi_\theta(a_t\mid s_t)`$. Define the reference score with the same mask. An illustrative combined objective is

```math
L_{\mathrm{pair+anchor}}
=-\log\sigma\!\left(\beta\left[
\ell_M(y_w)-\ell_{M,\mathrm{ref}}(y_w)
-\ell_M(y_l)+\ell_{M,\mathrm{ref}}(y_l)\right]\right)
+\alpha[-\ell_M(y_w)].
\qquad\text{(14.13)}
```

The DPO and NLL masks can be declared independently. Equation (14.13) uses a common mask only to simplify this teaching example; the report does not establish identical masking and reduction for both terms.

The extra term directly rewards fitting the chosen response. Return to the two distributions from Section 14.3.1, assume every response position is included, and choose $`\alpha=0.2`$. Their DPO term is equal, but their anchor terms are $`-0.2\log0.6\approx0.1022`$ and $`-0.2\log0.4\approx0.1833`$. The combined loss now favors the distribution with higher chosen-response probability. This is a calculation for our finite model, not a claim that the added term guarantees monotone improvement of every chosen probability under shared neural parameters.

The published Llama 3 NLL coefficient is 0.2.[9] The numerical effect in a reproduction also depends on token reduction and masking. In particular, excluding generated formatting or termination tokens from $`\ell_M`$ makes it a masked score rather than the full response log probability in (14.8). The clean reward-reparameterization proof does not automatically transfer unchanged to that modified score. A stabilizing implementation choice and an exact distributional identity should be kept distinct.

```text
Algorithm 14.2  Teaching loop inspired by iterative model recipes

1. Freeze a candidate-generation checkpoint and record its version.
2. Obtain fresh prompts, sampled responses, and comparison judgments.
3. Use selected high-quality responses for SFT where required.
4. Initialize the preference-training policy and record its reference.
5. Fit preference pairs with declared masks and any chosen-response
   likelihood term; keep candidate generation and labels detached.
6. Evaluate new generations independently before refreshing the data.
```

This loop explains a common data flow. It is not an exact reconstruction of every model's reference policy, optimizer schedule, or data mixture. A reward model may still rank SFT candidates even when the DPO update itself does not call one. A fresh dataset reduces some mismatch with current generations, but does not remove judge bias, selection effects, or the need for independent evaluation. Chapter 20 studies the distribution induced by response selection.

<a id="chapter-14--148-online-and-iterative-preference-optimization"></a>

## 14.8 Online and iterative preference optimization

A fixed dataset may omit responses produced by the current policy. Repeatedly generating candidates, obtaining comparisons, and fitting the refreshed data addresses this changing coverage problem. Llama 3 documents such iterative data collection.[9] Online AI Feedback (OAIF) and Self-Rewarding Language Models study particular research implementations; they are useful for analyzing the mechanism, without establishing that their exact algorithms trained Llama 3.[6,7]

```text
Algorithm 14.3  Teaching online DPO with a fixed reference

Fix π_ref, choose an independent comparator Judge, and initialize πθ.

Repeat:
  1. Sample prompts and generate two or more responses from a current
     policy snapshot.
  2. Obtain (x, y_w, y_l) from Judge.
     Handle ties and invalid responses under a stated rule.
  3. Freeze these responses and labels.
     Perform a specified number of Algorithm 14.1 updates.
  4. Evaluate generation quality independently and sample another batch.
```

The comparator can be a human, another language model, a reward model, or a procedure involving program verification. Changing its source does not by itself change the DPO loss. Online generation also does not establish reliable feedback or adequate exploration.

<a id="chapter-14--1481-online-sampling-does-not-determine-the-gradient"></a>

### 14.8.1 Online sampling does not determine the gradient

Let $`\ell_\theta`$ be a preference loss. If we define

```math
F(\theta)
=\mathbb E_{y_1,y_2\sim\pi_\theta}[\ell_\theta(y_1,y_2)],
```

the full derivative generally contains both

```math
\nabla F
=\mathbb E\left[
\nabla_\theta\ell_\theta
+\ell_\theta\left(
\nabla_\theta\log\pi_\theta(y_1)
+\nabla_\theta\log\pi_\theta(y_2)
\right)
\right].
\qquad\text{(14.14)}
```

The input is suppressed, candidates are conditionally independent, and the comparator's conditional distribution is held fixed. If it is stochastic, the expectation includes its labels as well.

Practical online DPO often stops gradients through candidate generation and labeling and retains only $`\nabla_\theta\ell_\theta`$. OAIF explicitly specifies this choice.[6] It is an iterative procedure that resamples and then fits the current comparisons. It is not generally an unbiased estimator of the full derivative in (14.14), and online sampling alone does not make it a REINFORCE update.

The procedure must be understood using its own update rule. Recording the sampling distribution, fitted loss, and gradient paths separately makes algorithm comparisons precise.

<a id="chapter-14--1482-fixed-and-updated-reference-policies"></a>

### 14.8.2 Fixed and updated reference policies

With one fixed $`\pi_{\mathrm{ref}}`$, the reference-relative objective retains its meaning across rounds. Replacing the reference after every round with the preceding policy creates a sequence of local-reference objectives. Small changes at each stage can accumulate into a large overall change. These configurations should be distinguished when reporting “iterative DPO.”

If the feedback model also changes, policy improvement must be separated from changes in the evaluation criterion. Independent held-out evaluation, external verifiable tasks, and a fixed comparator help identify that distinction. Repeatedly scoring a model with its own changing evaluator is insufficient evidence of continued improvement.

<a id="chapter-14--149-choosing-an-objective-to-study-or-implement"></a>

## 14.9 Choosing an objective to study or implement

| Training decision | Mechanism to inspect | Evaluation needed |
|---|---|---|
| Fit an available comparison dataset | DPO, its reference distribution, and pair coverage | Held-out comparisons and independently judged fresh generations |
| Preserve chosen-response fit | Explicit supervised likelihood term with its own mask and reduction | Chosen likelihood, formatting, task success and preference quality |
| Refresh comparisons across rounds | Candidate policy, judge, retention rule, and reference-update schedule | Separate effects of data freshness and changed objectives |
| Combine online RL with preference fitting | Stage-specific reward, data and optimizer | Stage ablations under comparable data and compute budgets |
| Change a feedback assumption | The optional objectives in Sections 14.5–14.6 | Evidence that the new information or score fits the actual task |

A useful comparison holds initialization, prompts, feedback, token budget and evaluation fixed where possible. Changing the data and the loss together cannot isolate the effect of the loss. Research studies of online and offline alignment provide controlled examples of this distinction, with conclusions limited to their settings.[8] Llama 4's official SFT–online-RL–DPO sequence further illustrates that these stages can be complementary; the report does not supply a universal ranking or identify its RL optimizer.[10]

<a id="chapter-14--1410-questions-and-answers"></a>

## 14.10 Questions and answers

**Is DPO reinforcement learning?**

It has a precise mathematical connection to KL-regularized reward maximization and is often discussed within a broad RLHF or preference-alignment framework. Original DPO trains directly on fixed comparisons without the online rollout-and-policy-gradient loop of REINFORCE or PPO. Describing its objective, data, and update is more informative than assigning a label alone.

**Does removing a separate reward model remove reward overoptimization?**

Implicit rewards and preference losses still reflect finite samples, distribution shift, and incorrect labels. Removing a network does not remove the statistical assumptions of preference modeling.

**Does deleting DPO's reference term give SimPO?**

SimPO also introduces average token log probabilities and a target margin. Removing a reference term alone leaves those choices unspecified.

**Does online DPO replace PPO or GRPO?**

The methods use different feedback and update mechanisms. Verifiable rewards, costly comparisons, multi-turn environments, and sampling budgets affect the choice. The equations do not imply a universal replacement.

**Can SFT and preference optimization be combined?**

Yes. Llama 3 explicitly adds chosen-response NLL during DPO.[9] Section 14.7 shows why that term supplies information absent from a single relative margin. Report the combined objective, masks and loss reductions so the effect is not attributed solely to unmodified DPO.

<a id="chapter-14--1411-exercises-and-solution-outlines"></a>

## 14.11 Exercises and solution outlines

<a id="chapter-14--exercise-141-cancellation-of-the-partition-function"></a>

### Exercise 14.1: Cancellation of the partition function

Let $`R(y_A)=2`$, $`R(y_B)=1`$, and $`\beta=1`$. Using the optimal policy from Chapter 12, evaluate

```math
\log\frac{\pi^*(y_A)}{\pi_{\mathrm{ref}}(y_A)}
-\log\frac{\pi^*(y_B)}{\pi_{\mathrm{ref}}(y_B)}.
```

**Solution outline.** The terms are $`2-\log Z`$ and $`1-\log Z`$, so their difference is 1 and the comparison probability is $`\sigma(1)`$. Computing the difference does not require enumerating other responses or evaluating $`Z`$.

<a id="chapter-14--exercise-142-preference-order-and-the-full-distribution"></a>

### Exercise 14.2: Preference order and the full distribution

Reference probabilities are $`(0.5,0.25,0.25)`$. Why do $`(0.6,0.25,0.15)`$ and $`(0.4,0.5,0.1)`$ have equal DPO loss on one sample $`y_A\succ y_C`$?

**Solution outline.** Both policies have $`\pi(y_A)/\pi(y_C)=4`$, while the reference ratio is 2. Thus $`h=\log2`$ for both. One relative ratio does not determine the entire three-response distribution.

<a id="chapter-14--exercise-143-a-finite-margin-optional"></a>

### Exercise 14.3: A finite margin (optional)

Two responses have reference probability $`1/2`$ each. Let $`\tau_{\mathrm{IPO}}=1`$ and consider one deterministic preference direction. Find the preferred response probability minimizing its sample square loss.

**Solution outline.** The optimal margin is $`h=1/2`$, giving $`\pi_w/\pi_l=e^{1/2}`$ and $`\pi_w=\sigma(1/2)\approx0.6225`$.

<a id="chapter-14--exercise-144-masked-scores-and-response-probabilities"></a>

### Exercise 14.4: Masked scores and response probabilities

Suppose a generated EOS contributes $`\log\pi_\theta(\mathrm{EOS}\mid s)`$ to the complete-response log probability. If that term is removed from a DPO score, can the score still be substituted unchanged into the probability identity (14.2)?

**Solution outline.** No. The remaining sum omits a generated action probability. It defines a useful possible training score, but generally is not the log probability of the original complete-response event. Any equivalence claim must analyze the modified objective.

<a id="chapter-14--exercise-145-complete-probability-and-geometric-mean"></a>

### Exercise 14.5: Complete probability and geometric mean

Two responses have lengths 2 and 4, with every conditional token probability equal to $`0.5`$. Find their complete-response probabilities and geometric means. Does their equal geometric mean establish equal probabilities of generating the two responses?

**Solution outline.** The complete probabilities are $`0.25`$ and $`0.0625`$, while both geometric means are $`0.5`$. The equal normalized scores do not imply equal complete-response probabilities.

<a id="chapter-14--exercise-146-the-gradient-of-online-sampling"></a>

### Exercise 14.6: The gradient of online sampling

Why does sampling responses from the current policy fail to establish that backpropagating only through the preference loss gives $`\nabla F`$?

**Solution outline.** The sampling distribution also depends on the parameters. Its derivative contributes the score-function terms in (14.14). Stopping gradients through sampling defines a different update rule that requires its own analysis.

<a id="chapter-14--exercise-147-a-chosen-response-anchor"></a>

### Exercise 14.7: A chosen-response anchor

Use the two policies in Exercise 14.2 and add $`-\alpha\log\pi_\theta(y_A\mid x)`$ to their equal DPO losses. Which is preferred for any $`\alpha>0`$? Does that imply a guarantee for the next neural-network gradient step?

**Solution outline.** The policy assigning $`0.6`$ to $`y_A`$ has the smaller anchor loss than the one assigning $`0.4`$. The comparison is between two fixed distributions. Shared parameters, other pairs and finite optimization steps prevent turning it into a guarantee about each response's update.

<a id="chapter-14--references"></a>

## References

1. Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023; checked version: arXiv v3, 29 July 2024. Sections 3–5 and Appendices A.1–A.3; equations (4)–(7) give the reward parameterization and loss, and the unnumbered display following equation (7) gives the gradient used here. Appendix A.4 contains sign inconsistencies in this version, including its PDF on printed page 17; the chapter differentiates the stated loss directly and agrees with the Section 4 gradient. [Paper](https://arxiv.org/html/2305.18290v3) · [Same-version PDF](https://arxiv.org/pdf/2305.18290v3).
2. Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences*. First released in 2023; AISTATS 2024; checked version: arXiv v2, 22 November 2023. Sections 4–5, Theorem 2, Proposition 3, and equations (8)–(17): IPO's objective, support assumptions, and sampled square loss. [Paper](https://arxiv.org/html/2310.12036v2).
3. Ethayarajh et al. *KTO: Model Alignment as Prospect Theoretic Optimization*. ICML 2024; checked version: arXiv v3, 3 September 2024. Section 4.1, equation (8), and “KL Estimate”: unpaired feedback, the detached reference point, and its biased batch approximation. [Paper](https://arxiv.org/html/2402.01306v3).
4. Hong et al. *ORPO: Monolithic Preference Optimization without Reference Model*. EMNLP 2024. Optional comparison of combined likelihood and preference objectives. [Proceedings](https://aclanthology.org/2024.emnlp-main.626/) · [Checked arXiv v2](https://arxiv.org/html/2403.07691v2).
5. Meng et al. *SimPO: Simple Preference Optimization with a Reference-Free Reward*. NeurIPS 2024. Optional comparison of length-normalized scoring and a target margin. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html) · [Checked arXiv v2](https://arxiv.org/html/2405.14734v2).
6. Guo et al. *Direct Language Model Alignment from Online AI Feedback*. 2024; checked version: arXiv v2, 29 February 2024. Section 3 and Algorithm 1 explicitly stop gradients through sampling and annotation. [Paper](https://arxiv.org/html/2402.04792v2).
7. Yuan et al. *Self-Rewarding Language Models*. First released in 2024; checked version: arXiv v3, 28 March 2025. Sections 2.2–2.4: feedback construction and iterative training. [Paper](https://arxiv.org/html/2401.10020v3).
8. Tang et al. *Understanding the performance gap between online and offline alignment algorithms*. 2024; checked version: arXiv v1. Sections 5–7 analyze classification, generation, and sampling distributions. Used here to motivate separate evaluation of those quantities, not to assert a universal empirical ranking. [Paper](https://arxiv.org/html/2405.08448v1).

9. Grattafiori et al. *The Llama 3 Herd of Models*. 2024; checked version: arXiv v3. Sections 4.1.2–4.1.6 document reward-ranked SFT, DPO with formatting-token masks and chosen NLL, and iterative data collection. [Official report](https://arxiv.org/html/2407.21783v3).
10. Meta. *The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation*. 2025. “Post-training our new models” gives the SFT–online-RL–DPO stage order. [Official article](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).

The finite candidate calculations, common computational templates, and exposition of the full online-sampling derivative are teaching constructions. The exact objective of each named method is attributed to its primary paper. Our explicit masks and notation are pedagogical conventions, not verified defaults of every implementation.

---

[Previous: PPO and RLHF](#chapter-13) · [Contents](#contents) · [Next: REINFORCE, RLOO, and GRPO](#chapter-15)

---

<a id="chapter-15"></a>

<a id="chapter-15--chapter-15-from-reinforce-to-rloo-and-grpo"></a>

# Chapter 15. From REINFORCE to RLOO and GRPO

> This chapter builds on Chapters 9 and 10 of the original book and Chapter 13 of this supplement. We will use one policy-gradient identity to understand methods that do not train a value network. The main questions are how to construct a baseline, how leave-one-out estimation differs from subtracting a group mean, and how normalization and clipping change the resulting update.

<a id="chapter-15--151-motivating-question-does-every-token-need-a-value-estimate"></a>

## 15.1 Motivating question: Does every token need a value estimate?

Chapter 13 used a value function $`V_\phi(s_t)`$ to estimate the return available from a response prefix. GAE then converted these estimates into an advantage for each token. Training the value function requires memory, computation, and data. When the task supplies a reward only after an entire response has been generated, a natural question follows: can we update the policy using the completed response and its final reward directly?

The answer follows from REINFORCE, introduced in Chapter 9 of the original book. The log probability of a response is the sum of its token log probabilities. Consequently, a response-level reward can supply a policy-gradient estimate for every generated action. A value network is one way to estimate future returns and reduce variance; its existence is not a requirement of the policy-gradient identity. The original REINFORCE paper provides the historical foundation [6].

Removing the value network leaves two questions. First, how can we reduce the variance of an update when responses to the same prompt receive very different rewards? Second, how can a relative comparison provide a learning signal when all sampled responses receive the same reward? We use the leave-one-out baseline to establish the estimation principle, then develop the group-relative update used in important model-training pipelines [1, 2].

GRPO is a central example because DeepSeek-R1, Qwen2.5 and the initial Qwen3 report explicitly identify it as a training method [3, 9, 10]. Their data, reward mixtures and training stages differ. A shared optimizer name therefore does not specify a complete recipe. RLOO also has a documented connection to deployed-model training: Command A reports using CoPG offline and online on-policy, and identifies the on-policy case as equivalent to RLOO [12]. We retain the baseline derivation for this connection and for understanding why a within-group mean changes a finite-sample estimate. Additional baseline and batch-normalization variants are optional examples.

Throughout the initial derivations, the reward function $`R(x,y)`$ is fixed during sampling and updating, $`\gamma=1`$, and no KL term is included. We restore KL regularization explicitly when it is needed. Responses obey the finite generation budget and termination convention of Chapter 11, so the sample space includes both normally terminated responses and explicitly marked truncated outcomes.

<a id="chapter-15--152-the-policy-gradient-for-a-complete-response"></a>

## 15.2 The policy gradient for a complete response

Given a prompt $`x`$, let the policy generate a response

```math
y=(a_1,\ldots,a_T),\qquad
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\quad s_t=(x,a_{\lt t}).
\qquad\text{(15.1)}
```

The length $`T`$ counts all actions actually sampled, including EOS when it occurs. Fix $`x`$ for the moment, and consider

```math
J_x(\theta)=\sum_y\pi_\theta(y\mid x)R(x,y).
\qquad\text{(15.2)}
```

Assume that differentiation can be interchanged with summation and that the score is defined on the sampled support. For the finite examples in this chapter, strictly positive softmax probabilities satisfy these conditions. Applying $`\nabla p=p\nabla\log p`$ gives

```math
\begin{aligned}
\nabla_\theta J_x
&=\sum_y \pi_\theta(y\mid x)R(x,y)
      \nabla_\theta\log\pi_\theta(y\mid x)\\
&=\mathbb E_{y\sim\pi_\theta}
  \left[R(x,y)\sum_{t=1}^{T}
  \nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
\qquad\text{(15.3)}
```

Taking the expectation over $`x\sim\mathcal D`$ gives the gradient for the training distribution. Equation (15.3) also explains how discrete generation can be used in gradient-based learning. We sample tokens, evaluate their reward, and differentiate their log probabilities. We do not differentiate through the discrete sampling operation or the verifier.

<a id="chapter-15--1521-why-can-the-same-reward-be-used-for-every-token"></a>

### 15.2.1 Why can the same reward be used for every token?

Suppose the navigation response is **R D STOP**, and its final success reward is $`1`$. Its contribution in (15.3) is

```math
\nabla\log\pi_\theta(R\mid x)
+\nabla\log\pi_\theta(D\mid x,R)
+\nabla\log\pi_\theta(STOP\mid x,R,D).
```

All three coefficients are the same, but the actions and conditioning prefixes differ. Increasing the probability of the successful response involves all three conditional distributions.

This estimator is valid in expectation. A single successful response, however, does not identify which action was most responsible for success. This is the credit-assignment difficulty associated with terminal rewards.

If rewards are available at intermediate steps, causality allows us to use the return from the current action onward:

```math
G_t=\sum_{u=t}^{T}r_u,
\qquad
g=\sum_tG_t\nabla\log\pi_\theta(a_t\mid s_t).
\qquad\text{(15.4)}
```

To see why, condition on the history before $`a_t`$. Past rewards are already determined, while the conditional expectation of $`\nabla\log\pi_\theta(a_t\mid s_t)`$ is zero. Their contribution to the expected gradient therefore vanishes. With only a terminal task reward, every $`G_t`$ equals $`R`$. With a token-level KL penalty, the remaining accumulated penalty generally differs between positions.

<a id="chapter-15--1522-a-gradient-that-can-be-calculated-exactly"></a>

### 15.2.2 A gradient that can be calculated exactly

Return to the three navigation responses used throughout the supplement:

| Response | Token sequence | Probability | Reward |
|---|---|---:|---:|
| $`y_A`$ | **R D STOP** | $`0.50`$ | $`1`$ |
| $`y_B`$ | **D R STOP** | $`0.25`$ | $`1`$ |
| $`y_C`$ | **R STOP** | $`0.25`$ | $`0`$ |

For this calculation, represent the three complete responses by a softmax policy with logits $`z_A,z_B,z_C`$:

```math
p_j=\frac{e^{z_j}}{\sum_ke^{z_k}}.
```

The expected reward is $`J=0.5+0.25=0.75`$. Since

```math
\frac{\partial\log p_i}{\partial z_j}
=\mathbf1\{i=j\}-p_j,
```

we obtain

```math
\frac{\partial J}{\partial z_j}=p_j(R_j-J),
\qquad
\nabla_zJ=(0.125,\ 0.0625,\ -0.1875).
\qquad\text{(15.5)}
```

Both successful responses should receive an increase in their logits, and the unsuccessful response should receive a decrease. This exact vector gives us a reference for examining stochastic estimators.

A gradient calculated from one random sample need not equal (15.5). Such a discrepancy alone does not establish bias. Bias concerns the expectation over repeated sampling at the same parameter value.

<a id="chapter-15--153-what-a-baseline-changes"></a>

## 15.3 What a baseline changes

Let $`b(x)`$ be independent of the current random response $`y`$, conditional on $`x`$. Then

```math
\mathbb E_y[\nabla\log\pi_\theta(y\mid x)]
=\sum_y\nabla\pi_\theta(y\mid x)
=\nabla1=0.
```

It follows that

```math
\mathbb E_y[(R(x,y)-b(x))\nabla\log\pi_\theta(y\mid x)]
=\nabla J_x.
\qquad\text{(15.6)}
```

This is the response-level form of baseline invariance from Chapter 10. Subtracting a baseline expresses the reward relative to a reference value while preserving the expected gradient.

A baseline can be obtained from a moving average, other responses to the same prompt, a greedily decoded response, or a value network. It may depend on the current parameter. Equation (15.6) still holds at each fixed parameter value, provided the baseline does not depend on the current sampled response. In the policy-gradient update, however, the baseline is treated as a coefficient: its gradient is stopped. Differentiating every factor in $`(R-b_\theta)\log\pi_\theta`$ would introduce the additional term $`-\nabla b_\theta\log\pi_\theta`$.

A common loss implementation is therefore

```math
L_{\mathrm{RF}}=-\frac1N\sum_{i=1}^{N}
\mathrm{sg}(R_i-b_i)\log\pi_\theta(y_i\mid x_i),
\qquad\text{(15.7)}
```

where $`\mathrm{sg}`$ retains the value of an expression and stops its gradient. Minimizing this loss follows the estimated reward gradient in the ascent direction.

If a baseline leaves the mean unchanged, why introduce it? Consider again the three-response example. Write the single-sample logit gradient as $`g_b=(R-b)(e_y-p)`$, where $`e_y`$ is the one-hot vector for the sampled response. Direct enumeration gives

```math
\mathrm{tr}\,\mathrm{Cov}(g_b)
=\mathbb E\|g_b\|^2-\|\mathbb E g_b\|^2
=0.3515625-0.8125b+0.625b^2.
```

| Baseline $`b`$ | Mean gradient | Total variance |
|---|---|---:|
| $`0`$ | $`(0.125,0.0625,-0.1875)`$ | $`0.3515625`$ |
| Mean reward $`0.75`$ | Same | $`0.09375`$ |
| $`0.65`$ | Same | $`0.0875`$ |
| $`2`$ | Same | $`1.2265625`$ |

For example, the squared norm of the gradient when $`y_A`$ is sampled is

```math
(1-b)^2\|(0.5,-0.25,-0.25)\|^2=0.375(1-b)^2.
```

The other two outcomes are treated similarly and then weighted by their probabilities. A suitable baseline makes finite-sample estimates less dispersed. A poorly chosen baseline can increase their variance. Baseline invariance establishes the mean; a separate variance calculation determines usefulness.

---

**Further discussion: Is the mean reward the minimum-variance baseline?**

Fix $`x`$ and write $`u(y)=\nabla\log\pi_\theta(y\mid x)`$. Since a baseline leaves the mean gradient unchanged, minimizing the trace of the gradient covariance is equivalent to minimizing

```math
F(b)=\mathbb E[(R-b)^2\|u\|^2].
```

Differentiating with respect to the scalar $`b`$ gives

```math
F'(b)=2b\mathbb E\|u\|^2-2\mathbb E[R\|u\|^2].
```

If $`\mathbb E\Vert u\Vert ^2>0`$, then $`F''(b)=2\mathbb E\Vert u\Vert ^2>0`$, and the unique minimizer is

```math
b^*(x)=\frac{\mathbb E[R\|u\|^2]}{\mathbb E[\|u\|^2]}.
\qquad\text{(15.8)}
```

Thus the optimal scalar baseline weights rewards by the squared norm of their score gradients. It equals the ordinary mean reward when $`\mathrm{Cov}(R,\Vert u\Vert ^2)=0`$; a constant score-gradient norm is one sufficient condition.

In the example, $`\mathbb E[R\Vert u\Vert ^2]=0.40625`$ and $`\mathbb E\Vert u\Vert ^2=0.625`$, so $`b^*=0.65`$. If the denominator is zero, the score gradient vanishes almost surely and every baseline gives the zero gradient.

Equation (15.8) is derived here for a response-level estimator. The broader theory of baseline variance reduction, including the fact that the mean reward need not be optimal, is developed by Greensmith, Bartlett, and Baxter [8]. Their continuing-process setting should not be identified with every finite-response formula without checking assumptions.

---

<a id="chapter-15--1531-optional-example-a-greedy-response-baseline"></a>

### 15.3.1 Optional example: A greedy-response baseline

ReMax [5] uses a separately decoded greedy response:

```math
b(x)=R(x,y_{\mathrm{greedy}}).
\qquad\text{(15.9)}
```

At fixed parameters and with deterministic tie breaking, this baseline is independent of the random response used for the score gradient. It therefore satisfies (15.6) when its gradient is stopped. A successful greedy response gives a failed sampled response a negative coefficient; a failed greedy response leaves a sampled success with a positive coefficient. The extra generation has a cost and does not guarantee variance reduction. It is not an additional on-policy sample.

<a id="chapter-15--154-rloo-other-responses-provide-the-baseline"></a>

## 15.4 RLOO: Other responses provide the baseline

For one prompt $`x`$, independently sample $`K\ge2`$ responses $`y_1,\ldots,y_K`$ and obtain rewards $`R_1,\ldots,R_K`$. Exclude the current response when constructing its baseline:

```math
b_{-i}=\frac1{K-1}\sum_{j\ne i}R_j,
\qquad
\widehat A_i^{\mathrm{LOO}}=R_i-b_{-i}.
\qquad\text{(15.10)}
```

The resulting estimator is

```math
\widehat g_{\mathrm{LOO}}
=\frac1K\sum_{i=1}^{K}\widehat A_i^{\mathrm{LOO}}
\nabla\log\pi_\theta(y_i\mid x).
\qquad\text{(15.11)}
```

LOO stands for *leave one out*. Excluding response $`i`$ makes its baseline independent of that response, conditional on the prompt. To verify the argument, let $`u_i=\nabla\log\pi_\theta(y_i\mid x)`$. For $`j\ne i`$,

```math
\mathbb E[R_ju_i\mid x]
=\mathbb E[R_j\mid x]\mathbb E[u_i\mid x]=0.
```

Each summand therefore retains the correct expected gradient, and so does their average.

This conclusion assumes independent on-policy sampling, a fixed reward, and the absence of clipping or an additional random normalization. The multi-sample baseline predates its use in LLM alignment: Kool, van Hoof, and Welling discuss the estimator in structured prediction [7], and Ahmadian et al. study its LLM application [1].

<a id="chapter-15--1541-why-subtracting-the-group-mean-is-different"></a>

### 15.4.1 Why subtracting the group mean is different

Let $`\bar R=K^{-1}\sum_iR_i`$. Simple algebra gives

```math
R_i-b_{-i}=\frac{K}{K-1}(R_i-\bar R).
\qquad\text{(15.12)}
```

Consequently, subtracting the mean that includes the current response, without the correction factor, yields

```math
\mathbb E\left[\frac1K\sum_i(R_i-\bar R)u_i\right]
=\frac{K-1}{K}\nabla J_x.
\qquad\text{(15.13)}
```

For fixed $`K`$, the discrepancy is a common multiplicative factor and can often be absorbed into the learning rate. Nevertheless, the numerical gradient is not an unbiased estimate of $`\nabla J_x`$. If group size differs between prompts, the factor changes their relative weights. Dividing by a random group standard deviation introduces a further change that this proof does not cover.

<a id="chapter-15--1542-a-complete-group-calculation"></a>

### 15.4.2 A complete group calculation

Suppose four independent draws produce $`y_A,y_B,y_C,y_C`$, with rewards $`(1,1,0,0)`$. Repeated responses are permitted under independent sampling.

| Sample | $`R_i`$ | $`b_{-i}`$ | RLOO coefficient | Group-centered coefficient |
|---|---:|---:|---:|---:|
| $`y_A`$ | $`1`$ | $`1/3`$ | $`2/3`$ | $`1/2`$ |
| $`y_B`$ | $`1`$ | $`1/3`$ | $`2/3`$ | $`1/2`$ |
| First $`y_C`$ | $`0`$ | $`2/3`$ | $`-2/3`$ | $`-1/2`$ |
| Second $`y_C`$ | $`0`$ | $`2/3`$ | $`-2/3`$ | $`-1/2`$ |

The four RLOO coefficients sum to zero. Since $`\nabla_z\log p_i=e_i-p`$, the common $`-p`$ terms cancel, leaving

```math
\widehat g_{\mathrm{LOO}}=(1/6,1/6,-1/3),
\qquad
\widehat g_{\mathrm{centered}}=(1/8,1/8,-1/4).
\qquad\text{(15.14)}
```

The factor between the two is $`4/3`$, as predicted by (15.12). Neither sample vector equals the exact gradient in (15.5). Averaging the RLOO estimator over all possible groups, with their probabilities, recovers that gradient.

<a id="chapter-15--algorithm-151-basic-on-policy-rloo"></a>

### Algorithm 15.1. Basic on-policy RLOO

~~~text
Input: policy πθ, prompt distribution D, fixed reward R, group size K ≥ 2

Repeat:
    Sample a batch of prompts x.
    For each x, independently generate K complete responses from πθ.
    Evaluate Ri and set bi = (sum_j Rj - Ri) / (K - 1).
    Set Ai = stop_gradient(Ri - bi).
    Form L = -mean over prompts and responses
             [Ai × sum_t log πθ(ai,t | si,t)].
    Take one gradient-descent step on L.
    Generate fresh data.
~~~

Multiple updates on the same generated batch use old-policy data after the first update. Such reuse requires an explicitly specified surrogate, importance ratio, or other correction. Combining an RLOO baseline with PPO clipping is possible, but its properties should be analyzed as those of the combined method.

<a id="chapter-15--155-grpo-group-relative-coefficients-and-a-clipped-objective"></a>

## 15.5 GRPO: Group-relative coefficients and a clipped objective

The original GRPO formulation samples several responses to each prompt and replaces the value network by group centering and standardization [2]. Later recipes can change these components: DeepSeek-V3.2 explicitly uses centered rewards without the group standard-deviation factor [11]. We first analyze the original formula, so that such changes can be understood rather than hidden by the common name. For unambiguous calculations, we use the population standard deviation:

```math
\bar R=\frac1K\sum_iR_i,\qquad
\sigma_R=\sqrt{\frac1K\sum_i(R_i-\bar R)^2},
\qquad
\widehat A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.15)}
```

An implementation that uses $`K-1`$ in the variance denominator obtains different coefficients. The convention must be stated.

For the terminal-reward variant, the same $`\widehat A_i`$ is assigned to every generated token in response $`i`$. DeepSeekMath also describes a process-reward variant. Therefore, the assertion that GRPO always uses a constant advantage throughout a response is specific to the terminal-reward setting considered here.

Freeze the sampling snapshot $`\pi_{\mathrm{old}}`$ and define

```math
\rho_{i,t}(\theta)=
\frac{\pi_\theta(a_{i,t}\mid s_{i,t})}
     {\pi_{\mathrm{old}}(a_{i,t}\mid s_{i,t})},
\quad
\ell_\epsilon(\rho,A)=
\min\{\rho A,\mathrm{clip}(\rho,1-\epsilon,1+\epsilon)A\}.
\qquad\text{(15.16)}
```

A form of the original GRPO surrogate is

```math
J_{\mathrm{GRPO}}
=\mathbb E_{x,\,y_{1:K}\sim\pi_{\mathrm{old}}}
\left[
\frac1K\sum_i\frac1{T_i}\sum_{t=1}^{T_i}
\left\{\ell_\epsilon(\rho_{i,t},\mathrm{sg}(\widehat A_i))
-\beta\widehat k_{i,t}\right\}\right].
\qquad\text{(15.17)}
```

Four distinct decisions appear in this expression: a group-relative coefficient, a token-level ratio, an average within each response, and regularization toward a reference policy. Chapter 16 will vary these decisions one at a time.

<a id="chapter-15--1551-what-does-standardization-change"></a>

### 15.5.1 What does standardization change?

For $`(1,1,0,0)`$, the group mean and population standard deviation are both $`0.5`$. Ignoring the numerical stabilizer, the standardized coefficients are $`(1,1,-1,-1)`$. If we temporarily omit clipping, KL, and $`1/T_i`$, their sample logit gradient is $`(1/4,1/4,-1/2)`$, twice the centered estimate.

For a binary-reward group with success fraction $`\hat p\in(0,1)`$,

```math
\sigma_R=\sqrt{\hat p(1-\hat p)},\qquad
\widehat A_{\mathrm{success}}=\sqrt{\frac{1-\hat p}{\hat p}},
\quad
\widehat A_{\mathrm{failure}}=-\sqrt{\frac{\hat p}{1-\hat p}}.
\qquad\text{(15.18)}
```

A successful response receives a larger positive coefficient in a group with fewer successes. This may be useful for learning from difficult prompts, but it changes the weighting of prompts and samples. It does not by itself establish lower variance or a closer approximation to the original expected-reward gradient.

A large coefficient for a rare successful response also does not imply a large expected contribution from its prompt. When success is rare, most groups may contain no success at all. Both the coefficient and the probability of observing the corresponding group matter.

**Can standardization change the direction even for one prompt?** Keep the three-response probabilities $`p=(1/2,1/4,1/4)`$, and use the route-preference rewards $`R=(2,1,0)`$ from Chapter 12. Independently draw $`K=2`$ responses. Evaluate at the sampling policy, omit length averaging, clipping, and KL, and take the zero-stabilizer limit, defining equal-reward groups to have zero coefficients.

For two distinct responses, the standardized coefficients are $`+1,-1`$, regardless of the reward gap. Their averaged logit gradient is therefore $`(e_{\mathrm{higher}}-e_{\mathrm{lower}})/2`$. Combining the two orders of each pair gives:

| Unordered sampled pair | Probability, including both orders | Standardized sample gradient |
|---|---:|---|
| $`A,B`$ | $`1/4`$ | $`(1/2,-1/2,0)`$ |
| $`A,C`$ | $`1/4`$ | $`(1/2,0,-1/2)`$ |
| $`B,C`$ | $`1/8`$ | $`(0,1/2,-1/2)`$ |
| Two identical responses | $`3/8`$ | $`(0,0,0)`$ |

Thus

```math
\mathbb E[\widehat g_{\mathrm{standardized}}]
=(1/4,-1/16,-3/16),\qquad
\nabla_zJ=(3/8,-1/16,-5/16).
```

The second vector follows from $`J=5/4`$ and $`\partial J/\partial z_j=p_j(R_j-J)`$. The vectors are not parallel, so a common learning-rate adjustment cannot make them equal. For $`K=2`$, standardization removes the distinction between reward gaps of one and two. This is a concrete finite-group effect; the earlier RLOO unbiasedness proof does not extend through the random standard-deviation divisor.

<a id="chapter-15--1552-the-sampled-kl-term-and-its-conditions"></a>

### 15.5.2 The sampled KL term and its conditions

DeepSeekMath uses the following nonnegative sample expression:

```math
\widehat k_{i,t}=u_{i,t}-\log u_{i,t}-1,
\qquad
u_{i,t}=\frac{\pi_{\mathrm{ref}}(a_{i,t}\mid s_{i,t})}
              {\pi_\theta(a_{i,t}\mid s_{i,t})}.
\qquad\text{(15.19)}
```

The inequality $`u-1\ge\log u`$ establishes nonnegativity. At a fixed state, suppose that the current and reference policies have the same finite support and are strictly positive there. If $`a\sim\pi_\theta(\cdot\mid s)`$, then

```math
\mathbb E_{a\sim\pi_\theta}[u-\log u-1]
=D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s)\|\pi_{\mathrm{ref}}(\cdot\mid s)).
\qquad\text{(15.20)}
```

Indeed, $`\mathbb E_{\pi_\theta}u=\sum_a\pi_{\mathrm{ref}}(a\mid s)=1`$. The common-support condition matters: if the reference puts probability outside the current policy's support, this equality for $`\mathbb E u`$ fails.

GRPO generally reuses samples from $`\pi_{\mathrm{old}}`$. After the policy changes, the sampling condition in (15.20) no longer holds exactly. In addition, an unbiased numerical estimate of KL and an unbiased gradient of KL are separate questions. Differentiating a frozen sample does not include the derivative of the sampling distribution.

---

**Further discussion: Why does direct differentiation give a different KL gradient?**

At a fixed state, write $`p_\theta(a)=\pi_\theta(a\mid s)`$ and $`q(a)=\pi_{\mathrm{ref}}(a\mid s)`$, with common finite, strictly positive support. For an already sampled action,

```math
\nabla_\theta(u-\log u-1)
=(1-u)\nabla_\theta\log p_\theta(a).
```

Even if that action was sampled from the current $`p_\theta`$, the expectation of this direct derivative is

```math
\begin{aligned}
\mathbb E_{p_\theta}[\nabla_\theta\widehat k]
&=\mathbb E_{p_\theta}[\nabla_\theta\log p_\theta]
-\mathbb E_q[\nabla_\theta\log p_\theta]\\
&=-\mathbb E_q[\nabla_\theta\log p_\theta]
=\nabla_\theta D_{\mathrm{KL}}(q\|p_\theta).
\end{aligned}
```

This generally differs from $`\nabla_\theta D_{\mathrm{KL}}(p_\theta\Vert q)`$. The total derivative of the expectation in (15.20) also includes a score term:

```math
\nabla_\theta\mathbb E_{p_\theta}[\widehat k]
=\mathbb E_{p_\theta}\left[
\nabla_\theta\widehat k+
\widehat k\nabla_\theta\log p_\theta\right].
```

These identities are derived here to distinguish the estimated value from the implemented gradient. They do not assert that the original GRPO surrogate is an exact gradient of the current-policy forward KL. With old-policy samples, even the reverse-KL identity for the direct derivative must be reexamined using the actual sample distribution.

---

For a small vocabulary, an educational implementation can calculate the conditional KL exactly. A reproduction of a paper must instead check its actual sample expression, weights, and stopped gradients. Exact conditional KL at old prefixes also does not automatically correct the distribution of prefixes.

DeepSeek-V3.2 addresses this concrete implementation issue by multiplying the sampled KL expression by the current-to-behavior token ratio before differentiating it [11]. The ratio must participate in this differentiation. To see why, keep the prefix $`s`$ fixed and write $`p_\theta=\pi_\theta(\cdot\mid s)`$ and $`q=\pi_{\mathrm{ref}}(\cdot\mid s)`$. Let $`\mu`$ be the frozen behavior distribution, with the same strictly positive finite support as both. Define $`w=p_\theta/\mu`$. Then

```math
\begin{aligned}
\mathbb E_{a\sim\mu}[w\widehat k]
&=D_{\mathrm{KL}}(p_\theta\|q),\\
\nabla_\theta(w\widehat k)
&=w\log\frac{p_\theta(a)}{q(a)}
\nabla_\theta\log p_\theta(a).
\end{aligned}
```

The second line follows by writing $`w\widehat k=[q+p_\theta\log(p_\theta/q)-p_\theta]/\mu`$ before differentiating. Averaging that derivative under the frozen $`\mu`$ gives the forward-KL gradient. Replacing $`w`$ by $`\mathrm{sg}(w)`$ preserves the forward value but loses this result: it leaves the direct derivative analyzed above, reweighted to $`p_\theta`$.

For example, take $`p_\theta=(0.8,0.2)`$, $`q=(0.5,0.5)`$, and $`\mu=(0.6,0.4)`$, and parameterize $`p_\theta(1)=\sigma(z)`$. The correct forward-KL derivative is $`0.8(0.2)\log4\approx0.2218`$; stopping the ratio gradient instead gives $`0.8-0.5=0.3`$. A numerical KL value alone cannot distinguish these updates.

This correction concerns the conditional action distribution at a fixed recorded prefix. It does not by itself correct how that prefix was sampled. Chapter 19 develops the distinction.

Finally, $`\pi_{\mathrm{old}}`$ and $`\pi_{\mathrm{ref}}`$ have different roles. The former identifies the sampling snapshot. The latter specifies the policy toward which regularization is applied. Chapters 12 and 19 discuss these objectives and distribution corrections in greater detail.

<a id="chapter-15--algorithm-152-a-basic-terminal-reward-grpo-loop"></a>

### Algorithm 15.2. A basic terminal-reward GRPO loop

~~~text
Input: policy πθ, reference policy πref, prompt distribution D, group size K

Repeat:
    Freeze πold ← πθ.
    For each sampled prompt, independently generate K responses from πold.
    Store the old log probability of every generated token.
    Evaluate each Ri; compute the group mean, standard deviation, and Ai.
    Freeze Ai, old log probabilities, sampled tokens, and masks.

    For the specified number of updates on this batch:
        Calculate current token log probabilities.
        Calculate ρ = exp(current_logp - old_logp).
        Form the minimum-based clipping term, retaining the sign of Ai.
        Add the explicitly chosen KL term.
        Sum over generated tokens, divide each response by its Ti,
        and then average over responses.
        Maximize (15.17).

    Discard the old data or handle it using an explicit off-policy scheme.
~~~

Prompt tokens and padding are not generated actions. An actually generated STOP/EOS token is an action and contributes to $`T_i`$. A response cut off by the generation budget contains no sampled EOS to add. The reward assigned to that truncated response is part of the objective.

<a id="chapter-15--156-equal-reward-groups-and-exploration"></a>

## 15.6 Equal-reward groups and exploration

If every response in a group receives the same reward, then every centered reward is zero. The stabilizer $`\varepsilon_{\mathrm{num}}`$ prevents division by zero; it cannot produce a task-learning signal. KL or entropy terms may still have nonzero gradients. The precise conclusion is that the group-relative task-reward term vanishes.

For a prompt whose independent responses succeed with probability $`p`$, a binary-reward group contains both successes and failures with probability

```math
P_{\mathrm{informative}}
=1-p^K-(1-p)^K.
\qquad\text{(15.21)}
```

For $`p=0.1`$ and $`K=4`$, this probability is $`0.3438`$. Increasing $`K`$ to $`8`$ raises it to approximately $`0.5695`$, while doubling the number of generated responses. If $`p=0`$, no finite group size can produce a success. Improving the initial policy, the curriculum, the sampling distribution, or the feedback may then be necessary.

An all-success group can still contain meaningful differences in length or tool cost. These differences disappear only if the chosen reward maps them to the same value. Introducing a new reward component should correspond to a stated task requirement.

<a id="chapter-15--157-optional-comparison-batch-level-normalization"></a>

## 15.7 Optional comparison: Batch-level normalization

---

**Optional: REINFORCE++ as an example of choosing the normalization domain**

A basic REINFORCE++ version [4] constructs returns and standardizes over valid tokens in a global batch:

```math
\widetilde G_{i,t}=R_i-\beta\sum_{u=t}^{T_i}
\log\frac{\pi_{\mathrm{old}}(a_{i,u}\mid s_{i,u})}
              {\pi_{\mathrm{ref}}(a_{i,u}\mid s_{i,u})},
\quad
\widehat A_{i,t}=
\frac{\widetilde G_{i,t}-m_{\mathrm{batch}}}
     {s_{\mathrm{batch}}+\varepsilon_{\mathrm{num}}}.
\qquad\text{(15.22)}
```

It uses a PPO-style clipped surrogate without a critic. The baseline variant additionally centers rewards within prompts. Batch statistics couple prompts, and token statistics give longer responses more entries; neither guarantees an unbiased estimate. The general lesson is to specify the normalization population and sampling budget. The named variant is research reading, with no representative-model adoption established by the sources used here.

---

<a id="chapter-15--158-questions-and-answers"></a>

## 15.8 Questions and answers

**Question 1. Without a critic, are we still estimating an advantage?**

The update still uses a return relative to a baseline. RLOO estimates a prompt-level expected response reward through other samples; it does not estimate $`V^\pi(s_t)`$ separately at every intermediate prefix. A standardized GRPO coefficient should likewise not be identified with the true token advantage without additional assumptions.

**Question 2. Does removing the critic always reduce total computation?**

It removes the value model's training and inference cost, but may require several generations per prompt. Total cost also depends on response length, group size, generation speed, reward-evaluation speed, and the iterations required to reach a target performance.

**Question 3. If the coefficients sum to zero, why is the gradient nonzero?**

They multiply different score gradients. The identity $`\sum_iA_i=0`$ does not imply $`\sum_iA_i\nabla\log\pi(y_i\mid x)=0`$. Equation (15.14) is a direct example.

**Question 4. Does starting RL from a base model make pretraining unimportant?**

The initial policy determines which useful responses are accessible within a sampling budget. DeepSeek-R1-Zero's absence of a preceding SFT stage refers to RL starting from an already pretrained base model [3]. Chapter 20 places this choice within the complete training process.

<a id="chapter-15--159-exercises-and-solutions"></a>

## 15.9 Exercises and solutions

<a id="chapter-15--exercise-151-a-random-baseline"></a>

### Exercise 15.1. A random baseline

One implementation uses the current response's own reward as its baseline, $`b_i=R_i`$. Another uses the reward of an independently generated second response to the same prompt. Which satisfies the condition behind (15.6)?

**Solution.** The first update is identically zero and generally differs from the true gradient. Its baseline depends on the current sampled response. The second baseline is conditionally independent of the current response, so its cross term has zero expectation. Whether it reduces variance requires a separate calculation.

<a id="chapter-15--exercise-152-finite-group-scaling"></a>

### Exercise 15.2. Finite-group scaling

Let $`K=2`$ and the rewards be $`1`$ and $`0`$. Calculate the RLOO, centered, and standardized coefficients, ignoring the numerical stabilizer.

**Solution.** They are $`(1,-1)`$, $`(1/2,-1/2)`$, and $`(1,-1)`$, respectively. The population standard deviation is $`1/2`$. This numerical coincidence does not establish general equivalence between RLOO and GRPO, which also differ through length averaging and clipping.

<a id="chapter-15--exercise-153-the-probability-of-an-informative-group"></a>

### Exercise 15.3. The probability of an informative group

A prompt has success probability $`0.5`$. Calculate the probability that a binary-reward group has nonzero variance for $`K=2`$ and $`K=4`$.

**Solution.** The probabilities are $`1-2(1/2)^2=0.5`$ and $`1-2(1/2)^4=0.875`$. The increased probability must be considered alongside generation cost.

<a id="chapter-15--exercise-154-averaging-token-log-probabilities"></a>

### Exercise 15.4. Averaging token log probabilities

An implementation replaces $`\log\pi_\theta(y\mid x)`$ in (15.7) by $`T^{-1}\sum_t\log\pi_\theta(a_t\mid s_t)`$. Is this merely a numerical rescaling?

**Solution.** It is a common constant rescaling when all sampled lengths are identical. With variable lengths, different responses receive different weights, which can change their relative contributions and the update direction. Chapter 16 examines this distinction.

<a id="chapter-15--exercise-155-a-reward-that-depends-on-the-parameter"></a>

### Exercise 15.5. A reward that depends on the parameter

Let $`R_\theta(y)=R_0(y)-\beta\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]`$. Can (15.3) be used unchanged?

**Solution.** First take the total derivative:

```math
\nabla\mathbb E_{\pi_\theta}R_\theta
=\mathbb E_{\pi_\theta}
[R_\theta\nabla\log\pi_\theta+\nabla R_\theta].
```

The second term is $`-\beta\mathbb E_{\pi_\theta}[\nabla\log\pi_\theta]=0`$. Thus the score term remains correct under on-policy sampling and the stated support and differentiability conditions. This cancellation does not hold for an arbitrary parameter-dependent reward. Old-policy samples and alternative KL expressions require their own analysis.

<a id="chapter-15--references"></a>

## References

1. Ahmadian et al. *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs*. ACL 2024, Sections 2.2–2.3. The LLM application of response-level REINFORCE and RLOO. [Published paper](https://aclanthology.org/2024.acl-long.662/).
2. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. arXiv:2402.03300v3, 27 April 2024, Section 4.1, especially Equations (3)–(4). Source of GRPO and its outcome- and process-reward variants. [Versioned paper](https://arxiv.org/html/2402.03300v3).
3. DeepSeek-AI et al. *DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning*. Nature, 2025. “DeepSeek-R1” and Methods “GRPO” describe R1-Zero and the multistage training procedure. [Published paper](https://www.nature.com/articles/s41586-025-09422-z).
4. Hu, Liu, and Wei. *REINFORCE++: An Efficient RLHF Algorithm with Robustness to Both Prompt and Reward Models*. arXiv:2501.03262v2, 3 April 2025, Section 3 and Appendix A. The basic and baseline variants are distinguished here; the title and content differ from v1. [Versioned paper](https://arxiv.org/html/2501.03262v2).
5. Li et al. *ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models*. arXiv:2310.10505v4, 16 May 2024, Section 4.2. Source of the greedy-response baseline. [Versioned paper](https://arxiv.org/html/2310.10505v4).
6. Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. Machine Learning **8**, 229–256, 1992. Original REINFORCE algorithms. [Publisher and DOI](https://doi.org/10.1007/BF00992696).
7. Kool, W., van Hoof, H., and Welling, M. *Buy 4 REINFORCE Samples, Get a Baseline for Free!*. ICLR 2019 Workshop on Deep Reinforcement Learning Meets Structured Prediction, May 2019. Earlier multi-sample baseline work, distinguished from the 2024 LLM application. [Author's publication page](https://wouterkool.github.io/publication/buy-4-samples-free-baseline/).
8. Greensmith, E., Bartlett, P. L., and Baxter, J. *Variance Reduction Techniques for Gradient Estimates in Reinforcement Learning*. Journal of Machine Learning Research **5**, 1471–1530, 2004. Foundational analysis of baselines and variance reduction. [Journal paper](https://jmlr.org/papers/volume5/greensmith04a/greensmith04a.pdf).

9. Qwen Team. *Qwen2.5 Technical Report*. arXiv:2412.15115v1, 2024, Sections 4.1–4.3. Explicit SFT, offline DPO and online GRPO pipeline. [Official technical report](https://arxiv.org/html/2412.15115v1).
10. Qwen Team. *Qwen3 Technical Report*. arXiv:2505.09388v1, 2025, Section 4.2. The initial reasoning stage explicitly uses GRPO. [Official technical report](https://arxiv.org/html/2505.09388v1).
11. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.1. Group centering and the importance-corrected KL estimator are separately specified. [Official technical report](https://arxiv.org/html/2512.02556v1).
12. Cohere. *Command A: An Enterprise-Ready Large Language Model*. arXiv:2504.00698, 2025, Section 3.2.2.2. Reports offline and online on-policy CoPG and its on-policy equivalence to RLOO. [Official technical report](https://arxiv.org/pdf/2504.00698).

The finite-response calculations, four-cell examples, exercises, and explicit KL differentiation in this chapter are pedagogical derivations. They do not reproduce large-model performance experiments. Source identities and the cited versions were checked on 14 December 2026 (Australia/Sydney).

---

[Previous: Direct Preference Optimization](#chapter-14) · [Contents](#contents) · [Next: Objectives and Stability for Long Responses](#chapter-16)

---

<a id="chapter-16"></a>

<a id="chapter-16--chapter-16-objectives-and-stability-for-long-responses"></a>

# Chapter 16. Objectives and Stability for Long Responses

> Chapters 13 and 15 introduced clipped policy updates and group-relative coefficients. This chapter examines how response length, normalization, importance ratios, and clipping affect those updates. The goal is to understand three practical decisions: how to weight responses, which generated data to retain, and how to limit updates when the current policy differs from the sampling policy. We use documented training recipes to make these decisions concrete.

<a id="chapter-16--161-motivating-question-why-study-a-denominator"></a>

## 16.1 Motivating question: Why study a denominator?

Suppose that a GRPO implementation is running and its training reward is increasing. At the same time, responses become longer, especially unsuccessful responses. Several explanations are possible: the task may require more computation, the initial policy may be changing its behavior, the reward may favor length, or the optimization weights may favor particular tokens. A length curve alone does not distinguish these explanations.

Recall that the GRPO objective in Chapter 15 averages token terms within each response before averaging across responses. This gives a smaller coefficient to each token in a longer response. Group standardization, clipping thresholds, and sample filtering introduce additional choices about prompt weighting, update magnitude, and the sampled data.

We first analyze weighting, then sampling and length control, then update geometry. The examples have different roles. GRPO is used across the DeepSeek and Qwen families; later Qwen3 models use GSPO, MiniMax models use CISPO, and the SAPO paper explicitly reports Qwen3-VL training [3–8]. These are documented recipes, with no implication that one formula is universal.

DAPO provides an influential set of engineering choices: MiniMax-M1 explicitly incorporates its dynamic sampling and length penalty [2, 4]. We study those mechanisms without identifying the whole MiniMax recipe as DAPO. Dr. GRPO contributes a useful analysis of normalization bias [1]; its name is not an additional required model family. The mathematical questions remain the same when a vendor combines or modifies the components.

Unless stated otherwise, advantages have already been calculated and their gradients are stopped. Data are sampled from a frozen $`\pi_{\mathrm{old}}`$. To keep the derivations focused, the main formulas omit reference-policy KL. Any added KL term requires its own coefficient, sampling convention, and aggregation rule.

<a id="chapter-16--162-three-averages-and-their-sample-weights"></a>

## 16.2 Three averages and their sample weights

For $`K`$ responses to one prompt, let $`T_i`$ be the number of valid generated tokens in response $`i`$, and let $`\ell_{i,t}(\theta)`$ be its token contribution. Consider three averages:

```math
J_{\mathrm{response}}=
\frac1K\sum_{i=1}^{K}\frac1{T_i}\sum_t\ell_{i,t},
\qquad\text{(16.1)}
```

```math
J_{\mathrm{constant}}=
\frac1{KC}\sum_{i=1}^{K}\sum_t\ell_{i,t},
\quad C>0\text{ fixed in advance},
\qquad\text{(16.2)}
```

```math
J_{\mathrm{token}}=
\frac1{\sum_iT_i}\sum_{i=1}^{K}\sum_t\ell_{i,t}.
\qquad\text{(16.3)}
```

In (16.1), every response has equal total averaging weight, and each token receives weight $`1/(KT_i)`$. In (16.2), every token receives the same fixed weight. In (16.3), all valid tokens in the current group also receive equal weights, but the denominator depends on the realized response lengths.

For one fixed batch, the gradients of (16.2) and (16.3) have the same direction and differ by the scalar $`KC/\sum_iT_i`$. Across random batches, that scalar is data dependent and cannot be treated as a fixed learning-rate change. Equation (16.1) changes relative response weights even within a single batch.

Equal token weights refer to the external multipliers. Token log-probability gradients can have different directions and norms, so equal weights do not imply equal parameter changes.

<a id="chapter-16--1621-a-length-example-in-the-four-cell-grid"></a>

### 16.2.1 A length example in the four-cell grid

For this example, expand the response space beyond the three basic candidates. Commands that cross a boundary leave the position unchanged, and STOP counts toward length.

| Response | Outcome | $`T_i`$ | Assigned coefficient $`A_i`$ |
|---|---|---:|---:|
| **R D STOP** | Reaches the goal | $`3`$ | $`+1`$ |
| **R U D D STOP** | Reaches the goal | $`5`$ | $`+1`$ |
| **R STOP** | Misses the goal | $`2`$ | $`-1`$ |
| **R U U STOP** | Misses the goal | $`4`$ | $`-1`$ |

At $`\theta=\theta_{\mathrm{old}}`$, before clipping becomes active,

```math
\nabla\rho_{i,t}
=\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
```

The coefficient multiplying each token's score gradient is therefore as follows.

| Response | Response average | Constant average, $`C=5`$ | Current-group token average |
|---|---:|---:|---:|
| Success, length $`3`$ | $`+1/12`$ | $`+1/20`$ | $`+1/14`$ |
| Success, length $`5`$ | $`+1/20`$ | $`+1/20`$ | $`+1/14`$ |
| Failure, length $`2`$ | $`-1/8`$ | $`-1/20`$ | $`-1/14`$ |
| Failure, length $`4`$ | $`-1/16`$ | $`-1/20`$ | $`-1/14`$ |

Under response averaging, each token in the longer failed response has half the negative coefficient of a token in the shorter failed response. The longer successful response also has a smaller positive coefficient per token.

The table identifies a mechanism by which length can affect learning. It does not determine the eventual length trajectory. Shared parameters, reward design, and sampling also affect that trajectory.

<a id="chapter-16--1622-the-averaging-domain-must-be-specified"></a>

### 16.2.2 The averaging domain must be specified

Suppose a large batch is divided into microbatches of unequal token counts. Averaging within each microbatch and then averaging their gradients is generally different from a single token average over the large batch.

For example, let two microbatches contain $`10`$ and $`90`$ valid tokens. Giving their local averages equal weight makes a token in the first microbatch count nine times as much as one in the second. Reproducing a global token average requires accumulating unnormalized numerators and using the global valid-token count, or using mathematically equivalent weights.

The DAPO objective introduced in Section 16.4 uses the token average in (16.3), with denominator $`\sum_iT_i`$ within a single prompt group. A framework may instead use all tokens in a training batch. When groups have different total lengths, these conventions differ. The comparisons below use the single-group form. Chapter 19 considers distributed aggregation.

<a id="chapter-16--1623-how-can-a-random-denominator-change-the-mean-direction"></a>

### 16.2.3 How can a random denominator change the mean direction?

Consider two kinds of batches, each occurring with probability $`1/2`$ and containing $`K=2`$ responses. Batch A has two valid tokens, each with gradient $`(1,0)`$. Batch B has six valid tokens, each with gradient $`(0,1)`$. We specify the token gradients directly to isolate aggregation from reward and clipping.

For a fixed $`C=3`$, the constant-average gradients are $`(1/3,0)`$ and $`(0,1)`$, so

```math
\mathbb E[g_{\mathrm{constant}}]=(1/6,1/2).
```

Token averaging instead gives $`(1,0)`$ and $`(0,1)`$, and hence

```math
\mathbb E[g_{\mathrm{token}}]=(1/2,1/2).
```

The two expected vectors are not parallel. Although each realized batch has the same direction under the two rules, the random denominator changes the relative contribution of different batches. Statements about unbiasedness require an expectation over the entire sampling process.

<a id="chapter-16--163-separating-reward-centering-from-normalization"></a>

## 16.3 Separating reward centering from normalization

Centering rewards and scaling them by their sample standard deviation are separate decisions. DeepSeek-V3.2 documents centered rewards without the group standard-deviation divisor, while retaining a response-average objective [8]. The Dr. GRPO analysis removes both that divisor and response-specific length averaging [1]. To isolate the two choices, consider the following constant-scale surrogate:

```math
\widehat A_i^{\mathrm{center}}=R_i-\bar R,\qquad
J_{\mathrm{center}}=
\mathbb E\left[
\frac1{KC}\sum_i\sum_t
\ell_\epsilon(\rho_{i,t},\widehat A_i^{\mathrm{center}})
\right].
\qquad\text{(16.4)}
```

Here $`\ell_\epsilon`$ is the minimum-based clipping function from Chapter 15. A fixed generation budget is one possible choice of $`C`$. If that budget changes during a curriculum, its effect on the update scale should be recorded.

Removing the standard deviation gives equal scales to equal reward differences across prompts. For rewards $`(1,1,0,0)`$, the centered coefficients are $`(0.5,0.5,-0.5,-0.5)`$, while standardized coefficients are $`(1,1,-1,-1)`$. The preceding length example held coefficients fixed at $`\pm1`$ to isolate aggregation. Substituting centered coefficients into its constant-average column therefore introduces another factor of $`0.5`$.

<a id="chapter-16--what-does-unbiased-require"></a>

### What does “unbiased” require?

Removing two normalizations makes the weighting easier to inspect. It does not remove finite-group effects or make an old-policy clipped update exact. Under independent on-policy sampling, fixed reward, group size $`K>1`$ and fixed $`C`$, equation (15.12) implies that the unclipped gradient of (16.4) is proportional to the expected-return gradient, with factor $`(K-1)/(KC)`$.

---

**Derivation of the remaining finite-group factor**

Let

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)].
```

Assume a fixed reward, fixed $`K>1`$ and $`C`$, independent on-policy sampling within each prompt, and evaluation at $`\theta=\theta_{\mathrm{old}}`$, where clipping is inactive. The sample gradient of (16.4) then satisfies

```math
\begin{aligned}
\mathbb E[\widehat g_{\mathrm{center}}]
&=\frac1C\mathbb E\left[
\frac1K\sum_i(R_i-\bar R)
\nabla_\theta\log\pi_\theta(y_i\mid x)\right]\\
&=\frac{K-1}{KC}\nabla_\theta J.
\end{aligned}
```

Using the RLOO baseline or multiplying by $`K/(K-1)`$ removes the group-mean factor. The result is numerically unbiased for $`\nabla(J/C)`$. To estimate $`\nabla J`$ itself without this constant rescaling, one must also multiply by $`C`$ or remove it from the averaging denominator.

Fixed common factors can be absorbed into the learning rate. Nevertheless, a direction proportional to a gradient and a numerically unbiased estimate of that gradient are distinct statements.

Clipping, old-prefix distributions, additional reward normalization, and support changes can introduce further discrepancies. Removing two normalization factors does not establish that every update in every implementation is unbiased. The value of the simplified objective is that its weighting is easier to inspect.

---

<a id="chapter-16--164-sampling-useful-groups-and-controlling-length-the-dapo-recipe"></a>

## 16.4 Sampling useful groups and controlling length: The DAPO recipe

DAPO retains group-standardized coefficients, uses token aggregation, separates lower and upper clipping ranges, and introduces dynamic sampling and overlength handling [2]. Define

```math
\ell_{l,h}(\rho,A)=
\min\{\rho A,\mathrm{clip}(\rho,1-\epsilon_l,1+\epsilon_h)A\}.
\qquad\text{(16.5)}
```

For retained groups, a useful expression for the main surrogate is

```math
J_{\mathrm{DAPO}}=
\mathbb E\left[
\frac1{\sum_iT_i}\sum_i\sum_t
\ell_{l,h}(\rho_{i,t},\widehat A_i)
\;\middle|\;0\lt\sum_i c_i\lt K\right],
\qquad\text{(16.6)}
```

where $`c_i\in\lbrace 0,1\rbrace`$ denotes final-answer correctness and $`\widehat A_i`$ is standardized from the actual training reward. Sampling and the retention decision use the frozen old policy. During an update, the retained responses, masks, lengths, and advantages are fixed; the derivative acts on the surrogate integrand. Replacing the sampling policy by the changing $`\pi_\theta`$ inside this conditional expectation would define a different objective, with additional derivatives of the sampling and retention probabilities.

The original paper uses $`+1`$ for correctness and $`-1`$ for incorrectness. For those two rewards alone, changing to $`1/0`$ leaves standardized coefficients unchanged when the numerical stabilizer is ignored. Adding a length penalty breaks this simple equivalence unless all reward components are transformed consistently. The stabilizer can also prevent exact scale invariance.

<a id="chapter-16--1641-clip-higher"></a>

### 16.4.1 Clip-Higher

For $`A>0`$, a sample term becomes flat when $`\rho>1+\epsilon_h`$. For $`A\lt0`$, it becomes flat when $`\rho\lt1-\epsilon_l`$. Increasing $`\epsilon_h`$ allows a positive-advantage term to continue contributing after a larger probability increase.

Suppose a sampled token has old probability $`0.01`$ and positive advantage $`1`$. With $`\epsilon_h=0.2`$, its own term stops directly encouraging an increase after the new probability exceeds $`0.012`$. With $`\epsilon_h=0.4`$, the corresponding value is $`0.014`$.

These are statements about that term's local derivative. Other samples update shared parameters and can still move the token probability beyond those values. Clipping does not impose a hard probability bound or an exact KL constraint.

<a id="chapter-16--1642-dynamic-sampling-and-its-distribution"></a>

### 16.4.2 Dynamic sampling and its distribution

Dynamic sampling discards groups that are all correct or all incorrect and continues sampling until enough informative groups have been collected. If independent responses to prompt $`x`$ succeed with probability $`p(x)`$, the retention probability is

```math
h(x)=1-p(x)^K-(1-p(x))^K.
\qquad\text{(16.7)}
```

The retained prompt marginal is proportional to $`\mathcal D(x)h(x)`$. Retention increases the fraction of nonzero task signals in the update batch, but the discarded generations have already incurred a cost.

A changed input marginal does not by itself prove that the expected gradient direction changes. If every discarded group has exactly zero task gradient and the same aggregation rule is used before and after filtering, conditioning on retention produces only a common scalar factor.

To verify this, let $`E`$ denote retention of a complete sampled group and let $`g`$ be its unfiltered gradient. If $`g=0`$ on $`E^c`$ and $`P(E)>0`$, then

```math
\mathbb E[g]=P(E)\mathbb E[g\mid E],
\qquad
\mathbb E[g\mid E]=\frac{\mathbb E[g]}{P(E)}.
```

The probability here includes both prompt sampling and response generation. Resampling separately for each prompt until it passes instead introduces prompt-dependent factors $`1/h(x)`$.

The zero-gradient condition may fail after adding length rewards, KL, varying group sizes, new normalization, or other terms. Filtering should therefore be documented together with the entire objective.

A finite budget also needs a precise definition. Suppose we permit at most $`M`$ independent, identically distributed group proposals, with acceptance probability $`p_E=P(E)`$. A cap on proposal count alone preserves the conditional distribution of each retained group. It changes the number retained and gives an empty buffer with probability $`(1-p_E)^M`$. Averaging over the actual number of retained groups gives the following expected gradient supplied to the optimizer, counting a skipped empty-buffer iteration as zero:

```math
\bigl[1-(1-p_E)^M\bigr]\mathbb E[g\mid E].
```

This particular cap introduces a common factor in the expected gradient. A token or wall-clock budget can depend on response length, and a policy that changes during collection violates the fixed-proposal assumption. Those cases need a separate selection analysis. Reporting the retention rate, empty-buffer frequency, and cost of discarded samples makes the distinction observable.

<a id="chapter-16--1643-a-length-penalty-changes-the-reward"></a>

### 16.4.3 A length penalty changes the reward

Let $`L_{\max}`$ be a length limit and $`L_{\mathrm{buf}}`$ the width of a penalty buffer. The soft overlength penalty can be written

```math
R_{\mathrm{len}}(T)=
\begin{cases}
0,&T\le L_{\max}-L_{\mathrm{buf}},\\
\dfrac{L_{\max}-L_{\mathrm{buf}}-T}{L_{\mathrm{buf}}},
&L_{\max}-L_{\mathrm{buf}}\lt T\le L_{\max},\\
-1,&T>L_{\max}.
\end{cases}
\qquad\text{(16.8)}
```

For $`L_{\max}=10`$ and $`L_{\mathrm{buf}}=4`$, lengths $`6,8,10`$ receive penalties $`0,-0.5,-1`$. Adding this quantity to a correctness reward optimizes a joint objective involving correctness and length. It does not preserve an objective that rewards only correctness.

A response reaching the hard limit may not yet contain its final answer. Labeling it as an ordinary error, masking it entirely, and adding a soft length penalty have different effects. The DAPO paper studies overlength filtering and the soft penalty separately.

<a id="chapter-16--algorithm-161-an-educational-dapo-loop"></a>

### Algorithm 16.1. An educational DAPO loop

~~~text
Input: policy πθ, group size K, target B retained groups, generation budget

For each iteration:
    Freeze πold.
    Initialize an empty buffer of retained groups.
    Within the resampling budget:
        Sample prompts and generate K responses to each.
        Calculate correctness and length rewards.
        Retain complete groups containing both correct and incorrect
        answers, using the stated correctness rule.

    After B groups are available or the sampling budget is exhausted:
        Apply the stated action and overlength masks.
        Record retention rate, budget exhaustion, and all generated tokens,
        including tokens from discarded groups.
        If the buffer is empty or no valid action tokens remain:
            Skip the optimizer update.
        Otherwise:
            Calculate group-standardized coefficients and stop their gradients.
            Apply asymmetric clipping.
            Aggregate using actual valid-token counts in the declared domains;
            omit any empty domain before division. A partial buffer uses its
            actual counts, not the target B.
            Update πθ.
            Record lengths and clipping rates.
~~~

The finite resampling budget and the empty-buffer branch are explicit teaching additions. A skipped update must follow a stated rule for continuing, stopping, or changing task selection; the algorithm does not silently change the prompt distribution. A faithful implementation must also fix the treatment of overlength masks, reward scales, and batch-wide aggregation.

<a id="chapter-16--165-updating-at-response-level-gspo"></a>

## 16.5 Updating at response level: GSPO

Qwen documents GSPO in the later Qwen3 Instruct, Coder and Thinking models [6]. The initial Qwen3 report instead names GRPO; the release-specific distinction matters.

GRPO uses a separate ratio $`\rho_{i,t}`$ for every token. When those ratios vary substantially, tokens in the same response can receive different clipping decisions despite sharing one terminal reward. GSPO uses one length-normalized ratio for the whole response [3].

Two quantities must first be separated. The exact response importance ratio is

```math
w_i(\theta)=
\frac{\pi_\theta(y_i\mid x)}{\pi_{\mathrm{old}}(y_i\mid x)}
=\prod_{t=1}^{T_i}\rho_{i,t}(\theta).
\qquad\text{(16.9)}
```

GSPO uses its geometric mean:

```math
q_i(\theta)=w_i(\theta)^{1/T_i}
=\exp\left[\frac1{T_i}\sum_t\log\rho_{i,t}(\theta)\right].
\qquad\text{(16.10)}
```

Its surrogate is

```math
J_{\mathrm{GSPO}}=
\mathbb E\left[\frac1K\sum_i
\ell_\epsilon(q_i,\widehat A_i)\right].
\qquad\text{(16.11)}
```

The paper's basic formula uses symmetric clipping; experimental configurations can use asymmetric bounds. Since the ratio's scale has changed, token-ratio clipping hyperparameters do not transfer automatically.

<a id="chapter-16--1651-deriving-the-gradient"></a>

### 16.5.1 Deriving the gradient

Without clipping, the chain rule gives

```math
\nabla q_i=q_i\nabla\log q_i
=\frac{q_i}{T_i}\sum_t
\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
```

Hence

```math
\nabla J_{\mathrm{GSPO}}
=\mathbb E\left[
\frac1K\sum_i\frac{q_i\widehat A_i}{T_i}
\sum_t\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t})
\right].
\qquad\text{(16.12)}
```

All tokens in one response share $`q_i`$. Restoring clipping makes them share the same clipping decision, which still depends on the advantage sign. The factor $`1/T_i`$ remains. Thus GSPO does not automatically inherit the fixed length weighting of Dr. GRPO.

<a id="chapter-16--1652-three-token-ratios"></a>

### 16.5.2 Three token ratios

Use the response **R D STOP**, but now allow additional command sequences. We are not using the fixed three-candidate prefix probabilities of Chapter 11. Along the three sampled prefixes, let old selected-token probabilities be $`(0.4,0.6,0.5)`$ and new probabilities be $`(0.6,0.3,0.5)`$. Other available tokens receive the remaining probability at each prefix.

The ratios are then $`(1.5,0.5,1)`$. Let the advantage be $`+1`$ and use the illustrative clipping interval $`[0.8,1.2]`$.

GRPO's three local objective terms are $`1.2,0.5,1`$. The first term is flat in the direction of further probability increase; the other two retain local gradients. GSPO instead gives

```math
w=1.5\times0.5\times1=0.75,
\qquad q=0.75^{1/3}\approx0.90856.
\qquad\text{(16.13)}
```

This response ratio remains below the positive-advantage upper threshold. All three tokens retain gradients, each with coefficient $`q/3`$ before averaging across responses.

If all three token ratios equal $`1.3`$, then $`q=1.3`$. A positive advantage makes the entire response term flat. A negative advantage does not: $`1.3`$ lies outside the direction in which negative-advantage clipping stops an update. A ratio outside the interval does not invariably remove the sample.

<a id="chapter-16--1653-geometric-normalization-is-not-exact-importance-sampling"></a>

### 16.5.3 Geometric normalization is not exact importance sampling

Exact importance sampling gives

```math
\mathbb E_{y\sim\pi_\theta}f(y)
=\mathbb E_{y\sim\pi_{\mathrm{old}}}[w(y)f(y)]
\qquad\text{(16.14)}
```

when the behavior distribution covers the target support and the relevant expectations exist. Replacing $`w`$ by $`w^{1/T}`$ generally destroys this identity. GSPO's normalized ratio is a surrogate design for controlling numerical scale and update behavior.

A token ratio has a valid but narrower interpretation: at a fixed state, it corrects the conditional action distribution. Even a single sample can give an unbiased importance-sampling estimate, although its variance may be large. What a token ratio does not generally correct is the distribution of earlier prefixes. Conditional action correction, prefix-distribution correction, and a clipped surrogate are different mathematical objects.

The GSPO paper motivates its method partly through concerns about single-sample token ratios. The identities above delimit that interpretation; single-sample importance sampling is not intrinsically biased.

<a id="chapter-16--algorithm-162-the-core-gspo-update"></a>

### Algorithm 16.2. The core GSPO update

~~~text
Given grouped responses sampled from frozen πold:

    Compute each group-relative Ai and stop its gradient.
    For each response i:
        Δi = sum over valid generated tokens
             (current_logp - old_logp) / Ti
        qi = exp(Δi)
        Ji = min(qi × Ai, clip(qi, 1-εl, 1+εh) × Ai)

    Maximize the average of the response terms Ji.
~~~

GSPO-token uses stopped-gradient constructions to retain a response-level forward ratio while allowing token-specific coefficients. Equivalence to basic GSPO requires conditions such as equal advantages within each response. Token-specific or multi-turn feedback requires an explicit formula rather than an assumed equivalence.

<a id="chapter-16--166-retaining-useful-gradients-beyond-a-hard-clipping-boundary"></a>

## 16.6 Retaining useful gradients beyond a hard clipping boundary

<a id="chapter-16--1661-cispo-clip-a-weight-and-stop-its-gradient"></a>

### 16.6.1 CISPO: Clip a weight and stop its gradient

MiniMax-M1 introduces CISPO, and MiniMax’s later Forge V2 engineering account retains it for M4 expert RL [4, 7]. Its practical question is how to bound an off-policy weight while continuing to learn from the token. CISPO clips a token ratio and uses the clipped value as a stopped-gradient weight:

```math
\widehat\rho_{i,t}=
\mathrm{clip}(\rho_{i,t},1-\epsilon_l^{\mathrm{IS}},1+\epsilon_h^{\mathrm{IS}}),
```

```math
J_{\mathrm{CISPO}}=
\mathbb E\left[
\frac1{\sum_iT_i}\sum_i\sum_t
\mathrm{sg}(\widehat\rho_{i,t})\,
\mathrm{sg}(\widehat A_i)\,
\log\pi_\theta(a_{i,t}\mid s_{i,t})\right].
\qquad\text{(16.15)}
```

The coefficient of the score gradient is $`\widehat\rho_{i,t}\widehat A_i`$. If $`A=1`$, $`\rho=1.3`$, and the upper bound is $`1.2`$, a PPO-style term is already flat, while CISPO still gives a gradient coefficient of $`1.2`$. The occurrence of a clipping operation in both formulas does not make their derivatives equal.

The original experiments use no effective lower bound and tune the upper bound, together with dynamic sampling and length penalties. This recipe should be distinguished from the general two-sided expression above.

Weight clipping changes the estimate, and a token ratio does not fully correct prefix distributions. Stopping a gradient specifies an update rule; it does not remove all sources of bias.

<a id="chapter-16--1662-sapo-smooth-control-of-the-update"></a>

### 16.6.2 SAPO: Smooth control of the update

Here SAPO means Qwen's **Soft Adaptive Policy Optimization** [5], explicitly used to train the Qwen3-VL family. We study it as a representative smooth-gating design. The source does not establish that all later Qwen text models use it. Define

```math
f_\tau(\rho)=\frac4\tau\sigma(\tau(\rho-1)),
\qquad \sigma(z)=\frac1{1+e^{-z}},\quad\tau>0.
\qquad\text{(16.16)}
```

With response averaging, the objective is

```math
J_{\mathrm{SAPO}}=
\mathbb E\left[\frac1K\sum_i\frac1{T_i}\sum_t
f_{\tau_i}(\rho_{i,t})\,\mathrm{sg}(\widehat A_i)\right].
\qquad\text{(16.17)}
```

Positive and negative coefficients use $`\tau_{\mathrm{pos}}`$ and $`\tau_{\mathrm{neg}}`$, respectively. For $`v=\sigma(\tau(\rho-1))`$, direct differentiation yields

```math
f_\tau'(\rho)=4v(1-v),
\qquad
\nabla[f_\tau(\rho)A]
=4v(1-v)\rho A\nabla\log\pi_\theta(a\mid s).
\qquad\text{(16.18)}
```

At $`\rho=1`$, the gating factor $`4v(1-v)`$ equals $`1`$, so the local gradient agrees with the unclipped term. As $`\lvert\rho-1\rvert`$ grows, this gating factor decreases smoothly; increasing $`\tau`$ makes the decrease sharper.

The full gradient coefficient also contains $`\rho A`$. In particular, the gate alone does not specify the update's direction, and the full coefficient need not decrease monotonically throughout the domain.

For $`A=1`$, $`\rho=1.3`$, and $`\tau=4`$, we have $`v=\sigma(1.2)\approx0.7685`$ and

```math
4v(1-v)\rho\approx0.9251.
```

The coefficient remains nonzero beyond a hard clipping threshold and is not fixed at a clipped upper bound as in CISPO.

Equation (16.18) follows directly from the objective and retains the advantage factor, consistently with the corrected v2 source [5].

SAPO still uses group standardization and response-length averaging. Smoothness does not establish unbiasedness for the original expected reward. The paper's approximate connection to a sequence-level GSPO-like formulation additionally assumes ratios near $`1`$ and low within-response dispersion of log ratios. It should not be extended to arbitrary long responses.

**Representative recipe: Fitting a KL-regularized improvement step.**

Kimi k1.5's online mirror-descent variant and K2's inherited objective connect directly to Chapter 12's KL-regularized optimum [9, 10]. At each round, freeze the current policy $`\mu`$ as both sampling policy and local reference. Hold sampled responses and rewards fixed during optimization, then refresh the reference for the next round. This reference has a different role from a permanent SFT anchor.

For a fixed prompt, maximizing $`\mathbb E_\pi R-\beta D_{\mathrm{KL}}(\pi\Vert \mu)`$ over response distributions gives

```math
\beta\log\frac{\pi^*(y\mid x)}{\mu(y\mid x)}
=R(x,y)-\beta\log Z(x),\qquad
Z(x)=\mathbb E_{y\sim\mu}\exp(R(x,y)/\beta).
```

The practical update instead fits this relationship on $`K`$ sampled responses using the squared-error loss

```math
L(\theta)=\frac1K\sum_i
\left[\beta\log\frac{\pi_\theta(y_i\mid x)}{\mu(y_i\mid x)}
-(R_i-\bar R)\right]^2,
\qquad \bar R=\frac1K\sum_i R_i.
```

The ratio uses the probability of the entire response, including its reasoning tokens. Neither its denominator nor the centered rewards receive gradients. K1.5 discusses a sampled log-mean-exp estimate of $`\beta\log Z`$ and the practical substitution by $`\bar R`$; K2 explicitly uses the latter [9, 10]. Mean centering approximates the normalizer: $`\beta\log Z`$ approaches $`\mathbb E_\mu R`$ as $`\beta\to\infty`$ under suitable moment conditions. They generally differ at finite $`\beta`$. For two equally likely responses with rewards $`(1,0)`$ and $`\beta=1`$, $`\log Z\approx0.620`$, while the mean is $`0.5`$.

At $`\pi_\theta=\mu`$, the descent direction is proportional to $`\sum_i(R_i-\bar R)\nabla\log\pi_\theta(y_i\mid x)`$. Further steps depend on the regression residual and the squared log-ratio term. This local surrogate is distinct from PPO/GRPO clipping, and fitting approximate targets does not exactly solve the original KL problem. Reward error, finite-group centering and stale samples still matter. The method needs no learned value baseline, but supplies only response-level credit here. Kimi K3 explicitly follows K2.5's later optimization, so these equations should not be attributed unchanged to K3 [11].

<a id="chapter-16--167-reading-a-training-recipe-through-its-decisions"></a>

## 16.7 Reading a training recipe through its decisions

The decisions below are independent until a complete recipe fixes how they interact.

| Decision | What changes mathematically | Concrete examples in this chapter |
|---|---|---|
| Center or standardize rewards | Finite-group dependence and relative prompt scales | Original GRPO versus centered-reward objectives |
| Average by response, fixed budget, or token count | Relative token/response weights and sometimes the expected update direction | Equations (16.1)–(16.4) |
| Retain only informative groups | Conditional sampling, generation cost and possibly update weighting | DAPO; adopted dynamic-sampling component in MiniMax-M1 |
| Penalize excessive length | The reward being optimized | DAPO and MiniMax-M1 length-control recipes |
| Limit token or response updates | Which sampled contributions remain active | Token clipping versus Qwen GSPO |
| Clip a coefficient or soften a surrogate | The derivative, even when forward values look similar | MiniMax CISPO and Qwen SAPO |
| Fit a regularized improvement target | The residual between reward and a response log-ratio | Kimi k1.5 and K2's mirror-descent surrogate |

Original GRPO includes reference KL; DAPO and MiniMax-M1 CISPO omit it in their reported recipes [2, 4]. This does not prescribe KL-free training for every reasoning task. Reward reliability, behavior retention and the complete data mixture determine why a constraint is used. Likewise, DeepSeek-V3.2's centered rewards do not imply that it adopted the whole Dr. GRPO recipe [8].

For a new recipe, write down its reward, baseline, sampling distribution, ratio granularity, stopped-gradient quantities and averaging domain before interpreting a benchmark result. A different data curriculum, teacher or verifier can account for an improvement even when the optimizer is unchanged. Chapters 17–20 examine these other sources of progress.

<a id="chapter-16--168-questions-and-answers"></a>

## 16.8 Questions and answers

**Question 1. Which algorithm is mathematically best?**

The methods make different tradeoffs among bias, variance, sample reuse, generation cost, and behavioral constraints. An exact gradient can have high variance. A biased surrogate can be useful within a finite budget. A comparison requires a stated target and controlled experiments.

**Question 2. Does increasing response length demonstrate improved reasoning?**

The relevant evidence includes task correctness, equal-budget performance, unsuccessful-response length, redundant patterns, and generalization. Length is a behavioral statistic that can also change because of optimization weights.

**Question 3. Does a larger clipping fraction always mean worse training?**

A clipping fraction depends on granularity, advantage sign, and averaging. One clipped response represents several tokens and cannot be directly compared with one clipped token. Reward, gradient behavior, and generation cost must also be examined.

**Question 4. Should all proposed changes be combined?**

A combination may help, but it can also alter or counteract the original mechanism. Removing group standardization, changing to global token averaging, and introducing sequence ratios changes several weights simultaneously. Begin with a specified baseline and isolate changes through ablations.

<a id="chapter-16--169-exercises-and-solutions"></a>

## 16.9 Exercises and solutions

<a id="chapter-16--exercise-161-local-and-global-averaging"></a>

### Exercise 16.1. Local and global averaging

Two responses contain $`2`$ and $`6`$ tokens. Every token in the first has scalar gradient $`1`$, and every token in the second has gradient $`3`$. Calculate response averaging and global token averaging.

**Solution.** Response averaging gives $`(1+3)/2=2`$. Token averaging gives $`(2\times1+6\times3)/8=2.5`$. The averaging rules assign different weights.

<a id="chapter-16--exercise-162-the-direction-of-negative-advantage-clipping"></a>

### Exercise 16.2. The direction of negative-advantage clipping

Let $`A=-2`$ and the clipping interval be $`[0.8,1.2]`$. Evaluate the clipped objective for $`\rho=0.6`$ and $`\rho=1.4`$, and determine whether the local derivative vanishes.

**Solution.** For $`0.6`$, the objective is $`\min(-1.2,-1.6)=-1.6`$ and is locally flat. For $`1.4`$, it is $`\min(-2.8,-2.4)=-2.8`$ and has a nonzero derivative. Negative-advantage clipping stops the direct push only when probability has already been reduced sufficiently.

<a id="chapter-16--exercise-163-a-geometric-mean-and-an-exact-ratio"></a>

### Exercise 16.3. A geometric mean and an exact ratio

A response has $`T=100`$, and every token ratio is $`1.01`$. Calculate $`w`$ and $`q`$.

**Solution.** $`w=1.01^{100}\approx2.7048`$, whereas $`q=1.01`$. Their different scales illustrate why geometric normalization cannot replace the exact likelihood ratio in (16.14).

<a id="chapter-16--exercise-164-removing-the-stopped-gradient-in-cispo"></a>

### Exercise 16.4. Removing the stopped gradient in CISPO

What additional term appears if the stop-gradient operation on the ratio weight in (16.15) is removed?

**Solution.** In an unclipped region,

```math
\nabla(\rho A\log\pi)
=A\rho\nabla\log\pi+A\log\pi\nabla\rho.
```

The second term is additional. Equal forward values do not imply equal update rules.

<a id="chapter-16--exercise-165-an-extreme-case-for-dynamic-sampling"></a>

### Exercise 16.5. An extreme case for dynamic sampling

Suppose every prompt currently has success probability $`1`$. What happens if the sampling loop in (16.6) has no budget limit? Can a numerical stabilizer fix it?

**Solution.** No group passes the mixed-correctness filter, so the buffer never fills. A stabilizer prevents division by zero but cannot create a qualifying group. A finite sampling budget is needed; the training objective then determines whether to stop, change the task distribution, or introduce a meaningful quality dimension.

<a id="chapter-16--references"></a>

## References

1. Liu et al. *Understanding R1-Zero-Like Training: A Critical Perspective*. COLM 2025, Sections 3.1–3.2 and Appendix A. Diagnostic source for normalization analysis; not an adoption claim. [Published paper](https://proceedings.colm.cc/paper_files/paper/2025/hash/ecd8143eeaf83e6dc87ffcb683b0f81b-Abstract-Conference.html).
2. Yu et al. *DAPO: An Open-Source LLM Reinforcement Learning System at Scale*. NeurIPS 2025, Section 3. Asymmetric clipping, dynamic sampling, token aggregation, and overlength handling. [Published paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4277440d50f1f15d2cb4c14f7e0c0d2-Abstract-Conference.html); [versioned technical text](https://arxiv.org/html/2503.14476v2).
3. Zheng et al. *Group Sequence Policy Optimization*. arXiv:2507.18071v2, 2025, Section 4, Equations (6)–(18). GSPO and GSPO-token. [Versioned paper](https://arxiv.org/html/2507.18071v2).
4. MiniMax. *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention*. arXiv:2506.13585v1, 2025, Section 3.1, Equations (4)–(7). CISPO's stopped-gradient weights and the reported training recipe. [Versioned paper](https://arxiv.org/html/2506.13585v1).
5. Gao et al. *Soft Adaptive Policy Optimization*. arXiv:2511.20347v2, 2025, Sections 3–4 and 5.2. Objective, gradient and explicit Qwen3-VL training evidence. [Versioned paper](https://arxiv.org/html/2511.20347v2).
6. Qwen Team. *GSPO: Towards Scalable Reinforcement Learning for Language Models*. 27 July 2025. Explicit attribution to later Qwen3 Instruct, Coder and Thinking releases. [Official engineering article](https://qwenlm.github.io/blog/gspo/).
7. MiniMax. *Forge V2*. 4 December 2026, “RL and MOPD” / “Expert RL”. Documents CISPO in M4 specialist training; this is an adoption source, not evidence of cross-vendor prevalence. [Official engineering article](https://www.minimax.io/blog/forge-v2).
8. DeepSeek-AI. *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*. arXiv:2512.02556v1, 2025, Section 3.1. Centered rewards and separately specified stability corrections. [Official technical report](https://arxiv.org/html/2512.02556v1).
9. Kimi Team. *Kimi k1.5: Scaling Reinforcement Learning with LLMs*. arXiv:2501.12599v1, 2025, Section 2.3.2, Equations (2)–(3). Changing-reference mirror descent, log-ratio regression, and approximation of the log normalizer. [Official technical report](https://arxiv.org/html/2501.12599v1).
10. Kimi Team. *Kimi K2: Open Agentic Intelligence*. arXiv:2507.20534v1, 2025, Section 3.2.3. Explicit reward-centered squared-error objective inherited from K1.5. [Official technical report](https://arxiv.org/html/2507.20534v1).
11. Kimi Team. *Kimi K3: Open Frontier Intelligence*. arXiv:2607.24653v2, 2026, Section 4.1.2. Attributes its policy optimization to K2.5, with per-token regularization for stale partial rollouts. [Official technical report](https://arxiv.org/html/2607.24653v2).

The grid examples, random-denominator counterexample, finite-group scaling calculation, and filtering identities are independent pedagogical analyses. Empirical claims in the source papers remain specific to their model, data, and compute settings. The cited versions were checked on 14 December 2026 (Australia/Sydney).

---

[Previous: REINFORCE, RLOO, and GRPO](#chapter-15) · [Contents](#contents) · [Next: Verifiable Rewards, Process Supervision, and Exploration](#chapter-17)

---

<a id="chapter-17"></a>

<a id="chapter-17--chapter-17-verifiable-rewards-process-supervision-and-exploration"></a>

# Chapter 17. Verifiable Rewards, Process Supervision, and Exploration

> Chapters 15 and 16 explained how a group of responses can be used to update a policy. We now ask where the reward comes from, what it establishes, and how useful learning signals can be obtained when successful responses are rare. This chapter distinguishes task verifiers, outcome reward models, and process reward models; derives Monte Carlo process labels and potential-based reward shaping; and explains the relationship among sampling, search, and parameter training.

<a id="chapter-17--171-from-how-to-update-to-what-to-optimize"></a>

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

<a id="chapter-17--172-a-verifier-error-can-reverse-the-gradient"></a>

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

<a id="chapter-17--173-outcome-supervision-and-process-supervision"></a>

## 17.3 Outcome supervision and process supervision

<a id="chapter-17--1731-what-an-outcome-reward-model-observes"></a>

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

<a id="chapter-17--1732-a-process-label-needs-a-definition-of-correctness"></a>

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

<a id="chapter-17--1733-from-step-scores-to-a-response-score"></a>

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

<a id="chapter-17--1734-using-a-generative-verifier"></a>

### 17.3.4 Using a generative verifier

A generative verifier produces an analysis before a score. Its output can contain a rubric assessment, a proof criticism or a comparison of answers. DeepSeekMath-V2 trains a proof generator with a learned verifier and separately checks the quality of the verifier's criticism [11]. DeepSeek-V4 also documents rubric-guided generative reward modeling for hard-to-verify tasks [12]. Chapter 12 explains the feedback-model training; here we ask how the resulting signal enters a reasoning loop.

Write the verifier's analysis as $`z_j\sim g_\psi(\cdot\mid x,y,\mathcal I)`$, where $`\mathcal I`$ is the evaluation rubric, and let $`s(z_j)`$ extract its score. With $`M`$ analyses one possible terminal reward is

```math
\widehat R_\psi(x,y)=\frac1M\sum_{j=1}^M s(z_j).
```

This is an illustrative aggregation rule, not a reconstruction of either model's exact scoring code. Independent draws from the same fixed verifier reduce Monte Carlo variance by a factor of $`M`$ relative to one draw. They do not remove a shared misconception. A longer criticism also does not prove that the stated error exists.

For example, a critic may reject **D R STOP** because it incorrectly requires R to precede D. Repeating that criticism consistently produces a confident wrong reward; executing the grid supplies the corrective evidence. For natural-language proofs the analogous check is harder, motivating independent assessment of both the proof and the criticism. Reward-model calibration and downstream policy evaluation are separate tasks in Chapter 21.

A textual criticism can additionally become an observation for the next agent turn, or information available to a teacher during distillation. Those uses change the information flow, and require the explicit learning objectives of Chapters 18 and 20. Merely saving a criticism alongside a scalar reward does not give the policy token-level supervision.

<a id="chapter-17--174-constructing-process-labels-by-sampling-continuations"></a>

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

<a id="chapter-17--175-when-does-dense-feedback-preserve-the-objective"></a>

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

<a id="chapter-17--worked-example-distance-and-the-terminal-boundary"></a>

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

<a id="chapter-17--176-exploration-with-sparse-success-rewards"></a>

## 17.6 Exploration with sparse success rewards

<a id="chapter-17--1761-finding-a-success-and-obtaining-a-mixed-group"></a>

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

<a id="chapter-17--1762-temperature-changes-the-behavior-distribution"></a>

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

<a id="chapter-17--1763-curricula-and-task-coverage"></a>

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

<a id="chapter-17--algorithm-171-a-budgeted-task-curriculum"></a>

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

<a id="chapter-17--177-inference-time-selection-and-tree-search"></a>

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

<a id="chapter-17--178-a-complete-rlvr-training-interface"></a>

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

<a id="chapter-17--179-questions-and-answers"></a>

## 17.9 Questions and answers

**Question 1. Is a reference answer enough to enable RLVR?**

A usable setup also needs answer extraction, an equivalence criterion, and a learning signal that can be observed within the sampling budget. If every generated response fails, the reward may be well defined but still offer little guidance. Curricula, continuation feedback, and exploration address this additional difficulty.

**Question 2. Is process feedback always preferable to outcome feedback?**

Denser feedback can locate errors more precisely, but may introduce ambiguous step definitions, annotation noise, and length preferences. A comparison should control the data and compute budget and state where the PRM is used.

**Question 3. Is maximum-likelihood training on correct filtered responses a policy-gradient method?**

It is a way to use generated data, but its loss is not automatically REINFORCE or PPO. The relationship depends on selection probabilities, sample weights, and gradient formulas. Chapter 20 develops this connection.

**Question 4. Does backing up values in MCTS train the value network?**

No. Equation (17.15) modifies tree statistics. Training $`V_\phi`$ additionally requires targets, a loss, and an optimization step on $`\phi`$.

<a id="chapter-17--1710-exercises-and-solutions"></a>

## 17.10 Exercises and solutions

<a id="chapter-17--exercise-171-verifier-acceptance-and-the-actual-objective"></a>

### Exercise 17.1. Verifier acceptance and the actual objective

Let the true success probability be $`p`$. A verifier accepts successful responses with probability $`\alpha`$ and failed responses with probability $`\eta`$. Assume these conditional probabilities remain fixed as the policy changes. Calculate the expected verifier reward and determine when improving it agrees with improving true success.

**Solution.**

```math
\mathbb E[C]=\alpha p+\eta(1-p)
=\eta+(\alpha-\eta)p.
```

It increases with $`p`$ when $`\alpha>\eta`$, is uninformative about $`p`$ when they are equal, and decreases with $`p`$ when $`\alpha\lt\eta`$. In practice, policy changes can alter the composition of both successful and failed responses, so the fixed-rate assumption must be checked.

<a id="chapter-17--exercise-172-interpreting-a-hard-process-label"></a>

### Exercise 17.2. Interpreting a hard process label

A fixed continuation policy succeeds from a prefix with probability $`q=0.2`$. Generate five independent continuations. Calculate the soft label's mean and variance and the probability that the hard label is $`1`$.

**Solution.** The soft mean is $`0.2`$ and its variance is $`0.2\times0.8/5=0.032`$. The probability of a positive hard label is $`1-0.8^5=0.67232`$. The hard label's expectation does not estimate $`q`$ itself.

<a id="chapter-17--exercise-173-the-terminal-potential"></a>

### Exercise 17.3. The terminal potential

Two trajectories start from the same state, have length $`3`$, and have original returns $`1`$ and $`0`$. Let $`\gamma=1`$, initial potential $`0`$, and terminal potentials $`0`$ and $`2`$. Calculate the shaped returns.

**Solution.** Equation (17.10) gives returns $`1`$ and $`2`$, reversing their ranking. The potential-difference form alone is insufficient; the terminal boundary is part of the invariance conditions.

<a id="chapter-17--exercise-174-discovery-and-mixed-group-probabilities"></a>

### Exercise 17.4. Discovery and mixed-group probabilities

For $`p=0.1`$ and $`K=4`$, compare the probability of at least one success with the probability of a mixed group.

**Solution.** They are $`1-0.9^4=0.3439`$ and $`1-0.1^4-0.9^4=0.3438`$. Their difference, $`0.0001`$, is the probability that all four responses succeed.

<a id="chapter-17--exercise-175-search-and-parameter-learning"></a>

### Exercise 17.5. Search and parameter learning

Run MCTS twice on the same fixed model, using more simulations in the second run, and observe higher task success. Does this show that the model's single-response policy has improved? What changes if the selected search responses are used for SFT before single-response accuracy is measured again?

**Solution.** The first comparison concerns the fixed model and its search system at different budgets. It establishes no change in weights or the original policy. The second procedure includes parameter training and can test whether the resulting single-response policy improves. It still requires fixed decoding conditions and independent evaluation tasks.

<a id="chapter-17--references"></a>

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

[Previous: Objectives and Stability for Long Responses](#chapter-16) · [Contents](#contents) · [Next: Reinforcement Learning for Multi-turn Tool Agents](#chapter-18)

---

<a id="chapter-18"></a>

<a id="chapter-18--chapter-18-reinforcement-learning-for-multi-turn-tool-using-agents"></a>

# Chapter 18 Reinforcement Learning for Multi-Turn Tool-Using Agents

> This chapter builds on Chapters 11, 13, 15, and 17, together with the original book's policy-gradient and actor-critic foundations. [5] We extend a single response to a sequence of model calls and environment interactions. The main questions are how to define states and actions, how a final reward can train an earlier decision, and how to treat text returned by a tool. By the end of the chapter, the reader should be able to derive a multi-turn policy gradient from the trajectory probability and formulate a tool-use task whose objective can be checked by hand.

<a id="chapter-18--181-motivating-example-choosing-an-action-before-answering"></a>

## 18.1 Motivating example: Choosing an action before answering

In the preceding chapters, a model received an input $`x`$, generated a response $`y`$, and then received a reward. Consider a small change to our four-cell navigation task. The start is still $`(0,0)`$, the goal is still $`(1,1)`$, and the two candidate routes are still $`y_A=`$ `R D STOP` and $`y_B=`$ `D R STOP`. At the beginning of each episode, however, the environment blocks either $`(0,1)`$ or $`(1,0)`$, each with probability $`1/2`$. The model is initially unaware of the blocked cell.

A model that immediately selects a route can succeed with probability at most $`1/2`$. Alternatively, it can first call a query tool that reveals the blocked cell, then choose a route using the returned information. The query has a cost. We therefore need to evaluate the information obtained from a call together with its cost.

This example raises three questions:

1. Should the model query the tool?
2. After querying, can it use the result correctly?
3. When the final route succeeds, how should the earlier query decision be updated?

The third question connects tool use to policy gradients. A final reward must influence earlier decisions, while a tool result becomes information available to later decisions. A training procedure must preserve this causal order. Kimi K2 and MiniMax-M1 train with executable agent environments; their reports make this a concrete part of large-model post-training. [3, 4] We develop the probability model before examining their environment choices. Search-R1 and Agent Lightning remain useful research implementations of particular interfaces, without being assumed to define a frontier model's training recipe. [1, 2]

<a id="chapter-18--182-states-observations-histories-and-actions"></a>

## 18.2 States, observations, histories, and actions

<a id="chapter-18--1821-what-the-environment-knows-and-what-the-model-observes"></a>

### 18.2.1 What the environment knows and what the model observes

Let $`j=1,\ldots,M`$ index interaction turns, and reserve $`t`$ for a token position within one model call. We use the following notation.

| Symbol | Meaning | Navigation example |
|---|---|---|
| $`z_j`$ | Complete environment state | Current position, blocked cell, remaining budget |
| $`o_j`$ | Observation currently received | Initial instruction or query result |
| $`h_j`$ | Visible history before the decision | Input, previous actions, tool results, and observed rewards |
| $`c_j=C(h_j)`$ | Context actually supplied to the model | Full history or a shortened representation |
| $`u_j`$ | Complete output of this model call | A query command or a route |
| $`r_j`$ | Reward after executing this turn's action | Query cost or a score for reaching the goal |

For analysis, $`h_j`$ includes observed rewards. The model input $`c_j`$ need not display them. In the basic derivation, the environment, query tool, and context-construction rule $`C`$ are fixed and independent of the trainable parameters $`\theta`$. We discuss trainable components later.

The complete environment state can satisfy the Markov property:

```math
P(z_{j+1},o_{j+1},r_j\mid z_{1:j},u_{1:j})
=P(z_{j+1},o_{j+1},r_j\mid z_j,u_j).
\qquad\text{(18.1)}
```

The model may not observe $`z_j`$. Before a query, the blocked cell is part of the environment state but is absent from the model's information. This is a **partially observable Markov decision process**, or POMDP. The distinction between state and observation is developed in the POMDP literature. [6] A model call can be treated as a complete action regardless of the software framework implementing it.

The complete history $`h_j`$ contains the information acquired so far. With a fixed environment model and initial distribution, it determines a conditional distribution over future observations. We can therefore formulate a decision process on histories. A shortened context $`c_j`$ need not preserve this property.

For example, suppose two histories report different blocked cells. If a context organizer reduces both histories to “a query has been made,” the resulting model inputs are identical although the appropriate routes differ. Additional optimization cannot recover an observation that the input representation has discarded.

---

**Further discussion: A belief state summarizes uncertainty**

When an environment model is known, one way to summarize a history is its conditional distribution over hidden states,

```math
b_j(z)=P(z_j=z\mid h_j).
```

After action $`u_j`$ and observation $`o_{j+1}`$, Bayes' rule gives, with rewards included in the observation if needed,

```math
b_{j+1}(z')\propto
\sum_z b_j(z)P(z',o_{j+1}\mid z,u_j).
```

Normalize the right-hand side to sum to one. This belief is a sufficient information state under the specified model. [6] In our navigation task, the initial belief assigns probability $`1/2`$ to each blocked cell. A reliable query makes the belief concentrate on the reported cell. A language model need not explicitly store this two-entry vector, but its context must retain the information required to distinguish those cases. This example explains why a history representation and a short arbitrary summary have different mathematical guarantees.

---

<a id="chapter-18--1822-one-turn-and-one-token"></a>

### 18.2.2 One turn and one token

Write the output of turn $`j`$ as

```math
u_j=(a_{j,1},\ldots,a_{j,T_j}).
```

An end-of-turn token belongs to this sequence when it is actually generated. The probability of the complete action is

```math
\pi_\theta(u_j\mid c_j)
=\prod_{t=1}^{T_j}\pi_\theta(a_{j,t}\mid c_j,a_{j,\lt t}).
\qquad\text{(18.2)}
```

Consequently,

```math
\nabla_\theta\log\pi_\theta(u_j\mid c_j)
=\sum_{t=1}^{T_j}\nabla_\theta
\log\pi_\theta(a_{j,t}\mid c_j,a_{j,\lt t}).
\qquad\text{(18.3)}
```

Equation (18.3) connects two time scales. The environment executes an action after a complete model output, while the model constructs that output one token at a time. The tokens of a tool call jointly specify its name and arguments.

This probability decomposition does not itself introduce a separate high-level policy. Additional hierarchical-control machinery is needed only if a method explicitly defines high-level decisions, skill termination rules, or separate subpolicies.

<a id="chapter-18--183-trajectory-probabilities-and-tool-result-masks"></a>

## 18.3 Trajectory probabilities and tool-result masks

Why should a tool result be excluded from the policy log probability? The answer follows from the probability of the actual interaction.

Assume finite limits on the number of turns and on the number of generated tokens per turn. An EOS or end-of-turn token that the model generates is an action. An environment termination flag, or a flag indicating that a collection budget was exhausted, need not be a sampled token. These ending rules define a complete sample space, including truncated outcomes. For compact notation, a terminated episode may be padded to $`M`$ turns with absorbing transitions and parameter-independent no-op actions of probability one. Such padding contributes no policy gradient.

Let $`\tau`$ be a trajectory. Denote the initial joint distribution of state and observation by $`p_0`$, and the environment transition and reward kernel by $`P`$. Then

```math
p_\theta(\tau\mid x)
=p_0(z_1,o_1\mid x)
\prod_{j=1}^{M}
\pi_\theta(u_j\mid C(h_j))
P(z_{j+1},o_{j+1},r_j\mid z_j,u_j).
\qquad\text{(18.4)}
```

We have simply written the conditional probabilities in execution order. The environment can be stochastic, and the tools need not be differentiable.

Take the logarithm and differentiate. Since $`p_0`$ and $`P`$ are independent of $`\theta`$,

```math
\nabla_\theta\log p_\theta(\tau\mid x)
=\sum_{j=1}^{M}\nabla_\theta\log\pi_\theta(u_j\mid c_j).
\qquad\text{(18.5)}
```

The probability that the query tool returns “upper cell blocked” belongs to $`P`$. Adding a term $`\log\pi_\theta(\text{tool result})`$ would replace an environment probability with a policy probability and would give a different gradient.

When the interaction is stored as one token sequence, define an action-loss mask $`m_t`$. It is one for tokens sampled by the policy being trained, and zero for external observations, user inputs, and fixed template tokens. The policy objective sums only positions with $`m_t=1`$. Search-R1's retrieved-token mask illustrates this rule. [1] In production agent training, call provenance matters too: MiniMax M4's AFlow gateway separates trainable policy turns from auxiliary calls. [11] An auxiliary summary does not become a trained action merely because it appeared in an agent log.

**A minimal example.** Each row below may represent several tokens; every position must retain its origin.

| Order | Content | Origin | Action-loss mask |
|---|---|---|---:|
| 1 | “Find the blocked cell” | User input | 0 |
| 2 | `QUERY` | Model action | 1 |
| 3 | “Upper cell blocked” | Tool result | 0 |
| 4 | `D R STOP` | Model action | 1 at each of the three command positions |

The policy log probability is

```math
\log\pi_\theta(\texttt{QUERY}\mid c_1)
+\log\pi_\theta(\texttt{D R STOP}\mid c_2).
```

Expand the second term using (18.2). The context $`c_2`$ contains the tool result, but the objective contains no policy-probability term for generating that result. The query cost occurs after action 2, and the success reward occurs after action 4. The next section explains how these rewards enter the corresponding returns.

**A loss mask differs from an attention mask.** The model must read the tool result to choose its next action. Excluding a policy-loss term for the result leaves this use of the result intact. Losses on later actions can still update parameters involved in processing the tool-result input.

<a id="chapter-18--184-deriving-the-multi-turn-policy-gradient"></a>

## 18.4 Deriving the multi-turn policy gradient

<a id="chapter-18--1841-the-trajectory-objective"></a>

### 18.4.1 The trajectory objective

Begin with finite episodes and $`\gamma=1`$:

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,\,\tau\sim p_\theta(\cdot\mid x)}[R(\tau)],
\qquad R(\tau)=\sum_{j=1}^{M}r_j.
\qquad\text{(18.6)}
```

The reward function is fixed. A KL-dependent reward may depend explicitly on the current parameters; Chapters 12 and 13 explain the additional care required in that case.

The log-derivative identity and (18.5) give

```math
\begin{aligned}
\nabla_\theta J
&=\sum_\tau p_\theta(\tau)R(\tau)
\nabla_\theta\log p_\theta(\tau)\\
&=\mathbb E_\tau\left[
\sum_{j=1}^{M}R(\tau)
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right].
\end{aligned}
\qquad\text{(18.7)}
```

The expectation also includes $`x`$. A positive terminal reward supplies a positive coefficient to the log-probability gradient of each action on that trajectory, including an early tool choice. With shared parameters, gradients at different positions or on different samples may interact, so one joint update need not increase every sampled action's probability. The expression also reveals a variance problem: a lucky success or accidental failure supplies the same outcome signal to many decisions.

<a id="chapter-18--1842-removing-rewards-that-precede-the-current-action"></a>

### 18.4.2 Removing rewards that precede the current action

Define the return from turn $`j`$ as

```math
G_j=\sum_{k=j}^{M}r_k.
\qquad\text{(18.8)}
```

Split the total reward into past rewards and $`G_j`$. Conditional on $`h_j`$, the past rewards have already been observed and do not depend on the current sampled action. Therefore,

```math
\begin{aligned}
&\mathbb E_{u_j\mid h_j}\left[
\left(\sum_{k\lt j}r_k\right)
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right]\\
&\quad=\left(\sum_{k\lt j}r_k\right)
\nabla_\theta\sum_{u_j}\pi_\theta(u_j\mid c_j)=0.
\end{aligned}
\qquad\text{(18.9)}
```

Thus,

```math
\nabla_\theta J=\mathbb E_\tau\left[
\sum_{j=1}^{M}G_j\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right].
\qquad\text{(18.10)}
```

This is the multi-turn **reward-to-go** form. A query cost affects the decision to query. Once the query has been made, that past cost need not be included in the random weight used to train the subsequent answer.

We can also subtract a baseline that depends only on information available before the current decision:

```math
\nabla_\theta J=\mathbb E_\tau\left[
\sum_j\bigl(G_j-b(h_j)\bigr)
\sum_t\nabla_\theta\log\pi_\theta(a_{j,t}\mid c_j,a_{j,\lt t})\right].
\qquad\text{(18.11)}
```

For example, $`b`$ can be a value prediction $`V_\phi(h_j)`$ held fixed during the policy update. If only $`c_j`$ is available, $`b(c_j)`$ still preserves this expectation: it is determined before $`u_j`$ is sampled. Using $`V_\phi(c_j)`$ for TD bootstrapping asks for more. The context must contain enough information for the relevant Bellman relationship. A valid action-independent baseline and a sufficient state for value learning are distinct requirements.

The baseline's training data also matter. For the exact cancellation argument, its parameters can be frozen before collecting the episodes, or fitted using independent data. Fitting a baseline to the same sampled return can make its value depend statistically on that action even when its input is only $`h_j`$. At a one-step state, fitting the only observed return exactly would give $`b(h_1)=R`$ and a zero sampled advantage on every run, although the true reward gradient may be nonzero. Applying stop-gradient to this fitted value does not remove that statistical dependence. One valid order is to freeze the baseline before sampling, update the policy, and only then fit the baseline for subsequent data.

---

**Further discussion: Discounting and action duration**

If the objective is instead $`J=\mathbb E[\sum_j\gamma^{j-1}r_j]`$, its gradient is

```math
\nabla_\theta J=\mathbb E\left[
\sum_j\gamma^{j-1}G_j^\gamma
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right],
\qquad G_j^\gamma=\sum_{k=j}^{M}\gamma^{k-j}r_k.
```

The outer $`\gamma^{j-1}`$ belongs to this starting-state discounted objective and cannot silently be omitted.

Discounting once per model call, once per token, and once per unit of elapsed time defines three different objectives. If a macro-action lasts $`n_j`$ primitive time steps, a semi-Markov formulation discounts the next decision by $`\gamma^{n_j}`$. Rewards accumulated during that action must use the same time scale. [7] For example, primitive rewards $`r_{j,0},\ldots,r_{j,n_j-1}`$ contribute $`\sum_{\ell=0}^{n_j-1}\gamma^\ell r_{j,\ell}`$ before the continuation value is added. Dividing a loss by its token count defines a separate weighting rule and does not implement this temporal discounting automatically.

---

<a id="chapter-18--185-a-complete-worked-example-when-is-a-query-worthwhile"></a>

## 18.5 A complete worked example: When is a query worthwhile?

Return to navigation with one hidden blocked cell. Represent the model by two trainable probabilities:

- It queries on the first call with probability $`p=\sigma(\alpha)`$.
- After querying, it uses the tool result correctly with probability $`q=\sigma(\xi)`$.

Without a query, it selects $`y_A`$ or $`y_B`$ with equal probability; this conditional choice is fixed in the example. Let the query cost be $`c=0.1`$. A successful route earns one, and an unsuccessful route earns zero. The expected net reward after choosing to query is $`q-c`$. The expected reward from answering immediately is $`1/2`$.

<a id="chapter-18--1851-computing-the-objective-and-its-derivatives-directly"></a>

### 18.5.1 Computing the objective and its derivatives directly

The objective is

```math
J(p,q)=p(q-c)+(1-p)\frac12.
\qquad\text{(18.12)}
```

For $`p=0.4`$ and $`q=0.8`$,

```math
J=0.4(0.8-0.1)+0.6(0.5)=0.58.
```

Since $`\partial p/\partial\alpha=p(1-p)`$,

```math
\frac{\partial J}{\partial\alpha}
=p(1-p)\left(q-c-\frac12\right)
=0.4(0.6)(0.2)=0.048.
\qquad\text{(18.13)}
```

Similarly,

```math
\frac{\partial J}{\partial\xi}=p\,q(1-q)
=0.4(0.8)(0.2)=0.064.
\qquad\text{(18.14)}
```

The first derivative trains the query decision; the second trains the use of the returned information. Improving $`q`$ makes querying more valuable, so these abilities should be learned jointly. If $`q\lt0.6`$, querying currently has lower net value than answering immediately, and the derivative with respect to $`\alpha`$ becomes negative.

<a id="chapter-18--1852-obtaining-the-same-answer-from-trajectory-gradients"></a>

### 18.5.2 Obtaining the same answer from trajectory gradients

After aggregating over the blocked location and the outcome of a direct guess, there are four trajectory classes.

| Trajectory class | Probability | Query cost | Terminal reward | Total reward |
|---|---:|---:|---:|---:|
| Query, then answer correctly | $`pq=0.32`$ | $`-0.1`$ | 1 | 0.9 |
| Query, then answer incorrectly | $`p(1-q)=0.08`$ | $`-0.1`$ | 0 | $`-0.1`$ |
| Answer immediately and correctly | $`(1-p)/2=0.30`$ | 0 | 1 | 1 |
| Answer immediately and incorrectly | $`(1-p)/2=0.30`$ | 0 | 0 | 0 |

For $`\alpha`$, the derivative of the log probability of querying is $`1-p=0.6`$; for answering immediately it is $`-p=-0.4`$. Equation (18.7) gives

```math
\begin{aligned}
\frac{\partial J}{\partial\alpha}
&=0.32(0.9)(0.6)+0.08(-0.1)(0.6)+0.30(1)(-0.4)\\
&=0.1728-0.0048-0.12=0.048.
\end{aligned}
```

This agrees with direct differentiation.

For $`\xi`$, a correct post-query answer has score $`1-q=0.2`$, and an incorrect one has score $`-q=-0.8`$. The second turn's return contains only the terminal reward, so

```math
\frac{\partial J}{\partial\xi}
=0.32(1)(0.2)+0.08(0)(-0.8)=0.064.
```

Using the total reward gives the same expectation:

```math
0.32(0.9)(0.2)+0.08(-0.1)(-0.8)=0.064.
```

The equality follows from (18.9). The query cost is already fixed before the second-turn action, and its expected score contribution is zero. Including it can nevertheless change the variance of a finite-sample estimate.

<a id="chapter-18--1853-how-a-value-function-distinguishes-the-stages"></a>

### 18.5.3 How a value function distinguishes the stages

Before the first decision, $`V(h_1)=0.58`$. The query action has value $`Q(h_1,\text{query})=0.7`$, while answering immediately has value $`Q(h_1,\text{direct})=0.5`$. Their advantages are

```math
A(h_1,\text{query})=0.12,\qquad
A(h_1,\text{direct})=-0.08.
```

After the result has arrived, $`V(h_2)=0.8`$. The correct and incorrect answer actions have advantages $`0.2`$ and $`-0.8`$. The two stages need different baselines because both the remaining uncertainty and the available future reward have changed.

Attaching one total score to every generated token still permits a trajectory REINFORCE estimator. It forgoes the opportunity to use this conditional information for variance reduction.

<a id="chapter-18--186-from-trajectory-returns-to-turn-level-advantages"></a>

## 18.6 From trajectory returns to turn-level advantages

The simplest implementation of (18.11) assigns one turn-level advantage to all output tokens in that turn. This correctly expresses the score-function gradient of the complete turn action. We can introduce a value function and use turn-level TD or GAE to obtain more structured estimates.

Let $`d_j=1`$ when turn $`j`$ truly terminates the episode. The following recurrences discount once per turn. For a primitive-time objective, use the duration-dependent discount $`\gamma^{n_j}`$ and the discounted rewards accumulated within the turn, as explained in Section 18.4. The turn-level TD residual is

```math
\delta_j=r_j+\gamma(1-d_j)V_\phi(h_{j+1})-V_\phi(h_j).
\qquad\text{(18.15)}
```

GAE is computed backwards:

```math
\widehat A_j=\delta_j+\gamma\lambda(1-d_j)\widehat A_{j+1}.
\qquad\text{(18.16)}
```

The parameter $`\lambda`$ controls the use of longer returns relative to shorter bootstrapped estimates. Accurate value predictions on a sufficient history representation can reduce variance. Value error and information loss introduce corresponding estimation errors; the conditions discussed in Chapter 13 still apply.

When these advantages are passed to PPO, the action granularity must be specified. The complete-turn ratio is

```math
\rho_j^{\mathrm{turn}}
=\frac{\pi_\theta(u_j\mid c_j)}{\pi_{\mathrm{old}}(u_j\mid c_j)}
=\prod_t\rho_{j,t}.
\qquad\text{(18.17)}
```

Clipping each $`\rho_{j,t}`$ separately and clipping (18.17) give different surrogate objectives. A shared turn-level advantage does not make the objectives equal. Token-level clipping is often convenient for long outputs. The complete-turn ratio corresponds to the macro-action probability but contains a potentially variable long product. The selected granularity is part of the algorithm definition.

<a id="chapter-18--187-algorithm-a-multi-turn-reinforce-baseline"></a>

## 18.7 Algorithm: A multi-turn REINFORCE baseline

We first give an algorithm whose gradient is straightforward to check. It uses fresh on-policy samples, finite episodes, and fixed rewards. PPO clipping, KL regularization, and asynchronous sampling can be added after this baseline is understood.

~~~text
Algorithm 18.1: Multi-turn REINFORCE with turn-level reward-to-go

Input: policy πθ; optional baseline bφ; task distribution D; task turn budget M.
Goal: maximize expected task reward minus the specified tool costs.
Convention: exhausting M turns terminates this finite-budget task;
            the environment supplies its stated budget-exhaustion reward.

1. Freeze a sampling snapshot πold ← πθ and the baseline parameters from earlier data.
2. For each sampled task x:
   a. Reset the environment; record its version and random seed.
   b. Construct the initial history h1.
   c. For j = 1, ..., M:
      - Record the actual context cj, including tool descriptions and template.
      - Sample the complete action uj from πold and save action-token log probabilities.
      - Execute uj; record observation oj+1, reward rj, tool status, and ending reason.
      - Append actions, observations, and observed rewards to the history.
      - Stop if the episode terminates according to the task definition.
   d. Compute Gj = rj + Gj+1 backwards, with zero future reward after termination.
   e. Set Aj = stop_gradient(Gj - bφ(hj)), holding the baseline fixed.
3. While θ still equals the sampling snapshot, compute
      g = mean over episodes [Σj Aj Σt ∇θ log πθ(aj,t | cj, aj,<t)].
4. Take one ascent step: θ ← θ + ηg.
5. If a baseline is used, update φ toward the stop-gradient return targets Gj.
6. Collect fresh episodes using the updated policy and repeat.
~~~

The zero continuation in step 2d follows from this task-ending convention. If $`M`$ is only a collector window and the task continues, first resume the trajectory to obtain its complete return, or explicitly switch to a bootstrapped estimator as in Section 18.6. Substituting zero at that boundary would train a different objective.

After step 4, the old trajectories are no longer exactly on-policy for the current parameters. Reusing them for several optimization steps requires an explicitly defined surrogate or correction, such as PPO. The exact on-policy-gradient claim applies at the sampling snapshot.

The algorithm averages over episodes and sums within an episode. Dividing each episode by its token count changes the contribution of long and short episodes. Chapters 16 and 19 discuss length weighting and distribution shift, respectively.

<a id="chapter-18--188-implementation-choices-that-change-the-learning-problem"></a>

## 18.8 Implementation choices that change the learning problem

<a id="chapter-18--1881-a-successful-call-and-a-successful-task-have-different-rewards"></a>

### 18.8.1 A successful call and a successful task have different rewards

An HTTP success status, valid JSON, or executable code can be an observation or an auxiliary metric. None of these alone guarantees task completion. Rewarding every valid call can encourage repeated calls. Our navigation example evaluates a query through its information value and cost.

One possible objective is

```math
R(\tau)=R_{\mathrm{task}}(\tau)
-\kappa_{\mathrm{call}}N_{\mathrm{call}}
-\kappa_{\mathrm{time}}C_{\mathrm{time}}.
```

The coefficients change the optimal policy. They should reflect actual task requirements. Adding a cost penalty is a substantive objective choice.

<a id="chapter-18--1882-termination-timeouts-and-collection-boundaries"></a>

### 18.8.2 Termination, timeouts, and collection boundaries

A genuinely terminal state has zero continuation value. A trajectory fragment may end while the environment could still continue; it needs suitable bootstrapping or a continuation fragment. A maximum number of tool calls can define budget-exhaustion termination if it is part of the task. A sampler's temporary interruption need not mean task failure.

Likewise, a temporarily unavailable service differs from a model choosing invalid arguments. Recording the original error and ending category helps distinguish model decisions from external service availability.

<a id="chapter-18--1883-context-management-may-be-part-of-the-policy"></a>

### 18.8.3 Context management may be part of the policy

If $`C(h_j)`$ is a fixed truncation rule, this chapter treats it as part of the interface. A summary produced by a frozen model can be included in a fixed stochastic environment.

If the same trainable parameters $`\theta`$ generate both summaries and actions, summary probabilities also depend on $`\theta`$. Omitting their score terms optimizes only part of the decision sequence. That can be an intentional modular-training scheme, but it is not the complete joint policy gradient.

This choice appears in deployed training recipes: MiniMax M2.5 includes context management in its RL interaction loop. [9] In the navigation task, a learned `SUMMARIZE` action should preserve which cell is blocked. Its eventual reward can depend on whether the retained information enables a correct route. When the summarizer is frozen instead, its output is an observation from the fixed interface; the action mask must reflect that different training problem.

<a id="chapter-18--1884-multiple-roles-and-shared-parameters"></a>

### 18.8.4 Multiple roles and shared parameters

When one model acts as planner, executor, and checker, role identifiers can be included in the contexts, and all its trainable decisions contribute score terms. If only the executor is optimized, the other roles should be held fixed or their changes between collection and updating must be modeled explicitly.

With several simultaneously trained models, each faces other policies that may change. Treating those policies as an unchanged environment misses this nonstationarity. A concrete method needs a joint objective and an update schedule. Kimi K2.5's PARL makes a narrower choice: it trains the orchestrator with frozen subagents. [8] Section 18.9 explains why that choice changes the gradient.

<details>
<summary>Further discussion: What should constitute a baseline group?</summary>

If $`K`$ complete trajectories are sampled independently for the same initial task, the other trajectories' returns can form a leave-one-out baseline. Conditional on that task and the frozen policy, these returns are independent of the current trajectory's sampled actions. Chapter 15's RLOO analysis applies.

Different turns within one trajectory are generally dependent. Later rewards can be consequences of earlier actions. Using those rewards directly as a baseline for an earlier action may make the baseline action-dependent, invalidating the zero-expectation argument.

A common task name also does not imply a common decision state. The answer stage after successful retrieval has less uncertainty than the query stage. A task-level baseline is possible, but it discards conditional information. Group normalization should not be interpreted automatically as an exact state-value estimate.

</details>

<a id="chapter-18--189-from-a-solvable-environment-to-a-trainable-agent"></a>

## 18.9 From a solvable environment to a trainable agent

<a id="chapter-18--1891-constructing-tasks-feedback-and-a-curriculum"></a>

### 18.9.1 Constructing tasks, feedback, and a curriculum

The objective in (18.6) presupposes that we can sample tasks, reset environments, execute actions, and obtain rewards. These requirements often determine whether agent RL is feasible. Kimi K2 describes synthetic tool trajectories alongside real execution environments; MiniMax M2.1 describes executable software tasks and rubric-guided application-development verification. [3, 10] These are different ways to supply training experience. They do not make a simulator or judge infallible.

For our navigation environment, specify a task by

```math
x=(\text{grid},\text{obstacle distribution},\text{tool reliability},\text{budget}).
```

Suppose early training gives $`q=0.4`$ and query cost $`0.1`$. Equation (18.13) then favors answering immediately: the current policy cannot use the observation well enough to justify its cost. Successful query trajectories can still improve $`q`$ through (18.14), but the coupled update may meanwhile reduce the query probability $`p`$. A curriculum can first supply reliable tool observations and simple maps, or SFT demonstrations that connect an observation to an appropriate action. As that conditional skill improves, the same reward can make querying beneficial. A batch containing only failures supplies no success contrast for a group-centered estimator.

Let $`D_k`$ denote the task distribution at training stage $`k`$. The learning objective is now

```math
J_k(\theta)=\mathbb E_{x\sim D_k,\,\tau\sim p_\theta(\cdot\mid x)}[R_x(\tau)].
```

Changing $`D_k`$ changes the training objective. Preserve a fixed held-out task distribution when deciding whether the curriculum helped. Diagnose failures before changing difficulty:

| Observed failure | What needs investigation |
|---|---|
| No trajectory reaches the goal | Reachable tasks, exploration, useful demonstrations, or budget |
| Correct observation, wrong route | Conditional decision skill or context retention |
| Invalid tool arguments | Action representation and executable constraints |
| Repeated tool calls without progress | Reward loopholes or excessive credit for intermediate actions |
| Tool unavailable | Environment reliability and treatment of infrastructure errors |

These diagnoses concern the probability model and feedback. They do not require a separate named optimizer for every failure type. Pure internal revision is another possible multi-turn task: the first answer becomes context for a later attempt, even without a tool. Calling a second attempt an environment interaction does not establish that it received new external information or that its self-evaluation is reliable.

<a id="chapter-18--1892-representative-direction-learning-parallel-delegation"></a>

### 18.9.2 Representative direction: Learning parallel delegation

Kimi K2.5's PARL provides an actual model-training example of learning delegation. Its orchestrator is trained while workers remain frozen; auxiliary rewards for delegation and completed subtasks are annealed away, leaving the task outcome central. [8] This is a representative direction with a narrower adoption base than ordinary single-agent outcome RL.

To see the mathematical consequence, extend our task: before answering, an orchestrator may request two independent map checks. Let $`u_j`$ be an orchestration action and $`v_j`$ a worker response drawn from a fixed worker policy $`q`$:

```math
p_\theta(\tau)
=p_0\prod_j\pi_\theta(u_j\mid h_j)\,
q(v_j\mid h_j,u_j)\,P(o_{j+1}\mid h_j,u_j,v_j).
```

Differentiation contributes score terms only from $`\pi_\theta`$. Worker replies condition later decisions but supply no worker-policy gradient. If workers are trained jointly, their factors also depend on trainable parameters and the gradient must change accordingly.

Now suppose the two checks take four and six time units and orchestration takes one. Sequential execution takes $`1+4+6=11`$ units; parallel execution takes $`1+\max(4,6)=7`$, under the assumption that resources permit both checks to run together. Starting ten unnecessary workers can increase total work without improving the completion time or answer. A useful objective therefore distinguishes success, elapsed time, and total resource use:

```math
R=R_{\mathrm{task}}-\lambda_{\mathrm{time}}C_{\mathrm{elapsed}}
-\lambda_{\mathrm{work}}C_{\mathrm{total}}.
```

This equation is our teaching objective, not a reconstruction of PARL's full implementation. It explains why a critical-path constraint and a work budget are different. Early auxiliary rewards may help explore delegation; they also create opportunities to reward empty or redundant subtasks. Their usefulness must be tested against independent task success after the auxiliary incentives are reduced.

The production cases establish the importance of environment design, observable context, and credit assignment. Chapter 16 treats update objectives, Chapter 19 treats trajectory collection, and Chapter 20 treats distillation of trained capabilities. None of these interfaces requires assuming that all agent models use the same algorithm.

<a id="chapter-18--1810-questions-and-answers"></a>

## 18.10 Questions and answers

**Can a final success reward train an early tool call?**

Yes. Equation (18.7) includes the log-probability gradient of every model call. The main difficulties are return variance, discovering successful trajectories, and long-horizon credit assignment.

**Should tool-result text participate in backpropagation?**

There is no action-generation loss for an external tool result. Later actions nevertheless read that text, and their losses train the model's processing of it.

**Does concatenating the history into a long string produce a correct MDP?**

A complete history can retain all available decision information. Truncation, summarization, and state resets require separate examination. The fact that the representation is a string supplies no Markov guarantee.

**Does every model call need a separate value model?**

No. A shared value model can condition on history, role, and stage. The relevant question is whether its input supports prediction of future return.

<a id="chapter-18--1811-exercises-and-solutions"></a>

## 18.11 Exercises and solutions

**Exercise 18.1: The query-cost threshold.** In Section 18.5, let $`q=0.75`$. For which query costs does increasing the query probability improve the objective?

**Solution.** Querying has value $`0.75-c`$, compared with $`0.5`$ for answering immediately. Increasing the query probability helps when $`c\lt0.25`$; the values agree at $`c=0.25`$. The threshold depends on the current ability $`q`$ to use the result.

**Exercise 18.2: Recompute the gradients.** Let $`p=0.5`$, $`q=0.9`$, and $`c=0.2`$. Compute $`J`$, $`\partial J/\partial\alpha`$, and $`\partial J/\partial\xi`$.

**Solution.** $`J=0.5(0.9-0.2)+0.5(0.5)=0.6`$, $`\partial J/\partial\alpha=0.5(0.5)(0.9-0.2-0.5)=0.05`$, and $`\partial J/\partial\xi=0.5(0.9)(0.1)=0.045`$.

**Exercise 18.3: An incorrect loss mask.** A query returns 20 tokens, and the model's final answer contains three tokens. If the returned text is included in the policy log probability, is the error caused by length weighting or by the probability decomposition?

**Solution.** The primary error is replacing an environment-probability term with a policy-probability term. The objective is already wrong without length normalization. Length weighting can further amplify the tool result's contribution.

**Exercise 18.4: Information lost in a summary.** Two histories report opposite blocked locations but have identical summaries. Can a policy receiving only that summary select the correct route for both histories?

**Solution.** Without other distinguishing information, the conditional input is the same in both cases. The policy cannot choose different deterministic routes. It must retain the blocked location, query again, or use another memory mechanism. An optimizer change alone does not restore observability.

**Exercise 18.5: Why can past rewards be removed?** Let $`C_j=\sum_{k\lt j}r_k`$. Prove $`\mathbb E[C_j\nabla_\theta\log\pi_\theta(u_j\mid c_j)]=0`$ and explain why $`C_j`$ may be random.

**Solution.** Condition first on the pre-decision history. Given $`h_j`$, $`C_j`$ is fixed, so the inner expectation is $`C_j\nabla_\theta\sum_u\pi_\theta(u\mid c_j)=0`$. Taking the outer expectation proves the result. The proof requires pre-action measurability, not the same numerical cost in every episode.

<a id="chapter-18--references"></a>

## References

The navigation task, numerical examples, expanded derivations, and exercises are original teaching constructions. Official model reports support the adopted training cases; research implementations are identified separately. Sources and specified versions were checked on 2026-12-14.

1. Bowen Jin et al. **Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.** arXiv:2503.09516v4, 21 July 2025. Section 3.1 and Appendix A support multi-turn modeling and retrieved-token masks. [Paper](https://arxiv.org/html/2503.09516v4); [author implementation](https://github.com/PeterGriffinJin/Search-R1).
2. Xufang Luo et al. **Agent Lightning: Train ANY AI Agents with Reinforcement Learning.** arXiv:2508.03680v1, 5 August 2025. Sections 3.1–3.3 cover execution state, model observation, complete-turn actions, and credit assignment. [Paper](https://arxiv.org/html/2508.03680v1); [official implementation](https://github.com/microsoft/agent-lightning).
3. Kimi Team. **Kimi K2: Open Agentic Intelligence.** arXiv:2507.20534v1, 28 July 2025. Sections 3.1–3.2 describe agent-data synthesis, execution environments, and reward design. [Official technical report](https://arxiv.org/html/2507.20534v1).
4. MiniMax. **MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention.** arXiv:2506.13585v1, 16 June 2025. Section 4 covers execution-based software-engineering rewards and model-based feedback. [Official technical report](https://arxiv.org/html/2506.13585v1).
5. Shiyu Zhao. **Mathematical Foundations of Reinforcement Learning.** Springer, 2025. Chapters 1, 9, and 10 supply the MDP, policy-gradient, baseline, and actor-critic foundations. [Original book repository](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning).
6. Leslie Pack Kaelbling, Michael L. Littman, and Anthony R. Cassandra. **Planning and Acting in Partially Observable Stochastic Domains.** *Artificial Intelligence* 101(1–2):99–134, 1998. The state/observation distinction and belief-state construction. [Author-hosted published paper](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf).
7. Richard S. Sutton, Doina Precup, and Satinder Singh. **Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning.** *Artificial Intelligence* 112(1–2):181–211, 1999. Temporal abstraction and duration-dependent continuation discounts. [Paper](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf).
8. Kimi Team. **Kimi K2.5: Visual Agentic Intelligence.** arXiv:2602.02276v1, 2 February 2026. Section 3 specifies the trainable orchestrator, frozen workers, staged rewards, and critical-step budget; Section 4.4.2 describes policy optimization. [Official technical report](https://arxiv.org/html/2602.02276v1).
9. MiniMax. **Forge: Scalable Agent RL Framework and Algorithm.** Official engineering article, 13 February 2026. Sections 2.2 and 4 discuss context management inside the RL loop and reward design. [Article](https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm).
10. MiniMax. **MiniMax M2.1: Post-Training Experience and Insights for Agent Models.** Official engineering article, 22 January 2026. Agentic Data Synthesis describes executable tasks and agent-based verification. [Article](https://www.minimax.io/news/post-training-experience-and-insights-for-agent-models).
11. MiniMax. **Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4.** Official engineering article, 4 December 2026. AFlow / Inference Gateway Integration distinguishes trainable policy turns and auxiliary calls. [Article](https://www.minimax.io/blog/forge-v2).

---

[Previous: Verifiable Rewards, Process Feedback, and Exploration](#chapter-17) · [Contents](#contents) · [Next: Behavior Policies, Asynchronous Sampling, and Training Systems](#chapter-19)

---

<a id="chapter-19"></a>

<a id="chapter-19--chapter-19-behavior-policies-asynchronous-sampling-and-training-systems"></a>

# Chapter 19 Behavior Policies, Asynchronous Sampling, and Training Systems

> This chapter extends Section 10.3 of the original book and Chapters 13, 16, and 18 of this supplement. Starting from importance sampling, we examine how model versions, decoding rules, long sequences, and asynchronous execution change the training distribution. We connect these questions to partial rollouts and agent-training systems used by Kimi and MiniMax. A classical V-trace derivation is optional. The reader should learn to distinguish exact probability identities from stability-motivated approximations, and to identify the information a training system must retain.

<a id="chapter-19--191-motivating-example-the-model-has-changed-before-the-data-arrive"></a>

## 19.1 Motivating example: The model has changed before the data arrive

Suppose a sampler starts a long response using parameter version 100. Before it finishes, the learner has reached version 104. Which policy generated the actions? Which probability belongs in the denominator of an update ratio? If generation also used temperature or top $`p`$ sampling, was version 100's original softmax the actual sampling distribution?

These questions affect the gradient. Parallel generation can increase hardware utilization while increasing data waiting time or policy lag. Kimi K3 describes trajectories spanning policy iterations through partial rollouts; MiniMax M4 describes semi-asynchronous rollout scheduling. [6, 8] The shared problem is how to use delayed experience. Their disclosed updates need not coincide. IMPALA and PipelineRL provide useful classical and research comparisons, respectively. [1, 2]

We first set aside hardware details. With a fixed task and environment, the mathematical question is: how can samples generated by $`\mu`$ estimate an objective for another policy $`\pi_\theta`$?

<a id="chapter-19--192-four-policies-with-different-roles"></a>

## 19.2 Four policies with different roles

| Symbol | Role | When it changes |
|---|---|---|
| $`\pi_\theta`$ | Current policy being optimized | At each parameter update |
| $`\pi_{\mathrm{old}}`$ | Frozen snapshot defining one round of surrogate optimization | When the next snapshot is selected |
| $`\pi_{\mathrm{ref}}`$ | Reference policy for KL regularization or preference modeling | Usually fixed; any update rule must be specified |
| $`\mu`$ | Distribution that actually generated a recorded sample | With sampler weights, decoding, or execution state |

In synchronous training with temperature one, no truncated decoding, and matching inference and training implementations, collection can satisfy $`\mu=\pi_{\mathrm{old}}`$. That equality requires these conditions.

The reference policy defines a regularization cost for moving away from a specified model. It usually does not generate the current samples. Using it as the importance-sampling denominator confuses two different roles.

<a id="chapter-19--1921-temperature-changes-the-behavior-distribution"></a>

### 19.2.1 Temperature changes the behavior distribution

Let $`\pi_{\mathrm{old}}(a\mid s)`$ be the original model distribution. If the only decoding modification is a temperature $`\tau_{\mathrm{temp}}>0`$, the behavior distribution is

```math
\mu(a\mid s)=
\frac{\pi_{\mathrm{old}}(a\mid s)^{1/\tau_{\mathrm{temp}}}}
{\sum_b\pi_{\mathrm{old}}(b\mid s)^{1/\tau_{\mathrm{temp}}}}.
\qquad\text{(19.1)}
```

We use $`\tau_{\mathrm{temp}}`$ to avoid confusing temperature with the response length $`T`$.

For example, start from the two-action distribution $`(0.8,0.2)`$ and set the temperature to two. Taking square roots and normalizing gives $`\mu=(2/3,1/3)`$. If the second action earns one and the first earns zero, the sampled mean reward estimates $`1/3`$. The original model's expected reward is $`0.2`$.

Thus, even when no parameter update has occurred and $`\pi_\theta=\pi_{\mathrm{old}}`$, the behavior ratio need not equal one. We must first decide whether the target policy is the original softmax or the distribution after the temperature transformation.

<a id="chapter-19--1922-truncated-decoding-also-changes-support"></a>

### 19.2.2 Truncated decoding also changes support

Top $`k`$ and nucleus, or top $`p`$, sampling keep a subset of candidate tokens and renormalize within that subset. [3] Let the retained set at state $`s`$ be $`\mathcal A_s`$. Then

```math
\mu(a\mid s)=
\frac{\widetilde\pi(a\mid s)\mathbf1\{a\in\mathcal A_s\}}
{\sum_{b\in\mathcal A_s}\widetilde\pi(b\mid s)},
\qquad\text{(19.2)}
```

where $`\widetilde\pi`$ may already incorporate temperature. Excluded actions have probability zero. These zero probabilities determine whether importance-sampling identities remain available.

<a id="chapter-19--193-from-single-action-importance-sampling-to-trajectories"></a>

## 19.3 From single-action importance sampling to trajectories

<a id="chapter-19--1931-the-identity-and-its-support-condition"></a>

### 19.3.1 The identity and its support condition

For a fixed state $`s`$, assume that $`\mu(a\mid s)>0`$ whenever $`\pi(a\mid s)>0`$. Then

```math
\begin{aligned}
\mathbb E_{a\sim\pi}[f(a)]
&=\sum_a\pi(a\mid s)f(a)\\
&=\sum_a\mu(a\mid s)\frac{\pi(a\mid s)}{\mu(a\mid s)}f(a)\\
&=\mathbb E_{a\sim\mu}\left[
\frac{\pi(a\mid s)}{\mu(a\mid s)}f(a)\right].
\end{aligned}
\qquad\text{(19.3)}
```

The derivation multiplies and divides the same sum by $`\mu`$. No special reward form is required. The support condition, however, is essential.

In the temperature example, the ratios are $`(1.2,0.6)`$. Therefore,

```math
\mathbb E_\mu[\text{ratio}\times R]
=\frac23(1.2)(0)+\frac13(0.6)(1)=0.2,
```

which recovers the target expectation.

Now consider a target distribution $`(0.6,0.3,0.1)`$ with reward one only for the third action. If the behavior policy retains only the first two actions, every sampled reward is zero. The target expectation is $`0.1`$, but these samples and ratios cannot recover the excluded action's contribution. Explicitly evaluating that action or introducing a reward model would add another source of information; it would not repair (19.3) from the original samples alone.

<a id="chapter-19--1932-when-environment-probabilities-cancel"></a>

### 19.3.2 When environment probabilities cancel

Consider a complete trajectory containing $`T`$ decisions. A decision can be a token or a complete turn as in Chapter 18, provided the granularity is consistent. Assume the target and behavior processes have the same initial task distribution, environment transitions, and fixed reward rule. Their trajectory-probability ratio is

```math
w(\tau)=\frac{p_\theta(\tau)}{p_\mu(\tau)}
=\prod_{t=1}^{T}
\frac{\pi_\theta(a_t\mid s_t)}{\mu_t(a_t\mid s_t)}.
\qquad\text{(19.4)}
```

The behavior policy may vary over time. Here $`\mu_t`$ means the conditional distribution actually used to generate that action, including all relevant history or sampler state. External tool-observation probabilities cancel because the environment is the same. The comparison must also use the same task horizon and ending convention. Changing a task budget or retaining only trajectories that finish before a collector deadline changes the recorded outcome distribution; this cannot generally be represented by action ratios alone.

Old tool versions, different initial task distributions, or different selection rules can introduce additional differences. If a tool update changes the result of a query, the environment ratio omitted from (19.4) is no longer one. Action-probability ratios alone generally cannot correct this change.

<a id="chapter-19--1933-an-exact-objective-and-gradient"></a>

### 19.3.3 An exact objective and gradient

With a fixed reward, finite horizon, and the support condition,

```math
J(\theta)=\mathbb E_{\tau\sim\mu}[w(\tau)R(\tau)],
\qquad\text{(19.5)}
```

and

```math
\nabla_\theta J=
\mathbb E_{\tau\sim\mu}\left[
 w(\tau)R(\tau)\sum_{t=1}^{T}
 \nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\qquad\text{(19.6)}
```

The behavior distribution is held fixed during this update. Each old trajectory is weighted by its probability under the new policy relative to its probability at collection.

An implementation can differentiate the sample version of (19.5) directly. Alternatively, it can construct the local loss

```math
L_{\mathrm{local}}=-\mathrm{sg}[wR]
\sum_t\log\pi_\theta(a_t\mid s_t).
\qquad\text{(19.7)}
```

Its negative gradient is

```math
-\nabla_\theta L_{\mathrm{local}}
=wR\sum_t\nabla_\theta\log\pi_\theta(a_t\mid s_t),
```

the sample estimator in (19.6). Minimizing the local loss thus ascends the estimated reward objective. In this construction, $`wR`$ must be detached. Differentiating both $`w`$ and the extra log-probability factor produces an additional term and a different estimator.

<a id="chapter-19--194-why-exact-trajectory-weights-are-difficult-for-long-sequences"></a>

## 19.4 Why exact trajectory weights are difficult for long sequences

Equation (19.4) multiplies many ratios. Small deviations can accumulate: $`1.02^{100}\approx7.24`$, whereas $`0.98^{100}\approx0.133`$. These are illustrative fixed numbers. Actual ratios are correlated, so the example alone establishes no universal variance formula.

For numerical stability, one usually accumulates

```math
\log w=\sum_t\left[
\log\pi_\theta(a_t\mid s_t)-\log\mu_t(a_t\mid s_t)\right].
\qquad\text{(19.8)}
```

Working in log space helps with overflow but does not remove statistical variance.

Take behavior probabilities $`\mu=(0.8,0.2)`$, target probabilities $`\pi=(0.4,0.6)`$, and rewards $`(0,1)`$. The uncorrected reward mean has expectation $`0.2`$. The exact ratios $`(0.5,3)`$ recover $`0.6`$, but a relatively rare sample receives weight three.

Clip the weights at one. The expectation becomes

```math
0.8(0.5)(0)+0.2(1)(1)=0.2.
\qquad\text{(19.9)}
```

Clipping reduces the influence of large weights and breaks the unbiased identity. The resulting bias is large in this example. In general, it depends on the joint distribution of rewards and ratios.

---

**Further discussion: Self-normalized importance sampling**

The self-normalized estimator is

```math
\widehat J_{\mathrm{SN}}=\frac{\sum_iw_iR_i}{\sum_iw_i}.
```

Its normalized weights sum to one when the denominator is positive. Because both numerator and denominator are random, it is generally biased at finite sample sizes. Under suitable integrability, support, and sampling conditions, it is consistent for the target expectation. If the weights are first clipped, the limiting distribution generally becomes the clipped and renormalized distribution instead.

This is also different from an offline preference loss such as DPO. An offline preference method directly defines an objective on its fixed data distribution; it need not claim that its training examples are on-policy samples from the current model.

---

<a id="chapter-19--195-local-ratios-ppo-clipping-and-trajectory-correction"></a>

## 19.5 Local ratios, PPO clipping, and trajectory correction

At a fixed state, (19.3) exactly corrects the conditional action distribution. In a sequential problem, the state or text prefix was itself produced by earlier actions.

Consider

```math
\mathbb E_{s\sim d_\mu,\,a\sim\mu}\left[
\frac{\pi_\theta(a\mid s)}{\mu(a\mid s)}
A_{\mathrm{old}}(s,a)\right].
\qquad\text{(19.10)}
```

The ratio changes $`a\mid s`$ from $`\mu`$ to $`\pi_\theta`$. The outer state distribution remains $`d_\mu`$, rather than becoming $`d_{\pi_\theta}`$. PPO uses frozen-snapshot data and a local surrogate, with clipping to modify the update incentive. [4] At an appropriate on-policy base point, the surrogate can have the required first-order relation to the objective. This does not make it a complete, unbiased trajectory correction at arbitrarily distant parameters.

**A two-step example.** At the first step, the behavior policy chooses left and right prefixes with probabilities $`(0.9,0.1)`$, while the target uses $`(0.1,0.9)`$. At the second step, each policy has only one possible action. The left branch earns zero and the right branch earns one. Every second-step local ratio is one, so weighting rewards by only that ratio still gives expectation $`0.1`$. The target expectation is $`0.9`$. The full weight also includes the first-step ratios $`(1/9,9)`$, recovering

```math
0.9(1/9)(0)+0.1(9)(1)=0.9.
```

The missing correction was the probability of reaching the second-step prefix.

| Operation | Mathematical object | Main consequence |
|---|---|---|
| Trajectory importance sampling | Product of complete trajectory probability ratios | Exact distribution change under support conditions; potentially high variance |
| PPO clipping | Action ratio and advantage within a local surrogate | Removes some incentives for further change in a favorable direction; introduces an approximation |
| V-trace | Multi-step TD targets weighted by truncated ratios | Off-policy value estimation; truncation parameters have distinct effects on the fixed point and trace |

An expression containing $`\pi/\mu`$ and a minimum is not enough to identify the algorithm. We need to know whether the weight acts on returns, advantages, TD residuals, or an optimization objective.

<a id="chapter-19--196-optional-classical-example-v-trace"></a>

## 19.6 Optional classical example: V-trace

V-trace was introduced in IMPALA. [1] It is included to explain how truncation can change a value fixed point, not as a claim about the optimizer used by today's flagship LLMs. Readers following the production-training path can continue to Section 19.8. The optional derivation and worked example also support Chapter 21's finite-policy checks.

---

**Derivation and worked example: Truncated multi-step value correction**

This discussion assumes a sufficient state representation. In a partially observable agent, a sufficient history can serve this role. Let the value approximation be $`V_\phi`$.

<a id="chapter-19--1961-starting-from-the-td-residual"></a>

### 19.6.1 Starting from the TD residual

Consider a trajectory fragment indexed by $`t=1,\ldots,T`$. Define

```math
\gamma_t=\gamma(1-d_t),
```

where $`d_t=1`$ at true termination. Finite episodic examples may use $`\gamma=1`$. Classical infinite-horizon convergence results require their specified discounting and coverage conditions.

Define the actual behavior ratio

```math
\varrho_t=\frac{\pi_\theta(a_t\mid s_t)}{\mu_t(a_t\mid s_t)}.
```

The symbol $`\varrho_t`$ distinguishes this ratio from the PPO snapshot ratio $`\rho_t=\pi_\theta/\pi_{\mathrm{old}}`$. Choose caps commonly satisfying $`0\lt\bar c\leq1`$ and $`\bar c\leq\bar\rho`$, and set

```math
\widetilde\rho_t=\min(\bar\rho,\varrho_t),
\qquad c_t=\min(\bar c,\varrho_t).
\qquad\text{(19.11)}
```

The weighted TD residual is

```math
\delta_t^V=\widetilde\rho_t
\left[r_t+\gamma_tV_\phi(s_{t+1})-V_\phi(s_t)\right].
\qquad\text{(19.12)}
```

The factor $`\widetilde\rho_t`$ weights this action's contribution to the residual. The trace coefficient $`c_t`$ controls how strongly later residuals propagate to earlier states.

<a id="chapter-19--1962-the-multi-step-target-and-its-recursion"></a>

### 19.6.2 The multi-step target and its recursion

For a starting index $`s`$, the target is

```math
v_s=V_\phi(s_s)+\sum_{t=s}^{T}
\left(\prod_{i=s}^{t-1}\gamma_ic_i\right)\delta_t^V,
\qquad\text{(19.13)}
```

where an empty product is one. Separate the first residual and factor $`\gamma_sc_s`$ from the remaining terms:

```math
v_s=V_\phi(s_s)+\delta_s^V
+\gamma_sc_s\left[v_{s+1}-V_\phi(s_{s+1})\right].
\qquad\text{(19.14)}
```

This equation is evaluated backwards. At a genuinely terminal endpoint, the continuation value is zero. At a collection-fragment boundary, initialize the continuation with the corresponding $`V_\phi`$. These are different boundary conditions.

If behavior and target policies agree and both caps are at least one, all ratios and trace coefficients equal one. The expression reduces to the ordinary multi-step bootstrapped return. Off-policy traces propagate later residuals through $`c_t`$ instead of assigning one potentially large full-trajectory weight to every target.

<a id="chapter-19--1963-which-policy-defines-the-fixed-point"></a>

### 19.6.3 Which policy defines the fixed point?

For this subsection, fix a target policy $`\pi_\theta`$ and a stationary behavior policy $`\mu`$, assume that behavior support covers target support, and adopt the ideal tabular and discounted conditions of the theorem. The V-trace value fixed point corresponds to

```math
\pi_{\bar\rho}(a\mid s)=
\frac{\min\{\bar\rho\mu(a\mid s),\pi_\theta(a\mid s)\}}
{\sum_b\min\{\bar\rho\mu(b\mid s),\pi_\theta(b\mid s)\}}.
\qquad\text{(19.15)}
```

Without truncating $`\widetilde\rho`$, that is, as $`\bar\rho\to\infty`$, this policy becomes $`\pi_\theta`$. A finite $`\bar\rho`$ generally changes the fixed point. Under these theoretical conditions, the coefficients $`c_t`$ affect propagation, convergence behavior, and variance without further changing the policy in (19.15). [1]

Earlier sections allowed a different $`\mu_t`$ at each step. Recorded probabilities still support stepwise corrections, but a sequence of changing behavior distributions cannot be substituted silently into a theorem about one stationary behavior policy. Equation (19.15) describes a fixed mathematical problem.

The result also does not establish convergence for arbitrary neural-network training. Function approximation, changing target policies, finite samples, and insufficient state information require additional analysis.

<a id="chapter-19--1964-why-the-fixed-point-differs-from-a-clipped-reward-mean"></a>

### 19.6.4 Why the fixed point differs from a clipped reward mean

Again take $`\mu=(0.8,0.2)`$, $`\pi=(0.4,0.6)`$, rewards $`(0,1)`$, and $`\bar\rho=1`$. Equation (19.15) gives unnormalized masses $`(0.4,0.2)`$, hence

```math
\pi_{\bar\rho}=(2/3,1/3).
```

The value fixed point of this one-step terminal problem is therefore $`1/3`$.

We can also solve the expected TD update directly:

```math
0=\mathbb E_\mu[\widetilde\rho(R-V)]=0.2-0.6V.
```

Thus $`V=1/3`$. By contrast, the clipped reward mean from Section 19.4 is $`\mathbb E_\mu[\widetilde\rho R]=0.2`$. V-trace also weights the subtracted value and solves for a zero of the expected update. These two mathematical objects need not give the same number.

<a id="chapter-19--197-a-worked-v-trace-example-and-the-actor-update"></a>

## 19.7 A worked V-trace example and the actor update

Consider a two-step fragment that truly terminates after step two. Set $`\gamma=1`$ and

```math
V_\phi(s_1)=0.4,\quad V_\phi(s_2)=0.5,\quad V_\phi(s_3)=0,
```

```math
r_1=0,\quad r_2=1,\quad
\varrho_1=2,\quad\varrho_2=0.5,\quad
\bar\rho=\bar c=1.
```

The truncated ratios are one and $`0.5`$. Starting at the end,

```math
\delta_2^V=0.5(1-0.5)=0.25,
\qquad v_2=0.5+0.25=0.75.
```

At the first step,

```math
\delta_1^V=1(0+0.5-0.4)=0.1,
```

```math
v_1=0.4+0.1+1(0.75-0.5)=0.75.
```

These are value-training targets. A corresponding actor coefficient is

```math
\widehat A_t^{\mathrm{VT}}=
\widetilde\rho_t^{\mathrm{pg}}
\left[r_t+\gamma_tv_{t+1}-V_\phi(s_t)\right],
\qquad\text{(19.16)}
```

where the policy-gradient ratio $`\widetilde\rho_t^{\mathrm{pg}}`$ may have a separate cap. Taking it equal to $`\widetilde\rho_t`$ in this example gives

```math
\widehat A_1^{\mathrm{VT}}=0.35,\qquad
\widehat A_2^{\mathrm{VT}}=0.25.
```

The actor uses the corrected target of the **next** state to approximate an action value, then subtracts the current baseline. In this particular example, $`v_t-V_\phi(s_t)`$ gives the same numbers because $`c_t=\widetilde\rho_t=\widetilde\rho_t^{\mathrm{pg}}`$; substituting these equal coefficients into (19.14) proves the equality. It need not hold with different caps. For example, change only $`\bar c`$ to $`0.5`$. Then $`v_2=0.75`$ and $`v_1=0.625`$, so $`v_1-V_\phi(s_1)=0.225`$, while (19.16) still gives $`\widehat A_1^{\mathrm{VT}}=0.35`$. The official RLax implementation explicitly distinguishes value errors, bootstrapped action-value estimates, and policy-gradient advantages. [5]

Returning to the original caps $`\bar c=\bar\rho=\bar\rho_{\mathrm{pg}}=1`$, this sample's full, untruncated trajectory weight is $`2(0.5)=1`$, giving a weighted total reward of one; its V-trace target $`v_1`$ is $`0.75`$. Different estimators are not expected to coincide on every individual sample. Nor should the truncated actor coefficient in (19.16) be advertised as the exact trajectory-gradient estimator in (19.6).

To implement this classical example, evaluate current values and behavior ratios, compute (19.14) backwards, and use detached $`v_t`$ as value targets. Compute the actor's detached coefficients from (19.16); their equality to value-target errors requires the coefficient conditions just discussed. A fragment boundary bootstraps; true termination does not. These distinctions do not imply that a system without a learned critic should add one. For example, PipelineRL's reported configuration uses capped importance-weighted REINFORCE rather than V-trace. [2]

---

<a id="chapter-19--198-a-training-loop-with-partial-rollouts"></a>

## 19.8 A training loop with partial rollouts

The following flow describes the interfaces needed for long-horizon RL. It is a teaching abstraction, not an assertion that different model teams use identical software or losses.

```mermaid
flowchart TD
    A["Task and policy snapshot"] --> B["Agent rollout and environment"]
    B --> C["Reward and trajectory queue"]
    C --> D["Policy update"]
    D --> A
    B --> E["Paused trajectory and sandbox"]
    E --> B
```

Each transition carries mathematical information:

| Interface | Information required by the learning problem |
|---|---|
| Task → rollout | Initial environment, task identity, sampling policy, decoding rules and budget |
| Rollout → queue | Actual contexts, action/observation provenance, sampled-token probabilities, rewards and ending reasons |
| Queue → learner | Group membership, completion/selection rule, behavior versions and accepted lag |
| Learner → sampler | Updated parameters and the rule for refreshing inference/cache state |
| Pause → resume | Executed actions, environment state and a reproducible continuation context |

A **partial rollout** pauses an unfinished interaction so other completed experience can be used. It does not declare that the task ended or failed. Kimi K3 describes resuming paused trajectories across iterations and updating when a prompt's response group is complete. MiniMax M4 combines partial rollouts with semi-asynchronous execution. [6, 8] In either case, a resumed trajectory may contain actions generated by different policy versions.

Consider four independently admissible prompt groups whose completion times are $`(1,1,1,9)`$. Each time is when every response in that group has finished. Strict synchronization over all four groups waits nine units before updating. After one unit, an update can use the first three complete groups while unfinished members of the fourth group are paused. Resumed actions can then use a newer policy. If the four times instead described members of one $`K=4`$ group, the first three completions would not permit a complete-group update. Permanently retaining only the three fast groups would additionally select data by completion time. Policy staleness and sample selection are separate changes.

~~~text
Algorithm 19.1: Collect, complete, and update long-horizon trajectories

Input: a specified task distribution, group size, reward rule,
       update objective, staleness limit, and queue-selection rule.

1. Assign task and trajectory identifiers; collect under recorded policies.
2. At every model call, store the actual input, trainable action mask,
   behavior log probabilities, decoding settings, and policy version.
3. Execute tools and attach observations and rewards to the correct actions.
4. Pause or resume unfinished trajectories according to the scheduler.
   Preserve the environment; do not convert a pause into terminal failure.
5. Admit completed samples/groups using the specified queue rule.
   Retain the distinction between task failure and infrastructure failure.
6. Recompute learner log probabilities on the recorded contexts;
   evaluate the chosen objective with its stated ratios, masks and denominator.
7. Update parameters, publish the new version, and refresh sampler state.
8. Track independent task quality together with lag, selection and throughput.
~~~

The algorithm deliberately leaves the update objective explicit. CISPO, PPO-style clipping, and a value-correction method act on different quantities; Chapter 16 explains the first two. During on-policy distillation, teacher scores can replace task-return advantages without turning teacher outputs into sampled student actions; Chapter 20 develops that objective. A correct queue cannot repair an incorrectly specified loss, and a correct loss cannot recover missing trajectory provenance.

<a id="chapter-19--199-mathematical-information-that-a-training-system-must-preserve"></a>

## 19.9 Mathematical information that a training system must preserve

<a id="chapter-19--1991-a-model-version-does-not-fully-specify-behavior-probabilities"></a>

### 19.9.1 A model version does not fully specify behavior probabilities

If an entire response uses fixed weights, fixed decoding, and a reproducible implementation, the snapshot and all collection conditions can reconstruct its probabilities. A version number alone omits temperature, candidate filtering, chat templates, numerical precision, and cache state.

In-flight weight updates may generate one response using several parameter versions. Keeping an old KV cache while installing new weights can also produce a mixture of old cached computations and new parameters. PipelineRL studies this issue and compares it with cache recomputation. [2] The mathematically relevant record is the behavior log probability under the actual sampling conditions. One version label for the entire response may be insufficient.

A field named “behavior log probability” must also state whether it is measured before or after temperature and filtering. A raw-logit probability and the probability actually used to sample an action are different quantities.

There is also an implementation consistency problem. Two engines with identical weights can differ because of numerical kernels or quantization. MiniMax-M1 reports a training/inference precision mismatch, and M4's engineering account explicitly addresses distribution alignment. [8, 9] In a toy calculation, a systematic probability ratio of $`1.01`$ across 100 sampled positions multiplies to about $`2.70`$. This is not an empirical error estimate; it shows why a small local discrepancy cannot automatically be ignored in a long trajectory. A ratio records the distributions being compared, not merely their checkpoint names.

<a id="chapter-19--1992-queues-and-completion-times-can-select-the-data"></a>

### 19.9.2 Queues and completion times can select the data

Let $`D(x)`$ be the intended task distribution. If the learner uses only tasks completed within a time window, and task $`x`$ completes in that window with probability $`c(x)`$, the received distribution can take the form

```math
D_{\mathrm{received}}(x)=
\frac{D(x)c(x)}{\sum_{x'}D(x')c(x')}.
\qquad\text{(19.17)}
```

Tasks with shorter responses or easier completion may receive more weight. This is an analysis of a specified selection mechanism, not a claim that every asynchronous system has this bias. Consuming all submitted tasks, explicitly handling timeouts, and maintaining a fixed evaluation distribution help make the resulting objective clear.

For example, suppose half the intended tasks are short and half are long, but completion probabilities within the collection window are $`1`$ and $`0.1`$. The received proportions are then $`10/11`$ and $`1/11`$. Correcting action probabilities alone does not restore the missing task balance. MiniMax M2.5's windowed-FIFO design limits how far completed tasks can overtake earlier unfinished ones. [7] It addresses the scheduling trade-off; finite windows, timeouts, and discarded trajectories still need examination. The learning distribution must be measured after these choices.

Discarding failed calls, storing only verified responses, or repeatedly sampling until success also changes the data distribution. Such choices may be useful, but they should have an explicit statistical interpretation.

<a id="chapter-19--1993-dynamic-batching-must-preserve-the-intended-denominator"></a>

### 19.9.3 Dynamic batching must preserve the intended denominator

Suppose two devices process 10 and 90 valid tokens. If each first computes its own token-average gradient and the two means are then averaged equally, each token on the smaller batch receives weight $`1/20`$, compared with $`1/180`$ on the larger batch. The ratio is nine.

For a mean over all valid tokens, combine local gradient sums and divide by the global valid-token count, accounting for any averaging already performed by the distributed reducer. For equal response weighting, preserve response boundaries and use that weighting instead. Padding, tool observations, excluded positions, and real action tokens must have consistent masks.

Sequence packing also requires attention boundaries between unrelated samples. Allowing one response to read the preceding unrelated sample changes its conditional distribution. Correcting only the loss denominator cannot restore the original conditioning.

<a id="chapter-19--1994-a-trajectory-record-is-part-of-the-algorithm"></a>

### 19.9.4 A trajectory record is part of the algorithm

A trajectory suitable for this analysis needs actual model inputs, action tokens, action masks, behavior probabilities, reward positions, ending reasons, and sampling settings. Multi-turn tasks also need relevant tool versions and observations. These fields make it possible to determine which distribution generated each action.

Different storage formats and compression schemes are possible. They must preserve enough information to reconstruct the probability decomposition. A final answer and a total score alone cannot reproduce a multi-turn policy gradient.

<a id="chapter-19--1910-does-greater-throughput-produce-more-learning"></a>

## 19.10 Does greater throughput produce more learning?

At least three quantities should be distinguished:

- Trajectories or valid action tokens produced per unit time.
- Samples required to reach a fixed independent evaluation level.
- Elapsed time required to reach that level.

Greater throughput can coexist with larger policy mismatch and lower sample efficiency. PipelineRL studies this joint tradeoff; its numerical results depend on the reported models, tasks, and resources. [2]

A common weight-degeneracy diagnostic is

```math
\mathrm{ESS}=\frac{(\sum_{i=1}^{N}w_i)^2}{\sum_{i=1}^{N}w_i^2}.
\qquad\text{(19.18)}
```

Equal nonzero weights give $`\mathrm{ESS}=N`$. Concentrating weight on a few samples reduces it. If every recorded weight is zero, the denominator is zero; report that this batch has no positive target weight instead of a numerical ESS. This alone does not establish a global support violation. The normalized form is $`\mathrm{ESS}/N`$. This statistic diagnoses concentration; it is not a universally exact count of independent usable samples. Duplicate trajectories, within-group dependence, reward variance, and value error can affect learning without being fully represented by ESS.

Inspect version-lag distributions, target-minus-behavior log probabilities, clipping rates, response lengths, zero-signal groups, and independent task success together. An average ratio near one can hide a small number of extreme weights, so quantiles are useful too.

<a id="chapter-19--1911-questions-and-answers"></a>

## 19.11 Questions and answers

**Can importance sampling correct any old data?**

No. Behavior support must cover target support, probabilities must be correct, and the remaining data-generation mechanisms must match the factorization. Action ratios neither correct unknown tool changes nor recover actions that could never have been sampled.

**Does PPO's use of old data make arbitrarily large asynchronous lag acceptable?**

PPO uses a local surrogate. Stale data can differ substantially in state distribution, advantage estimates, and probability ratios. Whether a particular lag is acceptable requires analysis and measurement.

**Can the two V-trace caps be merged?**

They may have the same numerical value, but their roles remain different. $`\bar\rho`$ affects the ideal value fixed point; $`\bar c`$ controls propagation of later residuals.

**Is a paused rollout a terminal sample?**

No. A pause is a collection event. If the environment and policy can continue, the trajectory needs continuation or a justified bootstrap. Assigning failure at every scheduler pause changes the reward problem and can favor short tasks.

**Is saving a checkpoint enough to recompute log probabilities?**

Only if that checkpoint and the other recorded conditions reconstruct the actual conditional sampling distribution. In-flight updates, mixed caches, and decoding transformations require additional information.

<a id="chapter-19--1912-exercises-and-solutions"></a>

## 19.12 Exercises and solutions

**Exercise 19.1: Support.** Let the target distribution be $`(0.5,0.3,0.2)`$, the behavior distribution $`(0.6,0.4,0)`$, and rewards $`(0,0,1)`$. Can ordinary importance sampling estimate the target expectation from these behavior samples?

**Solution.** The target expectation is $`0.2`$, but the only rewarding action has zero behavior probability. The support condition of (19.3) fails, so these samples cannot recover its contribution.

**Exercise 19.2: Clipping and fixed points.** Let $`\mu=(0.75,0.25)`$, $`\pi=(0.25,0.75)`$, rewards $`(0,1)`$, and the ratio cap be one. Compute the target reward, the expectation of the unnormalized clipped reward estimate, and the one-step V-trace fixed point.

**Solution.** The target reward is $`0.75`$. Truncated ratios are $`(1/3,1)`$, giving clipped reward mean $`0.25`$. The truncated total mass is $`0.75(1/3)+0.25=0.5`$, so the value fixed point is $`0.25/0.5=0.5`$. All three quantities differ.

**Exercise 19.3: The V-trace recursion.** In Section 19.7, change $`\bar c`$ to $`0.5`$ while keeping $`\bar\rho=1`$ and all other quantities fixed. Find $`v_1,v_2`$.

**Solution.** The weighted TD residuals are unchanged, so $`v_2=0.75`$. Now $`c_1=0.5`$, and $`v_1=0.4+0.1+0.5(0.75-0.5)=0.625`$. Changing a finite-fragment target is compatible with the ideal fixed point being determined by $`\bar\rho`$.

**Exercise 19.4: Effective sample size.** Compute ESS and normalized ESS for weights $`(1,1,4)`$.

**Solution.** $`\mathrm{ESS}=6^2/(1+1+16)=2`$, and $`\mathrm{ESS}/N=2/3`$. This does not prove that the gradient variance equals that of two independent on-policy samples.

**Exercise 19.5: Dynamic batching.** Two devices contain 20 and 80 valid tokens. How should their local mean gradients be combined for an equal-token objective?

**Solution.** Use weights $`0.2`$ and $`0.8`$. Equal weighting of the two local means gives a token on the first device four times the weight of a token on the second.

<a id="chapter-19--references"></a>

## References

The numerical examples, selection-bias derivation, and implementation questions are original teaching constructions. V-trace's definition and ideal fixed-point result come from IMPALA. The chapter does not extend its tabular theory to arbitrary neural-network optimization. Official model reports support the production cases; research systems are identified separately. Sources were checked on 2026-12-14.

1. Lasse Espeholt et al. **IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.** ICML 2018, *PMLR* 80:1407–1416. Section 4, equations (1)–(3), Section 4.2, and Appendix A support the targets, actor coefficient, and fixed point. [Proceedings](https://proceedings.mlr.press/v80/espeholt18a.html); [paper](https://proceedings.mlr.press/v80/espeholt18a/espeholt18a.pdf).
2. Alexandre Piché, Ehsan Kamaloo, Rafael Pardinas, and Dzmitry Bahdanau. **PipelineRL: Faster On-policy Reinforcement Learning for Long Sequence Generation.** arXiv:2509.19128v1, 23 September 2025. Section 2 describes importance-weighted REINFORCE; Sections 4 and 5.1 cover pipelining, in-flight updates, and KV-cache effects. [Paper](https://arxiv.org/html/2509.19128v1); [official implementation](https://github.com/ServiceNow/PipelineRL).
3. Ari Holtzman et al. **The Curious Case of Neural Text Degeneration.** ICLR 2020; arXiv:1904.09751v2, 14 February 2020. Nucleus sampling and renormalization of a retained candidate set. [Paper](https://arxiv.org/abs/1904.09751v2).
4. John Schulman et al. **Proximal Policy Optimization Algorithms.** arXiv:1707.06347v2, 28 August 2017. Local surrogates and repeated minibatch updates. [Paper](https://arxiv.org/abs/1707.06347v2).
5. Google DeepMind. **RLax, `rlax/_src/vtrace.py`.** Official implementation, repository commit `036c859d6be16659db1dce7e4381431149a8eed3`, inspected 2026-12-13. Separates value errors, next-state bootstrap targets, and policy-gradient advantages. [Pinned source](https://github.com/google-deepmind/rlax/blob/036c859d6be16659db1dce7e4381431149a8eed3/rlax/_src/vtrace.py).
6. Kimi Team. **Kimi K3: Open Frontier Intelligence.** arXiv:2607.24653v2. Sections 4.1.2 and 5.3 describe partial rollouts, complete response groups, and retained sandbox state. [Official technical report](https://arxiv.org/html/2607.24653v2).
7. MiniMax. **Forge: Scalable Agent RL Framework and Algorithm.** Official engineering article, 13 February 2026. Section 3.1 defines the windowed-FIFO scheduling rule. [Article](https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm).
8. MiniMax. **Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4.** Official engineering article, 4 December 2026. Partial rollouts, semi-asynchronous execution, AFlow, and training/inference alignment. [Article](https://www.minimax.io/blog/forge-v2).
9. MiniMax. **MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention.** arXiv:2506.13585v1, 16 June 2025. Section 3.2 discusses precision mismatch between inference and training. [Official technical report](https://arxiv.org/html/2506.13585v1).

---

[Previous: Reinforcement Learning for Multi-Turn Tool-Using Agents](#chapter-18) · [Contents](#contents) · [Next: Pretraining, Self-Training, Reinforcement Learning, and Distillation](#chapter-20)

---

<a id="chapter-20"></a>

<a id="chapter-20--chapter-20-pretraining-self-training-reinforcement-learning-and-distillation"></a>

# Chapter 20 Pretraining, Self-Training, Reinforcement Learning, and Distillation

> This chapter builds on the likelihood and policy-gradient objectives in Chapter 11, the KL analysis in Chapter 12, and the group baselines in Chapter 15. We examine the complete training process by writing down the objective at each stage: when a model imitates data, when it optimizes its sampled behavior, when a student learns from a teacher, and how RL-trained specialists are consolidated into one model. Optional research on RL-derived text prediction is separated in Appendix E.

<a id="chapter-20--201-motivating-question-what-does-a-training-stage-name-tell-us"></a>

## 20.1 Motivating question: What does a training-stage name tell us?

Consider three operations. We can keep successful routes and apply supervised fine-tuning. We can sample routes and use success rewards in a policy gradient. We can also let a student visit a prefix and ask an RL-trained teacher for a distribution over its next action. All three may appear in one language-model project, but their optimization variables and gradient paths differ.

Two descriptions are useful. A project has stages such as pretraining, continued pretraining, SFT, post-training, and distillation. Its mathematical updates may use maximum likelihood, reward-weighted likelihood, preference losses, policy gradients, or distribution matching. One stage can combine several mechanisms, and one mechanism can appear at several stages.

Initialization is another separate choice. Training from random parameters, continuing an existing base model, and starting from a model that already reasons well are different experiments. Actual model reports document different combinations of initialization, data, rewards, and transfer stages. Those dependencies, rather than the stage name alone, determine the learning problem. [8,11–15]

<a id="chapter-20--202-how-filtering-creates-a-new-training-distribution"></a>

## 20.2 How filtering creates a new training distribution

<a id="chapter-20--2021-the-acceptance-function"></a>

### 20.2.1 The acceptance function

Fix an input $`x`$. Generate $`y`$ using $`\pi_{\mathrm{old}}`$, and accept it with probability $`a(x,y)\in[0,1]`$. The acceptance rate is

```math
Z(x)=\sum_y\pi_{\mathrm{old}}(y\mid x)a(x,y).
\qquad\text{(20.1)}
```

If $`Z(x)>0`$, the conditional distribution of accepted responses is

```math
q(y\mid x,\mathrm{accept})=
\frac{\pi_{\mathrm{old}}(y\mid x)a(x,y)}{Z(x)}.
\qquad\text{(20.2)}
```

This is the conditional-probability formula. The numerator is the probability of generating $`y`$ and accepting it; the denominator is the probability of acceptance. For a binary correctness verifier, one can take $`a(x,y)=R(x,y)`$.

Now apply SFT to accepted responses. Use the sum of token log probabilities for each complete response, without an additional response-length divisor. The ideal population loss is

```math
\mathcal L_{\mathrm{accepted}}(\theta)
=-\mathbb E_{y\sim q}\log\pi_\theta(y\mid x)
=H(q)+D_{\mathrm{KL}}(q\Vert\pi_\theta).
\qquad\text{(20.3)}
```

With adequate model capacity and exact optimization, the new policy approaches $`q`$. If acceptance means true binary success, $`q`$ assigns mass only to successful responses. This explains the improvement in the ideal filtering problem. A general acceptance function need not have this property: one that rewards formatting while overlooking correctness may reduce actual success.

The accepted distribution also inherits the old policy's support restriction. A solution that the old policy never generates cannot appear through filtering alone.

<a id="chapter-20--example-201-conditioning-the-grid-policy-on-success"></a>

### Example 20.1: Conditioning the grid policy on success

Use the three Chapter 11 responses, with old probabilities $`(0.5,0.25,0.25)`$ and binary rewards $`(1,1,0)`$. The acceptance rate is $`Z=0.75`$, giving

```math
q=(2/3,\ 1/3,\ 0).
\qquad\text{(20.4)}
```

Exact imitation would raise success to one while retaining the original $`2:1`$ ratio between the two successful routes. A success label supplies no preference between them. A finite-logit softmax can approach, but cannot attain, the exact zero in (20.4).

If $`Z(x)=0`$ for a task, filtering produces no examples for it. If accepted responses from all tasks are pooled directly, high-acceptance tasks can contribute more examples. Per-task quotas, reweighting, and additional exploration define different training distributions.

<a id="chapter-20--2022-the-local-connection-to-policy-gradients"></a>

### 20.2.2 The local connection to policy gradients

For a fixed input, write $`J(\theta)=\mathbb E_{y\sim\pi_\theta}[R(x,y)]`$. Freeze a sampling snapshot and define

```math
F(\theta;\theta_{\mathrm{old}})
=\mathbb E_{y\sim\pi_{\mathrm{old}}}
[R(x,y)\log\pi_\theta(y\mid x)].
\qquad\text{(20.5)}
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
\qquad\text{(20.6)}
```

In the grid example, the ascent gradient of accepted-data log likelihood with respect to the three softmax logits is $`q-\pi_{\mathrm{old}}=(1/6,1/12,-1/4)`$. The reward gradient is $`(1/8,1/16,-3/16)`$; dividing it by $`Z=3/4`$ gives exactly the accepted-data gradient. This verifies the stated scale without identifying the two loss values.

This equality holds at the sampling snapshot. After several epochs on fixed samples, the sampling distribution has not followed the new parameters. The equality cannot be extended automatically to the entire optimization trajectory.

<a id="chapter-20--203-star-and-rest-feeding-generated-data-into-the-next-iteration"></a>

## 20.3 STaR and ReST: Feeding generated data into the next iteration

The question now is what repeated generate–filter–fit steps improve. We first derive a single-task lower bound, then distinguish task averaging from pooling accepted data. Initialization and validation specify how the idealized cycle is implemented.

STaR generates rationales and answers, retains trajectories with correct answers, and fine-tunes on them. For initially incorrect answers, its original procedure also attempts to generate a rationale while conditioning on the known correct answer. This rationalization step uses additional answer information and should be recorded explicitly. [1]

ReST separates generation from improvement. [10] $`\mathrm{ReST}^{\mathrm{EM}}`$ develops an expectation-maximization interpretation of this alternating structure. [2] We derive a simple conditional-acceptance version to make the normalization visible.

Let $`O=1`$ mean that a response is accepted, with probability $`a(x,y)`$. Consider

```math
\log P_\theta(O=1\mid x)
=\log\sum_y\pi_\theta(y\mid x)a(x,y).
\qquad\text{(20.7)}
```

For a distribution $`q(y\mid x)`$ covering the relevant accepted support, Jensen's inequality gives

```math
\begin{aligned}
\log P_\theta(O=1\mid x)
&=\log\mathbb E_q\left[
\frac{\pi_\theta(y\mid x)a(x,y)}{q(y\mid x)}\right]\\
&\geq\mathbb E_q\left[
\log\pi_\theta(y\mid x)+\log a(x,y)-\log q(y\mid x)\right].
\end{aligned}
\qquad\text{(20.8)}
```

With binary acceptance, $`q`$ places mass only on accepted responses, so it does not average $`\log0`$. The E-step sets $`q`$ to the accepted posterior (20.2) under the old policy. The M-step fixes $`q`$ and maximizes $`\mathbb E_q\log\pi_\theta`$. Thus, generation, filtering, and supervised updating arise from the bound. With changing support, the bound remains useful but the displayed equality requires care; the full-support softmax setting avoids that issue on finite accepted outcomes.

Why choose that posterior in the E-step? Denote the right-hand side of (20.8) by $`\mathcal B(\theta,q)`$ and the accepted posterior under the current policy by $`q_\theta`$. For compatible support and $`Z_\theta(x)>0`$,

```math
\log Z_\theta(x)-\mathcal B(\theta,q)
=\mathbb E_q\log\frac{q(y\mid x)}{q_\theta(y\mid x)}
=D_{\mathrm{KL}}(q\Vert q_\theta)\geq0.
```

Taking $`q=q_{\mathrm{old}}`$ makes the bound tight at the old policy. Increasing this bound with fixed $`q`$ in the M-step therefore raises a lower bound that started at the old log acceptance rate. This is the mathematical link between the two steps.

An ideal EM improvement argument requires appropriately exact or improving steps. Real procedures use finite samples, imperfect filters, limited optimization, and shared parameters. Their task weights also depend on data aggregation. These differences prevent an unconditional claim that every SFT iteration improves global success.

For a fixed task distribution $`\mathcal D`$, averaging (20.7) gives an M-step of the form

```math
\max_\theta\ \mathbb E_{x\sim\mathcal D}\left[
\frac1{Z_{\mathrm{old}}(x)}
\mathbb E_{y\sim\pi_{\mathrm{old}}(\cdot\mid x)}
[a(x,y)\log\pi_\theta(y\mid x)]\right].
\qquad\text{(20.8a)}
```

The outer objective is $`\mathbb E_x[\log Z_\theta(x)]`$, which differs from average success $`\mathbb E_x[Z_\theta(x)]`$. Suppose two equally weighted tasks change their success probabilities from $`(0.9,0.1)`$ to $`(0.5,0.25)`$. Average log success rises from $`\tfrac12\log0.09`$ to $`\tfrac12\log0.125`$, while average success falls from $`0.5`$ to $`0.375`$. This example compares objectives; it does not claim that an EM update must follow that path. For a single task with $`Z>0`$, monotonicity of the logarithm makes the two objectives equivalent. Shared parameters and multiple tasks require the distinction.

Directly pooling accepted examples produces an input marginal proportional to $`\mathcal D(x)Z_{\mathrm{old}}(x)`$. This is another weighting scheme. Agreement of a single-task optimum does not justify dropping these task weights. $`\mathrm{ReST}^{\mathrm{EM}}`$'s reward-weighted training should be interpreted using its actual data aggregation, rather than identified unconditionally with fixed-task-weight conditional EM.

The paper also makes a specific initialization choice: each improvement round fine-tunes the base pretrained model to limit task-specific overfitting. [2, Section 3] The following teaching algorithm permits either that choice or continued updates from the preceding round.

<a id="chapter-20--algorithm-201-generate-filter-and-retrain"></a>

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

<a id="chapter-20--204-distillation-learning-a-teachers-behavior"></a>

## 20.4 Distillation: Learning a teacher's behavior

<a id="chapter-20--2041-distilling-complete-responses"></a>

### 20.4.1 Distilling complete responses

Let $`\pi_T`$ be a teacher and $`\pi_\theta`$ a student, initially using the same response tokenization and ending convention. Sampling complete responses from the teacher and training the student to imitate them gives

```math
\mathcal L_{\mathrm{seqKD}}
=-\mathbb E_x\mathbb E_{y\sim\pi_T(\cdot\mid x)}
\log\pi_\theta(y\mid x).
\qquad\text{(20.9)}
```

At fixed $`x`$, this differs from $`D_{\mathrm{KL}}(\pi_T\Vert\pi_\theta)`$ only by the teacher entropy. Kim and Rush formulate this sequence-level distillation objective; their practical method uses a beam-search approximation to the teacher's mode. [9] Equation (20.9) describes the population objective or sampling version. Selecting a decoded mode is a further approximation with a different generated-data distribution.

Different tokenizers require an explicit common sample space. Let a fixed map $`m`$ decode a teacher token sequence $`y_T`$ and retokenize its text for the student, with a specified ending convention. The distribution to imitate on student sequences is then

```math
q_{T\to S}(y_S\mid x)
=\sum_{y_T:\,m(y_T)=y_S}\pi_T(y_T\mid x).
```

The cross-entropy identity now uses $`D_{\mathrm{KL}}(q_{T\to S}\Vert\pi_\theta)`$. Several teacher token sequences may map to the same student sequence, so their probabilities add. Ordinary text-based distillation can use these retokenized examples without access to teacher logits; it does not directly compare probabilities of token IDs from different vocabularies.

Teacher responses can include reasoning, tool calls, or verified answers. If they are filtered, the student fits the teacher's accepted conditional distribution. A student can therefore learn behavior acquired by an RL-trained teacher while receiving only supervised updates itself. The DeepSeek-R1 distillation experiments illustrate this distinction. [8] A student's reasoning ability does not establish that it underwent the teacher's RL procedure.

<a id="chapter-20--2042-distilling-token-distributions"></a>

### 20.4.2 Distilling token distributions

When teacher and student share an action vocabulary and the teacher distribution is available at a prefix $`s`$, a token-level objective is

```math
D_{\mathrm{KL}}(\pi_T(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s))
=\sum_a\pi_T(a\mid s)
\log\frac{\pi_T(a\mid s)}{\pi_\theta(a\mid s)}.
\qquad\text{(20.10)}
```

The teacher supplies information about several possible tokens rather than only one discrete label. Temperature distillation scales the logits before forming these distributions. The teacher and student temperatures and the loss-scaling convention must be stated. [6]

Reversing the direction to $`D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T)`$ weights discrepancies under the student's distribution. With limited student capacity or a multimodal teacher, the two directions can yield different solutions. Always identify the two distributions explicitly when using the terms forward and reverse KL.

---

**Further discussion: When does token matching equal sequence matching?**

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

The final expectation uses the teacher's unnormalized probability of reaching a nonterminated prefix at step $`t`$, as in Appendix A. It includes an actually generated EOS and uses a common ending convention. This identity follows directly by conditioning each term on its prefix. It requires matching support and uses a sum over positions. Averaging each response by its random length, using student prefixes, or selecting only a teacher's beam-search output changes this expression. These choices may be useful, but their objectives should be named separately.

---

<a id="chapter-20--2043-on-policy-distillation-sampling-and-differentiation"></a>

### 20.4.3 On-policy distillation: Sampling and differentiation

A deployed student encounters its own prefixes. Teacher-only prefix data may not cover states reached after the student's mistakes. GKD lets a student generate responses and queries the teacher at those prefixes. [7]

A teaching expression for the fully student-generated case is

```math
\widehat{\mathcal L}_{\mathrm{GKD}}
=\frac1B\sum_{i=1}^{B}\frac1{T_i}\sum_{t=1}^{T_i}
D\bigl(\pi_T(\cdot\mid s_{i,t}),\pi_\theta(\cdot\mid s_{i,t})\bigr).
\qquad\text{(20.11)}
```

Here $`B`$ is the number of student-generated responses, $`T_i`$ their valid lengths, and $`s_{i,t}`$ their prefixes. This convention gives equal weight to responses and averages positions within each response. General GKD also allows a mixture of student-generated sequences and fixed teacher-generated or ground-truth sequences; (20.11) uses a student-data fraction of one. During an update, the sampled prefixes are treated as fixed data and the local divergence is differentiated. This differentiation convention also applies to the mixture. “On-policy” describes where the prefixes came from. It does not automatically introduce a REINFORCE term for their generation probability. The GKD paper explicitly distinguishes its update from backpropagating through the sampling process. [7, Section 3.1]

If the objective is instead written as $`\mathbb E_{s\sim d_{\pi_\theta}}[D_s(\theta)]`$ and its complete derivative is desired, the parameter dependence of $`d_{\pi_\theta}`$ must also be handled. Fixed-prefix updates follow a different differentiation convention. Chapter 19's distinction between behavior and target distributions remains relevant.

<a id="chapter-20--2044-consolidating-rl-trained-specialists-with-on-policy-distillation"></a>

### 20.4.4 Consolidating RL-trained specialists with on-policy distillation

Suppose one expert solves navigation tasks and another uses a query tool well. We want one student that can do both. Sampling only successful teacher responses supplies demonstrations, but gives little supervision at prefixes produced by the student's own mistakes. On-policy distillation instead lets the student act and asks the relevant teacher how it would distribute probability at those same prefixes.

This mechanism now has direct model-training evidence. DeepSeek-V4 uses full-vocabulary reverse-KL distillation; Kimi K3 and MiniMax M4 disclose sampled-token teacher/student log-ratio signals within their training procedures. [11–13] These are different estimators and implementations of a related goal. Distillation in this setting consolidates specialists into a general model; it need not reduce parameter count.

Fix a prefix $`s`$, a frozen teacher distribution $`q(a\mid s)`$, and a student $`p_\theta(a\mid s)`$ with compatible vocabulary and support. The local reverse-KL loss and its gradient are

```math
\begin{aligned}
\ell_s(\theta)&=\sum_a p_\theta(a\mid s)
\log\frac{p_\theta(a\mid s)}{q(a\mid s)},\\
\nabla_\theta\ell_s
&=\mathbb E_{a\sim p_\theta}
\left[\log\frac{p_\theta(a\mid s)}{q(a\mid s)}
\nabla_\theta\log p_\theta(a\mid s)\right].
\end{aligned}
\qquad\text{(20.23)}
```

The derivative initially contains an additional $`1`$ in the coefficient. It cancels because $`\sum_a\nabla_\theta p_\theta(a\mid s)=0`$. Therefore, at the sampling snapshot, ascending with detached coefficient

```math
a_{\mathrm{KD}}(s,a)=
\mathrm{sg}\!\left[
\log q(a\mid s)-\log p_{\mathrm{old}}(a\mid s)\right]
\qquad\text{(20.24)}
```

has the negative expected local-KL gradient. This is a fixed-prefix, on-policy statement with no clipping. It does not differentiate the student's state-visitation distribution, and a token-local coefficient is not automatically the reward-to-go gradient of a full sequence objective. The distinction in Section 20.4.3 still applies.

**Example 20.3: Learning at a student's mistaken prefix.** After an unnecessary query, let the student assign $`(0.5,0.5)`$ to “move toward the goal” and “query again,” while a teacher assigns $`(0.8,0.2)`$. The two coefficients are $`\log(1.6)\approx0.4700`$ and $`\log(0.4)\approx-0.9163`$. If $`\alpha`$ is the student's binary logit, the expected ascent update at $`p=1/2`$ is

```math
\mathbb E[a_{\mathrm{KD}}\nabla_\alpha\log p_\alpha]
=\frac14\log4\approx0.3466.
\qquad\text{(20.25)}
```

The student learns to stop repeating the query even though this prefix need not occur in the teacher's own demonstrations. If the teacher is unreliable at that prefix, the same mechanism transfers its error.

For several experts, let $`d`$ denote a task domain and $`e`$ an optional effort level. Select a teacher $`q_{d,e}`$ using the declared task mixture. A fixed-prefix teaching objective is

```math
\mathcal L_{\mathrm{local}}(\theta)
=\mathbb E_{(d,e,x),\,s\sim d_{\pi_{\mathrm{old}}}}
\left[D_{\mathrm{KL}}\!\left(
\pi_\theta(\cdot\mid s,e)\Vert q_{d,e}(\cdot\mid s)
\right)\right].
\qquad\text{(20.26)}
```

Here $`d_{\pi_{\mathrm{old}}}`$ is a frozen prefix distribution with an explicitly chosen weighting over positions. Routing teachers by domain avoids requiring a coding expert to supervise an unrelated task. Averaging reverse KLs to several teachers at the *same* prefix instead favors a normalized geometric combination of their probabilities; matching an arithmetic mixture defines a different objective. Neither operation means averaging model weights.

An implementable teaching loop is:

    Freeze the current student snapshot and the chosen domain/effort teachers.
    Sample tasks from the stated domain mixture.
    Let the student generate actions and receive actual environment observations.
    Query the assigned teacher at the same observable prefixes.
    Compute full-vocabulary local KL, or detached sampled-token log-ratio signals.
    If using clipping, stale-data correction, or token averaging, state those choices.
    Update only the student on trainable action tokens; then refresh its snapshot.
    Evaluate each domain, effort budget, and the consolidated model independently.

The unclipped calculation (20.23) is the mathematical reference. Production clipping limits extreme signals but changes that gradient; local importance weights do not fully correct a changed distribution of prefixes. Teacher scoring also consumes compute, and access to only text completions cannot supply arbitrary token distributions. Long trajectories may reach states outside the teacher's competence. These limitations explain why teacher selection, rollout freshness, horizon, masks, and independent evaluation are part of the method, alongside the KL direction.

<a id="chapter-20--205-conventional-pretraining-and-the-boundary-of-rl-derived-text-objectives"></a>

## 20.5 Conventional pretraining and the boundary of RL-derived text objectives

Conventional pretraining supplies the initial distribution from which later rollouts are drawn. Its next-token likelihood objective was derived in Section 11.4. SFT changes the examples and the scored positions; filtered SFT changes their distribution according to (20.2). None of these changes alone introduces a score-function reward update. Even an excellent verifier cannot reinforce a useful behavior that the initial policy never samples. Conversely, preserving useful language behavior may require an auxiliary likelihood loss during post-training. InstructGPT's PPO-ptx experiments provide a concrete example of mixing pretraining gradients with RL updates. [14, Section 3.1]

For a textbook mixture with fixed data and a parameter-independent reward, use the nonnegative likelihood weight $`\alpha_{\mathrm{ptx}}`$ from (13.20):

```math
\mathcal J_{\mathrm{mix}}(\theta)
=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]
-\beta\,\mathbb E_x D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})
+\alpha_{\mathrm{ptx}}\,\mathbb E_{(u,v)\sim\mathcal D_{\mathrm{text}}}
\log\pi_\theta(v\mid u).
\qquad\text{(20.27)}
```

The first term uses model-generated actions; the last uses data-provided targets. Their gradients add, but their sampling distributions and purposes remain distinct. The coefficient, data mixture, and reference are choices, rather than consequences of the phrase “RL fine-tuning.” This expression illustrates the mechanism; it is not an exact reconstruction of every production objective.

RPT, Quiet-STaR, and RLP instead construct rewards from prediction of ordinary text. Their mathematical distinctions remain useful, but the reviewed evidence does not justify teaching them as required stages of influential-model training. [3–5] The retained derivations and their initialization limitations are in [Appendix E](#research-extension). A claim that such an objective improves a continued-training experiment must be separated from a claim that it replaces next-token pretraining from random initialization.

<a id="chapter-20--206-a-disclosed-end-to-end-case-deepseek-r1"></a>

## 20.6 A disclosed end-to-end case: DeepSeek-R1

Why alternate supervised and reinforcement updates if both can improve answers? A disclosed pipeline lets us track which model supplies data and which checkpoint receives each update. DeepSeek-R1 provides such a case; the following is a compact reconstruction of its reported dependencies, not a universal stage order. [8, Section 3 and Appendix B.3]

| Stage | Starting point and data source | Update and feedback | Link to the mathematical development |
|---|---|---|---|
| Cold start | DeepSeek-V3-Base and curated long-reasoning demonstrations | Supervised token likelihood | 11.4: data targets and action masks |
| Reasoning RL | Cold-start checkpoint and sampled responses to verifiable tasks | GRPO with rule-based correctness/format feedback and stated auxiliary rewards | 15–17: relative rewards, sampling, and verifier limits |
| Rejection sampling and SFT | Useful reasoning outputs from the RL checkpoint, combined with non-reasoning data | Curate demonstrations, then train the base model on the combined data | 20.2: acceptance changes response and task distributions |
| Final RL | The resulting SFT checkpoint and a broader task mixture | Verifiable feedback for reasoning; learned feedback for general helpfulness and safety | 12, 15, 17: different rewards can share a policy-update interface |
| Distilled smaller models | The same curated reasoning/non-reasoning SFT mixture and the designated Qwen/Llama starting checkpoints | Supervised fine-tuning in the reported distillation experiments | 20.4.1: the teacher's RL does not imply student RL |

The distilled students reuse the curated approximately 800k-example mixture: its reasoning portion comes from the first-stage RL checkpoint, while its non-reasoning portion includes generated and reused DeepSeek-V3 SFT data. Their starting checkpoints are not uniformly base models: the 70B student starts from Llama-3.3-70B-Instruct. [8, Appendices B.3.3 and B.4.3]

The third row matters: it is possible to collect data with one checkpoint and initialize the next supervised model from another. Continuing to optimize the RL checkpoint and retraining a base checkpoint on its selected outputs are different procedures.

<a id="chapter-20--a-grid-calculation-of-the-phase-transition"></a>

### A grid calculation of the phase transition

Suppose a reasoning expert generates the three routes with probabilities $`(0.5,0.25,0.25)`$ and binary correctness $`(1,1,0)`$. Rejection sampling yields $`(2/3,1/3,0)`$, as in Example 20.1. A different checkpoint trained on these outputs can acquire that preference between observed routes without executing a reward-gradient update. If the final RL stage gives successful routes scores $`(1,0.8)`$ because the second has an extra cost, the on-policy gradient at probabilities $`(2/3,1/3)`$ is

```math
g=\left(\frac23\left(1-\frac{14}{15}\right),
\frac13\left(\frac45-\frac{14}{15}\right)\right)
=\left(\frac{2}{45},-\frac{2}{45}\right).
\qquad\text{(20.28)}
```

This calculation uses a two-route policy after ideal filtering and ignores KL to isolate the reward effect. Success-only imitation preserves the sampled $`2:1`$ ratio; subsequent cost-sensitive RL can change it. It does not prove that the real pipeline needs every stage or that every final RL update improves held-out quality.

<a id="chapter-20--what-would-establish-a-stages-contribution"></a>

### What would establish a stage's contribution?

A model report establishes which stages its authors used. It does not, by itself, identify the causal contribution of each stage. A controlled comparison should fix the initial checkpoint, task pool, generation budget, verifier, and final evaluation, then compare filtered SFT, direct RL, and their combination. If task difficulty is re-filtered separately for each starting model, the intervention changes both initialization and data. If a stronger teacher supplies new demonstrations, their generation cost belongs to the pipeline budget.

Other important models use different dependencies. Qwen3 documents long-CoT cold start, reasoning RL, thinking-mode fusion, and general RL, with separate teacher-transfer paths for smaller models. [15, Sections 4–5] DeepSeek-V4 replaces its predecessor's final mixed-RL consolidation with multi-teacher OPD after specialist training; Kimi K3 and MiniMax M4 also disclose specialist-to-generalist OPD. [11–13] Section 20.4 explains the distribution-matching principle behind that change. These cases justify teaching a set of composable operations rather than prescribing “SFT, then DPO, then RL” for every model.

<a id="chapter-20--207-connecting-training-computation-and-inference-computation"></a>

## 20.7 Connecting training computation and inference computation

Best-of-N, tree search, and repeated verification can improve the selected answer without changing model weights; Chapter 17 develops these methods. To affect future single-sample behavior, their results must enter training. Successful search outputs can become demonstrations, comparisons can produce preference pairs, or rewards can train the generating policy.

A common cycle is

```math
\text{generation and search}
\longrightarrow\text{verification or comparison}
\longrightarrow\text{training-signal construction}
\longrightarrow\text{model update}
\longrightarrow\text{evaluation}.
\qquad\text{(20.22)}
```

Each step can discard useful information. Keeping only a best answer loses failure patterns. A binary success label loses cost information. Teacher data can transfer teacher blind spots. Using one verifier for both selection and evaluation can conceal verifier overfitting.

<a id="chapter-20--algorithm-202-an-explicit-training-cycle"></a>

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

<a id="chapter-20--208-questions-and-answers"></a>

## 20.8 Questions and answers

**Does training on self-generated data always count as reinforcement learning?**

Identify the feedback and update. Unscored generated data can train a likelihood objective; reward-filtered data can train weighted imitation; expected reward can be optimized by a policy gradient. Self-generation identifies the data source alone.

**If successful answers can be used for SFT, why use policy gradients?**

Filtering and weighted imitation have support and data-weighting restrictions. Policy gradients directly accommodate relative rewards, negative advantages, multi-step costs, and changing on-policy sampling. They also incur variance and stability costs. The appropriate choice depends on matched task and compute comparisons.

**Does a text-derived reward eliminate labels?**

Additional human preference annotations may be unnecessary, but the original text still supplies target information. Future text used for scoring must remain hidden from the acting policy. Corpus quality, leakage, and domain bias still matter.

**Does specialist consolidation require a smaller student?**

No. Its purpose can be to combine domain or effort specialists in one general model. The key distinction is whether teacher outputs supply fixed demonstrations or teacher probabilities supervise prefixes visited by the student. Either procedure still inherits limits of teacher competence and data coverage.

**Can a model trained with thoughts omit them at deployment and retain the gains?**

That depends on transfer to no-thought inputs, any additional distillation, and the inference protocol. Evaluate thought-enabled and no-thought settings separately; the training objective alone does not answer this empirical question.

<a id="chapter-20--209-exercises-and-solutions"></a>

## 20.9 Exercises and solutions

**Exercise 20.1.** Apply acceptance probabilities $`(1,0.5,0)`$ to response probabilities $`(0.5,0.25,0.25)`$. Find the acceptance rate and accepted distribution.

**Solution.** $`Z=0.5+0.125=0.625`$, and the accepted distribution is $`(0.8,0.2,0)`$. Filtering changes the ratio between the two successful routes.

**Exercise 20.2.** Tasks A and B are initially equally common, with acceptance rates $`0.8`$ and $`0.2`$. Each receives the same number of generation attempts. What are their proportions in pooled accepted data?

**Solution.** The unnormalized masses are $`(0.4,0.1)`$, hence proportions $`(0.8,0.2)`$. Filtering changes the task marginal too.

**Exercise 20.3.** At one fixed prefix, two equally weighted teachers have distributions $`(0.8,0.2)`$ and $`(0.2,0.8)`$. Find the student minimizing their average reverse KL. Does this justify querying every domain expert for every task?

**Solution.** The unnormalized geometric combination is $`(0.4,0.4)`$, hence the optimum is $`(0.5,0.5)`$. The teachers disagree and consolidation at this prefix removes each one's preference. Domain routing instead uses the expert appropriate to the task; it is a separate objective, not a consequence of this calculation.

**Exercise 20.4.** In Example 20.3, clip each distillation coefficient to $`[-0.5,0.5]`$. Does the expected binary-logit update still equal the negative local reverse-KL gradient?

**Solution.** The coefficients become approximately $`(0.4700,-0.5)`$, giving $`0.25(0.4700+0.5)=0.2425`$, rather than $`0.3466`$. Clipping preserves the direction in this example but changes the gradient. A shared direction here is not a general unbiasedness result.

**Exercise 20.5.** Someone calls on-policy distillation “full gradient descent on KL averaged over the visited-state distribution.” What must be checked?

**Solution.** Determine whether the update differentiates the visited-state distribution or only a local KL on fixed generated prefixes. Also check the sampling snapshot, whether the teacher is frozen, divergence direction, length weighting, and temperature.

<a id="chapter-20--references"></a>

## References

The conditional-acceptance derivations, task-weighting counterexample, local distillation gradients, and grid calculations are independent teaching analyses. Model reports support only the disclosed training dependencies; exact production objectives may include additional mechanisms. The RPT/Quiet-STaR/RLP derivations and their source limitations are retained in Appendix E. Adoption evidence was checked on 2026-12-14 (Australia/Sydney).

1. Eric Zelikman, Yuhuai Wu, Jesse Mu, and Noah D. Goodman. **STaR: Bootstrapping Reasoning With Reasoning.** NeurIPS 2022; arXiv:2203.14465v2, 20 May 2022. Generation, rationalization using known answers, and filtered fine-tuning. [Paper](https://arxiv.org/abs/2203.14465v2).
2. Avi Singh et al. **Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models.** TMLR 2024; arXiv:2312.06585v4, 18 April 2024. Section 3 and Algorithm 1 define $`\mathrm{ReST}^{\mathrm{EM}}`$; its improvement rounds initialize from the base model. [Paper](https://arxiv.org/html/2312.06585v4).
3. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1, 9 June 2025. Section 3 and equation (3) define prefix-matching rewards; Section 3.3 specifies the starting model and corpus. [Paper](https://arxiv.org/html/2506.08007v1).
4. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2, 18 March 2024. Sections 4.3–4.4 cover prediction mixing, rationale-policy feedback, the additional likelihood loss, and negative-reward suppression. [Paper](https://arxiv.org/html/2403.09629v2).
5. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 camera-ready; arXiv:2510.01265v2, 1 March 2026. Section 2, equations (5)–(8), and Algorithm 1 support the specified reward and update. The independent analyses of shared-parameter differentiation and baseline cancellation appear in [Appendix E, Sections E.2.3–E.2.4](#research-extension--e23-shared-parameters-require-a-precise-derivative). [Paper](https://arxiv.org/html/2510.01265v2).
6. Geoffrey Hinton, Oriol Vinyals, and Jeff Dean. **Distilling the Knowledge in a Neural Network.** arXiv:1503.02531v1, 9 March 2015. Soft targets and temperature-based distillation. [Paper](https://arxiv.org/abs/1503.02531v1).
7. Rishabh Agarwal et al. **On-policy Distillation of Language Models: Learning from Self-Generated Mistakes.** ICLR 2024; arXiv:2306.13649v3, 17 January 2024. Section 3 and Algorithm 1 explain student-generated prefixes and generalized distillation. [Paper](https://arxiv.org/html/2306.13649v3).
8. DeepSeek-AI et al. **DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning.** Nature 2025; the checked expanded report is arXiv:2501.12948v2, 4 January 2026. Appendices B.3.3 and B.4.3 specify the reused SFT mixture and student starting checkpoints. [Published article](https://www.nature.com/articles/s41586-025-09422-z); [versioned report](https://arxiv.org/html/2501.12948v2).
9. Yoon Kim and Alexander M. Rush. **Sequence-Level Knowledge Distillation.** EMNLP 2016, pp. 1317–1327. Section 3.2 gives the sequence-distribution objective and its beam-search-mode approximation. [Proceedings](https://aclanthology.org/D16-1139/); [paper](https://aclanthology.org/D16-1139.pdf).
10. Caglar Gulcehre et al. **Reinforced Self-Training (ReST) for Language Modeling.** arXiv:2308.08998v2, 21 August 2023. The original generation/improvement framework. [Paper](https://arxiv.org/abs/2308.08998v2).

11. DeepSeek-AI. **DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence.** Official technical report, arXiv:2606.19348v1. Sections 5.1.1–5.1.2 disclose specialist SFT/GRPO and multi-teacher reverse-KL OPD; Section 5.2.2 describes full-vocabulary teacher scoring. [Report](https://arxiv.org/html/2606.19348v1).
12. Kimi Team. **Kimi K3: Open Frontier Intelligence.** Official technical report, arXiv:2607.24653v2. Sections 4.1.2–4.1.3 and equation (15) disclose domain/effort experts and detached, clipped sampled-token distillation feedback. [Report](https://arxiv.org/html/2607.24653v2).
13. MiniMax. **Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4.** Official engineering article, 4 December 2026. “RL and MOPD,” “Expert RL,” and “MOPD Consolidation” distinguish expert training from student consolidation and give the sampled-token feedback. [Article](https://www.minimax.io/blog/forge-v2).
14. Long Ouyang et al. **Training Language Models to Follow Instructions with Human Feedback.** NeurIPS 2022. Section 3.1 describes PPO and the auxiliary pretraining-gradient PPO-ptx variant. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html).
15. Qwen Team. **Qwen3 Technical Report.** arXiv:2505.09388v1. Sections 4–5 distinguish the four-stage flagship recipe from strong-to-weak distillation. [Report](https://arxiv.org/html/2505.09388v1).

---

[Previous: Behavior Policies, Asynchronous Sampling, and Training Systems](#chapter-19) · [Contents](#contents) · [Next: Experiments and Evaluation](#chapter-21)

---

<a id="chapter-21"></a>

<a id="chapter-21--chapter-21-from-hand-calculations-to-credible-experimental-conclusions"></a>

# Chapter 21 From Hand Calculations to Credible Experimental Conclusions

> This chapter organizes the preceding formulas into reproducible small experiments and then considers the evaluation of actual language models. We will distinguish mathematical identities, properties of estimators, optimization results in finite models, and empirical claims about large models. We will also learn to design comparisons that change one mechanism at a time.

<a id="chapter-21--211-motivating-question-what-does-an-increasing-reward-show"></a>

## 21.1 Motivating question: What does an increasing reward show?

Suppose that training raises the mean reward from 0.5 to 0.8. What have we learned? Before answering, we need to know whether the tasks became easier, the verifier became more permissive, the answers used more computation, or the sampling policy changed. We also need to check performance on independent test data.

A mathematical result has specified conditions. For example, a leave-one-out baseline preserves an expected gradient under independent on-policy sampling. That result alone does not guarantee a particular final success rate in a complex training system. Conversely, an improvement on a large-model benchmark cannot prove that a gradient estimator is unbiased.

We begin with a small environment in which every possible outcome can be enumerated. We then introduce sampling, trajectory boundaries, and task variation. This sequence lets us identify what each experiment measures before deciding what conclusions it supports.

<a id="chapter-21--212-what-the-accompanying-experiment-does"></a>

## 21.2 What the accompanying experiment does

The supplement provides [toy_text_grid.py](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/toy_text_grid.py). It uses Python and NumPy to optimize a softmax policy over three complete responses. Matplotlib is optional and is used only for plotting. From the repository root, run:

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

The outputs are `report.json`, `training.csv`, and, when plotting is enabled, `convergence.svg`. Saved results are available in [examples/results](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/main/LLM-RL-Supplement/examples/results). The script does not download a model or call an external inference service. [6]

The experiment checks mathematical expressions and finite-policy optimization. It contains no Transformer, natural-language generalization, GPU communication, learned reward model, or realistic long response. An update on the plot is not a unit of matched computation for real training systems. The experiment therefore cannot establish that one algorithm is faster or more effective on actual LLMs.

<a id="chapter-21--213-experiment-1-kl-regularized-policy-optimization-and-population-dpo"></a>

## 21.3 Experiment 1: KL-regularized policy optimization and population DPO

The next two experiments test different claims. Here we check a common analytic optimum and the paths of two optimization procedures. Section 21.4 instead freezes a policy and checks the expectation of a gradient estimator.

<a id="chapter-21--2131-establishing-an-independently-computable-answer"></a>

### 21.3.1 Establishing an independently computable answer

Use the three grid responses from Chapter 11 and the reference probabilities

```math
\pi_{\mathrm{ref}}=(0.5,0.25,0.25).
```

To distinguish the two successful routes, this experiment deliberately uses the optimization reward $`R=(2,1,0)`$ and sets $`\beta=1`$. The original navigation-success indicator remains $`(1,1,0)`$. We record these quantities separately: a preference score and a task success rate answer different questions.

By the derivation in Chapter 12, the exact optimal policy is

```math
\pi_i^*=\frac{\pi_{\mathrm{ref},i}e^{R_i}}
{\sum_j\pi_{\mathrm{ref},j}e^{R_j}}
\approx(0.79897261,0.14696280,0.05406459).
\qquad\text{(21.1)}
```

This gives a target that can be computed without either optimization routine. We next approach it in two ways.

The first method uses the exact gradient of

```math
J(\theta)=\sum_i\pi_{\theta,i}R_i
-\beta\sum_i\pi_{\theta,i}\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}.
\qquad\text{(21.2)}
```

Let

```math
f_i=R_i-\beta\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}.
```

For softmax logits, $`\partial\pi_j/\partial\theta_i=\pi_j(\mathbf1\lbrace i=j\rbrace -\pi_i)`$. Differentiating (21.2) initially gives an additional $`-\beta`$ inside each coefficient. This constant disappears because $`\sum_j\partial\pi_j/\partial\theta_i=0`$. The resulting gradient is

```math
\frac{\partial J}{\partial\theta_i}
=\pi_{\theta,i}\left(f_i-\sum_j\pi_{\theta,j}f_j\right).
\qquad\text{(21.3)}
```

The second method constructs every unordered response pair and uses its true Bradley–Terry comparison probability $`q_{ij}=\sigma(R_i-R_j)`$. It minimizes the *population* binary cross-entropy, rather than using one randomly drawn preference label. Define

```math
\Delta_{ij}=\beta\left[
\log\frac{\pi_{\theta,i}}{\pi_{\mathrm{ref},i}}
-\log\frac{\pi_{\theta,j}}{\pi_{\mathrm{ref},j}}\right].
```

The loss for a pair is

```math
\mathcal L_{ij}
=-q_{ij}\log\sigma(\Delta_{ij})
-(1-q_{ij})\log(1-\sigma(\Delta_{ij})).
\qquad\text{(21.4)}
```

The training objective gives each of the three unordered pairs weight $`1/3`$:

```math
\mathcal L_{\mathrm{DPO}}(\theta)
=\frac13\left(\mathcal L_{AB}+\mathcal L_{AC}+\mathcal L_{BC}\right).
```

The reported learning rate applies to this mean loss. Since $`\log\pi_i-\log\pi_j=\theta_i-\theta_j`$, each pair's gradient simplifies to

```math
\nabla_\theta\mathcal L_{ij}
=\beta[\sigma(\Delta_{ij})-q_{ij}](e_i-e_j),
\qquad\text{(21.5)}
```

where $`e_i`$ is the unit vector indexed by $`i`$. Thus we can check both gradients independently of automatic differentiation. At (21.1), $`\Delta_{ij}=R_i-R_j`$, so every pair has its population-optimal predicted probability. This is the conditional relationship between KL-regularized RL and DPO established in Chapter 14 and the original DPO paper. [3]

<a id="chapter-21--2132-results-of-the-supplied-run"></a>

### 21.3.2 Results of the supplied run

| Method | $`P(y_A)`$ | $`P(y_B)`$ | $`P(y_C)`$ |
|---|---:|---:|---:|
| Closed-form optimum | 0.79897261 | 0.14696280 | 0.05406459 |
| Exact policy gradient, 3,000 updates | 0.79897261 | 0.14696280 | 0.05406459 |
| Population DPO, 3,000 updates | 0.79897261 | 0.14696280 | 0.05406459 |

Both methods use learning rate 0.3 and start from the reference policy. These numbers come from running the accompanying finite-policy script. [6]

A common optimum does not imply a common update. At initialization, (21.3) gives ascent direction $`(0.375,-0.0625,-0.3125)`$. Negating (21.5) and averaging the three pairs instead gives approximately $`(0.203952,0,-0.203952)`$. These vectors are not parallel: DPO initially leaves the second logit unchanged, while the reward objective decreases it. The identical final row tests agreement of the optima under the stated assumptions, without making the learning rate or each update an equivalent unit of progress.

![Optimization of the finite candidate policy](https://raw.githubusercontent.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/main/LLM-RL-Supplement/examples/results/convergence.svg)

The left panel compares the common KL-regularized objective. The right panel shows the $`L_1`$ distance to the closed-form solution. DPO here has a complete comparison graph, exact population preference probabilities, and a policy family that can represent the optimum. These are deliberately favorable conditions for the correspondence in Chapter 14. Sparse noisy labels, missing comparison edges, limited model capacity, or an inconsistent reward scale require a new analysis.

<a id="chapter-21--214-experiment-2-does-a-baseline-preserve-the-gradient"></a>

## 21.4 Experiment 2: Does a baseline preserve the gradient?

Restore the binary task reward $`R=(1,1,0)`$ and fix the policy at $`(0.5,0.25,0.25)`$. Chapter 11 gives the exact logit gradient

```math
g=(0.125,0.0625,-0.1875).
\qquad\text{(21.6)}
```

Take a group size of $`K=4`$ and draw responses independently. There are $`3^4=81`$ ordered groups. Write a group as $`\mathsf g=(i_1,i_2,i_3,i_4)\in\lbrace A,B,C\rbrace ^4`$, with probability $`P(\mathsf g)=\prod_{k=1}^4\pi_{i_k}`$. For advantages $`A_k(\mathsf g)`$, enumerate

```math
\widehat g(\mathsf g)=\frac14\sum_{k=1}^4
 A_k(\mathsf g)(e_{i_k}-\pi),\qquad
\mathbb E[\widehat g]=\sum_{\mathsf g\in\{A,B,C\}^4}
 P(\mathsf g)\widehat g(\mathsf g).
```

For example, $`(A,B,C,C)`$ has probability $`(1/2)(1/4)^3=1/128`$. Its rewards are $`(1,1,0,0)`$, with mean $`1/2`$ and population standard deviation $`1/2`$. Standardization gives advantages $`(1,1,-1,-1)`$, so its estimate is $`(1/4,1/4,-1/2)`$ and its contribution to the sum is $`(1/512,1/512,-1/256)`$. Repeating this calculation over all ordered groups gives the exact expectation; a large Monte Carlo run is unnecessary.

| Advantage construction | First component of expected gradient | Relationship to the true gradient |
|---|---:|---|
| True objective gradient | 0.12500000 | Reference value |
| $`R_i-\bar R`$, including the current sample | 0.09375000 | A factor of $`3/4`$ |
| Leave-one-out baseline, RLOO | 0.12500000 | Equal |
| Normalization by within-group standard deviation | 0.20562897 | Scale and weighting have changed |

The last row isolates the standardized group-advantage component associated with GRPO. It does not include PPO clipping, KL regularization, or length normalization. It is therefore not a complete GRPO trainer. The script uses the population standard deviation within each group and explicitly assigns zero advantage when that standard deviation is zero. [6]

For this one-input, binary-reward example, the standardized expected gradient has the same direction as the original gradient. With several inputs or reward levels, however, different groups can receive different scaling. Their relative contributions can change. The observation above does not establish that standardization is always equivalent to changing the learning rate.

<a id="chapter-21--how-should-we-test-a-new-baseline"></a>

### How should we test a new baseline?

First freeze the policy and input distribution. Compare the estimator's expectation with the true gradient. Separate reward randomness, sampling randomness, and changes caused by optimization. If a baseline uses information about the current action, examine its correlation with the score function. Finally, add clipping and normalization one at a time so that their effects remain identifiable.

<a id="chapter-21--215-experiment-3-termination-truncation-and-off-policy-corrections"></a>

## 21.5 Experiment 3: Termination, truncation, and off-policy corrections

<a id="chapter-21--2151-boundary-conditions-for-gae"></a>

### 21.5.1 Boundary conditions for GAE

Consider a trajectory segment with rewards $`(0,1)`$ and value estimates $`(0.4,0.7)`$. Set $`\gamma=1`$ and $`\lambda=0.9`$. These values permit a direct check of the GAE recurrence from Chapter 13. [4]

If the second step truly terminates the task, its successor value is zero. Hence

```math
\delta_2=1-0.7=0.3,\qquad
\delta_1=0+0.7-0.4=0.3,
```

```math
\widehat A_2=0.3,\qquad
\widehat A_1=0.3+0.9(0.3)=0.57.
\qquad\text{(21.7)}
```

Suppose instead that only the collection window ends. The task permits continuation, and the boundary state has bootstrap value 0.5. Then

```math
\delta_2=1+0.5-0.7=0.8,\qquad
(\widehat A_1,\widehat A_2)=(1.02,0.8).
\qquad\text{(21.8)}
```

Either result can be correct for its task definition. If the environment's token budget defines genuine termination, the terminal treatment applies. If the training system merely cuts a continuing trajectory into fragments, the continuation value applies. A single undifferentiated “timeout” flag loses this distinction.

<a id="chapter-21--2152-clipping-importance-weights-changes-the-estimate"></a>

### 21.5.2 Clipping importance weights changes the estimate

Use the two-action example in Chapter 19. The behavior policy is $`\mu=(0.8,0.2)`$, the target policy is $`\pi=(0.4,0.6)`$, and the rewards are $`(0,1)`$. Expected reward is 0.2 under the behavior policy and 0.6 under the target. Exact importance weights are $`(0.5,3)`$, giving

```math
\mathbb E_\mu\left[\frac\pi\mu R\right]
=0.8(0.5)(0)+0.2(3)(1)=0.6.
\qquad\text{(21.9)}
```

Capping these weights at one changes the unnormalized weighted mean to 0.2. The V-trace fixed-point policy is a separate object. With cap one, its mass is proportional to $`\min(\mu,\pi)=(0.4,0.2)`$, which normalizes to $`(2/3,1/3)`$. Its one-step value is $`1/3`$, not 0.2. The unnormalized clipped reward estimate and the normalized effective policy's value must not be interchanged. The fixed-point statement also carries the tabular, stationary-policy assumptions explained in Chapter 19. [5]

<a id="chapter-21--216-what-the-mathematical-checks-establish"></a>

## 21.6 What the mathematical checks establish

The supplied script performs 33 checks. They include two finite-difference gradient comparisons, stationarity at the analytic optimum, expectations of RLOO and the self-inclusive mean baseline at three group sizes, GAE boundaries, PPO clipping for both advantage signs, cancellation of a common baseline in a shared-parameter reward, and the multi-turn example's gradient. Additional checks cover baseline variance, a random-length denominator, prefix-distribution corrections, distinct acceptance objectives, and binomial enumeration for pass@k. [6]

An independent rerun for this English edition passed all 33 checks. The largest absolute error was approximately $`1.08\times10^{-10}`$ and came from numerical finite differences. This supports the internal consistency of the specific expressions and examples being checked. It does not prove convergence of every stochastic training procedure or validate production implementations of every algorithm discussed in the supplement.

A useful order of verification is:

1. Derive a finite answer independently, so that the implementation is not compared with itself.
2. Check analytic gradients by finite differences at parameters away from nondifferentiable clipping boundaries.
3. Enumerate outcomes to check an estimator's expectation, then use random experiments to investigate variance.
4. Construct deliberate failure cases involving zero probabilities, zero standard deviation, truncation, and incomplete support.
5. Carry established results to larger models while tracking the new sources of error.

<a id="chapter-21--217-reporting-success-rates-for-actual-models"></a>

## 21.7 Reporting success rates for actual models

<a id="chapter-21--2171-pass1-passk-and-answer-selection"></a>

### 21.7.1 pass@1, pass@k, and answer selection

For a fixed input, suppose each independent generation succeeds with probability $`p`$. The probability that at least one of $`k`$ generations succeeds is

```math
\mathrm{pass}@k=1-(1-p)^k.
\qquad\text{(21.10)}
```

This measures whether the candidate set contains a successful answer. A deployed system must also select an answer. If its selector cannot identify the successful candidate, the actual delivered-answer success rate can be lower. Report candidate coverage and the result of the selection procedure separately.

If $`n`$ responses are sampled for a problem and $`c`$ succeed, a commonly used estimator is [1]

```math
\widehat{\mathrm{pass}@k}
=1-\frac{\binom{n-c}{k}}{\binom nk},\qquad n\geq k.
\qquad\text{(21.11)}
```

The ratio counts the fraction of subsets of size $`k`$ containing only failures. Subtracting it from one gives the fraction containing at least one success. If $`n-c\lt k`$, the number of all-failure subsets is zero.

**Why is this an unbiased estimator of (21.10)?** Fix the problem and generation protocol. Let $`X_i`$ indicate success of response $`i`$, with $`X_1,\ldots,X_n`$ independently distributed as $`\mathrm{Bernoulli}(p)`$. For an index set $`S`$ of size $`k`$, the all-failure indicator is

```math
I_S=\prod_{i\in S}(1-X_i),\qquad
\mathbb E[I_S]=(1-p)^k.
```

Average $`I_S`$ over all $`\binom nk`$ subsets. Its observed value is exactly $`\binom{n-c}{k}/\binom nk`$. By linearity of expectation, (21.11) therefore has expectation $`1-(1-p)^k`$. The subsets overlap, but independence *between subsets* is unnecessary for this mean calculation. Independence of the original generation outcomes supplies the product expectation.

This interpretation can fail when outputs come from a search whose branches constrain one another, cross-sample deduplication, a changing policy, or a procedure that stops after success. The combinatorial expression still describes subset coverage of the observed candidate set. It does not automatically remain an unbiased estimate for $`k`$ fresh independent generations.

**Example 21.1.** For $`n=10`$, $`c=2`$, and $`k=3`$, (21.11) gives $`1-56/120\approx0.5333`$. Substituting the empirical success probability $`0.2`$ into (21.10) gives $`0.488`$. These are different finite-sample estimators.

Success probabilities also differ across problems. Compute the metric for each problem before averaging. Suppose half the problems always succeed and half always fail. Average pass@1 and average pass@2 both equal 0.5. Substituting the mean single-sample probability into (21.10) would incorrectly give pass@2 equal to 0.75.

<a id="chapter-21--2172-a-success-rate-needs-a-specified-budget"></a>

### 21.7.2 A success rate needs a specified budget

Record generations per problem, generated tokens, tool calls, verifier cost, timeouts, and total elapsed time. Different controlled comparisons answer different questions.

| Controlled quantity | Question addressed |
|---|---|
| Samples per problem | What is the success rate for the same number of attempts? |
| Total generated tokens | What quality is obtained within the same output budget? |
| Total FLOPs | How efficiently is computation used, including generation, training, and reward evaluation where applicable? |
| Elapsed time and hardware | How efficient is the complete training system in time? |
| Deployment latency or cost | What answer quality is available within the intended operating budget? |

Training compute and inference compute should be reported separately. Additional inference effort can change the comparison, and search is a resource expenditure. Snell et al. study explicit allocations of test-time compute under particular model and task conditions; their results motivate budget-aware comparisons, rather than a universal claim that test-time computation always replaces model scaling. [2]

<a id="chapter-21--2173-training-reward-verification-and-generalization"></a>

### 21.7.3 Training reward, verification, and generalization

A policy may exploit weaknesses of its training reward model or verifier. Independent evaluation should examine exact or near duplication with training data, whether the verifier covers the task requirements, and whether timeouts or formatting failures were improperly removed. Chapter 17 gives an explicit example of how verifier error changes the optimization direction.

Separate training, validation, and final test data by their roles. Use validation data to choose checkpoints, prompts, decoding budgets, hyperparameters, and the next training round, as in Chapter 20. Then freeze the selected model and inference protocol before evaluating on the final test set. Once a test result influences these choices, that data set has participated in model selection and no longer provides an untouched final evaluation. Repeated selection can favor configurations that happen to score well on the finite evaluation sample, even when those examples never enter a gradient update. Cawley and Talbot analyze this source of selection bias. [9] Report the selection procedure and its budget together with the final test results.

When comparing models, use the same test problems and consistent inference protocols where possible. Retain both models' outcomes for every problem and analyze the paired differences. Repeated generation measures generation variability. Multiple independent training runs are needed to investigate variability from training. These are different sources of uncertainty. The need to report uncertainty from finite evaluation data and training runs is also emphasized by Agarwal et al. in their analysis of deep RL evaluation. [8]

For a bootstrap over problems, resample each problem together with all its associated generations. Treating every generation as an independent new problem would discard the shared difficulty of those outputs. When reporting an interval, specify whether it represents variation in sampled problems, generated answers, or training seeds. Bootstrap resampling is a general estimation method; the choice of sampling unit must follow the question being asked. [7]

**Example 21.2: A paired comparison.** On 100 common problems, both models answer 60 correctly, only A answers 10 correctly, only B answers 20 correctly, and neither answers the remaining 10 correctly. A and B have success rates 0.70 and 0.80, with difference 0.10. Define

```math
d_x=\mathbf1\{\text{B succeeds on }x\}
-\mathbf1\{\text{A succeeds on }x\}.
```

There are 20 values of $`1`$, 10 values of $`-1`$, and 70 values of $`0`$. A paired problem bootstrap resamples complete problem records and recomputes $`\bar d`$. It should not independently resample A's and B's outcomes. Keeping the pairs preserves which problems are easy for both models and which only one can solve. If all test problems are fixed and the question concerns repeated-generation variability, fresh generations or an explicit generation model are required. A problem bootstrap addresses a different source of uncertainty.

<a id="chapter-21--2174-open-ended-answers-what-does-a-preference-win-rate-measure"></a>

### 21.7.4 Open-ended answers: What does a preference win rate measure?

For an explanation or an assistant conversation, there may be no executable correct-answer predicate. A useful evaluation compares two answers to the same held-out prompt, hides model identity, randomizes presentation order, and asks independent judges to apply a declared rubric. InstructGPT evaluates human preferences over outputs; its result is conditional on its prompt and labeler distributions. [10] Human judgment and AI judgment both require a stated evaluation protocol.

Let $`N`$ be the number of prompt-level comparisons, $`W`$ the wins of the new policy, and $`T`$ the ties. A tie-adjusted score is

```math
\widehat w=\frac{W+\tfrac12T}{N}.
\qquad\text{(21.12)}
```

For 100 prompts with 55 wins, 20 ties, and 25 losses, $`\widehat w=0.65`$. It is a score under the chosen rubric and tie convention, not a 65% probability that every claim is true. If several judges score one prompt, first specify how their judgments are aggregated, and retain that prompt as the cluster when estimating uncertainty. Report tie rate and agreement rather than hiding disagreements inside one average.

An AI judge additionally requires its model/version, rubric, visible evidence, decoding settings, and answer-order protocol. A generative judge can inspect reasoning or execute tools, as Chapter 12 explains; this does not make its assessment independent or infallible. Position, verbosity, and self-preference biases have been documented for LLM judges. [11] Reversing answer order and auditing a stratified human sample help detect such effects. Their absence on a small audit does not establish reliability on every task.

**A rubric example.** In the grid task, score (i) reaching the goal, (ii) respecting the blocked cell, and (iii) reporting tool use accurately. Suppose an answer receives $`(1,0,1)`$. The arithmetic mean is $`2/3`$, while a task definition requiring all three conditions gives zero. Averaging the criteria changes the intended objective. Keep critical failures visible alongside aggregate preference, cost, refusal behavior, and task completion. No scalar wins across all of these dimensions by definition.

<a id="chapter-21--2175-a-reward-model-needs-three-distinct-evaluations"></a>

### 21.7.5 A reward model needs three distinct evaluations

A reward model can classify stored preference pairs correctly and still rank newly generated candidates poorly. Optimizing a policy against it changes the answers it sees again. RewardBench 2 explicitly studies static reward-model evaluation in relation to candidate selection and RLHF training; reported correlations are empirical rather than guarantees. [12] The following three-layer protocol makes the distinction testable.

| Evaluation | Fixed inputs and measured result | What it cannot establish alone |
|---|---|---|
| Held-out feedback prediction | Unseen comparisons or rubric labels; agreement, calibration where probabilities are claimed, and domain-specific errors | Reliability on outputs outside this data distribution |
| Candidate selection | Fixed candidate sets, generator, and sampling budget; independently evaluated quality of the selected answer | Quality after changing the generator by RL |
| Policy optimization | Matched starting policy, task mixture, update budget, and stopping rule; independently evaluated outputs across checkpoints | Universal superiority for different policies, tasks, or budgets |

For example, compare reward models A and B on the *same* candidate sets before changing any policy. Then train from the same initial policy with each reward, while keeping generation and scoring budgets explicit. Evaluate with a separate procedure. If model A wins the static classification test but loses after optimization, examine which high-reward failures the policy discovered; do not “repair” the test by removing those outputs.

Independent evaluation must provide information beyond the training score. A renamed copy of the training judge with the same rubric, data, and blind spots offers little such information. Useful complementary checks include executable tests hidden from the policy, human assessment of sampled outputs, direct inspection of generated artifacts, and requirements that the training verifier did not measure. This is a proposed evaluation design, not a claim that one official model used every check.

Agent tasks make the distinction especially concrete. An agent may alter an artifact, a test process, or an accessible scoring file. Verify the requested end state and the integrity of the measurement, then classify task failures, tool failures, and evaluator failures separately. Anthropic's reward-hacking studies use modified training conditions to investigate these risks; their findings are not evidence that every released Claude checkpoint has the same behavior. [13]

    Freeze a policy checkpoint, task split, candidate budget, and evaluation rubric.
    Preserve all attempts, including malformed outputs and operational failures.
    Score candidates with the training reward and an independent outcome procedure.
    Examine disagreements and high-reward failures by domain.
    Compare selected answers and post-training policies under matched budgets.
    Use validation disagreements to revise training; keep final test outcomes untouched.

For multi-domain or multi-teacher training, inspect each domain and effort level in addition to the weighted aggregate. Otherwise, a larger weight on easy tasks can hide a regression in a difficult domain. The task weights in Chapter 20 are part of the interpretation of an evaluation result.

<a id="chapter-21--2176-repeated-agent-success-and-environment-reproducibility"></a>

### 21.7.6 Repeated agent success and environment reproducibility

Candidate coverage and repeated execution reliability answer different questions. Under independent, identically configured attempts with success probability $`p`$, the probability that at least one of $`k`$ attempts succeeds is $`1-(1-p)^k`$, while the probability that *all* $`k`$ attempts succeed is

```math
P(\text{all }k\text{ attempts succeed})=p^k.
\qquad\text{(21.13)}
```

At $`p=0.8`$ and $`k=5`$, these are $`0.99968`$ and $`0.32768`$. The second quantity is useful when repeated reliable execution matters. Across heterogeneous tasks, compute each task's statistic before averaging; $`(\mathbb E p)^k`$ generally differs from $`\mathbb E[p^k]`$. Shared caches, adaptive retries, or changing external services also invalidate the simple independence model.

Record the environment snapshot, tool schemas, initial files and state, reset procedure, user simulator if any, and agent harness. Compare the resulting artifacts and action traces, not only the final text. Also report turn counts, generated tokens, latency, timeout rate, and the treatment of failed infrastructure calls. A partial rollout in training is not automatically a failed task at evaluation; a deployment deadline can be genuine termination.

To measure behavioral variability, repeat generation on a fixed task/environment configuration. To measure robustness to task conditions, vary the environment in a declared way and keep that variation in the sampling unit. A training-system improvement should finally be assessed by time and total resources needed to reach a specified independent quality level, connecting the system analysis in Chapter 19 with this chapter's evaluation design.

<a id="chapter-21--218-a-course-project-with-increasing-complexity"></a>

## 21.8 A course project with increasing complexity

The following are proposed extensions. They have not been run as part of the supplied finite-candidate experiment.

<a id="chapter-21--stage-1-an-enumerable-model"></a>

### Stage 1: An enumerable model

Begin with three responses. Vary the reward, reference probabilities, $`\beta`$, preference noise, and comparison graph. Determine when the closed-form KL optimum, population DPO optimum, and finite-sample solution agree. This stage identifies changes to the objective itself.

<a id="chapter-21--stage-2-a-complete-token-prefix-tree"></a>

### Stage 2: A complete token-prefix tree

Allow longer strings of `R/D/L/U/STOP` commands generated by a softmax at each prefix. Start with separate parameters for each prefix, then introduce parameter sharing. Compare response-level REINFORCE, RLOO, and token-level value baselines. Record the true expected gradient, variance, success rate, and termination distribution.

<a id="chapter-21--stage-3-partially-observed-interaction"></a>

### Stage 3: Partially observed interaction

Add the hidden obstacle and query action from Chapter 18. Record tool costs, query frequency, and actions after the observation. Deliberately count tool observations as policy actions, or treat a collection cutoff as terminal, to construct negative controls whose errors have known predictions.

<a id="chapter-21--stage-4-an-actual-small-language-model"></a>

### Stage 4: An actual small language model

Hold the training data, verifier, budget, and evaluation protocol fixed while introducing a small autoregressive model. New issues include tokenization, format drift, long answers, generalization from incorrect prefixes, and numerical differences between training and inference. Record behavior probabilities and model versions as discussed in Chapter 19.

<a id="chapter-21--algorithm-211-an-interpretable-algorithm-comparison"></a>

### Algorithm 21.1: An interpretable algorithm comparison

```text
Fix training, validation, and final test splits, initialization, reward/verifier,
reference policy, and total budget.
Choose a comparison that changes one mechanism, such as response-length division.
Record the same sampling, updating, and evaluation fields for both conditions.
Use a small example to predict the change in weighting.
Use validation results for model and protocol selection; record the selection budget.
Freeze the selected models and protocols, then compare them on the final test set.
Report means, variability, costs, and anomalous trajectories.
Check whether the improvement persists under independent verification and a fixed budget.
Limit conclusions to the models, tasks, and sampling conditions actually tested.
```

<a id="chapter-21--219-questions-and-answers"></a>

## 21.9 Questions and answers

**What is the value of a small example if it cannot represent a real model?**

An independently known answer helps identify sign errors, changes in normalization, estimator bias, and gradient paths. Actual-model experiments address generalization and efficiency. Each experiment supplies evidence for its own question.

**The plot shows DPO and policy gradient reaching the same point. Are they always equivalent?**

The experiment deliberately satisfies population Bradley–Terry preferences, complete comparison coverage, and a realizable policy. Chapter 14 explains the differences when these assumptions fail. The plot verifies a conditional result.

**Can zero-variance GRPO groups be excluded from the compute budget because their reward advantages are zero?**

Generation and verification have already consumed resources. Zero reward advantages remove the group's reward-policy term; KL regularization or other auxiliary terms may still contribute gradients. Filtering may increase the information in each retained update, but an efficiency comparison must count discarded groups as well.

**If pass@64 improves while pass@1 falls, has the model improved?**

Candidate coverage and single-sample quality have changed differently. Whether the change serves the task depends on the deployment budget and the availability of a reliable selector. Report both metrics and the selection procedure.

<a id="chapter-21--2110-exercises-and-solutions"></a>

## 21.10 Exercises and solutions

**Exercise 21.1.** Add 100 to every reward in Experiment 1. Does the closed-form optimum change? What happens if every reward is multiplied by 100 while $`\beta`$ remains fixed?

**Solution.** An additive constant introduces the same multiplicative factor in every unnormalized policy weight, so it cancels. Multiplication increases the reward's strength relative to KL and concentrates the policy. Multiplying $`\beta`$ by 100 as well restores the same optimum, since $`R_i/\beta`$ is unchanged.

**Exercise 21.2.** Why should a finite-difference check avoid a PPO clipping kink?

**Solution.** There may be no unique ordinary derivative at the kink. Left and right differences can follow different branches. First check derivatives inside each smooth region, then check boundary function values and the chosen derivative or generalized-gradient convention separately.

**Exercise 21.3.** Evaluate (21.11) for $`n=5`$, $`c=1`$, and $`k=2`$.

**Solution.** The answer is $`1-\binom42/\binom52=1-6/10=0.4`$.

**Exercise 21.4.** An algorithm reduces time per optimizer update by 20%, but needs twice as many generated answers to obtain the same number of usable groups. Is total training necessarily faster?

**Solution.** No. Account for generation, verification, optimization, waiting, and retries, including which operations overlap. Reporting only optimizer-update time can omit the dominant cost.

**Exercise 21.5.** Remove every preference comparison involving $`y_C`$ from the finite-candidate experiment. Can its relative probability still be uniquely determined?

**Solution.** Comparisons between $`y_A`$ and $`y_B`$ constrain their log-probability ratio. They do not identify the total probability assigned to this connected component relative to $`y_C`$. Connectivity of the comparison graph or an additional constraint is required.

<a id="chapter-21--references"></a>

## References

The three-candidate calculations, estimator enumerations, boundary examples, pass@k explanation, and paired-comparison example are teaching analyses in this supplement. Numerical claims refer to the supplied code and data, not to the cited papers' large-model experiments. The original script checks were recorded on 2026-12-13; the adoption-based revision and added evaluation examples were checked on 2026-12-14 (Australia/Sydney).

1. Mark Chen et al. **Evaluating Large Language Models Trained on Code.** arXiv:2107.03374v2, 14 July 2021. Section 2 introduces the combinatorial pass@k estimator. [Paper](https://arxiv.org/abs/2107.03374v2).
2. Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. **Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters.** arXiv:2408.03314v1, 6 August 2024. Test-time compute allocation and comparisons with model scaling under explicit experimental conditions. [Paper](https://arxiv.org/html/2408.03314v1).
3. Rafael Rafailov et al. **Direct Preference Optimization: Your Language Model is Secretly a Reward Model.** NeurIPS 2023; arXiv:2305.18290v3, 29 July 2024. The reward-policy transformation and preference objective; see Chapter 14 for their assumptions. [Paper](https://arxiv.org/abs/2305.18290v3).
4. John Schulman et al. **High-Dimensional Continuous Control Using Generalized Advantage Estimation.** ICLR 2016; arXiv:1506.02438v6, 20 October 2018. The GAE estimator and value-based temporal-difference construction. [Paper](https://arxiv.org/abs/1506.02438v6).
5. Lasse Espeholt et al. **IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.** ICML 2018, PMLR 80:1407–1416. Section 4 defines V-trace; the fixed-point analysis identifies the effect of clipped importance weights. [Proceedings](https://proceedings.mlr.press/v80/espeholt18a.html).
6. This supplement's experimental implementation: [toy_text_grid.py](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/toy_text_grid.py); full numerical results: [report.json](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/report.json); optimization sequences: [training.csv](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/training.csv).
7. Bradley Efron. **Bootstrap Methods: Another Look at the Jackknife.** *The Annals of Statistics* 7(1):1–26, 1979. The primary paper for bootstrap estimation. The choice of paired problem records here is the textbook's application to the stated sampling unit. [Publication](https://doi.org/10.1214/aos/1176344552).
8. Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron Courville, and Marc G. Bellemare. **Deep Reinforcement Learning at the Edge of the Statistical Precipice.** NeurIPS 2021; arXiv:2108.13264v4, 5 January 2022. Uncertainty reporting and evaluation with finite training runs. [Paper](https://arxiv.org/abs/2108.13264v4).
9. Gavin C. Cawley and Nicola L. C. Talbot. **On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.** *Journal of Machine Learning Research* 11(70):2079–2107, 2010. Sections 4–5 analyze overfitting to model-selection criteria and the resulting evaluation bias. [Publication](https://www.jmlr.org/papers/v11/cawley10a.html); [paper](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf).

10. Long Ouyang et al. **Training Language Models to Follow Instructions with Human Feedback.** NeurIPS 2022. Sections 3–4 describe training, prompt/labeler distributions, and held-out human evaluation. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html).
11. Lianmin Zheng et al. **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.** NeurIPS 2023 Datasets and Benchmarks. The paper examines position, verbosity, and self-enhancement biases and agreement with human judgments. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html).
12. Saumya Malik et al. **RewardBench 2: Advancing Reward Model Evaluation.** ICLR 2026; arXiv:2506.01937. Evaluates reward-model accuracy and its relationship to best-of-N selection and PPO training in the tested settings. [Proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ea4fe0a56d02c93401902b5b4c6b12da-Abstract-Conference.html); [paper](https://arxiv.org/abs/2506.01937).
13. Anthropic. **Natural Emergent Misalignment from Reward Hacking.** Official research article, 21 November 2025; **Training a Misaligned Reward Seeker.** Official research report, 2026. These are research interventions involving vulnerable environments, not descriptions of identical behavior in all deployed models. [2025 article](https://www.anthropic.com/research/emergent-misalignment-reward-hacking); [2026 report](https://alignment.anthropic.com/2026/reward-seeker/).

---

[Previous: Pretraining, Self-Training, Reinforcement Learning, and Distillation](#chapter-20) · [Contents](#contents)

---

<a id="notation"></a>

<a id="notation--appendix-a-notation-and-terminology"></a>

# Appendix A: Notation and terminology

This appendix fixes the conventions used throughout Chapters 11–21. Read Sections A.1 and A.5 before comparing formulas from different chapters. A familiar symbol can represent a different quantity in another paper, so the sampling distribution and the definition of an objective always take precedence over its name.

<a id="notation--a1-from-the-original-book-to-this-supplement"></a>

## A.1 From the original book to this supplement

The original book often denotes the reward observed after action $`a_t`$ by $`r_{t+1}`$. This supplement denotes that same reward by $`r_t`$. This is a change of indexing, with no change to the decision process. Unless stated otherwise, language generation has a finite horizon and uses $`\gamma=1`$.

The response length $`T`$ counts actions actually generated by the policy. A generated EOS or `STOP` counts as an action. Padding does not. If collection stops at a length limit without a generated EOS, the recorded outcome is a truncated prefix; an EOS and its probability must not be inserted afterward.

| Symbol | Meaning | Qualification |
|---|---|---|
| $`x\sim\mathcal D`$ | An input or task | Changing the task distribution changes the objective. |
| $`y=(a_1,\ldots,a_T)`$ | A response or recorded generation outcome | $`T`$ may be random; generated EOS is an action. |
| $`d_{\theta,t}(s\mid x)`$ | $`P_\theta(T\ge t,s_t=s\mid x)`$ | This weight on unfinished prefixes has total mass $`P_\theta(T\ge t\mid x)`$, which need not be one. |
| $`H`$, $`H_t`$ | Maximum generation budget and recorded suffix length | In finite GAE, $`H_t=T-t+1`$ counts the actions from $`t`$ to the recorded endpoint; it need not equal the unused generation budget. |
| $`s_t=(x,a_{\lt t})`$ | Token state for generation without external feedback | A finite budget is known from the state and time; interaction also requires observations and history. |
| $`\pi_\theta`$ | Policy currently being optimized | A probability model represents the policy. |
| $`\pi_{\mathrm{old}}`$ | Frozen snapshot for one optimization round | It has a different role from the regularization reference. |
| $`\pi_{\mathrm{ref}}`$ | Reference policy used for regularization | Usually fixed; any update must be specified. |
| $`\mu`$ | Actual behavior distribution used to generate data | Includes temperature, sampling truncation, and any recorded version changes. |
| $`R(x,y)`$ | Task reward for a complete response | May come from a rule, an environment, or a learned model. |
| $`r_t`$ | Reward after the current action | May include task reward, costs, or a regularization term. |
| $`G_t`$ | Discounted return beginning at action $`t`$ | $`G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k`$. |
| $`V_\phi(s)`$ | Learned value estimate | A value estimator and a reward model perform different tasks. |
| $`Q^\pi(s,a)`$ | Action value | Expected return after taking $`a`$ and subsequently following $`\pi`$. |
| $`A^\pi(s,a)`$ | True advantage | $`Q^\pi(s,a)-V^\pi(s)`$. |
| $`\widehat A`$ | Estimated advantage or update coefficient | A standardized group score need not estimate the true advantage. |
| $`r_\psi(x,y)`$ | Learned reward model | Predicts a feedback signal; it need not measure the true task objective. |
| $`\beta`$ | KL coefficient or implicit reward scale | Its precise role depends on the objective. |
| $`\lambda`$ | GAE trace parameter | Any other local use is explicitly defined. |
| $`K`$ | Number of responses generated for each input | The group size. |
| $`B`$ | Number of inputs or responses in a batch | The unit is stated in each formula. |
| $`\rho_t`$ | Token ratio $`\pi_\theta/\pi_{\mathrm{old}}`$ | Used by local PPO and GRPO surrogate objectives. |
| $`\varrho_t`$ | Actual behavior ratio $`\pi_\theta/\mu`$ | Used in Chapter 19. |
| $`w`$ | Response or trajectory importance weight | With the same environment, the product of the action ratios. |
| $`q_i=w_i^{1/T_i}`$ | GSPO geometric mean ratio | Generally not an exact importance weight. |
| $`q^\mu(s)`$ | Success probability of a fixed continuation policy from prefix $`s`$ | A local notation in Chapter 17, distinct from $`q_i`$ in GSPO. |
| $`p_E`$ | Probability of retaining a proposed group in the fixed-policy analysis | Chapter 16; distinct from the horizon $`H`$. |
| $`\epsilon`$ | Clipping parameter | Distinct from a numerical stabilizer. |
| $`\varepsilon_{\mathrm{num}}`$ | Small constant used to avoid division by zero | Does not create a missing task learning signal. |
| $`\mathrm{sg}`$ | Stop-gradient operator | Preserves a value while changing its differentiation path. |

For a recorded outcome, the response probability is the product of the probabilities of its sampled actions:

```math
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(a_t\mid s_t),
\qquad
\log\pi_\theta(y\mid x)=\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t).
```

An average token log probability is a different quantity. It contains an explicit factor $`1/T`$. Exponentiating that average gives a geometric mean of conditional probabilities, which generally does not define a normalized distribution over responses.

<a id="notation--objective-estimator-and-update"></a>

### Objective, estimator, and update

Three questions help interpret every algorithm in the book. What population quantity is being optimized? Under which distribution are samples collected? Which sample expression is actually differentiated?

For example, a nonnegative sample expression may have the correct expected KL value under a specified distribution. Differentiating that expression on a frozen batch does not automatically give the total derivative of the population KL. The sampling distribution can also depend on the policy. Chapters 12 and 15 derive the relevant terms explicitly.

<a id="notation--a2-multi-turn-interaction"></a>

## A.2 Multi-turn interaction

| Symbol | Meaning |
|---|---|
| $`z_j`$ | Full, possibly hidden, environment state |
| $`h_j`$ | Visible history before turn $`j`$, including previous actions, observations, and observed rewards |
| $`c_j=C(h_j)`$ | Context supplied to the model; a fixed map $`C`$ may truncate or summarize the history |
| $`u_j`$ | Model-generated response or tool action at one turn |
| $`o_j`$ | Environment observation or tool result |
| $`j`$ | Interaction-turn index |
| $`n_j`$ | Number of primitive time steps occupied by turn action $`j`$ in the semi-Markov discussion |
| $`d_j`$ | Indicator of true episode termination after turn $`j`$ |
| $`t`$ | Token index, or a decision index at an explicitly defined granularity |
| $`\tau`$ | Complete interaction trajectory |

A tool result is generated by the environment. Its tokens normally contribute no policy log probability to the update for that trajectory, although later model actions can condition on those tokens. The model context can contain actions, observations, user inputs, and template text. These origins determine the learning mask.

A complete observable history can support a history-based decision process even when the environment is partially observed. A truncated context need not retain all information in that history. Chapter 18 distinguishes the history used in a derivation from the information actually supplied to a policy or critic.

<a id="notation--a3-abbreviations-describe-different-parts-of-a-training-procedure"></a>

## A.3 Abbreviations describe different parts of a training procedure

| Abbreviation | Full name | What it describes |
|---|---|---|
| NTP | Next-token prediction | Prediction task, commonly trained by maximum likelihood |
| SFT | Supervised fine-tuning | A supervised training stage or update procedure |
| RLHF | Reinforcement learning from human feedback | Feedback source and a family of training pipelines |
| RLAIF | Reinforcement learning from AI feedback | Feedback source |
| RLVR | Reinforcement learning with verifiable rewards | Construction of the reward |
| RM | Reward model | A learned scoring model |
| ORM / PRM | Outcome / process reward model | Outcome-level or step-level feedback |
| GAE | Generalized advantage estimation | An advantage estimator |
| PPO | Proximal policy optimization | A family of policy optimization algorithms |
| GRPO | Group relative policy optimization | A group-based policy optimization method |
| DPO | Direct preference optimization | A preference-learning objective and update method |
| IS | Importance sampling | A method for changing the distribution in an expectation |
| GRM | Generative reward model | Generates an evaluation before producing a score or comparison |
| OPD / MOPD | On-policy / multi-teacher on-policy distillation | Teacher supervision at prefixes generated by the student; may consolidate specialists |
| PARL | Parallel-agent reinforcement learning | A disclosed orchestrator-training recipe with frozen workers, discussed in Chapter 18 |
| KD / GKD | Knowledge distillation / generalized knowledge distillation | Learning from a teacher's outputs or distributions |
| RPT | Reinforcement Pre-Training | An optional research proposal in Appendix E |
| RLP | Reinforcement as a Pretraining Objective | A separate optional research proposal in Appendix E |

For example, *online DPO with AI labels* specifies the source of feedback, the data-refresh procedure, and the optimization loss. The label RLAIF alone does not determine whether the procedure uses an explicit reward model or PPO.

<a id="notation--a4-terms-that-require-care"></a>

## A.4 Terms that require care

**On-policy.** State the target policy and whether the term describes data collection or a gradient estimator. Temperature scaling and top $`p`$ sampling may make the actual behavior distribution differ from the original model distribution.

**Offline.** Often means that the dataset is fixed. A preference loss fitted to offline comparisons and off-policy value learning solve different estimation problems.

**Baseline.** Can refer to a variance-reduction function, a reference score, or a comparison method in an experiment. Their mathematical roles differ.

A sufficient condition for exact baseline cancellation is conditional independence of the fitted baseline from the scored action, given the state. A predictor that accepts only the state can still depend on that action through the data used to fit it. Detaching the predictor removes an automatic-differentiation path; it does not remove statistical dependence. Chapters 15 and 18 discuss independent samples and frozen baseline estimates.

**Gradient direction.** Reward objectives are maximized, whereas training losses are usually minimized. If $`\widehat g`$ is an ascent direction, a corresponding policy-gradient loss satisfies $`\nabla\widehat{\mathcal L}_{\mathrm{PG}}=-\widehat g`$. Chapter 13 denotes some objectives to maximize by $`L^{\mathrm{sur}}`$ and $`L^{\mathrm{clip}}`$. The letter alone does not determine the update sign.

**Unbiased.** Specify the estimated quantity, all sources of randomness, and the parameter value at which the expectation is evaluated. A fixed scalar multiple, a random denominator, and clipping have different effects.

**Equivalent.** Having the same optimum, having the same gradient at one point, and following the same training trajectory are different claims. The relationship between DPO and regularized reinforcement learning requires stated assumptions about preferences, support, expressivity, and optimization.

**Termination and truncation.** At true task termination, the value of a successor is zero. At a collection-window boundary, there may still be future return. If a budget limit is itself part of the task's termination rule, use that task definition consistently.

**SAPO.** In this edition the abbreviation refers to Soft Adaptive Policy Optimization in Chapter 16. Other papers reuse the acronym for different methods; match the full title and source before interpreting an algorithm.

<a id="notation--a5-how-the-running-grid-example-changes"></a>

## A.5 How the running grid example changes

The chapters share coordinates and commands, but sometimes change the reward or candidate set to isolate a mathematical issue. Rows increase downward and columns increase to the right. The start is $`(0,0)`$ and the goal is $`(1,1)`$. Commands are `R`, `D`, `L`, `U`, and `STOP`. An attempted move outside the grid leaves the position unchanged.

| Location | Response or action space | Reward and feedback | What is retained |
|---|---|---|---|
| Chapters 11 and 15's initial baseline analysis; baseline experiments in Chapter 21 | $`y_A=`$ `R D STOP`, $`y_B=`$ `D R STOP`, $`y_C=`$ `R STOP` | Success indicator $`(1,1,0)`$ | No hidden obstacle; fixed start and goal |
| Chapters 12–14; Chapter 15's two-sample standardization counterexample; regularization experiments in Chapter 21 | The same three responses or the equivalent prefix tree | Route-preference scores $`(2,1,0)`$, recorded separately from success | Reference probabilities $`(0.5,0.25,0.25)`$ |
| GAE example in Chapter 13 | `R D STOP`, three actual actions | Terminal reward 2; illustrative value predictions | No discounting; zero successor value after termination |
| Length and ratio examples in Chapter 16 | An explicitly enlarged command-string space, allowing detours | Advantages are fixed in the length example; the ratio example specifies new valid conditional probabilities | Boundary behavior and inclusion of a generated `STOP` in length |
| Exploration and process feedback in Chapter 17 | Continuations or candidate sets specified in each subsection | Success verification, process labels, or a potential function | Each new feedback assumption is stated locally |
| Tool example in Chapter 18 | Query a tool or choose between two routes | One intermediate cell is blocked at random; querying costs 0.1 | Original start, goal, and two basic routes |
| Filtering example in Chapter 20 | The original three responses, accepted on success | Conditional accepted distribution $`(2/3,1/3,0)`$ | Old probabilities $`(0.5,0.25,0.25)`$ |

Chapter 19 also uses two-action distributions to isolate importance sampling. Those probabilities should not be substituted into the fixed prefix tree in Chapter 11. Illustrative values, advantages, and ratios in different sections need not come from one training checkpoint.

<a id="notation--a6-connections-to-check-when-moving-between-chapters"></a>

## A.6 Connections to check when moving between chapters

1. Chapter 11 decomposes response probability into a product. A later $`1/T`$ average changes weighting and is not part of that probability identity.
2. The regularization KL in Chapter 12 and the trust-region KL in Chapter 13 have different roles and may have different directions. Identify both distributions and the expectation measure.
3. Chapter 13 uses $`\gamma=1`$ in its main language-generation treatment. A discounted start-state objective requires the corresponding outer time weights. Turn discounting and token discounting in Chapter 18 also require separate definitions.
4. Chapter 15's RLOO unbiasedness statement assumes conditionally independent samples from a fixed policy. The normalization, clipping, or filtering introduced in Chapter 16 must be analyzed separately.
5. Exact trajectory importance sampling in Chapter 19 permits recorded step-specific behavior probabilities. The standard V-trace fixed-point result has additional assumptions of its own.
6. Filtering, distillation, and reinforcement learning in Chapter 20 can use related data. Their objectives, sampling distributions, and differentiation paths still need separate definitions.

[English contents](#contents) · [Algorithm map](#algorithms)

---

<a id="algorithms"></a>

<a id="algorithms--appendix-b-training-mechanisms-and-a-guide-to-reading-implementations"></a>

# Appendix B: Training mechanisms and a guide to reading implementations

This appendix is an index to the mathematical development in the chapters. Before selecting an algorithm, identify the feedback available, the objective, and the sampling budget. A method's name does not specify all three. The descriptions below refer to the core mathematical form; implementations may combine additional components.

**Core** means a broadly adopted mechanism or a prerequisite needed to explain it. **Representative** means a disclosed important-model recipe with narrower adoption. **Optional** means a research comparison or deeper classical analysis whose exact adoption has not been established in the surveyed models. These are curriculum choices, not a ranking of mathematical validity. See the [adoption audit](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/coverage-and-literature-audit-2026-12-14.md) and [model evidence ledger](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/model-training-evidence-2026-12-14.md).

<a id="algorithms--b1-training-mechanisms-and-implementation-examples"></a>

## B.1 Training mechanisms and implementation examples

The table includes core mechanisms, representative model recipes, and optional comparisons; the reading-priority notes below distinguish their roles.

| Method | Main feedback | Learning signal | Main assumptions or choices | Chapter |
|---|---|---|---|---|
| NTP / SFT | Target tokens in data | Cross-entropy | Data prefixes, masks, and sample weights | [11](#chapter-11) |
| Bradley–Terry reward model | Pairwise response preferences | Logistic likelihood of reward differences | Additive reward ambiguity and distribution shift | [12](#chapter-12) |
| KL-regularized policy optimization | Scalar reward | Expected reward minus KL | Reference support and relative reward/KL scales | [12](#chapter-12) |
| Soft Bellman equations | Step rewards | Reference-weighted log-sum-exp | Sufficient state, termination, and discounting | [12](#chapter-12) |
| GAE | Rewards and value predictions | Weighted sum of TD residuals | Bootstrap error, $`\lambda`$, and termination | [13](#chapter-13) |
| TRPO | Advantages | Surrogate optimization within a trust region | KL direction and approximate constraints | [13](#chapter-13) |
| PPO | Advantages | Sign-sensitive clipped local ratio | Old-state distribution; clipping provides no hard KL guarantee | [13](#chapter-13) |
| DPO | Preferred and dispreferred response pairs | Logistic loss of an implicit reward difference | Preference model, comparison coverage, and reference policy | [14](#chapter-14) |
| Iterative / online preference optimization | Comparisons of newly generated responses | Preference loss on the data fixed for the current update | Online collection does not by itself produce a REINFORCE gradient | [14](#chapter-14) |
| REINFORCE | Scalar returns | Score function multiplied by return | Variance and complete response probability | [11](#chapter-11), [15](#chapter-15) |
| RLOO | Several returns for the same input | Leave-one-out baseline | Conditional independence, group size, and sampling snapshot | [15](#chapter-15) |
| GRPO | Group returns | Standardized group coefficients and clipping | Difficulty/length weighting, constant-reward groups, and KL | [15](#chapter-15) |
| Normalization analysis (Dr. GRPO example) | Group returns | Removal of length and group-standard-deviation normalization | Self-inclusive mean scaling and clipping remain relevant | [16](#chapter-16) |
| DAPO | Correctness and length feedback | Asymmetric clipping and token aggregation | Dynamic sampling, long responses, and collection cost | [16](#chapter-16) |
| GSPO | Group returns | Response-level geometric ratio and clipping | The geometric ratio is not exact trajectory importance sampling | [16](#chapter-16) |
| CISPO | Group returns | Clipped, stopped-gradient weight multiplying log probability | Gradient behavior differs from PPO's flat regions | [16](#chapter-16) |
| Soft Adaptive Policy Optimization | Group returns | Smooth ratio-dependent gradient attenuation | Temperature, length weighting, and local approximation | [16](#chapter-16) |
| RLVR | Rule-based or execution-based verification | Verifiable task reward | False positives and exploitable verifiers | [17](#chapter-17) |
| Process rewards / reward shaping | Step feedback or a potential function | Stepwise return modification | Policy invariance requires conditions, including terminal potentials | [17](#chapter-17) |
| Best-of-N / MCTS / PUCT | Candidate or process scores | Inference-time search and selection | Search with a fixed model does not update its parameters | [17](#chapter-17), [20](#chapter-20) |
| Multi-turn policy training | Environment rewards and costs | Trajectory returns and turn-level advantages | Partial observation, tool masks, and compressed histories | [18](#chapter-18) |
| Trajectory importance sampling | Behavior and target probabilities | Exact change of measure over trajectories | Support coverage and potentially large variance | [19](#chapter-19) |
| V-trace (classical optional analysis) | Off-policy TD residuals | Multi-step value target with truncated ratios | Truncation-dependent fixed point and coverage | [19](#chapter-19) |
| Filtered SFT (STaR / ReST-EM analysis) | Acceptance or filtering feedback | Generate, filter, and fit a likelihood objective | Task acceptance rates, support, and approximate EM | [20](#chapter-20) |
| Sequence distillation / GKD | Teacher responses or distributions | Likelihood or distribution matching | Teacher/student prefixes and sampling-gradient conventions | [20](#chapter-20) |
| Generative and rubric feedback | Criteria, observed evidence and AI comparisons | Convert judged outcomes into scalar scores or preferences | Judge competence, aggregation and independent verification | [12](#chapter-12), [17](#chapter-17) |
| Kimi's KL-derived update | Group-centered rewards and a changing reference | Regress a log-policy ratio toward a relative reward target | Partition-function approximation and local surrogate | [16](#chapter-16) |
| PARL (representative) | Task outcome and orchestration feedback | Update the orchestrator with frozen workers | Delegation incentives and critical-path costs | [18](#chapter-18) |
| Multi-teacher on-policy distillation | Assigned expert distributions at student prefixes | Full-vocabulary local KL or sampled-token log-ratio feedback | Teacher assignment, state visitation, clipping and freshness | [20](#chapter-20) |

All algorithm attributions and source versions are given in the corresponding chapters. This table does not assert that methods with the same feedback optimize the same objective or have comparable computational cost.

<a id="algorithms--adoption-and-reading-priorities"></a>

### Adoption and reading priorities

PPO, DPO, and GRPO have direct adoption evidence in multiple important model families. Their exact versions and auxiliary losses differ. GSPO (later Qwen3), CISPO (MiniMax), and Soft Adaptive Policy Optimization (Qwen3-VL) warrant representative treatments rather than an assertion that any is the industry default. DAPO's disclosed influence includes component reuse; component adoption and use of the entire algorithm must be distinguished. The chapter bibliographies identify the primary evidence.

Multi-teacher on-policy distillation is documented across DeepSeek-V4, Kimi K3, and MiniMax M4. Its mechanism is therefore core material, while full-vocabulary KL and clipped sampled-token implementations remain distinct. Constitutional AI, deliberative alignment, and Gemma 3's improved BOND/WARM/WARP lineage are short model-grounded cases in Chapter 12. They do not each require an independent algorithm chapter.

| Optional comparison | Teaching role | Location |
|---|---|---|
| IPO; KTO/ORPO/SimPO | Finite-margin contrast; changes to labels, scores and reference choices | Chapter 14 |
| ReMax / REINFORCE++ | Alternative baseline or normalization examples | Chapter 15 |
| Process estimators, potential shaping, tree search | Credit, policy invariance, and inference-time computation | Chapter 17 |
| V-trace | A classical truncated-correction fixed point, without claiming flagship use | Chapter 19 |
| RPT / Quiet-STaR / RLP | Predictive targets versus sampled actions and stopped-gradient rewards | [Appendix E](#research-extension) |

SDPO, RLVE, PAV, PretrainZero, TRIP, WebRL/RAGEN, and SCoRe are not compulsory additions in this revision. Their motivating questions may remain important; a named solution needs its own adoption or influence evidence before receiving substantial course space. Lack of verified adoption in this audit is not evidence that nobody has ever used a method.

<a id="algorithms--b2-a-minimal-procedure-for-reading-an-implementation"></a>

## B.2 A minimal procedure for reading an implementation

1. Write down the task and reward. Identify quantities that are only diagnostics.
2. Identify the actual behavior distribution, current policy, old snapshot, and regularization reference.
3. Mark learned action tokens, tool observations, EOS, padding, and truncation boundaries.
4. Write the return or advantage estimator, including every stop-gradient operation.
5. Expand ratios, clipping, KL terms, and denominators. State whether each statistic is per response, per task group, per microbatch, per worker, or global.
6. Separate the one-update mathematical objective from the data-refresh loop and the approximations introduced by distributed execution.
7. Evaluate on independent tasks under an explicit compute budget.

For example, two implementations can use the same clipped token objective while dividing by different token counts. Their parameters may then follow different average update directions, even if both are described as GRPO. Chapter 16 gives a finite example of this effect; Chapter 19 explains how worker-level reductions can introduce it.

The map focuses on discrete-token language-model training. DDPG, TD3, and SAC remain relevant to other settings, but they are outside the main learning sequence here. To study an additional method, use the same questions about objectives, distributions, and estimators.

[English contents](#contents) · [Notation and terminology](#notation)

---

<a id="sources"></a>

<a id="sources--appendix-c-sources-and-the-scope-of-the-evidence"></a>

# Appendix C: Sources and the scope of the evidence

The numbered bibliography at the end of each chapter is the authoritative reference list for that chapter. Numbers restart in each chapter. This appendix explains how to read those references and where to find the evidence for the main learning objectives.

<a id="sources--c1-four-kinds-of-statements"></a>

## C.1 Four kinds of statements

**A definition or algorithm from a paper.** The reference identifies the original work and the version used. When implementations differ, the text states the form being taught. For example, a formula labeled GRPO is not assumed to describe every later training library that uses that name.

**A reported empirical finding.** The text attributes the finding to its study and retains the relevant scope. A result obtained for particular models, tasks, reward functions, and compute budgets does not establish that one optimizer is universally superior. A reward model's evaluation accuracy also does not guarantee that its errors remain unchanged after policy optimization.

**A model-adoption claim.** The source must identify a model/version and the method or component actually used. A paper's existence, an evaluation on a base model, or a training framework supporting an optimizer does not establish that a released model used it. “RL” alone leaves the optimizer unspecified. Multiple generations within one vendor are not independent cross-company adoption.

**A teaching derivation or example.** The four-cell grid, the finite candidate distributions, and many calculations in this supplement are constructed to explain the mathematics. They are not experiments reported in the cited papers. A derivation states its assumptions; the supporting paper motivates the underlying method rather than certifying every numerical value used in the example.

These categories can appear in the same section. For example, Chapter 12 cites the original paired-comparison model and regularized MDP theory, then derives a finite-support optimum and computes an original three-response example.

<a id="sources--c2-evidence-by-chapter"></a>

## C.2 Evidence by chapter

| Chapter | Claims requiring primary evidence | Main source families and their use |
|---|---|---|
| [11](#chapter-11--references) | Training stages; the score-function estimator | Llama 3, InstructGPT, and DeepSeek-R1 document particular pipelines; Williams supplies the original REINFORCE foundation. The probability tree and maximum-likelihood counterexample are textbook constructions. |
| [12](#chapter-12--references) | Pairwise preferences, KL regularization, AI and rubric feedback, reward reliability | Bradley–Terry and regularized MDP theory supply foundations. InstructGPT, Constitutional AI, deliberative alignment, Gemini 2.5 and Gemma 3 document actual feedback or training-composition choices. Original studies explain reward overoptimization and evaluator bias. |
| [13](#chapter-13--references) | GAE, trust regions, PPO clipping, and RLHF components | The original GAE, TRPO, and PPO papers, together with InstructGPT. The text separates theoretical trust-region statements from practical clipping. |
| [14](#chapter-14--references) | Direct preference objectives and online collection | DPO and the Llama 3 report establish the main objective and a real iterative recipe with chosen-response likelihood and formatting masks. Nearby loss variants remain limited comparisons. |
| [15](#chapter-15--references) | Baseline invariance, leave-one-out estimation, and group normalization | Foundational policy-gradient and baseline work; DeepSeekMath/R1, Qwen2.5/Qwen3 and Command A establish adopted group/leave-one-out mechanisms. ReMax and REINFORCE++ are optional comparisons. |
| [16](#chapter-16--references) | Exact definitions of recent optimization variants | Qwen's GSPO/SAPO reports, MiniMax-M1/CISPO and later MiniMax disclosures, Seed, and Kimi establish representative recipes; normalization analysis separates mechanism influence from exact-name adoption. |
| [17](#chapter-17--references) | Verifiable and generative feedback, task supply and curricula, verification limits; optional process and search analysis | Qwen3, Seed1.5-Thinking and DeepSeek-V3.2 document task selection or construction; DeepSeekMath-V2 and V4 support generative verification. Let's Verify Step by Step, Math-Shepherd, shaping theory and AlphaGo Zero support the optional analyses; pass@k and reward-overoptimization studies support evaluation limits. |
| [18](#chapter-18--references) | Partial observation, temporal abstraction, and tool-agent training | POMDP and semi-Markov foundations; Kimi K2/K2.5 and MiniMax environment reports support actual agent training. The query-cost and critical-path examples are textbook constructions. |
| [19](#chapter-19--references) | V-trace, sampling transformations, and asynchronous collection | Kimi K3 and MiniMax Forge support partial rollouts, queues and probability provenance. IMPALA/V-trace remains a classical optional derivation, not an asserted production implementation. |
| [20](#chapter-20--references) | Filtered training, teacher consolidation, and documented stage dependencies | DeepSeek-R1 supplies the full pipeline case; DeepSeek-V4, Kimi K3 and MiniMax M4 establish expert consolidation by OPD. Classical KD/GKD and filtering analyses explain the mechanisms. RL-derived pretraining proposals move to Appendix E. |
| [21](#chapter-21--references) | Evaluation estimators, compute budgets, and model-selection bias | The original pass@k paper, model-selection analysis, InstructGPT evaluation, LLM-judge research, RewardBench 2 and Anthropic reward-hacking studies. The finite-policy and new evaluation examples are textbook computations. |

<a id="sources--c3-version-and-implementation-conventions"></a>

## C.3 Version and implementation conventions

An arXiv identifier with a suffix such as `v2` identifies the checked paper version. A formal proceedings page or DOI identifies the published work. The original publication year and the date of a later checked preprint can differ; chapter references make that distinction when relevant.

Official repositories are useful for details that affect an implemented objective, such as masks, denominator scope, and stopped gradients. A mutable repository link is a reading entry point. It does not establish a frozen reproduction environment. When a particular code expression is used as evidence, the chapter gives a commit reference where it was checked. The numerical experiments delivered with this supplement use the local program and do not depend on those training repositories.

The source audit focuses on whether a reference supports a particular claim, not on reaching a reference count. Foundational sources were added where a recent language-model paper alone did not adequately establish the mathematical provenance. Duplicate mentions of a paper across chapters are intentional when it supports different derivations; they are not separate studies.

<a id="sources--c4-original-book-and-editorial-continuity"></a>

## C.4 Original book and editorial continuity

The original book was inspected at upstream commit [`05c6c971818c1bb44ad9638b22bab12a35a976c3`](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning/tree/05c6c971818c1bb44ad9638b22bab12a35a976c3). Representative English readings included Chapter 2 on motivating grid examples and Bellman equations, Chapter 9 on policy representation and objectives, and Chapter 10 on actor-critic methods and baseline invariance.

The English supplement follows that teaching progression: explain the problem, define the mathematical quantities, derive the update, and return to an explicit example. It uses new prose and its own grid task. It does not reproduce original-book chapter passages. The [Chinese historical audit](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/cn/research/book-audit-notes.md) records where the original book supplies prerequisites and where the additional treatment begins.

<a id="sources--c5-adoption-evidence-and-disclosure-limits"></a>

## C.5 Adoption evidence and disclosure limits

The [2026-12-14 coverage audit](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/coverage-and-literature-audit-2026-12-14.md) supersedes the earlier literature-driven inclusion priorities. The [model evidence ledger](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/model-training-evidence-2026-12-14.md) records independent checks of OpenAI, Anthropic, Google DeepMind, Meta, DeepSeek, Qwen, Kimi and MiniMax, with additional corroborating model reports where useful.

The curriculum gives greatest weight to repeated actual adoption, allows concise examples from a single influential model family, and retains only a small number of classical or research contrasts needed for understanding. A formal venue improves traceability; it does not establish adoption. Official engineering articles can be the best source for deployed sampling, reward and scheduling details. Their performance statements remain attributed claims, not independently reproduced results.

The ledger also records recent model cards that disclose only broad RL categories. Such entries establish a public-evidence limit; they do not justify reverse engineering an optimizer from benchmark results or a predecessor's recipe.

<a id="sources--c6-review-records-and-remaining-boundaries"></a>

## C.6 Review records and remaining boundaries

The [English review record](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/en/review/README.md) identifies authoring groups, independent reviewers, corrections, and remaining limitations. The authoring records supply more detailed mappings between claims and checked sources. They distinguish mathematical analysis from papers' empirical claims.

No large-model training or complete reproduction of the cited research is claimed. References to recent pretraining-related proposals describe the objectives and experiments documented in those works. They do not establish that these proposals replace conventional next-token pretraining in general.

[English contents](#contents) · [Validation and reproducibility](#validation)

---

<a id="validation"></a>

<a id="validation--appendix-d-validation-and-reproducibility"></a>

# Appendix D: Validation and reproducibility

The experiments in this supplement are small mathematical experiments. They use a finite response space so that expectations can be evaluated exactly and gradients can be checked independently by finite differences. This makes the assumptions visible and the calculations reproducible.

<a id="validation--d1-running-the-experiment"></a>

## D.1 Running the experiment

From the repository root:

```bash
python3 -m pip install -r LLM-RL-Supplement/examples/requirements.txt
python3 LLM-RL-Supplement/examples/toy_text_grid.py --check --plot --output /tmp/llm-rl-grid-results
```

The script uses NumPy; Matplotlib is needed only for `--plot`. It does not download a model or contact an inference service. Its outputs are `report.json`, `training.csv`, and, with plotting enabled, `convergence.svg`.

The English-edition preparation reran the shared program on 2026-12-13. All **33 numerical checks passed**. The largest absolute discrepancy was approximately $`1.08\times10^{-10}`$. The [recorded numerical report](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/report.json) contains the individual values, and [Chapter 21](#chapter-21) develops their interpretation.

The adoption-led revision reran the same 33 checks on 2026-12-14 and independently calculated 13 additional examples from the revised chapters. All passed. The [revision verification record](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/adoption-verification-2026-12-14.json) records the checks, including a finite-difference comparison for the local OPD gradient; the [independent review record](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/adoption-review-2026-12-14.md) separates numerical verification from source and editorial review.

| Mathematical question | Independent numerical comparison |
|---|---|
| Do the three candidate probabilities and ending rules match the stated example? | Reconstruct the three probabilities from fixed token factors; separately check an unfinished route and text after STOP. |
| Are the KL-regularized and DPO gradients correct? | Compare analytic expressions with central finite differences. |
| Do the closed-form policy weights solve the regularized objective? | Evaluate the stationary condition at the analytic optimum. |
| What happens when a group baseline includes the current sample? | Enumerate every candidate group for several group sizes. |
| How do termination and collection truncation affect GAE? | Use distinct successor-value conditions. |
| Does PPO clipping depend on the advantage sign? | Evaluate positive- and negative-advantage cases separately. |
| Does a common reward offset survive group centering? | Compute centered coefficients before and after the offset. |
| Is the analytic tool-query gradient consistent with expected utility? | Compare finite differences of the expected query utility with the analytic gradient. |
| Do the stated baseline variances agree with direct calculation? | Enumerate second moments for four specified baselines, including the analytically derived optimum. |
| Can a random length denominator change a mean update direction? | Normalize each possible batch before taking its expectation. |
| Does a local ratio correct a prefix distribution? | Compare local and full-trajectory changes of measure. |
| Do two acceptance-based objectives weight tasks identically? | Compare mean log acceptance with arithmetic mean success. |
| Is the finite-sample pass@k estimator unbiased? | Enumerate the binomial success-count distribution. |

Passing these checks supports the expressions used in the finite examples. It does not remove the assumptions from the mathematical arguments.

<a id="validation--d2-a-complete-optimization-example"></a>

## D.2 A complete optimization example

The program also runs 3,000 steps of exact KL-regularized policy optimization and 3,000 steps of population DPO. The reference distribution is $`(0.5,0.25,0.25)`$, rewards are $`(2,1,0)`$, and the KL coefficient is 1. Both procedures approach the analytic optimum

```math
\pi^*=(0.7989726093,\;0.1469627985,\;0.0540645922).
```

The preference probabilities are exact Bradley–Terry population probabilities on a complete comparison graph. The policy can represent any interior distribution on the three candidates. These assumptions are essential to the agreement. The result does not imply identical optimization trajectories, finite-data behavior, or large-model performance.

See the [training record](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/training.csv) and [convergence figure](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/examples/results/convergence.svg). Both editions use the same code and numerical outputs.

<a id="validation--d3-checking-the-markdown-edition"></a>

## D.3 Checking the Markdown edition

Run the structural check from the repository root:

```bash
python3 LLM-RL-Supplement/scripts/check_english_edition.py
```

It checks that Chapters 11–21 are present, that exercise and algorithm identifiers remain represented except for explicitly recorded curriculum changes, that numbered citations resolve, and that local links resolve. The 2026-12-14 adoption revision retires four equation identifiers and one algorithm identifier in Chapter 14 after replacing its variant catalogue, and moves ten Chapter 20 research equations to Appendix E. The checker reports these declarations rather than requiring the English curriculum to mirror the earlier Chinese edition. It also checks for unbalanced optional-reading blocks, repeated equation identifiers, and unexpected Chinese prose in English chapters.

The revised English edition has **56 exercises**: four in Chapter 11, seven in Chapter 14, and five in each other chapter. The earlier source had 55. Identifier checks establish inventory only; independent review examines the actual questions and solutions.

Earlier mathematical syntax checks used KaTeX 0.16.22; the bilingual pedagogy revision uses KaTeX 0.19.1. The version is recorded with each run. Parsing can identify malformed commands or delimiters, but cannot establish a theorem's correctness. Similarly, file-link checks do not guarantee that every online source remains available or that every Markdown reader renders Mermaid diagrams and optional-reading blocks identically.

Live GitHub inspection during the second pedagogy revision found formulas that passed KaTeX but failed on the published page: GitHub rejected the `operatorname` macro, and Markdown interfered with a few inline expressions. The revision uses equivalent supported notation and protects the affected inline expressions with GitHub's documented delimiters. The checker now recognizes those delimiters and flags the observed macro incompatibility. A further live check found mislaid numbered formulas and consumed TeX escapes in dollar-delimited display blocks. The maintained files therefore use [GitHub math fences](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions) and explicit visible equation numbers. Mathematical optional discussions are displayed explicitly because the live GitHub renderer left math fences inside HTML disclosure elements as source code. The numbering inventory is still checked, and the display expressions were compared before and after this formatting conversion. The [review report](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/pedagogy-review-2026-12-14.md) distinguishes mathematical compilation from actual webpage inspection; neither check alone proves portability to every renderer.

The syntax check can be repeated with a separately installed KaTeX package:

```bash
npm install --prefix /tmp/llm-rl-md-tools --no-audit --no-fund katex@0.19.1
node LLM-RL-Supplement/scripts/check_math.cjs \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
```

The bilingual pedagogy review also checks the Chinese canonical files and table cell counts:

```bash
node LLM-RL-Supplement/scripts/check_math.cjs --language cn \
  --katex-module /tmp/llm-rl-md-tools/node_modules/katex
python3 LLM-RL-Supplement/scripts/check_markdown_tables.py
python3 LLM-RL-Supplement/scripts/check_pedagogy_examples.py
```

The last script independently calculates the added prefix-KL, bootstrap-bias, importance-weighted KL differentiation, finite-proposal filtering, accepted-data gradient, EM-bound, and first-update examples. Its finite differences and enumerations complement the existing 33 checks. The [pedagogy review](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/pedagogy-review-2026-12-14.md) records the actual round-specific results and limits. Chinese equation (14.19), the chosen-response likelihood anchor, corresponds to English equation (14.13); the integrity checker records that mapping explicitly.

The subsequent independent recheck adds a standard-library script for eight further finite-example families:

```bash
python3 LLM-RL-Supplement/scripts/check_recheck_examples.py
```

It enumerates the performance-difference identity, DPO coefficient example, IPO cross-term identity, two-sample standardized gradient, shaping under truncation, a data-dependent baseline counterexample, V-trace caps, and retokenized distillation. The [round-specific records](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/review/independent-recheck-2026-12-14/README.md) distinguish these numerical checks from full-chapter audits and anonymous comparisons.

The [review directory](https://github.com/St3phZhang/Book-Mathematical-Foundation-of-Reinforcement-Learning/blob/main/LLM-RL-Supplement/en/review/README.md) records the actual checks and independent reviews for the published revision. Any counts there apply to the specified revision rather than all future edits.

<a id="validation--d4-rebuilding-the-continuous-edition"></a>

## D.4 Rebuilding the continuous edition

The chapter files and appendices are the maintained sources. To rebuild the complete English Markdown file:

```bash
python3 LLM-RL-Supplement/scripts/build_reading_edition.py \
  --language en \
  --output /tmp/llm-rl-supplement-en.md \
  --revision main
```

Use `--language cn` for the Chinese edition. The default remains `cn` for compatibility with existing commands. The script refuses to build an edition missing one of Chapters 11–21. Mathematical expressions and code blocks are protected while links are rewritten.

<a id="validation--d5-what-has-not-been-reproduced"></a>

## D.5 What has not been reproduced

No full-scale language-model pretraining, RLHF, reasoning-RL, or tool-agent training has been run as part of this edition. The cited papers' performance claims have been checked against their primary reports, not reproduced on matching hardware and datasets. The optional experimental projects in Chapter 21 are proposed exercises, not completed results.

The independent reviews address mathematics, pedagogy, English, coverage, and source support. They are AI-assisted editorial reviews and do not amount to external peer review or endorsement by the original book's author.

[English contents](#contents) · [Source guide](#sources)

---

<a id="research-extension"></a>

<a id="research-extension--appendix-e-optional-research-extension--rl-objectives-derived-from-ordinary-text"></a>

# Appendix E: Optional research extension — RL objectives derived from ordinary text

This extension examines RPT, Quiet-STaR, and RLP as research proposals. The adoption review did not establish their use as the general pretraining recipe of the representative major models surveyed. Their value here is to expose distinctions between prediction, sampled actions, and stopped-gradient rewards. They are not prerequisites for the main course.

Chapter 20 concentrates on conventional pretraining, filtered SFT, reasoning RL, and teacher consolidation. This optional extension retains the earlier Chapter 20 equation identifiers (20.12)–(20.21) so the mathematical analyses remain traceable. The examples and derivative analysis are textbook constructions, not claims of production adoption. In particular, a source saying that a model underwent continued pretraining does not establish use of an RL pretraining objective.

<a id="research-extension--e1-constructing-reinforcement-learning-tasks-from-ordinary-text"></a>

## E.1 Constructing reinforcement-learning tasks from ordinary text

<a id="research-extension--e11-reasoning-before-prediction"></a>

### E.1.1 Reasoning before prediction

Chapter 11 gives the conventional next-token prediction objective. Now take a text prefix $`u`$ and its observed next token $`v`$. Ask the model to generate a thought $`c`$ and then a prediction $`\hat v`$. Treat $`(c,\hat v)`$ as an action sequence and define

```math
J_{\mathrm{match}}(\theta)
=\mathbb E_{(u,v)\sim\mathcal D}
\mathbb E_{(c,\hat v)\sim\pi_\theta(\cdot\mid u)}
[\mathbf1\{\hat v=v\}].
\qquad\text{(20.12)}
```

The data provide a verifiable label, while the model provides sampled actions. The binary example in Chapter 11 shows that maximizing this match reward differs from fitting the full next-token distribution by cross-entropy.

<a id="research-extension--e12-rpt-and-prefix-matching-rewards"></a>

### E.1.2 RPT and prefix-matching rewards

Reinforcement Pre-Training, or RPT, turns text prefixes into reasoning tasks and checks predictions against the observed continuation. [1] Its actual prediction rule is more detailed than the single-token idealization (20.12). A prediction can span several tokens, so it compares byte prefixes and requires the predicted length to end at a ground-truth token boundary.

Let $`b_{\mathrm{gt}}`$ be the true continuation bytes, $`b_{\mathrm{pred}}`$ the predicted bytes, $`\ell`$ their predicted length, and $`\mathcal B`$ the valid ground-truth token-boundary lengths. Then

```math
R_{\mathrm{RPT}}
=\mathbf1\{b_{\mathrm{pred}}=b_{\mathrm{gt}}[1:\ell],\ \ell\in\mathcal B\}.
\qquad\text{(20.13)}
```

Answer extraction, boundaries, and formatting rules therefore affect the reward. The training can use the GRPO machinery already developed in earlier chapters.

The v1 experiments initialize from DeepSeek-R1-Distill-Qwen-14B, use OmniMATH text, and filter positions for prediction difficulty. [1, Section 3.3] They support conclusions about this objective under that initialization and corpus. They do not establish that general pretraining from random initialization can be replaced in all settings.

<a id="research-extension--e13-the-observed-next-token-and-a-plausible-next-token"></a>

### E.1.3 The observed next token and a plausible next token

A corpus supplies one observed continuation at a position. Another continuation may be plausible and still receive zero matching reward. The distinction follows from the objective. Probability calibration requires cross-entropy or distributional evaluation; exact guessing requires match accuracy; reasoning transfer requires separate downstream tasks.

The true continuation $`v`$ must also remain unavailable to the thought-generating policy. The scorer can read it. Giving it to the policy in advance changes the information available and leaks the target.

<a id="research-extension--e2-replacing-binary-matching-with-predictive-improvement"></a>

## E.2 Replacing binary matching with predictive improvement

<a id="research-extension--e21-a-log-likelihood-ratio-reward"></a>

### E.2.1 A log-likelihood-ratio reward

Binary matches can be sparse. Alternatively, ask whether a thought improves prediction of the observed continuation. Let $`p_\omega(v\mid u,c)`$ be a thought-conditioned predictor and $`p_{\bar\omega}(v\mid u)`$ a no-thought baseline. Define

```math
R_{\mathrm{gain}}(u,v,c)
=\log p_\omega(v\mid u,c)-\log p_{\bar\omega}(v\mid u).
\qquad\text{(20.14)}
```

First freeze both predictors and optimize only the thought policy $`\pi_\theta(c\mid u)`$. The gradient is

```math
\nabla_\theta J
=\mathbb E[R_{\mathrm{gain}}\nabla_\theta\log\pi_\theta(c\mid u)].
\qquad\text{(20.15)}
```

At fixed $`u,c`$, expectation over $`p_{\mathrm{data}}(v\mid u)`$ gives

```math
\begin{aligned}
\mathbb E_v[R_{\mathrm{gain}}]
&=\sum_vp_{\mathrm{data}}(v\mid u)
\log\frac{p_\omega(v\mid u,c)}{p_{\bar\omega}(v\mid u)}\\
&=H(p_{\mathrm{data}},p_{\bar\omega})
-H(p_{\mathrm{data}},p_\omega(\cdot\mid u,c)).
\end{aligned}
\qquad\text{(20.16)}
```

The expected score is the reduction in cross-entropy relative to the baseline. This is a scoring identity. A positive score on one sample says that the predictor assigns that sample more probability; it does not prove the thought's semantic correctness.

<a id="research-extension--example-202-two-thoughts-with-opposite-predictive-effects"></a>

### Example 20.2: Two thoughts with opposite predictive effects

Suppose the next command in a navigation record is `D`. Its probability without a thought is $`0.25`$. Thought $`c_1`$ changes it to $`0.5`$, and thought $`c_2`$ changes it to $`0.125`$. Therefore,

```math
R_1=\log2\approx0.6931,\qquad
R_2=-\log2\approx-0.6931.
\qquad\text{(20.17)}
```

If the thoughts are equally likely, mean reward is zero. With $`P(c_1)=\sigma(\alpha)`$, the derivative at probability $`1/2`$ is

```math
\frac{\partial J}{\partial\alpha}
=\frac14(R_1-R_2)=\frac12\log2\approx0.3466.
\qquad\text{(20.18)}
```

An ascent step increases the first thought's probability. The calculation concerns the specified prediction score; it provides no general guarantee that probability-improving explanations are truthful.

<a id="research-extension--e22-quiet-star-and-rlp"></a>

### E.2.2 Quiet-STaR and RLP

Quiet-STaR generates internal thoughts at text positions and obtains REINFORCE feedback from prediction of subsequent observed tokens. Its implementation includes parallel thought generation and a prediction-mixing head. [2] Text therefore supplies feedback without requiring a human-written rationale at every training position.

Quiet-STaR also includes a negative-log-likelihood loss for predicting observed text. That term trains the prediction/mixing components and supplies a next-token signal to the base model, alongside the REINFORCE update for rationale generation. Its v2 procedure suppresses negative rewards in the latter term as a stability heuristic; the paper explicitly notes possible bias. [2, Section 4.4.3] The method thus combines learning which thoughts to generate with learning to predict from them. The frozen-predictor derivation above isolates only the first mechanism.

RLP, *Reinforcement as a Pretraining Objective*, v2 compares a thought-conditioned predictor with a no-thought EMA teacher using a reward of the form (20.14). It shares network parameters between thought generation and prediction, while stopping the reward-scoring gradient in the policy update. [3, Section 2]

**Version-specific reading.** Section 2.4 and Algorithm 1 of v2 specify no additional standard NTP loss; policy updates act on generated thought tokens. The introduction also mentions interleaving with likelihood training, which conflicts with that explicit description. Here we follow the stated method and algorithm and do not infer an unreported training configuration. The inconsistency remains a limitation of the source, rather than evidence for an unspecified mixed objective.

Its corrected group advantage is

```math
\widehat A_i=\frac{K}{K-1}(R_i-\bar R),
\qquad\bar R=\frac1K\sum_jR_j.
\qquad\text{(20.19)}
```

This equals the leave-one-out advantage. The update also uses token ratios, clipping, and thought-length normalization. Unbiasedness of the baseline component does not establish unbiasedness of the entire clipped, normalized procedure with a changing scorer.

<a id="research-extension--e23-shared-parameters-require-a-precise-derivative"></a>

### E.2.3 Shared parameters require a precise derivative

If the scorer also uses current parameters, the reward is $`R_\theta(c)`$. The full derivative is

```math
\nabla_\theta\mathbb E_{c\sim\pi_\theta}[R_\theta(c)]
=\mathbb E[R_\theta(c)\nabla_\theta\log\pi_\theta(c)]
+\mathbb E[\nabla_\theta R_\theta(c)].
\qquad\text{(20.20)}
```

Detaching the reward retains only the first term. One interpretation freezes the scored rewards for an update and optimizes behavior against them. When shared network parameters later change, the scorer may change too. This can be an intentional algorithm, but its update is not the full derivative in (20.20).

The cross-entropy identity (20.16), the policy-gradient property for a frozen reward, and the stability of a shared-network implementation are separate statements. Approximate finite-step optimization, clipping, function approximation, and a moving scorer do not inherit a monotonic-improvement guarantee from that identity. The derivative distinction here is our independent analysis of the stated objective; it should not be attributed to a stronger theorem in [3].

<a id="research-extension--e24-what-group-centering-removes"></a>

### E.2.4 What group centering removes

For one prefix, suppose the baseline score $`B=\log p_{\bar\omega}(v\mid u)`$ is identical for all sampled thoughts. Let their conditioned scores be $`S_i`$. Since $`R_i=S_i-B`$,

```math
R_i-\bar R=(S_i-B)-(\bar S-B)=S_i-\bar S.
\qquad\text{(20.21)}
```

Thus, the common baseline cancels from a purely group-centered policy coefficient. It may still support reporting absolute improvement or an additional filtering or scaling step. To claim that it changes the centered coefficient, one must identify such an additional operation. This conclusion is an algebraic analysis of the objective.

---

**Further discussion: Expected log probability and log expected probability**

For fixed $`u,v`$, define the marginal predictor

```math
\widetilde p(v\mid u)=\mathbb E_{c\sim\pi}[p_\omega(v\mid u,c)].
```

Concavity of the logarithm gives

```math
\mathbb E_c\log p_\omega(v\mid u,c)
\leq\log\widetilde p(v\mid u).
```

Equality holds when all thoughts with positive probability assign the same probability to this $`v`$. Optimizing the expected sampled-thought log score can therefore be viewed as optimizing a lower bound on the marginal log score. An increase of a lower bound does not by itself imply that every finite update increases its upper-bounded quantity, especially when the scorer also changes.

---


<a id="research-extension--references"></a>

## References

1. Qingxiu Dong et al. **Reinforcement Pre-Training.** arXiv:2506.08007v1, 9 June 2025. Section 3 and equation (3) define prefix-matching rewards; Section 3.3 specifies the starting model and corpus. [Paper](https://arxiv.org/html/2506.08007v1).
2. Eric Zelikman et al. **Quiet-STaR: Language Models Can Teach Themselves to Think Before Speaking.** arXiv:2403.09629v2, 18 March 2024. Sections 4.3–4.4 cover prediction mixing, rationale-policy feedback, the additional likelihood loss, and negative-reward suppression. [Paper](https://arxiv.org/html/2403.09629v2).
3. Ali Hatamizadeh et al. **RLP: Reinforcement as a Pretraining Objective.** ICLR 2026 camera-ready; arXiv:2510.01265v2, 1 March 2026. Section 2, equations (5)–(8), and Algorithm 1 support the specified reward and update. Sections E.2.3–E.2.4 of this appendix separately analyze shared-parameter differentiation and baseline cancellation. [Paper](https://arxiv.org/html/2510.01265v2).

[Return to Chapter 20](#chapter-20) · [English contents](#contents)

---
