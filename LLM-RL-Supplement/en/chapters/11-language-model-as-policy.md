# Chapter 11: From Language Modeling to Sequential Decision-Making

![Figure 11.1: Where we are in this book](../../examples/figures/map-11-en.svg)

**Figure 11.1** Where we are in this book.

Chapter 9 of the original book replaced tabular policies with parameterized functions, and Chapter 10 added value estimation to the policy update. A language model is also a parameterized function that outputs probabilities, so it can be studied as a policy too. This chapter shows how to describe language generation as a decision problem, how a target token supplied by a dataset differs from an action sampled by a policy, and what pretraining, supervised fine-tuning, preference learning, and reinforcement learning each optimize. Readers should be familiar with the states, actions, and trajectories in Chapter 1 of the original book and the policy gradient in Chapter 9.

## 11.1 Motivation: Why does one model need several training methods?

Consider a task in which a model must describe a route from the upper-left corner of a small grid to the lower-right corner. It may produce either of two successful routes, or it may stop before reaching the goal. We would like the model to understand the task, produce valid commands, and choose a preferred route when several routes are valid.

These requirements lead to different learning signals. Reading route descriptions can teach the relationship between commands and the environment. Following demonstrations can teach an answer format. Comparing two routes can express a preference. Executing a generated route can provide a success or failure reward. All these procedures may update a neural network by gradient descent, but they use different data distributions, objectives, and gradient estimates.

The original book has already explained how to optimize a parameterized policy. We now apply that idea to language generation: the next-token distribution becomes a policy, and a response becomes a sequence of actions. The point that needs care is which quantities are random in each training procedure, and who samples them. We will answer the following questions in the remainder of this chapter.

- How can language generation be described as a decision process? (Sections 11.2 and 11.3)
- What do pretraining and supervised fine-tuning optimize? (Section 11.4)
- When the model is updated by the rewards of its own responses, how is the gradient computed? (Section 11.5)
- How do real training pipelines combine these updates, and what needs care in the code? (Sections 11.6 and 11.7)

We first settle the basic questions in a small problem that can be worked by hand, and then return to real training pipelines. The Llama 3, InstructGPT, and DeepSeek-R1 reports give concrete examples; their stages and ordering differ [1–3].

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

Readers may recognize the 2×2 grid of Figure 4.2 in the original book. The cells $`(0,0),(0,1),(1,0),(1,1)`$ are $`s_1,s_2,s_3,s_4`$ there, and the commands `U`, `R`, `D`, and `L` are the actions $`a_1,a_2,a_3,a_4`$. The rules differ in four respects.

- In the original book, $`s_2`$ is a forbidden cell, and entering it or hitting the boundary gives $`-1`$. Here there is no forbidden cell, and an attempted move outside the grid costs nothing; the position simply does not change. From $`s_1`$, only going down and then right is optimal in the original book, whereas going right and then down succeeds equally well here.
- In the original book, every step has a reward. Here a reward is given only once, after the whole response has been written.
- In the original book, $`a_5`$ means staying still. The process does not end, and staying at the target collects the reward again and again. Here `STOP` ends the response.
- In the original book, a state is a cell. Here a state is the prefix written so far, so `R D` and `D R` lead to the same cell but are two different states. Section 11.3 gives the formal definition.

For now, the model generates the entire response before receiving feedback. In [Chapter 19](19-multiturn-agent-rl.md), it will instead take an action, receive an observation, and then decide what to do next.

To keep the calculations small, first restrict the response space to three possibilities. Figure 11.2 shows the corresponding routes.

| Response | Command sequence | Length $`T`$, including `STOP` | Reward $`R(x,y)`$ |
|---|---|---:|---:|
| $`y_A`$ | `R D STOP` | 3 | 1 |
| $`y_B`$ | `D R STOP` | 3 | 1 |
| $`y_C`$ | `R STOP` | 2 | 0 |

![Figure 11.2: The four-cell grid and the routes of the three responses](../../examples/figures/grid-routes-en.svg)

**Figure 11.2** The four-cell grid and the routes of the three responses. $`y_A`$ goes right and then down, and $`y_B`$ goes down and then right; both reach the goal. $`y_C`$ stops after one step to the right and remains in the upper-right cell.

A real language model has a much larger vocabulary and response space. The three probabilities below sum to 1 only because we have restricted the responses to these three.

### 11.2.2 From response probabilities to token probabilities

Suppose the response probabilities are

```math
\pi(y_A\mid x)=\frac12,\qquad
\pi(y_B\mid x)=\frac14,\qquad
\pi(y_C\mid x)=\frac14.
\qquad\text{(11.1)}
```

A language model outputs one token at a time, so we also need the conditional probability at each position. We can recover it by adding the probabilities of responses that share a prefix and then conditioning. For example,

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

Conversely, multiplying the conditional probabilities along a path gives back the response probability; for example, $`P(y_A)=(3/4)(2/3)(1)=1/2`$. The probability at a single position therefore does not tell us how likely the complete response is.

```mermaid
flowchart TD
    S["Empty prefix"] -->|"R: 3/4"| R["R"]
    S -->|"D: 1/4"| D["D"]
    R -->|"D: 2/3"| A["R D STOP: reward 1"]
    R -->|"STOP: 1/3"| C["R STOP: reward 0"]
    D -->|"R: 1"| B["D R STOP: reward 1"]
```

The leaves include the final `STOP`. It has probability 1 on the two successful paths, but this is not true in general, so the formulas below always include termination tokens explicitly.

## 11.3 A language model as a decision process

We have just used prefixes, next-step choices, and path probabilities. We now give them the notation of the original book. Let an input be sampled as $`x\sim\mathcal D`$, and let the generated response be $`y=(a_1,\ldots,a_T)`$. At step $`t`$, define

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

A response must end somewhere. Assume at most $`H`$ actions can be generated. A response that produces EOS ends immediately. A prefix that reaches $`H`$ without EOS is recorded as a separate, truncated outcome. In both cases, (11.3) multiplies only the probabilities of actions that were actually sampled. Truncation is decided by the budget rule, not chosen by the model, so we must not add an EOS action and multiply by its probability. EOS-terminated and truncated outcomes together form a finite sample space whose probabilities sum to 1. An unbounded-length model would require additional conditions, such as almost-sure termination.

If the task gives a reward only when the response is complete, write

```math
r_t=0\quad(t\lt T),\qquad r_T=R(x,y),\qquad
G_t=\sum_{k=t}^{T}\gamma^{k-t}r_k.
\qquad\text{(11.4)}
```

Throughout this supplement, $`r_t`$ denotes the reward received **after** action $`a_t`$. The original book often writes that reward as $`r_{t+1}`$; this is only an index shift. In our finite-horizon example, the objective is final success, and we take $`\gamma=1`$. Every generated position then has the same return $`R(x,y)`$. Long responses make sampling and credit assignment harder, but introducing $`\gamma\lt1`$ changes the objective and needs its own justification.

**Response-level and token-level descriptions.** We can also treat the entire response $`y`$ as one action in a contextual bandit. This description is useful for DPO, group baselines, and response-level KL divergence. The token-level description retains prefixes, stopping decisions, intermediate values, and process rewards. When both describe the same response distribution and terminal objective, they are consistent. Length normalization, local clipping, and other approximations can make their implemented update rules differ.

## 11.4 The objectives of conventional pretraining and supervised fine-tuning

Equation (11.3) tells us how much probability the model gives to a response. It does not say which responses should become more probable. The most direct answer is to take existing text and increase its probability, which is what pretraining and supervised fine-tuning both do. We first examine what they fit, so that we can see what changes when the model generates its own responses and is updated by reward.

### 11.4.1 The dataset supplies the next token

Let a text sequence in the corpus be $`z=(z_1,\ldots,z_N)`$. Conventional autoregressive pretraining minimizes the negative log-likelihood

```math
\mathcal L_{\mathrm{NTP}}(\theta)
=-\mathbb E_{z\sim\mathcal D_{\mathrm{text}}}
\left[\sum_{t=1}^{N}\log\pi_\theta(z_t\mid z_{\lt t})\right].
\qquad\text{(11.5)}
```

Both the prefix and the target token come from the dataset. This practice is called *teacher forcing*: even if the model predicts an incorrect token at one position, later prefixes still use the original text in the data.

What does the model learn from such training? For a fixed prefix $`s`$, let $`p_{\mathrm{data}}(a\mid s)`$ be the data distribution. Its cross-entropy with the model satisfies

```math
\begin{aligned}
H(p_{\mathrm{data}},\pi_\theta)
&=-\sum_a p_{\mathrm{data}}(a\mid s)\log\pi_\theta(a\mid s)\\
&=H(p_{\mathrm{data}})
+D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert\pi_\theta).
\end{aligned}
\qquad\text{(11.6)}
```

The entropy of the data distribution does not depend on $`\theta`$. Thus, with a sufficiently expressive model and successful optimization, minimizing cross-entropy fits the data's conditional distribution. The policy optimization in Chapter 12 also contains a KL regularizer, whose direction is the opposite of the one here.

### 11.4.2 Supervised fine-tuning changes the data and the scored positions

Pretraining teaches the model how its corpus continues, whereas we want it to respond as asked. Supervised fine-tuning, or SFT, therefore uses data consisting of an input and a demonstrated response $`(x,y^*)`$. A common objective is

```math
\mathcal L_{\mathrm{SFT}}(\theta)
=-\mathbb E_{(x,y^*)\sim\mathcal D_{\mathrm{demo}}}
\sum_t m_t\log\pi_\theta(y_t^*\mid x,y_{\lt t}^*).
\qquad\text{(11.7)}
```

The mask $`m_t`$ specifies whether a position contributes to the loss. For example, a training procedure may score assistant responses while excluding user inputs, padding, and selected template positions. The mask is part of the training objective and must be specified together with the data format.

Comparing (11.5) with (11.7) shows that pretraining and SFT both use maximum likelihood. They differ in their data sources, task distributions, formatting, and loss masks. Whether a training procedure is reinforcement learning does not depend on using Adam or SGD; it depends on the objective and on who samples the data.

### 11.4.3 A counterexample: Matching a sampled label is not maximum likelihood

A natural question arises here. If a correct guess of the next token earns 1 point, is maximum likelihood not already maximizing a reward? A small example answers this.

Suppose that, after one fixed prefix, the dataset contains token $`A`$ with probability $`0.7`$ and token $`B`$ with probability $`0.3`$. Let the model assign probability $`p`$ to $`A`$. Maximum likelihood solves

```math
\min_p\ -0.7\log p-0.3\log(1-p).
\qquad\text{(11.8)}
```

For $`0\lt p\lt1`$, the derivative is

```math
-\frac{0.7}{p}+\frac{0.3}{1-p}
=\frac{p-0.7}{p(1-p)}.
```

It is negative for $`p\lt0.7`$ and positive for $`p>0.7`$, so the unique minimum is $`p=0.7`$.

Now score correct guesses instead. The model samples a token, the dataset independently supplies a token, and the model receives reward 1 if the two match. The expected reward is

```math
J_{\mathrm{match}}(p)=0.7p+0.3(1-p)=0.3+0.4p.
\qquad\text{(11.9)}
```

This objective is maximized at $`p=1`$. It rewards always selecting the more frequent token, whereas cross-entropy fits the entire conditional distribution.

Both procedures use the same labels, yet their optima differ, so the source of the data does not determine the objective. What differs is the thing being scored. Cross-entropy looks at the probability the model gives to tokens in the data; the expected reward evaluates tokens sampled by the model itself. The grid task is of the second kind: nobody tells the model what to output at each step, and the verifier judges only the finished route. The distribution under the expectation then depends on $`\theta`$. How do we compute its gradient?

## 11.5 Deriving a policy gradient from response rewards

We now let the model generate its own responses and maximize

```math
J(\theta)=\mathbb E_{x\sim\mathcal D}
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}[R(x,y)].
\qquad\text{(11.10)}
```

The gradient of this objective can be written as an expectation over responses.

**Theorem 11.1 (Policy gradient for a language model).** Suppose that there are finitely many inputs and responses, every response has positive probability, the policy is differentiable in $`\theta`$, and the reward function and the input distribution do not depend on $`\theta`$. Then the gradient of (11.10) is

```math
\nabla_\theta J(\theta)
=\mathbb E_{x\sim\mathcal D}
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}
\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\qquad\text{(11.11)}
```

The proof takes only a few lines. Fix an input $`x`$ and let $`J_x`$ be the expected reward on that input. Then

```math
\begin{aligned}
\nabla_\theta J_x
&=\nabla_\theta\sum_y\pi_\theta(y\mid x)R(x,y)\\
&=\sum_y\nabla_\theta\pi_\theta(y\mid x)R(x,y)\\
&=\sum_y\pi_\theta(y\mid x)
\nabla_\theta\log\pi_\theta(y\mid x)R(x,y)\\
&=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}
\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
\end{aligned}
```

The third line uses $`\nabla p=p\nabla\log p`$, and the last line uses (11.3). Taking the expectation over $`x`$ gives (11.11).

This theorem says the same thing as Theorem 9.1 of the original book. Given $`(s_t,a_t)`$, the conditional expectation of $`R(x,y)`$ is the action value $`q_\pi(s_t,a_t)`$. Expanding the expectation above by position and prefix therefore gives

```math
\mathbb E_{y\sim\pi_\theta}\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right]
=\sum_{t=1}^{H}\sum_s P_{\pi_\theta}(T\ge t,\ s_t=s\mid x)
\sum_a\pi_\theta(a\mid s)\,\nabla_\theta\log\pi_\theta(a\mid s)\,q_\pi(s,a).
```

This has exactly the shape of (9.8) in the original book: weight the states, then sum over the actions, with $`\pi_\theta\nabla_\theta\log\pi_\theta`$ equal to $`\nabla_\theta\pi_\theta`$. The state distribution $`\eta(s)`$ is replaced by the probability of reaching prefix $`s`$, summed over positions. It is not normalized; its total is the average response length. The action value is not known in advance, and estimating it by the return of a complete response is the REINFORCE algorithm of Section 9.4 of the original book [4].

The differentiated quantity is always the policy probability, so the reward need not be differentiable. A discrete outcome such as successful navigation or a passed program test can serve directly as a reward.

Equation (11.11) is an expectation and can be estimated from samples. For $`B`$ independent input-response samples, an estimator is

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
$`\nabla_\theta\widehat{\mathcal L}_{\mathrm{PG}}=-\widehat g`$. Gradient descent on this sample loss therefore performs a stochastic ascent step on expected reward. The loss is written only to produce the correct gradient; its numerical value is not the expected return $`J`$.

We assumed above that the reward does not depend on $`\theta`$. This can fail, as when a KL penalty contains the current policy's log probability. We must then recompute the total derivative instead of simply stopping the gradient through the reward. Chapter 12 will show that, for the KL penalty, the extra term has expectation zero as long as the responses are sampled from the current policy.

### Example 11.1: Update directions for three responses

In which direction does (11.11) push the policy? Assign logits $`\theta_A,\theta_B,\theta_C`$ to the three responses, and use a softmax to obtain (11.1). The derivative of a softmax probability is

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

A real language model parameterizes the token policy and does not assign one logit to each response, so we repeat the calculation with a different parameterization. Let $`p`$ be the probability of choosing `R` at the first position and $`q`$ the probability of choosing `D` after prefix `R`. All other actions remain deterministic. The three leaf probabilities are $`\pi(y_A)=pq`$, $`\pi(y_B)=1-p`$, and $`\pi(y_C)=p(1-q)`$. Since only $`y_A`$ and $`y_B`$ receive reward 1,

```math
J(p,q)=pq+(1-p)=1-p(1-q).
\qquad\text{(11.16)}
```

Take $`p=3/4`$, $`q=2/3`$, with $`p=\sigma(\theta_p)`$ and $`q=\sigma(\theta_q)`$. Here $`\sigma(z)=1/(1+e^{-z})`$ maps an unconstrained logit to a probability and satisfies $`\sigma'(z)=\sigma(z)(1-\sigma(z))`$. The chain rule therefore gives

```math
\frac{\partial J}{\partial\theta_p}
=-p(1-p)(1-q)=-\frac1{16},\qquad
\frac{\partial J}{\partial\theta_q}
=pq(1-q)=\frac16.
\qquad\text{(11.17)}
```

Under the present policy, choosing `D` first always succeeds. The update therefore reduces the first-step probability of `R`, while also increasing the probability of continuing with `D` after `R`. Both changes improve expected success. Different parameterizations have different coordinate gradients, so the individual entries of (11.15) and (11.17) should not be compared directly.

## 11.6 Locating the stages of a training pipeline

We now have two basic updates. SFT increases the log probability of responses supplied by a dataset. REINFORCE increases the log probability of responses sampled by the model itself, weighted by reward. Real pipelines combine such updates in different orders and insert reward models and preference learning between them. With many stages, the names are easily confused. For an unfamiliar stage, ask four questions: Where do the data come from? What feedback is available? Which objective is optimized? How are samples generated and parameters updated? The table below lists the common stages by these questions. Some of the names appear here for the first time. For now, it is enough to see which data each row uses and what it aims for; the methods themselves come later: reward modeling in Chapter 12, reinforcement learning from human feedback (RLHF) and its usual optimizer PPO in Chapter 13, direct preference optimization (DPO) in Chapter 14, RLVR in Chapter 17, multi-turn agents in Chapter 19, and filtering and distillation in Chapter 21.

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

How do actual models combine these stages? Here are four documented examples.

| Documented model | Post-training arrangement relevant here | What the example teaches |
|---|---|---|
| InstructGPT | Demonstration SFT → comparison reward model → PPO, with a pretraining-likelihood mixture in PPO-ptx [2] | Learning the evaluator and optimizing the policy are separate steps |
| Llama 3 | Repeated reward-ranked selection, SFT, and DPO on refreshed data [1] | DPO can coexist with a reward model used elsewhere in the pipeline |
| Llama 4 | Lightweight SFT → online RL → lightweight DPO [5] | Preference fitting and online reward optimization can serve different stages |
| DeepSeek-R1 | Cold-start SFT, reasoning RL, selected-data SFT, and a later mixed-task RL stage [3] | Successful RL outputs can become the next stage's supervised data |

The “cold start” of DeepSeek-R1 is a round of SFT on a few thousand demonstrations before RL, which teaches the model to write out its reasoning in a clear and readable form. The R1-Zero experiment, in contrast, omits this step [3]. Chapter 21 explains in detail which data each R1 stage uses and which model it continues from.

Public descriptions sometimes name only a class of methods. Llama 4's official description, for example, states that online RL is used but does not identify the optimizer [5]. When a closed-model report says “reasoning RL,” we should likewise not equate it with a familiar algorithm.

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

The diagram connects these stages; each edge indicates one possible data or model dependency. The main path starts from conventional pretraining. Continued training on raw text with an RL objective remains a research direction; see the brief introduction in Chapter 21 and Appendix E.

## 11.7 From equations to training tensors

Many later methods start from (11.12). Before turning it into code, we need to settle two questions. Which tokens does the sum include? If we replace the sum with an average, is the objective still the same?

### 11.7.1 Which tokens are actions?

A policy gradient sums only over actions actually generated by the model. Prompt tokens are supplied by the user or dataset; they condition the policy and are not counted in the response log probability. Tool outputs in a multi-turn task are supplied by the environment and are not counted either. These tokens often share a training tensor with generated tokens, so a mask must separate them.

EOS is generated by the model and is an action. Removing it from a response probability can discard a learning signal about when to stop. Padding only aligns tensors and does not represent an action, so it must be excluded.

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

The generation policy must match the policy at which the gradient is evaluated, so each batch of trajectories is used once and discarded. The condition fails if we cache trajectories, update repeatedly on the same responses, or change the sampling distribution through temperature or top $`p`$ sampling. Chapter 13 discusses how to reuse trajectories locally, and Chapter 20 discusses how to correct for a different behavior policy.

## 11.8 Summary

This chapter described language generation as a sequential decision-making process and compared the objectives of several training methods. The contents are summarized as follows.

- Section 11.2 introduced a four-cell grid and three responses, and showed how response probabilities and token probabilities can be converted into each other. Later chapters keep returning to this small problem because every expectation in it can be computed by hand.
- Section 11.3 described generation in the notation of the original book. An action is a token, a state is the input together with the tokens generated so far, and the response probability is the product of the token probabilities along the way. With this description, the policy gradient method applies directly to language models.
- Section 11.4 introduced pretraining and supervised fine-tuning. Both are maximum likelihood: the dataset supplies the prefixes and the target tokens. They differ in their data and in which positions are scored.
- Section 11.4.3 compared maximum likelihood with a reward for matching a sampled label. The two use the same labels but have different optima, so we cannot tell from the data alone which objective is being optimized.
- Section 11.5 derived the policy gradient from response rewards and stated it as Theorem 11.1. This is the most important result in this chapter. It is the form that Theorem 9.1 of the original book takes for a language model. Only the policy probability is differentiated, so a discrete outcome such as success or failure can serve as the reward.
- Section 11.6 placed the training stages of real models side by side. The names vary, but each stage can be understood by asking about its data, feedback, objective, and method of sampling and updating.
- Section 11.7 turned the gradient estimator into Algorithm 11.1. Two details must be handled correctly: only tokens generated by the model count as actions, and replacing a sum over tokens by an average within each response generally changes the objective.

In this chapter, the reward was given by a verifier. Many language tasks have no such verifier, and it is easier to say which of two responses is better. The next chapter shows how to learn a reward from such comparisons and how far the policy should pursue it.

## 11.9 Questions and answers

**Q: Pretraining also favors correct tokens. Why is it usually not called RL?**

Maximum likelihood can be given various reward or control interpretations, but the actual training rule still matters. Conventional next-token prediction evaluates dataset-provided prefixes and labels and differentiates cross-entropy. In (11.10), the expectation is over responses sampled by the policy. Equations (11.8) and (11.9) show that these two kinds of objective can have different optima.

**Q: Generation is sequential. Does every language model training method therefore optimize an MDP objective?**

Not necessarily. The generation process can be modeled as sequential decision-making, while training may still use imitation, preference classification, or another criterion. How the model generates and what its training optimizes are two different matters and should be described separately.

**Q: If only the final answer is scored, do earlier tokens receive no gradient?**

They do receive one. Equation (11.11) differentiates the log probability of the entire response. Every policy-generated token can receive a learning signal. The difficulty is variance and credit assignment: a single terminal score does not identify each token's contribution.

**Q: Is the full text prefix always the complete state of an agent?**

It is sufficient for the generation problem defined in this chapter. A tool environment may contain hidden state, and a context window may omit part of the history. Chapter 19 distinguishes the environment state from the agent's visible history.

## 11.10 Exercises and solutions

### Exercise 11.1: Constructing a token policy from response probabilities

Replace the probabilities in (11.1) with $`(0.2,0.5,0.3)`$. Construct consistent prefix probabilities and calculate the success rate.

**Solution.** At the first position, $`P(R)=0.5`$ and $`P(D)=0.5`$. After `R`, $`P(D)=0.2/0.5=0.4`$ and $`P(STOP)=0.6`$. The remaining actions stay deterministic. The success rate is $`0.2+0.5=0.7`$.

### Exercise 11.2: The policy gradient under a softmax parameterization

Prove (11.14) for softmax probabilities. Explain why the three gradient components sum to zero.

**Solution.** Substitute
$`\partial\pi_j/\partial\theta_i=\pi_j(\mathbf1\lbrace i=j\rbrace -\pi_i)`$
into the derivative of $`J=\sum_j\pi_jR_j`$. This gives $`\pi_i(R_i-J)`$. Summing over $`i`$ yields $`J-J\sum_i\pi_i=0`$.

### Exercise 11.3: Length averaging and per-position coefficients

Two responses have reward 1 and lengths 2 and 10. If a position in each has the same score-function gradient, how do the coefficients at those positions compare under per-response length averaging? Can we conclude that the shorter response's total probability must increase more?

**Solution.** The coefficients differ by a factor of 5. We cannot conclude from this how the complete response probabilities change. The number of positions, the directions of their score-function gradients, and parameter sharing also affect the update.

### Exercise 11.4: Optima of cross-entropy and the matching reward

Replace the data probabilities in (11.9) with $`(q,1-q)`$. Find the optimum $`p`$ for cross-entropy and for the matching reward.

**Solution.** Cross-entropy is minimized at $`p=q`$. The matching reward is
$`1-q+p(2q-1)`$, so its optimum is $`p=1`$ if $`q>1/2`$ and $`p=0`$ if $`q\lt1/2`$. Every $`p`$ is optimal when $`q=1/2`$. Thus reporting the true distribution is not the unique optimum of the matching reward, which is not a strictly proper scoring rule.

## References

1. Grattafiori et al. *The Llama 3 Herd of Models*. 2024; checked version: arXiv v3, 23 November 2024. Sections 3–4 describe pretraining and post-training. [Paper](https://arxiv.org/abs/2407.21783v3).
2. Ouyang et al. *Training language models to follow instructions with human feedback*. NeurIPS 2022; checked version: arXiv v1, 4 March 2022. Section 3 and Figure 2 describe the demonstration, reward-model, and policy-optimization stages. [Paper](https://arxiv.org/abs/2203.02155v1).
3. DeepSeek-AI et al. *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. First released in 2025; checked version: arXiv v2, 4 January 2026. Describes R1-Zero, cold-start R1, and distillation. [Paper](https://arxiv.org/abs/2501.12948v2).
4. Williams, R. J. *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning*. *Machine Learning* 8, 229–256, 1992. The original REINFORCE paper. [Published article](https://doi.org/10.1007/BF00992696).
5. Meta. *The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation*. 2025. “Post-training our new models” documents the lightweight SFT, online RL, and lightweight DPO sequence. [Official article](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).

The grid, probability tables, and numerical derivations in this chapter are teaching constructions.

---

[Contents](../README.md) · [Next: From Preferences to Rewards and KL Regularization](12-reward-and-kl.md)
