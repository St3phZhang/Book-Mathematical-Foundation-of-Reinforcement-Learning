# Chapter 11: From Language Modeling to Sequential Decision-Making

![Figure 11.1: Where we are in this book](../../examples/figures/map-11-en.svg)

**Figure 11.1** Where we are in this book.

Chapter 9 of the original book replaced tabular policies with parameterized functions, and Chapter 10 added value estimation to the policy update. A language model is also a parameterized function that outputs probabilities, so it can be studied as a policy too. This chapter describes language generation as a decision problem, separates a target token supplied by a dataset from an action sampled by the policy, and then examines what pretraining, supervised fine-tuning, and reinforcement learning each optimize. Readers should be familiar with the states, actions, and trajectories in Chapter 1 of the original book and the policy gradient in Chapter 9.

Read the sections in order; later chapters use this notation and the result of Section 11.5 throughout.

## 11.1 Motivation: Why does one model need several training methods?

Suppose we ask a model to solve a primary-school word problem: Ming has 3 pens and buys 4 more; how many pens are there? The expression should be written first and then the answer. Both 3+4=7 and 4+3=7 are correct. The model may produce either of them, or it may write the expression and stop without giving an answer. We would like the model to understand the problem, answer in the requested format, and choose the way of writing that people prefer when several are correct.

These requirements call for different learning signals. Reading large amounts of text teaches arithmetic and how such problems are phrased. Following demonstrations teaches the answer format. When several ways of writing are correct, human comparisons show which one to choose, and whether an answer is right can be checked by a program. All these signals update the network by gradient descent, but they differ in where the samples come from, what is optimized, and how the gradient is estimated.

The original book has already explained how to optimize a parameterized policy. To apply those methods to language generation, we only need to look at it differently: the next-token distribution is a policy, and a response is a sequence of actions. We will answer the following questions in the remainder of this chapter.

- How can language generation be described as a decision process? (Sections 11.2 and 11.3)
- What do pretraining and supervised fine-tuning optimize? (Section 11.4)
- When the model is updated by the rewards of its own responses, how is the gradient computed? (Section 11.5)
- How do real training pipelines combine these updates, and what needs care in the code? (Sections 11.6 and 11.7)

We first settle the basic questions in a small problem that can be worked by hand, and then return to real training pipelines.

## 11.2 One word problem and three responses

### 11.2.1 The problem, the tokens, and the verifier

We introduce a word problem that will be used throughout this supplement. The input $`x`$ given to the model is: “Ming has 3 pens and buys 4 more. How many pens are there? Write the expression, then the answer.” The model writes its response from left to right, one token at a time. A token is the smallest unit of text that the model reads and writes, roughly a word or a piece of a word. We separate the tokens of a response by spaces and begin with four of them.

| Token | Meaning |
|---|---|
| `3+4` | Write the expression in the order of the story: the 3 pens Ming had, then the 4 he bought |
| `4+3` | Write the expression in the opposite order |
| `=7` | Write the result |
| `EOS` | End the response |

To keep the arithmetic short, we count `3+4` as a single token, and `=7` as another; a real tokenizer would split them more finely. `EOS` is the end-of-sequence token of a language model. The model writes it itself, to say that the response is complete. After the response ends, a program called the *verifier* scores it. The verifier takes the number after the last equals sign. The reward is 1 if this number is 7 and 0 otherwise. A response with no equals sign has given no answer and also receives 0. The verifier looks only at the final result and ignores the order of the expression, so `3+4` and `4+3` are equally acceptable to it.

Readers may wonder what an arithmetic problem has to do with walking through the grid world of the original book. Both are made of decisions taken one step at a time, and both can be described by states, actions, and rewards. Compared with the grid of Chapter 1 of the original book, there are four differences, and most of the later difficulties come from them.

- States. In the original book, a state is a cell. Here a state is the problem together with the prefix written so far, so `3+4 =7` and `4+3 =7` give the same answer but are two different states. A prefix only grows, so no state is ever visited twice.
- Actions. In the original book, every cell offers the same five actions: up, right, down, left, and staying still. Here an action is the next token, and a real model chooses it from a large vocabulary at every step.
- Rewards. In the original book, every step has a reward. Here a reward is given only once, after the whole response has been written, and a correct expression earns nothing by itself. It is therefore hard to see which step mattered, a problem taken up in Chapter 13.
- Termination. In the original book, $`a_5`$ means staying still. The process does not end, and staying at the target collects the reward again and again. Here the response is over as soon as `EOS` is written.

For now, the model generates the entire response before receiving feedback. In [Chapter 19](19-multiturn-agent-rl.md), it will instead call a tool partway through, read what comes back, and then decide what to do next.

To keep the calculations small, first restrict the response space to three possibilities. Figure 11.2 shows them.

| Response | Token sequence | Length $`T`$, including `EOS` | Reward $`R(x,y)`$ |
|---|---|---:|---:|
| $`y_A`$ | `3+4 =7 EOS` | 3 | 1 |
| $`y_B`$ | `4+3 =7 EOS` | 3 | 1 |
| $`y_C`$ | `3+4 EOS` | 2 | 0 |

![Figure 11.2: Tokens and verifier results for the three responses](../../examples/figures/answer-tokens-en.svg)

**Figure 11.2** Tokens and verifier results for the three responses. $`y_A`$ and $`y_B`$ write the expression in opposite orders, and both are correct. $`y_C`$ ends after the expression, gives no answer, and receives 0.

The mistake among the three responses is a missing answer, not a wrong sum. This makes the moment of writing `EOS` a real choice for the model, and it gives responses of different lengths; both are needed later. Wrong sums such as `=8` join in from Chapter 16 on.

### 11.2.2 From response probabilities to token probabilities

Suppose the response probabilities are as follows. Unless a source is given, the numbers in the examples of this book are chosen for easy calculation by hand.

```math
\pi(y_A\mid x)=\frac12,\qquad
\pi(y_B\mid x)=\frac14,\qquad
\pi(y_C\mid x)=\frac14.
\qquad\text{(11.1)}
```

A language model outputs one token at a time, so we also need the conditional probability at each position. We can recover it by adding the probabilities of responses that share a prefix and then conditioning. For example,

```math
P(\texttt{3+4})=P(y_A)+P(y_C)=\tfrac34,\qquad
P(\texttt{=7}\mid\texttt{3+4})=\frac{P(y_A)}{P(y_A)+P(y_C)}=\tfrac23.
```

Applying the same rule at the remaining prefixes gives the following token policy.

| Existing prefix | Distribution of the next token |
|---|---|
| Empty prefix | $`P(\texttt{3+4})=3/4,\ P(\texttt{4+3})=1/4`$ |
| `3+4` | $`P(\texttt{=7})=2/3,\ P(\texttt{EOS})=1/3`$ |
| `4+3` | $`P(\texttt{=7})=1`$ |
| `3+4 =7` or `4+3 =7` | $`P(\texttt{EOS})=1`$ |

Conversely, multiplying the conditional probabilities along a response gives back the response probability; for example, $`P(y_A)=(3/4)(2/3)(1)=1/2`$. The probability at a single position therefore does not tell us how likely the complete response is.

```mermaid
flowchart TD
    S["Empty prefix"] -->|"3+4: 3/4"| P["3+4"]
    S -->|"4+3: 1/4"| Q["4+3"]
    P -->|"=7: 2/3"| A["3+4 =7 EOS: reward 1"]
    P -->|"EOS: 1/3"| C["3+4 EOS: reward 0"]
    Q -->|"=7: 1"| B["4+3 =7 EOS: reward 1"]
```

The leaves include the final `EOS`. It has probability 1 on the two correct paths, but this is not true in general, so the formulas below always include termination tokens explicitly.

## 11.3 A language model as a decision process

We have just used prefixes, next-step choices, and path probabilities. We now give them the notation of the original book. Let an input be sampled as $`x\sim\mathcal D`$, and let the generated response be $`y=(a_1,\ldots,a_T)`$. At step $`t`$, define

```math
s_t=(x,a_1,\ldots,a_{t-1}),\qquad
a_t\sim\pi_\theta(\cdot\mid s_t).
\qquad\text{(11.2)}
```

An action is a token, and the state contains the input and the tokens generated so far. The policy is a neural network of the form shown in Figure 9.2(b) of the original book. Its input is the state, that is, the whole prefix. For every token in the vocabulary it outputs one real number, called a logit, and the softmax in (9.12) of the original book turns the logits into probabilities, from which the next token is sampled. The vocabulary is the set of all available tokens, usually tens to hundreds of thousands of them. The network is typically a Transformer, whose details the policy gradient derivation does not need.

In this single-turn problem, there is no external feedback during generation, so the transition is deterministic: append the new token to the prefix. If the transitions are known, why not run value iteration as in Chapter 4 of the original book? There are too many states. Every token leads to a brand-new prefix, and the prefixes form a tree. With 100,000 tokens in the vocabulary, ten tokens already give $`10^{50}`$ prefixes, almost all of which will never be seen. We therefore start from the policy gradient of Chapter 9. The reasons for not using Q-learning are left to Section 19.6.2.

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

Throughout this supplement, $`r_t`$ denotes the reward received **after** action $`a_t`$. The original book often writes that reward as $`r_{t+1}`$; this is only an index shift. In our finite-horizon example, the objective is final success, and we take $`\gamma=1`$. Every generated position then has the same return $`R(x,y)`$, whereas $`\gamma\lt1`$ would change the objective. Section 9.3.2 of the original book also takes $`\gamma=1`$, but for tasks that never end, where values subtract the average reward. Here every response ends and the total reward is finite, so a value is simply an expected total reward.

**Response-level and token-level descriptions.** We can also treat the entire response $`y`$ as one action. The problem then has a single step: observe the input $`x`$, choose an action $`y`$, receive the reward $`R(x,y)`$, and stop. A problem of this kind, with one decision and no later states, is called a *contextual bandit*, and the input is its “context.” This view is convenient in Chapter 12, which studies the optimal distribution over whole responses. To discuss prefixes, when to stop, and intermediate values, we must return to the token level. With the same response distribution and terminal objective, the two views agree completely. Their update rules part ways only when length normalization or local clipping is introduced.

## 11.4 The objectives of conventional pretraining and supervised fine-tuning

Equation (11.3) tells us how much probability the model gives to a response. It does not say which responses should become more probable. The most direct answer is to take existing text and increase its probability, which is what pretraining and supervised fine-tuning both do.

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

The mask $`m_t`$ specifies whether a position contributes to the loss. For example, a training procedure may score assistant responses while excluding user inputs, padding, and selected template positions. A different mask gives a different training objective.

Comparing (11.5) with (11.7) shows that pretraining and SFT both use maximum likelihood. They differ in their data sources, task distributions, formatting, and loss masks. Whether a training procedure is reinforcement learning does not depend on using Adam or SGD, nor on who collected the data: Q-learning in Chapter 7 of the original book learns from samples of another policy and is still reinforcement learning. What matters is the objective. Maximum likelihood fits responses given in the data; reinforcement learning raises the expected reward of the model's own responses.

### 11.4.3 A counterexample: Matching a sampled label is not maximum likelihood

One might object that if a correct guess of the next token earns 1 point, maximum likelihood is already maximizing a reward. Is it? A small example answers this.

Suppose that, after the prefix “Every morning I drink a glass of,” the dataset contains token $`A`$ (“milk”) with probability $`0.7`$ and token $`B`$ (“juice”) with probability $`0.3`$. Let the model assign probability $`p`$ to $`A`$. Maximum likelihood solves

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

Both procedures use the same labels, yet their optima differ, because different things are scored. Cross-entropy looks at the probability the model gives to tokens in the data; the expected reward evaluates tokens sampled by the model itself. The word problem of Section 11.2 is of the second kind: nobody tells the model what to output at each step, and the verifier judges only the finished response. The distribution under the expectation then depends on $`\theta`$, and the gradient must be derived anew.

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

The quantity $`\nabla_\theta\log\pi_\theta(a_t\mid s_t)`$ will appear again and again. In statistics it is called the *score function*. It is a vector with the same dimension as $`\theta`$, and it points in the direction in which the log probability of action $`a_t`$ rises fastest. Despite its name, it is determined by the policy alone and has nothing to do with the reward, that is, with how well a response scores. By (11.3), the score function of a whole response, $`\nabla_\theta\log\pi_\theta(y\mid x)`$, is the sum of the score functions of its tokens. Equation (11.11) can therefore be read as follows: the policy gradient is the expectation of the reward times the score function. An estimate of such an expectation from samples is a *score-function estimator*.

This theorem says the same thing as Theorem 9.1 of the original book. Given $`(s_t,a_t)`$, the conditional expectation of $`R(x,y)`$ is the action value $`q_\pi(s_t,a_t)`$. Expanding the expectation above by position and prefix therefore gives

```math
\mathbb E_{y\sim\pi_\theta}\left[R(x,y)\sum_{t=1}^{T}\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right]
=\sum_{t=1}^{H}\sum_s P_{\pi_\theta}(T\ge t,\ s_t=s\mid x)
\sum_a\pi_\theta(a\mid s)\,\nabla_\theta\log\pi_\theta(a\mid s)\,q_\pi(s,a).
```

This has exactly the shape of (9.8) in the original book: weight the states, then sum over the actions, with $`\pi_\theta\nabla_\theta\log\pi_\theta`$ equal to $`\nabla_\theta\pi_\theta`$. The state distribution $`\eta(s)`$ is replaced by the probability of reaching prefix $`s`$. A prefix of a given length can occur at only one position, so the outer sum over $`t`$ merely collects prefixes of all lengths. These probabilities are not normalized; they add up to the average response length. The action value is not known in advance, and estimating it by the return of a complete response is the REINFORCE algorithm of Section 9.4 of the original book [4].

The differentiated quantity is always the policy probability, so the reward need not be differentiable. A discrete outcome such as a correct answer or a passed program test can serve directly as a reward.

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

We assumed above that the reward does not depend on $`\theta`$. A KL penalty contains the current policy's log probability and violates this assumption. We must then recompute the total derivative instead of simply stopping the gradient through the reward. Chapter 12 will show that, as long as the responses are sampled from the current policy, the extra term from the KL penalty has expectation zero.

### Example 11.1: Update directions for three responses

We now calculate in which direction (11.11) pushes the policy. Assign logits $`\theta_A,\theta_B,\theta_C`$ to the three responses, and use a softmax to obtain (11.1). The derivative of a softmax probability is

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

The logits of both correct responses increase, while the logit of the wrong one decreases. The components sum to zero. This agrees with the fact that adding the same constant to all softmax logits leaves the probabilities unchanged.

A real language model parameterizes the token policy and does not assign one logit to each response, so we repeat the calculation with a different parameterization. Let $`p`$ be the probability of writing `3+4` at the first position and $`q`$ the probability of writing `=7` after the prefix `3+4`. All other actions remain deterministic. The three leaf probabilities are $`\pi(y_A)=pq`$, $`\pi(y_B)=1-p`$, and $`\pi(y_C)=p(1-q)`$. Since only $`y_A`$ and $`y_B`$ receive reward 1,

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

Action values confirm this result. After `3+4` the probability of a correct answer is $`2/3`$, and after `4+3` it is 1. These are the values of the two actions at the empty prefix, so the first component is $`p(1-p)(2/3-1)=-1/16`$. Prefix `3+4` is reached with probability $`3/4`$; there `=7` has value 1 and `EOS` has value 0, so the second component is $`\tfrac34q(1-q)(1-0)=\tfrac16`$. Weighting by state and then summing over actions is exactly (9.8) of the original book.

Under the present policy, a response that begins with `4+3` is always correct, whereas one that begins with `3+4` leaves out the answer a third of the time. The update therefore reduces the first-step probability of `3+4`, while also increasing the probability of continuing with `=7` after `3+4`. Both changes improve the expected accuracy. Different parameterizations have different coordinate gradients, so the individual entries of (11.15) and (11.17) should not be compared directly.

## 11.6 Locating the stages of a training pipeline

We now have two basic updates. SFT increases the log probability of responses supplied by a dataset. REINFORCE increases the log probability of responses sampled by the model itself, weighted by reward. Real pipelines apply such updates several times in a row and insert other steps between them. With many stages, the names are easily confused. For an unfamiliar stage, ask four questions: Where do the data come from? What feedback is available? Which objective is optimized? How are samples generated and parameters updated?

Let us try this on a documented example. Starting from a pretrained model, InstructGPT learns to follow instructions in three steps [2].

| Step | Where the data come from | Feedback | Objective | Sampling and updating |
|---|---|---|---|---|
| 1. Imitate demonstrations | Demonstrations written by people | The demonstration itself is the label | Likelihood of the demonstrations, (11.7) | No sampling; the model is updated by supervised learning |
| 2. Learn to score | Several responses written by the model | A ranking given by people | Predict the human comparisons | A scoring model is trained; the policy is not updated |
| 3. Improve by the score | New responses written by the policy | The score given by the model of step 2 | Expected score, minus a cost for departing from the model of step 1 | Sample from the current policy and update by reward |

The first step is the supervised fine-tuning of Section 11.4.2. The second prepares for the third. A program can check the answer to a word problem, but not whether a response is well written, so the usual solution is to learn a score from human comparisons first. Only the third step is reinforcement learning, and (11.11) is its starting point. Chapter 12 covers the second step, and Chapter 13 covers the third.

The same questions can be asked whenever a new stage name appears. The optional block after the summary lists the training sequences of several other documented models.

## 11.7 From equations to training code

Many later methods start from (11.12). Before turning it into code, we need to settle two points: which tokens the sum includes, and what happens if the sum is replaced by an average.

### 11.7.1 Which tokens are actions?

A policy gradient sums only over actions actually generated by the model. Prompt tokens are supplied by the user or dataset; they condition the policy and are not counted in the response log probability. Tool outputs in a multi-turn task are supplied by the environment and are not counted either. These tokens often share a training tensor with generated tokens, so a mask must separate them.

EOS is generated by the model and is an action. Whether `=7` or `EOS` follows `3+4` is exactly what separates $`y_A`$ from $`y_C`$, so EOS must be counted in the response probability. In practice a baseline is usually subtracted from the reward. If it is the average reward $`0.75`$, then $`y_C`$ has a negative coefficient, and writing `EOS` too early is penalized. Masking out `EOS` removes this term, and $`\partial J/\partial\theta_q`$ shrinks from $`1/6`$ to $`1/24`$. Padding only aligns tensors and does not represent an action, so it must be excluded.

### 11.7.2 What changes when a sum becomes an average?

For one response, (11.11) contains the **sum** of the action log-probability gradients. Replacing that sum with an average within each response gives

```math
\frac1B\sum_i R_i\frac1{T_i}
\sum_t\nabla\log\pi_\theta(a_{i,t}\mid s_{i,t}).
\qquad\text{(11.18)}
```

For a fixed response space and a parameter-independent terminal reward, this estimates the gradient of a different objective, $`\mathbb E[R(x,y)/T(y)]`$. The new objective gives a correct response a score of $`1/T`$, so a correct response of 10 tokens is worth one fifth of a correct response of 2 tokens. It asks for short answers as well as correct ones.

Another common choice divides by the total number of valid tokens in the batch. Within one batch, this only multiplies the gradient by a number. Response lengths are random, however, so the number changes from batch to batch, and in a batch with many long responses each response counts for less. Chapter 16 compares these choices.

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

The algorithm is on-policy: the generation policy must match the policy at which the gradient is evaluated, so each batch of trajectories is used once and discarded. The condition fails if we update repeatedly on the same responses or change the sampling distribution through temperature or top $`p`$ sampling, and training then becomes off-policy. Chapter 13 discusses how to reuse trajectories locally, and Chapter 20 discusses how to correct for a different behavior policy.

## 11.8 Summary

- Language generation is a sequential decision process. An action is the next token, a state is the input together with the prefix written so far, and the response probability is the product of the token probabilities along the way. Prefixes never repeat and are far too numerous, so we use the policy gradient rather than value iteration.
- Pretraining and supervised fine-tuning are both maximum likelihood, with prefixes and target tokens supplied by the dataset. Reinforcement learning raises the expected reward of the model's own responses. Even with the same labels, the two objectives can have different optima.
- Theorem 11.1 is the most important result in this chapter: the policy gradient is the expectation of the reward times the score function. It is the form that Theorem 9.1 of the original book takes for a language model. Only the policy probability is differentiated, so a discrete outcome such as success or failure can serve as the reward.
- To understand a training pipeline, ask four questions: where the data come from, what the feedback is, which objective is optimized, and how samples are generated and parameters updated. Of the three steps of InstructGPT, only the last is reinforcement learning.
- In code, only tokens generated by the model count as actions, and `EOS` is one of them. Replacing the sum over tokens by an average within each response changes the objective to $`\mathbb E[R/T]`$, which favors short responses.

In this chapter, the reward was given by a verifier. Many language tasks have no such verifier, and it is easier to say which of two responses is better. The next chapter shows how to learn a reward from such comparisons.

---

**Optional: The training sequences of several documented models**

This block uses names from later chapters and is easier to read after Chapter 17. DPO updates a policy directly from comparison data (Chapter 14). Reasoning RL uses as its reward a right-or-wrong result that a program can check (Chapter 17). Selecting good responses for supervised training is covered in Chapter 21.

| Model | Order of post-training | What to notice |
|---|---|---|
| Llama 3 | Repeated reward-ranked selection, SFT, and DPO on refreshed data [1] | The reward model selects data and can coexist with DPO |
| Llama 4 | Lightweight SFT → online RL → lightweight DPO [5] | Online reward optimization and preference fitting serve different stages |
| DeepSeek-R1 | Cold-start SFT → reasoning RL → SFT on selected data → RL on mixed tasks [3] | Good responses obtained by RL become the supervised data of the next stage |

The “cold start” of DeepSeek-R1 is a round of SFT on a few thousand demonstrations before RL, which teaches the model to write out its reasoning in a clear and readable form. The R1-Zero experiment, in contrast, omits this step [3]. Chapter 21 explains in detail which data each R1 stage uses and which model it continues from.

---

## 11.9 Questions and answers

**Q: Pretraining also favors correct tokens. Why is it usually not called RL?**

In maximum likelihood, the dataset supplies both prefixes and labels, and we differentiate the cross-entropy. In (11.10), the expectation is over responses sampled by the policy. Equations (11.8) and (11.9) show that these two kinds of objective can have different optima.

**Q: If only the final answer is scored, how do earlier tokens receive a learning signal?**

Equation (11.11) differentiates the log probability of the entire response, so every token generated by the policy is multiplied by the same reward. The difficulty is variance and credit assignment: a single terminal score does not identify each token's contribution.

**Q: What happens if every response in a batch is wrong?**

All rewards are 0, so the gradient estimate (11.12) is 0 as well, and the batch is wasted. When the problems are too hard, training stays where it is. Chapter 18 discusses what to do.

## 11.10 Exercises and solutions

### Exercise 11.1: Constructing a token policy from response probabilities

Replace the probabilities in (11.1) with $`(0.2,0.5,0.3)`$. Construct consistent prefix probabilities and calculate the accuracy.

**Solution.** At the first position, $`P(\texttt{3+4})=0.5`$ and $`P(\texttt{4+3})=0.5`$. After `3+4`, $`P(\texttt{=7})=0.2/0.5=0.4`$ and $`P(\texttt{EOS})=0.6`$. The remaining actions stay deterministic. The accuracy is $`0.2+0.5=0.7`$.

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
5. Meta. *The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation*. 2025. “Post-training our new models” documents the lightweight SFT, online RL, and lightweight DPO sequence, without naming the algorithm used for online RL. [Official article](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).

---

[Contents](../README.md) · [Next: From Preferences to Rewards and KL Regularization](12-reward-and-kl.md)
