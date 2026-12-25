# Chapter 19: Reinforcement Learning for Multi-Turn Tool-Using Agents

![Figure 19.1: Where we are in this book](../../examples/figures/map-19-en.svg)

**Figure 19.1** Where we are in this book.

Chapter 18 examined why training stalls or goes astray. Up to that point, a task ended once the model had written a response and received its reward. Many tasks, however, require the model to query a tool first, look at the result, and only then decide what to do next. This chapter extends a single response to a sequence of model calls and environment interactions and asks three questions: how to define states and actions, how a final reward can train an earlier decision, and how to treat text returned by a tool. We first derive a multi-turn policy gradient from the trajectory probability and then verify it by hand on a small task in which the model can look up a library version. Readers should be familiar with Chapters 11, 13, 15, and 17 and with the policy-gradient and actor-critic theory of the original book [5] before studying this chapter.

On a first reading, Sections 19.1–19.7 (except 19.6.1) and 19.8.1–19.8.3 are enough; Sections 19.6.1, 19.8.4–19.8.6, and 19.9 can wait and are not needed for the later chapters.

## 19.1 Motivating example: Choosing an action before answering

In the word problem of the earlier chapters, everything needed for the answer was in the prompt. Writing code is often different. Here is a minimal example: the user asks for one line of code that reads a file with the library `tk`, which we have invented for this chapter. Version 2.0 of the library renamed a function, so 1.x has only `load` and 2.x has only `read`. There are two candidate responses: $`y_A=`$ `tk. load() EOS` runs only on 1.x, and $`y_B=`$ `tk. read() EOS` runs only on 2.x. To keep the hand calculations short, we omit the file name and count each response as three tokens. At the beginning of each episode, the environment installs 1.x or 2.x, each with probability $`1/2`$, and the model does not know which. It can submit code only once. Code that runs and reads the file earns one, and code that raises an error earns zero.

A model that writes the code immediately can succeed with probability at most $`1/2`$. Alternatively, it can first call a query tool that reports the installed version, then decide which function to call. The query has a cost. We therefore need to evaluate the information obtained from a call together with its cost.

This example raises three questions:

1. Should the model query the tool?
2. After querying, can it use the result correctly?
3. When the final code runs, how should the earlier query decision be updated?

The third question connects tool use to policy gradients. A final reward must influence earlier decisions, while a tool result becomes information available to later decisions, and training must preserve this causal order. Kimi K2 and MiniMax-M1 train with executable agent environments [3, 4]; Search-R1 and Agent Lightning provide public implementations that can be consulted [1, 2]. We develop the probability model first and then return to the design of training environments.

## 19.2 States, observations, histories, and actions

### 19.2.1 What the environment knows and what the model observes

Let $`j=1,\ldots,M`$ index interaction turns, and reserve $`t`$ for a token position within one model call. We use the following notation.

| Symbol | Meaning | Version-query example |
|---|---|---|
| $`z_j`$ | Complete environment state | Contents of the code file, installed version, remaining budget |
| $`o_j`$ | Observation currently received | Initial instruction or query result |
| $`h_j`$ | Visible history before the decision | Input, previous actions, tool results, and observed rewards |
| $`c_j=C(h_j)`$ | Context actually supplied to the model | Full history or a shortened representation |
| $`u_j`$ | Complete output of this model call | A query command or a line of code |
| $`r_j`$ | Reward after executing this turn's action | Query cost or the score for code that runs |

For analysis, $`h_j`$ includes observed rewards. The model input $`c_j`$ need not display them. In the basic derivation, the environment, query tool, and context-construction rule $`C`$ are fixed and independent of the trainable parameters $`\theta`$. Section 19.8 discusses cases in which some of them are trained.

The complete environment state can satisfy the Markov property:

```math
P(z_{j+1},o_{j+1},r_j\mid z_{1:j},u_{1:j})
=P(z_{j+1},o_{j+1},r_j\mid z_j,u_j).
\qquad\text{(19.1)}
```

The model may not observe $`z_j`$. Before a query, the installed version is part of the environment state but is absent from the model's information. This is a **partially observable Markov decision process**, or POMDP. It distinguishes the state from the observation [6]. A model call can be treated as a complete action regardless of the software framework implementing it.

The complete history $`h_j`$ contains the information acquired so far. With a fixed environment model and initial distribution, the history and the next action together determine the conditional distribution of the next observation. We can therefore formulate a decision process whose states are histories. A shortened context $`c_j`$ need not preserve this property.

For example, suppose two histories report different versions. If a context organizer reduces both histories to “the version has been checked,” the resulting model inputs are identical although the code should call different functions. Additional optimization cannot recover an observation that the input representation has discarded.

---

**Optional: A belief state summarizes uncertainty**

When an environment model is known, one way to summarize a history is its conditional distribution over hidden states,

```math
b_j(z)=P(z_j=z\mid h_j).
```

After action $`u_j`$ and observation $`o_{j+1}`$, Bayes' rule gives, with rewards included in the observation if needed,

```math
b_{j+1}(z')\propto
\sum_z b_j(z)P(z',o_{j+1}\mid z,u_j).
```

Normalize the right-hand side to sum to one. This belief is a sufficient information state under the specified model [6]. In our version-query task, the initial belief assigns probability $`1/2`$ to each version. A reliable query makes the belief concentrate on the reported version. A language model need not explicitly store this two-entry vector, but its context must retain the information required to distinguish those cases. This is the difference between a complete history and an arbitrary short summary.

---

### 19.2.2 One turn and one token

Write the output of turn $`j`$ as

```math
u_j=(a_{j,1},\ldots,a_{j,T_j}).
```

An end-of-turn token belongs to this sequence when it is actually generated. The probability of the complete action is

```math
\pi_\theta(u_j\mid c_j)
=\prod_{t=1}^{T_j}\pi_\theta(a_{j,t}\mid c_j,a_{j,\lt t}).
\qquad\text{(19.2)}
```

Taking the logarithm and differentiating gives

```math
\nabla_\theta\log\pi_\theta(u_j\mid c_j)
=\sum_{t=1}^{T_j}\nabla_\theta
\log\pi_\theta(a_{j,t}\mid c_j,a_{j,\lt t}).
\qquad\text{(19.3)}
```

Equation (19.3) connects two time scales. The environment executes an action after a complete model output, while the model constructs that output one token at a time. The tokens of a tool call jointly specify its name and arguments.

We have only factored the probability of one action; no separate high-level policy has been introduced. Hierarchical-control machinery is needed only if a method explicitly defines high-level decisions, skill termination rules, or separate subpolicies.

## 19.3 Trajectory probabilities and tool-result masks

A tool result is stored in the same conversation, so why is it excluded from the policy log probability? Writing the trajectory probability in the order of the actual interaction gives the answer.

Assume finite limits on the number of turns and on the number of generated tokens per turn. An EOS or end-of-turn token that the model generates is an action. An environment termination flag, or a flag indicating that a collection budget was exhausted, need not be a sampled token. These ending rules define a complete sample space, including truncated outcomes. For compact notation, a terminated episode may be padded to $`M`$ turns with absorbing transitions and parameter-independent no-op actions of probability one. Such padding contributes no policy gradient.

Let $`\tau`$ be a trajectory. Denote the initial joint distribution of state and observation by $`p_0`$, and the environment transition and reward kernel by $`P`$. Then

```math
p_\theta(\tau\mid x)
=p_0(z_1,o_1\mid x)
\prod_{j=1}^{M}
\pi_\theta(u_j\mid C(h_j))
P(z_{j+1},o_{j+1},r_j\mid z_j,u_j).
\qquad\text{(19.4)}
```

We have simply written the conditional probabilities in execution order. The environment can be stochastic, and the tools need not be differentiable.

Take the logarithm and differentiate. Since $`p_0`$ and $`P`$ are independent of $`\theta`$,

```math
\nabla_\theta\log p_\theta(\tau\mid x)
=\sum_{j=1}^{M}\nabla_\theta\log\pi_\theta(u_j\mid c_j).
\qquad\text{(19.5)}
```

The probability that the query tool returns “2.x is installed” belongs to $`P`$. Adding a term $`\log\pi_\theta(\text{tool result})`$ would replace an environment probability with a policy probability and would give a different gradient.

In storage, the whole interaction is usually one token sequence, so an action-loss mask $`m_t`$ marks the positions that belong to the policy. It is one for tokens sampled by the policy being trained, and zero for external observations, user inputs, and fixed template tokens. The policy objective sums only positions with $`m_t=1`$. Search-R1's retrieved-token mask follows this rule [1]. The same interaction may also contain text written by other models, for example a summary generated by a separate frozen model. It is not an action of the policy either, and its mask is zero as well; the training system of MiniMax M4 separates policy turns from such auxiliary calls [11].

**A loss mask differs from an attention mask.** The model must read the tool result to choose its next action. The loss mask removes only the loss term for “the policy generating the tool result”; the result still takes part in later computation, and losses on later actions still update the parameters that process this input.

### Example 19.1: The loss mask of one query trajectory

The table lists one query trajectory by content fragment. Each row may represent several tokens.

| Order | Content | Origin | Action-loss mask |
|---|---|---|---:|
| 1 | “Write one line that reads the file with `tk`” | User input | 0 |
| 2 | `QUERY` | Model action | 1 |
| 3 | “2.x is installed” | Tool result | 0 |
| 4 | `tk. read() EOS` | Model action | 1 at each of the three token positions |

The policy log probability is

```math
\log\pi_\theta(\texttt{QUERY}\mid c_1)
+\log\pi_\theta(\texttt{tk. read() EOS}\mid c_2).
```

Expand the second term using (19.2). The context $`c_2`$ contains the tool result, but the objective contains no policy-probability term for generating that result. The query cost occurs after action 2, and the success reward occurs after action 4. The next section explains how these rewards enter the corresponding returns.

---

**Optional: Letting the model predict tool outputs**

A failed trajectory still contains genuine feedback from the commands that were run: which file does not exist, which step raised an error. Under the mask above, this text serves only as input and never as a learning target. Can it be put to use as well? ECHO adds a prediction loss alongside the policy-gradient loss [22]. Let $`\mathcal O`$ be the positions of tool output and $`x_t`$ the $`t`$-th token of the whole interaction. Then

```math
\mathcal L(\theta)=\mathcal L_{\mathrm{PG}}(\theta)
-\frac{\lambda_{\mathrm{env}}}{|\mathcal O|}\sum_{t\in\mathcal O}
\log\pi_\theta(x_t\mid x_{\lt t}).
```

Does this contradict the rule that tool results have mask zero? It does not. The mask governs the first term, where the policy gradient still sums over actions only. The second term is a separate likelihood term. Each token has a fixed coefficient, multiplied by neither a reward nor an advantage, and the term fits the model to the environment's conditional distribution: given the visible history and the command just executed, which observation will the environment return? If tool tokens were put into the first term by mistake, they would be multiplied by the advantage: whenever a task failed, the model would lower the probability of the true error message it had just read.

How low the prediction loss can go depends on how regular the environment is. In the version-query task, each of the two versions is installed with probability one half, so the negative log-probability of the whole query result cannot average less than $`\log2\approx0.693`$. That calling a function missing from the installed version raises an error, by contrast, is a fixed rule and can be learned. The two losses also share parameters, so a large $`\lambda_{\mathrm{env}}`$ competes with the policy update. The paper uses $`0.05`$; at $`0.2`$ some runs degenerate into commands whose outputs are easy to predict but useless. Format warnings added automatically by the surrounding program are also left out of the prediction, because such text is soon memorized and has nothing more to teach. On TerminalBench-2.0, a benchmark of command-line tasks, the pass@1 rate of Qwen3-14B rises from 5.17% with GRPO alone to 10.79% [22].

---

## 19.4 Deriving the multi-turn policy gradient

### 19.4.1 The trajectory objective

Begin with finite episodes and $`\gamma=1`$:

```math
J(\theta)=\mathbb E_{x\sim\mathcal D,\,\tau\sim p_\theta(\cdot\mid x)}[R(\tau)],
\qquad R(\tau)=\sum_{j=1}^{M}r_j.
\qquad\text{(19.6)}
```

The reward function is assumed fixed. A reward containing a KL term that depends on the current parameters requires the treatment in Chapters 12 and 13.

The log-derivative identity and (19.5) give

```math
\begin{aligned}
\nabla_\theta J
&=\sum_\tau p_\theta(\tau)R(\tau)
\nabla_\theta\log p_\theta(\tau)\\
&=\mathbb E_\tau\left[
\sum_{j=1}^{M}R(\tau)
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right].
\end{aligned}
\qquad\text{(19.7)}
```

The expectation also includes $`x`$. A positive terminal reward supplies a positive coefficient to the log-probability gradient of each action on that trajectory, including an early tool choice. With shared parameters, gradients at different positions or on different samples may interact, so one joint update need not increase every sampled action's probability. The expression also reveals a variance problem: a lucky success or accidental failure supplies the same outcome signal to many decisions.

### 19.4.2 Removing rewards that precede the current action

To reduce variance, first look for parts of the total reward that are not needed. The second-turn answer cannot change the query cost already paid in the first turn. Can that cost be dropped from its weight?

Define the return from turn $`j`$ as

```math
G_j=\sum_{k=j}^{M}r_k.
\qquad\text{(19.8)}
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
\qquad\text{(19.9)}
```

Thus,

```math
\nabla_\theta J=\mathbb E_\tau\left[
\sum_{j=1}^{M}G_j\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right].
\qquad\text{(19.10)}
```

We state the result as a theorem.

**Theorem 19.1 (Multi-turn policy gradient).** Suppose that the number of turns, the number of tokens per turn, and the context length have finite limits and that rewards are bounded. Suppose also that the policy is differentiable in $`\theta`$ and gives every action positive probability, and that the initial distribution $`p_0`$, the environment's transition and reward kernel $`P`$, and the context rule $`C`$ do not depend on $`\theta`$. If trajectories are sampled from $`\pi_\theta`$, then the gradient of the objective (19.6) is given by (19.10), where $`G_j`$ is the return defined in (19.8).

The proof is the derivation above. Under these conditions there are only finitely many contexts and actions, and rewards are bounded, so differentiation and expectation can be interchanged. Taking the logarithm of the trajectory probability turns the product into a sum. The $`p_0`$ and $`P`$ terms do not contain $`\theta`$, so their derivatives vanish, and (19.9) then removes the past rewards. The environment's probabilities determine which trajectories we collect, yet they do not appear in the gradient formula. Training therefore does not require knowledge of $`P`$; it is enough to interact with the environment and collect trajectories.

Equation (19.10) is the multi-turn **reward-to-go** form, which counts only the return from the current turn onward. A query cost affects the decision to query. Once the query has been made, that past cost need not be included in the random weight used to train the subsequent answer.

We can also subtract a baseline that depends only on information available before the current decision:

```math
\nabla_\theta J=\mathbb E_\tau\left[
\sum_j\bigl(G_j-b(h_j)\bigr)
\sum_t\nabla_\theta\log\pi_\theta(a_{j,t}\mid c_j,a_{j,\lt t})\right].
\qquad\text{(19.11)}
```

For example, $`b`$ can be a value prediction $`V_\phi(h_j)`$ held fixed during the policy update. If only $`c_j`$ is available, $`b(c_j)`$ still preserves this expectation: it is determined before $`u_j`$ is sampled. Using $`V_\phi(c_j)`$ for TD bootstrapping asks for more. The context must contain enough information for the relevant Bellman relationship to hold. A baseline only has to be independent of the action, whereas a state for value learning has to be informative enough; these are distinct requirements.

The baseline's training data also matter. For the exact cancellation argument, its parameters can be frozen before collecting the episodes, or fitted using independent data. Fitting a baseline to the same sampled return can make its value depend statistically on the sampled actions, through the training data, even when its input is only $`h_j`$. An extreme case is a one-step task with a single sample: a baseline that fits the observed return exactly gives $`b(h_1)=R`$ and a zero sampled advantage on every run, although the true reward gradient may be nonzero. Applying stop-gradient to this fitted value does not remove that statistical dependence. One valid order is to freeze the baseline before sampling, update the policy, and only then fit the baseline for subsequent data.

---

**Optional: Discounting and action duration**

If the objective is instead $`J=\mathbb E[\sum_j\gamma^{j-1}r_j]`$, its gradient is

```math
\nabla_\theta J=\mathbb E\left[
\sum_j\gamma^{j-1}G_j^\gamma
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right],
\qquad G_j^\gamma=\sum_{k=j}^{M}\gamma^{k-j}r_k.
```

The outer $`\gamma^{j-1}`$ comes from discounting this objective from the initial state. Without it, we no longer have the exact gradient of this objective, and later turns carry more weight.

Discounting once per model call, once per token, and once per unit of elapsed time defines three different objectives. If a macro-action lasts $`n_j`$ primitive time steps, a semi-Markov formulation discounts the next decision by $`\gamma^{n_j}`$. Rewards accumulated during that action must use the same time scale [7]. For example, primitive rewards $`r_{j,0},\ldots,r_{j,n_j-1}`$ contribute $`\sum_{\ell=0}^{n_j-1}\gamma^\ell r_{j,\ell}`$ before the continuation value is added. Dividing a loss by its token count is a separate weighting rule, different from temporal discounting.

---

## 19.5 A complete worked example: When is a query worthwhile?

We now work through the formulas on the version-query task. To allow hand calculation, reduce the model to two trainable probabilities:

- It queries on the first call with probability $`p=\sigma(\alpha)`$.
- After querying, it uses the tool result correctly, calling the function that the installed version has, with probability $`q=\sigma(\xi)`$.

Without a query, it selects $`y_A`$ or $`y_B`$ with equal probability; this conditional choice is fixed in the example. Let the query cost be $`c=0.1`$. Code that runs earns one, and code that raises an error earns zero. The expected net reward after choosing to query is $`q-c`$. The expected reward from answering immediately is $`1/2`$.

### 19.5.1 Computing the objective and its derivatives directly

The objective is

```math
J(p,q)=p(q-c)+(1-p)\frac12.
\qquad\text{(19.12)}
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
\qquad\text{(19.13)}
```

Similarly,

```math
\frac{\partial J}{\partial\xi}=p\,q(1-q)
=0.4(0.8)(0.2)=0.064.
\qquad\text{(19.14)}
```

The first derivative trains the query decision; the second trains the use of the returned information. Improving $`q`$ makes querying more valuable, so these abilities should be learned jointly. If $`q\lt0.6`$, querying currently has lower net value than answering immediately, and the derivative with respect to $`\alpha`$ becomes negative. Figure 19.2 shows the cases of three values of $`q`$.

![Figure 19.2: Expected return against the query probability](../../examples/figures/query-value-en.svg)

**Figure 19.2** Expected return $`J`$ against the query probability $`p`$, with $`c=0.1`$. The value of $`q`$ sets the direction of the line; the dot is $`J(0.4,0.8)=0.58`$ from the calculation above.

### 19.5.2 Obtaining the same answer from trajectory gradients

Now repeat the calculation with the trajectory form of the policy gradient. After aggregating over the installed version and the function written in a direct guess, there are four trajectory classes.

| Trajectory class | Probability | Query cost | Terminal reward | Total reward |
|---|---:|---:|---:|---:|
| Query, then answer correctly | $`pq=0.32`$ | $`-0.1`$ | 1 | 0.9 |
| Query, then answer incorrectly | $`p(1-q)=0.08`$ | $`-0.1`$ | 0 | $`-0.1`$ |
| Answer immediately and correctly | $`(1-p)/2=0.30`$ | 0 | 1 | 1 |
| Answer immediately and incorrectly | $`(1-p)/2=0.30`$ | 0 | 0 | 0 |

For $`\alpha`$, the derivative of the log probability of querying is $`1-p=0.6`$; for answering immediately it is $`-p=-0.4`$. Equation (19.7) gives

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

The equality follows from (19.9). The query cost is already fixed before the second-turn action, and its expected score contribution is zero. Including it can nevertheless change the variance of a finite-sample estimate.

### 19.5.3 How a value function distinguishes the stages

Before the first decision, $`V(h_1)=0.58`$. The query action has value $`Q(h_1,\text{query})=0.7`$, while answering immediately has value $`Q(h_1,\text{direct})=0.5`$. Their advantages are

```math
A(h_1,\text{query})=0.12,\qquad
A(h_1,\text{direct})=-0.08.
```

After the result has arrived, $`V(h_2)=0.8`$. The correct and incorrect answer actions have advantages $`0.2`$ and $`-0.8`$. The two stages need different baselines because both the remaining uncertainty and the available future reward have changed.

Attaching one total score to every generated token still gives a trajectory-level REINFORCE estimator, but it does not use this conditional information to reduce variance.

## 19.6 From trajectory returns to turn-level advantages

The simplest implementation of (19.11) assigns one turn-level advantage to all output tokens in that turn. This correctly expresses the score-function gradient of the complete turn action. We can introduce a value function and use turn-level TD or GAE to obtain more structured estimates.

Let $`d_j=1`$ when turn $`j`$ truly terminates the episode, and zero otherwise. The following recurrences discount once per turn. For a primitive-time objective, use the duration-dependent discount $`\gamma^{n_j}`$ and the discounted rewards accumulated within the turn, as explained in Section 19.4. The turn-level TD residual is

```math
\delta_j=r_j+\gamma(1-d_j)V_\phi(h_{j+1})-V_\phi(h_j).
\qquad\text{(19.15)}
```

GAE is computed backwards:

```math
\widehat A_j=\delta_j+\gamma\lambda(1-d_j)\widehat A_{j+1}.
\qquad\text{(19.16)}
```

The parameter $`\lambda`$ controls the use of longer returns relative to shorter bootstrapped estimates. Accurate value predictions on a sufficient history representation can reduce variance. Value error and information loss introduce corresponding estimation errors; the conditions discussed in Chapter 13 still apply.

When these advantages are passed to PPO, we must also choose the granularity of an action. The complete-turn ratio is

```math
\rho_j^{\mathrm{turn}}
=\frac{\pi_\theta(u_j\mid c_j)}{\pi_{\mathrm{old}}(u_j\mid c_j)}
=\prod_t\rho_{j,t}.
\qquad\text{(19.17)}
```

Clipping each $`\rho_{j,t}`$ separately and clipping (19.17) give different surrogate objectives. A shared turn-level advantage does not make the objectives equal. Token-level clipping is often convenient for long outputs. The complete-turn ratio corresponds to the macro-action probability but is a long product that can fluctuate considerably.

### 19.6.1 Step-level credit: How to score each turn separately

TD residuals and GAE can give each turn its own advantage, provided that a value model is available. The group-relative methods of Chapter 15 need no value model; they compare $`K`$ trajectories of the same task with one another. Carried over to multi-turn tasks, they see only one total reward per trajectory, so all its turns share one coefficient. Superfluous actions in a successful trajectory are rewarded along with the rest, and correct queries in a failed one are penalized along with the rest. Without a critic, can we still assign credit turn by turn? Three approaches follow.

**Compare different actions in the same state.** Trajectories of one task start from the same point and often pass through the same states later on. GiGPO collects the moments that share a state into an additional group and compares subsequent returns only within that group [12]. Let $`g_{i,j}`$ label the state before turn $`j`$ of trajectory $`i`$, including the contents of the code file and the information found so far, and let $`\mathcal S_{i,j}`$ be the set of all $`(k,l)`$ with $`g_{k,l}=g_{i,j}`$. The step-level coefficient is

```math
\widehat A^{\mathrm{step}}_{i,j}=G_{i,j}
-\frac{1}{|\mathcal S_{i,j}|}\sum_{(k,l)\in\mathcal S_{i,j}}G_{k,l}.
\qquad\text{(19.18)}
```

Let us work it out on the version-query task. Suppose that 2.x is installed in this instance, the query cost is still $`0.1`$, and four trajectories are sampled. We subtract the mean but do not divide by the standard deviation. The group mean of the whole-trajectory returns is $`(0.9+0.9+1+0)/4=0.7`$.

| Trajectory | Total reward | Whole-return group: turn 1 | Whole-return group: turn 2 | Same-state group: turn 1 | Same-state group: turn 2 |
|---|---:|---:|---:|---:|---:|
| 1: Query, then correct code | 0.9 | 0.2 | 0.2 | 0.2 | 0 |
| 2: Query, then correct code | 0.9 | 0.2 | 0.2 | 0.2 | 0 |
| 3: Write directly, correct | 1 | 0.3 | none | 0.3 | none |
| 4: Write directly, wrong | 0 | $`-0.7`$ | none | $`-0.7`$ | none |

At turn 1, none of the four trajectories has done anything yet, and the return from there is the total reward. Both methods therefore give the query a coefficient of $`0.2`$. The difference lies in turn 2. The two trajectories that queried both have a subsequent return of $`1`$, the group mean is also $`1`$, and writing the code gets coefficient zero: every trajectory that had checked the version went on to write correct code, so comparing them reveals nothing to improve in this step. The whole-return method still gives the code $`0.2`$, because its baseline of $`0.7`$ mixes in trajectories 3 and 4, which guessed without querying and say nothing about what to write after a query. The same-state group credits the success to the query.

The method depends on identifying states correctly. The code file is empty both before and after the query. If we grouped by the contents of the file alone, the six moments would form one group with mean $`0.8`$; the query would get $`0.1`$ and the code would again get $`0.2`$, so the benefit of the information would be credited to writing the code.

There are two further limitations. The group mean in (19.18) includes the member's own return. As in Section 15.4.1, when the $`n`$ moments in a group come from different trajectories, this shrinks the expected coefficient by a factor of $`(n-1)/n`$. If one trajectory returns to the same state, the later return is affected by the earlier action, and the argument no longer holds. Moreover, a state that occurs only once always has a step-level coefficient of zero. GiGPO therefore adds the whole-return coefficient and the step-level coefficient, with weight one on the latter [12]; in our example the query gets $`0.4`$ and the code $`0.2`$. On ALFWorld, a set of household tasks described in text, Qwen2.5-1.5B-Instruct reaches a success rate of 72.8% after GRPO training, and GiGPO is 13.3 percentage points higher [12]. In search-based question answering, states are texts that rarely repeat word for word, so the paper groups states whose similarity exceeds $`0.9`$.

If states do not repeat by themselves, we can make them repeat. Sample a common beginning, split into $`n`$ branches at some state, and let each branch continue separately. Together the trajectories look like a tree, hence the name **tree sampling**. It has two benefits. First, it saves computation, because the common prefix is generated only once. Suppose the prefix has $`600`$ tokens and $`400`$ more remain to be written. Four independent trajectories need $`4\times1000=4000`$ tokens, while four branches from one prefix need only $`600+4\times400=2200`$. Second, all branches start from exactly the same state and are sampled independently from the same policy. They form a same-state group by construction, so (19.18) applies directly, and there is no need to judge whether two states are alike.

The price is also clear. The actions in the prefix are sampled only once. The returns of the four branches together tell us how good this one choice was, but there is no other action to compare it with, so branching must begin at the start. If branches that look bad are pruned along the way, the remaining continuations are no longer independent samples of the policy, and the group mean becomes biased. In tool tasks, it must also be possible to copy the environment at the branching point. TreePO uses the method on single-turn mathematics problems [29]. It cuts a response into segments of fixed length and may branch after each one. A response belongs to one group for every branching point it passes through. The group mean is subtracted in each of them, and the average of these differences, divided by their standard deviation, is the advantage. The idea is the same as in GiGPO, which adds two levels of coefficients. In a comparison with a trained 7B model, eight branches per segment used 22% less GPU time for generation than sampling the responses one by one, with an accuracy of 58.06% against 58.21%. With only two branches per segment, the time was 43% lower, but the accuracy fell to 54.67% [29].

**Weight each turn with a teacher that has seen the answer.** When states do not repeat, another signal is needed. Let $`y^\star`$ be the verified answer, here the line of code that runs. PBSD shows $`y^\star`$ to the same model and recomputes the probability of every turn the student wrote [13]:

```math
\begin{aligned}
s_j&=\log\pi_\theta(u_j\mid c_j,y^\star)-\log\pi_\theta(u_j\mid c_j),\\
w_j&=1+\mathrm{sign}(\widehat A)\,
\mathrm{clip}\bigl(\tanh(s_j/\nu),-\omega,\omega\bigr).
\end{aligned}
\qquad\text{(19.19)}
```

Here $`\widehat A`$ is the group-relative advantage of the whole trajectory, and turn $`j`$ is trained with coefficient $`w_j\widehat A`$, where $`w_j`$ is treated as a constant and passes no gradient. The score $`s_j`$ is a log-likelihood ratio. If the model's conditional probabilities are mutually consistent, Bayes' rule shows that it equals the log ratio of the answer's probability after this turn to its probability before, so $`s_j\gt0`$ means that the turn has brought the answer closer. With $`0\lt\omega\lt1`$ the weights are always positive, so the final reward still decides whether a turn is reinforced or suppressed, and $`s_j`$ only adjusts by how much. In a successful trajectory, turns with $`s_j\gt0`$ receive somewhat more; in a failed one, turns with $`s_j\gt0`$ are penalized somewhat less.

This teacher has a bias of its own. The paper uses $`\nu=\omega=0.1`$; an $`s_j`$ very close to zero is regarded as noise, and its weight is simply one. Suppose the student queries with probability $`0.4`$ and writes correct code after a query with probability $`0.8`$. The teacher has already seen the correct code, so its query probability falls to $`0.1`$ and its probability of writing it correctly rises to $`0.95`$. For trajectory 1, the query has $`s_1=\log(0.1/0.4)\approx-1.386`$ and $`w_1=0.9`$. The code has $`s_2=\log(0.95/0.8)\approx0.172`$ and $`\tanh(1.72)\approx0.94`$, which is clipped to $`0.1`$, so $`w_2=1.1`$. The query's coefficient drops from $`0.2`$ to $`0.18`$, and that of the code rises to $`0.22`$. A teacher that knows the answer has no need to query, so it undervalues actions that gather information. Keeping the weights between $`0.9`$ and $`1.1`$ limits the effect of this bias.

**Insert a hint at the turn that went wrong.** Sometimes the faulty turn is plain to see, for example a call to a tool that does not exist. A trajectory may run to hundreds of thousands of tokens, and a final reward can hardly locate this one mistake. In training Composer 2.5, Cursor inserts a short hint into the context of that turn, such as a list of the available tools. The model's output distribution given the hint serves as the teacher, the policy without the hint is the student, and a KL loss pulls the student toward the teacher [14]. This loss applies to that turn only, and the RL objective on the whole trajectory is kept. Letting a model see extra information and then act as its own teacher is called self-distillation, which is the subject of Section 21.4.5.

| Approach | Source of the signal | What it needs | Main limitation |
|---|---|---|---|
| Same-state groups | Returns of other actions in the same state | States that repeat and can be recognized, or branches from a common prefix | No signal for a state seen only once |
| Weights from a teacher that has seen the answer | Likelihood ratio of teacher to student | A verified answer | Undervalues queries and other information gathering |
| A hint at the faulty turn | Output distribution of the model given the hint | Finding the faulty turn and writing the hint | Covers only errors already identified |

---

**Optional: What should constitute a baseline group?**

If $`K`$ complete trajectories are sampled independently for the same initial task, the other trajectories' returns can form a leave-one-out baseline. Conditional on that task and the frozen policy, these returns are independent of the current trajectory's sampled actions. Chapter 15's RLOO analysis applies.

Different turns within one trajectory are generally dependent. Later rewards can be consequences of earlier actions. Using those rewards directly as a baseline for an earlier action may make the baseline action-dependent, invalidating the zero-expectation argument.

A common task also does not imply a common decision state. The answer stage after successful retrieval has less uncertainty than the query stage. A task-level baseline is possible, but it discards this conditional information, part of which same-state groups recover. Group normalization also differs from an accurate state-value estimate.

---

### 19.6.2 Can we use Q-learning?

Chapters 7 and 8 of the original book introduced Q-learning and DQN: learn the optimal action values, choose the action with the largest value in each state, and reuse old data as often as we like. Yet whenever the preceding chapters trained a language model with RL, they used policy gradients. Why not Q-learning?

The difficulty is the maximum in the Bellman optimality equation:

```math
Q^*(h,u)=\mathbb E\left[r+\gamma\max_{u'}Q^*(h',u')\,\middle|\,h,u\right].
```

In the grid worlds of the original book, each state has a few actions, and we can compare them one by one. What is an action of a language model? There are two choices, and each has its own trouble.

- **Let a complete turn be an action.** An action is then a whole piece of text. With a vocabulary of one hundred thousand tokens and one hundred tokens to write, there are $`10^{500}`$ possibilities, far too many to compare. We can let the model write a few and keep the one with the largest $`Q`$, but this can never do better than the best candidate.
- **Let a token be an action.** Each step chooses among only one hundred thousand tokens, and the maximum is easy to find. The trouble is the number of steps. The reward arrives only after hundreds or thousands of tokens, one-step bootstrapping passes it back one token at a time, and every step brings in some estimation error.

Taking a maximum also amplifies errors. Suppose two actions both have true value $`0.5`$, and each estimate is $`0.3`$ or $`0.7`$ with equal probability, independently of the other. Neither estimate is biased, but the larger of the two is $`0.7`$ with probability $`3/4`$, so its mean is $`0.7\times0.75+0.3\times0.25=0.6`$, which is $`0.1`$ too high. Bootstrapping then uses this inflated number as a target, and the bias is passed back step by step.

**Drop the maximum and learn the value of the current policy.** If the maximum above is replaced by an average over the current policy, we obtain the Bellman equation of $`Q^\pi`$, the one used by Expected Sarsa in Chapter 7 of the original book. ArCHer learns it at the level of turns [28], using regression to move the left side toward the right side:

```math
\begin{aligned}
Q(h_j,u_j)&\leftarrow r_j+\gamma V(h_{j+1}),\\
V(h_j)&\leftarrow\mathbb E_{u\sim\pi_\theta(\cdot\mid c_j)}\bigl[Q(h_j,u)\bigr],
\end{aligned}
```

with $`V=0`$ after the episode ends. An episode has only a few turns, so the reward reaches the beginning in a few steps. To estimate the average in the second line, let the current policy write several texts at $`h_j`$ and score them with $`Q`$; none of them has to be executed.

Why can old data still be used? In the first line $`u_j`$ is given, and the reward and observation that follow depend only on the environment, no matter which policy was in use at the time. The policy appears only in the average of the second line, and there we always use the current one. Work it out on the version-query task. When $`q=0.8`$, $`V(h_2)=0.8`$ and $`Q(h_1,\text{query})=-0.1+0.8=0.7`$, as in Section 19.5.3. Suppose $`q`$ later rises to $`0.9`$. The query records collected earlier are still valid: once $`V(h_2)`$ is updated to $`0.9`$, the value of querying becomes $`0.8`$. The returns of the old trajectories, used directly, would still average $`0.7`$, which describes the old policy. Q-learning would take the maximum $`V(h_2)=1`$ and value the query at $`0.9`$: it assumes that the code after a query is always right, whether or not the model can write it now.

**Within a turn, still use the policy gradient.** Given turn-level values, how is each token improved? Let the current policy write a text $`u`$ at $`h_j`$ and treat $`Q(h_j,u)-V(h_j)`$ as the reward at the end of this turn. We are back at the single-turn problem of the preceding chapters:

```math
\mathbb E_{u\sim\pi_\theta(\cdot\mid c_j)}\left[
\bigl(Q(h_j,u)-V(h_j)\bigr)\sum_t\nabla_\theta\log\pi_\theta(a_t\mid c_j,a_{\lt t})\right].
```

This is still the actor-critic of Chapter 10 in the original book, arranged in two levels. The upper level learns values across turns with off-policy TD; the lower level learns to write within a turn with an on-policy policy gradient. Nowhere do we need a maximum over all actions.

The savings in samples can be large. In the game Twenty Questions, the model guesses a word by asking yes-or-no questions and loses one point in every turn until it succeeds. Token-level PPO needed more than one hundred thousand samples before its average return rose just above $`-17`$; ArCHer reached the same return with fewer than one thousand [28]. Most of these policies were GPT-2 models with one hundred million parameters, and the largest had 7B.

The price is that two more models, $`Q`$ and $`V`$, must be trained, and that the policy follows them entirely. If $`Q`$ overestimates some way of writing, the policy moves toward it until new interactions correct the error. The histories in old data also come from old policies and differ somewhat from those the current policy will meet. The method is therefore most attractive when interaction is expensive and each turn is short. When the environment can be run many times in parallel and a turn takes thousands of tokens, a policy gradient with actual returns is simpler and does not suffer from the bias of $`Q`$.

## 19.7 Algorithm: A multi-turn REINFORCE baseline

We first give an algorithm whose gradient is straightforward to check. It uses fresh on-policy samples, finite episodes, and fixed rewards. PPO clipping, KL regularization, and asynchronous sampling can be added after this baseline is understood.

### Algorithm 19.1: Multi-turn REINFORCE with turn-level reward-to-go

```text
Input: policy πθ; optional baseline bφ; task distribution D; task turn budget M.
Goal: maximize expected task reward minus the specified tool costs.
Convention: exhausting M turns terminates this finite-budget task;
            the environment supplies its stated budget-exhaustion reward.

1. Freeze a sampling snapshot πold ← πθ and the baseline parameters from earlier data.
2. For each sampled task x:
   a. Reset the environment.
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
```

Step 2d sets the future reward after termination to zero because of the ending convention stated above. If $`M`$ is only a collector window and the task continues, first resume the trajectory to obtain its complete return, or explicitly switch to a bootstrapped estimator as in Section 19.6. Substituting zero at that boundary would train a different objective.

After step 4, the old trajectories are no longer exactly on-policy for the updated parameters; the exact on-policy gradient holds only at the sampling snapshot. Reusing them for several optimization steps requires an explicitly defined surrogate or correction, such as PPO.

The algorithm averages over episodes and sums within an episode. Dividing each episode by its token count changes the contribution of long and short episodes. Chapters 16 and 20 discuss length weighting and distribution shift, respectively.

## 19.8 Implementation choices that change the learning problem

Some choices look like engineering details but actually change the objective or the scope of the policy. We discuss six. The first three can be explained quickly: what counts as success, where a trajectory ends, and who manages the context. The last three need worked examples. Two of them continue the topic of context. When the history is compacted into a summary and one trajectory breaks into several segments, how is the advantage computed? When the material far exceeds the window and the model can only take notes as it reads, how does it learn to note what matters? The last one concerns several roles. When the opponent is the model itself, where does training lead?

### 19.8.1 A successful call is not a successful task

An HTTP success status, valid JSON, or executable code can be an observation or an auxiliary metric. Whether the task is complete must be judged separately. Rewarding every valid call can encourage repeated calls. In our version-query example, the query itself earns nothing; what counts is the benefit it brings, set against its cost.

One possible objective is

```math
R(\tau)=R_{\mathrm{task}}(\tau)
-\kappa_{\mathrm{call}}N_{\mathrm{call}}
-\kappa_{\mathrm{time}}C_{\mathrm{time}}.
```

The coefficients change the optimal policy. Adding a cost penalty modifies the objective, so the coefficients should reflect actual task requirements.

### 19.8.2 Termination, timeouts, and collection boundaries

A genuinely terminal state has zero continuation value. A trajectory fragment may end while the environment could still continue; it needs suitable bootstrapping or a continuation fragment. A maximum number of tool calls can define budget-exhaustion termination if it is part of the task. A sampler's temporary interruption should not be recorded as task failure.

Likewise, a temporarily unavailable service differs from a model choosing invalid arguments. The former calls only for a retry; the latter is something the policy should improve. The two should not receive the same reward.

### 19.8.3 Context management may be part of the policy

If $`C(h_j)`$ is a fixed truncation rule, this chapter treats it as part of the interface. A summary produced by a frozen model can be included in a fixed stochastic environment.

If the same trainable parameters $`\theta`$ generate both summaries and actions, summary probabilities also depend on $`\theta`$. Omitting their score terms optimizes only part of the decision sequence. That can be an intentional modular-training scheme, but the result is no longer the complete joint policy gradient.

Actual training provides an example: MiniMax M2.5 includes context management in its RL interaction loop [9]. In the version-query task, a learned `SUMMARIZE` action should preserve which version is installed. Its eventual reward depends on whether the retained information is enough to choose the right function. When the summarizer is frozen instead, its output is an observation from the fixed interface; its action mask is then zero. A summary also breaks one trajectory into several segments. Section 19.8.4 explains how advantages are computed across them.

### 19.8.4 Training under context compaction

In a longer task, the complete history no longer fits in the context window. A common remedy is to have the model summarize the earlier history when the window is nearly full and then continue from the task description plus the summary, usually with the last few turns kept verbatim. As Section 19.8.3 explained, a summary generated by the model being trained is an action of the policy. How should such a trajectory be trained?

**One trajectory becomes several segments.** Suppose the agent queries the version, writes a summary, and writes the code after compaction. Training must reproduce the actual input of every call, so this trajectory is stored as two segments:

| Segment | Input only (mask 0) | Model actions (mask 1) |
|---|---|---|
| 1 | Task description, query result, instruction to summarize | `QUERY`, summary “2.x is installed” |
| 2 | Task description, summary “2.x is installed” | `tk. read() EOS` |

Once the summary counts as an action, $`C`$ is still a fixed rule: take the task description and the most recent summary. The form of (19.4) is unchanged, and Theorem 19.1 applies as before. The same summary appears twice. At the end of segment 1 it is an action and enters the loss; at the beginning of segment 2 it is input and does not enter again. If the summary in segment 1 were masked as well, the final outcome could no longer teach the model what a summary should contain.

**Grouping by segment double-counts rewards.** Trajectories are compacted different numbers of times, so they have different numbers of segments. Suppose two trajectories are sampled for one task: A succeeds and has three segments, B fails and has only one. If every segment is treated as a sample carrying its trajectory's reward, the group contains four rewards $`1,1,1,0`$ with mean $`3/4`$. Each segment of A gets $`1/4`$, and B gets $`-3/4`$. Yet there are only two trajectories. The mean should be $`1/2`$, giving $`1/2`$ to each segment of A and $`-1/2`$ to B. The reward of A has been counted three times in the mean. The number of segments also depends on how much the model itself writes, so a baseline computed this way changes with the current action, and the zero-expectation argument in (19.9) no longer applies. If the loss is then averaged over segments, trajectories with more compactions gain extra weight as well.

The group mean should therefore be computed over trajectories. The loss should sum over all action tokens and divide by the total number of action tokens in the batch, which does not depend on the number of segments; the loss of CompactionRL is normalized in this way [15]. Two difficulties remain after this correction. Segments start from different summaries and face different remaining difficulty, but a coefficient computed per trajectory gives them all the same number. In addition, group-relative methods must wait for the slowest trajectory in the group. Compaction spreads out the completion times, and in asynchronous training a longer wait means staler data. CompactionRL therefore uses a critic: it samples one trajectory per prompt, and a value model supplies the advantages from the compacted context [15].

**Carry the advantage across segment boundaries.** With segments stored separately, how is GAE joined up again? Let segment $`s`$ contain $`n_s`$ actions, and let $`c_{s,i}`$ be the context of its $`i`$-th action. Within a segment, (19.16) applies unchanged. In every segment but the last, the final action is the summary, and the state that follows it is the beginning of the next segment. Hence

```math
\begin{aligned}
\delta_{s,n_s}&=r_{s,n_s}+\gamma V_\phi(c_{s+1,1})-V_\phi(c_{s,n_s}),\\
\widehat A_{s,n_s}&=\delta_{s,n_s}+\gamma\lambda\widehat A_{s+1,1}.
\end{aligned}
\qquad\text{(19.20)}
```

Only the end of the last segment is a true termination, where the subsequent value and advantage are zero. This is simply (19.16) for the uncut trajectory; the only difference is that, at the end of a segment, $`V`$ and $`\widehat A`$ must be read from the beginning of the next one.

Compute it by hand for the two segments above. Let $`\gamma=1`$ and $`\lambda=0.5`$. The rewards of the query, the summary, and the code are $`-0.1`$, $`0`$, and $`1`$, and the value predictions before these three actions are $`0.6`$, $`0.7`$, and $`0.8`$. Working backwards,

```math
\begin{aligned}
\delta_{2,1}&=1-0.8=0.2,&\widehat A_{2,1}&=0.2,\\
\delta_{1,2}&=0+0.8-0.7=0.1,&\widehat A_{1,2}&=0.1+0.5(0.2)=0.2,\\
\delta_{1,1}&=-0.1+0.7-0.6=0,&\widehat A_{1,1}&=0+0.5(0.2)=0.1.
\end{aligned}
```

What happens if each segment is computed on its own? Compare four methods:

| Method | Query | Summary | Code |
|---|---:|---:|---:|
| Cross-segment recursion, (19.20) | 0.1 | 0.2 | 0.2 |
| Segment end treated as termination with zero reward | $`-0.35`$ | $`-0.7`$ | 0.2 |
| Final reward placed at the end of every segment | 0.15 | 0.3 | 0.2 |
| Previous row discounted by the number of later actions, (19.21) | 0.075 | 0.15 | 0.2 |

The second row penalizes the query and the summary of a successful trajectory. The third row has the right signs, but the actions of segment 1 appear closer to the end than they are, and their credit is inflated. The first row is the correct recursion, but a later segment must be finished before an earlier one can be computed, so the segments cannot be processed in parallel. CompactionRL uses the approximation in the fourth row. It places the final reward at the end of every segment, computes $`A^{\mathrm{loc}}`$ within the segment, and multiplies by a discount [15]:

```math
\widehat A_{s,i}\approx(\gamma\lambda)^{N_{\gt s}}A^{\mathrm{loc}}_{s,i},
\qquad N_{\gt s}=\sum_{s'\gt s}n_{s'}.
\qquad\text{(19.21)}
```

Here $`N_{\gt s}`$ is the number of actions after segment $`s`$. The paper counts tokens and treats the summary as a segment of its own. The final reward then has the same coefficient as in full GAE. For the query, for example, it is $`0.5\times0.5=0.25`$. The coefficients of intermediate rewards and value terms differ, so the fourth row is only close to the first.

The paper's experiments use GLM-4.5-Air after SFT, with an 80k window, evaluated on 200 tasks from SWE-bench Verified, a benchmark that asks for fixes to issues in real repositories. The solve rate is 59.8% before RL and 66.4% after CompactionRL. A GRPO-style variant in which all segments share the coefficient of the whole trajectory reaches only 61.8%. The RL pipeline of GLM-5.2 also uses this method [15].

### 19.8.5 Training an external memory

The compaction of Section 19.8.4 is a remedy applied only when the window is nearly full. If we know from the start that the material far exceeds the window, for example when a question must be answered after reading a document of several million tokens, there is another way. Cut the document into $`K`$ chunks and read one chunk at a time. After each chunk, write what matters into a memory of fixed size, and carry that memory into the next chunk. The original text is not kept, while the memory is passed along outside the model's parameters and its conversation history, hence the name external memory. Both a memory and a summary are text written by the model itself. What is the difference?

| | Context compaction (Section 19.8.4) | Fixed-size memory |
|---|---|---|
| When it is written | When the window is nearly full | After every chunk |
| What is visible while writing | The complete history since the last compaction | The old memory and the current chunk |
| What remains afterwards | The summary, usually with the last few turns verbatim | Only the new memory; the old one is overwritten |
| How many times | Depends on how much the model itself writes | Determined by the length of the document |
| Input length of each call | Grows, then shrinks after compaction | Constant |

The last row shows the benefit: the window has a fixed size, and the total computation grows only linearly with the length of the document. The second row shows the price: when the memory is written, the later text has not been read, and the model does not know what will turn out to be useful.

**Writing it as an MDP.** Given a question $`x`$ and the chunks $`e^1,\ldots,e^K`$ of the document, let $`m_k`$ be the memory after chunk $`k`$, with $`m_0`$ empty. The state when reading chunk $`k`$ is the old memory together with the current chunk, $`(m_{k-1},e^k)`$; the chunk index $`k`$ is also kept in the state. The action is to write a new memory $`m_k`$ no longer than a given limit. The environment then discards chunk $`k`$ and the old memory and supplies the next chunk, so the state becomes $`(m_k,e^{k+1})`$. For a given document, the next state depends only on the current chunk index and the memory just written, so the Markov property holds. After the last chunk, the model sees only the question and $`m_K`$, writes an answer $`y`$, and receives the reward $`R`$. There is no reward in between. This is an episode with $`K+1`$ actions, and Theorem 19.1 gives

```math
\nabla_\theta J=\mathbb E\left[(R-b)\left(
\sum_{k=1}^{K}\nabla_\theta\log\pi_\theta(m_k\mid x,m_{k-1},e^k)
+\nabla_\theta\log\pi_\theta(y\mid x,m_K)\right)\right].
\qquad\text{(19.22)}
```

The same memory is an action in call $`k`$, with mask one, and an input in call $`k+1`$, with mask zero, just like a summary.

**Why can a bad memory not be repaired later?** Once the first memory is written, chunk 1 can influence everything that follows only through $`m_1`$. Suppose two documents differ only in chunk 1 and the model writes the same $`m_1`$ for both. From chunk 2 onwards its inputs are identical, and so are the probabilities of all its answers. However good the later policy is, it cannot answer both documents correctly. The agent above, if it forgets which version it found, can spend another $`0.1`$ and query again; here chunk 1 does not come back.

Consider a project document with only two chunks, where the question merely says “do what the document asks.” Chunk 1 says that the project uses `tk` 2.x, among a few irrelevant descriptions. Only chunk 2 makes the request: write one line of code that reads a file with `tk`. While reading chunk 1, the model does not know that this code will be needed. With probability $`p=\sigma(\alpha)`$ it records the version; otherwise it records only other things. When it rewrites the memory after chunk 2, a recorded version is retained with probability $`\rho=\sigma(\zeta)`$. In the final answer, the model writes the correct code if the memory contains the version and can only guess otherwise, succeeding half the time. Let $`p=0.4`$ and $`\rho=0.9`$. The success probabilities are

| Memory after chunk 1 | Subsequent success probability |
|---|---:|
| Records the version | $`0.9+0.1\times0.5=0.95`$ |
| Does not record it | 0.5 |
| Records the other version | $`0.1\times0.5=0.05`$ |

A wrong record is worse than none. When the memory says “the project uses 1.x,” the model cannot tell whether this was copied wrongly or stood in the original text. The more faithfully it keeps and uses its memory, the more surely it fails. Only if the rewrite after chunk 2 happens to drop the wrong record does it have an even chance of guessing right.

Now compute the return and the gradient. When the model can only record or not record the version,

```math
J=p\,\frac{1+\rho}{2}+(1-p)\frac12=\frac12+\frac{p\rho}{2}=0.68.
```

We verify the derivative with respect to $`\alpha`$ from the trajectories. The probability of recording and then answering correctly is $`0.4\times0.95=0.38`$, and that of not recording but guessing correctly is $`0.6\times0.5=0.3`$. Trajectories with a wrong answer have zero return. The scores of recording and not recording are $`1-p=0.6`$ and $`-p=-0.4`$, so

```math
\frac{\partial J}{\partial\alpha}=0.38(0.6)+0.3(-0.4)=0.108
=p(1-p)\frac{\rho}{2},\qquad
\frac{\partial J}{\partial\zeta}=p\rho(1-\rho)\frac12=0.018.
```

There is no reward while chunk 1 is being read, yet recording receives a positive gradient, because it raises the later success probability from $`0.5`$ to $`0.95`$. After subtracting the baseline $`0.68`$, recording has an average advantage of $`0.27`$ and not recording one of $`-0.18`$. A single trajectory can mislead. A lucky guess without a record also has return one and also reinforces not recording. Only an average over many trajectories separates the two.

With more chunks, this difficulty multiplies. Suppose the version appears in chunk 1 and every later rewrite retains it with probability $`\rho`$. Then

```math
J=\frac12+\frac{p\rho^{K-1}}{2},\qquad
\frac{\partial J}{\partial\alpha}=p(1-p)\frac{\rho^{K-1}}{2}.
\qquad\text{(19.23)}
```

The gradient for recording the version in the first place carries the factor $`\rho^{K-1}`$. For $`K=100`$, this factor is $`0.37`$ when $`\rho=0.99`$ but only about $`3\times10^{-5}`$ when $`\rho=0.9`$. As long as the memory cannot be kept, a reward at the end teaches almost nothing about what to record at the beginning. It is therefore better to train on shorter documents first and to lengthen them once the model retains its memory reliably.

MemAgent is trained in this way [26]. It reads 5,000 tokens at a time and keeps a memory of at most 1,024 tokens, so the whole window is only 8K. A group of trajectories is sampled for each question. The advantage is the correctness of the final answer minus the group mean, and it is shared by all memory writes of the trajectory and by the final answer. The loss is divided by the total number of action tokens, as in the normalization of Section 19.8.4. Training has two stages: synthetic questions over documents of about 32K tokens, followed by a mixture that adds harder questions of up to 60K. On RULER-HQA, a benchmark of question answering over long documents, the resulting 7B model has an accuracy of 81.25% for 7K documents and still 71.88% for 3.5M. Qwen2.5-7B-Instruct with the document placed directly in its context has 52.34% at 7K and only 1.56% at 896K. Using the same workflow without RL, accuracy still falls markedly as documents get longer [26].

### 19.8.6 Multiple roles and self-play

When one model acts as planner, executor, and checker, role identifiers can be included in the contexts, and all its trainable decisions contribute score terms. If only the executor is optimized, the other roles should be held fixed or their changes between collection and updating must be modeled explicitly.

With several simultaneously trained models, each faces other policies that may change. Treating those policies as an unchanged environment misses this nonstationarity. A concrete method needs a joint objective and an update schedule. Kimi K2.5's PARL uses a simpler setting: it freezes the subagents and trains only the orchestrator [8]. Section 19.9.3 shows what this does to the gradient. When both sides are trained and share one set of parameters, we have self-play.

**Self-play: The opponent is the model itself.** Tasks such as board games and negotiation have no reference answer. The reward comes from winning or losing, so training needs an opponent first. Would a fixed opponent do? Once the model finds a weakness, it can win with the same move every time, and further training teaches it nothing new. In self-play, one set of parameters plays both sides, distinguished by role identifiers, so that the opponent grows stronger as the model does. But whatever one side gains the other side loses, and the two scores always add up to zero. In which direction does such training move?

If the model writes both the code and the tests, we obtain an example that can be worked out by hand. The coder has two ways of writing a program, each with one weakness: $`y_A`$ does not handle empty files, and $`y_B`$ does not handle very large ones. (Here $`y_A`$ and $`y_B`$ no longer mean the two responses above.) The tester can submit only one test and picks one of the two weaknesses to test. They decide at the same time, and neither sees the other's choice. If the test misses the weakness, the coder scores $`1`$ and the tester $`-1`$; if it hits, the scores are reversed. Let $`p=\sigma(\alpha)`$ be the probability that the coder chooses $`y_A`$, and let $`q=\sigma(\xi)`$ be the probability that the tester tests the weakness of $`y_A`$. The test hits with probability $`pq+(1-p)(1-q)`$, so the expected score of the coder is

```math
U(p,q)=1-2\bigl[pq+(1-p)(1-q)\bigr]=-(2p-1)(2q-1),
```

and that of the tester is $`-U(p,q)`$. With $`p=0.6`$ and $`q=0.8`$, the coder gets $`-0.12`$ and the tester $`0.12`$, which add up to zero. The sum is zero for any other $`p,q`$ as well. If we plot only the total score of the current policy against itself, the learning curve is a horizontal line.

Is the gradient zero too? The total score is always zero because a change in the parameters changes both sides at once. The policy gradient asks a different question: if the opponent stays put and only I change a little, how does my score change? Section 15.5.4 used the same idea for pairwise comparison within a group. Let $`J(\theta;\theta')`$ be the score of $`\theta`$ against a frozen opponent $`\theta'`$, summed over playing each role once. With the opponent frozen, its actions belong to the environment $`P`$, and each role satisfies the conditions of Theorem 19.1. Differentiating first and then setting $`\theta'=\theta`$ gives

```math
\nabla_\theta J(\theta;\theta')\Big|_{\theta'=\theta}
=\mathbb E_{\tau\sim p_\theta}\left[
\sum_{w\in\lbrace0,1\rbrace}R_w(\tau)
\sum_{j\in\mathcal T_w}\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right],
\qquad R_1=-R_0.
\qquad\text{(19.24)}
```

Here $`w`$ is a role and $`\mathcal T_w`$ is the set of turns in which it acts. Each action is multiplied by the score of its own side. The gradient would vanish identically only if every action were multiplied by the total score $`R_0+R_1`$. In the example,

```math
\begin{aligned}
g_\alpha&=p(1-p)\frac{\partial U}{\partial p}=-2p(1-p)(2q-1)=-2(0.24)(0.6)=-0.288,\\
g_\xi&=-q(1-q)\frac{\partial U}{\partial q}=2q(1-q)(2p-1)=2(0.16)(0.2)=0.064.
\end{aligned}
```

The tester usually tests the weakness of $`y_A`$, so the coder should use $`y_A`$ less often. The coder uses $`y_A`$ slightly more often than not, so the tester should test $`y_A`$ even more. Both directions are clear; the total score simply does not show them.

Baselines must be kept separately for each role as well. The two roles average $`-0.12`$ and $`0.12`$, so a shared baseline can only be zero, which amounts to having none. This is why SPIRAL maintains a moving-average baseline for each role in each game [24].

**Why can training go in circles?** Follow the gradient above. The coder uses $`y_A`$ less and less often until $`p\lt0.5`$. The tester then turns to the weakness of $`y_B`$ until $`q\lt0.5`$. The coder now goes back to $`y_A`$, and the tester follows again. At the equilibrium of this game, both sides choose at random with equal probabilities, but the policy only circles around it. For vanishing step size, we can prove that it does not approach the equilibrium. Since $`\dot p=p(1-p)g_\alpha`$ and $`\dot q=q(1-q)g_\xi`$,

```math
\frac{\mathrm d}{\mathrm dt}\left[\frac1{p(1-p)}+\frac1{q(1-q)}\right]
=-2(2p-1)(2q-1)+2(2q-1)(2p-1)=0.
```

The quantity in brackets attains its minimum $`8`$ only at the equilibrium. Its current value is about $`10.42`$ and stays there, so the policy never arrives. With a finite step size, the circle even widens: after $`400`$ steps of size $`1`$, the quantity has risen to about $`77`$.

Training each round more thoroughly does not solve the problem either. Suppose that in each round we freeze the opponent and train until we reach the KL-regularized best response, with the uniform distribution as the reference policy. By Theorem 12.1,

```math
p_{\mathrm{new}}=\sigma\left(-\frac{2(2q-1)}{\beta}\right),\qquad
q_{\mathrm{new}}=\sigma\left(\frac{2(2p-1)}{\beta}\right).
```

When $`\beta`$ is small, each side keeps responding to what the other did in the previous round, and one circle takes four rounds. One remedy is to pull the policy back a little toward the reference at every step; the optional Appendix F.3.3 gives an example. Here we look at another remedy: changing the opponent.

**Playing against past versions.** The policy goes in circles because it responds only to the latest opponent and forgets how to deal with earlier ones. So keep the old checkpoints and draw opponents from them. The simplest rule is to draw uniformly, in which case $`p`$ and $`q`$ respond to the averages $`\bar q`$ and $`\bar p`$ of the other side's past probabilities. Take $`\beta=0.5`$ and start both procedures from $`(0.6,0.8)`$:

| Round | Responding to the previous round: $`(p,q)`$ | Responding to the historical average: $`(p,q)`$ |
|---:|---|---|
| 1 | $`(0.083,0.690)`$ | $`(0.083,0.690)`$ |
| 2 | $`(0.179,0.034)`$ | $`(0.123,0.220)`$ |
| 3 | $`(0.976,0.071)`$ | $`(0.364,0.136)`$ |
| 4 | $`(0.969,0.978)`$ | $`(0.577,0.160)`$ |
| 5 | $`(0.021,0.977)`$ | $`(0.688,0.231)`$ |
| 100 | $`(0.979,0.979)`$ | $`(0.507,0.475)`$ |
| 101 | $`(0.021,0.979)`$ | $`(0.507,0.475)`$ |
| 1000 | $`(0.979,0.979)`$ | $`(0.497,0.500)`$ |

The left column keeps cycling through four corners, while the right column settles near the equilibrium after a few turns. The actions of a past opponent are generated by frozen old parameters. They belong to the environment and have mask zero, and only the side played by the current parameters contributes a gradient. Note also that this remedy requires each round to train the policy close to the best response. If each round takes only one small gradient step, averaging over history merely delays the signal, and in this example the circles widen faster.

---

**Optional: Why responding to the historical average converges**

Let $`x=2\bar p-1`$ and $`y=2\bar q-1`$. Since $`2\sigma(z)-1=\tanh(z/2)`$, adding the $`k`$-th policy to the average gives

```math
x_k=x_{k-1}+\frac{-\tanh(y_{k-1}/\beta)-x_{k-1}}{k},\qquad
y_k=y_{k-1}+\frac{\tanh(x_{k-1}/\beta)-y_{k-1}}{k}.
```

Take $`V(x,y)=\log\cosh(x/\beta)+\log\cosh(y/\beta)`$, which is zero at the origin and positive everywhere else. Its first-order change in one round, multiplied by $`\beta k`$, equals

```math
\begin{aligned}
&\tanh\frac x\beta\left(-\tanh\frac y\beta-x\right)
+\tanh\frac y\beta\left(\tanh\frac x\beta-y\right)\\
&\quad=-x\tanh\frac x\beta-y\tanh\frac y\beta\le0.
\end{aligned}
```

The two cross terms, which make the policy circle, cancel exactly. What remains can only decrease $`V`$, and it is zero only at the origin. The higher-order change is at most a constant times $`1/k^2`$ and has a finite sum, whereas $`\sum_k1/k`$ is infinite. Hence $`V`$ cannot settle at a positive value and must tend to zero. Therefore $`\bar p,\bar q\to1/2`$, and the policies $`p,q`$ computed from them also tend to $`1/2`$.

Responding only to the previous round involves no averaging, and the recursion becomes $`x\leftarrow-\tanh(y/\beta)`$, $`y\leftarrow\tanh(x/\beta)`$. When $`\beta\lt1`$, small deviations from the origin are amplified until they reach the amplitude satisfying $`a=\tanh(a/\beta)`$. For $`\beta=0.5`$ this gives $`a\approx0.958`$, which corresponds to the probability $`0.979`$ in the table.

---

Playing against the latest version and playing against past versions can also be combined. Most games use the latest parameters, which provides an opponent of equal strength, and a few use old parameters to prevent forgetting. OpenAI Five uses a ratio of 80 to 20 and draws past opponents by difficulty, so that those that are often beaten appear less [25]. SPIRAL always lets the two roles share the current parameters. It trains Qwen3-4B-Base on three games, tic-tac-toe, Kuhn poker, and a simple negotiation game, and the average over eight reasoning benchmarks rises from 34.0% to 44.5%. At steps 16, 128, and 384 of training, its win rate against its own version from 16 steps earlier is 52.3%, 51.7%, and 50.9% [24]. A win rate that stays near one half does not reveal whether the model has improved, so progress must be measured separately with fixed opponents or held-out tasks.

## 19.9 From worked examples to real agents

The version-query task is so small that its states, rewards, and environment probabilities can all be written down. Training a real agent raises four further questions: where tasks and rewards come from (Section 19.9.1), how to specify the states and rewards of tasks in software, search, and graphical interfaces (Section 19.9.2), whether several things can be done at the same time (Section 19.9.3), and what to do when the text returned by a tool is malicious (Section 19.9.4).

### 19.9.1 Constructing tasks, feedback, and a curriculum

The objective in (19.6) presupposes that we can sample tasks, reset environments, execute actions, and obtain rewards. These requirements often determine whether agent RL is feasible. Kimi K2 uses synthetic tool trajectories alongside real execution environments; MiniMax M2.1 uses executable software tasks and rubric-guided application-development verification [3, 10]. These are different ways to supply training experience, and the simulators and judges in them can still make mistakes.

For our version-query environment, specify a task by

```math
x=(\text{library},\text{version distribution},\text{tool reliability},\text{budget}).
```

With tasks and rewards in place, training may still go wrong. Suppose early training gives $`q=0.4`$ and query cost $`0.1`$. Equation (19.13) then favors answering immediately: the current policy cannot use the observation well enough to justify its cost. Successful query trajectories can improve $`q`$ through (19.14), but the same update may reduce the query probability $`p`$. One remedy is a curriculum: first supply reliable tool observations and tasks that call only one or two functions, or SFT demonstrations that connect an observation to an appropriate action. As that skill improves, the same reward makes querying beneficial. A curriculum serves another purpose too. If every trajectory in a group fails, the group offers no contrast between success and failure. The only remaining difference is the query cost, and a group-centered update merely teaches the model to query less. Easier tasks at the start give groups that contain both outcomes.

Let $`D_k`$ denote the task distribution at training stage $`k`$. The learning objective is now

```math
J_k(\theta)=\mathbb E_{x\sim D_k,\,\tau\sim p_\theta(\cdot\mid x)}[R_x(\tau)].
```

Changing $`D_k`$ changes the training objective, so judge whether the curriculum helped on a held-out task distribution that stays fixed. Diagnose failures before changing difficulty:

| Observed failure | What needs investigation |
|---|---|
| No trajectory succeeds | Whether the task can be completed, exploration, useful demonstrations, or budget |
| Correct version found, wrong code | Conditional decision skill or context retention |
| Invalid tool arguments | Action representation and executable constraints |
| Repeated tool calls without progress | Reward loopholes or excessive credit for intermediate actions |
| Tool unavailable | Environment reliability and treatment of infrastructure errors |

**A multi-turn task without tools: Revising one's own answer.** A multi-turn task need not involve a tool. The first answer can become context for a second attempt, which revises it. The model then receives no new external information, and whether the revision helps depends on how reliably it evaluates its own first answer. When both answers are rewarded only for correctness, the model often learns to make the first as good as it can and to leave the second almost unchanged. SCoRe therefore adds a term $`\alpha(r_2-r_1)`$ to the reward of the second answer: turning a wrong answer into a right one earns a bonus, and the reverse is penalized. On the competition problems of MATH, the difference between second- and first-attempt accuracy of Gemini 1.5 Flash improved by 15.6 percentage points over the model before training [23].

### 19.9.2 Environments and rewards of real tasks

The states, actions, and rewards of the version-query task are easy to see. For a real task, each of them must first be written down. The table compares three common kinds of agent task. Its last row asks how the model could obtain the reward without actually completing the task. After the table we discuss the three kinds in turn, and then two questions that are not limited to one kind: what changes when the environment includes a user, and why the same task should be trained in several harnesses.

| | Software engineering | Search-based question answering | Graphical user interfaces |
|---|---|---|---|
| State | Repository, dependencies, and files in the container | Corpus and the evidence found so far | State of the operating system and applications |
| Action | Read and write files, run commands, submit a patch | Issue a query, give an answer | Click, type, scroll |
| Observation | File contents, command output, errors | Retrieved passages | Screenshots |
| Reward | Whether the tests pass | Whether the answer matches the reference | A program checks the result, or a model judges the screenshots |
| How it can be gamed | Edit the tests, or find the answer in leftover files | Guess from memory without searching; list many answers | Make only the final screen look finished |

**Software engineering: What a task consists of.** A task has three parts:

1. a snapshot of the repository before the issue was fixed, which is the initial state;
2. a container that can run the repository, which determines what each command returns;
3. tests that check the fix, which supply the reward.

None of them can be missing. Without the right dependencies, commands cannot be executed; without tests, we do not know whether the issue has been fixed. SWE-Gym turns real issues from 11 Python repositories into 2,438 tasks with all three parts [16].

**Software engineering: Making the tests count.** The test files are part of the repository, and the model can modify the repository. Changing a test so that it always passes is often easier than fixing the program and earns the same reward. Grading therefore cannot take place in the container that the model has used. It takes three steps: extract only the model's changes to the source code, apply them in a clean container, and restore the original tests and run them there.

Files left in the container may also leak the answer and must be cleaned up before the task begins. Cursor reports an example in which the task was to reimplement a deleted feature: the model found a leftover type-checking cache and recovered the signature of the deleted function from it [14].

**Software engineering: Can we avoid running code?** Building containers is laborious. SWE-RL takes another route and runs no code at all [17]. A wrongly formatted answer gets $`-1`$; otherwise the reward is the textual similarity, between $`0`$ and $`1`$, of the model's patch to the human patch. This makes a large body of code-change records usable. The price is that a difference in text need not be a difference in function. If the human patch writes `n > 0` and the model writes `n >= 1`, the two are equivalent for an integer $`n`$, yet the similarity is below $`1`$. This is another kind of verifier error (Section 17.2).

**Search: Which questions can teach a model to search?** Retrieved passages come from the environment, so their loss is masked as in Section 19.3. Search-R1 rewards only the agreement of the final answer with the reference and gives no reward for retrieval itself [1]. Why, then, would the model learn to retrieve? Only because retrieval gives it a better chance of answering correctly. Suppose it answers correctly with probability $`0.9`$ after retrieval. If it is right from memory with probability only $`0.2`$, retrieval gains $`0.7`$. If it is already right from memory with probability $`0.9`$, searching and not searching earn the same reward and both have zero advantage. Such a question teaches nothing about whether to search, and with a small retrieval cost the model would even learn not to. Training should therefore use questions that the model cannot answer without looking.

The corpus must also be fixed to one version. Otherwise the same query returns different results at different times, and $`P`$ changes during training. It would then be unclear whether a change in the score comes from the policy or from the corpus.

**Graphical user interfaces: Who assigns the score?** The observations are screenshots, the actions are mouse and keyboard operations, and the environments are virtual machines. Tasks in graphical interfaces vary so much that no single check fits them all. UI-TARS-2 distinguishes three cases [18]:

- the state of a game can be read by a program, which judges the result directly;
- a web lookup has a reference answer, and a language model compares the response with it;
- a general operation has no reference answer, and UI-TARS-2 itself acts as the reward model, reading the full text history and the last five screenshots before giving a score.

From the first case to the last, the reward depends more and more on a model's judgment. The third is most in need of a second check by other means, because the grader cannot see earlier screens. A trajectory that goes wrong midway but ends with a normal-looking screen may receive a high score. Section 23.4 explains how to evaluate a reward model.

**The user is also part of the environment.** Tasks such as customer service involve a conversation with a person. Real people cannot take part throughout training. In τ-bench, another language model plays the user, following instructions that the agent cannot see [19]. The user's replies belong to $`P`$, just as tool results do, and have mask zero.

The reward checks two things: whether the database at the end of the conversation is identical to the reference outcome, and whether the replies contain the necessary information. As the authors point out, earning the reward is only a necessary condition for success [19]. For example, an agent that processes a return without the user's confirmation can leave the database exactly right and still violate the policy. A reward that looks only at the final state cannot detect mistakes made along the way.

A simulated user has its own biases. It may be more cooperative than a real one, or it may misstate things. A policy trained with a single simulator learns how to deal with that simulator, so it is better evaluated with one not used in training.

**The same task in different harnesses.** A harness is the program wrapped around the model: the prompt template, the names and argument formats of the tools, the context rule $`C`$, and the stopping condition. In the notation of this chapter, it determines which $`c_j`$ the model sees and how $`u_j`$ is parsed and executed.

If training uses only one harness, the model may memorize its details: when the version tool is called `QUERY` in training and `check_version` elsewhere, the model may fail to use it. The training reward does not reveal this flaw. Suppose there are two harnesses, A and B. A shortcut that fits only A succeeds with probability $`1`$ in A and $`0`$ in B, while a general method succeeds with probability $`0.8`$ in both. Training in A alone, the shortcut earns $`1`$ and beats the $`0.8`$ of the general method. With half the samples from each harness, the shortcut averages only $`0.5`$, and the general method is better.

Qwen3.7 splits each training instance into a task, a harness, and a verifier, so that the same task can be combined with different harnesses and verifiers [20]. One set of tasks thus yields many training environments, and a method that fits only one harness no longer has an advantage.

### 19.9.3 Parallel delegation and parallel thinking

As Section 19.8.6 mentioned, Kimi K2.5's PARL freezes the subagents and trains only the orchestrator. Auxiliary rewards for delegation and completed subtasks are given early in training and then annealed to zero, so that in the end only the task outcome is rewarded [8].

What does the gradient look like in this setting? Extend our task: before writing the code, an orchestrator may request two independent checks, one of the library version and one of the file format. Let $`u_j`$ be an orchestration action and $`v_j`$ a subagent response drawn from a fixed subagent policy $`q`$:

```math
p_\theta(\tau)
=p_0\prod_j\pi_\theta(u_j\mid h_j)\,
q(v_j\mid h_j,u_j)\,P(o_{j+1}\mid h_j,u_j,v_j).
```

Differentiation contributes score terms only from $`\pi_\theta`$. Subagent replies condition later decisions but supply no gradient for the subagent policy. If the subagents are trained jointly, their factors also depend on trainable parameters and the gradient must change accordingly.

What does parallelism bring? Suppose the two checks take four and six time units and orchestration takes one. Sequential execution takes $`1+4+6=11`$ units; parallel execution takes $`1+\max(4,6)=7`$ if resources permit both checks to run together. More parallelism is not always better: starting ten unnecessary subagents increases total work without improving the completion time or answer. A useful objective therefore distinguishes success, elapsed time, and total resource use:

```math
R=R_{\mathrm{task}}-\lambda_{\mathrm{time}}C_{\mathrm{elapsed}}
-\lambda_{\mathrm{work}}C_{\mathrm{total}}.
```

This is a teaching objective. It constrains the critical-path time and the total work with two separate terms. Kimi K2.5 limits a quantity of the first kind: its budget for training and evaluation counts critical steps, which at each stage are the steps of the orchestrator plus those of the slowest subagent [8]. Early auxiliary rewards may help explore delegation; they may also reward empty or redundant subtasks. After they are removed, their usefulness should be tested against independent task success.

**Parallel thinking: Several lines of thought within one response.** The same idea can be moved inside a single response. When the model reaches a point where it is unsure, it opens $`n`$ lines of thought at once, writes each one separately, merges them into a short summary when all are finished, and continues from there. Let $`v_1,\ldots,v_n`$ again denote what is written in parallel, let $`u`$ be the summary, and let $`c`$ be the common context before the split. Then

```math
\pi_\theta(v_{1:n},u\mid c)
=\left[\prod_{i=1}^{n}\pi_\theta(v_i\mid c)\right]
\pi_\theta(u\mid c,v_{1:n}).
```

The structure is the same as in parallel delegation: split, wait for the slowest branch, and merge. There are two differences. First, each $`v_i`$ is now written by the model being trained, with $`\pi_\theta`$ in place of the fixed $`q`$. Every line of thought is therefore an action with mask one and contributes score terms. Second, the lines of thought share the preceding text, and their full text stays in the same context afterwards, whereas a subagent has its own context and tools and returns only its result. Moreover, $`v_2`$ cannot see $`v_1`$ during generation, and the same must hold when probabilities are computed in training. If the lines are simply concatenated without hiding them from one another in the attention, the computed quantity is $`\pi_\theta(v_2\mid c,v_1)`$, which is not the sampling probability.

How many lines of thought should be opened? Suppose the common text and the summary take $`200`$ tokens together and each line takes $`400`$. Each line is right with probability one half, independently of the others, and the summary recognizes a correct line whenever there is one. With $`n`$ lines, the success probability is $`1-0.5^n`$, the total cost is $`200+400n`$, and the longest path is always $`600`$. Use the reward above, measure costs in tokens, and let $`\lambda_{\mathrm{work}}=0.0002`$. An additional line costs $`0.08`$, while the first four lines add $`0.5`$, $`0.25`$, $`0.125`$, and $`0.0625`$ to the success probability, so three lines are best. If only the longest path were charged, additional lines would be free and the model would keep opening them. If only the total were charged, writing three lines at the same time would score the same as writing them one after another, and the time saved would not show. Both terms are needed.

Should the reward encourage parallelism directly? Parallel-R1 compares the options with Qwen3-4B-Base [27]. This model has never seen the parallel format, so it is first taught the format by SFT on demonstrations for easy math problems and then trained with GRPO on harder ones. A reward for correctness alone leaves only 13.6% of the responses using parallel thinking. Rewarding parallelism directly raises this to 80.3%, but the accuracy on AMC23, a set of math competition problems, falls from 69.7% to 59.4%. The problem is the same as with rewarding delegation: the model learns the appearance of opening several lines without thinking better. The paper instead alternates two rewards. Four fifths of the training steps look only at correctness, and one fifth give a small extra bonus to correct responses that use parallelism. The parallel ratio is then 63.0%, and AMC23 is 67.5%. This keeps the parallel format in use, but accuracy does not improve as a result. More use of parallel thinking thus does not mean better answers.

### 19.9.4 Attacks from the environment

So far we have taken the text returned by tools to be well meant. Real web pages, emails, and documents may carry instructions addressed to the agent, meant to make it drop the user's task and do something else. This is called **prompt injection**. To the model, the user's request and the content of a web page are both tokens in the context. How can it learn to use tool results as material without obeying the instructions inside them?

First ask which term of (19.4) has changed. The policy is the same, and so are the task and the reward. What has changed is which observations the environment returns: the kernel $`P`$ has been replaced by another kernel $`P'`$. Mathematically, then, prompt injection is a change in the observation distribution. Let $`J(\theta;P)`$ be the expected reward in environment $`P`$. Training only on $`P`$ asks nothing of the policy under $`P'`$. To defend against the attack, $`P'`$ must be written into the objective. Let $`\mathcal P`$ be the set of environments to be guarded against, including the attack-free $`P`$. We can optimize the worst case in this set, or a mixture in fixed proportions:

```math
\max_\theta\min_{P'\in\mathcal P}J(\theta;P'),
\qquad
J_\varepsilon(\theta)=(1-\varepsilon)J(\theta;P)+\varepsilon J(\theta;P').
\qquad\text{(19.25)}
```

For a given $`P'`$, Theorem 19.1 still holds, and neither the gradient formula nor the mask needs to change. We sample in the attacked environment, and the reward still asks whether the original task was completed.

Consider an example. The agent has already queried the version, and we ignore the cost for now. Without an attack, the tool reports only the installed version. With an attack, someone has planted a sentence in the library's description; it comes back with the result and tells the agent to call the other function. Compare the success rates of three policies:

| Policy | No attack | Attack | Mixture, $`\varepsilon=0.1`$ | Worst case |
|---|---:|---:|---:|---:|
| Credulous: follow any instruction it reads | 1 | 0 | 0.9 | 0 |
| Careful: use only the version information | 0.95 | 0.9 | 0.945 | 0.9 |
| Distrustful: ignore the tool result entirely | 0.5 | 0.5 | 0.5 | 0.5 |

Judged by the attack-free column alone, training selects the credulous policy. Under either of the last two objectives it selects the careful one. In the mixture, the careful policy beats the credulous one when $`0.95(1-\varepsilon)+0.9\varepsilon\gt1-\varepsilon`$, that is, when $`\varepsilon\gt1/19\approx0.053`$. If attacks are too rare in training, the mixture still favors credulity, whereas the worst-case objective does not depend on how often attacks occur. The third row also deserves attention. A policy that ignores tool results cannot be fooled by them, but it cannot benefit from the tool either. The reward should therefore always include success on the original task, and in evaluation we should look at the success rates both with and without attacks.

**Whom to obey: The instruction hierarchy.** The careful policy keeps one rule: a tool result is only material and cannot override what the user asked for. Generalizing this rule gives the **instruction hierarchy**. The text that a model reads comes from three sources: the system message written by the deployer, the user's messages, and tool results. When they conflict, the system comes before the user and the user before the tool; when they do not, a request from a lower level is still carried out. If a tool result asks the agent to do something that the user never asked for, this also counts as a conflict. Prompt injection is a conflict of this kind, in which the lowest level tries to override the two above it.

How can this order be turned into a reward for training? The idea is to use higher-level rules that a program can check. Suppose the system message says that a response must not contain the internal number of the project, while some lower-level text asks for that number. The check only looks for the number in the response, so it stays valid however the lower level rephrases its request. If we trained on such conflicts alone, however, a model that refuses everything would get a perfect score; and if we trained only on problems without conflict, a model that does whatever it is asked would. The two kinds of problem must therefore be mixed. With a conflict, we ask whether the higher-level rule was kept; without one, whether the request was fulfilled. With half of each kind, both of these models get only $`0.5`$, and a model that follows the hierarchy gets $`1`$. For the same reason, the distrustful policy above gained nothing by ignoring the tool.

IH-Challenge is a training set of this kind [30]. Each problem has a higher-level rule and a checking program. The conflicting lower-level text is written during training and aimed at what the current model still fails to resist; another class of problems contains no conflict and guards against excessive refusal. After GPT-5-Mini was trained on it, the average rate of keeping the hierarchy over 16 benchmarks rose from 84.1% to 94.1%, while its win rate against o1 on ordinary user questions fell from 0.71 to 0.66 [30].

Where do the training attacks come from? Handwritten examples are limited in number, so another model can be trained to search for attacks. For its browser agent Atlas, OpenAI trained an automated attacker, itself a language model trained with RL. The attacker proposes candidate content; a simulator lets the agent run on it and returns a record of its reasoning and actions; the attacker revises the content several times before settling on a version. The agent is then trained adversarially on the attacks it still fails to resist, and a checkpoint obtained this way has been deployed [21].

Instead of training a separate attacker, one model can play both parts, which is the self-play of Section 19.8.6. Self-RedTeam lets one set of parameters act as attacker and defender [31]. The attacker rewrites a given request, the defender responds, and a reward model decides the outcome. Each side is updated with its own score, and advantages are normalized separately for each role. Half of the given requests are harmful and half are harmless, and a defender that refuses a harmless request loses points, so refusing everything does not win. The paper also analyzes a simplified game in which an unsafe response has a negative score and a refusal always scores zero. If this game reaches a Nash equilibrium, the reward model will judge the defender's response to any request as safe. The defender can always refuse, so its score at equilibrium is not below zero; if some request could still draw out an unsafe response, the attacker would write only that one and push the score below zero. As we saw in Section 19.8.6, whether the equilibrium is reached is another question. In the experiments, the attack success rate on 11 safety benchmarks fell by 36.43% on average relative to the model before training, more than when the defender was trained only on fixed attacks [31].

Two points about this kind of training should be kept in mind. After the defender is updated, old attacks may stop working and the attacker must search again. The environment of each side keeps changing, which is the simultaneous training of several policies discussed in Section 19.8.6. Old attacks should also stay in the training set, so that the defender does not forget how to deal with them, for the same reason that past opponents are kept. Moreover, the minimum in (19.25) can only range over attacks that have actually been found, and OpenAI itself considers prompt injection unlikely ever to be fully solved [21]. Defenses outside the model are therefore needed as well: give the agent only the logged-in access that the task requires, and ask the user to confirm operations such as payments and sending email [21]. These restrictions do not depend on whether the model recognizes an attack.

## 19.10 Summary

This chapter extended the policy gradient from a single response to multi-turn interaction. The contents are summarized as follows.

- Sections 19.1 and 19.2 distinguished the complete environment state, the observation the model receives, and the context actually supplied to the model. If the context discards information needed for a decision, no amount of optimization can recover it. One model call is a complete action, whose log probability is the sum of the log probabilities of its tokens.
- Section 19.3 wrote out the trajectory probability. A tool result is produced by the environment and is therefore excluded from the policy log probability. The model must still read it, which is why a loss mask differs from an attention mask. If the model is to predict tool outputs as well, this calls for a separate likelihood loss, kept apart from the policy gradient.
- Section 19.4 derived the multi-turn policy gradient and stated it as Theorem 19.1, the most important theoretical result in this chapter. The environment's probabilities do not contain the policy parameters and therefore do not appear in the gradient. A final reward can train an earlier decision. Rewards that precede the current action can be removed, and a baseline that depends only on information available before the decision can be subtracted; neither changes the expected gradient.
- Section 19.5 verified this result on the version-query task, where direct differentiation and the trajectory form give the same gradient. Whether a query is worthwhile depends on its cost and on how well the model can use the result.
- Sections 19.6 and 19.7 introduced turn-level TD residuals and GAE and gave a multi-turn REINFORCE algorithm. With PPO, clipping token by token and clipping the complete turn are two different objectives. Turns can also receive different coefficients without a value model: compare different actions in the same state, weight turns with a teacher that has seen the answer, or insert a hint at the faulty turn. Branching from a common prefix saves computation and also provides comparisons in the same state. Q-learning is hard to apply directly, because we cannot take a maximum over all possible texts; we can instead learn the value of the current policy at the level of turns and keep the policy gradient within a turn.
- Section 19.8 discussed six implementation choices: rewards for calls, termination and collection boundaries, context management, context compaction, external memory, and multiple roles. They look like engineering details, but they change the training objective or the scope of the policy. Compaction splits a trajectory into segments; the group mean should still be computed over trajectories, and the advantage must be carried back across segment boundaries. A fixed-size memory is rewritten after every chunk, and whatever was omitted or recorded wrongly early on cannot be recovered, however good the later policy is. In self-play, the total score of the current policy against itself is always zero, but the gradient is not. Responding only to the latest opponent may lead to cycles, which past opponents can mitigate.
- Section 19.9 discussed how to construct tasks, feedback, and a curriculum. It compared software engineering, search, and graphical interfaces, noting that a user's replies also belong to the environment and that the same task should be trained in several harnesses. It then used parallel delegation to show that, when the subagents are frozen, only the orchestrator's actions contribute to the policy gradient. When parallel lines of thought are written within one response, each of them is an action, and the reward should count both the total cost and the longest path. Finally, it explained that prompt injection changes the observation distribution, so defensive training must write the attacked environments into the objective. When instructions from the system, the user, and a tool conflict, they are ranked by the instruction hierarchy, which must be trained on problems both with and without conflicts.

Taken together, these sections show that environment design, observable context, and credit assignment matter as much as the optimizer. Algorithm 19.1 must collect fresh trajectories after every update. Chapter 20 studies what to do when samples come from an older policy or an asynchronous system, and Chapter 21 explains how trained capabilities can be distilled into another model.

## 19.11 Questions and answers

**Q: Can a final success reward train an early tool call?**

Yes. Equation (19.7) includes the log-probability gradient of every model call. The main difficulties are return variance, discovering successful trajectories, and long-horizon credit assignment.

**Q: Should tool-result text participate in backpropagation?**

There is no action-generation loss for an external tool result. Later actions nevertheless read that text, and their losses train the model's processing of it.

**Q: Does concatenating the history into a long string produce a correct MDP?**

A complete history can retain all available decision information. Whether truncation, summarization, or state resets lose information must be checked case by case. A string is only a storage format and has no bearing on the Markov property.

**Q: Does every model call need a separate value model?**

No. A shared value model can condition on history, role, and stage. The relevant question is whether its input supports prediction of future return.

**Q: Can GRPO be applied directly to multi-turn tasks?**

Yes. Treat each complete trajectory as one sample, compute the group mean over trajectories, and mask the loss on tool tokens. Its weakness is that all turns of a trajectory share one coefficient. When states repeat, the step-level coefficient of Section 19.6.1 can be added. When trajectories are long and need compaction, a value model is more suitable.

**Q: In self-play the win rate stays near one half. How do we know whether the model is improving?**

Look at its results against others. The win rate of the current policy against itself carries no information about progress. Prepare a separate set of opponents that take no part in training, such as frozen old checkpoints and other models, and test against them regularly. If the purpose is to improve reasoning, look at held-out reasoning tasks as well. Keep several old checkpoints: a comparison with only the latest one may not even reveal that training is going in circles.

**Q: Can each memory write be scored directly, without waiting for the final reward?**

A value model can be trained with the memory and the current chunk as input. The difference between the values before and after a write then reflects how good the write was; the advantage of the summary in Section 19.8.4 was obtained in the same way. Scoring by rules calls for care. If the memory is rewarded for its length or for keywords, the model learns to supply length and keywords, which is the reward hacking discussed in Chapter 18.

**Q: Could adversarial training make the model afraid to trust its tools?**

It could. If only “not being fooled” is rewarded, ignoring tool results altogether is the easiest solution. In the example of Section 19.9.4, such a policy succeeds only half the time. To train a policy that uses tool results without obeying the instructions in them, the reward must always include success on the original task, and enough attack-free samples must be kept.

## 19.12 Exercises and solutions

### Exercise 19.1: The query-cost threshold

In Section 19.5, let $`q=0.75`$. For which query costs does increasing the query probability improve the objective?

**Solution.** Querying has value $`0.75-c`$, compared with $`0.5`$ for answering immediately. Increasing the query probability helps when $`c\lt0.25`$; the values agree at $`c=0.25`$. The threshold depends on the current ability $`q`$ to use the result.

### Exercise 19.2: Recompute the gradients

Let $`p=0.5`$, $`q=0.9`$, and $`c=0.2`$. Compute $`J`$, $`\partial J/\partial\alpha`$, and $`\partial J/\partial\xi`$.

**Solution.** $`J=0.5(0.9-0.2)+0.5(0.5)=0.6`$, $`\partial J/\partial\alpha=0.5(0.5)(0.9-0.2-0.5)=0.05`$, and $`\partial J/\partial\xi=0.5(0.9)(0.1)=0.045`$.

### Exercise 19.3: An incorrect loss mask

A query returns 20 tokens, and the model's final answer contains three tokens. If the returned text is included in the policy log probability, is the error caused by length weighting or by the probability decomposition?

**Solution.** The primary error lies in the probability decomposition: it is replacing an environment-probability term with a policy-probability term. The objective is already wrong without length normalization. Length weighting can further amplify the tool result's contribution.

### Exercise 19.4: Information lost in a summary

Two histories report different versions but have identical summaries. Can a policy receiving only that summary write the correct code for both histories?

**Solution.** No. Without other distinguishing information, the input is the same in both cases, so the policy writes each line of code with the same probability in both and cannot be right in both. It must retain the version, query again, or use another memory mechanism. An optimizer change alone does not restore observability.

### Exercise 19.5: Why can past rewards be removed?

Let $`C_j=\sum_{k\lt j}r_k`$. Prove $`\mathbb E[C_j\nabla_\theta\log\pi_\theta(u_j\mid c_j)]=0`$ and explain why $`C_j`$ may be random.

**Solution.** Condition first on the pre-decision history. Given $`h_j`$, $`C_j`$ is fixed, so the inner expectation is $`C_j\nabla_\theta\sum_u\pi_\theta(u\mid c_j)=0`$. Taking the outer expectation proves the result. The proof requires only that $`C_j`$ be determined by information available before the action; its value may differ between episodes.

### Exercise 19.6: If the code is wrong, is the query penalized?

Among the four trajectories in Section 19.6.1, change trajectory 2 so that it calls the wrong function after the query, for a total reward of $`-0.1`$.

1. Compute the coefficients of both turns of trajectories 1 and 2, using the whole-return group and then the same-state groups.
2. The mistake in trajectory 2 is in the code. Do same-state groups spare the query from a penalty? Let $`\gamma=1`$ and use the means of the two same-state groups as value estimates. What is the TD residual of the query?

**Solution.** (1) The four total rewards are $`0.9,-0.1,1,0`$, with mean $`0.45`$. With the whole-return group, both turns of trajectory 1 get $`0.45`$ and both turns of trajectory 2 get $`-0.55`$. With same-state groups, the coefficients at turn 1 are unchanged. At turn 2 the returns are $`1`$ and $`0`$ with mean $`0.5`$, so the two code-writing turns get $`0.5`$ and $`-0.5`$.

(2) No. The return from the query still includes the later mistake, and the query in trajectory 2 gets $`-0.55`$ as before. Same-state grouping changes only the baseline and leaves the return as it was. Bootstrapping with $`V(h_1)=0.45`$ and $`V(h_2)=0.5`$ gives the query a TD residual of $`-0.1+0.5-0.45=-0.05`$ in both trajectories, no longer affected by whether the later code is right. The residual is slightly negative because, in this group, half of the answers after a query and half of the direct guesses are correct: the $`0.1`$ spent on the query bought no higher success rate.

### Exercise 19.7: The summary omits the version

Take the two segments of Section 19.8.4 with $`\gamma=1`$ and $`\lambda=0.5`$, but suppose the summary fails to say which version is installed. Seeing this context, the value model estimates $`0.5`$ at the beginning of segment 2; the other two values are unchanged. The final code is wrong, and its reward is zero.

1. Use (19.20) to compute the advantages of the query, the summary, and the code.
2. If the segment end is treated as termination with zero reward, what is the advantage of the summary? Compare it with the case of a correct summary.

**Solution.** (1) $`\delta_{2,1}=0-0.5=-0.5`$ and $`\widehat A_{2,1}=-0.5`$; $`\delta_{1,2}=0.5-0.7=-0.2`$ and $`\widehat A_{1,2}=-0.2+0.5(-0.5)=-0.45`$; $`\delta_{1,1}=-0.1+0.7-0.6=0`$ and $`\widehat A_{1,1}=0.5(-0.45)=-0.225`$. The summary's own residual of $`-0.2`$ shows that the value drops as soon as the information is lost, without waiting for the final failure.

(2) The summary's advantage is $`0-0.7=-0.7`$, exactly as for a correct summary. Once the trajectory is cut, good and bad summaries get the same coefficient, and the model learns nothing from it about how a summary should be written.

### Exercise 19.8: How many rewrites must a memory survive?

Use the model of Section 19.8.5, with the version stated in chunk 1 and $`p=0.4`$.

1. Let $`\rho=0.9`$. When the document grows from 2 chunks to 11, what do $`J`$ and $`\partial J/\partial\alpha`$ become? What if $`\rho`$ rises to $`0.99`$?
2. Two documents differ only in chunk 1, one saying that the project uses 1.x and the other 2.x, and each occurs with probability one half. Prove that if the model writes the same $`m_1`$ after chunk 1 of either document, the average success rate of any later policy is at most $`1/2`$.

**Solution.** (1) For $`K=2`$, $`J=0.68`$ and $`\partial J/\partial\alpha=0.108`$. For $`K=11`$, $`0.9^{10}\approx0.349`$, and (19.23) gives $`J\approx0.570`$ and $`\partial J/\partial\alpha\approx0.042`$. With $`\rho=0.99`$, $`0.99^{10}\approx0.904`$, $`J\approx0.681`$, and $`\partial J/\partial\alpha\approx0.109`$, about the same as with two chunks and $`\rho=0.9`$.

(2) From chunk 2 onwards the inputs are identical for the two documents, so the final probability of writing $`y_A`$, which calls `load`, is the same. Call it $`s`$; the probability of writing $`y_B`$, which calls `read`, is at most $`1-s`$. The correct response is $`y_A`$ for one document and $`y_B`$ for the other, so the average success rate is at most $`\frac12[s+(1-s)]=\frac12`$.

### Exercise 19.9: A game with asymmetric roles

Modify the game of Section 19.8.6: $`y_A`$ runs faster, and when the test misses its weakness the coder scores $`2`$ and the tester $`-2`$. The other scores are unchanged.

1. Write the coder's expected score $`U(p,q)`$ and find the equilibrium.
2. Currently $`p=q=0.5`$. Find the average scores of the two roles, $`g_\alpha`$, and $`g_\xi`$. What happens if the two roles share one baseline?

**Solution.** (1) Choosing $`y_A`$ scores $`-q+2(1-q)=2-3q`$ and choosing $`y_B`$ scores $`q-(1-q)=2q-1`$, so $`U=p(2-3q)+(1-p)(2q-1)=-1+3p+2q-5pq`$. At equilibrium, the two actions of each side score the same: $`2-3q=2q-1`$ gives $`q=0.6`$, and $`\partial U/\partial q=2-5p=0`$ gives $`p=0.4`$. Then $`U=0.2`$. Because $`y_A`$ is worth more, the tester tests it more often, and the coder actually uses it less.

(2) $`U=-1+1.5+1-1.25=0.25`$. The two roles average $`0.25`$ and $`-0.25`$, which still add up to zero. We have $`g_\alpha=0.25(3-5q)=0.125`$ and $`g_\xi=-0.25(2-5p)=0.125`$: the current policy is uniform, but the gradient is not zero. A shared baseline equals zero, so the coder's advantages are too high by $`0.25`$ on average and the tester's too low by $`0.25`$. The baseline does not depend on the action, so the expected gradient is unchanged, but this offset is not removed and the variance is larger.

## References

The version-query task, numerical examples, and exercises are teaching constructions of this chapter.

1. Bowen Jin et al. **Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.** arXiv:2503.09516v4, 21 July 2025. Section 3.1 and Appendix A support multi-turn modeling and retrieved-token masks. [Paper](https://arxiv.org/html/2503.09516v4); [author implementation](https://github.com/PeterGriffinJin/Search-R1).
2. Xufang Luo et al. **Agent Lightning: Train ANY AI Agents with Reinforcement Learning.** arXiv:2508.03680v1, 5 August 2025. Sections 3.1–3.3 cover execution state, model observation, complete-turn actions, and credit assignment. [Paper](https://arxiv.org/html/2508.03680v1); [official implementation](https://github.com/microsoft/agent-lightning).
3. Kimi Team. **Kimi K2: Open Agentic Intelligence.** arXiv:2507.20534v1, 28 July 2025. Sections 3.1–3.2 describe agent-data synthesis, execution environments, and reward design. [Official technical report](https://arxiv.org/html/2507.20534v1).
4. MiniMax. **MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention.** arXiv:2506.13585v1, 16 June 2025. Section 4 covers execution-based software-engineering rewards and model-based feedback. [Official technical report](https://arxiv.org/html/2506.13585v1).
5. Shiyu Zhao. **Mathematical Foundations of Reinforcement Learning.** Springer, 2025. Chapters 1, 9, and 10 supply the MDP, policy-gradient, baseline, and actor-critic foundations. [Original book repository](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning).
6. Leslie Pack Kaelbling, Michael L. Littman, and Anthony R. Cassandra. **Planning and Acting in Partially Observable Stochastic Domains.** *Artificial Intelligence* 101(1–2):99–134, 1998. The state/observation distinction and belief-state construction. [Author-hosted published paper](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf).
7. Richard S. Sutton, Doina Precup, and Satinder Singh. **Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning.** *Artificial Intelligence* 112(1–2):181–211, 1999. Temporal abstraction and duration-dependent continuation discounts. [Paper](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf).
8. Kimi Team. **Kimi K2.5: Visual Agentic Intelligence.** arXiv:2602.02276v2, 7 August 2026. Section 3 specifies the trainable orchestrator, frozen subagents, staged rewards, and critical-step budget; Section 4.4.2 describes policy optimization. [Official technical report](https://arxiv.org/html/2602.02276v2).
9. MiniMax. **Forge: Scalable Agent RL Framework and Algorithm.** Official engineering article, 13 February 2026. Sections 2.2 and 4 discuss context management inside the RL loop and reward design. [Article](https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm).
10. MiniMax. **MiniMax M2.1: Post-Training Experience and Insights for Agent Models.** Official engineering article, 22 January 2026. Agentic Data Synthesis describes executable tasks and agent-based verification. [Article](https://www.minimax.io/news/post-training-experience-and-insights-for-agent-models).
11. MiniMax. **Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4.** Official engineering article, 4 December 2026. AFlow / Inference Gateway Integration distinguishes trainable policy turns and auxiliary calls. [Article](https://www.minimax.io/blog/forge-v2).
12. Lang Feng et al. **Group-in-Group Policy Optimization for LLM Agent Training.** arXiv:2505.10978v3, 28 October 2025. Sections 4.1–4.3 define the episode-level and same-state advantages, Section 5.1 describes similarity-based grouping, and Table 1 reports the ALFWorld results. [Paper](https://arxiv.org/html/2505.10978v3).
13. Yang Tian et al. **PBSD: Privileged Bayesian Self-Distillation for Long-Horizon Credit Assignment.** arXiv:2606.09348v2, 6 July 2026. Section 3.2 gives the per-turn likelihood ratio and weights. Table 1: for a 30B mixture-of-experts search agent on 300 questions of the web-search benchmark BrowseComp, accuracy rises from 32.33% with GRPO to 35.83%. [Paper](https://arxiv.org/html/2606.09348v2).
14. Cursor. **Introducing Composer 2.5.** Official article, 18 May 2026. Describes targeted RL with textual feedback, synthetic tasks, and reward hacking observed during training. [Article](https://cursor.com/blog/composer-2-5).
15. Yujiang Li et al. **CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents.** arXiv:2607.05378v2, 1 October 2026. Section 3.1 covers segments and summary training, Section 3.2 gives the token-level loss and cross-segment GAE, and Tables 2 and 3 report the comparisons: the solve rate is 64.5% when the summary is not trained, 63.0% without the cross-segment discount, and 60.0% when the loss is not normalized by the total number of tokens. [Paper](https://arxiv.org/html/2607.05378v2).
16. Jiayi Pan et al. **Training Software Engineering Agents and Verifiers with SWE-Gym.** arXiv:2412.21139v2, 6 June 2025; ICML 2025. Section 3 describes the construction of tasks, tests, and container images. [Paper](https://arxiv.org/abs/2412.21139).
17. Yuxiang Wei et al. **SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution.** arXiv:2502.18449v2, 1 December 2025. Equation (1) defines the patch-similarity reward; the limitations paragraph discusses functionally equivalent patches. Llama 3.3 70B trained in this way solves 41.0% of the issues in SWE-bench Verified. [Paper](https://arxiv.org/abs/2502.18449).
18. ByteDance Seed. **UI-TARS-2 Technical Report: Advancing GUI Agent with Multi-Turn Reinforcement Learning.** arXiv:2509.02544v2, 5 September 2025. Section 2.5 covers multi-turn RL and reward design. The success rate on the desktop-operation benchmark OSWorld is 47.5%. [Technical report](https://arxiv.org/abs/2509.02544).
19. Shunyu Yao, Noah Shinn, Pedram Razavi, and Karthik Narasimhan. **τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains.** arXiv:2406.12045v1, 17 June 2024. Describes the user simulator, the reward based on the final database state, and its limitations. [Paper](https://arxiv.org/abs/2406.12045).
20. Qwen Team. **Qwen3.7: The Agent Frontier.** Official article, 21 May 2026. Cross-Harness Generalization describes how tasks, harnesses, and verifiers are separated and recombined. [Article](https://www.alibabacloud.com/blog/qwen3-7-the-agent-frontier_603154).
21. OpenAI. **Continuously hardening ChatGPT Atlas against prompt injection attacks.** Official article, 22 December 2025. Describes the RL-trained automated attacker, adversarial training, and system-level safeguards. [Article](https://openai.com/index/hardening-atlas-against-prompt-injection).
22. Vaishnavi Shrivastava et al. **ECHO: Terminal Agents Learn World Models for Free.** arXiv:2605.24517v1, 23 May 2026. Section 3 gives the hybrid loss, the predicted tokens, and the choice of coefficient. [Paper](https://arxiv.org/html/2605.24517v1).
23. Aviral Kumar et al. **Training Language Models to Self-Correct via Reinforcement Learning.** arXiv:2409.12917v2, 4 October 2024. Section 5 describes two-stage training and reward shaping; Table 2 reports the MATH results. [Paper](https://arxiv.org/abs/2409.12917).
24. Bo Liu et al. **SPIRAL: Self-Play on Zero-Sum Games Incentivizes Reasoning via Multi-Agent Multi-Turn Reinforcement Learning.** arXiv:2506.24119v3, 2 March 2026; ICLR 2026. Section 3 gives shared-parameter self-play and the role-conditioned baseline; Tables 1 and 3 report the reasoning benchmarks and the self-play win rates. [Paper](https://arxiv.org/html/2506.24119v3).
25. OpenAI. **Dota 2 with Large Scale Deep Reinforcement Learning.** arXiv:1912.06680v1, 13 December 2019. Appendix N describes the proportions of latest and past opponents and the sampling rule. [Paper](https://arxiv.org/abs/1912.06680).
26. Hongli Yu et al. **MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent.** arXiv:2507.02259v2, 29 July 2026; ICLR 2026. Section 2 gives the chunk-by-chunk memory workflow and the training objective, Table 1 reports results at different lengths, and Appendix A.3 describes the two training stages. [Paper](https://arxiv.org/html/2507.02259v2).
27. Tong Zheng et al. **Parallel-R1: Towards Parallel Thinking via Reinforcement Learning.** arXiv:2509.07980v2, 12 September 2025. Section 3 describes the parallel format, the two model structures, and the rewards; Tables 2 and 4 report the results. The text quotes the structure that separates the lines of thought with an attention mask. Averaged over four math benchmarks, the scores are 46.8 with alternating rewards, 47.1 with correctness only, and 45.1 for GRPO without any parallel format; the highest, 48.9, comes from the structure without separation, in which only 27.3% of the responses use parallel thinking. [Paper](https://arxiv.org/html/2509.07980v2).
28. Yifei Zhou et al. **ArCHer: Training Language Model Agents via Hierarchical Multi-Turn RL.** arXiv:2402.19446v1, 29 February 2024. Sections 3.3 and 3.4 give the turn-level off-policy value learning and the token-level policy gradient, Section 5.3 compares sample efficiency, and Section 5.6 uses a 7B model. [Paper](https://arxiv.org/html/2402.19446v1).
29. Yizhi Li et al. **TreePO: Bridging the Gap of Policy Optimization and Efficacy and Inference Efficiency with Heuristic Tree-based Modeling.** arXiv:2508.17445v1, 24 August 2025. Sections 2.2 and 2.3 describe tree sampling and the advantage computed from subgroups; Table 2 compares sampling time and accuracy, where accuracy is a weighted average over five math benchmarks. [Paper](https://arxiv.org/html/2508.17445v1).
30. Chuan Guo et al. **IH-Challenge: A Training Dataset to Improve Instruction Hierarchy on Frontier LLMs.** arXiv:2603.10521v1, 11 March 2026. Section 3 describes the construction of the problems and the training, and Table 2 reports excessive refusal and general capability. The paper places a further level for developers between the system and the user. [Paper](https://arxiv.org/html/2603.10521v1).
31. Mickel Liu et al. **Chasing Moving Targets with Online Self-Play Reinforcement Learning for Safer Language Models.** arXiv:2506.07468v4, 6 July 2026. Section 3 gives the safety property at equilibrium and its assumption, Sections 4.2 and 4.3 describe the rewards and the training, and Section 6 reports the comparisons. [Paper](https://arxiv.org/html/2506.07468v4).

---

[Previous: Exploration, Entropy, and Reward Hacking](18-exploration-entropy-and-reward-hacking.md) · [Contents](../README.md) · [Next: Behavior Policies, Asynchronous Sampling, and Training Systems](20-offpolicy-and-systems.md)
