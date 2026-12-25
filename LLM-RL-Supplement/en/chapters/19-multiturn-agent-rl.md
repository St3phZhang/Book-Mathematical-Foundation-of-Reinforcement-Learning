# Chapter 19: Reinforcement Learning for Multi-Turn Tool-Using Agents

![Figure 19.1: Where we are in this book](../../examples/figures/map-19-en.svg)

**Figure 19.1** Where we are in this book.

Chapter 18 examined why training stalls or goes astray. Up to that point, a task ended once the model had written a response and received its reward. Many tasks, however, require the model to query a tool first, look at the result, and only then decide what to do next. This chapter extends a single response to a sequence of model calls and environment interactions and asks three questions: how to define states and actions, how a final reward can train an earlier decision, and how to treat text returned by a tool. We first derive a multi-turn policy gradient from the trajectory probability and then verify it on a tool-use task that can be worked out by hand. Readers should be familiar with Chapters 11, 13, 15, and 17 and with the policy-gradient and actor-critic theory of the original book [5] before studying this chapter.

## 19.1 Motivating example: Choosing an action before answering

We begin with a minimal example, a small change to our four-cell navigation task. The start is still $`(0,0)`$, the goal is still $`(1,1)`$, and the two candidate routes are still $`y_A=`$ `R D STOP` and $`y_B=`$ `D R STOP`. At the beginning of each episode, however, the environment blocks either $`(0,1)`$ or $`(1,0)`$, each with probability $`1/2`$. The model is initially unaware of the blocked cell.

A model that immediately selects a route can succeed with probability at most $`1/2`$. Alternatively, it can first call a query tool that reveals the blocked cell, then choose a route using the returned information. The query has a cost. We therefore need to evaluate the information obtained from a call together with its cost.

This example raises three questions:

1. Should the model query the tool?
2. After querying, can it use the result correctly?
3. When the final route succeeds, how should the earlier query decision be updated?

The third question connects tool use to policy gradients. A final reward must influence earlier decisions, while a tool result becomes information available to later decisions, and training must preserve this causal order. Kimi K2 and MiniMax-M1 train with executable agent environments [3, 4]; Search-R1 and Agent Lightning provide public implementations that can be consulted [1, 2]. We develop the probability model first and then return to the design of training environments.

## 19.2 States, observations, histories, and actions

### 19.2.1 What the environment knows and what the model observes

Let $`j=1,\ldots,M`$ index interaction turns, and reserve $`t`$ for a token position within one model call. We use the following notation.

| Symbol | Meaning | Navigation example |
|---|---|---|
| $`z_j`$ | Complete environment state | Current position, blocked cell, remaining budget |
| $`o_j`$ | Observation currently received | Initial instruction or query result |
| $`h_j`$ | Visible history before the decision | Input, previous actions, tool results, and observed rewards |
| $`c_j=C(h_j)`$ | Context actually supplied to the model | Full history or a shortened representation |
| $`u_j`$ | Complete output of this model call | A query command or a route |
| $`r_j`$ | Reward after executing this turn's action | Query cost or a score for reaching the goal |

For analysis, $`h_j`$ includes observed rewards. The model input $`c_j`$ need not display them. In the basic derivation, the environment, query tool, and context-construction rule $`C`$ are fixed and independent of the trainable parameters $`\theta`$. Section 19.8 discusses cases in which some of them are trained.

The complete environment state can satisfy the Markov property:

```math
P(z_{j+1},o_{j+1},r_j\mid z_{1:j},u_{1:j})
=P(z_{j+1},o_{j+1},r_j\mid z_j,u_j).
\qquad\text{(19.1)}
```

The model may not observe $`z_j`$. Before a query, the blocked cell is part of the environment state but is absent from the model's information. This is a **partially observable Markov decision process**, or POMDP. It distinguishes the state from the observation [6]. A model call can be treated as a complete action regardless of the software framework implementing it.

The complete history $`h_j`$ contains the information acquired so far. With a fixed environment model and initial distribution, it determines a conditional distribution over future observations. We can therefore formulate a decision process on histories. A shortened context $`c_j`$ need not preserve this property.

For example, suppose two histories report different blocked cells. If a context organizer reduces both histories to “a query has been made,” the resulting model inputs are identical although the appropriate routes differ. Additional optimization cannot recover an observation that the input representation has discarded.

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

Normalize the right-hand side to sum to one. This belief is a sufficient information state under the specified model [6]. In our navigation task, the initial belief assigns probability $`1/2`$ to each blocked cell. A reliable query makes the belief concentrate on the reported cell. A language model need not explicitly store this two-entry vector, but its context must retain the information required to distinguish those cases. This is the difference between a complete history and an arbitrary short summary.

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

The probability that the query tool returns “upper cell blocked” belongs to $`P`$. Adding a term $`\log\pi_\theta(\text{tool result})`$ would replace an environment probability with a policy probability and would give a different gradient.

In storage, the whole interaction is usually one token sequence, so an action-loss mask $`m_t`$ marks the positions that belong to the policy. It is one for tokens sampled by the policy being trained, and zero for external observations, user inputs, and fixed template tokens. The policy objective sums only positions with $`m_t=1`$. Search-R1's retrieved-token mask follows this rule [1]. Logs may also contain auxiliary calls, so the origin of each call should be recorded: MiniMax M4's AFlow gateway separates trainable policy turns from auxiliary calls [11]. An auxiliary summary does not become a trained action merely because it appeared in an agent log.

**A loss mask differs from an attention mask.** The model must read the tool result to choose its next action. The loss mask removes only the loss term for “the policy generating the tool result”; the result still takes part in later computation, and losses on later actions still update the parameters that process this input.

---

**Optional: Letting the model predict tool outputs**

A failed trajectory still contains genuine feedback from the commands that were run: which file does not exist, which step raised an error. Under the mask above, this text serves only as input and never as a learning target. Can it be put to use as well? ECHO adds a prediction loss alongside the policy-gradient loss [22]. Let $`\mathcal O`$ be the positions of tool output and $`x_t`$ the $`t`$-th token of the whole interaction. Then

```math
\mathcal L(\theta)=\mathcal L_{\mathrm{PG}}(\theta)
-\frac{\lambda_{\mathrm{env}}}{|\mathcal O|}\sum_{t\in\mathcal O}
\log\pi_\theta(x_t\mid x_{\lt t}).
```

Does this contradict the rule that tool results have mask zero? It does not. The mask governs the first term, where the policy gradient still sums over actions only. The second term is a separate likelihood term. Each token has a fixed coefficient, multiplied by neither a reward nor an advantage, and the term fits the model to the environment's conditional distribution: given the visible history and the command just executed, which observation will the environment return? If tool tokens were put into the first term by mistake, they would be multiplied by the advantage: whenever a task failed, the model would lower the probability of the true error message it had just read.

How low the prediction loss can go depends on how regular the environment is. In the navigation task, each of the two cells is blocked with probability one half, so the negative log-probability of the whole query result cannot average less than $`\log2\approx0.693`$. That moving into a blocked cell raises an error, by contrast, is a fixed rule and can be learned. The two losses also share parameters, so a large $`\lambda_{\mathrm{env}}`$ competes with the policy update. The paper uses $`0.05`$; at $`0.2`$ some runs degenerate into commands whose outputs are easy to predict but useless. Format warnings added automatically by the surrounding program are also left out of the prediction, because such text is soon memorized and has nothing more to teach. On TerminalBench-2.0, the pass@1 rate of Qwen3-14B rises from 5.17% with GRPO alone to 10.79% [22].

---

### Example: The loss mask of one query trajectory

The table lists one query trajectory by content fragment. Each row may represent several tokens, and every position must retain its origin.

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

Expand the second term using (19.2). The context $`c_2`$ contains the tool result, but the objective contains no policy-probability term for generating that result. The query cost occurs after action 2, and the success reward occurs after action 4. The next section explains how these rewards enter the corresponding returns.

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

The outer $`\gamma^{j-1}`$ comes from discounting this objective from the initial state; if it is omitted, this should be stated.

Discounting once per model call, once per token, and once per unit of elapsed time defines three different objectives. If a macro-action lasts $`n_j`$ primitive time steps, a semi-Markov formulation discounts the next decision by $`\gamma^{n_j}`$. Rewards accumulated during that action must use the same time scale [7]. For example, primitive rewards $`r_{j,0},\ldots,r_{j,n_j-1}`$ contribute $`\sum_{\ell=0}^{n_j-1}\gamma^\ell r_{j,\ell}`$ before the continuation value is added. Dividing a loss by its token count is a separate weighting rule, different from temporal discounting.

---

## 19.5 A complete worked example: When is a query worthwhile?

We now work through the formulas on the navigation task. To allow hand calculation, reduce the model to two trainable probabilities:

- It queries on the first call with probability $`p=\sigma(\alpha)`$.
- After querying, it uses the tool result correctly with probability $`q=\sigma(\xi)`$.

Without a query, it selects $`y_A`$ or $`y_B`$ with equal probability; this conditional choice is fixed in the example. Let the query cost be $`c=0.1`$. A successful route earns one, and an unsuccessful route earns zero. The expected net reward after choosing to query is $`q-c`$. The expected reward from answering immediately is $`1/2`$.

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

The first derivative trains the query decision; the second trains the use of the returned information. Improving $`q`$ makes querying more valuable, so these abilities should be learned jointly. If $`q\lt0.6`$, querying currently has lower net value than answering immediately, and the derivative with respect to $`\alpha`$ becomes negative.

### 19.5.2 Obtaining the same answer from trajectory gradients

Now repeat the calculation with the trajectory form of the policy gradient. After aggregating over the blocked location and the outcome of a direct guess, there are four trajectory classes.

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

When these advantages are passed to PPO, the action granularity must be specified. The complete-turn ratio is

```math
\rho_j^{\mathrm{turn}}
=\frac{\pi_\theta(u_j\mid c_j)}{\pi_{\mathrm{old}}(u_j\mid c_j)}
=\prod_t\rho_{j,t}.
\qquad\text{(19.17)}
```

Clipping each $`\rho_{j,t}`$ separately and clipping (19.17) give different surrogate objectives. A shared turn-level advantage does not make the objectives equal. Token-level clipping is often convenient for long outputs. The complete-turn ratio corresponds to the macro-action probability but contains a potentially variable long product. The selected granularity is part of the algorithm definition.

### 19.6.1 Step-level credit: How to score each turn separately

TD residuals and GAE can give each turn its own advantage, provided that a value model is available. The group-relative methods of Chapter 15 need no value model; they compare $`K`$ trajectories of the same task with one another. Carried over to multi-turn tasks, they see only one total reward per trajectory, so all its turns share one coefficient. Superfluous actions in a successful trajectory are rewarded along with the rest, and correct queries in a failed one are penalized along with the rest. Without a critic, can we still tell which turn deserves the credit? Three approaches follow.

**Compare different actions in the same state.** Trajectories of one task start from the same point and often pass through the same states later on. GiGPO collects the moments that share a state into an additional group and compares subsequent returns only within that group [12]. Let $`g_{i,j}`$ label the state before turn $`j`$ of trajectory $`i`$, including the position and the information found so far, and let $`\mathcal S_{i,j}`$ be the set of all $`(k,l)`$ with $`g_{k,l}=g_{i,j}`$. The step-level coefficient is

```math
\widehat A^{\mathrm{step}}_{i,j}=G_{i,j}
-\frac{1}{|\mathcal S_{i,j}|}\sum_{(k,l)\in\mathcal S_{i,j}}G_{k,l}.
\qquad\text{(19.18)}
```

Let us work it out on the navigation task. Suppose that $`(0,1)`$ is blocked in this instance, the query cost is still $`0.1`$, and four trajectories are sampled. We subtract the mean but do not divide by the standard deviation. The group mean of the whole-trajectory returns is $`(0.9+0.9+1+0)/4=0.7`$.

| Trajectory | Total reward | Whole-return group: turn 1 | Whole-return group: turn 2 | Same-state group: turn 1 | Same-state group: turn 2 |
|---|---:|---:|---:|---:|---:|
| 1: Query, then a correct move | 0.9 | 0.2 | 0.2 | 0.2 | 0 |
| 2: Query, then a correct move | 0.9 | 0.2 | 0.2 | 0.2 | 0 |
| 3: Move directly, correct | 1 | 0.3 | none | 0.3 | none |
| 4: Move directly, wrong | 0 | $`-0.7`$ | none | $`-0.7`$ | none |

At turn 1, all four trajectories are at the start, and the return from there is the total reward. Both methods therefore give the query a coefficient of $`0.2`$. The difference lies in turn 2. The two trajectories that queried both have a subsequent return of $`1`$, the group mean is also $`1`$, and the move gets coefficient zero: every trajectory that reached this state went on to move correctly, so comparing them reveals nothing to improve in the move. The whole-return method still gives the move $`0.2`$, because its baseline of $`0.7`$ mixes in trajectories 3 and 4, which guessed without querying and say nothing about how to move after a query. The same-state group credits the success to the query.

The method depends on identifying states correctly. The agent stands at the start both before and after the query. If we grouped by position alone, the six moments would form one group with mean $`0.8`$; the query would get $`0.1`$ and the move would again get $`0.2`$, so the benefit of the information would be credited to the move.

There are two further limitations. The group mean in (19.18) includes the member's own return. As in Section 15.4.1, when the $`n`$ moments in a group come from different trajectories, this shrinks the expected coefficient by a factor of $`(n-1)/n`$. If one trajectory returns to the same state, the later return is affected by the earlier action, and the argument no longer holds. Moreover, a state that occurs only once always has a step-level coefficient of zero. GiGPO therefore adds the whole-return coefficient and the step-level coefficient, with weight one on the latter [12]; in our example the query gets $`0.4`$ and the move $`0.2`$. On ALFWorld, Qwen2.5-1.5B-Instruct reaches a success rate of 72.8% after GRPO training, and GiGPO is 13.3 percentage points higher [12]. In search-based question answering, states are texts that rarely repeat word for word, so the paper groups states whose similarity exceeds $`0.9`$.

**Weight each turn with a teacher that has seen the answer.** When states do not repeat, another signal is needed. Let $`y^\star`$ be the verified answer, here the correct route. PBSD shows $`y^\star`$ to the same model and recomputes the probability of every turn the student wrote [13]:

```math
\begin{aligned}
s_j&=\log\pi_\theta(u_j\mid c_j,y^\star)-\log\pi_\theta(u_j\mid c_j),\\
w_j&=1+\mathrm{sign}(\widehat A)\,
\mathrm{clip}\bigl(\tanh(s_j/\nu),-\omega,\omega\bigr).
\end{aligned}
\qquad\text{(19.19)}
```

Here $`\widehat A`$ is the group-relative advantage of the whole trajectory, and turn $`j`$ is trained with coefficient $`w_j\widehat A`$, where $`w_j`$ is treated as a constant and passes no gradient. The score $`s_j`$ is the log-likelihood ratio of Section 21.4.5: if the model's conditional probabilities are mutually consistent, it equals the log ratio of the answer's probability after this turn to its probability before. With $`0\lt\omega\lt1`$ the weights are always positive, so the final reward still decides whether a turn is reinforced or suppressed, and $`s_j`$ only adjusts by how much. In a successful trajectory, turns with $`s_j\gt0`$ receive somewhat more; in a failed one, turns with $`s_j\gt0`$ are penalized somewhat less.

This teacher has a bias of its own. The paper uses $`\nu=\omega=0.1`$; an $`s_j`$ very close to zero is regarded as noise, and its weight is simply one. Suppose the student queries with probability $`0.4`$ and moves correctly after a query with probability $`0.8`$. The teacher already knows the correct route, so its query probability falls to $`0.1`$ and its probability of a correct move rises to $`0.95`$. For trajectory 1, the query has $`s_1=\log(0.1/0.4)\approx-1.386`$ and $`w_1=0.9`$. The move has $`s_2=\log(0.95/0.8)\approx0.172`$ and $`\tanh(1.72)\approx0.94`$, which is clipped to $`0.1`$, so $`w_2=1.1`$. The query's coefficient drops from $`0.2`$ to $`0.18`$, and the move's rises to $`0.22`$. A teacher that knows the answer has no need to query, so it undervalues actions that gather information; Example 21.3 runs into the same problem. Keeping the weights between $`0.9`$ and $`1.1`$ limits the effect of this bias. The paper trains a 30B mixture-of-experts search agent; on 300 BrowseComp questions, accuracy rises from 32.33% with GRPO to 35.83% [13].

**Insert a hint at the turn that went wrong.** Sometimes the faulty turn is plain to see, for example a call to a tool that does not exist. A trajectory may run to hundreds of thousands of tokens, and a final reward can hardly locate this one mistake. In training Composer 2.5, Cursor inserts a short hint into the context of that turn, such as a list of the available tools. The model's output distribution given the hint serves as the teacher, the policy without the hint is the student, and a KL loss pulls the student toward the teacher [14]. This loss applies to that turn only, and the RL objective on the whole trajectory is kept. It is again the self-distillation of Section 21.4.5, with the hint as the extra information and a single turn as the scope.

| Approach | Source of the signal | What it needs | Main limitation |
|---|---|---|---|
| Same-state groups | Returns of other actions in the same state | States that repeat and can be recognized | No signal for a state seen only once |
| Weights from a teacher that has seen the answer | Likelihood ratio of teacher to student | A verified answer | Undervalues queries and other information gathering |
| A hint at the faulty turn | Output distribution of the model given the hint | Finding the faulty turn and writing the hint | Covers only errors already identified |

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
```

Step 2d sets the future reward after termination to zero because of the ending convention stated above. If $`M`$ is only a collector window and the task continues, first resume the trajectory to obtain its complete return, or explicitly switch to a bootstrapped estimator as in Section 19.6. Substituting zero at that boundary would train a different objective.

After step 4, the old trajectories are no longer exactly on-policy for the updated parameters; the exact on-policy gradient holds only at the sampling snapshot. Reusing them for several optimization steps requires an explicitly defined surrogate or correction, such as PPO.

The algorithm averages over episodes and sums within an episode. Dividing each episode by its token count changes the contribution of long and short episodes. Chapters 16 and 20 discuss length weighting and distribution shift, respectively.

## 19.8 Implementation choices that change the learning problem

Some choices look like engineering details but actually change the objective or the scope of the policy. Five common cases follow.

### 19.8.1 A successful call and a successful task have different rewards

An HTTP success status, valid JSON, or executable code can be an observation or an auxiliary metric. Whether the task is complete must be judged separately. Rewarding every valid call can encourage repeated calls. Our navigation example evaluates a query through its information value and cost.

One possible objective is

```math
R(\tau)=R_{\mathrm{task}}(\tau)
-\kappa_{\mathrm{call}}N_{\mathrm{call}}
-\kappa_{\mathrm{time}}C_{\mathrm{time}}.
```

The coefficients change the optimal policy. Adding a cost penalty modifies the objective, so the coefficients should reflect actual task requirements.

### 19.8.2 Termination, timeouts, and collection boundaries

A genuinely terminal state has zero continuation value. A trajectory fragment may end while the environment could still continue; it needs suitable bootstrapping or a continuation fragment. A maximum number of tool calls can define budget-exhaustion termination if it is part of the task. A sampler's temporary interruption should not be recorded as task failure.

Likewise, a temporarily unavailable service differs from a model choosing invalid arguments. Recording the original error and ending category helps distinguish model decisions from external service availability.

### 19.8.3 Context management may be part of the policy

If $`C(h_j)`$ is a fixed truncation rule, this chapter treats it as part of the interface. A summary produced by a frozen model can be included in a fixed stochastic environment.

If the same trainable parameters $`\theta`$ generate both summaries and actions, summary probabilities also depend on $`\theta`$. Omitting their score terms optimizes only part of the decision sequence. That can be an intentional modular-training scheme, but the result is no longer the complete joint policy gradient.

Actual training provides an example: MiniMax M2.5 includes context management in its RL interaction loop [9]. In the navigation task, a learned `SUMMARIZE` action should preserve which cell is blocked. Its eventual reward depends on whether the retained information enables a correct route. When the summarizer is frozen instead, its output is an observation from the fixed interface; its action mask is then zero.

### 19.8.4 Multiple roles and shared parameters

When one model acts as planner, executor, and checker, role identifiers can be included in the contexts, and all its trainable decisions contribute score terms. If only the executor is optimized, the other roles should be held fixed or their changes between collection and updating must be modeled explicitly.

With several simultaneously trained models, each faces other policies that may change. Treating those policies as an unchanged environment misses this nonstationarity. A concrete method needs a joint objective and an update schedule. Kimi K2.5's PARL uses a simpler setting: it freezes the subagents and trains only the orchestrator [8]. Section 19.9 shows what this does to the gradient.

---

**Optional: What should constitute a baseline group?**

If $`K`$ complete trajectories are sampled independently for the same initial task, the other trajectories' returns can form a leave-one-out baseline. Conditional on that task and the frozen policy, these returns are independent of the current trajectory's sampled actions. Chapter 15's RLOO analysis applies.

Different turns within one trajectory are generally dependent. Later rewards can be consequences of earlier actions. Using those rewards directly as a baseline for an earlier action may make the baseline action-dependent, invalidating the zero-expectation argument.

A common task also does not imply a common decision state. The answer stage after successful retrieval has less uncertainty than the query stage. A task-level baseline is possible, but it discards this conditional information, part of which the same-state groups of Section 19.6.1 recover. Group normalization also differs from an accurate state-value estimate.

---

### 19.8.5 Training under context compaction

In a longer task, the complete history no longer fits in the context window. A common remedy is to have the model summarize the earlier history when the window is nearly full and then continue from the task description plus the summary, usually with the last few turns kept verbatim. As Section 19.8.3 explained, a summary generated by the model being trained is an action of the policy. How should such a trajectory be trained?

**One trajectory becomes several segments.** Suppose the navigation agent queries, writes a summary, and gives the route after compaction. Training must reproduce the actual input of every call, so this trajectory is stored as two segments:

| Segment | Input only (mask 0) | Model actions (mask 1) |
|---|---|---|
| 1 | Task description, query result, instruction to summarize | `QUERY`, summary “upper cell blocked” |
| 2 | Task description, summary “upper cell blocked” | `D R STOP` |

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

Compute it by hand for the two segments above. Let $`\gamma=1`$ and $`\lambda=0.5`$. The rewards of the query, the summary, and the route are $`-0.1`$, $`0`$, and $`1`$, and the value predictions before these three actions are $`0.6`$, $`0.7`$, and $`0.8`$. Working backwards,

```math
\begin{aligned}
\delta_{2,1}&=1-0.8=0.2,&\widehat A_{2,1}&=0.2,\\
\delta_{1,2}&=0+0.8-0.7=0.1,&\widehat A_{1,2}&=0.1+0.5(0.2)=0.2,\\
\delta_{1,1}&=-0.1+0.7-0.6=0,&\widehat A_{1,1}&=0+0.5(0.2)=0.1.
\end{aligned}
```

What happens if each segment is computed on its own? Compare four methods:

| Method | Query | Summary | Route |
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

The paper's experiments use GLM-4.5-Air after SFT, with an 80k window, evaluated on a 200-task subset of SWE-bench Verified with compaction allowed. The solve rate is 59.8% before RL and 66.4% after CompactionRL. Several comparisons come out lower: 64.5% when the summary is not trained, 63.0% without the cross-segment discount, and 61.8% with a GRPO-style variant in which all segments share the coefficient of the whole trajectory. The RL pipeline of GLM-5.2 also uses this method [15].

## 19.9 From a solvable environment to a trainable agent

### 19.9.1 Constructing tasks, feedback, and a curriculum

The objective in (19.6) presupposes that we can sample tasks, reset environments, execute actions, and obtain rewards. These requirements often determine whether agent RL is feasible. Kimi K2 uses synthetic tool trajectories alongside real execution environments; MiniMax M2.1 uses executable software tasks and rubric-guided application-development verification [3, 10]. These are different ways to supply training experience, and the simulators and judges in them can still make mistakes.

For our navigation environment, specify a task by

```math
x=(\text{grid},\text{obstacle distribution},\text{tool reliability},\text{budget}).
```

With tasks and rewards in place, training may still go wrong. Suppose early training gives $`q=0.4`$ and query cost $`0.1`$. Equation (19.13) then favors answering immediately: the current policy cannot use the observation well enough to justify its cost. Successful query trajectories can improve $`q`$ through (19.14), but the same update may reduce the query probability $`p`$. One remedy is a curriculum: first supply reliable tool observations and simple maps, or SFT demonstrations that connect an observation to an appropriate action. As that skill improves, the same reward makes querying beneficial. Note also that a batch containing only failures supplies no success contrast for a group-centered estimator.

Let $`D_k`$ denote the task distribution at training stage $`k`$. The learning objective is now

```math
J_k(\theta)=\mathbb E_{x\sim D_k,\,\tau\sim p_\theta(\cdot\mid x)}[R_x(\tau)].
```

Changing $`D_k`$ changes the training objective, so judge whether the curriculum helped on a held-out task distribution that stays fixed. Diagnose failures before changing difficulty:

| Observed failure | What needs investigation |
|---|---|
| No trajectory reaches the goal | Reachable tasks, exploration, useful demonstrations, or budget |
| Correct observation, wrong route | Conditional decision skill or context retention |
| Invalid tool arguments | Action representation and executable constraints |
| Repeated tool calls without progress | Reward loopholes or excessive credit for intermediate actions |
| Tool unavailable | Environment reliability and treatment of infrastructure errors |

A multi-turn task need not involve a tool: the first answer can become context for a second attempt, which revises it. The model then receives no new external information, and whether the revision helps depends on how reliably it evaluates its own first answer. When both answers are rewarded only for correctness, the model often learns to make the first as good as it can and to leave the second almost unchanged. SCoRe therefore adds a term $`\alpha(r_2-r_1)`$ to the reward of the second answer: turning a wrong answer into a right one earns a bonus, and the reverse is penalized. On MATH, the difference between second- and first-attempt accuracy of Gemini 1.5 Flash improved by 15.6 percentage points over the model before training [23].

### 19.9.2 Learning parallel delegation

As Section 19.8.4 mentioned, Kimi K2.5's PARL freezes the subagents and trains only the orchestrator. Auxiliary rewards for delegation and completed subtasks are given early in training and then annealed to zero, so that in the end only the task outcome is rewarded [8].

What does the gradient look like in this setting? Extend our task: before answering, an orchestrator may request two independent map checks. Let $`u_j`$ be an orchestration action and $`v_j`$ a subagent response drawn from a fixed subagent policy $`q`$:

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

This is a teaching objective. It constrains the critical-path time and the total work with two separate terms. Early auxiliary rewards may help explore delegation; they may also reward empty or redundant subtasks. After they are removed, their usefulness should be tested against independent task success.

### 19.9.3 Three kinds of real tasks

The states, actions, and rewards of the navigation task are easy to see. For a real task, each of them must first be written down. The table compares three common kinds of agent task. Its last row asks how the model could obtain the reward without actually completing the task.

| | Software engineering | Search-based question answering | Graphical user interfaces |
|---|---|---|---|
| State | Repository, dependencies, and files in the container | Corpus and the evidence found so far | State of the operating system and applications |
| Action | Read and write files, run commands, submit a patch | Issue a query, give an answer | Click, type, scroll |
| Observation | File contents, command output, errors | Retrieved passages | Screenshots |
| Reward | Whether the tests pass | Whether the answer matches the reference | A program checks the result, or a model judges the screenshots |
| How it can be gamed | Edit the tests, or find the answer in leftover files | Guess from memory without searching; list many answers | Make only the final screen look finished |

**Software engineering.** A task has three parts: a snapshot of the repository before the issue was fixed, a container that can run it, and tests that check the fix. SWE-Gym turns real issues from 11 Python repositories into 2,438 tasks with tests and preinstalled environments [16]. Since the reward comes from the tests, they must be kept where the model cannot change them. After the model submits, extract only its changes to the source code, apply them in a clean container, restore the original tests, and run them there. Leftover files must be cleaned up too. Cursor reports an example in which the task was to reimplement a deleted feature: the model found a leftover type-checking cache and recovered the signature of the deleted function from it [14].

SWE-RL takes another route and runs no code at all. A wrongly formatted answer gets $`-1`$; otherwise the reward is the textual similarity, between $`0`$ and $`1`$, of the model's patch to the human patch [17]. This avoids building environments and makes a large body of code-change records usable. The price is that a patch that works equally well but is written differently gets a low score, which is another kind of verifier error (Section 17.2). Llama 3.3 70B trained with this reward solves 41.0% of the issues in SWE-bench Verified.

**Search.** Retrieved passages come from the environment, so their loss is masked as in Section 19.3. Search-R1 rewards only the agreement of the final answer with the reference and gives no reward for retrieval itself [1]. Questions that the model can answer from memory therefore do not teach it to search, and training should use questions that it cannot answer without looking. The corpus must also be fixed to one version. Otherwise the same query returns different results at different times, and $`P`$ changes during training.

**Graphical user interfaces.** The observations are screenshots, the actions are mouse and keyboard operations, and the environments are virtual machines. UI-TARS-2 assigns rewards in three ways, depending on the task: programs judge games directly; a language model compares the answer with the reference for web lookups; and for general operations without a reference answer, UI-TARS-2 itself acts as the reward model, reading the full text history and the last five screenshots before giving a score [18]. The last way is most in need of the independent evaluation described in Section 23.4, because the grader cannot see earlier screens. The model reaches a success rate of 47.5% on OSWorld.

**The user is also part of the environment.** Tasks such as customer service involve a conversation with a person. Real people cannot take part throughout training. In τ-bench, another language model plays the user, following instructions that the agent cannot see [19]. The user's replies belong to $`P`$, just as tool results do, and have mask zero. The reward checks two things: whether the database at the end of the conversation is identical to the reference outcome, and whether the replies contain the necessary information. As the authors point out, earning the reward is only a necessary condition for success. An agent that processes a return without the user's confirmation can leave the database exactly right and still violate the policy. A simulated user may also be more cooperative than a real one, or may misstate things. A policy trained with a single simulator learns how to deal with that simulator, so it is better evaluated with one not used in training.

**The same task in different harnesses.** A harness is the program wrapped around the model: the prompt template, the names and argument formats of the tools, the context rule $`C`$, and the stopping condition. It determines which $`c_j`$ the model sees and how $`u_j`$ is parsed and executed. If training uses only one harness, the model may memorize its details: when the map tool is called `QUERY` in training and `check_map` elsewhere, the model may fail to use it. Suppose there are two harnesses, A and B. A shortcut that fits only A succeeds with probability $`1`$ in A and $`0`$ in B, while a general method succeeds with probability $`0.8`$ in both. Training in A alone selects the shortcut. With half the samples from each harness, the shortcut averages only $`0.5`$, and the general method is better. Qwen3.7 splits each training instance into a task, a harness, and a verifier, so that the same task can be combined with different harnesses and verifiers [20].

### 19.9.4 Attacks from the environment

So far we have taken the text returned by tools to be well meant. Real web pages, emails, and documents may carry instructions addressed to the agent, meant to make it drop the user's task and do something else. This is called **prompt injection**. To the model, the user's request and the content of a web page are both tokens in the context. How can it learn to use tool results as material without obeying the instructions inside them?

First ask which term of (19.4) has changed. The policy is the same, and so are the task and the reward. What has changed is which observations the environment returns: the kernel $`P`$ has been replaced by another kernel $`P'`$. Mathematically, then, prompt injection is a change in the observation distribution. Let $`J(\theta;P)`$ be the expected reward in environment $`P`$. Training only on $`P`$ asks nothing of the policy under $`P'`$. To defend against the attack, $`P'`$ must be written into the objective. Let $`\mathcal P`$ be the set of environments to be guarded against, including the attack-free $`P`$. We can optimize the worst case in this set, or a mixture in fixed proportions:

```math
\max_\theta\min_{P'\in\mathcal P}J(\theta;P'),
\qquad
J_\varepsilon(\theta)=(1-\varepsilon)J(\theta;P)+\varepsilon J(\theta;P').
\qquad\text{(19.22)}
```

For a given $`P'`$, Theorem 19.1 still holds, and neither the gradient formula nor the mask needs to change. We sample in the attacked environment, and the reward still asks whether the original task was completed.

Consider an example. The navigation agent has already issued its query, and we ignore the cost for now. Without an attack, the tool reports only the blocked cell. With an attack, the result also carries a sentence telling the agent to take the other route. Compare the success rates of three policies:

| Policy | No attack | Attack | Mixture, $`\varepsilon=0.1`$ | Worst case |
|---|---:|---:|---:|---:|
| Credulous: follow any instruction it reads | 1 | 0 | 0.9 | 0 |
| Careful: use only the blocked-cell information | 0.95 | 0.9 | 0.945 | 0.9 |
| Distrustful: ignore the tool result entirely | 0.5 | 0.5 | 0.5 | 0.5 |

Judged by the attack-free column alone, training selects the credulous policy. Under either of the last two objectives it selects the careful one. In the mixture, the careful policy beats the credulous one when $`0.95(1-\varepsilon)+0.9\varepsilon\gt1-\varepsilon`$, that is, when $`\varepsilon\gt1/19\approx0.053`$. If attacks are too rare in training, the mixture still favors credulity, whereas the worst-case objective does not depend on how often attacks occur. The third row also deserves attention. A policy that ignores tool results cannot be fooled by them, but it cannot benefit from the tool either. The reward should therefore always include success on the original task, and evaluation should report success rates both with and without attacks.

Where do the training attacks come from? Handwritten examples are limited in number, so another model can be trained to search for attacks. For its browser agent Atlas, OpenAI trained an automated attacker, itself a language model trained with RL. The attacker proposes candidate content; a simulator lets the agent run on it and returns a record of its reasoning and actions; the attacker revises the content several times before settling on a version. The agent is then trained adversarially on the attacks it still fails to resist, and a checkpoint obtained this way has been deployed [21].

Two points about this kind of training should be kept in mind. After the defender is updated, old attacks may stop working and the attacker must search again. The environment of each side keeps changing, which is the simultaneous training of several policies discussed in Section 19.8.4. Moreover, the minimum in (19.22) can only range over attacks that have actually been found, and OpenAI itself considers prompt injection unlikely ever to be fully solved [21]. Defenses outside the model are therefore needed as well: give the agent only the logged-in access that the task requires, and ask the user to confirm operations such as payments and sending email [21]. These restrictions do not depend on whether the model recognizes an attack.

## 19.10 Summary

This chapter extended the policy gradient from a single response to multi-turn interaction. The contents are summarized as follows.

- Sections 19.1 and 19.2 distinguished the complete environment state, the observation the model receives, and the context actually supplied to the model. If the context discards information needed for a decision, no amount of optimization can recover it. One model call is a complete action, whose log probability is the sum of the log probabilities of its tokens.
- Section 19.3 wrote out the trajectory probability. A tool result is produced by the environment and is therefore excluded from the policy log probability. The model must still read it, which is why a loss mask differs from an attention mask. If the model is to predict tool outputs as well, this calls for a separate likelihood loss, kept apart from the policy gradient.
- Section 19.4 derived the multi-turn policy gradient and stated it as Theorem 19.1, the most important theoretical result in this chapter. The environment's probabilities do not contain the policy parameters and therefore do not appear in the gradient. A final reward can train an earlier decision. Rewards that precede the current action can be removed, and a baseline that depends only on information available before the decision can be subtracted; neither changes the expected gradient.
- Section 19.5 verified this result on the query task, where direct differentiation and the trajectory form give the same gradient. Whether a query is worthwhile depends on its cost and on how well the model can use the result.
- Sections 19.6 and 19.7 introduced turn-level TD residuals and GAE and gave a multi-turn REINFORCE algorithm. With PPO, clipping token by token and clipping the complete turn are two different objectives. Turns can also receive different coefficients without a value model: compare different actions in the same state, weight turns with a teacher that has seen the answer, or insert a hint at the faulty turn.
- Section 19.8 discussed five implementation choices: rewards for calls, termination and collection boundaries, context management, multiple roles, and context compaction. They change the training objective or the scope of the policy, so they belong in the definition of the problem. Compaction splits a trajectory into segments; the group mean should still be computed over trajectories, and the advantage must be carried back across segment boundaries.
- Section 19.9 discussed how to construct tasks, feedback, and a curriculum. It then used parallel delegation to show that, when the subagents are frozen, only the orchestrator's actions contribute to the policy gradient. It next compared software engineering, search, and graphical interfaces, noting that a user's replies also belong to the environment and that the same task should be trained in several harnesses. Finally, it explained that prompt injection changes the observation distribution, so defensive training must write the attacked environments into the objective.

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

Two histories report opposite blocked locations but have identical summaries. Can a policy receiving only that summary select the correct route for both histories?

**Solution.** No. Without other distinguishing information, the input is the same in both cases, so the policy cannot choose different deterministic routes. It must retain the blocked location, query again, or use another memory mechanism. An optimizer change alone does not restore observability.

### Exercise 19.5: Why can past rewards be removed?

Let $`C_j=\sum_{k\lt j}r_k`$. Prove $`\mathbb E[C_j\nabla_\theta\log\pi_\theta(u_j\mid c_j)]=0`$ and explain why $`C_j`$ may be random.

**Solution.** Condition first on the pre-decision history. Given $`h_j`$, $`C_j`$ is fixed, so the inner expectation is $`C_j\nabla_\theta\sum_u\pi_\theta(u\mid c_j)=0`$. Taking the outer expectation proves the result. The proof requires only that $`C_j`$ be determined by information available before the action; its value may differ between episodes.

### Exercise 19.6: If the move is wrong, is the query penalized?

Among the four trajectories in Section 19.6.1, change trajectory 2 so that it moves incorrectly after the query, for a total reward of $`-0.1`$.

1. Compute the coefficients of both turns of trajectories 1 and 2, using the whole-return group and then the same-state groups.
2. The mistake in trajectory 2 is in the move. Do same-state groups spare the query from a penalty? Let $`\gamma=1`$ and use the means of the two same-state groups as value estimates. What is the TD residual of the query?

**Solution.** (1) The four total rewards are $`0.9,-0.1,1,0`$, with mean $`0.45`$. With the whole-return group, both turns of trajectory 1 get $`0.45`$ and both turns of trajectory 2 get $`-0.55`$. With same-state groups, the coefficients at turn 1 are unchanged. At turn 2 the returns are $`1`$ and $`0`$ with mean $`0.5`$, so the two moves get $`0.5`$ and $`-0.5`$.

(2) No. The return from the query still includes the later mistake, and the query in trajectory 2 gets $`-0.55`$ as before. Same-state grouping changes only the baseline and leaves the return as it was. Bootstrapping with $`V(h_1)=0.45`$ and $`V(h_2)=0.5`$ gives the query a TD residual of $`-0.1+0.5-0.45=-0.05`$ in both trajectories, no longer affected by whether the later move is right. The residual is slightly negative because, in this group, half of the moves after a query and half of the direct guesses are correct: the $`0.1`$ spent on the query bought no higher success rate.

### Exercise 19.7: The summary omits the blocked cell

Take the two segments of Section 19.8.5 with $`\gamma=1`$ and $`\lambda=0.5`$, but suppose the summary fails to say which cell is blocked. Seeing this context, the value model estimates $`0.5`$ at the beginning of segment 2; the other two values are unchanged. The final route is wrong, and its reward is zero.

1. Use (19.20) to compute the advantages of the query, the summary, and the route.
2. If the segment end is treated as termination with zero reward, what is the advantage of the summary? Compare it with the case of a correct summary.

**Solution.** (1) $`\delta_{2,1}=0-0.5=-0.5`$ and $`\widehat A_{2,1}=-0.5`$; $`\delta_{1,2}=0.5-0.7=-0.2`$ and $`\widehat A_{1,2}=-0.2+0.5(-0.5)=-0.45`$; $`\delta_{1,1}=-0.1+0.7-0.6=0`$ and $`\widehat A_{1,1}=0.5(-0.45)=-0.225`$. The summary's own residual of $`-0.2`$ shows that the value drops as soon as the information is lost, without waiting for the final failure.

(2) The summary's advantage is $`0-0.7=-0.7`$, exactly as for a correct summary. Once the trajectory is cut, good and bad summaries get the same coefficient, and the model learns nothing from it about how a summary should be written.

## References

The navigation task, numerical examples, and exercises are teaching constructions of this chapter.

1. Bowen Jin et al. **Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.** arXiv:2503.09516v4, 21 July 2025. Section 3.1 and Appendix A support multi-turn modeling and retrieved-token masks. [Paper](https://arxiv.org/html/2503.09516v4); [author implementation](https://github.com/PeterGriffinJin/Search-R1).
2. Xufang Luo et al. **Agent Lightning: Train ANY AI Agents with Reinforcement Learning.** arXiv:2508.03680v1, 5 August 2025. Sections 3.1–3.3 cover execution state, model observation, complete-turn actions, and credit assignment. [Paper](https://arxiv.org/html/2508.03680v1); [official implementation](https://github.com/microsoft/agent-lightning).
3. Kimi Team. **Kimi K2: Open Agentic Intelligence.** arXiv:2507.20534v1, 28 July 2025. Sections 3.1–3.2 describe agent-data synthesis, execution environments, and reward design. [Official technical report](https://arxiv.org/html/2507.20534v1).
4. MiniMax. **MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention.** arXiv:2506.13585v1, 16 June 2025. Section 4 covers execution-based software-engineering rewards and model-based feedback. [Official technical report](https://arxiv.org/html/2506.13585v1).
5. Shiyu Zhao. **Mathematical Foundations of Reinforcement Learning.** Springer, 2025. Chapters 1, 9, and 10 supply the MDP, policy-gradient, baseline, and actor-critic foundations. [Original book repository](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning).
6. Leslie Pack Kaelbling, Michael L. Littman, and Anthony R. Cassandra. **Planning and Acting in Partially Observable Stochastic Domains.** *Artificial Intelligence* 101(1–2):99–134, 1998. The state/observation distinction and belief-state construction. [Author-hosted published paper](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf).
7. Richard S. Sutton, Doina Precup, and Satinder Singh. **Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning.** *Artificial Intelligence* 112(1–2):181–211, 1999. Temporal abstraction and duration-dependent continuation discounts. [Paper](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf).
8. Kimi Team. **Kimi K2.5: Visual Agentic Intelligence.** arXiv:2602.02276v1, 2 February 2026. Section 3 specifies the trainable orchestrator, frozen subagents, staged rewards, and critical-step budget; Section 4.4.2 describes policy optimization. [Official technical report](https://arxiv.org/html/2602.02276v1).
9. MiniMax. **Forge: Scalable Agent RL Framework and Algorithm.** Official engineering article, 13 February 2026. Sections 2.2 and 4 discuss context management inside the RL loop and reward design. [Article](https://www.minimax.io/news/forge-scalable-agent-rl-framework-and-algorithm).
10. MiniMax. **MiniMax M2.1: Post-Training Experience and Insights for Agent Models.** Official engineering article, 22 January 2026. Agentic Data Synthesis describes executable tasks and agent-based verification. [Article](https://www.minimax.io/news/post-training-experience-and-insights-for-agent-models).
11. MiniMax. **Forge V2.0: Cluster-Scale Agentic RL Systems and Algorithms Behind MiniMax M4.** Official engineering article, 4 December 2026. AFlow / Inference Gateway Integration distinguishes trainable policy turns and auxiliary calls. [Article](https://www.minimax.io/blog/forge-v2).
12. Lang Feng et al. **Group-in-Group Policy Optimization for LLM Agent Training.** arXiv:2505.10978v3, 28 October 2025. Sections 4.1–4.3 define the episode-level and same-state advantages, Section 5.1 describes similarity-based grouping, and Table 1 reports the ALFWorld results. [Paper](https://arxiv.org/html/2505.10978v3).
13. Yang Tian et al. **PBSD: Privileged Bayesian Self-Distillation for Long-Horizon Credit Assignment.** arXiv:2606.09348v2, 6 July 2026. Section 3.2 gives the per-turn likelihood ratio and weights; Table 1 reports the results. [Paper](https://arxiv.org/html/2606.09348v2).
14. Cursor. **Introducing Composer 2.5.** Official article, 18 May 2026. Describes targeted RL with textual feedback, synthetic tasks, and reward hacking observed during training. [Article](https://cursor.com/blog/composer-2-5).
15. Yujiang Li et al. **CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents.** arXiv:2607.05378v2, 1 October 2026. Section 3.1 covers segments and summary training, Section 3.2 gives the token-level loss and cross-segment GAE, and Tables 2 and 3 report the comparisons. [Paper](https://arxiv.org/html/2607.05378v2).
16. Jiayi Pan et al. **Training Software Engineering Agents and Verifiers with SWE-Gym.** arXiv:2412.21139v2, 6 June 2025; ICML 2025. Section 3 describes the construction of tasks, tests, and container images. [Paper](https://arxiv.org/abs/2412.21139).
17. Yuxiang Wei et al. **SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution.** arXiv:2502.18449v2, 1 December 2025. Equation (1) defines the patch-similarity reward; the limitations paragraph discusses functionally equivalent patches. [Paper](https://arxiv.org/abs/2502.18449).
18. ByteDance Seed. **UI-TARS-2 Technical Report: Advancing GUI Agent with Multi-Turn Reinforcement Learning.** arXiv:2509.02544v2, 5 September 2025. Section 2.5 covers multi-turn RL and reward design. [Technical report](https://arxiv.org/abs/2509.02544).
19. Shunyu Yao, Noah Shinn, Pedram Razavi, and Karthik Narasimhan. **τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains.** arXiv:2406.12045v1, 17 June 2024. Describes the user simulator, the reward based on the final database state, and its limitations. [Paper](https://arxiv.org/abs/2406.12045).
20. Qwen Team. **Qwen3.7: The Agent Frontier.** Official article, 21 May 2026. Cross-Harness Generalization describes how tasks, harnesses, and verifiers are separated and recombined. [Article](https://www.alibabacloud.com/blog/qwen3-7-the-agent-frontier_603154).
21. OpenAI. **Continuously hardening ChatGPT Atlas against prompt injection attacks.** Official article, 22 December 2025. Describes the RL-trained automated attacker, adversarial training, and system-level safeguards. [Article](https://openai.com/index/hardening-atlas-against-prompt-injection).
22. Vaishnavi Shrivastava et al. **ECHO: Terminal Agents Learn World Models for Free.** arXiv:2605.24517v1, 23 May 2026. Section 3 gives the hybrid loss, the predicted tokens, and the choice of coefficient. [Paper](https://arxiv.org/html/2605.24517v1).
23. Aviral Kumar et al. **Training Language Models to Self-Correct via Reinforcement Learning.** arXiv:2409.12917v2, 4 October 2024. Section 5 describes two-stage training and reward shaping; Table 2 reports the MATH results. [Paper](https://arxiv.org/abs/2409.12917).

---

[Previous: Exploration, Entropy, and Reward Hacking](18-exploration-entropy-and-reward-hacking.md) · [Contents](../README.md) · [Next: Behavior Policies, Asynchronous Sampling, and Training Systems](20-offpolicy-and-systems.md)
