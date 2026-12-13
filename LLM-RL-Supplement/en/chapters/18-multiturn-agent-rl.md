# Chapter 18 Reinforcement Learning for Multi-Turn Tool-Using Agents

> This chapter builds on Chapters 11, 13, 15, and 17, together with the original book's policy-gradient and actor-critic foundations. [5] We extend a single response to a sequence of model calls and environment interactions. The main questions are how to define states and actions, how a final reward can train an earlier decision, and how to treat text returned by a tool. By the end of the chapter, the reader should be able to derive a multi-turn policy gradient from the trajectory probability and formulate a tool-use task whose objective can be checked by hand.

## 18.1 Motivating example: Choosing an action before answering

In the preceding chapters, a model received an input $x$, generated a response $y$, and then received a reward. Consider a small change to our four-cell navigation task. The start is still $(0,0)$, the goal is still $(1,1)$, and the two candidate routes are still $y_A=$ `R D STOP` and $y_B=$ `D R STOP`. At the beginning of each episode, however, the environment blocks either $(0,1)$ or $(1,0)$, each with probability $1/2$. The model is initially unaware of the blocked cell.

A model that immediately selects a route can succeed with probability at most $1/2$. Alternatively, it can first call a query tool that reveals the blocked cell, then choose a route using the returned information. The query has a cost. We therefore need to evaluate the information obtained from a call together with its cost.

This example raises three questions:

1. Should the model query the tool?
2. After querying, can it use the result correctly?
3. When the final route succeeds, how should the earlier query decision be updated?

The third question connects tool use to policy gradients. A final reward must influence earlier decisions, while a tool result becomes information available to later decisions. A training procedure must preserve this causal order. Search-R1 includes retrieval calls in RL trajectories, and Agent Lightning organizes model calls into trainable transitions. They provide concrete examples of these modeling choices. [1, 2]

## 18.2 States, observations, histories, and actions

### 18.2.1 What the environment knows and what the model observes

Let $j=1,\ldots,M$ index interaction turns, and reserve $t$ for a token position within one model call. We use the following notation.

| Symbol | Meaning | Navigation example |
|---|---|---|
| $z_j$ | Complete environment state | Current position, blocked cell, remaining budget |
| $o_j$ | Observation currently received | Initial instruction or query result |
| $h_j$ | Visible history before the decision | Input, previous actions, tool results, and observed rewards |
| $c_j=C(h_j)$ | Context actually supplied to the model | Full history or a shortened representation |
| $u_j$ | Complete output of this model call | A query command or a route |
| $r_j$ | Reward after executing this turn's action | Query cost or a score for reaching the goal |

For analysis, $h_j$ includes observed rewards. The model input $c_j$ need not display them. In the basic derivation, the environment, query tool, and context-construction rule $C$ are fixed and independent of the trainable parameters $\theta$. We discuss trainable components later.

The complete environment state can satisfy the Markov property:

$$
P(z_{j+1},o_{j+1},r_j\mid z_{1:j},u_{1:j})
=P(z_{j+1},o_{j+1},r_j\mid z_j,u_j).
\tag{18.1}
$$

The model may not observe $z_j$. Before a query, the blocked cell is part of the environment state but is absent from the model's information. This is a **partially observable Markov decision process**, or POMDP. Agent Lightning explicitly distinguishes execution states from model inputs and treats the entire token sequence from one model call as an action. [2] The underlying distinction between state and observation is developed in the POMDP literature. [6]

The complete history $h_j$ contains the information acquired so far. With a fixed environment model and initial distribution, it determines a conditional distribution over future observations. We can therefore formulate a decision process on histories. A shortened context $c_j$ need not preserve this property.

For example, suppose two histories report different blocked cells. If a context organizer reduces both histories to “a query has been made,” the resulting model inputs are identical although the appropriate routes differ. Additional optimization cannot recover an observation that the input representation has discarded.

<details>
<summary>Further discussion: A belief state summarizes uncertainty</summary>

When an environment model is known, one way to summarize a history is its conditional distribution over hidden states,

$$
b_j(z)=P(z_j=z\mid h_j).
$$

After action $u_j$ and observation $o_{j+1}$, Bayes' rule gives, with rewards included in the observation if needed,

$$
b_{j+1}(z')\propto
\sum_z b_j(z)P(z',o_{j+1}\mid z,u_j).
$$

Normalize the right-hand side to sum to one. This belief is a sufficient information state under the specified model. [6] In our navigation task, the initial belief assigns probability $1/2$ to each blocked cell. A reliable query makes the belief concentrate on the reported cell. A language model need not explicitly store this two-entry vector, but its context must retain the information required to distinguish those cases. This example explains why a history representation and a short arbitrary summary have different mathematical guarantees.

</details>

### 18.2.2 One turn and one token

Write the output of turn $j$ as

$$
u_j=(a_{j,1},\ldots,a_{j,T_j}).
$$

An end-of-turn token belongs to this sequence when it is actually generated. The probability of the complete action is

$$
\pi_\theta(u_j\mid c_j)
=\prod_{t=1}^{T_j}\pi_\theta(a_{j,t}\mid c_j,a_{j,<t}).
\tag{18.2}
$$

Consequently,

$$
\nabla_\theta\log\pi_\theta(u_j\mid c_j)
=\sum_{t=1}^{T_j}\nabla_\theta
\log\pi_\theta(a_{j,t}\mid c_j,a_{j,<t}).
\tag{18.3}
$$

Equation (18.3) connects two time scales. The environment executes an action after a complete model output, while the model constructs that output one token at a time. The tokens of a tool call jointly specify its name and arguments.

This probability decomposition does not itself introduce a separate high-level policy. Additional hierarchical-control machinery is needed only if a method explicitly defines high-level decisions, skill termination rules, or separate subpolicies.

## 18.3 Trajectory probabilities and tool-result masks

Why should a tool result be excluded from the policy log probability? The answer follows from the probability of the actual interaction.

Assume finite limits on the number of turns and on the number of generated tokens per turn. An EOS or end-of-turn token that the model generates is an action. An environment termination flag, or a flag indicating that a collection budget was exhausted, need not be a sampled token. These ending rules define a complete sample space, including truncated outcomes. For compact notation, a terminated episode may be padded to $M$ turns with absorbing transitions and parameter-independent no-op actions of probability one. Such padding contributes no policy gradient.

Let $\tau$ be a trajectory. Denote the initial joint distribution of state and observation by $p_0$, and the environment transition and reward kernel by $P$. Then

$$
p_\theta(\tau\mid x)
=p_0(z_1,o_1\mid x)
\prod_{j=1}^{M}
\pi_\theta(u_j\mid C(h_j))
P(z_{j+1},o_{j+1},r_j\mid z_j,u_j).
\tag{18.4}
$$

We have simply written the conditional probabilities in execution order. The environment can be stochastic, and the tools need not be differentiable.

Take the logarithm and differentiate. Since $p_0$ and $P$ are independent of $\theta$,

$$
\nabla_\theta\log p_\theta(\tau\mid x)
=\sum_{j=1}^{M}\nabla_\theta\log\pi_\theta(u_j\mid c_j).
\tag{18.5}
$$

The probability that the query tool returns “upper cell blocked” belongs to $P$. Adding a term $\log\pi_\theta(\text{tool result})$ would replace an environment probability with a policy probability and would give a different gradient.

When the interaction is stored as one token sequence, define an action-loss mask $m_t$. It is one for tokens sampled by the policy being trained, and zero for external observations, user inputs, and fixed template tokens. The policy objective sums only positions with $m_t=1$. Search-R1's retrieved-token loss mask is an application of this principle. [1]

**A minimal example.** Each row below may represent several tokens; every position must retain its origin.

| Order | Content | Origin | Action-loss mask |
|---|---|---|---:|
| 1 | “Find the blocked cell” | User input | 0 |
| 2 | `QUERY` | Model action | 1 |
| 3 | “Upper cell blocked” | Tool result | 0 |
| 4 | `D R STOP` | Model action | 1 at each of the three command positions |

The policy log probability is

$$
\log\pi_\theta(\texttt{QUERY}\mid c_1)
+\log\pi_\theta(\texttt{D R STOP}\mid c_2).
$$

Expand the second term using (18.2). The context $c_2$ contains the tool result, but the objective contains no policy-probability term for generating that result. The query cost occurs after action 2, and the success reward occurs after action 4. The next section explains how these rewards enter the corresponding returns.

**A loss mask differs from an attention mask.** The model must read the tool result to choose its next action. Excluding a policy-loss term for the result leaves this use of the result intact. Losses on later actions can still update parameters involved in processing the tool-result input.

## 18.4 Deriving the multi-turn policy gradient

### 18.4.1 The trajectory objective

Begin with finite episodes and $\gamma=1$:

$$
J(\theta)=\mathbb E_{x\sim\mathcal D,\,\tau\sim p_\theta(\cdot\mid x)}[R(\tau)],
\qquad R(\tau)=\sum_{j=1}^{M}r_j.
\tag{18.6}
$$

The reward function is fixed. A KL-dependent reward may depend explicitly on the current parameters; Chapters 12 and 13 explain the additional care required in that case.

The log-derivative identity and (18.5) give

$$
\begin{aligned}
\nabla_\theta J
&=\sum_\tau p_\theta(\tau)R(\tau)
\nabla_\theta\log p_\theta(\tau)\\
&=\mathbb E_\tau\left[
\sum_{j=1}^{M}R(\tau)
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right].
\end{aligned}
\tag{18.7}
$$

The expectation also includes $x$. A positive terminal reward supplies a positive coefficient to the log-probability gradient of each action on that trajectory, including an early tool choice. With shared parameters, gradients at different positions or on different samples may interact, so one joint update need not increase every sampled action's probability. The expression also reveals a variance problem: a lucky success or accidental failure supplies the same outcome signal to many decisions.

### 18.4.2 Removing rewards that precede the current action

Define the return from turn $j$ as

$$
G_j=\sum_{k=j}^{M}r_k.
\tag{18.8}
$$

Split the total reward into past rewards and $G_j$. Conditional on $h_j$, the past rewards have already been observed and do not depend on the current sampled action. Therefore,

$$
\begin{aligned}
&\mathbb E_{u_j\mid h_j}\left[
\left(\sum_{k<j}r_k\right)
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right]\\
&\quad=\left(\sum_{k<j}r_k\right)
\nabla_\theta\sum_{u_j}\pi_\theta(u_j\mid c_j)=0.
\end{aligned}
\tag{18.9}
$$

Thus,

$$
\nabla_\theta J=\mathbb E_\tau\left[
\sum_{j=1}^{M}G_j\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right].
\tag{18.10}
$$

This is the multi-turn **reward-to-go** form. A query cost affects the decision to query. Once the query has been made, that past cost need not be included in the random weight used to train the subsequent answer.

We can also subtract a baseline that depends only on information available before the current decision:

$$
\nabla_\theta J=\mathbb E_\tau\left[
\sum_j\bigl(G_j-b(h_j)\bigr)
\sum_t\nabla_\theta\log\pi_\theta(a_{j,t}\mid c_j,a_{j,<t})\right].
\tag{18.11}
$$

For example, $b$ can be a value prediction $V_\phi(h_j)$ held fixed during the policy update. If only $c_j$ is available, $b(c_j)$ still preserves this expectation: it is determined before $u_j$ is sampled. Using $V_\phi(c_j)$ for TD bootstrapping asks for more. The context must contain enough information for the relevant Bellman relationship. A valid action-independent baseline and a sufficient state for value learning are distinct requirements.

<details>
<summary>Further discussion: Discounting and action duration</summary>

If the objective is instead $J=\mathbb E[\sum_j\gamma^{j-1}r_j]$, its gradient is

$$
\nabla_\theta J=\mathbb E\left[
\sum_j\gamma^{j-1}G_j^\gamma
\nabla_\theta\log\pi_\theta(u_j\mid c_j)\right],
\qquad G_j^\gamma=\sum_{k=j}^{M}\gamma^{k-j}r_k.
$$

The outer $\gamma^{j-1}$ belongs to this starting-state discounted objective and cannot silently be omitted.

Discounting once per model call, once per token, and once per unit of elapsed time defines three different objectives. If a macro-action lasts $n_j$ primitive time steps, a semi-Markov formulation discounts the next decision by $\gamma^{n_j}$. Rewards accumulated during that action must use the same time scale. [7] For example, primitive rewards $r_{j,0},\ldots,r_{j,n_j-1}$ contribute $\sum_{\ell=0}^{n_j-1}\gamma^\ell r_{j,\ell}$ before the continuation value is added. Dividing a loss by its token count defines a separate weighting rule and does not implement this temporal discounting automatically.

</details>

## 18.5 A complete worked example: When is a query worthwhile?

Return to navigation with one hidden blocked cell. Represent the model by two trainable probabilities:

- It queries on the first call with probability $p=\sigma(\alpha)$.
- After querying, it uses the tool result correctly with probability $q=\sigma(\xi)$.

Without a query, it selects $y_A$ or $y_B$ with equal probability; this conditional choice is fixed in the example. Let the query cost be $c=0.1$. A successful route earns one, and an unsuccessful route earns zero. The expected net reward after choosing to query is $q-c$. The expected reward from answering immediately is $1/2$.

### 18.5.1 Computing the objective and its derivatives directly

The objective is

$$
J(p,q)=p(q-c)+(1-p)\frac12.
\tag{18.12}
$$

For $p=0.4$ and $q=0.8$,

$$
J=0.4(0.8-0.1)+0.6(0.5)=0.58.
$$

Since $\partial p/\partial\alpha=p(1-p)$,

$$
\frac{\partial J}{\partial\alpha}
=p(1-p)\left(q-c-\frac12\right)
=0.4(0.6)(0.2)=0.048.
\tag{18.13}
$$

Similarly,

$$
\frac{\partial J}{\partial\xi}=p\,q(1-q)
=0.4(0.8)(0.2)=0.064.
\tag{18.14}
$$

The first derivative trains the query decision; the second trains the use of the returned information. Improving $q$ makes querying more valuable, so these abilities should be learned jointly. If $q<0.6$, querying currently has lower net value than answering immediately, and the derivative with respect to $\alpha$ becomes negative.

### 18.5.2 Obtaining the same answer from trajectory gradients

After aggregating over the blocked location and the outcome of a direct guess, there are four trajectory classes.

| Trajectory class | Probability | Query cost | Terminal reward | Total reward |
|---|---:|---:|---:|---:|
| Query, then answer correctly | $pq=0.32$ | $-0.1$ | 1 | 0.9 |
| Query, then answer incorrectly | $p(1-q)=0.08$ | $-0.1$ | 0 | $-0.1$ |
| Answer immediately and correctly | $(1-p)/2=0.30$ | 0 | 1 | 1 |
| Answer immediately and incorrectly | $(1-p)/2=0.30$ | 0 | 0 | 0 |

For $\alpha$, the derivative of the log probability of querying is $1-p=0.6$; for answering immediately it is $-p=-0.4$. Equation (18.7) gives

$$
\begin{aligned}
\frac{\partial J}{\partial\alpha}
&=0.32(0.9)(0.6)+0.08(-0.1)(0.6)+0.30(1)(-0.4)\\
&=0.1728-0.0048-0.12=0.048.
\end{aligned}
$$

This agrees with direct differentiation.

For $\xi$, a correct post-query answer has score $1-q=0.2$, and an incorrect one has score $-q=-0.8$. The second turn's return contains only the terminal reward, so

$$
\frac{\partial J}{\partial\xi}
=0.32(1)(0.2)+0.08(0)(-0.8)=0.064.
$$

Using the total reward gives the same expectation:

$$
0.32(0.9)(0.2)+0.08(-0.1)(-0.8)=0.064.
$$

The equality follows from (18.9). The query cost is already fixed before the second-turn action, and its expected score contribution is zero. Including it can nevertheless change the variance of a finite-sample estimate.

### 18.5.3 How a value function distinguishes the stages

Before the first decision, $V(h_1)=0.58$. The query action has value $Q(h_1,\text{query})=0.7$, while answering immediately has value $Q(h_1,\text{direct})=0.5$. Their advantages are

$$
A(h_1,\text{query})=0.12,\qquad
A(h_1,\text{direct})=-0.08.
$$

After the result has arrived, $V(h_2)=0.8$. The correct and incorrect answer actions have advantages $0.2$ and $-0.8$. The two stages need different baselines because both the remaining uncertainty and the available future reward have changed.

Attaching one total score to every generated token still permits a trajectory REINFORCE estimator. It forgoes the opportunity to use this conditional information for variance reduction.

## 18.6 From trajectory returns to turn-level advantages

The simplest implementation of (18.11) assigns one turn-level advantage to all output tokens in that turn. This correctly expresses the score-function gradient of the complete turn action. We can introduce a value function and use turn-level TD or GAE to obtain more structured estimates.

Let $d_j=1$ when turn $j$ truly terminates the episode. The following recurrences discount once per turn. For a primitive-time objective, use the duration-dependent discount $\gamma^{n_j}$ and the discounted rewards accumulated within the turn, as explained in Section 18.4. The turn-level TD residual is

$$
\delta_j=r_j+\gamma(1-d_j)V_\phi(h_{j+1})-V_\phi(h_j).
\tag{18.15}
$$

GAE is computed backwards:

$$
\widehat A_j=\delta_j+\gamma\lambda(1-d_j)\widehat A_{j+1}.
\tag{18.16}
$$

The parameter $\lambda$ controls the use of longer returns relative to shorter bootstrapped estimates. Accurate value predictions on a sufficient history representation can reduce variance. Value error and information loss introduce corresponding estimation errors; the conditions discussed in Chapter 13 still apply.

When these advantages are passed to PPO, the action granularity must be specified. The complete-turn ratio is

$$
\rho_j^{\mathrm{turn}}
=\frac{\pi_\theta(u_j\mid c_j)}{\pi_{\mathrm{old}}(u_j\mid c_j)}
=\prod_t\rho_{j,t}.
\tag{18.17}
$$

Clipping each $\rho_{j,t}$ separately and clipping (18.17) give different surrogate objectives. A shared turn-level advantage does not make the objectives equal. Token-level clipping is often convenient for long outputs. The complete-turn ratio corresponds to the macro-action probability but contains a potentially variable long product. The selected granularity is part of the algorithm definition.

## 18.7 Algorithm: A multi-turn REINFORCE baseline

We first give an algorithm whose gradient is straightforward to check. It uses fresh on-policy samples, finite episodes, and fixed rewards. PPO clipping, KL regularization, and asynchronous sampling can be added after this baseline is understood.

~~~text
Algorithm 18.1: Multi-turn REINFORCE with turn-level reward-to-go

Input: policy πθ; optional baseline bφ; task distribution D; maximum turns M.
Goal: maximize expected task reward minus the specified tool costs.

1. Freeze a sampling snapshot πold ← πθ.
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

After step 4, the old trajectories are no longer exactly on-policy for the current parameters. Reusing them for several optimization steps requires an explicitly defined surrogate or correction, such as PPO. The exact on-policy-gradient claim applies at the sampling snapshot.

The algorithm averages over episodes and sums within an episode. Dividing each episode by its token count changes the contribution of long and short episodes. Chapters 16 and 19 discuss length weighting and distribution shift, respectively.

## 18.8 Implementation choices that change the learning problem

### 18.8.1 A successful call and a successful task have different rewards

An HTTP success status, valid JSON, or executable code can be an observation or an auxiliary metric. None of these alone guarantees task completion. Rewarding every valid call can encourage repeated calls. Our navigation example evaluates a query through its information value and cost.

One possible objective is

$$
R(\tau)=R_{\mathrm{task}}(\tau)
-\kappa_{\mathrm{call}}N_{\mathrm{call}}
-\kappa_{\mathrm{time}}C_{\mathrm{time}}.
$$

The coefficients change the optimal policy. They should reflect actual task requirements. Adding a cost penalty is a substantive objective choice.

### 18.8.2 Termination, timeouts, and collection boundaries

A genuinely terminal state has zero continuation value. A trajectory fragment may end while the environment could still continue; it needs suitable bootstrapping or a continuation fragment. A maximum number of tool calls can define budget-exhaustion termination if it is part of the task. A sampler's temporary interruption need not mean task failure.

Likewise, a temporarily unavailable service differs from a model choosing invalid arguments. Recording the original error and ending category helps distinguish model decisions from external service availability.

### 18.8.3 Context management may be part of the policy

If $C(h_j)$ is a fixed truncation rule, this chapter treats it as part of the interface. A summary produced by a frozen model can be included in a fixed stochastic environment.

If the same trainable parameters $\theta$ generate both summaries and actions, summary probabilities also depend on $\theta$. Omitting their score terms optimizes only part of the decision sequence. That can be an intentional modular-training scheme, but it is not the complete joint policy gradient.

### 18.8.4 Multiple roles and shared parameters

When one model acts as planner, executor, and checker, role identifiers can be included in the contexts, and all its trainable decisions contribute score terms. If only the executor is optimized, the other roles should be held fixed or their changes between collection and updating must be modeled explicitly.

With several simultaneously trained models, each faces other policies that may change. Treating those policies as an unchanged environment misses this nonstationarity. Agent Lightning distinguishes selecting calls for training from jointly optimizing multiple models; a concrete method still needs a joint objective and an update schedule. [2]

<details>
<summary>Further discussion: What should constitute a baseline group?</summary>

If $K$ complete trajectories are sampled independently for the same initial task, the other trajectories' returns can form a leave-one-out baseline. Conditional on that task and the frozen policy, these returns are independent of the current trajectory's sampled actions. Chapter 15's RLOO analysis applies.

Different turns within one trajectory are generally dependent. Later rewards can be consequences of earlier actions. Using those rewards directly as a baseline for an earlier action may make the baseline action-dependent, invalidating the zero-expectation argument.

A common task name also does not imply a common decision state. The answer stage after successful retrieval has less uncertainty than the query stage. A task-level baseline is possible, but it discards conditional information. Group normalization should not be interpreted automatically as an exact state-value estimate.

</details>

## 18.9 Reading recent agent-training methods

The probability decomposition provides a useful order for reading a method: identify actions and observations, then rewards, advantages, probability ratios, and masks, and finally the training system. This locates a change in the task definition, estimator, or optimization step.

| Method | Connection to this chapter | Reading location |
|---|---|---|
| Search-R1 | Multi-turn retrieval trajectories, outcome rewards, retrieved-text loss masks | Section 3 and Appendix A of [1] |
| Agent Lightning / LightningRL | Model-call transitions and a credit-assignment interface | Sections 3.1–3.3 of [2] |
| Search Agent Policy Optimization | Conditional token-level KL constraints for drift in search-agent training | Optional extension, [3] |
| Single-Rollout Autoregressive Policy Optimization | Shared autoregressive action/value generation, turn-level GAE, auxiliary value learning | Optional extension, [4] |

The last two methods share the abbreviation SAPO. They are separate works and also differ from Chapter 16's Soft Adaptive Policy Optimization. The table explains their relationship to foundational questions. Their reported gains do not establish a universal ranking across tasks or models.

## 18.10 Questions and answers

**Can a final success reward train an early tool call?**

Yes. Equation (18.7) includes the log-probability gradient of every model call. The main difficulties are return variance, discovering successful trajectories, and long-horizon credit assignment.

**Should tool-result text participate in backpropagation?**

There is no action-generation loss for an external tool result. Later actions nevertheless read that text, and their losses train the model's processing of it.

**Does concatenating the history into a long string produce a correct MDP?**

A complete history can retain all available decision information. Truncation, summarization, and state resets require separate examination. The fact that the representation is a string supplies no Markov guarantee.

**Does every model call need a separate value model?**

No. A shared value model can condition on history, role, and stage. The relevant question is whether its input supports prediction of future return.

## 18.11 Exercises and solutions

**Exercise 18.1: The query-cost threshold.** In Section 18.5, let $q=0.75$. For which query costs does increasing the query probability improve the objective?

**Solution.** Querying has value $0.75-c$, compared with $0.5$ for answering immediately. Increasing the query probability helps when $c<0.25$; the values agree at $c=0.25$. The threshold depends on the current ability $q$ to use the result.

**Exercise 18.2: Recompute the gradients.** Let $p=0.5$, $q=0.9$, and $c=0.2$. Compute $J$, $\partial J/\partial\alpha$, and $\partial J/\partial\xi$.

**Solution.** $J=0.5(0.9-0.2)+0.5(0.5)=0.6$, $\partial J/\partial\alpha=0.5(0.5)(0.9-0.2-0.5)=0.05$, and $\partial J/\partial\xi=0.5(0.9)(0.1)=0.045$.

**Exercise 18.3: An incorrect loss mask.** A query returns 20 tokens, and the model's final answer contains three tokens. If the returned text is included in the policy log probability, is the error caused by length weighting or by the probability decomposition?

**Solution.** The primary error is replacing an environment-probability term with a policy-probability term. The objective is already wrong without length normalization. Length weighting can further amplify the tool result's contribution.

**Exercise 18.4: Information lost in a summary.** Two histories report opposite blocked locations but have identical summaries. Can a policy receiving only that summary select the correct route for both histories?

**Solution.** Without other distinguishing information, the conditional input is the same in both cases. The policy cannot choose different deterministic routes. It must retain the blocked location, query again, or use another memory mechanism. An optimizer change alone does not restore observability.

**Exercise 18.5: Why can past rewards be removed?** Let $C_j=\sum_{k<j}r_k$. Prove $\mathbb E[C_j\nabla_\theta\log\pi_\theta(u_j\mid c_j)]=0$ and explain why $C_j$ may be random.

**Solution.** Condition first on the pre-decision history. Given $h_j$, $C_j$ is fixed, so the inner expectation is $C_j\nabla_\theta\sum_u\pi_\theta(u\mid c_j)=0$. Taking the outer expectation proves the result. The proof requires pre-action measurability, not the same numerical cost in every episode.

## References

The navigation task, numerical examples, expanded derivations, and exercises are original teaching constructions. The cited systems illustrate applications. Sources and specified versions were checked on 2026-12-13.

1. Bowen Jin et al. **Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning.** arXiv:2503.09516v4, 21 July 2025. Section 3.1 and Appendix A support multi-turn modeling and retrieved-token masks. [Paper](https://arxiv.org/html/2503.09516v4); [author implementation](https://github.com/PeterGriffinJin/Search-R1).
2. Xufang Luo et al. **Agent Lightning: Train ANY AI Agents with Reinforcement Learning.** arXiv:2508.03680v1, 5 August 2025. Sections 3.1–3.3 cover execution state, model observation, complete-turn actions, and credit assignment. [Paper](https://arxiv.org/html/2508.03680v1); [official implementation](https://github.com/microsoft/agent-lightning).
3. Jian Li et al. **Improving Search Agent with One Line of Code.** arXiv:2603.10069v1, 10 March 2026. The named SAPO method introduces a conditional token-level KL constraint. [Paper](https://arxiv.org/abs/2603.10069v1).
4. Dayang Liang et al. **SAPO: Single-Rollout Autoregressive Policy Optimization for Agentic Reinforcement Learning.** arXiv:2608.19842v4, 26 October 2026. Shared action/value modeling, turn-level GAE, and an auxiliary on-policy SARSA objective. [Paper](https://arxiv.org/abs/2608.19842v4).
5. Shiyu Zhao. **Mathematical Foundations of Reinforcement Learning.** Springer, 2025. Chapters 1, 9, and 10 supply the MDP, policy-gradient, baseline, and actor-critic foundations. [Original book repository](https://github.com/MathFoundationRL/Book-Mathematical-Foundation-of-Reinforcement-Learning).
6. Leslie Pack Kaelbling, Michael L. Littman, and Anthony R. Cassandra. **Planning and Acting in Partially Observable Stochastic Domains.** *Artificial Intelligence* 101(1–2):99–134, 1998. The state/observation distinction and belief-state construction. [Author-hosted published paper](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf).
7. Richard S. Sutton, Doina Precup, and Satinder Singh. **Between MDPs and Semi-MDPs: A Framework for Temporal Abstraction in Reinforcement Learning.** *Artificial Intelligence* 112(1–2):181–211, 1999. Temporal abstraction and duration-dependent continuation discounts. [Paper](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf).

---

[Previous: Verifiable Rewards, Process Feedback, and Exploration](17-verifiable-rewards-and-exploration.md) · [Contents](../README.md) · [Next: Behavior Policies, Asynchronous Sampling, and Training Systems](19-offpolicy-and-systems.md)
