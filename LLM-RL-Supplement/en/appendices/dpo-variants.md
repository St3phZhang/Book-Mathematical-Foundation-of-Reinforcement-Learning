# Appendix F: Optional — Other Preference Objectives

DPO in Chapter 14 rests on several premises: preferences follow the Bradley–Terry model, the data are pairs of responses to the same input, and the score is the log ratio of the complete response relative to a reference policy. Each of these can be replaced. This appendix looks at several replacements. We first derive IPO, which changes the preference target, and then compare KTO, ORPO, and SimPO, which change the feedback type or the response score. Finally, we consider preferences that form a cycle, for which we look for the equilibrium of a game. The notation $`u_\theta`$ and $`h_\theta`$ follows (14.4) in Chapter 14.

## F.1 IPO: A finite target margin

DPO's logistic likelihood has a particular property: when the preference direction of a pair is deterministic, a larger margin always gives a smaller loss, so training keeps favoring larger margins. Can the target margin be finite? Identity Preference Optimization (IPO) starts elsewhere. Instead of fitting scalar reward differences, it optimizes a response's average probability of winning against responses from a behavior distribution $`\mu`$ [1].

For a fixed input, define

```math
g(y)=\mathbb E_{y'\sim\mu}[P(y\succ y'\mid x)].
\qquad\text{(F.1)}
```

This is an average of probabilities, so it always lies between 0 and 1. Optimize the bounded preference score with reference regularization:

```math
\max_\pi\left\{\mathbb E_{y\sim\pi}g(y)
-\tau_{\mathrm{IPO}}D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\right\},
\qquad \tau_{\mathrm{IPO}}>0.
\qquad\text{(F.2)}
```

The problem has the same form as in Chapter 12, with $`g`$ as the reward. The closed-form solution there gives the optimal log-ratio difference

```math
\log\frac{\pi^*(y)/\pi_{\mathrm{ref}}(y)}
{\pi^*(y')/\pi_{\mathrm{ref}}(y')}
=\frac{g(y)-g(y')}{\tau_{\mathrm{IPO}}}.
\qquad\text{(F.3)}
```

Because $`g`$ is bounded, so is the right-hand side, and the target margin is finite.

What remains is that $`g`$ is not observed directly; we only see who won each comparison. For independently sampled candidates from the same $`\mu`$ and complementary preferences under pair reversal, the population fitting problem yields

```math
L_{\mathrm{IPO}}(\theta)
=\mathbb E\left(h_\theta(x,y_w,y_l)-\frac{1}{2\tau_{\mathrm{IPO}}}\right)^2.
\qquad\text{(F.4)}
```

Where does the factor $`1/2`$ come from? Write $`\tau=\tau_{\mathrm{IPO}}`$ and treat an observed comparison and its reverse together: their labels are 1 and 0, while their log-ratio differences are $`h`$ and $`-h`$. Thus $`\tfrac12[(h-1/\tau)^2+(-h)^2]=(h-1/(2\tau))^2+1/(4\tau^2)`$. The last term is constant and does not affect the optimum.

We must also explain why win labels can replace differences of $`g`$ and still fit (F.3). Let $`f(y)=u_\theta(x,y)`$, so $`h(y,y')=f(y)-f(y')`$, and let $`I`$ indicate that $`y`$ wins. For $`y,y'\overset{\mathrm{iid}}\sim\mu`$ and complementary comparison probabilities,

```math
\mathbb E[hI]
=2\,\mathrm{Cov}_\mu(f,g)
=\mathbb E[h(g(y)-g(y'))].
```

Write the two squared losses with targets $`I/\tau_{\mathrm{IPO}}`$ and $`(g(y)-g(y'))/\tau_{\mathrm{IPO}}`$ and expand them. By the identity above, their parameter-dependent cross-terms agree and the remaining difference is constant in the policy, so they have the same optimum. This holds after averaging over candidate pairs; for an individual pair the two targets are generally different.

Recovering the entire ideal policy additionally requires matched support of $`\mu`$ and $`\pi_{\mathrm{ref}}`$, a model that can represent the target, and adequate optimization. If pairs were filtered beforehand, independent sampling may fail and the population argument has to be rechecked [1].

Finally, a numerical case. Take two responses, a uniform reference, $`\tau_{\mathrm{IPO}}=0.5`$, and a deterministic preference direction. DPO keeps enlarging the margin, whereas (F.4) is minimized at a margin of 1, where the preferred response probability is $`\sigma(1)\approx0.7311`$. Only the margin of this pair is controlled. If there were other responses outside the comparison, their probabilities would still not be directly constrained, as in Section 14.3.1.

## F.2 KTO, ORPO, SimPO, and length normalization

Each of these methods changes one or more premises of DPO. KTO does not require pairs of responses to the same input; an approval or disapproval label on a single response is enough. ORPO drops the reference policy and merges supervised learning with a comparison of response scores into one objective. SimPO also drops the reference policy, compares average token log probabilities, and asks for a target margin between them [2–4].

| Method | Question it changes | Main limitation to inspect |
|---|---|---|
| KTO | Can an individual response be approved or disapproved without a same-input pair? | Class imbalance, saturation and reference-point estimation |
| ORPO | Can supervised learning be combined with a comparison based on normalized response scores? | Meaning of the score and the supervised-token mask |
| SimPO | Can normalized log probabilities be compared with a target margin, without a reference policy? | Length weighting, score scale and remaining length effects |

Now consider their scores and losses. KTO uses a bounded sigmoid utility rather than DPO's log likelihood, so gradients saturate on extreme samples, and the reference-point estimate and class balance also matter. ORPO fits the preferred response while comparing the odds of two normalized scores. SimPO compares average token log probabilities directly. The original papers give the exact losses [2–4].

Both ORPO and SimPO use length normalization. What does it change? Define $`\overline\ell(y)=T^{-1}\log\pi_\theta(y\mid x)`$. Its exponential is the geometric mean of the token probabilities. Summed over all responses it generally does not equal 1, so it is not a probability distribution over responses.

As an example, let a three-token response have total log probability $`-3`$ and a two-token response have $`-2.4`$. The total probability ranks the shorter response higher; the averages $`-1`$ and $`-1.2`$ rank the longer one higher. The order is reversed. Changing the response score changes the objective, and the derivation in Section 14.2, which starts from complete-response probabilities, does not carry over directly.

## F.3 When preferences form a cycle: Finding the equilibrium of a game

The previous two sections changed the target, the feedback type, or the response score, but each method still ranks the responses and moves the policy toward the higher ones. Section 12.2 showed that if A beats B, B beats C, and C beats A, no scalar score can represent the preferences. What should we optimize then?

### F.3.1 A cycle of three responses

Three annotators compare three responses that are all correct. Response $`y_1`$ gives only `3+4 =7 EOS`, $`y_2`$ adds one sentence of reasoning, and $`y_3`$ explains every step. The first annotator likes short answers and ranks $`y_1\succ y_2\succ y_3`$. The second wants a reason but finds the full explanation too long, and ranks $`y_2\succ y_3\succ y_1`$. The third wants either the full explanation or nothing but the expression and the answer, and ranks $`y_3\succ y_1\succ y_2`$. Each ranking is consistent. If one annotator is chosen at random for each comparison, however, the result is a cycle:

```math
P(y_1\succ y_2)=P(y_2\succ y_3)=P(y_3\succ y_1)=\frac23.
```

What happens if we fit a Bradley–Terry model? If the three pairs are compared equally often, the win rates of every response add up to $`2/3+1/3=1`$, which equals the total $`1/2+1/2`$ under equal scores. The maximum-likelihood solution therefore gives all three responses the same score, and the cycle disappears from view. If $`y_1`$ and $`y_2`$ are compared twice as often as the other pairs, the fitted score of $`y_1`$ becomes the highest: it exceeds that of $`y_3`$ by 0.134 and that of $`y_2`$ by 0.268. Optimizing this score favors $`y_1`$, although $`y_1`$ loses to $`y_3`$ with probability $`2/3`$. Which response scores highest depends on which pair was compared most often, and this is clearly not what we want.

### F.3.2 A different question: Finding a policy that does not lose

Since the responses cannot be ranked, we stop scoring them and compare two policies directly. Let $`\pi`$ and $`\pi'`$ generate one response each. The probability that $`\pi`$ wins is

```math
P(\pi\succ\pi')=\sum_{y,y'}\pi(y)\pi'(y')P(y\succ y'),\qquad
P(y\succ y)=\frac12.
```

Comparison probabilities are complementary, so $`P(\pi\succ\pi')+P(\pi'\succ\pi)=1`$ always holds. We look for a policy that does as well as possible against its worst opponent:

```math
\pi^*\in\arg\max_\pi\min_{\pi'}P(\pi\succ\pi').
\qquad\text{(F.5)}
```

This is a game between two policies, in which whatever one side gains the other side loses. A solution of (F.5) is called a Nash equilibrium policy. Munos et al. use it in place of reward maximization as the objective for learning from human feedback [5].

In the example above, the equilibrium can be computed by hand. Write $`\pi=(\pi_1,\pi_2,\pi_3)`$. If a single response is played against $`\pi`$, the win rate of $`y_1`$ is $`\pi_1/2+2\pi_2/3+\pi_3/3`$. Substituting $`\pi_1=1-\pi_2-\pi_3`$ and doing the same for the other two responses gives

```math
\begin{aligned}
P(y_1\succ\pi)&=\frac12+\frac{\pi_2-\pi_3}{6},\\
P(y_2\succ\pi)&=\frac12+\frac{\pi_3-\pi_1}{6},\\
P(y_3\succ\pi)&=\frac12+\frac{\pi_1-\pi_2}{6}.
\end{aligned}
```

The probability $`P(\pi'\succ\pi)`$ is the average of these three win rates weighted by $`\pi'`$, so the best an opponent can do is to play only the response with the highest win rate. Hence

```math
\min_{\pi'}P(\pi\succ\pi')
=\frac12-\frac16\max\lbrace\pi_2-\pi_3,\ \pi_3-\pi_1,\ \pi_1-\pi_2\rbrace.
```

The three differences add up to zero, so the largest of them is never negative. It equals zero only when all three are zero, that is, when $`\pi=(1/3,1/3,1/3)`$. The equilibrium is therefore the uniform distribution, whose win rate against every opponent is $`1/2`$. By comparison, a policy that always gives $`y_1`$ has a win rate of only $`1/3`$ against $`y_3`$.

Is the win rate at equilibrium always $`1/2`$? For a finite response set, it is. A policy wins against itself with probability exactly $`1/2`$, so the maximum in (F.5) is at most $`1/2`$. By the minimax theorem, the win rates that the two sides can guarantee add up to 1, and the two sides are in the same position, so the value is exactly $`1/2`$. If some response has a win rate of at least $`1/2`$ against every other response, always giving that response is an equilibrium. So when there is no cycle, the new objective still selects the response that beats all the others.

### F.3.3 Adding KL regularization

An actual policy should not move too far from the reference policy. As in Chapter 12, we let each side pay for its deviation from the reference:

```math
P_\beta(\pi\succ\pi')=P(\pi\succ\pi')
-\beta D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})
+\beta D_{\mathrm{KL}}(\pi'\|\pi_{\mathrm{ref}}),
\qquad\beta>0.
\qquad\text{(F.6)}
```

If we exchange the two sides and add, all the KL terms cancel, so $`P_\beta(\pi\succ\pi')+P_\beta(\pi'\succ\pi)=1`$ still holds. For a fixed opponent $`\pi'`$, maximizing over $`\pi`$ is the same problem as (F.2), with $`\mu`$ replaced by $`\pi'`$ and $`\tau_{\mathrm{IPO}}`$ replaced by $`\beta`$. By Theorem 12.1, the best response to the opponent starts from $`\pi_{\mathrm{ref}}`$ and reweights it by $`\exp(g_{\pi'}(y)/\beta)`$. At equilibrium, each side is the best response to the other, so

```math
\pi^*(y)=\frac{\pi_{\mathrm{ref}}(y)\exp\bigl(g_{\pi^*}(y)/\beta\bigr)}
{\sum_{z}\pi_{\mathrm{ref}}(z)\exp\bigl(g_{\pi^*}(z)/\beta\bigr)},
\qquad
g_{\pi}(y)=\sum_{y'}\pi(y')P(y\succ y').
\qquad\text{(F.7)}
```

Here $`g_\pi(y)`$ is the win rate of response $`y`$ against policy $`\pi`$. The only difference from IPO is the opponent: IPO uses a fixed $`\mu`$, while here the opponent is the policy itself. Because $`\pi^*`$ also appears on the right-hand side, (F.7) is a fixed-point equation and has no closed-form solution in general.

**Theorem F.1 (Equilibrium of the regularized preference game).** Suppose that the response set is finite, $`\pi_{\mathrm{ref}}`$ is strictly positive, $`\beta>0`$, and the comparison probabilities are complementary. Then (F.7) has a unique solution $`\pi^*`$, and for every policy $`\pi'`$,

```math
P_\beta(\pi^*\succ\pi')=\frac12+\beta D_{\mathrm{KL}}(\pi'\|\pi^*).
\qquad\text{(F.8)}
```

Therefore, the regularized win rate of $`\pi^*`$ is at least $`1/2`$ against every opponent, and $`\pi^*`$ is the equilibrium of the regularized game.

---

**Optional: Proof of Theorem F.1**

The right-hand side of (F.7) maps the probability simplex continuously into itself, so at least one solution exists by Brouwer's fixed-point theorem. Take a solution $`\pi^*`$ and fix it as the opponent. It is the best response to itself. By the identity in the proof of Theorem 12.1, any policy $`\pi'`$ falls short of the best response by exactly one KL divergence:

```math
P_\beta(\pi'\succ\pi^*)=P_\beta(\pi^*\succ\pi^*)
-\beta D_{\mathrm{KL}}(\pi'\|\pi^*)
=\frac12-\beta D_{\mathrm{KL}}(\pi'\|\pi^*).
```

Using $`P_\beta(\pi^*\succ\pi')=1-P_\beta(\pi'\succ\pi^*)`$, we obtain (F.8). If (F.7) has two solutions $`p`$ and $`q`$, applying (F.8) to each and adding gives

```math
1=P_\beta(p\succ q)+P_\beta(q\succ p)
=1+\beta D_{\mathrm{KL}}(q\|p)+\beta D_{\mathrm{KL}}(p\|q).
```

The two KL divergences are nonnegative and add up to zero, so $`p=q`$.

---

Return to the example with three responses. If the reference is uniform, substitute $`\pi^*=(1/3,1/3,1/3)`$: every response has a win rate of $`1/2`$, so (F.7) holds for every $`\beta`$ and the equilibrium remains uniform. If $`\pi_{\mathrm{ref}}=(0.5,0.25,0.25)`$, solving (F.7) numerically gives

| $`\beta`$ | $`\pi^*(y_1)`$ | $`\pi^*(y_2)`$ | $`\pi^*(y_3)`$ |
|---:|---:|---:|---:|
| 1 | 0.498 | 0.240 | 0.261 |
| 0.2 | 0.469 | 0.221 | 0.310 |
| 0.05 | 0.367 | 0.263 | 0.369 |
| 0.01 | 0.335 | 0.319 | 0.346 |

With $`\beta=1`$ the equilibrium stays close to the reference, but $`y_3`$ is already above $`y_2`$: the reference favors $`y_1`$, and $`y_3`$ is the response that beats $`y_1`$. As $`\beta`$ decreases, the reference has less influence and the equilibrium approaches the uniform distribution. With Bradley–Terry rewards that give the three responses equal scores, the optimal policy would stay at the reference for every $`\beta`$.

How do we find the equilibrium? The most direct idea is to respond repeatedly: treat the current policy as the opponent, compute the best response to it, and use that response as the next opponent. For small $`\beta`$ this does not converge. With $`\beta=0.05`$ and starting from $`\pi_{\mathrm{ref}}`$, the most probable response is first $`y_3`$, then $`y_2`$, then $`y_1`$, and then $`y_3`$ again. The iteration keeps circling, and after a few steps one response holds about nine tenths of the probability each time. The policy has to change slowly and to be pulled back toward the reference as it moves. In each step, the Nash-MD method of Munos et al. first forms a geometric mixture of the current policy and the reference, and then takes a small step toward the responses with higher win rates [5]:

```math
\bar\pi_t(y)\propto\pi_t(y)^{1-\eta_t\beta}\,\pi_{\mathrm{ref}}(y)^{\eta_t\beta},
\qquad
\pi_{t+1}(y)\propto\bar\pi_t(y)\exp\bigl(\eta_t g_{\bar\pi_t}(y)\bigr).
\qquad\text{(F.9)}
```

With $`\eta_t=2/(\beta(t+2))`$ for $`t=0,1,\ldots`$, they prove that $`D_{\mathrm{KL}}(\pi^*\|\pi_t)`$ decreases to zero at the rate $`1/t`$ [5]. In the example with $`\beta=0.05`$, one thousand steps give $`(0.367,0.263,0.370)`$, which differs from the equilibrium in the table by at most 0.001.

For a language model, the responses cannot be enumerated. Instead, the current policy and the mixture policy each write a response, a pairwise preference model gives the win rate, and the win rate minus $`1/2`$, less the KL penalty, serves as the reward in a policy gradient. Munos et al. compared such methods on the TL;DR summarization task with T5X-L policies, using PaLM 2 Large as the judge. The opponent was a geometric mixture of the current policy and the reference policy. When the exponent of the reference was between 0.125 and 0.375, the results were better than playing directly against oneself and better than always playing against the reference [5].

The paired comparisons within a group in Section 15.5.4 belong to the same game. With the win rate within the group as the reward, RLOO improves the win rate against the frozen current policy. Without a KL penalty, the update is zero at the equilibrium but may circle around it; Exercise 15.7 finds where the updates stop once the penalty is added.

## F.4 Questions and answers

**Q: Does deleting DPO's reference term give SimPO?**

Not by itself. SimPO also replaces the sum of log probabilities with an average and adds a target margin. Both choices must be specified separately.

**Q: If the preferences follow the Bradley–Terry model, does the equilibrium agree with learning a reward model and then optimizing it?**

Without regularization, yes: both give only the response with the highest score. With KL regularization they generally differ. A reward model reweights by Bradley–Terry scores, whose differences can be arbitrarily large. The equilibrium reweights by win rates, which always lie between 0 and 1 and change with the opponent, that is, with the policy itself.

## F.5 Exercises and solutions

### Exercise F.1: A finite margin

Two responses have reference probability $`1/2`$ each. Let $`\tau_{\mathrm{IPO}}=1`$ and consider one deterministic preference direction. Find the preferred response probability minimizing its sample square loss.

**Solution.** The optimal margin is $`h=1/2`$, giving $`\pi_w/\pi_l=e^{1/2}`$ and $`\pi_w=\sigma(1/2)\approx0.6225`$.

### Exercise F.2: A cycle with unequal win rates

Let $`P(y_1\succ y_2)=0.9`$, $`P(y_2\succ y_3)=0.6`$, and $`P(y_3\succ y_1)=0.6`$, without KL regularization. Find the equilibrium policy. Which response has the largest probability?

**Solution.** Set the win rate of each response against $`\pi`$ to $`1/2`$: $`0.4\pi_2-0.1\pi_3=0`$, $`-0.4\pi_1+0.1\pi_3=0`$, and $`0.1\pi_1-0.1\pi_2=0`$. Then $`\pi_1=\pi_2`$ and $`\pi_3=4\pi_1`$, and normalization gives $`\pi=(1/6,1/6,2/3)`$. Every opponent now has a win rate of $`1/2`$, so this is an equilibrium. The largest probability goes to $`y_3`$, although the most decisive win is that of $`y_1`$ over $`y_2`$. The reason is that only $`y_2`$ beats $`y_3`$, and an opponent who gives $`y_2`$ often is beaten by $`y_1`$ with a win rate of $`0.9`$. As long as $`y_1`$ is given occasionally to guard against this move, $`y_3`$ can be given often.

## References

1. Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences*. First released in 2023; AISTATS 2024; checked version: arXiv v2, 22 November 2023. Sections 4–5, Theorem 2, Proposition 3, and equations (8)–(17): IPO's objective, support assumptions, and sampled square loss. [Paper](https://arxiv.org/html/2310.12036v2).
2. Ethayarajh et al. *KTO: Model Alignment as Prospect Theoretic Optimization*. ICML 2024; checked version: arXiv v3, 3 September 2024. Section 4.1, equation (8), and “KL Estimate”: unpaired feedback, the detached reference point, and its biased batch approximation. [Paper](https://arxiv.org/html/2402.01306v3).
3. Hong et al. *ORPO: Monolithic Preference Optimization without Reference Model*. EMNLP 2024. Combined likelihood and preference objectives. [Proceedings](https://aclanthology.org/2024.emnlp-main.626/) · [Checked arXiv v2](https://arxiv.org/html/2403.07691v2).
4. Meng et al. *SimPO: Simple Preference Optimization with a Reference-Free Reward*. NeurIPS 2024. Length-normalized scoring and a target margin. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html) · [Checked arXiv v2](https://arxiv.org/html/2405.14734v2).
5. Munos et al. *Nash Learning from Human Feedback*. ICML 2024, PMLR 235; checked version: arXiv v4, 11 June 2024. Sections 3, 4, and 6: the equilibrium of the preference game, KL regularization, and the convergence of Nash-MD. Sections 7–8: the policy-gradient version and the summarization experiments. [Proceedings](https://proceedings.mlr.press/v235/munos24a.html) · [Checked arXiv v4](https://arxiv.org/html/2312.00886v4).

---

[Contents](../README.md) · [Back to Chapter 14](../chapters/14-direct-preference-optimization.md)
