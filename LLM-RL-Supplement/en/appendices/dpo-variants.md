# Appendix F: Optional — Other Preference Objectives

DPO in Chapter 14 rests on several premises: preferences follow the Bradley–Terry model, the data are pairs of responses to the same input, and the score is the log ratio of the complete response relative to a reference policy. Each of these can be replaced. This appendix looks at several replacements. We first derive IPO, which changes the preference target, and then compare KTO, ORPO, and SimPO, which change the feedback type or the response score. The notation $`u_\theta`$ and $`h_\theta`$ follows (14.4) in Chapter 14.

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

## F.3 Questions and answers

**Q: Does deleting DPO's reference term give SimPO?**

Not by itself. SimPO also replaces the sum of log probabilities with an average and adds a target margin. Both choices must be specified separately.

## F.4 Exercises and solutions

### Exercise F.1: A finite margin

Two responses have reference probability $`1/2`$ each. Let $`\tau_{\mathrm{IPO}}=1`$ and consider one deterministic preference direction. Find the preferred response probability minimizing its sample square loss.

**Solution.** The optimal margin is $`h=1/2`$, giving $`\pi_w/\pi_l=e^{1/2}`$ and $`\pi_w=\sigma(1/2)\approx0.6225`$.

## References

1. Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences*. First released in 2023; AISTATS 2024; checked version: arXiv v2, 22 November 2023. Sections 4–5, Theorem 2, Proposition 3, and equations (8)–(17): IPO's objective, support assumptions, and sampled square loss. [Paper](https://arxiv.org/html/2310.12036v2).
2. Ethayarajh et al. *KTO: Model Alignment as Prospect Theoretic Optimization*. ICML 2024; checked version: arXiv v3, 3 September 2024. Section 4.1, equation (8), and “KL Estimate”: unpaired feedback, the detached reference point, and its biased batch approximation. [Paper](https://arxiv.org/html/2402.01306v3).
3. Hong et al. *ORPO: Monolithic Preference Optimization without Reference Model*. EMNLP 2024. Combined likelihood and preference objectives. [Proceedings](https://aclanthology.org/2024.emnlp-main.626/) · [Checked arXiv v2](https://arxiv.org/html/2403.07691v2).
4. Meng et al. *SimPO: Simple Preference Optimization with a Reference-Free Reward*. NeurIPS 2024. Length-normalized scoring and a target margin. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e099c1c9699814af0be873a175361713-Abstract.html) · [Checked arXiv v2](https://arxiv.org/html/2405.14734v2).

---

[Contents](../README.md) · [Back to Chapter 14](../chapters/14-direct-preference-optimization.md)
