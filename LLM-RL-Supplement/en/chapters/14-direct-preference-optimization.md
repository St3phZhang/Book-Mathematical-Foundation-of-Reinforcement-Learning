# Chapter 14 Direct Preference Optimization and Its Extensions

> This chapter builds on preference rewards and KL regularization in Chapter 12 and the RLHF procedure in Chapter 13. We will derive DPO from a specified optimization problem, distinguish offline preference fitting from online policy gradients, study the objectives of IPO, KTO, ORPO, and SimPO, and identify what changes when preference data are collected online.

## 14.1 Can comparisons update a policy directly?

The previous chapter first fitted a reward model, then generated responses, and finally updated a policy using their rewards. Now suppose we already have comparison data

$$
D_{\mathrm{pref}}
=\{(x_i,y_{w,i},y_{l,i})\}_{i=1}^{N}.
$$

Can these comparisons directly determine how to adjust response probabilities?

There are two steps to answering this question. First, relate a reward function to its ideal policy. Second, rewrite the reward-fitting problem as a policy-fitting problem. Chapter 12 supplies the closed-form relation needed for the first step. Direct Preference Optimization, or DPO, substitutes this relation into a preference likelihood and obtains a loss that directly trains the language model.[1]

The main argument is developed in Sections 14.2–14.4, followed by the discussion of data refreshing in Section 14.8. Sections 14.5–14.7 organize extensions around three questions: How can the target margin remain finite? What if feedback is not paired? What if no separate reference model is used? On a first reading, their motivations and the comparison table in Section 14.9 can be read before their detailed derivations.

We begin with original DPO on a fixed dataset and with a fixed reference policy. Its training loss only requires log probabilities of given responses. Candidate generation and preference collection still have costs; they can take place before this optimization phase.

## 14.2 Deriving DPO from the regularized optimum

### 14.2.1 The relation between a reward and its optimal policy

Fix an input $x$, a reward $R$, a reference policy $\pi_{\mathrm{ref}}$, and $\beta>0$. Chapter 12 considered

$$
\max_\pi\left\{
\mathbb E_{y\sim\pi}[R(x,y)]
-\beta D_{\mathrm{KL}}\big(
\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)
\big)
\right\}.
\tag{14.1}
$$

For a finite response space with positive reference probabilities and finite rewards,

$$
\pi^*(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{R(x,y)/\beta}}{Z(x)}.
$$

Take logarithms and solve for the reward:

$$
R(x,y)
=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
\tag{14.2}
$$

For two responses to the same input, subtraction cancels the partition-function term:

$$
R(x,y_w)-R(x,y_l)
=\beta\left[
\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right].
\tag{14.3}
$$

The shared input is essential. Responses to different inputs generally have different partition functions, so arbitrary cross-input pairing does not permit this cancellation.

### 14.2.2 Substituting into the preference likelihood

For the trainable policy $\pi_\theta$, define

$$
u_\theta(x,y)
=\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
\qquad
h_\theta(x,y_w,y_l)
=u_\theta(x,y_w)-u_\theta(x,y_l).
\tag{14.4}
$$

We are not assuming that the current model already equals an unknown optimum. Instead, $\beta\log(\pi_\theta/\pi_{\mathrm{ref}})$ parameterizes a family of reward scores. Every strictly positive policy gives such a score function, and every finite reward gives a corresponding optimal policy through (14.2), up to an input-dependent reward offset. Preference fitting selects a member of this family.

Using this policy parameterization for the reward difference makes the Bradley–Terry comparison probability $\sigma(\beta h_\theta)$. Negative log-likelihood therefore gives

$$
\boxed{
L_{\mathrm{DPO}}(\theta)
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D_{\mathrm{pref}}}
\left[\log\sigma\big(\beta h_\theta(x,y_w,y_l)\big)\right].
}
\tag{14.5}
$$

The loss does not require evaluating $Z(x)$ or fitting a separate reward network. The current policy's implicit reward may be written

$$
\widehat r_\theta(x,y)
=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
\tag{14.6}
$$

For this score,
$\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{\widehat r_\theta(x,y)/\beta}=1$.
Its associated regularized optimum is therefore exactly $\pi_\theta$. This is a parameterization identity. It does not establish that the current scores have recovered true human utility.

### 14.2.3 What does equivalence require?

The derivation connects two optimization formulations. It does not make all finite-sample training procedures equivalent. Recovering the ideal regularized policy from population preference fitting requires conditions such as:

- The preference distribution is representable by scalar reward differences under the assumed Bradley–Terry model.
- The reference policy covers the relevant response space, so the required probability ratios exist.
- Comparisons identify the relevant score differences; in a finite response set, adequate connectivity of the comparison graph is needed.
- The policy family can represent the target distribution, and optimization reaches an appropriate solution.
- Statistical error is controlled; population conclusions do not remove finite-sample noise.

Under these conditions, the population DPO objective can recover the policy associated with (14.1). Actual DPO and a procedure that first fits a neural reward model and then runs finitely many PPO updates have different parameterizations, data distributions, approximation errors, and optimization paths. Their numerical training losses are also different functions.

## 14.3 What does the DPO gradient change?

For one pair, let $z=\beta h_\theta$. Then

$$
\ell_{\mathrm{DPO}}=-\log\sigma(z),\qquad
\frac{d\ell}{dz}=-\sigma(-z).
$$

Because the reference policy is frozen,

$$
\nabla_\theta\ell_{\mathrm{DPO}}
=-\beta\sigma(-\beta h_\theta)
\left[
\nabla_\theta\log\pi_\theta(y_w\mid x)
-\nabla_\theta\log\pi_\theta(y_l\mid x)
\right].
\tag{14.7}
$$

A pair whose ordering is poorly explained receives a larger coefficient. A pair with a large positive margin receives a smaller one. The update favors an increase in the preferred response's log ratio relative to the dispreferred response's log ratio.

The complete response log probability is still a sum:

$$
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t).
\tag{14.8}
$$

The original DPO derivation does not permit silently replacing this sum with an average token log probability. Some later methods deliberately normalize by length; that changes the objective.

### 14.3.1 A preference pair that can be checked by hand

Use reference probabilities $(0.5,0.25,0.25)$ and a comparison $y_A\succ y_C$. When the current policy equals the reference, $h_\theta=0$ and the loss is $\log2\approx0.693147$.

Now consider the policy $(0.6,0.25,0.15)$ with $\beta=1$. Then

$$
h_\theta
=\log\frac{0.6}{0.5}-\log\frac{0.15}{0.25}
=\log2.
$$

The modeled comparison probability is $\sigma(\log2)=2/3$, and the loss is

$$
-\log(2/3)\approx0.405465.
$$

The partial derivatives with respect to the two response log probabilities are $-1/3$ and $+1/3$. Gradient descent pushes the relative margin upward along directions allowed by the parameterization.

**A relative margin does not determine absolute probabilities.** Consider another policy, $(0.4,0.5,0.1)$. It also satisfies

$$
\log\frac{0.4}{0.5}-\log\frac{0.1}{0.25}=\log2.
$$

Its loss on this pair is identical, yet the preferred response probability has fallen from $0.5$ to $0.4$. The unpaired response has gained probability.

This example shows that one preference margin does not uniquely determine the full distribution. It does not claim that every DPO gradient step follows that particular trajectory. Parameter sharing, other prompts, unobserved responses, and data coverage jointly determine the eventual behavior.

### 14.3.2 Two roles for $\beta$

In the ideal closed-form relation, $\beta$ controls the reward–reference-KL tradeoff. In finite-sample optimization, it also controls the sigmoid's input and the local gradient scale. Increasing it changes when a sample saturates. The presence of $\beta$ in front of (14.7) alone does not establish a monotone relationship between $\beta$ and the final model's distance from the reference.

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

## 14.5 IPO: A finite target margin

Identity Preference Optimization, or IPO, starts from a different preference objective.[2] Its square loss is derived from that objective rather than introduced as an arbitrary replacement for DPO's logistic loss.

### 14.5.1 Winning against a behavior distribution

Fix $x$, and let $\mu$ be the distribution used to generate comparison candidates. Define

$$
g(y)=\mathbb E_{y'\sim\mu}[P(y\succ y'\mid x)].
\tag{14.9}
$$

This quantity lies in $[0,1]$ and measures the response's average probability of winning against a candidate drawn from $\mu$. IPO considers

$$
\max_\pi\left\{
\mathbb E_{y\sim\pi}g(y)
-\tau_{\mathrm{IPO}}D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})
\right\},
\qquad \tau_{\mathrm{IPO}}>0.
\tag{14.10}
$$

We use $\tau_{\mathrm{IPO}}$ for this regularization coefficient to avoid treating similarly named hyperparameters in different algorithms as directly comparable.

By Chapter 12, the optimum obeys

$$
\log
\frac{\pi^*(y)/\pi_{\mathrm{ref}}(y)}
{\pi^*(y')/\pi_{\mathrm{ref}}(y')}
=\frac{g(y)-g(y')}{\tau_{\mathrm{IPO}}}.
\tag{14.11}
$$

One can fit these relationships by squared error. Under independent candidate draws from the same $\mu$ and complementary comparison probabilities under reversal, the paper transforms the population objective into a sampled preference loss:

$$
\boxed{
L_{\mathrm{IPO}}(\theta)
=\mathbb E_{(x,y_w,y_l)}
\left(h_\theta(x,y_w,y_l)-\frac{1}{2\tau_{\mathrm{IPO}}}\right)^2.
}
\tag{14.12}
$$

Recovering the entire policy in (14.10) as the unique population optimum requires a further support condition:
$\operatorname{Supp}(\mu)=\operatorname{Supp}(\pi_{\mathrm{ref}})$.
Optimization must be over policies with that same support, and a parameterized family must be able to represent the solution.[2, Theorem 2] Candidate independence and comparison symmetry alone justify the equality of the relevant losses, up to a parameter-independent constant, on the pairs covered by $\mu$. They do not constrain probabilities outside the observed support.

Here $h_\theta$ still uses complete-response log probabilities. Length-averaged implementations change this definition and require their own justification.

<details>
<summary>Optional: Why does the sampled target contain a factor of one half?</summary>

First consider an independently drawn ordered pair $(y,y')$ and a Bernoulli label $I$ with mean $P(y\succ y')$. The sampled population loss before sorting the pair is

$$
\mathbb E\left[
\left(h_\theta(y,y')-\tau_{\mathrm{IPO}}^{-1}I\right)^2
\right].
$$

The sampling distribution is symmetric under exchanging $y$ and $y'$. For an observed preferred/dispreferred pair, write $h=h_\theta(y_w,y_l)$; the reversed order has margin $-h$ and label 0. Averaging the two representations gives

$$
\frac12\left[
(h-\tau_{\mathrm{IPO}}^{-1})^2+(-h-0)^2
\right]
=\left(h-\frac{1}{2\tau_{\mathrm{IPO}}}\right)^2
+\frac{1}{4\tau_{\mathrm{IPO}}^2}.
$$

The final term is independent of the policy, explaining the half-margin in (14.12).

To connect this sampled loss to (14.11), write
$h(y,y')=f(y)-f(y')$, where
$f(y)=\log(\pi_\theta(y)/\pi_{\mathrm{ref}}(y))$.
For $y,y'\overset{\mathrm{iid}}{\sim}\mu$ and complementary reversed preferences, $\mathbb E_\mu g=1/2$ and

$$
\mathbb E[hI]
=2\operatorname{Cov}_\mu(f,g)
=\mathbb E[h(g(y)-g(y'))].
$$

Expanding the squared losses therefore gives the same parameter-dependent cross terms; their remaining difference is constant in $\theta$. Ties must be handled consistently with the assumed complementary probability model. Arbitrary pair-selection or tie-discarding rules need not preserve this derivation.

</details>

### 14.5.2 A direct comparison with DPO

For a single pair always labeled in the same direction, DPO's sample loss approaches zero as $h\to+\infty$. IPO's sample loss is minimized at the finite value $h=1/(2\tau_{\mathrm{IPO}})$.

For two responses with uniform reference probability and $\tau_{\mathrm{IPO}}=0.5$, the target margin is 1. Hence

$$
\frac{\pi(y_w)}{\pi(y_l)}=e,\qquad
\pi(y_w)=\frac{e}{1+e}\approx0.7311.
$$

This finite target prevents unlimited separation on that sample. It does not by itself control every unobserved response or give a universal KL bound for neural-network training.

## 14.6 KTO: Learning from unpaired approval or disapproval

DPO and IPO require a pair of responses to the same input. Some datasets instead contain $(x,y,c)$, where $c=+1$ indicates approval and $c=-1$ disapproval. Kahneman–Tversky Optimization, or KTO, uses such unpaired binary feedback.[3]

Retain $u_\theta(x,y)=\log(\pi_\theta/\pi_{\mathrm{ref}})$. Its ideal reference point is

$$
z_0(x)
=\mathbb E_{y'\sim\pi_\theta}[u_\theta(x,y')]
=D_{\mathrm{KL}}\big(
\pi_\theta(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)
\big).
$$

The paper's default sample loss can be expressed as

$$
\boxed{
L_{\mathrm{KTO}}
=\mathbb E_{(x,y,c)}\left[
\lambda_c\left(
1-\sigma\big(
\beta_{\mathrm{KTO}}c[u_\theta(x,y)-\operatorname{sg}(z_0)]
\big)
\right)
\right].
}
\tag{14.13}
$$

The positive weights $\lambda_+$ and $\lambda_-$ control the two classes, and $\beta_{\mathrm{KTO}}>0$ controls saturation. The sigmoid is **not** followed by a negative logarithm. The objective models approval or disapproval relative to a reference point, rather than fitting the Bradley–Terry probability of one same-input comparison.

**Example 14.1.** Let $u=0.8$, $z_0=0.3$, $\beta_{\mathrm{KTO}}=2$, and both class weights be 1. An approved response has loss
$1-\sigma(1)\approx0.2689$.
A disapproved response with the same ratio has loss
$1-\sigma(-1)\approx0.7311$.
The labels induce opposite update directions.

An exact estimate of $z_0(x)$ would require additional current-policy responses. The paper instead constructs a shared batch reference point using mismatched prompts and offline responses. One explicit pairing rule gives

$$
\widehat z_0=
\max\left(
0,\frac1B\sum_i
\log\frac{\pi_\theta(y_{j(i)}\mid x_i)}
{\pi_{\mathrm{ref}}(y_{j(i)}\mid x_i)}
\right),
\qquad j(i)\ne i.
\tag{14.14}
$$

The estimate is detached. Because the mismatched responses are offline data rather than current-policy samples conditional on $x_i$, this is generally a biased reference-point approximation, not an unbiased estimator of the ideal current-policy KL. The paper explicitly distinguishes this practical construction from its ideal reference point.[3]

```text
Algorithm 14.2  A teaching KTO batch update

1. Read unpaired examples (x_i, y_i, c_i).
   Compute response log ratios u_i under current and reference policies.
2. Construct z_hat using a stated within-batch mismatch rule as in (14.14).
   Detach z_hat.
3. Select the sign c_i and class weight λ_c.
4. Average λ_c[1-sigmoid(β_KTO c_i(u_i-z_hat))] across examples.
5. Differentiate with respect to the policy only.
   Keep the reference policy, labels, and z_hat detached.
```

The bounded sigmoid loss can assign small gradients to extreme examples, including extremely misclassified ones. This saturation has costs as well as possible robustness benefits. Class imbalance, feedback criteria, and reference-point estimation all affect training. Prospect theory motivates the objective; applying it does not require assuming that a language model accurately reproduces human psychology.

## 14.7 ORPO and SimPO: Objectives without a separate reference model

DPO's reference policy defines a baseline for probability change. Removing it requires specifying a new objective. ORPO and SimPO make two concrete choices.[4,5]

### 14.7.1 Total and average log probabilities

Define the average token log probability

$$
\overline\ell_\theta(x,y)
=\frac1T\log\pi_\theta(y\mid x)
=\frac1T\sum_t\log\pi_\theta(a_t\mid s_t).
\tag{14.15}
$$

Its exponential,
$\widetilde p_\theta(x,y)=e^{\overline\ell_\theta(x,y)}$,
is the geometric mean of token probabilities. For a nondegenerate finite-logit policy it lies in $(0,1)$, but it generally does not sum to 1 over complete responses. It is a score, not the probability of generating the entire response.

For example, response A has 3 tokens and total log probability $-3$, while response C has 2 tokens and total log probability $-2.4$. C has the larger complete-response probability. A has the larger average log probability: $-1$ versus $-1.2$. Length normalization changes the ranking criterion.

### 14.7.2 ORPO: A supervised term and an odds-ratio comparison

ORPO constructs odds from the geometric-mean score:

$$
o_\theta(x,y)=
\frac{\widetilde p_\theta(x,y)}
{1-\widetilde p_\theta(x,y)},
\qquad
v_\theta(x,y)=\log o_\theta(x,y).
$$

Using response-token mean negative log-likelihood for the supervised term, the objective in this chapter is

$$
\boxed{
L_{\mathrm{ORPO}}
=\mathbb E\left[
-\overline\ell_\theta(x,y_w)
-\alpha_{\mathrm{OR}}
\log\sigma\big(
v_\theta(x,y_w)-v_\theta(x,y_l)
\big)
\right],
\quad \alpha_{\mathrm{OR}}>0.
}
\tag{14.16}
$$

The first term directly increases the preferred response's likelihood. The second explicitly compares it with a dispreferred response. The paper combines these terms in a single fine-tuning stage.[4] Our teaching version uses a conditional response mask throughout; reproducing an implementation also requires checking its exact template and supervised-token mask.

Why add a comparison term? Training only on preferred responses can improve a general response style while also increasing probabilities of stylistically similar but poorer responses. Ordinary softmax cross-entropy already influences non-target token logits through normalization, so their gradients are not all zero. ORPO adds an explicit relative signal for the full dispreferred response.

Suppose the geometric-mean scores are $0.4$ and $0.2$. Their odds are $2/3$ and $1/4$, with ratio $8/3$. The comparison loss is

$$
-\log\sigma(\log(8/3))
=-\log(8/11)\approx0.3185.
$$

Using complete-response probabilities inside the odds would define a different objective. Also, because these scores are not a normalized response distribution, their odds are not literal odds of a complete-response event. This distinction is necessary even though the original paper uses probability notation for its length-normalized score. Numerically, $\log(1-e^{\overline\ell})$ should be evaluated stably when $\overline\ell$ is close to zero.

### 14.7.3 SimPO: An average log-probability score and a target margin

SimPO scores a response using its average token log probability and asks for a positive margin between the preferred and dispreferred scores:[5]

$$
\boxed{
L_{\mathrm{SimPO}}
=-\mathbb E\log\sigma\left(
\beta_{\mathrm{SimPO}}
[\overline\ell_\theta(x,y_w)-\overline\ell_\theta(x,y_l)]
-m
\right),
\qquad m>0.
}
\tag{14.17}
$$

Here $\beta_{\mathrm{SimPO}}$ scales the scores and $m$ is the margin parameter. Neither should be mechanically identified with DPO's reference-KL coefficient. We use $m$ for the margin that the SimPO paper denotes by $\gamma$, preserving $\gamma$ for discounting elsewhere in this supplement.

In the length example, the average log-probability difference is $0.2$. With $\beta_{\mathrm{SimPO}}=2$ and $m=0.3$, the sigmoid input is $0.1$, giving a loss of approximately $0.6444$. Increasing $m$ to $0.6$ changes that input to $-0.2$ and gives the same pair a stronger incentive to increase its score difference.

The margin is part of a smooth loss; it is not a hard constraint that every trained pair must satisfy. Average log probability is also not the complete-response probability used by every sampler or decoder. Length normalization does not establish absence of every length effect. Both length-controlled and uncontrolled evaluation remain useful.

### 14.7.4 A common computational template

```text
Algorithm 14.3  Teaching template for paired preference objectives

Read (x, y_w, y_l).
Compute full-response logp_w, logp_l and generated-response lengths.

For DPO or IPO:
    Read fixed reference log probabilities.
    Form the full-response log-ratio difference h.
    DPO: loss ← softplus(-βh).
    IPO: loss ← (h-1/(2τ_IPO))².

For ORPO or SimPO:
    lbar_w ← logp_w/T_w; lbar_l ← logp_l/T_l.
    ORPO:
        Form both log-odds v.
        loss ← -lbar_w + α_OR softplus(-(v_w-v_l)).
    SimPO:
        loss ← softplus(-(β_SimPO(lbar_w-lbar_l)-m)).

Average the batch loss and update the policy.
Specify learning rates, masks, and hyperparameters.
```

This template groups shared computations. The statistical objectives, length conventions, and regularization mechanisms remain different.

## 14.8 Online and iterative preference optimization

A fixed dataset may omit responses produced by the current policy. A natural extension repeatedly generates candidates, obtains comparisons, and performs direct preference updates. Online AI Feedback, or OAIF, studies this procedure. Self-Rewarding Language Models also use a model to evaluate candidates it produces.[6,7]

```text
Algorithm 14.4  Teaching online DPO with a fixed reference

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

### 14.8.1 Online sampling does not determine the gradient

Let $\ell_\theta$ be a preference loss. If we define

$$
F(\theta)
=\mathbb E_{y_1,y_2\sim\pi_\theta}[\ell_\theta(y_1,y_2)],
$$

the full derivative generally contains both

$$
\nabla F
=\mathbb E\left[
\nabla_\theta\ell_\theta
+\ell_\theta\left(
\nabla_\theta\log\pi_\theta(y_1)
+\nabla_\theta\log\pi_\theta(y_2)
\right)
\right].
\tag{14.18}
$$

The input is suppressed, candidates are conditionally independent, and the comparator's conditional distribution is held fixed. If it is stochastic, the expectation includes its labels as well.

Practical online DPO often stops gradients through candidate generation and labeling and retains only $\nabla_\theta\ell_\theta$. OAIF explicitly specifies this choice.[6] It is an iterative procedure that resamples and then fits the current comparisons. It is not generally an unbiased estimator of the full derivative in (14.18), and online sampling alone does not make it a REINFORCE update.

The procedure must be understood using its own update rule. Recording the sampling distribution, fitted loss, and gradient paths separately makes algorithm comparisons precise.

### 14.8.2 Fixed and updated reference policies

With one fixed $\pi_{\mathrm{ref}}$, the reference-relative objective retains its meaning across rounds. Replacing the reference after every round with the preceding policy creates a sequence of local-reference objectives. Small changes at each stage can accumulate into a large overall change. These configurations should be distinguished when reporting “iterative DPO.”

If the feedback model also changes, policy improvement must be separated from changes in the evaluation criterion. Independent held-out evaluation, external verifiable tasks, and a fixed comparator help identify that distinction. Repeatedly scoring a model with its own changing evaluator is insufficient evidence of continued improvement.

## 14.9 Choosing an objective to study or implement

| Method | Required feedback | Separate fixed reference | Main design choice here | Conditions to inspect |
|---|---|---|---|---|
| DPO | Same-input preference pairs | Yes | Policy log ratios parameterize BT reward differences | BT assumption, support, complete-response log probabilities |
| IPO | Same-input preference pairs | Yes | A finite-margin square loss derived from win probability against a behavior distribution | Pair-sampling assumptions, support, unobserved responses |
| KTO | Unpaired approval/disapproval | In the default form | Bounded utility relative to a reference point | Class weights, biased reference estimate, saturation |
| ORPO | Same-input preference pairs | No | Preferred-response likelihood plus geometric-mean odds comparison | Meaning of normalized scores and supervised mask |
| SimPO | Same-input preference pairs | No | Average log-probability difference with a margin | Length effects, score scale, margin |
| Online DPO | Newly generated and labeled pairs | Fixed in our teaching version | Refresh data while retaining the DPO loss | Detached sampling, comparator errors, reference-update rule |

The table distinguishes available information and objectives; it is not a universal performance ranking. Cheap, accurate program rewards make online policy gradient methods in the next chapter relevant. Fixed human-comparison data motivate a different training path through direct preference objectives.

## 14.10 Questions and answers

**Is DPO reinforcement learning?**

It has a precise mathematical connection to KL-regularized reward maximization and is often discussed within a broad RLHF or preference-alignment framework. Original DPO trains directly on fixed comparisons without the online rollout-and-policy-gradient loop of REINFORCE or PPO. Describing its objective, data, and update is more informative than assigning a label alone.

**Does removing a separate reward model remove reward overoptimization?**

Implicit rewards and preference losses still reflect finite samples, distribution shift, and incorrect labels. Removing a network does not remove the statistical assumptions of preference modeling.

**Does deleting DPO's reference term give SimPO?**

SimPO also introduces average token log probabilities and a target margin. Those choices jointly define (14.17).

**Does online DPO replace PPO or GRPO?**

The methods use different feedback and update mechanisms. Verifiable rewards, costly comparisons, multi-turn environments, and sampling budgets affect the choice. The equations do not imply a universal replacement.

**Can SFT and preference optimization be combined?**

Yes. ORPO contains a supervised term, and other objectives can be supplemented with one. Report the resulting combined objective so that an experimental effect is not attributed solely to an unmodified base algorithm.

## 14.11 Exercises and solution outlines

### Exercise 14.1: Cancellation of the partition function

Let $R(y_A)=2$, $R(y_B)=1$, and $\beta=1$. Using the optimal policy from Chapter 12, evaluate

$$
\log\frac{\pi^*(y_A)}{\pi_{\mathrm{ref}}(y_A)}
-\log\frac{\pi^*(y_B)}{\pi_{\mathrm{ref}}(y_B)}.
$$

**Solution outline.** The terms are $2-\log Z$ and $1-\log Z$, so their difference is 1 and the comparison probability is $\sigma(1)$. Computing the difference does not require enumerating other responses or evaluating $Z$.

### Exercise 14.2: Preference order and the full distribution

Reference probabilities are $(0.5,0.25,0.25)$. Why do $(0.6,0.25,0.15)$ and $(0.4,0.5,0.1)$ have equal DPO loss on one sample $y_A\succ y_C$?

**Solution outline.** Both policies have $\pi(y_A)/\pi(y_C)=4$, while the reference ratio is 2. Thus $h=\log2$ for both. One relative ratio does not determine the entire three-response distribution.

### Exercise 14.3: A finite margin

Two responses have reference probability $1/2$ each. Let $\tau_{\mathrm{IPO}}=1$ and consider one deterministic preference direction. Find the preferred response probability minimizing its sample square loss.

**Solution outline.** The optimal margin is $h=1/2$, giving $\pi_w/\pi_l=e^{1/2}$ and $\pi_w=\sigma(1/2)\approx0.6225$.

### Exercise 14.4: The type of KTO loss

For an approved response, let $v=\beta_{\mathrm{KTO}}(u-z_0)$. Differentiate $1-\sigma(v)$ and $-\log\sigma(v)$ with respect to $v$. How do they differ as $v\to-\infty$?

**Solution outline.** Their derivatives are
$-\sigma(v)(1-\sigma(v))$ and $-\sigma(-v)$.
The first tends to 0, while the second tends to $-1$. They handle extremely incorrect examples differently.

### Exercise 14.5: Complete probability and geometric mean

Two responses have lengths 2 and 4, with every conditional token probability equal to $0.5$. Find their complete-response probabilities and geometric means. How should their ORPO scores be interpreted?

**Solution outline.** The complete probabilities are $0.25$ and $0.0625$, while both geometric means are $0.5$. ORPO constructs odds from the normalized scores; these are not the actual odds of generating the complete-response events.

### Exercise 14.6: The gradient of online sampling

Why does sampling responses from the current policy fail to establish that backpropagating only through the preference loss gives $\nabla F$?

**Solution outline.** The sampling distribution also depends on the parameters. Its derivative contributes the score-function terms in (14.18). Stopping gradients through sampling defines a different update rule that requires its own analysis.

## References

1. Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023; checked version: arXiv v3, 29 July 2024. Sections 3–5 and Appendices A.1–A.3; equations (4)–(7) give the reward parameterization and loss, and the unnumbered display following equation (7) gives the gradient used here. Appendix A.4 contains sign inconsistencies in this version, including its PDF on printed page 17; the chapter differentiates the stated loss directly and agrees with the Section 4 gradient. [Paper](https://arxiv.org/html/2305.18290v3) · [Same-version PDF](https://arxiv.org/pdf/2305.18290v3).
2. Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences*. First released in 2023; AISTATS 2024; checked version: arXiv v2, 22 November 2023. Sections 4–5, Theorem 2, Proposition 3, and equations (8)–(17): IPO's objective, support assumptions, and sampled square loss. [Paper](https://arxiv.org/html/2310.12036v2).
3. Ethayarajh et al. *KTO: Model Alignment as Prospect Theoretic Optimization*. ICML 2024; checked version: arXiv v3, 3 September 2024. Section 4.1, equation (8), and “KL Estimate”: unpaired feedback, the detached reference point, and its biased batch approximation. [Paper](https://arxiv.org/html/2402.01306v3).
4. Hong et al. *ORPO: Monolithic Preference Optimization without Reference Model*. 2024; checked version: arXiv v2, 14 March 2024. Sections 4.1–4.3, equations (3)–(7): normalized log-likelihood, odds, and combined objective. [Paper](https://arxiv.org/html/2403.07691v2) · [Authors' implementation](https://github.com/xfactlab/orpo).
5. Meng et al. *SimPO: Simple Preference Optimization with a Reference-Free Reward*. 2024; checked version: arXiv v2. Section 2, equations (4)–(6): length-normalized score and target margin. [Paper](https://arxiv.org/html/2405.14734v2) · [Authors' implementation](https://github.com/princeton-nlp/SimPO).
6. Guo et al. *Direct Language Model Alignment from Online AI Feedback*. 2024; checked version: arXiv v2, 29 February 2024. Section 3 and Algorithm 1 explicitly stop gradients through sampling and annotation. [Paper](https://arxiv.org/html/2402.04792v2).
7. Yuan et al. *Self-Rewarding Language Models*. First released in 2024; checked version: arXiv v3, 28 March 2025. Sections 2.2–2.4: feedback construction and iterative training. [Paper](https://arxiv.org/html/2401.10020v3).
8. Tang et al. *Understanding the performance gap between online and offline alignment algorithms*. 2024; checked version: arXiv v1. Sections 5–7 analyze classification, generation, and sampling distributions. Used here to motivate separate evaluation of those quantities, not to assert a universal empirical ranking. [Paper](https://arxiv.org/html/2405.08448v1).

The finite candidate calculations, common computational templates, and exposition of the full online-sampling derivative are teaching constructions. The exact objective of each named method is attributed to its primary paper. Our explicit masks and notation are pedagogical conventions, not verified defaults of every implementation.

---

[Previous: PPO and RLHF](13-ppo-rlhf.md) · [Contents](../README.md) · [Next: REINFORCE, RLOO, and GRPO](15-reinforce-rloo-grpo.md)
