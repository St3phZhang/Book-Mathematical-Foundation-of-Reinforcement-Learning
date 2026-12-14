# Chapter 14 Direct Preference Optimization in Training Pipelines

> This chapter builds on preference rewards and KL regularization in Chapter 12 and the RLHF procedure in Chapter 13. We will derive DPO from a specified optimization problem, distinguish offline preference fitting from online policy gradients, and examine how an actual training recipe combines preference fitting, supervised anchoring, and refreshed data. Nearby research objectives are brief optional comparisons.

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

## 14.2 Deriving DPO from the regularized optimum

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

## 14.6 Optional alternatives: Feedback type and response scores

The following alternatives illustrate changes of information or objective. The adoption audit did not establish these exact algorithms as core recipes of the model families used in this book. Their original papers support the definitions, not a claim of widespread deployment.[3–5] Readers can proceed to Section 14.7 after understanding the distinctions in the table.

| Research example | Question it changes | Main limitation to inspect |
|---|---|---|
| KTO | Can an individual response be approved or disapproved without a same-input pair? | Class imbalance, saturation and reference-point estimation |
| ORPO | Can supervised learning be combined with a comparison based on normalized response scores? | Meaning of the score and the supervised-token mask |
| SimPO | Can normalized log probabilities be compared with a target margin, without a reference policy? | Length weighting, score scale and remaining length effects |

These distinctions are useful without a second set of implementation recipes. KTO uses a bounded sigmoid utility rather than DPO's log likelihood; its practical reference-point estimate and class balance matter. ORPO combines chosen-response fitting with an odds comparison of normalized scores. SimPO compares average token log probabilities with a margin. None is specified merely by deleting DPO's reference term.[3–5]

Length normalization is the shared issue worth retaining. Define $`\overline\ell(y)=T^{-1}\log\pi_\theta(y\mid x)`$. Its exponential is a geometric mean of token probabilities, not a normalized complete-response distribution. Total log probabilities $`-3`$ over three tokens and $`-2.4`$ over two tokens rank the shorter response higher; their averages $`-1`$ and $`-1.2`$ reverse that ranking. The original papers contain the variant-specific losses; this chapter retains the general lesson that changing a response score changes the objective.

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

### 14.8.2 Fixed and updated reference policies

With one fixed $`\pi_{\mathrm{ref}}`$, the reference-relative objective retains its meaning across rounds. Replacing the reference after every round with the preceding policy creates a sequence of local-reference objectives. Small changes at each stage can accumulate into a large overall change. These configurations should be distinguished when reporting “iterative DPO.”

If the feedback model also changes, policy improvement must be separated from changes in the evaluation criterion. Independent held-out evaluation, external verifiable tasks, and a fixed comparator help identify that distinction. Repeatedly scoring a model with its own changing evaluator is insufficient evidence of continued improvement.

## 14.9 Choosing an objective to study or implement

| Training decision | Mechanism to inspect | Evaluation needed |
|---|---|---|
| Fit an available comparison dataset | DPO, its reference distribution, and pair coverage | Held-out comparisons and independently judged fresh generations |
| Preserve chosen-response fit | Explicit supervised likelihood term with its own mask and reduction | Chosen likelihood, formatting, task success and preference quality |
| Refresh comparisons across rounds | Candidate policy, judge, retention rule, and reference-update schedule | Separate effects of data freshness and changed objectives |
| Combine online RL with preference fitting | Stage-specific reward, data and optimizer | Stage ablations under comparable data and compute budgets |
| Change a feedback assumption | The optional objectives in Sections 14.5–14.6 | Evidence that the new information or score fits the actual task |

A useful comparison holds initialization, prompts, feedback, token budget and evaluation fixed where possible. Changing the data and the loss together cannot isolate the effect of the loss. Research studies of online and offline alignment provide controlled examples of this distinction, with conclusions limited to their settings.[8] Llama 4's official SFT–online-RL–DPO sequence further illustrates that these stages can be complementary; the report does not supply a universal ranking or identify its RL optimizer.[10]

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

## 14.11 Exercises and solution outlines

### Exercise 14.1: Cancellation of the partition function

Let $`R(y_A)=2`$, $`R(y_B)=1`$, and $`\beta=1`$. Using the optimal policy from Chapter 12, evaluate

```math
\log\frac{\pi^*(y_A)}{\pi_{\mathrm{ref}}(y_A)}
-\log\frac{\pi^*(y_B)}{\pi_{\mathrm{ref}}(y_B)}.
```

**Solution outline.** The terms are $`2-\log Z`$ and $`1-\log Z`$, so their difference is 1 and the comparison probability is $`\sigma(1)`$. Computing the difference does not require enumerating other responses or evaluating $`Z`$.

### Exercise 14.2: Preference order and the full distribution

Reference probabilities are $`(0.5,0.25,0.25)`$. Why do $`(0.6,0.25,0.15)`$ and $`(0.4,0.5,0.1)`$ have equal DPO loss on one sample $`y_A\succ y_C`$?

**Solution outline.** Both policies have $`\pi(y_A)/\pi(y_C)=4`$, while the reference ratio is 2. Thus $`h=\log2`$ for both. One relative ratio does not determine the entire three-response distribution.

### Exercise 14.3: A finite margin (optional)

Two responses have reference probability $`1/2`$ each. Let $`\tau_{\mathrm{IPO}}=1`$ and consider one deterministic preference direction. Find the preferred response probability minimizing its sample square loss.

**Solution outline.** The optimal margin is $`h=1/2`$, giving $`\pi_w/\pi_l=e^{1/2}`$ and $`\pi_w=\sigma(1/2)\approx0.6225`$.

### Exercise 14.4: Masked scores and response probabilities

Suppose a generated EOS contributes $`\log\pi_\theta(\mathrm{EOS}\mid s)`$ to the complete-response log probability. If that term is removed from a DPO score, can the score still be substituted unchanged into the probability identity (14.2)?

**Solution outline.** No. The remaining sum omits a generated action probability. It defines a useful possible training score, but generally is not the log probability of the original complete-response event. Any equivalence claim must analyze the modified objective.

### Exercise 14.5: Complete probability and geometric mean

Two responses have lengths 2 and 4, with every conditional token probability equal to $`0.5`$. Find their complete-response probabilities and geometric means. Does their equal geometric mean establish equal probabilities of generating the two responses?

**Solution outline.** The complete probabilities are $`0.25`$ and $`0.0625`$, while both geometric means are $`0.5`$. The equal normalized scores do not imply equal complete-response probabilities.

### Exercise 14.6: The gradient of online sampling

Why does sampling responses from the current policy fail to establish that backpropagating only through the preference loss gives $`\nabla F`$?

**Solution outline.** The sampling distribution also depends on the parameters. Its derivative contributes the score-function terms in (14.14). Stopping gradients through sampling defines a different update rule that requires its own analysis.

### Exercise 14.7: A chosen-response anchor

Use the two policies in Exercise 14.2 and add $`-\alpha\log\pi_\theta(y_A\mid x)`$ to their equal DPO losses. Which is preferred for any $`\alpha>0`$? Does that imply a guarantee for the next neural-network gradient step?

**Solution outline.** The policy assigning $`0.6`$ to $`y_A`$ has the smaller anchor loss than the one assigning $`0.4`$. The comparison is between two fixed distributions. Shared parameters, other pairs and finite optimization steps prevent turning it into a guarantee about each response's update.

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

[Previous: PPO and RLHF](13-ppo-rlhf.md) · [Contents](../README.md) · [Next: REINFORCE, RLOO, and GRPO](15-reinforce-rloo-grpo.md)
