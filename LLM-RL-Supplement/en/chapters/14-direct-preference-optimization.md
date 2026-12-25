# Chapter 14: Direct Preference Optimization in Training Pipelines

![Figure 14.1: Where we are in this book](../../examples/figures/map-14-en.svg)

**Figure 14.1** Where we are in this book.

The RLHF procedure of Chapter 13 needs a reward model, a value model, and repeated sampling, which makes it long and costly. This chapter introduces direct preference optimization (DPO), which in its basic form avoids these components. It starts from the regularized optimal policy of Chapter 12 and updates the policy directly with preference comparisons. We first derive DPO from the optimization problem, then examine what its gradient changes and what an implementation must get right. Next we see how an actual training recipe adds a supervised anchor and refreshes its data. The chapter ends with online and iterative variants and the choice of an objective.

All sections are best read in order. In Section 14.2.3, it is enough at first to understand the conditions and the conclusion of Theorem 14.1; the proof can wait.

## 14.1 Can comparisons update a policy directly?

The previous chapter first fitted a reward model, then generated responses, and finally updated a policy using their rewards. Now suppose we already have comparison data

```math
D_{\mathrm{pref}}
=\{(x_i,y_{w,i},y_{l,i})\}_{i=1}^{N}.
```

Can we skip the intermediate stages and adjust response probabilities using these comparisons alone?

There are two steps. First, relate a reward function to its ideal policy; Chapter 12 supplies this closed-form relation. Second, use the relation to rewrite the reward-fitting problem as a policy-fitting problem. Direct Preference Optimization, or DPO, substitutes the closed form into a preference likelihood and obtains a loss that directly trains the language model [1].

Sections 14.2–14.4 carry out the derivation and explain the gradient and the implementation. Sections 14.5–14.6 place DPO in a real training process, with a supervised anchor, refreshed data, and online sampling. Section 14.7 returns to the choice of an objective.

We begin with the most basic setting, original DPO, in which both the dataset and the reference policy are fixed. Its training loss only requires log probabilities of given responses. Candidate generation and preference collection still have costs; they can take place before this optimization phase.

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

For a finite response space with positive reference probabilities and finite rewards, the optimal policy is

```math
\pi^*(y\mid x)
=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{R(x,y)/\beta}}{Z(x)}.
```

Chapter 12 went from a reward to a policy. Now go the other way: take logarithms and express the reward through the policy.

```math
R(x,y)
=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
\qquad\text{(14.2)}
```

The obstacle is $`Z(x)`$, a sum over all responses that cannot be computed. Our data, however, are comparisons, and these require only reward differences. For two responses to the same input, subtraction cancels the partition-function term:

```math
R(x,y_w)-R(x,y_l)
=\beta\left[
\log\frac{\pi^*(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-\log\frac{\pi^*(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right].
\qquad\text{(14.3)}
```

The shared input is essential. Responses to different inputs generally have different partition functions, so arbitrary cross-input pairing does not permit this cancellation.

### 14.2.2 Substituting the reward difference into the preference likelihood

Replace the unknown optimum with the trainable policy $`\pi_\theta`$, and define

```math
u_\theta(x,y)
=\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)},
\qquad
h_\theta(x,y_w,y_l)
=u_\theta(x,y_w)-u_\theta(x,y_l).
\qquad\text{(14.4)}
```

The current model is certainly not the optimum yet, so what justifies this replacement? Here $`\beta\log(\pi_\theta/\pi_{\mathrm{ref}})`$ parameterizes a family of reward scores. Every strictly positive policy gives such a score function, and every finite reward gives a corresponding optimal policy through (14.2), up to an input-dependent reward offset. Preference fitting selects the member of this family that best matches the data.

Using this policy parameterization for the reward difference makes the Bradley–Terry comparison probability $`\sigma(\beta h_\theta)`$. Negative log-likelihood therefore gives

```math
L_{\mathrm{DPO}}(\theta)
=-\mathbb E_{(x,y_w,y_l)\sim\mathcal D_{\mathrm{pref}}}
\left[\log\sigma\big(\beta h_\theta(x,y_w,y_l)\big)\right].
\qquad\text{(14.5)}
```

Here $`\mathcal D_{\mathrm{pref}}`$ is the distribution that generates the comparisons; in training, the expectation is approximated by an average over the dataset $`D_{\mathrm{pref}}`$. The loss does not require evaluating $`Z(x)`$ or fitting a separate reward network. The current policy's implicit reward may be written

```math
\widehat r_\theta(x,y)
=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
\qquad\text{(14.6)}
```

For this score,
$`\sum_y\pi_{\mathrm{ref}}(y\mid x)e^{\widehat r_\theta(x,y)/\beta}=1`$.
Its associated regularized optimum is therefore exactly $`\pi_\theta`$. This holds for every $`\theta`$ and is a property of the parameterization. Whether the implicit reward is close to true human preferences depends on the quality of the fit.

### 14.2.3 What does equivalence require?

DPO is often called equivalent to fitting a reward model and then running RL. More precisely, two idealized optimization problems are equivalent: minimizing the DPO loss over the population of preferences, as if there were infinitely many comparisons, and solving (14.1). Under what conditions do they have the same solution?

First ask what a single pair determines. Fix $`y_1,y_2`$, let $`q\in(0,1)`$ be the true probability that $`y_1`$ is preferred to $`y_2`$, and write $`h=u_\theta(x,y_1)-u_\theta(x,y_2)`$. Averaging over both possible labels gives

```math
C(h)=-q\log\sigma(\beta h)
-(1-q)\log(1-\sigma(\beta h)),\qquad
C'(h)=\beta[\sigma(\beta h)-q].
```

Differentiating once more,

```math
C''(h)=\beta^2\sigma(\beta h)\left[1-\sigma(\beta h)\right]>0.
```

Hence $`C`$ is strictly convex, and its unique minimum satisfies $`\beta h=\log(q/(1-q))`$. If preferences follow the Bradley–Terry model, that is, $`q=\sigma(R(x,y_1)-R(x,y_2))`$, the right-hand side is the reward difference $`R(x,y_1)-R(x,y_2)`$. One pair thus determines one reward difference.

To determine the whole distribution, these differences must be linked. Draw each possible response to the input $`x`$ as a node, and join two responses by an edge if the data compare them with positive probability. This is the comparison graph. When it is connected, the reward difference between any two responses can be obtained by adding along a path, even if the two were never compared directly. Return to the three responses to the word problem, with rewards $`(2,1,0)`$ and $`\beta=1`$, and compare only $`y_A`$ with $`y_B`$ and $`y_B`$ with $`y_C`$. After fitting, both margins are 1, and adding them shows that the margin between $`y_A`$ and $`y_C`$ is 2. Reweighting the reference probabilities $`(0.5,0.25,0.25)`$ by these margins and normalizing gives $`(0.799,0.147,0.054)`$, the policy computed in Section 12.4.2. If only $`y_A`$ and $`y_C`$ are compared, the probability of $`y_B`$ cannot be determined.

Collecting the conditions we have used gives the following theorem.

**Theorem 14.1 (Conditions for the equivalence of DPO and the KL-regularized objective).** Let $`\beta>0`$. Suppose that every input has a finite response space, strictly positive reference probabilities, and finite rewards. Suppose further that

- preferences follow the Bradley–Terry model: $`y_1`$ is preferred to $`y_2`$ with probability $`\sigma(R(x,y_1)-R(x,y_2))`$;
- the comparison graph of every input contains all responses and is connected;
- the policy model assigns strictly positive probabilities, and some setting of its parameters gives the optimal policy $`\pi^*`$ of (14.1) at every input.

Then, over the population of preferences, $`\pi_\theta`$ minimizes the DPO loss (14.5) if and only if $`\pi_\theta(\cdot\mid x)=\pi^*(\cdot\mid x)`$ for every input $`x`$ that appears in the data.

The proof is as follows. The population loss is an average of the terms $`C(h)`$ over pairs, weighted by how often each pair occurs. By the calculation above and the Bradley–Terry assumption, each term is minimized only when

```math
\beta\left[u_\theta(x,y_1)-u_\theta(x,y_2)\right]
=R(x,y_1)-R(x,y_2).
```

By (14.3), $`\pi^*`$ satisfies this equality for every pair and therefore minimizes all terms at once. Since the policy model can represent $`\pi^*`$, the minimum of the population loss is the weighted average of the individual minima, and $`\pi^*`$ attains it.

Conversely, suppose that $`\pi_\theta`$ attains the minimum. Then every term must attain its own minimum, so the equality holds on every edge of the comparison graph. The graph is connected, and adding along paths shows that there is a $`c(x)`$ depending only on the input such that $`\beta u_\theta(x,y)=R(x,y)+c(x)`$ for all responses. Substituting the definition of $`u_\theta`$ gives

```math
\pi_\theta(y\mid x)
=\pi_{\mathrm{ref}}(y\mid x)e^{R(x,y)/\beta}\,e^{c(x)/\beta}.
```

Sum both sides over $`y`$. The left-hand side is 1, so $`e^{c(x)/\beta}=1/Z(x)`$, and $`\pi_\theta`$ is the $`\pi^*`$ of (12.7). This completes the proof.

If the graph is not connected, the last step fails. Each connected component has its own $`c(x)`$, normalization fixes only one combination of them, and the relative probabilities of the components remain free.

The theorem compares minimizers of the population loss. In actual training the comparisons are finite in number and come nowhere near linking all possible responses, optimization may not reach the minimizer, and human preferences may not follow the Bradley–Terry model. DPO and a procedure that first fits a neural reward model and then runs finitely many PPO updates therefore differ in parameterization, data distribution, approximation error, and optimization path, and the resulting policies generally differ as well. The Bradley–Terry assumption, paired data, and the fixed reference policy can also be replaced; Appendix F offers optional reading on several such objectives.

## 14.3 What does the DPO gradient change?

Given the loss, where does it push the policy? For one pair, let $`z=\beta h_\theta`$. Then

```math
\ell_{\mathrm{DPO}}=-\log\sigma(z),\qquad
\frac{d\ell}{dz}=-\sigma(-z).
```

The reference policy is frozen, so the gradient comes only from the current policy:

```math
\nabla_\theta\ell_{\mathrm{DPO}}
=-\beta\sigma(-\beta h_\theta)
\left[
\nabla_\theta\log\pi_\theta(y_w\mid x)
-\nabla_\theta\log\pi_\theta(y_l\mid x)
\right].
\qquad\text{(14.7)}
```

The direction is clear: the update raises the log ratio of the preferred response relative to that of the dispreferred response. The coefficient in front determines the strength. A pair that the model does not yet order correctly receives a larger coefficient, and a pair with an already large margin receives a smaller one.

The complete response log probability is still a sum:

```math
\log\pi_\theta(y\mid x)
=\sum_{t=1}^{T}\log\pi_\theta(a_t\mid s_t).
\qquad\text{(14.8)}
```

The original DPO derivation uses this sum; replacing it with an average gives a different objective. Appendix F discusses methods that deliberately normalize by length.

### 14.3.1 A preference pair that can be checked by hand

Again use the reference probabilities $`(0.5,0.25,0.25)`$, with the comparison $`y_A\succ y_C`$: `3+4 =7 EOS`, which gives the answer, is preferred to `3+4 EOS`, which does not. When the current policy equals the reference, $`h_\theta=0`$ and the loss is $`\log2\approx0.693147`$.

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

The partial derivatives with respect to the two response log probabilities are $`-1/3`$ and $`+1/3`$. Gradient descent continues to widen the margin.

**A relative margin does not determine absolute probabilities.** Consider another policy, $`(0.4,0.5,0.1)`$. It also satisfies

```math
\log\frac{0.4}{0.5}-\log\frac{0.1}{0.25}=\log2.
```

Its loss on this pair is identical, yet the preferred response probability has fallen from $`0.5`$ to $`0.4`$. The unpaired response, `4+3 =7 EOS`, has gained probability.

One preference margin therefore does not pin down the full distribution. Where training actually goes also depends on parameter sharing, other prompts, unobserved responses, and data coverage. The supervised anchor in Section 14.5 addresses exactly this point.

### 14.3.2 Two roles for $`\beta`$

In the ideal closed-form relation, $`\beta`$ controls the reward–reference-KL tradeoff. In actual optimization, it also appears in the sigmoid's input and in the gradient coefficient, where it determines when a sample saturates and how large each step is. Does a larger $`\beta`$ then move the model farther from the reference, or keep it closer? The factor $`\beta`$ in front of (14.7) suggests farther.

Let us compute a case with two ways of answering the same problem: the first explains the working before giving the answer, and the second gives only the answer. The reference uses each with equal probability, and people asked to compare them repeatedly prefer the first with probability $`q=0.8`$. Write the policy probability of the first as $`p=\sigma(\theta)`$, so the log-ratio difference is $`h=\theta`$. The population loss in Section 14.2.3 has

```math
\theta^*=\frac{\log4}{\beta},\qquad
p^*=\sigma\!\left(\frac{\log4}{\beta}\right),\qquad
-C'(0)=0.3\beta.
```

| $`\beta`$ | Initial update $`-C'(0)`$ | Optimal probability of the first way $`p^*`$ |
|---:|---:|---:|
| 0.5 | 0.15 | $`16/17\approx0.9412`$ |
| 1 | 0.30 | $`0.8`$ |
| 2 | 0.60 | $`2/3\approx0.6667`$ |

Starting from the reference with the same learning rate, a larger $`\beta`$ gives a longer first step, yet its population optimum is closer to the uniform reference. The size of the first gradient and the location of the optimum are two different things. The value of $`\beta`$ alone therefore does not tell us how far the model will be from the reference after finitely many steps.

## 14.4 Algorithm and implementation

In code, DPO looks much like ordinary supervised training: read a pair, compute four log probabilities, and evaluate the loss.

### Algorithm 14.1: Original DPO on a fixed preference dataset

```text
Inputs: preference data D_pref, trainable policy πθ,
        frozen reference policy π_ref, coefficient β > 0,
        learning rate α_θ.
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
     d. L ← mean(softplus(-β(u_w-u_l))),
        where softplus(v) = log(1+e^v), that is, -logσ(-v).
     e. θ ← θ - α_θ∇θL.
        Reference probabilities and dataset entries are detached.
3. Select checkpoints using independent generation and evaluation,
   not training preference accuracy alone.
```

Teacher forcing here means evaluating each next-token probability on the supplied response prefix. It does not require generating the response again. Steps 1 and 2 insist on consistency because a changed chat template, truncation rule, or EOS convention can change the event whose probability is computed, even when the displayed text appears unchanged.

Step 3 insists on independent evaluation because a low loss does not mean good generation, for three reasons.

- Preferences may be cyclic: A beats B, B beats C, and C beats A. This violates the scalar Bradley–Terry assumption; Appendix F.3 discusses what to do then.
- A pair is often labeled only once, so its outcome in the data is deterministic. After the model has ordered all such pairs correctly, a wider margin still lowers the loss a little. The margins keep growing, and the constraint from the reference policy becomes weaker and weaker [2].
- The data are fixed. The loss tells us whether the model can tell good old responses from bad ones, not how good its own new responses are. In the experiments of Tang et al., policies trained offline were better at pairwise classification but generated worse responses [5].

## 14.5 A deployed DPO recipe: Selection, anchoring, and fresh data

The analysis so far leaves two gaps: a relative margin does not control the preferred response's absolute probability, and fixed data cannot follow a changing policy. How does an actual recipe handle them? Llama 3 is a concrete example. In each round, a reward model selects high-scoring responses, which are used together with other data for SFT, and DPO follows. There are six such rounds, and each collects new data [6]. The report adds that the authors also tried PPO. For large models they found that DPO needed less compute and performed better, especially on benchmarks of instruction following [6].

Consider the change to the loss first. Llama 3 modifies the DPO loss in two ways [6]. The first is to mask formatting tokens, the special tokens that mark the beginning and end of a message. Without the mask, the authors observed that the model might repeat itself at the end of a response or terminate abruptly. They conjecture that the cause is a conflict: the same tokens appear in both the preferred and the dispreferred response, so the loss asks for their probabilities to go up and down at once. The second is to add a negative log-likelihood (NLL) term for the preferred response, with the aim of keeping its probability from falling.

Now write both changes into a formula. Let $`M_t`$ be the response mask, equal to 1 at scored positions and 0 at masked ones, and write $`\ell_M(y)=\sum_t M_t\log\pi_\theta(a_t\mid s_t)`$. Define the reference score with the same mask. With a supervised term added, the objective can be written

```math
L_{\mathrm{pair+anchor}}
=-\log\sigma\!\left(\beta\left[
\ell_M(y_w)-\ell_{M,\mathrm{ref}}(y_w)
-\ell_M(y_l)+\ell_{M,\mathrm{ref}}(y_l)\right]\right)
+\alpha[-\ell_M(y_w)].
\qquad\text{(14.9)}
```

A common mask keeps the example simple; an implementation can also use a separate mask for each term.

The extra term directly encourages fitting the preferred response. Does it close the gap found in Section 14.3.1? Return to the two distributions there, assume every response position is included, and choose $`\alpha=0.2`$. Their DPO term is equal, but their anchor terms are $`-0.2\log0.6\approx0.1022`$ and $`-0.2\log0.4\approx0.1833`$. The combined loss now favors the distribution with the higher preferred-response probability. This compares two fixed distributions. Neural-network parameters are shared, so after a single update the probability of an individual preferred response can still fall.

The published Llama 3 NLL coefficient is indeed 0.2, and its $`\beta`$ for DPO is 0.1 [6]. The same 0.2 can have very different effects, however, depending on how the losses of individual tokens are combined into one NLL number. If they are summed, as in $`\ell_M`$, a response of 300 tokens contributes a sum of 300 terms. If they are averaged, the term is only $`1/300`$ as large, and the supervision is much weaker. (In code, this is the choice between `sum` and `mean` for the `reduction` argument.) Before copying a published coefficient, we should therefore check whether the loss is summed or averaged and which positions are masked. The mask also affects the theory. Excluding generated formatting or termination tokens from $`\ell_M`$ makes it a masked score rather than the full response log probability in (14.8). The reparameterization argument of Section 14.2 therefore does not carry over unchanged.

Now consider refreshing the data. For DPO, Llama 3 mainly uses the most recent batches of preference data. Their responses come from the best models of the preceding rounds and are therefore closer to the policy being optimized [6]. Put into a loop, the steps look roughly as follows.

### Algorithm 14.2: Teaching loop inspired by iterative model recipes

```text
1. Save a copy of the current model for generating candidates.
2. Obtain fresh prompts, sampled responses, and comparison judgments.
3. Use selected high-quality responses for SFT where required.
4. Choose the reference policy and initialize the policy to be trained.
5. Fit the preference pairs with (14.9); α = 0 removes the supervised
   term. Treat candidates and labels as fixed data and do not
   differentiate through them.
6. Evaluate new generations independently before refreshing the data.
```

Models differ in reference policy, optimizer schedule, and data mixture; this loop keeps only the common data flow. The DPO update itself does not call a reward model, but step 3 may still use one to rank SFT candidates. Fresh data narrow the gap to current generations. Judge bias and selection effects remain, which is why step 6 evaluates independently. Chapter 21 studies the distribution induced by response selection.

## 14.6 Online and iterative preference optimization

A fixed dataset may omit responses the current policy would produce; Llama 3 responds by collecting data iteratively [6]. The idea can be taken further: let the current policy repeatedly generate candidates, obtain comparisons, and fit the refreshed data. At every step of Online AI Feedback (OAIF), the current policy generates two responses and another language model judges which is better [3]. In Self-Rewarding Language Models, the model scores its own responses. The resulting preference data are used for one round of DPO, and the updated model starts the next round [4].

### Algorithm 14.3: Teaching online DPO with a fixed reference

```text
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

The comparator can be a human, another language model, a reward model, or a procedure involving program verification. Changing the comparator changes the source of the labels; the DPO loss keeps its form. Whether the feedback is reliable and exploration adequate must be checked separately.

### 14.6.1 Online sampling is not the same as a policy gradient

The responses come from the current policy, so is this a policy gradient? Let $`\ell_\theta`$ be a preference loss. If we define the objective as

```math
F(\theta)
=\mathbb E_{y_1,y_2\sim\pi_\theta}[\ell_\theta(y_1,y_2)],
```

then the sampling distribution also depends on the parameters, and the full derivative generally has two parts:

```math
\nabla F
=\mathbb E\left[
\nabla_\theta\ell_\theta
+\ell_\theta\left(
\nabla_\theta\log\pi_\theta(y_1)
+\nabla_\theta\log\pi_\theta(y_2)
\right)
\right].
\qquad\text{(14.10)}
```

Here the input is suppressed, the candidate responses are assumed conditionally independent given the input, and the comparator's conditional distribution is held fixed. If it is stochastic, the expectation includes its labels as well.

Practical online DPO often stops gradients through candidate generation and labeling and retains only $`\nabla_\theta\ell_\theta`$. OAIF explicitly specifies this choice [3]. It is an iterative procedure that resamples and then fits the current comparisons. In general it is neither an unbiased estimator of the full derivative in (14.10) nor a REINFORCE update. When comparing two algorithms, we should therefore look separately at their sampling distributions, fitted losses, and gradient paths.

### 14.6.2 Fixed and updated reference policies

Iteration also requires a decision about the reference policy. With one fixed $`\pi_{\mathrm{ref}}`$, the objective retains its meaning across rounds; OAIF, for example, always uses the SFT model as its reference [3]. Replacing the reference after every round with the preceding policy creates a sequence of local-reference objectives. Small changes at each stage can accumulate into a large overall change. Both are called “iterative DPO,” so check which one a paper means.

The feedback model may change too. A rising score can then mean a better policy or a changed criterion, and the two are hardest to separate when a model scores itself. Independent held-out evaluation, external verifiable tasks, and a fixed comparator help tell them apart.

## 14.7 Choosing an objective to study or implement

We have seen several options: original DPO, a supervised term, refreshed data, and online sampling. Which should we try first on a given task? The table below starts from the situation at hand.

| Situation | What to try first | How to check the effect |
|---|---|---|
| Human comparisons are available, quality is hard to express as a program, and repeated sampling is unwelcome | Original DPO, Algorithm 14.1 | Let the models before and after training answer the same new questions, and have people or an independent judge compare the answers |
| After training, the probability of the preferred responses themselves has fallen, or responses keep repeating at the end | Add the NLL of the preferred response and mask formatting tokens, (14.9) | See whether the log probability of the preferred responses recovers and whether responses end normally |
| After several rounds, the model's responses no longer resemble the old data | Generate and compare again with the current model, Algorithm 14.2 or 14.3 | Compare the models before and after the data change on the same new questions |
| A program can decide right from wrong, as in a mathematics problem with a known answer or code with tests | Train the policy directly with rewards, Chapters 13 and 15 | Look at the accuracy or the test pass rate |
| There are no pairs, only approval or disapproval of single responses | KTO, Appendix F.2 | Same as the first row |

When two objectives are compared, the initial model, prompts, feedback data, and compute should be the same where possible. If the data and the loss change together, we cannot tell which one produced the effect. The comparison of online and offline alignment by Tang et al. is a controlled experiment of this kind [5]. These options can also be used one after another. The sequence that Meta published for Llama 4, for example, is lightweight SFT, online RL, and then lightweight DPO, which handles corner cases in response quality [7].

## 14.8 Summary

This chapter introduced direct preference optimization (DPO), which updates a policy from comparison data without fitting a separate reward model. The contents are summarized as follows.

- Section 14.1 raised the question. When comparison data are already available, can we skip the stages of fitting a reward and generating new responses? The idea is to relate a reward to its optimal policy and then use the policy to represent the reward.
- Section 14.2 derived the DPO loss. Subtracting the rewards of two responses to the same input cancels the partition function, which cannot be computed, so the preference likelihood can be written directly in terms of the policy. Theorem 14.1 gave the conditions under which DPO is equivalent to the KL-regularized objective: preferences follow the Bradley–Terry model, the comparison graph is connected, and the policy model can represent the optimal policy. Actual training satisfies them only approximately.
- Section 14.3 analyzed the gradient. An update raises the log ratio of the preferred response relative to the dispreferred one, and pairs not yet ordered correctly receive a larger coefficient. The most important point is that a relative margin does not determine absolute probabilities, which is why a supervised anchor was added later. We also saw that a larger $`\beta`$ gives a larger initial gradient but an optimum closer to the reference policy.
- Section 14.4 gave the algorithm for a fixed dataset. In code it resembles ordinary supervised training, but the conventions for templates, truncation, and EOS must be consistent, and newly generated responses must be evaluated independently.
- Section 14.5 used Llama 3 to show how an actual recipe fills the two gaps left by the analysis. The supervised term encourages a higher absolute probability of the preferred response, and data refreshed in every round keep up with the changing policy.
- Section 14.6 discussed online and iterative variants. Although the responses come from the current policy, gradients through sampling are usually stopped, so the update is generally not a policy gradient. Whether the reference policy is fixed or replaced in every round also changes the meaning of the objective.
- Section 14.7 suggested which option to try first, given the data and feedback at hand. When a program can decide right from wrong, training the policy with rewards is the more direct choice.

DPO starts from the regularized optimal policy of Chapter 12. It uses feedback differently from the PPO of Chapter 13, and the two can also be used one after the other in a training pipeline. The next chapter returns to policy gradients driven by rewards and asks how to construct an update without training a value model.

## 14.9 Questions and answers

**Q: Is DPO reinforcement learning?**

That depends on the definition. It has a precise mathematical connection to KL-regularized reward maximization and is often discussed within a broad RLHF or preference-alignment framework. Original DPO trains directly on fixed comparisons without the online rollout-and-policy-gradient loop of REINFORCE or PPO. Describing its objective, data, and update is more informative than assigning a label alone.

**Q: Does removing a separate reward model remove reward overoptimization?**

No. Implicit rewards and preference losses still reflect finite samples, distribution shift, and incorrect labels. Removing a network does not remove the statistical assumptions of preference modeling.

**Q: Does online DPO replace PPO?**

The methods use different feedback and update mechanisms. Verifiable rewards, costly comparisons, multi-turn environments, and sampling budgets affect the choice. The answer depends on the task. The finding in Section 14.5 that DPO worked better than PPO for Llama 3 was obtained on human preference data. For reasoning tasks with verifiable answers, the policy gradient methods from Chapter 15 onward are more common.

**Q: Can SFT and preference optimization be combined?**

Yes. Llama 3 adds a preferred-response NLL during DPO [6]. Section 14.5 shows how that term supplies information absent from a single relative margin. The effect then comes from both terms together and should not be credited to DPO alone.

## 14.10 Exercises and solutions

### Exercise 14.1: Cancellation of the partition function

Let $`R(y_A)=2`$, $`R(y_B)=1`$, and $`\beta=1`$. Using the optimal policy from Chapter 12, evaluate

```math
\log\frac{\pi^*(y_A)}{\pi_{\mathrm{ref}}(y_A)}
-\log\frac{\pi^*(y_B)}{\pi_{\mathrm{ref}}(y_B)}.
```

**Solution.** The terms are $`2-\log Z`$ and $`1-\log Z`$, so their difference is 1 and the comparison probability is $`\sigma(1)`$. Computing the difference does not require enumerating other responses or evaluating $`Z`$.

### Exercise 14.2: Preference order and the full distribution

Reference probabilities are $`(0.5,0.25,0.25)`$. Why do $`(0.6,0.25,0.15)`$ and $`(0.4,0.5,0.1)`$ have equal DPO loss on one sample $`y_A\succ y_C`$?

**Solution.** Both policies have $`\pi(y_A)/\pi(y_C)=4`$, while the reference ratio is 2. Thus $`h=\log2`$ for both. One relative ratio does not determine the entire three-response distribution.

### Exercise 14.3: Masked scores and response probabilities

Suppose a generated EOS contributes $`\log\pi_\theta(\mathrm{EOS}\mid s)`$ to the complete-response log probability. If that term is removed from a DPO score, can the score still be substituted unchanged into the probability identity (14.2)?

**Solution.** No. The remaining sum omits a generated action probability. It can serve as a training score, but generally is not the log probability of the original complete-response event. Equivalence must be analyzed anew for the modified objective.

### Exercise 14.4: Complete probability and geometric mean

Two responses have lengths 2 and 4, with every conditional token probability equal to $`0.5`$. Find their complete-response probabilities and the geometric means of their token probabilities. Do equal geometric means imply equal probabilities of generating the two responses?

**Solution.** No. The complete probabilities are $`0.25`$ and $`0.0625`$, while both geometric means are $`0.5`$. Length normalization removes the difference in probability that comes from length.

### Exercise 14.5: The gradient of online sampling

Responses are sampled from the current policy. Why does backpropagating only through the preference loss still not give $`\nabla F`$?

**Solution.** The sampling distribution also depends on the parameters. Its derivative contributes the score-function terms in (14.10). Stopping gradients through sampling defines a different update rule that requires its own analysis.

### Exercise 14.6: A supervised anchor for the preferred response

Use the two policies in Exercise 14.2 and add $`-\alpha\log\pi_\theta(y_A\mid x)`$ to their equal DPO losses. Which is preferred for any $`\alpha>0`$? Can we conclude that the next neural-network gradient step will raise the probability of $`y_A`$?

**Solution.** The policy assigning $`0.6`$ to $`y_A`$ has a smaller anchor loss and is therefore preferred. The comparison is between two fixed distributions. An actual update is also affected by shared parameters, other pairs, and finite step sizes, so we cannot conclude that the probability of every preferred response will rise.

## References

1. Rafailov et al. *Direct Preference Optimization: Your Language Model is Secretly a Reward Model*. NeurIPS 2023; checked version: arXiv v3, 29 July 2024. Sections 3–5 and Appendices A.1–A.3; equations (4)–(7) give the reward parameterization and loss, and the unnumbered display following equation (7) gives the gradient. Appendix A.4 of this version contains sign inconsistencies; the gradient here agrees with Section 4. [Paper](https://arxiv.org/html/2305.18290v3) · [Same-version PDF](https://arxiv.org/pdf/2305.18290v3).
2. Azar et al. *A General Theoretical Paradigm to Understand Learning from Human Preferences*. First released in 2023; AISTATS 2024; checked version: arXiv v2, 22 November 2023. Sections 4–5. [Paper](https://arxiv.org/html/2310.12036v2).
3. Guo et al. *Direct Language Model Alignment from Online AI Feedback*. 2024; checked version: arXiv v2, 29 February 2024. Section 3 and Algorithm 1 explicitly stop gradients through sampling and annotation. [Paper](https://arxiv.org/html/2402.04792v2).
4. Yuan et al. *Self-Rewarding Language Models*. First released in 2024; checked version: arXiv v3, 28 March 2025. Sections 2.2–2.4: feedback construction and iterative training. [Paper](https://arxiv.org/html/2401.10020v3).
5. Tang et al. *Understanding the performance gap between online and offline alignment algorithms*. 2024; checked version: arXiv v1. Sections 5 and 6 analyze classification, generation, and sampling distributions. [Paper](https://arxiv.org/html/2405.08448v1).
6. Grattafiori et al. *The Llama 3 Herd of Models*. 2024; checked version: arXiv v3. Sections 4.1.2–4.1.6 document SFT after rejection sampling, DPO with formatting-token masks and preferred-response NLL, its comparison with PPO, and iterative data collection. [Official report](https://arxiv.org/html/2407.21783v3).
7. Meta. *The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation*. 2025. “Post-training our new models” gives the SFT–online-RL–DPO stage order. [Official article](https://ai.meta.com/blog/llama-4-multimodal-intelligence/).

The numerical values in this chapter's examples are teaching constructions.

---

[Previous: From Advantage Estimation to PPO and RLHF](13-ppo-rlhf.md) · [Contents](../README.md) · [Next: From REINFORCE to RLOO and GRPO](15-reinforce-rloo-grpo.md)
