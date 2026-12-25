# Appendix G: Optional — Learning Signals without Reference Answers

Chapters 17 and 18 had problems and a verification rule to work with. Can RL still be used when there are problems but no answers? What if there are no problems either? This appendix looks at two approaches: rewarding agreement among repeated answers of one model, and letting the model propose its own problems. The mixed-group probability and the difficulty bands come from Section 18.2.

## G.1 Replacing the reference answer with a majority vote

Sample $`K`$ responses to one problem and use the most frequent answer as a provisional label. Responses that agree with it score 1 and the others score 0. TTRL uses this reward [1]:

```math
r_i=\mathbf1\{\mathrm{ans}(y_i)=\mathrm{ans}_{\mathrm{maj}}\}.
\qquad\text{(G.1)}
```

In the calculations below, a tie is broken by choosing one of the tied answers at random.

Does this reward push the policy toward the correct answer? Take the simplest case: $`K=3`$, only two possible answers, independent samples, and probability $`p`$ of being right. A right response scores 1 whenever at least one of the other two is also right, which has probability $`1-(1-p)^2`$. By the same argument, a wrong response scores 1 with probability $`1-p^2`$. Subtracting,

```math
\mathbb E[r\mid\text{right}]-\mathbb E[r\mid\text{wrong}]
=\left[1-(1-p)^2\right]-\left[1-p^2\right]=2p-1.
\qquad\text{(G.2)}
```

If the policy is right more than half of the time, the correct answer scores higher and training makes the policy more accurate. If it is right less than half of the time, training makes it less accurate. The reward never sees a reference answer. It rewards agreement with the majority, and whether the majority is right depends entirely on how good the model already was.

### Example G.1: The same 40% accuracy, two outcomes

With more than two possible answers, the correct one does not need a majority; it only needs to be more common than each of the others. For $`K=3`$, enumeration shows that the expected reward of answer $`j`$ is $`\tfrac43p_j-\tfrac13p_j^2`$ plus a term that does not depend on $`j`$, and this increases with $`p_j`$ on $`0\le p_j\le1`$. The way errors are distributed therefore matters. Suppose two problems are both answered correctly with probability $`0.4`$. On one, all errors give the same answer; on the other, they are spread evenly over three answers. Give each answer its own logit, take $`\eta=1`$, and train with the exact gradient for 100 steps:

| Distribution of wrong answers | Expected reward when right | Expected reward when wrong | Probability that the voted label is right | Accuracy after 100 steps |
|---|---:|---:|---:|---:|
| Concentrated: $`0.6`$ | $`0.640`$ | $`0.840`$ | $`0.352`$ | $`0.006`$ |
| Scattered: $`0.2,0.2,0.2`$ | $`0.720`$ | $`0.493`$ | $`0.448`$ | $`0.991`$ |

The two problems start equally well and end in opposite places.

Which row do real data resemble? The TTRL authors trained Qwen2.5-Math-7B on AIME 2024 using the problems without their answers, and single-attempt accuracy rose from 12.9% to 40.2%. They found that only about 37% of the initial voted labels were correct, yet about 92% of the resulting rewards were [1]. This is close to the second row. The base model's wrong answers were scattered, so even when the vote picked a wrong label, the other wrong responses still scored 0, and those zeros were deserved. The gain does depend on difficulty: when the authors trained a 1.5B model on MATH-500 separately by difficulty level, harder levels improved less [1]. If a model keeps making the same mistake on some type of problem, it falls into the first row.

Two further points deserve attention. The problems used for training here are the evaluation problems themselves, so the result shows how much the model improved on this set; performance on other problems must be measured separately. Moreover, with only two answers, (G.2) always pushes $`p`$ away from $`1/2`$, so the entropy of the answer can only fall and the difficulty of Section 18.3 arrives sooner.

## G.2 Letting the model propose its own problems

If the problems must also be created, two questions come first. Who decides the answer, and which problems are worth proposing?

In Absolute Zero, one model alternates between proposing and solving [2]. The problems are small programs: given a program and an input, find the output; given a program and an output, find an input that works; given several input–output pairs, write the program. A code executor determines the answer by running the code, without any vote, so the first question has a reliable basis.

A reward answers the second. Let the solver make $`n`$ attempts and let $`\bar s`$ be the fraction that succeed. The proposer receives

```math
r_{\mathrm{propose}}=
\begin{cases}
0,&\bar s\in\{0,1\},\\
1-\bar s,&\text{otherwise}.
\end{cases}
\qquad\text{(G.3)}
```

If every attempt succeeds, the problem is too easy. If every attempt fails, it may have no solution. Neither earns anything, which is the mixed-group condition of Section 18.2.1. Between the two, harder problems earn more. Suppose each attempt succeeds independently with probability $`p`$. The expectation of $`1-\bar s`$ is $`1-p`$; removing the score of 1 that total failure would otherwise receive gives

```math
\mathbb E[r_{\mathrm{propose}}]=(1-p)-(1-p)^n.
\qquad\text{(G.4)}
```

Compare the three difficulty bands of Section 18.2.3 with $`n=4`$:

| Band | Success probability $`p`$ | Mixed-group probability | Expected proposer reward |
|---|---:|---:|---:|
| One-step mental arithmetic | $`0.80`$ | $`0.5888`$ | $`0.1984`$ |
| Two-step word problem | $`0.30`$ | $`0.7518`$ | $`0.4599`$ |
| Multi-step competition problem | $`0.01`$ | $`0.0394`$ | $`0.0294`$ |

Both columns rank the middle band first, but they separate the other two differently. The mixed-group probability peaks at $`p=1/2`$, while the proposer reward peaks at $`p=1-n^{-1/(n-1)}`$. That is about $`0.37`$ for $`n=4`$ and about $`0.26`$ for the paper's $`n=8`$. The proposer thus favors problems somewhat harder than those solved half of the time, while problems that are far too hard earn little because all attempts usually fail.

This reward measures difficulty alone. The executor must check that a problem is valid and that the same input always gives the same output. Whether problems repeat, and whether they are useful, must be tracked separately, and an external evaluation set must confirm that ability has improved. The authors also report that, when training Llama-3.1-8B, the chain of thought occasionally contained concerning statements, so such training still needs supervision [2].

## G.3 Questions and answers

**Q: The majority-vote reward keeps rising. Does that show the model is improving?**

No. It measures how much the responses agree. If the policy concentrates on one wrong answer, the reward also rises to 1. Keep at least a small set of problems with reference answers and measure true accuracy on it regularly. It also helps to look at the initial model's answer distribution first: if the most common answer is often wrong, voting is not a suitable reward.

## G.4 Exercises and solutions

### Exercise G.1: More votes

In the two-answer case of Section G.1, increase $`K`$ from 3 to 5. When the probability of being right is $`p=0.4`$, what are the expected rewards of right and wrong responses? Can more samples correct a wrong majority?

**Solution.** A right response scores 1 when at least two of the other four are right, with probability $`1-0.6^4-4(0.4)(0.6)^3=0.5248`$. A wrong response scores 1 with probability $`1-0.4^4-4(0.6)(0.4)^3=0.8208`$. The difference is $`-0.296`$, larger in size than $`2p-1=-0.2`$ at $`K=3`$. More samples let the vote identify the policy's most frequent answer more reliably. If that answer is wrong, the policy only goes wrong faster.

### Exercise G.2: How hard a problem does the proposer prefer?

Use (G.4) to derive the success probability that maximizes the expected reward. What is it for $`n=2`$ and $`n=8`$? Why does the preference move toward harder problems as $`n`$ grows?

**Solution.** Let $`q=1-p`$. Setting the derivative of $`q-q^n`$ to zero gives $`nq^{n-1}=1`$, so $`p=1-n^{-1/(n-1)}`$. For $`n=2`$ the expected reward is $`p(1-p)`$, which peaks at $`p=0.5`$; for $`n=8`$ the maximizer is about $`0.257`$. With more attempts, a hard problem has a better chance of being solved at least once, so it is less often treated as possibly unsolvable and given zero.

## References

The examples in this appendix are teaching constructions.

1. Zuo et al. *TTRL: Test-Time Reinforcement Learning*. NeurIPS 2025; checked version: arXiv:2504.16084v3, 30 June 2025, Sections 2.2, 3.2, and 4.2–4.3. Majority-vote rewards, AIME 2024 results, the accuracy of labels and rewards, and gains by difficulty. [Conference page](https://neurips.cc/virtual/2025/poster/117645); [checked paper version](https://arxiv.org/html/2504.16084v3).
2. Zhao et al. *Absolute Zero: Reinforced Self-play Reasoning with Zero Data*. arXiv:2505.03335v3, 16 October 2025, Section 3, Equations (4)–(5), and Table 3. Proposer reward, three types of program problems, and executor verification. [Checked paper version](https://arxiv.org/html/2505.03335v3).

---

[Contents](../README.md) · [Back to Chapter 18](../chapters/18-exploration-entropy-and-reward-hacking.md)
