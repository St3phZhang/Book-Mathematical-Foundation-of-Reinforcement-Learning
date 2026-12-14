#!/usr/bin/env python3
"""Reproduce the new finite examples from the bilingual pedagogy revision.

Independent arithmetic, enumeration, and finite differences; standard library
only. These checks do not train a language model or prove general theorems.
"""
from __future__ import annotations
import argparse
import itertools
import json
import math
from pathlib import Path


def kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a)


def close(a, b, tol=1e-9):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = []

    def record(name, actual, expected, **extra):
        records.append({"name": name, "actual": actual, "expected": expected,
                        "passed": close(actual, expected), **extra})

    p, q = [0.6, 0.25, 0.15], [0.5, 0.25, 0.25]
    record("response_KL_equals_prefix_visit_weighted_KL", kl(p, q),
           0.75 * kl([0.8, 0.2], [2 / 3, 1 / 3]))

    probabilities, rewards, scores = [0.5, 0.25, 0.25], [2, 1, 0], [0.25, -0.75, 0.25]
    exact = sum(a * r * u for a, r, u in zip(probabilities, rewards, scores))
    mc = sum(a * (r - 1.25) * u for a, r, u in zip(probabilities, rewards, scores))
    td = 0.75 * (2 - 1.25) * 0.25 + 0.25 * (1 - 1.25) * -0.75
    record("complete_return_cancels_bootstrap_error", mc, exact, biased_TD=td)
    record("TD_counterexample", td, 0.1875, true_gradient=exact)

    z, h = math.log(4), 1e-6
    sigmoid = lambda t: 1 / (1 + math.exp(-t))
    def f(t):
        a = sigmoid(t)
        return kl([a, 1 - a], [0.5, 0.5])
    fd = (f(z + h) - f(z - h)) / (2 * h)
    p, ref, mu, u = [0.8, 0.2], [0.5, 0.5], [0.6, 0.4], [0.2, -0.8]
    weighted_derivative = sum(m * (a / m) * math.log(a / b) * score
                              for a, b, m, score in zip(p, ref, mu, u))
    stopped_derivative = sum(m * (a / m) * (1 - b / a) * score
                             for a, b, m, score in zip(p, ref, mu, u))
    record("differentiate_the_KL_importance_ratio", weighted_derivative, fd,
           incorrectly_stopped_ratio=stopped_derivative)

    # Each IID proposal is rejected, retained type A, or retained type B.
    # Enumerate all histories, average actual retained groups, skip empty ones.
    proposal_p = [0.5, 0.25, 0.25]
    gradient = {1: [0.8, 0.0], 2: [0.0, 2.4]}
    maximum, acceptance = 3, 0.5
    expected = [0.0, 0.0]
    for history in itertools.product(range(3), repeat=maximum):
        weight = math.prod(proposal_p[i] for i in history)
        kept = [gradient[i] for i in history if i]
        if kept:
            for d in range(2):
                expected[d] += weight * sum(g[d] for g in kept) / len(kept)
    formula = [(1 - (1 - acceptance) ** maximum) * x for x in [0.4, 1.2]]
    record("finite_proposal_cap_preserves_retained_conditional_mean", expected, formula,
           empty_probability=(1 - acceptance) ** maximum)

    old, reward, accepted = [0.5, 0.25, 0.25], [1, 1, 0], [2 / 3, 1 / 3, 0]
    rate = sum(a * r for a, r in zip(old, reward))
    policy_gradient = [a * (r - rate) for a, r in zip(old, reward)]
    accepted_gradient = [a - b for a, b in zip(accepted, old)]
    record("accepted_likelihood_gradient_scale", accepted_gradient,
           [g / rate for g in policy_gradient])

    # Independently evaluate the log-acceptance lower-bound gap at a new policy.
    current = [0.4, 0.4, 0.2]
    new_rate = sum(a * r for a, r in zip(current, reward))
    posterior = [a * r / new_rate for a, r in zip(current, reward)]
    bound = sum(a * (math.log(b) - math.log(a))
                for a, b in zip(accepted, current) if a)
    record("EM_lower_bound_gap_is_KL", math.log(new_rate) - bound, kl(accepted, posterior))

    preference_reward = [2, 1, 0]
    mean = sum(a * r for a, r in zip(old, preference_reward))
    rl = [a * (r - mean) for a, r in zip(old, preference_reward)]
    dpo = [0.0, 0.0, 0.0]
    pairs = list(itertools.combinations(range(3), 2))
    for i, j in pairs:
        scale = (sigmoid(preference_reward[i] - preference_reward[j]) - 0.5) / len(pairs)
        dpo[i] += scale
        dpo[j] -= scale
    record("first_RL_ascent_direction", rl, [0.375, -0.0625, -0.3125])
    record("first_population_DPO_descent_direction", dpo,
           [0.2039518855359618, 0.0, -0.2039518855359618])

    report = {"scope": "New finite teaching examples, not full LLM training",
              "checks": records, "count": len(records),
              "passed": all(r["passed"] for r in records)}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(not report["passed"])


if __name__ == "__main__":
    main()
