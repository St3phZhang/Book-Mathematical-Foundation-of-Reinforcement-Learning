#!/usr/bin/env python3
"""Independently enumerate the finite examples added in the December recheck.

Standard library only. These checks verify stated finite-model identities, not
the performance of a language-model training implementation.
"""
from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction as F
from itertools import product
from pathlib import Path


def close(a, b, tolerance=1e-8):
    assert abs(float(a) - float(b)) < tolerance, (a, b)


def run():
    results = {}

    # Ch13: enumerate complete paths, rather than assuming the telescoping result.
    old = [F(1, 2), F(1, 4), F(1, 4)]
    new = [F(1, 2), F(7, 20), F(3, 20)]
    rewards = [F(2), F(1), F(0)]
    old_value = sum(p * r for p, r in zip(old, rewards))
    prefix_values = [[old_value, F(4, 3), F(2), F(0)],
                     [old_value, F(1), F(1), F(0)],
                     [old_value, F(4, 3), F(0), F(0)]]
    path_advantages = []
    for r, values in zip(rewards, prefix_values):
        transition_rewards = [F(0), F(0), r]
        path_advantages.append(sum(transition_rewards[t] + values[t + 1] - values[t]
                                   for t in range(3)))
    delta = sum(p * r for p, r in zip(new, rewards)) - old_value
    advantage_mean = sum(p * a for p, a in zip(new, path_advantages))
    assert delta == advantage_mean == F(1, 10)
    results["performance_difference"] = {"difference": str(delta),
        "expected_old_advantage_sum": str(advantage_mean)}

    # Ch14: finite differences of the population comparison likelihood.
    beta_rows = []
    for beta, optimum in [(0.5, 16 / 17), (1, 0.8), (2, 2 / 3)]:
        sigmoid = lambda z: 1 / (1 + math.exp(-z))
        loss = lambda z: -0.8 * math.log(sigmoid(beta * z)) - 0.2 * math.log(1 - sigmoid(beta * z))
        h = 1e-5
        derivative = (loss(h) - loss(-h)) / (2 * h)
        theta_star = math.log(4) / beta
        close(-derivative, 0.3 * beta)
        close(sigmoid(theta_star), optimum)
        close((loss(theta_star + h) - loss(theta_star - h)) / (2 * h), 0)
        beta_rows.append({"beta": beta, "initial_descent": -derivative,
                          "optimal_probability": optimum})
    results["dpo_beta"] = beta_rows

    # Ch14: a nonuniform sampling law and cyclic, complementary preferences.
    mu = [F(1, 5), F(1, 2), F(3, 10)]
    preference = [[F(1, 2), F(7, 10), F(1, 5)],
                  [F(3, 10), F(1, 2), F(4, 5)],
                  [F(4, 5), F(1, 5), F(1, 2)]]
    f = [F(-2, 5), F(7, 10), F(1, 5)]
    g = [sum(mu[j] * preference[i][j] for j in range(3)) for i in range(3)]
    observed_cross = sum(mu[i] * mu[j] * (f[i] - f[j]) * preference[i][j]
                         for i, j in product(range(3), repeat=2))
    population_cross = sum(mu[i] * mu[j] * (f[i] - f[j]) * (g[i] - g[j])
                           for i, j in product(range(3), repeat=2))
    covariance = sum(mu[i] * f[i] * g[i] for i in range(3)) - sum(mu[i] * f[i] for i in range(3)) * sum(mu[i] * g[i] for i in range(3))
    assert observed_cross == population_cross == 2 * covariance
    results["ipo_cross_term"] = {"observed": str(observed_cross),
                                 "population": str(population_cross)}

    # Ch15: all nine ordered groups, including ties; epsilon tends to zero.
    exact = [old[j] * (rewards[j] - old_value) for j in range(3)]
    rloo, standardized = [F(0)] * 3, [F(0)] * 3
    for i, j in product(range(3), repeat=2):
        probability = old[i] * old[j]
        difference = rewards[i] - rewards[j]
        sign = (difference > 0) - (difference < 0)
        for d in range(3):
            score_difference = F(i == d) - F(j == d)
            rloo[d] += probability * difference * score_difference / 2
            standardized[d] += probability * sign * score_difference / 2
    assert rloo == exact == [F(3, 8), F(-1, 16), F(-5, 16)]
    assert standardized == [F(1, 4), F(-1, 16), F(-3, 16)]
    assert any(exact[i] * standardized[j] != exact[j] * standardized[i]
               for i, j in product(range(3), repeat=2))
    results["group_standardization"] = {"ordered_groups": 9,
        "exact": list(map(str, exact)), "rloo": list(map(str, rloo)),
        "standardized": list(map(str, standardized)), "directions_differ": True}

    # Ch17: compare every cut with the complete shaped return.
    potentials = [F(-2), F(-1), F(0), F(0)]
    original_rewards = [F(0), F(0), F(1)]
    cuts = []
    for gamma in [F(1), F(9, 10)]:
        shaped = [original_rewards[t] + gamma * potentials[t + 1] - potentials[t]
                  for t in range(3)]
        full = sum(gamma ** t * shaped[t] for t in range(3))
        for horizon in [1, 2]:
            continuation = sum(gamma ** (t - horizon) * original_rewards[t]
                               for t in range(horizon, 3))
            bootstrapped = sum(gamma ** t * shaped[t] for t in range(horizon))
            bootstrapped += gamma ** horizon * (continuation - potentials[horizon])
            assert bootstrapped == full
            cuts.append({"gamma": str(gamma), "cut_after": horizon,
                         "shaped_target": str(bootstrapped), "complete_return": str(full)})
    results["shaping_truncation"] = cuts

    # Ch19: detached data-dependent fits do not satisfy baseline cancellation.
    p = F(1, 2)
    true_gradient = sum(prob * action * (action - p)
                        for action, prob in [(0, 1 - p), (1, p)])
    fitted_gradient = sum(prob * (action - action) * (action - p)
                          for action, prob in [(0, 1 - p), (1, p)])
    assert true_gradient == F(1, 4) and fitted_gradient == 0
    results["fitted_baseline"] = {"true_gradient": str(true_gradient),
                                  "same_sample_fitted_gradient": str(fitted_gradient)}

    # Ch20: compute V-trace recursively and actor coefficients independently.
    V, r, rho = [F(2, 5), F(1, 2), F(0)], [F(0), F(1)], [F(2), F(1, 2)]
    vtrace_rows = []
    for cap in [F(1), F(1, 2)]:
        v = V.copy()
        for t in [1, 0]:
            delta_t = min(F(1), rho[t]) * (r[t] + V[t + 1] - V[t])
            v[t] = V[t] + delta_t + min(cap, rho[t]) * (v[t + 1] - V[t + 1])
        actor = [min(F(1), rho[t]) * (r[t] + v[t + 1] - V[t]) for t in [0, 1]]
        assert actor == [F(7, 20), F(1, 4)]
        if cap == 1:
            assert v[:2] == [F(3, 4), F(3, 4)]
            assert [v[t] - V[t] for t in [0, 1]] == actor
        else:
            assert v[0] == F(5, 8) and v[0] - V[0] == F(9, 40)
            assert v[0] - V[0] != actor[0]
        vtrace_rows.append({"trace_cap": str(cap), "targets": list(map(str, v[:2])),
                           "actor_coefficients": list(map(str, actor))})
    results["vtrace_caps"] = vtrace_rows

    # Ch21: a many-to-one retokenization map induces a new distribution.
    teacher, mapping, student = [0.2, 0.3, 0.5], [0, 0, 1], [0.4, 0.6]
    induced = [sum(p for p, target in zip(teacher, mapping) if target == i) for i in range(2)]
    sampled_ce = -sum(p * math.log(student[target]) for p, target in zip(teacher, mapping))
    entropy = -sum(q * math.log(q) for q in induced)
    kl = sum(q * math.log(q / p) for q, p in zip(induced, student))
    close(sampled_ce, entropy + kl)
    results["retokenized_distillation"] = {"induced_distribution": induced,
        "sampled_cross_entropy": sampled_ce, "entropy_plus_kl": entropy + kl}
    return {"passed": True, "families_checked": len(results), "checks": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run()
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text)
