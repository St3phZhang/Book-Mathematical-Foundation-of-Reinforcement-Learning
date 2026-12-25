"""Checks for Lemma 16.1, Theorem 16.1, Sections 16.7-16.8, Example 16.1 and Exercises 16.6-16.8 (standard library only)."""
from math import exp, log
from itertools import product
import json


def success(p, n):
    """Simulate the state distribution: a wrong answer is repaired with probability p per pass."""
    wrong = 1.0
    for _ in range(n):
        wrong *= 1 - p
    return 1 - wrong


def best_passes(p, price, tokens=4, limit=200):
    """Search over every number of passes; the marginal rule is not used."""
    return max(range(limit), key=lambda n: success(p, n) - price * tokens * n)


def centered(values):
    mean = sum(values) / len(values)
    return [v - mean for v in values]


def slope(objective, rho, h=1e-6):
    """Derivative with respect to log(rho), the coefficient of the token score gradient."""
    return (objective(rho * exp(h)) - objective(rho * exp(-h))) / (2 * h)


def ppo(advantage, low=0.8, high=1.2):
    return lambda rho: min(rho * advantage, min(max(rho, low), high) * advantage)


def k25(advantage, tau=0.1, low=0.8, high=1.2):
    return lambda rho: min(max(rho, low), high) * advantage - tau * log(rho) ** 2


def check_regression():
    """Section 16.7: squared-loss update, normalizer expansion, and token-level clipping."""
    loss = lambda d, a=0.5, beta=1.0: (beta * d - a) ** 2
    for d, expected in ((0.0, 0.5), (0.2, 0.3), (0.5, 0.0), (0.7, -0.2)):
        assert abs(-(loss(d + 1e-6) - loss(d - 1e-6)) / 2e-6 / 2 - expected) < 1e-6
    normalizer = lambda beta: beta * log((exp(1 / beta) + 1) / 2)
    assert abs(normalizer(1) - 0.620) < 5e-4
    assert abs(normalizer(100) - 0.5 - 0.25 / 200) < 1e-5
    targets = 0.5 * exp(0.5), 0.5 * exp(-0.5)
    assert abs(targets[0] - 0.824) < 5e-4 and abs(targets[1] - 0.303) < 5e-4
    assert abs(sum(targets) - 1.128) < 5e-4
    # Exact target of the two-response example, and the compromise reached with the group mean.
    assert abs((exp(1) + 1) / 2 - 1.859) < 5e-4
    assert abs(exp(1) / (exp(1) + 1) - 0.731) < 5e-4
    mean_loss = lambda p: (log(2 * p) - 0.5) ** 2 + (log(2 * (1 - p)) + 0.5) ** 2
    compromise = min((i / 10000 for i in range(1, 10000)), key=mean_loss)
    assert abs(compromise - 0.714) < 5e-4
    rows = {(1.1, 1): (1.1, 1.0809), (1.3, 1): (0, -0.0525), (1.3, -1): (-1.3, -0.0525),
            (0.7, 1): (0.7, 0.0713), (0.7, -1): (0, 0.0713)}
    for (rho, a), (clipped, token) in rows.items():
        assert abs(slope(ppo(a), rho) - clipped) < 6e-5
        assert abs(slope(k25(a), rho) - token) < 6e-5
    assert abs(slope(k25(0.5), 1.0) - 0.5) < 1e-6
    # Exercise 16.8.
    assert abs(exp(0.5) - 1.649) < 5e-4
    assert abs(slope(k25(0.5), 1.1999) - 0.5635) < 2e-4
    assert abs(slope(k25(0.5), 1.2001) + 0.0365) < 2e-4
    assert abs(100 * log(1.2) - 18.23) < 5e-3
    return {"normalizer": normalizer(1), "targets": targets, "compromise": compromise}


def check_turns():
    """Section 16.8.4: (thinking tokens per turn, turns), with three tokens per call."""
    plans = (12, 1), (2, 4)
    total = [(think + 3) * turns for think, turns in plans]
    thinking = [0.01 * think * turns for think, turns in plans]
    both = [cost + 0.02 * turns for cost, (_, turns) in zip(thinking, plans)]
    assert total == [15, 20]
    assert all(abs(a - b) < 1e-12 for a, b in zip(thinking + both, (0.12, 0.08, 0.14, 0.16)))
    return {"output_tokens": total, "thinking_only": thinking, "thinking_and_turns": both}


def check_filtering(k=4):
    """Lemma 16.1: two prompts with separate logits, success rates 0.5 and 0.1."""
    rates, full, kept_prob, kept, per_prompt = (0.5, 0.1), [], 0.0, [], []
    for p in rates:
        total = chance = 0.0
        for group in product((0, 1), repeat=k):
            weight = 1.0
            for r in group:
                weight *= p if r else 1 - p
            g = sum(a * (r - p) for a, r in zip(centered(group), group)) / k
            total += weight * g
            if 0 < sum(group) < k:
                chance += weight
            else:
                assert g == 0
        assert abs(chance - (1 - p ** k - (1 - p) ** k)) < 1e-12
        full.append(total / 2)
        kept_prob += chance / 2
        per_prompt.append(1 / chance)
    kept = [g / kept_prob for g in full]
    assert abs(kept[0] / kept[1] - full[0] / full[1]) < 1e-12
    assert abs(per_prompt[0] - 1.14) < 5e-3 and abs(per_prompt[1] - 2.91) < 5e-3
    return {"per_prompt_factors": per_prompt}


def check_common_price():
    """Theorem 16.1 by enumeration, with success curves of no particular shape."""
    curves = (0.1, 0.1, 0.6, 0.55, 0.9), (0.3, 0.2, 0.35, 0.8, 0.8), (0.0, 0.5, 0.6, 0.65, 0.66)
    for price in (0.0, 0.05, 0.1, 0.2, 0.4):
        best = [max(range(5), key=lambda n: s[n] - price * n) for s in curves]
        top = sum(s[n] for s, n in zip(curves, best))
        for plan in product(range(5), repeat=3):
            if sum(plan) <= sum(best):
                assert sum(s[n] for s, n in zip(curves, plan)) <= top + 1e-12


def main():
    out = {"regression": check_regression(), "turns": check_turns(), "filtering": check_filtering()}
    check_common_price()
    table = {0.05: (1, 2, 0.900, 0.510), 0.01: (2, 6, 0.990, 0.882), 0.0025: (2, 10, 0.990, 0.972)}
    for price, (n_easy, n_hard, s_easy, s_hard) in table.items():
        got = best_passes(0.9, price), best_passes(0.3, price)
        assert got == (n_easy, n_hard), (price, got)
        assert abs(success(0.9, n_easy) - s_easy) < 6e-4
        assert abs(success(0.3, n_hard) - s_hard) < 6e-4
        out[f"passes_price_{price}"] = got
    shared = (success(0.9, 2) + success(0.3, 6)) / 2
    fixed = (success(0.9, 4) + success(0.3, 4)) / 2
    assert abs(shared - 0.936) < 6e-4 and abs(fixed - 0.880) < 6e-4
    # No allocation of eight passes in total does better than the common price.
    assert max((success(0.9, k) + success(0.3, 8 - k)) / 2 for k in range(9)) == shared
    out["same_budget"] = [shared, fixed]
    failed = centered([0 - 0.01 * t for t in (4, 8, 12, 16)])
    assert all(abs(a - b) < 1e-12 for a, b in zip(failed, (0.06, 0.02, -0.02, -0.06)))
    spread = (sum(a * a for a in failed) / len(failed)) ** 0.5
    standardized = [a / spread for a in failed]
    assert all(abs(a - b) < 5e-3 for a, b in zip(standardized, (1.34, 0.45, -0.45, -1.34)))
    out["failed_group"] = [failed, standardized]
    # Relative length limit, three correct responses with lengths 8, 10, 12.
    limit = lambda e: 2.5 * e * (8 + 10 + 12) / 3
    assert [t for t in (8, 10, 12) if t < limit(0.4)] == [8]
    assert [t for t in (8, 10, 12) if t < limit(1)] == [8, 10, 12]
    # Once a pass costs more than p, making no pass is optimal.
    assert best_passes(0.3, 0.08) == 0 and best_passes(0.9, 0.08) == 1
    assert best_passes(0.5, 0.02) == 3 and success(0.5, 3) == 0.875
    assert best_passes(0.5, 0.05) == 2 and success(0.5, 2) == 0.75
    lengths, right = (8, 12, 20, 24), (1, 0, 1, 0)
    price_group = centered([r - 0.01 * t for r, t in zip(right, lengths)])
    gated = centered([float(r and t <= 16) for r, t in zip(right, lengths)])
    out["ex7"] = [price_group, gated]
    assert all(abs(a - b) < 1e-12 for a, b in zip(price_group, (0.58, -0.46, 0.46, -0.58)))
    assert gated == [0.75, -0.25, -0.25, -0.25]
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
