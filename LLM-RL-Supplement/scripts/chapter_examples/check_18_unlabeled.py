"""Checks for Section 18.5 and Exercises 18.6-18.7 (standard library only)."""
import itertools
import json
import math


def vote_stats(p, group):
    """Answer 0 is correct. Enumerate groups; ties are broken uniformly.

    Returns expected reward given each answer, P(label correct), P(a reward is correct).
    """
    answers = range(len(p))
    num = [0.0] * len(p)
    label_ok = reward_ok = 0.0
    for draw in itertools.product(answers, repeat=group):
        prob = math.prod(p[a] for a in draw)
        counts = [draw.count(a) for a in answers]
        top = [a for a in answers if counts[a] == max(counts)]
        for label in top:
            weight = prob / len(top)
            label_ok += weight * (label == 0)
            for a in draw:
                num[a] += weight * (a == label) / group
                reward_ok += weight * ((a == label) == (a == 0)) / group
    return [n / q for n, q in zip(num, p)], label_ok, reward_ok


def train(p, group, steps, eta=1.0):
    z = [math.log(q) for q in p]
    for _ in range(steps):
        total = sum(math.exp(v) for v in z)
        p = [math.exp(v) / total for v in z]
        reward, _, _ = vote_stats(p, group)
        mean = sum(q * r for q, r in zip(p, reward))
        z = [v + eta * q * (r - mean) for v, q, r in zip(z, p, reward)]
    total = sum(math.exp(v) for v in z)
    return math.exp(z[0]) / total


def proposer(p, n):
    """Expected proposer reward by enumerating the number of solved attempts."""
    return sum(math.comb(n, c) * p**c * (1 - p)**(n - c) * (1 - c / n) for c in range(1, n))


def main():
    out = {}
    for p in (0.2, 0.4, 0.6, 0.9):
        r, label, _ = vote_stats([p, 1 - p], 3)
        assert abs((r[0] - r[1]) - (2 * p - 1)) < 1e-12
        assert abs(label - (3 * p**2 - 2 * p**3)) < 1e-12
    concentrated = vote_stats([0.4, 0.6], 3)
    scattered = vote_stats([0.4, 0.2, 0.2, 0.2], 3)
    out["concentrated"] = concentrated
    out["scattered"] = scattered
    out["after_100_concentrated"] = train([0.4, 0.6], 3, 100)
    out["after_100_scattered"] = train([0.4, 0.2, 0.2, 0.2], 3, 100)
    k5 = vote_stats([0.4, 0.6], 5)[0]
    out["k5"] = k5
    assert abs(k5[0] - 0.5248) < 1e-12 and abs(k5[1] - 0.8208) < 1e-12
    for n in (2, 4, 8):
        best = max((i / 100000 for i in range(1, 100000)), key=lambda p: (1 - p) - (1 - p)**n)
        assert abs(best - (1 - n**(-1 / (n - 1)))) < 2e-5
        for p in (0.01, 0.3, 0.8):
            assert abs(proposer(p, n) - ((1 - p) - (1 - p)**n)) < 1e-12
        out[f"best_p_n{n}"] = best
    out["proposer_n4"] = [proposer(p, 4) for p in (0.8, 0.3, 0.01)]
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
