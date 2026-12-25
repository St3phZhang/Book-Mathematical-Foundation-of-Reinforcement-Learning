"""Checks for Sections 15.3-15.5 and Exercise 15.6 (standard library only)."""
from fractions import Fraction as F
from itertools import product
from math import prod, sqrt
import json

P = (F(1, 2), F(1, 4), F(1, 4))
R = (1, 1, 0)


def score(j):
    return [F(int(i == j)) - P[i] for i in range(3)]


def combine(coefficients, draws):
    k = len(draws)
    return [sum(c * score(j)[i] for c, j in zip(coefficients, draws)) / k for i in range(3)]


def expectation(k, rule):
    """Exact average over every ordered group of k independent responses."""
    total = [F(0)] * 3
    for draws in product(range(3), repeat=k):
        weight = prod((P[j] for j in draws), start=F(1))
        g = combine(rule([R[j] for j in draws]), draws)
        total = [t + weight * v for t, v in zip(total, g)]
    return total


def leave_one_out(r):
    return [x - F(sum(r) - x, len(r) - 1) for x in r]


def centered(r):
    return [x - F(sum(r), len(r)) for x in r]


def standardized(r):
    mean = sum(r) / len(r)
    sd = sqrt(sum((x - mean) ** 2 for x in r) / len(r))
    return [(x - mean) / sd if sd else 0.0 for x in r]


def separate(*rewards):
    return [sum(column) for column in zip(*map(standardized, rewards))]


def close(a, b, tol=6e-4):
    return len(a) == len(b) and all(abs(x - y) < tol for x, y in zip(a, b))


def main():
    out = {}
    value = sum(p * r for p, r in zip(P, R))
    exact = [p * (r - value) for p, r in zip(P, R)]
    assert exact == [F(1, 8), F(1, 16), F(-3, 16)]

    # Total variance of the single-sample gradient, by enumeration.
    for b, expected in ((0, 0.3515625), (F(3, 4), 0.09375), (F(13, 20), 0.0875), (2, 1.2265625)):
        g = [[(R[j] - b) * s for s in score(j)] for j in range(3)]
        assert [sum(P[j] * g[j][i] for j in range(3)) for i in range(3)] == exact
        variance = sum(P[j] * (g[j][i] - exact[i]) ** 2 for i in range(3) for j in range(3))
        assert float(variance) == expected
    out["squared_scores"] = [float(sum(s * s for s in score(j))) for j in range(3)]
    assert out["squared_scores"] == [0.375, 0.875, 0.875]
    assert float(sum(x * x for x in exact)) == 0.0546875

    # Theorem 15.1 and Lemma 15.2 by exact enumeration.
    for k in (2, 3, 4):
        assert expectation(k, leave_one_out) == exact
        assert expectation(k, centered) == [F(k - 1, k) * x for x in exact]

    # Section 15.5.3: four responses with a correctness and a format reward.
    correct, fmt = (1, 1, 1, 0), (1, 0, 0, 1)
    joint = standardized([a + b for a, b in zip(correct, fmt)])
    split = separate(correct, fmt)
    assert close(joint, (1.732, -0.577, -0.577, -0.577))
    assert close(standardized(correct), (0.577, 0.577, 0.577, -1.732))
    assert close(split, (1.577, -0.423, -0.423, -0.732))
    out["two_rewards"] = [joint, split]
    top, none = (1, 1, 0, 0), (0, 0, 0, 0)
    assert standardized([a + b for a, b in zip(top, none)]) == standardized([2 * a for a in top])
    assert separate(top, none) == [1, 1, -1, -1] and separate(top, top) == [2, 2, -2, -2]
    # Without the denominator the order of adding and centering does not matter.
    assert centered([a + b for a, b in zip(correct, fmt)]) == [
        a + b for a, b in zip(centered(correct), centered(fmt))]

    # Exercise 15.6.
    right, style = (1, 0, 1, 0), (2, 8, 4, 6)
    joint = standardized([a + b for a, b in zip(right, style)])
    split = separate(right, style)
    assert close(joint, (-1.387, 1.387, -0.277, 0.277))
    assert close(split, (-0.342, 0.342, 0.553, -0.553))
    out["exercise_6"] = [joint, split]
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
