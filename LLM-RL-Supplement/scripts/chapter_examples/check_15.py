"""Checks for Sections 15.2-15.7 and Exercises 15.6-15.7 (standard library only)."""
from fractions import Fraction as F
from itertools import product
from math import exp, log, prod, sqrt
import json

P = (F(1, 2), F(1, 4), F(1, 4))
R = (1, 1, 0)
# WIN[i][j]: probability that response i beats response j in the cycle of Section 15.5.4.
WIN = ((F(1, 2), F(2, 3), F(1, 3)), (F(1, 3), F(1, 2), F(2, 3)), (F(2, 3), F(1, 3), F(1, 2)))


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


def group_rewards(kind, draws):
    """Expected reward of every response in a group, given all responses."""
    k = len(draws)
    match = (lambda i, j: WIN[i][j]) if kind == "win" else (lambda i, j: F(int(i == j)))
    return [sum(match(a, b) for j, b in enumerate(draws) if j != i) / (k - 1) for i, a in enumerate(draws)]


def group_expectation(kind, k, p, rule):
    """Exact average update when rewards depend on the whole group."""
    total = [F(0)] * 3
    for draws in product(range(3), repeat=k):
        weight = prod((p[j] for j in draws), start=F(1))
        coefficients = rule(group_rewards(kind, draws))
        for a, j in zip(coefficients, draws):
            total = [t + weight * a * ((i == j) - p[i]) / k for i, t in enumerate(total)]
    return total


def win_rates(p):
    return [sum(q * w for q, w in zip(p, row)) for row in WIN]


def softmax(z):
    top = max(z)
    e = [exp(x - top) for x in z]
    return [x / sum(e) for x in e]


def group_dependent():
    """Section 15.5.4 and Exercise 15.7."""
    # Three annotators, one drawn at random, produce the cycle of win rates.
    rankings = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    for i, j in ((0, 1), (1, 2), (2, 0)):
        assert WIN[i][j] == F(sum(r.index(i) < r.index(j) for r in rankings), 3)
    out = {}
    q = F(1, 4)
    table = {
        (2 * q, q, q): ((F(1, 2), F(11, 24), F(13, 24)), (0, F(-1, 96), F(1, 96))),
        (q, q, 2 * q): ((F(11, 24), F(13, 24), F(1, 2)), (F(-1, 96), F(1, 96), 0)),
        (q, 2 * q, q): ((F(13, 24), F(1, 2), F(11, 24)), (F(1, 96), 0, F(-1, 96))),
        (F(1, 3),) * 3: ((F(1, 2),) * 3, (0, 0, 0)),
    }
    for p, (rates, gradient) in table.items():
        assert tuple(win_rates(p)) == rates
        for k in (2, 3, 4):
            assert tuple(group_expectation("win", k, p, centered)) == gradient
            assert tuple(group_expectation("win", k, p, leave_one_out)) == tuple(F(k, k - 1) * g for g in gradient)
            # Agreement with peers: factor (K-2)/(K-1) on the frozen-policy gradient.
            mean = sum(x * x for x in p)
            vote = [x * (x - mean) for x in p]
            assert group_expectation("vote", k, p, leave_one_out) == [F(k - 2, k - 1) * v for v in vote]
    for draws in product(range(3), repeat=4):
        assert sum(group_rewards("win", draws)) == 2
    out["first_row"] = [float(x) for x in win_rates(P)]
    assert [F(k - 2, 2 * (k - 1)) for k in (2, 4)] == [0, F(1, 3)]

    # Exact gradient steps with learning rate 1 circle outward.
    z, leaders = [log(0.5), log(0.25), log(0.25)], []
    for step in range(8000):
        p = softmax(z)
        best = p.index(max(p))
        if not leaders or leaders[-1][1] != best:
            leaders.append((step, best))
        if max(p) > 0.9:
            break
        z = [a + x * (g - 0.5) for a, x, g in zip(z, p, win_rates(p))]
    assert [b for _, b in leaders[:7]] == [0, 2, 1, 0, 2, 1, 0]
    assert 180 < leaders[6][0] - leaders[3][0] < 230 and 4000 < step < 7999
    out["steps_until_0.9"] = step

    # Exercise 15.7: K=4 and beta = 0.05 * 4/3 stop at the solution for an effective 0.05.
    ref, k, beta = (0.5, 0.25, 0.25), 4, 0.05 * 4 / 3
    z = [log(x) for x in ref]
    for _ in range(20000):
        p = softmax(z)
        c = [k / (k - 1) * (g - 0.5) - beta * log(x / r) for g, x, r in zip(win_rates(p), p, ref)]
        mean = sum(a * x for a, x in zip(c, p))
        z = [a + x * (b - mean) for a, x, b in zip(z, p, c)]
    assert close(p, (0.367, 0.263, 0.369))
    out["regularized_stop"] = p
    return out


def kl_terms():
    """Table of Section 15.5.2: one KL value, two different derivatives."""
    sigmoid = lambda z: 1 / (1 + exp(-z))
    z0, h, q, mu = log(4), 1e-6, (0.5, 0.5), (0.6, 0.4)
    policy = lambda z: (sigmoid(z), 1 - sigmoid(z))
    k = lambda z, a: q[a] / policy(z)[a] - log(q[a] / policy(z)[a]) - 1
    diff = lambda f: (f(z0 + h) - f(z0 - h)) / (2 * h)
    p = policy(z0)
    value = sum(p[a] * k(z0, a) for a in (0, 1))
    direct = sum(p[a] * diff(lambda z: k(z, a)) for a in (0, 1))
    weighted = sum(mu[a] * diff(lambda z: policy(z)[a] / mu[a] * k(z, a)) for a in (0, 1))
    assert abs(value - sum(x * log(x / y) for x, y in zip(p, q))) < 1e-12
    assert close((value, direct, weighted), (0.1927, 0.3, 0.2218), 6e-5)
    return {"value": value, "direct": direct, "ratio_weighted": weighted}


def main():
    out = group_dependent()
    out["kl_terms"] = kl_terms()
    value = sum(p * r for p, r in zip(P, R))
    exact = [p * (r - value) for p, r in zip(P, R)]
    assert exact == [F(1, 8), F(1, 16), F(-3, 16)]

    # Section 15.2.2: the three single-sample gradients average to the exact one.
    single = [[float(R[j] * s) for s in score(j)] for j in range(3)]
    assert single == [[0.5, -0.25, -0.25], [-0.5, 0.75, -0.25], [0, 0, 0]]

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

    # Section 15.7: one correct and one wrong response of equal length in a batch.
    assert standardized((1, 0)) == [1, -1]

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
