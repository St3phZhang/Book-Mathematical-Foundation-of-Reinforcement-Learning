"""Checks for Appendix F.3 (cyclic preferences and the equilibrium of a game). Standard library only."""
import json
import math

RANKINGS = ((0, 1, 2), (1, 2, 0), (2, 0, 1))  # each annotator, best response first


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol


def preference():
    """P[i][j]: a random annotator prefers response i to response j."""
    p = [[0.5] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if i != j:
                p[i][j] = sum(r.index(i) < r.index(j) for r in RANKINGS) / len(RANKINGS)
    return p


def rates(p, pi):
    """Win rate of every single response against policy pi."""
    return [sum(p[i][j] * pi[j] for j in range(3)) for i in range(3)]


def normalize(w):
    s = sum(w)
    return [x / s for x in w]


def respond(p, ref, opponent, beta):
    return normalize([r * math.exp(g / beta) for r, g in zip(ref, rates(p, opponent))])


def kl(a, b):
    return sum(x * math.log(x / y) for x, y in zip(a, b) if x > 0)


def game(p, ref, a, b, beta):
    return sum(x * g for x, g in zip(a, rates(p, b))) - beta * kl(a, ref) + beta * kl(b, ref)


def equilibrium(p, ref, beta):
    pi, step = list(ref), min(0.5, 5 * beta * beta)
    for _ in range(200000):
        new = respond(p, ref, pi, beta)
        if max(abs(x - y) for x, y in zip(new, pi)) < 1e-13:
            break
        pi = [(1 - step) * x + step * y for x, y in zip(pi, new)]
    assert max(abs(x - y) for x, y in zip(respond(p, ref, pi, beta), pi)) < 1e-10
    return pi


def fit_bradley_terry(p, weight, steps=20000, lr=0.5):
    s = [0.0] * 3
    for _ in range(steps):
        g = [sum(weight[i][j] * (p[i][j] - 1 / (1 + math.exp(s[j] - s[i]))) for j in range(3) if j != i)
             for i in range(3)]
        s = [x + lr * y for x, y in zip(s, g)]
    return s


def simplex(n):
    return [(a / n, b / n, (n - a - b) / n) for a in range(n + 1) for b in range(n + 1 - a)]


def main() -> dict:
    out = {}
    p = preference()
    assert close(p[0][1], 2 / 3) and close(p[1][2], 2 / 3) and close(p[2][0], 2 / 3), "cycle"

    # Bradley-Terry fits
    s = fit_bradley_terry(p, [[1] * 3] * 3)
    assert max(s) - min(s) < 1e-9, "equal coverage: equal scores"
    s = fit_bradley_terry(p, [[0, 2, 1], [2, 0, 1], [1, 1, 0]])
    assert close(s[0] - s[1], 0.268, 5e-4) and close(s[0] - s[2], 0.134, 5e-4), "uneven coverage"
    out["bt_gaps"] = [s[0] - s[1], s[0] - s[2]]

    # unregularized game, by brute force over the simplex
    grid = simplex(60)
    worst = {pi: 1 - max(rates(p, pi)) for pi in grid}
    best = max(worst, key=worst.get)
    assert all(close(x, 1 / 3) for x in best) and close(worst[best], 0.5), "uniform equilibrium"
    assert sum(close(v, 0.5) for v in worst.values()) == 1, "no other policy reaches 1/2"
    for pi, v in worst.items():
        d = max(pi[1] - pi[2], pi[2] - pi[0], pi[0] - pi[1])
        assert close(v, 0.5 - d / 6), "closed form of the worst case"
    assert close(worst[(1.0, 0.0, 0.0)], 1 / 3), "always y1"

    # regularized game
    ref = [0.5, 0.25, 0.25]
    table = {1: (0.498, 0.240, 0.261), 0.2: (0.469, 0.221, 0.310),
             0.05: (0.367, 0.263, 0.369), 0.01: (0.335, 0.319, 0.346)}
    for beta, want in table.items():
        eq = equilibrium(p, ref, beta)
        out[f"equilibrium_{beta}"] = eq
        assert all(close(x, y, 5e-4) for x, y in zip(eq, want)), "table of F.3.3"
        for other in simplex(12):
            assert close(game(p, ref, eq, other, beta), 0.5 + beta * kl(other, eq), 1e-9), "(F.8)"
    third = [1 / 3] * 3
    assert all(close(x, 1 / 3) for x in respond(p, third, third, 0.05)), "uniform reference"

    # repeated best responses circle; Nash-MD converges
    pi, leaders, tops = ref, [], []
    for _ in range(40):
        pi = respond(p, ref, pi, 0.05)
        leaders.append(pi.index(max(pi)))
        tops.append(max(pi))
    order = [x for i, x in enumerate(leaders) if i == 0 or x != leaders[i - 1]]
    assert order[:4] == [2, 1, 0, 2] and leaders[-6:] in ([2, 1, 0] * 2, [1, 0, 2] * 2, [0, 2, 1] * 2)
    assert min(tops[3:]) >= 0.899, "one response dominates every iterate"
    pi, beta = list(ref), 0.05
    for t in range(1000):
        eta = 2 / (beta * (t + 2))
        mix = normalize([x ** (1 - eta * beta) * r ** (eta * beta) for x, r in zip(pi, ref)])
        pi = normalize([m * math.exp(eta * g) for m, g in zip(mix, rates(p, mix))])
    assert all(close(x, y, 5e-4) for x, y in zip(pi, (0.367, 0.263, 0.370))), "Nash-MD, 1000 steps"
    assert max(abs(x - y) for x, y in zip(pi, equilibrium(p, ref, beta))) < 0.001
    out["nash_md_1000"] = pi

    # Exercise F.2
    q = [[0.5, 0.9, 0.4], [0.1, 0.5, 0.6], [0.6, 0.4, 0.5]]
    assert all(close(x, 0.5) for x in rates(q, (1 / 6, 1 / 6, 2 / 3)))
    best = max(grid, key=lambda pi: 1 - max(rates(q, pi)))
    assert all(close(x, y) for x, y in zip(best, (1 / 6, 1 / 6, 2 / 3))), "equilibrium by search"
    out["exercise_F_2"] = list(best)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
