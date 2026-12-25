"""Independent checks for Theorem 14.1 in Section 14.2.3 (standard library only)."""
import json
import math

REF = (.5, .25, .25)
REWARD = (2.0, 1.0, 0.0)


def sig(z):
    return 1 / (1 + math.exp(-z))


def softmax(z):
    m = max(z)
    w = [math.exp(v - m) for v in z]
    return [v / sum(w) for v in w]


def fit(edges, beta, start, steps=40000, lr=.5):
    """Gradient descent on the population DPO loss with numerical derivatives."""
    def loss(z):
        u = [math.log(p / q) for p, q in zip(softmax(z), REF)]
        total = 0.0
        for i, j in edges:
            q, s = sig(REWARD[i] - REWARD[j]), sig(beta * (u[i] - u[j]))
            total -= (q * math.log(s) + (1 - q) * math.log(1 - s)) / len(edges)
        return total
    z, h = list(start), 1e-5
    for _ in range(steps):
        g = []
        for k in range(3):
            a, b = list(z), list(z)
            a[k] += h
            b[k] -= h
            g.append((loss(a) - loss(b)) / (2 * h))
        if max(map(abs, g)) < 1e-9:
            break
        z = [v - lr * d for v, d in zip(z, g)]
    return softmax(z)


def main() -> dict:
    out = {}
    for beta in (1.0, 2.0):
        w = [q * math.exp(r / beta) for q, r in zip(REF, REWARD)]
        best = [v / sum(w) for v in w]
        for start in ((0, 0, 0), (1, -1, .5)):
            got = fit([(0, 1), (1, 2)], beta, start)
            assert max(abs(a - b) for a, b in zip(got, best)) < 1e-4, (beta, got, best)
        out[f"connected_beta{beta}"] = got
        if beta == 1.0:
            assert [round(v, 3) for v in best] == [.799, .147, .054], best
    # Only y_A and y_C are compared: their ratio is fixed, the mass of y_B is not.
    a, b = (fit([(0, 2)], 1.0, s) for s in ((0, 0, 0), (0, 2, 0)))
    for p in (a, b):
        assert abs(p[0] / p[2] - 2 * math.exp(2)) < 1e-2, p
    assert abs(a[1] - b[1]) > .1
    out["disconnected_mass_of_y_B"] = (a[1], b[1])
    # C'' = beta^2 sigma (1 - sigma) by finite differences.
    q, beta, h = .3, 1.7, 1e-4
    C = lambda x: -q * math.log(sig(beta * x)) - (1 - q) * math.log(1 - sig(beta * x))
    for x in (-1.0, 0.0, .8):
        num = (C(x + h) - 2 * C(x) + C(x - h)) / h ** 2
        assert abs(num - beta ** 2 * sig(beta * x) * (1 - sig(beta * x))) < 1e-5
    out["second_derivative_checked"] = 3
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
