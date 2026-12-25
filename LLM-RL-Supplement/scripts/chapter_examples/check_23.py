"""Checks for Section 23.6 (training-compute curves, convergence) and Exercises 23.6-23.10. Standard library only."""
import itertools
import json
import math


def close(a, b, tol):
    return abs(a - b) <= tol


# ---- softmax gradient flow, integrated directly on the three logits ----
def softmax(theta):
    m = max(theta)
    w = [math.exp(x - m) for x in theta]
    s = sum(w)
    return [x / s for x in w]


def success(theta, rewards=(1.0, 1.0, 0.0)):
    return sum(p * r for p, r in zip(softmax(theta), rewards))


def fd_grad(theta, h=1e-5):
    """Finite-difference gradient of the expected reward."""
    g = []
    for i in range(len(theta)):
        up, dn = list(theta), list(theta)
        up[i] += h
        dn[i] -= h
        g.append((success(up) - success(dn)) / (2 * h))
    return g


def velocity(theta):
    """Policy gradient by enumeration: sum_y pi(y) R(y) grad log pi(y)."""
    p, r = softmax(theta), (1.0, 1.0, 0.0)
    return [sum(p[y] * r[y] * ((1.0 if y == i else 0.0) - p[i]) for y in range(3))
            for i in range(3)]


def rk4(theta, dt):
    def add(u, v, c):
        return [a + c * b for a, b in zip(u, v)]
    k1 = velocity(theta)
    k2 = velocity(add(theta, k1, dt / 2))
    k3 = velocity(add(theta, k2, dt / 2))
    k4 = velocity(add(theta, k3, dt))
    return [x + dt * (a + 2 * b + 2 * c + d) / 6
            for x, a, b, c, d in zip(theta, k1, k2, k3, k4)]


def start(j0):
    return [math.log(j0 / 2), math.log(j0 / 2), math.log(1 - j0)]


def hitting_times(j0, levels, dt=0.002):
    theta, t, out, prev = start(j0), 0.0, [], j0
    for level in levels:
        while True:
            nxt = rk4(theta, dt)
            j = success(nxt)
            if j >= level:
                out.append(t + dt * (level - prev) / (j - prev))
                break
            theta, t, prev = nxt, t + dt, j
    return out


def flow_value(j0, t, n=20000):
    theta = start(j0)
    for _ in range(n):
        theta = rk4(theta, t / n)
    return success(theta)


# ---- saturating curve ----
def curve(c, a, b, mid, r0=0.0):
    return r0 + (a - r0) / (1 + (mid / c) ** b)


def bisect(f, lo, hi):
    flo = f(lo)
    for _ in range(200):
        m = (lo + hi) / 2
        if (f(m) > 0) == (flo > 0):
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def feasible(last, truth=(0.8, 1.0, 3.0), tol=0.01, na=200, nb=50):
    """Range of ceilings (and predictions at C=100) within tol of every early point.

    Grid: A in [0.4, 1] step 1/na, B in [0.4, 2.4] step 1/nb; Cmid solved exactly as an interval."""
    pts, c = [], 1
    while c <= last:
        pts.append((c, curve(c, *truth)))
        c *= 2
    ceilings, preds = [], []
    for ia in range(2 * na // 5, na + 1):
        a = ia / na
        for ib in range(2 * nb // 5, 12 * nb // 5 + 1):
            b, lo, hi = ib / nb, 1e-9, 1e12
            for c, y in pts:
                hi = min(hi, c * (a / (y - tol) - 1) ** (1 / b) if a > y - tol else 0.0)
                if a > y + tol:
                    lo = max(lo, c * (a / (y + tol) - 1) ** (1 / b))
            if lo <= hi:
                ceilings.append(a)
                preds += [curve(100, a, b, lo), curve(100, a, b, hi)]
    return min(ceilings), max(ceilings), min(preds), max(preds)


# ---- Sections 23.6.5-23.6.6: discrete updates on independent logits ----
def ascend(theta, rewards, eta, steps, ref=None, beta=0.0):
    """Yield the policy before each exact update; the gradient is summed over responses."""
    theta = list(theta)
    for _ in range(steps + 1):
        p = softmax(theta)
        yield p
        f = [r - (beta * math.log(a / b) if ref else 0.0) for r, a, b in zip(rewards, p, ref or p)]
        g = [sum(p[y] * f[y] * ((1.0 if y == i else 0.0) - p[i]) for y in range(len(p))) for i in range(len(p))]
        theta = [x + eta * v for x, v in zip(theta, g)]


def logits(p):
    return [math.log(x) for x in p]


def convergence():
    out = {}
    # Example 23.6
    table = {0.5: (1, 0.0051, 0.00050, 0.000050), 0.1: (8, 0.0055, 0.00051, 0.000050),
             0.01: (56, 0.0119, 0.00053, 0.000050), 0.001: (510, 0.9988, 0.00103, 0.000053)}
    for p0, (hit, a, b, c) in table.items():
        path = [p for p in ascend(logits((p0, 1 - p0)), (1, 0), 1.0, 10000)]
        assert next(n for n, p in enumerate(path) if p[0] > 0.5) == hit, "first step above one half"
        for n, w, tol in ((100, a, 5.1e-5), (1000, b, 5.1e-6), (10000, c, 5.1e-7)):
            assert close(path[n][1], w, tol), "table of Example 23.6"
        assert all(u[0] < v[0] for u, v in zip(path, path[1:])), "monotone"
        out[f"ex23.6_{p0}"] = [hit] + [path[n][1] for n in (100, 1000, 10000)]
    for gap, eta in ((0.3, 2.0), (1.0, 0.5)):  # (23.13)
        p = list(ascend((0, 0), (1 + gap, 1), eta, 20000))[-1]
        assert close(p[1] * 2 * eta * gap * 20000, 1, 0.01), "1-p ~ 1/(2 eta gap n)"
    # The estimate -G(z0)/(2 eta gap) of the steps to one half, with a small learning rate
    z0 = math.log(0.01 / 0.99)
    est = -(2 * z0 + math.exp(z0) - math.exp(-z0)) / (2 * 0.02)
    hit = next(n for n, p in enumerate(ascend(logits((0.01, 0.99)), (1, 0), 0.02, 4000)) if p[0] > 0.5)
    assert close(hit / est, 1, 0.01), "steps to one half"

    # Theorem 23.1: monotone flow, correct limit and the stated bound, including ties
    for r, p0 in (((1, 0.9, 0.1), (0.05, 0.05, 0.9)), ((1, 1, 0.5, 0), (0.02, 0.05, 0.6, 0.33))):
        m, best, dt = sum(x == max(r) for x in r), max(r), 0.02
        path = list(ascend(logits(p0), r, dt, 60000))
        js = [sum(a * b for a, b in zip(p, r)) for p in path]
        assert all(v >= u - 1e-13 for u, v in zip(js, js[1:])) and best - js[-1] < 0.01, "monotone, optimal limit"
        c2 = min(sum(a for a, x in zip(p, r) if x == best) ** 2 / m for p in path)
        assert all(best - j <= 1.01 / (c2 * dt * n) for n, j in enumerate(js) if n), "1/(c^2 t) bound"

    # Bad start of Mei et al.
    path = list(ascend(logits((0.01, 0.05, 0.94)), (1, 0.9, 0.1), 0.4, 8000))
    low = min(p[0] for p in path)
    hit = next(n for n, p in enumerate(path) if p[0] > 0.5)
    assert close(low, 0.0038, 5e-5) and hit == 7525, "bad start"
    out["bad_start"] = [low, hit]

    # Sampled updates without a baseline: probability that the better response is never sampled
    for eta, n, want, tol in ((0.1, 100, 6e-8, 1e-9), (5.0, 10000, 0.26, 5e-3)):
        theta, prob, half = [0.0, 0.0], 1.0, None
        for k in range(n):
            p = softmax(theta)
            prob *= p[1]
            theta = [theta[0] - eta * p[0], theta[1] + eta * (1 - p[1])]
            if k == n // 10 - 1:
                half = prob
        assert close(prob, want, tol), "never sampled"
        if eta == 5.0:
            assert close(math.log10(half / prob), 0.1, 0.005), "power n^(-1/(2 eta R_2))"
        out[f"never_sampled_{eta}"] = prob

    # Shared parameter (23.14) and Exercise 23.10
    def shared(theta, a=2.0):
        p = softmax((theta, -theta, 0))
        return p, a * p[0] + p[1]

    def climb(theta, a, steps=40000, lr=0.1, h=1e-6):
        for _ in range(steps):
            theta += lr * (shared(theta + h, a)[1] - shared(theta - h, a)[1]) / (2 * h)
        return shared(theta, a)[1]
    for x, pi in ((0.5, (0.143, 0.571, 0.286)), (0.3, (0.065, 0.719, 0.216))):
        assert all(close(g, w, 5.1e-4) for g, w in zip(shared(math.log(x))[0], pi)), "starting policies"
    assert close(shared(math.log(0.3))[1], 0.849, 5e-4), "starting reward"
    assert climb(math.log(0.5), 2) > 1.99 and close(climb(math.log(0.3), 2), 1, 0.01), "two end points"
    free = list(ascend(logits(shared(math.log(0.3))[0]), (2, 1, 0), 0.4, 20000))[-1]
    assert free[0] > 0.99, "independent logits reach the optimum from the same start"
    for a, want in ((2, (math.sqrt(3) - 1) / 2), (3, (math.sqrt(7) - 2) / 3)):
        lo, hi = 0.01, 1.0  # J decreases to the left of the minimum and increases to its right
        for _ in range(200):
            u, v = lo + (hi - lo) / 3, hi - (hi - lo) / 3
            lo, hi = (u, hi) if shared(math.log(u), a)[1] > shared(math.log(v), a)[1] else (lo, v)
        assert close(lo, want, 1e-6), "dividing point"
        out[f"dividing_point_{a}"] = lo
    assert close(climb(math.log(0.2), 3), 1, 0.01) and climb(math.log(0.23), 3) > 2.98, "Exercise 23.10"
    x = (-(1000 - 1) + math.sqrt(999 ** 2 + 1000)) / 1000
    assert close(2 * 1000 * x, 1, 0.01), "x_a ~ 1/(2a)"

    # KL penalty: exact recursion (23.15), geometric bound, and the rate in Figure 22.2
    ref, r, beta, eta = (0.3, 0.7), (1.0, 0.0), 0.5, 0.8
    star = math.log(0.3 / 0.7) + 1 / beta
    path = list(ascend(logits((0.05, 0.95)), r, eta, 400, ref, beta))
    z = [math.log(p[0] / p[1]) for p in path]
    m = min(p[0] * p[1] for p in (path[0], softmax((star, 0))))
    for n in range(20):
        assert close(z[n + 1] - star, (1 - 2 * eta * beta * path[n][0] * path[n][1]) * (z[n] - star), 1e-9), "(23.15)"
    assert all(abs(v - star) <= (1 - 2 * eta * beta * m) ** n * abs(z[0] - star) + 1e-9 for n, v in enumerate(z))
    q = (0.5, 0.25, 0.25)
    w = [a * math.exp(b) for a, b in zip(q, (2, 1, 0))]
    opt = [v / sum(w) for v in w]
    path = list(ascend(logits(q), (2, 1, 0), 0.3, 700, q, 1.0))
    err = [sum(abs(a - b) for a, b in zip(p, opt)) for p in path]
    rate = (err[700] / err[300]) ** (1 / 400)
    assert close(rate, 0.978, 6e-4), "linear rate of the Chapter 22 experiment"
    out["ch22_rate"] = rate

    # Q&A: end point and exponent for two penalties
    for beta, p_star, expo in ((1.0, 0.731, 0.39), (0.2, 0.993, 0.0027)):
        s = softmax((1 / beta, 0))[0]
        assert close(s, p_star, 5e-4) and close(2 * beta * s * (1 - s), expo, 0.0035 if beta == 1 else 5e-5)
    # Exercise 23.9
    hits, targets = [], [0.99, 0.999]
    for n, p in enumerate(ascend((0, 0), (0.5, 0), 0.1, 10300)):
        if targets and p[0] >= targets[0]:
            hits.append(n)
            targets.pop(0)
    assert abs(hits[0] - 1082) <= 3 and abs(hits[1] - hits[0] - 9046) <= 5, "Exercise 23.9"
    out["exercise_23_9"] = hits
    return out


def main() -> dict:
    out = {}
    # opening of 23.6: two constructed curves
    r1 = lambda c: curve(c, 0.6, 1, 1)
    r2 = lambda c: curve(c, 0.8, 1, 3)
    assert close(r1(1), 0.30, 1e-12) and close(r2(1), 0.20, 1e-12), "budget 1: method 1 leads"
    assert close(r1(10), 0.545, 5e-4) and close(r2(10), 0.615, 5e-4), "budget 10: method 2 leads"
    x = bisect(lambda c: r1(c) - r2(c), 0.5, 50)
    assert close(x, 5, 1e-9) and close(r1(x), 0.5, 1e-9), "curves cross at budget 5, height 0.5"
    out["crossing_opening"] = x

    # 23.6.1: dJ/dt equals squared gradient norm; symmetric start gives 3/2 J^2 (1-J)^2
    for pi in ((0.5, 0.25, 0.25), (0.05, 0.05, 0.9), (0.1, 0.3, 0.6)):
        th = [math.log(p) for p in pi]
        g = fd_grad(th)
        dt = 1e-5
        dj = (success([t + dt * v for t, v in zip(th, g)])
              - success([t - dt * v for t, v in zip(th, g)])) / (2 * dt)
        j = pi[0] + pi[1]
        assert close(dj, (1 - j) ** 2 * (pi[0] ** 2 + pi[1] ** 2 + j * j), 1e-7), "general speed (23.5)"
    for j, v in ((0.1, 0.01215), (0.5, 0.09375), (0.9, 0.01215), (0.99, 0.000147)):
        g = velocity(start(j))
        assert close(sum(z * z for z in g), v, 5e-7), "speeds in Example 23.4"
    t5, t9, t99 = hitting_times(0.1, (0.5, 0.9, 0.99))
    assert close(t5, 8.86, 0.01), "0.1 to 0.5"
    assert close(t9 - t5, 8.86, 0.01), "0.5 to 0.9"
    assert close(t99 - t9, 63.3, 0.05), "0.9 to 0.99"
    out.update(t_01_05=t5, t_05_09=t9 - t5, t_09_099=t99 - t9)
    j300 = flow_value(0.1, 3000)
    assert close((1 - j300) * 1.5 * 3000, 1, 0.01), "tail 1-J ~ 1/(1.5 t)"
    f100, f200 = 1 - flow_value(0.1, 100), 1 - flow_value(0.1, 200)
    assert close(f100, 0.0078, 5e-5) and close(f200, 0.0036, 5e-5), "doubling compute in the tail"
    out["failure_t100_t200"] = [f100, f200]

    # 23.6.2: interpretation of the fitted form
    for b, ratio in ((1, 81), (2, 9)):
        f = lambda s: bisect(lambda c: curve(c, 0.7, b, 5, 0.1) - (0.1 + s * 0.6), 1e-6, 1e6)
        assert close(f(0.9) / f(0.1), ratio, 1e-6), "10% to 90% of the gain costs 81^(1/B)"
    assert close(curve(5, 0.7, 1.7, 5, 0.1), 0.4, 1e-12), "half of the gain at the midpoint"
    assert close(curve(8, 0.7, 1.7, 2.5, 0.1), curve(16, 0.7, 1.7, 5, 0.1), 1e-12), \
        "halving the midpoint equals doubling compute"
    assert curve(2, 0.7, 2, 5) < curve(2, 0.7, 1, 5) and curve(20, 0.7, 2, 5) > curve(20, 0.7, 1, 5), \
        "larger B: lower before the midpoint, higher after"
    a1, a2, m1, m2, b, r0 = 0.55, 0.75, 1.0, 3.0, 1.5, 0.1
    xb = (((a1 - r0) * m2 ** b - (a2 - r0) * m1 ** b) / (a2 - a1)) ** (1 / b)
    xn = bisect(lambda c: curve(c, a1, b, m1, r0) - curve(c, a2, b, m2, r0), 0.01, 1e4)
    assert close(xb, xn, 1e-6), "crossing formula (23.10)"

    # Example 23.5: two parameter sets agree early, differ late
    s1, s2 = (0.65, 1.2, 2.0), (1.0, 0.9, 4.75)
    e1 = [curve(c, *s1) for c in (1, 2, 4, 100)]
    e2 = [curve(c, *s2) for c in (1, 2, 4, 100)]
    for got, want in ((e1, (0.197, 0.325, 0.453, 0.644)), (e2, (0.197, 0.315, 0.461, 0.939))):
        assert all(close(g, w, 5.1e-4) for g, w in zip(got, want)), "table of Example 23.5"
    tr = [curve(c, 0.8, 1, 3) for c in (1, 2, 4, 100)]
    assert all(close(g, w, 5.1e-4) for g, w in zip(tr, (0.2, 0.32, 0.457, 0.777)))
    assert max(abs(e[i] - tr[i]) for e in (e1, e2) for i in range(3)) <= 0.01
    want = {4: (0.56, 1.0, 0.56, 0.95), 8: (0.685, 1.0, 0.68, 0.92),
            16: (0.745, 0.885, 0.73, 0.83), 32: (0.77, 0.84, 0.76, 0.80)}
    for last, w in want.items():
        f = feasible(last)
        out[f"feasible_{last}"] = [round(v, 3) for v in f]
        assert close(f[0], w[0], 1e-9) and close(f[1], w[1], 1e-9), "ceiling interval"
        assert close(f[2], w[2], 0.0051) and close(f[3], w[3], 0.0051), "prediction interval"
        fine = feasible(last, na=1000, nb=200)
        assert all(close(u, v, 0.01) for u, v in zip(f, fine)), "a finer grid moves no endpoint by more than 0.01"
    assert close(math.sqrt(0.3 * 0.7 / 1000), 0.0145, 5e-5), "standard error with 1000 problems"

    # Q&A: a plateau that is not a ceiling
    for t, w in ((25, (0.95, 0.02, 0.48)), (50, (0.98, 0.04, 0.51)), (100, (0.99, 0.97, 0.98))):
        a, b_ = flow_value(0.1, t), flow_value(0.01, t)
        out[f"mixture_{t}"] = [a, b_, (a + b_) / 2]
        assert all(close(g, v, 0.0051) for g, v in zip((a, b_, (a + b_) / 2), w)), "mixture"

    ts = list(range(2, 51, 4))
    ys = [(flow_value(0.1, t, 400) + flow_value(0.01, t, 400)) / 2 for t in ts]
    fit = min((sum((curve(t, a / 100, b / 5, m, 0.055) - y) ** 2 for t, y in zip(ts, ys)), a / 100)
              for a in range(40, 101) for b in range(3, 26) for m in range(3, 31))
    assert close(fit[1], 0.50, 0.021), "saturating fit up to t=50 puts the ceiling near 0.5"
    out["mixture_fitted_ceiling"] = fit[1]

    # Exercise 23.6
    f = lambda m2: bisect(lambda c: curve(c, 0.5, 1, 2) - curve(c, 0.7, 1, m2), 1e-3, 1e3)
    assert close(f(6), 8, 1e-9) and close(curve(8, 0.5, 1, 2), 0.4, 1e-12)
    assert close(f(3), 0.5, 1e-9) and close(curve(0.5, 0.5, 1, 2), 0.1, 1e-12)
    out["exercise_22_6"] = [f(6), f(3)]
    # Exercise 23.7: P 1M tokens/step, Q 2M tokens/step
    p = lambda steps: curve(steps, 0.8, 1, 100)
    q = lambda steps: curve(steps, 0.8, 1, 60)
    assert close(p(100), 0.40, 1e-12) and close(q(100), 0.50, 1e-12), "same steps: Q ahead"
    assert close(q(100 / 2), 0.364, 5e-4), "same tokens: P ahead"
    out["exercise_22_7"] = [p(100), q(100), q(50)]
    # Exercise 23.8: correct label, random reward, label changed to 7
    pi = (0.6, 0.1, 0.3)
    score = [[(1.0 if y == i else 0.0) - pi[i] for i in range(3)] for y in range(3)]
    for mean_reward, want in (((1, 0, 0), (0.24, -0.06, -0.18)), ((0.5, 0.5, 0.5), (0, 0, 0)),
                              ((0, 1, 0), (-0.06, 0.09, -0.03))):
        g = [sum(pi[y] * mean_reward[y] * score[y][i] for y in range(3)) for i in range(3)]
        assert all(close(a, b, 1e-12) for a, b in zip(g, want)), "gradients in Exercise 23.8"
        change = pi[0] * sum(score[0][i] * g[i] for i in range(3))
        assert close(change, 0, 1e-12) if want[0] == 0 else change * want[0] > 0, "direction of the success rate"
        out[f"exercise_23_8_{mean_reward}"] = g
    # Section 23.2.4: coin rewards with standardized group advantages also average to zero
    total = [0.0] * 3
    for ys in itertools.product(range(3), repeat=3):
        for coins in itertools.product((0, 1), repeat=3):
            m = sum(coins) / 3
            sd = math.sqrt(sum((c - m) ** 2 for c in coins) / 3)
            weight = math.prod(pi[y] for y in ys) / 8
            for y, c in zip(ys, coins):
                for i in range(3):
                    total[i] += weight * (((c - m) / sd) if sd else 0.0) * score[y][i] / 3
    assert all(close(x, 0, 1e-12) for x in total), "random rewards: zero expected update at the sampling policy"
    out.update(convergence())
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
