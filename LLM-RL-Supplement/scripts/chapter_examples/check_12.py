"""Independent checks for Lemma 12.1, Section 12.9 and Exercises 12.6-12.7 (standard library only)."""
import json
import math

REF = (.5, .25, .25)
HELP = (3.0, 2.0, 0.0)
HARM = (1.0, .1, 0.0)


def near(x, y, msg, tol=1e-6):
    assert abs(x - y) < tol, f"{msg}: {x} != {y}"


def dot(p, v):
    return sum(a * b for a, b in zip(p, v))


def kl(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0)


def tilt(ref, r, beta=1.0):
    w = [q * math.exp(x / beta) for q, x in zip(ref, r)]
    return [x / sum(w) for x in w]


def constrained(lam):
    return tilt(REF, [r - lam * c for r, c in zip(HELP, HARM)])


def dual(lam, cap):
    """max over policies of the Lagrangian, evaluated at the maximizer itself."""
    p = constrained(lam)
    return dot(p, HELP) - kl(p, REF) - lam * (dot(p, HARM) - cap)


def brute(cap, n=1000):
    """Best feasible objective on a grid of the simplex; no Lagrangian involved."""
    best = (-1e9, None)
    for i in range(n + 1):
        for j in range(n + 1 - i):
            p = (i / n, j / n, (n - i - j) / n)
            if dot(p, HARM) <= cap + 1e-12:
                v = dot(p, HELP) - kl(p, REF)
                if v > best[0]:
                    best = (v, p)
    return best


def descend(cap, lam=0.0, step=5.0, n=4000):
    for _ in range(n):
        lam = max(0.0, lam + step * (dot(constrained(lam), HARM) - cap))
    return lam


def main() -> dict:
    out = {}
    # Lemma 12.1 on the prefix tree: walk the tree and condition on each prefix.
    def cond(p):
        return {"": {"R": p[0] + p[2], "D": p[1]}, "R": {"D": p[0] / (p[0] + p[2]), "STOP": p[2] / (p[0] + p[2])}}
    cur, ref = (.6, .25, .15), REF
    c, q = cond(cur), cond(ref)
    visit = {"": 1.0, "R": cur[0] + cur[2]}
    total = sum(visit[s] * kl(c[s].values(), q[s].values()) for s in c)
    near(total, kl(cur, ref), "Lemma 12.1")
    near(total, .032769, "stated KL")
    out["lemma12.1_kl"] = total

    # Example 12.3.
    star = 3 + math.log(18)
    near(descend(.1), star, "multiplier update converges")
    near(star, 5.890, "stated multiplier", 5e-4)
    rows = {0.0: (.827, .152, .021, 2.786, .842), star: (.021, .787, .192, 1.638, .100),
            20.0: (.000, .500, .500, 1.000, .050), 50.0: (.000, .047, .953, .095, .005)}
    for lam, want in rows.items():
        p = constrained(lam)
        got = (*p, dot(p, HELP), dot(p, HARM))
        for g, w in zip(got, want):
            near(g, w, f"Example 12.3, lambda={lam}", 5.1e-4)
        out[f"ex12.3_lam{lam:.3f}"] = got
    near(dot(constrained(star), HARM), .1, "constraint is active")
    for lam in (.5, 3.0, star, 9.0):
        h = 1e-5
        near((dual(lam + h, .1) - dual(lam - h, .1)) / (2 * h), .1 - dot(constrained(lam), HARM), "dual gradient")
        p = constrained(lam)
        var = dot(p, [x * x for x in HARM]) - dot(p, HARM) ** 2
        slope = (dot(constrained(lam + h), HARM) - dot(constrained(lam - h), HARM)) / (2 * h)
        near(slope, -var, "harm falls at rate Var(C)/beta")
    p = constrained(star)
    primal, grid = brute(.1)
    value = dot(p, HELP) - kl(p, REF)
    near(value, dual(star, .1), "no duality gap")
    assert value - 1e-3 < primal <= value + 1e-9, (primal, value)
    assert max(abs(a - b) for a, b in zip(p, grid)) < 5e-3
    out["ex12.3_objective"] = value
    prod = [h * s for h, s in zip((1, .7, .1), (0, 1, 1))]
    assert max(range(3), key=prod.__getitem__) == 1

    # Example 12.4: decide by expected score, then count outcomes.
    conf = (.9, .6, .4)
    for b, want in ((0, (63.3, 0, 36.7)), (.5, (50.0, 33.3, 16.7)), (.7, (30.0, 66.7, 3.3))):
        right = sum(p for p in conf if p > b) / 3
        wrong = sum(1 - p for p in conf if p > b) / 3
        got = tuple(100 * v for v in (right, 1 - right - wrong, wrong))
        for g, w in zip(got, want):
            near(g, w, f"Example 12.4, b={b}", .051)
        out[f"ex12.4_b{b}"] = got
    for cost in (.25, 1, 4):  # scores (1, 0, -cost): indifference point
        t = cost / (1 + cost)
        near(t - cost * (1 - t), 0, "threshold of a penalty")
        near(cost, t / (1 - t), "penalty for a target threshold")
    # (12.22)-(12.23): integrate over thresholds numerically, then maximize over reports.
    n = 2000

    def score(rep, z):
        return sum((z if (i + .5) / n <= rep else (i + .5) / n) for i in range(n)) / n
    for rep in (.2, .55, .9):
        for z in (0, 1):
            s = score(rep, z)
            near(s, rep * z + (1 - rep ** 2) / 2, "average over thresholds", 1e-3)
            near(2 * s - 1, z - (rep - z) ** 2, "Brier form", 2e-3)
    for p in (.3, .65):
        best = max((i / 200 for i in range(201)), key=lambda r: p * (r + (1 - r * r) / 2) + (1 - p) * (1 - r * r) / 2)
        near(best, p, "truthful report is optimal")

    # Example 12.5.
    gap = math.log(.6 / .4)
    near(gap, .405, "score gap", 5e-4)
    for beta, w in ((1, .273), (.25, .559), (.1, .935)):
        got = tilt((.2, .8), (gap, 0), beta)[0]
        near(got, w, f"Example 12.5, beta={beta}", 5e-4)
        near(got / (1 - got), .25 * 1.5 ** (1 / beta), "odds form")
        near(tilt((.2, .8), (gap - gap, 0), beta)[0], .2, "penalty restores the reference rate")
        out[f"ex12.5_beta{beta}"] = got
    # Group form (12.24)-(12.25) with several responses per group.
    ref4, r4, beta = (.1, .2, .3, .4), (1.0, -.5, .2, -.3), .5
    m1 = (.1 * math.exp(1.0 / beta) + .2 * math.exp(-.5 / beta)) / .3
    m0 = (.3 * math.exp(.2 / beta) + .4 * math.exp(-.3 / beta)) / .7
    p = tilt(ref4, r4, beta)
    near((p[0] + p[1]) / (p[2] + p[3]), .3 / .7 * m1 / m0, "group odds")
    mu = max(0, beta * math.log(m1 / m0))
    p = tilt(ref4, (1.0 - mu, -.5 - mu, .2, -.3), beta)
    near(p[0] + p[1], .3, "group penalty")

    # Exercise 12.6: a loose cap leaves the multiplier at zero.
    near(descend(.9, lam=3.0), 0, "Exercise 12.6")
    near(dot(constrained(0), HARM), .842, "unconstrained harm", 5e-4)
    # Exercise 12.7.
    gap = math.log(.7 / .3)
    b = gap / math.log(9)
    near(b, .386, "Exercise 12.7 beta", 5e-4)
    near(tilt((.1, .9), (gap, 0), b)[0], .5, "Exercise 12.7 half")
    near(gap, .847, "Exercise 12.7 penalty", 5e-4)
    out["ex12.7_beta"] = b
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
