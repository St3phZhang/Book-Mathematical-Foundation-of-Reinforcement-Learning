"""Independent checks for Lemma 12.1, Sections 12.9-12.11 and Exercises 12.6-12.9 (standard library only)."""
import json
import math
import statistics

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


def cov(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / len(x)


def unsure_rewards():
    """Section 12.10: (12.26)-(12.29), Examples 12.6-12.7 and Exercise 12.8."""
    out = {}
    # (12.26): tilt a normal error numerically and average it.
    sigma, beta = .8, .5
    grid = [-12 + i * .001 for i in range(24001)]
    w = [math.exp(-e * e / (2 * sigma ** 2) + e / beta) for e in grid]
    near(sum(a * e for a, e in zip(w, grid)) / sum(w), sigma ** 2 / beta, "inflation of a normal error", 1e-6)

    truth = (2, 1, 0)
    models = ((2.0, 1.0, 2.9), (1.8, 1.2, .4), (2.2, .8, .6))
    cols = list(zip(*models))
    mean = [statistics.fmean(c) for c in cols]
    sd = [statistics.pstdev(c) for c in cols]
    near(sd[2], 1.134, "disagreement on y_C", 5e-4)
    rows = {"truth": (truth, .009, 1.920), "model1": (models[0], .739, .505), "model2": (models[1], .026, 1.821),
            "model3": (models[2], .019, 1.932), "mean": (mean, .104, 1.736),
            "lcb": ([m - s for m, s in zip(mean, sd)], .016, 1.905), "min": ([min(c) for c in cols], .028, 1.883)}
    for name, (r, pc, value) in rows.items():
        p = tilt(REF, r, .5)
        near(p[2], pc, f"Example 12.6, {name}: y_C", 5.1e-4)
        near(dot(p, truth), value, f"Example 12.6, {name}: true reward", 5.1e-4)
        out[f"ex12.6_{name}"] = (p[2], dot(p, truth))
    for got, want in zip(rows["lcb"][0], (1.837, .837, .166)):
        near(got, want, "lower confidence scores", 5.1e-4)
    near(dot(REF, truth), 1.25, "true reward of the reference policy")

    # (12.28): averaging parameters versus averaging scores for a smooth nonlinear score.
    f = lambda a, b: math.tanh(a) * math.exp(b)
    for h in (.1, .01):
        pts = [(.3 + h * u, -.2 + h * v) for u, v in ((1, .4), (-.5, 1), (.2, -.9))]
        gap = f(*(statistics.fmean(c) for c in zip(*pts))) - statistics.fmean(f(*q) for q in pts)
        assert abs(gap) < 2 * h * h, "difference is second order in the distance"

    # Example 12.7 and (12.29).
    content, length = (0, 0, 2, 2), (1, 3, 3, 5)
    score = [u + .5 * n for u, n in zip(content, length)]
    assert score == [.5, 1.5, 3.5, 4.5]
    slope = cov(score, length) / cov(length, length)
    near(slope, 1.0, "naive slope")
    near(slope, .5 + cov(content, length) / cov(length, length), "(12.29)")
    left = [r - slope * n for r, n in zip(score, length)]
    assert left == [-.5, -1.5, .5, -.5] and left[0] == left[3]
    near(cov(left, length), 0, "naive deduction removes all correlation with length")
    for i, j in ((0, 1), (2, 3)):
        near((score[j] - score[i]) / (length[j] - length[i]), .5, "slope with content fixed")
    assert [r - .5 * n for r, n in zip(score, length)] == [0, 0, 2, 2]
    out["ex12.7_slope"] = slope

    # Exercise 12.8: bisect for the coefficient at which y_C falls below y_B.
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean[2] - mid * sd[2] > mean[1] - mid * sd[1] else (lo, mid)
    near(lo, .309, "Exercise 12.8", 5e-4)
    out["exercise12.8"] = lo
    return out


def tradeoffs():
    """Section 12.11: (12.30), Example 12.8 and Exercise 12.9."""
    out = {}
    odds = (7 / 3) ** 4
    near(odds / (1 + odds), .967, "pooled preferences", 5e-4)
    near(tilt((.5, .5), (math.log(7 / 3), 0), .25)[0], .967, "pooled preferences, direct", 5e-4)

    r1, r2 = (3, 2, 0), (0, 2, 3)
    p1, p2 = tilt(REF, r1), tilt(REF, r2)
    exact = tilt(REF, [(a + b) / 2 for a, b in zip(r1, r2)])

    def pool(ps, w):
        q = [math.prod(p[i] ** a for p, a in zip(ps, w)) for i in range(len(ps[0]))]
        return [v / sum(q) for v in q]
    geo = pool((p1, p2), (.5, .5))
    # Token by token: first token (3+4, 4+3), then (=7, EOS) after 3+4.
    def split(p):
        root = p[0] + p[2]
        return (root, 1 - root), (p[0] / root, p[2] / root)
    (a1, b1), (a2, b2) = split(p1), split(p2)
    near(a1[0], .848, "user 1 chooses R", 5e-4)
    near(a2[0], .749, "user 2 chooses R", 5e-4)
    root, after = pool((a1, a2), (.5, .5)), pool((b1, b2), (.5, .5))
    token = (root[0] * after[0], root[1], root[0] * after[1])
    near(root[0], .803, "token-level probability of R", 5e-4)
    near(exact[0] + exact[2], .645, "exact probability of R", 5e-4)
    table = ((p1, (.827, .152, .021, 2.786, .366)), (p2, (.068, .251, .681, .705, 2.546)),
             (geo, (.430, .355, .215, 2.000, 1.355)), (token, (.535, .197, .268, 2.000, 1.197)))
    for i, (p, want) in enumerate(table):
        for g, w in zip((*p, dot(p, r1), dot(p, r2)), want):
            near(g, w, f"Example 12.8, row {i + 1}", 5.1e-4)
    for g, e in zip(geo, exact):
        near(g, e, "geometric mean equals the optimum of the mixed reward")
    near((p1[1] + p2[1]) / 2, .201, "random mixture", 5e-4)

    value = lambda r: math.log(2 / 3 * math.exp(r[0]) + 1 / 3 * math.exp(r[2]))
    near(value(r1), 2.619, "V_1(R)", 5e-4)
    near(value(r2), 1.996, "V_2(R)", 5e-4)
    near(value((1.5, 2, 1.5)), 1.5, "V_w(R)")
    for w in (.1, .4, .8):  # Hoelder: V_w <= weighted average of the V_m
        mixed = [w * a + (1 - w) * b for a, b in zip(r1, r2)]
        assert value(mixed) <= w * value(r1) + (1 - w) * value(r2) + 1e-12

    # Three rewards with unequal weights and another beta.
    rs, ws = ((1, .2, -1), (0, 2, .5), (.3, -1, 1)), (.2, .5, .3)
    mixed = [sum(a * r[i] for a, r in zip(ws, rs)) for i in range(3)]
    for g, e in zip(pool([tilt(REF, r, .7) for r in rs], ws), tilt(REF, mixed, .7)):
        near(g, e, "(12.30) in general")
    # Exercise 12.9.
    p = pool(((.8, .2), (.2, .8)), (.75, .25))
    near(p[0], 2 / 3, "Exercise 12.9")
    back = tilt((.5, .5), (.75 * math.log(4), .25 * math.log(4)))
    near(back[0], p[0], "Exercise 12.9 from the rewards")
    near(.75 * .8 + .25 * .2, .65, "Exercise 12.9 mixture")
    out["ex12.8_exact"], out["ex12.8_token"], out["exercise12.9"] = exact, token, p[0]
    return out


def main() -> dict:
    out = {}
    # Lemma 12.1 on the prefix tree: walk the tree and condition on each prefix.
    def cond(p):
        return {"": {"3+4": p[0] + p[2], "4+3": p[1]}, "3+4": {"=7": p[0] / (p[0] + p[2]), "EOS": p[2] / (p[0] + p[2])}}
    cur, ref = (.6, .25, .15), REF
    c, q = cond(cur), cond(ref)
    visit = {"": 1.0, "3+4": cur[0] + cur[2]}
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
    out.update(unsure_rewards())
    out.update(tradeoffs())
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
