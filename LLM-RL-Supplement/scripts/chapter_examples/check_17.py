"""Checks for Sections 17.3.5, 17.4.1, 17.5, 17.7, Theorem 17.1 and Exercises 17.5-17.6 (standard library only)."""
import itertools
import json
import math

WEIGHTS = (2, 1, 1, 1)
RUBRIC = {"A": (1, 1, 1, 0), "B": (0, 1, 1, 1), "C": (1, 0, 0, 0)}


def average(g, w=WEIGHTS):
    return sum(a * b for a, b in zip(w, g)) / sum(w)


def veto(g, w=WEIGHTS):
    return g[0] * average(g, w)


def centered(scores):
    mean = sum(scores) / len(scores)
    return [s - mean for s in scores]


def tilt(q, r, kappa, steps=4000):
    """Follow d pi / d kappa = pi (r - E r) by small multiplicative steps."""
    p, h = dict(q), kappa / steps
    for _ in range(steps):
        p = {y: p[y] * math.exp(h * r[y]) for y in p}
        z = sum(p.values())
        p = {y: v / z for y, v in p.items()}
    return p


def mean(p, f):
    return sum(p[y] * f[y] for y in p)


def near(a, b, tol, msg):
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b}"


def shaped_returns(gamma=0.9):
    """Enumerate two-step decisions and compare shaped with original values and advantages."""
    phi = {"s": -2.0, "l": 0.7, "r": -1.3, "end": 0.0}
    reward = {("s", 0): 0.2, ("s", 1): -0.5, ("l", 0): 1.0, ("l", 1): 0.0, ("r", 0): 0.3, ("r", 1): 2.0}
    nxt = {("s", 0): "l", ("s", 1): "r"}
    policy = {"s": (0.3, 0.7), "l": (0.6, 0.4), "r": (0.9, 0.1)}

    def solve(shape):
        v, q = {"end": 0.0}, {}
        for s in ("l", "r", "s"):
            for a in (0, 1):
                n = nxt.get((s, a), "end")
                r = reward[s, a] + (gamma * phi[n] - phi[s] if shape else 0.0)
                q[s, a] = r + gamma * v[n]
            v[s] = sum(p * q[s, a] for a, p in enumerate(policy[s]))
        return v, q

    (v, q), (vs, qs) = solve(False), solve(True)
    for s in ("s", "l", "r"):
        near(vs[s], v[s] - phi[s], 1e-12, "shaped value")
        for a in (0, 1):
            near(qs[s, a] - vs[s], q[s, a] - v[s], 1e-12, "shaped advantage")
    return vs["s"] - v["s"]


def token_rewards(reference, model):
    """beta = 1 log ratios of next-token probabilities, computed from response probabilities."""
    def mass(q, prefix):
        return sum(v for y, v in q.items() if y[:len(prefix)] == prefix)
    return {y: [math.log(mass(model, y[:t + 1]) / mass(model, y[:t])
                         / (mass(reference, y[:t + 1]) / mass(reference, y[:t])))
                for t in range(len(y))] for y in reference}


def implicit_rewards():
    """Sections 17.4.1 and 17.5, and Exercise 17.6."""
    rds, drs, rs = ("3+4", "=7", "EOS"), ("4+3", "=7", "EOS"), ("3+4", "EOS")
    ref = {rds: 0.5, drs: 0.25, rs: 0.25}
    model = {rds: 0.6, drs: 0.3, rs: 0.1}
    r = token_rewards(ref, model)
    want = {rds: (-0.069, 0.251, 0.0), drs: (0.182, 0.0, 0.0), rs: (-0.069, -0.847)}
    for y in ref:
        for g, w in zip(r[y], want[y], strict=True):
            near(g, w, 6e-4, "token reward")
        near(sum(r[y]), math.log(model[y] / ref[y]), 1e-12, "sum of token rewards")
        # (17.13): the prefix score is a soft average over continuations of the reference model.
        for t in range(len(y) + 1):
            matching = [z for z in ref if z[:t] == y[:t]]
            total = sum(ref[z] for z in matching)
            soft = sum(ref[z] / total * math.exp(sum(r[z])) for z in matching)
            near(math.log(soft), sum(r[y][:t]), 1e-12, "prefix score")
        # A zero terminal potential makes the shaping rewards of every response sum to zero.
        near(sum(r[y]) - math.log(model[y] / ref[y]), 0.0, 1e-12, "zero terminal potential")
    near(2 / 3 * 1.2 + 1 / 3 * 0.4, 0.933, 5e-4, "average after R")

    r = token_rewards(ref, {rds: 0.45, drs: 0.45, rs: 0.10})
    for g, w in zip(r[rds] + r[drs], (-0.310, 0.205, 0.0, 0.588, 0.0, 0.0), strict=True):
        near(g, w, 6e-4, "Exercise 17.6(a)")
    returns = [success + sum(r[y]) for y, success in ((rds, 1), (drs, 1), (rs, 0))]
    for g, w in zip(returns, (0.895, 1.588, -0.916), strict=True):
        near(g, w, 6e-4, "Exercise 17.6(b)")
    return returns


def main():
    out = {}
    avg = [average(RUBRIC[k]) for k in "ABC"]
    vet = [veto(RUBRIC[k]) for k in "ABC"]
    for got, want in ((avg, (0.8, 0.6, 0.4)), (vet, (0.8, 0.0, 0.4)),
                      (centered(avg), (0.2, 0.0, -0.2)), (centered(vet), (0.4, -0.4, 0.0))):
        for a, b in zip(got, want):
            near(a, b, 1e-12, "Example 17.1")
    out["average"], out["veto"] = avg, vet
    # Smallest integer weight for which every passing response beats every failing one.
    def separates(w1):
        w = (w1, 1, 1, 1)
        rest = list(itertools.product((0, 1), repeat=3))
        return min(average((1, *g), w) for g in rest) > max(average((0, *g), w) for g in rest)
    assert not separates(2) and not separates(3) and separates(3.01) and separates(4)
    out["smallest_integer_weight"] = 4
    # A judge that misses the required criterion with probability 0.1 on response A.
    flipped = (0, *RUBRIC["A"][1:])
    out["loss_average"] = 0.1 * (average(RUBRIC["A"]) - average(flipped))
    out["loss_veto"] = 0.1 * (veto(RUBRIC["A"]) - veto(flipped))
    near(out["loss_average"], 0.04, 1e-12, "average loss")
    near(out["loss_veto"], 0.08, 1e-12, "veto loss")

    # Example 17.2: a is in the rubric, b is not.
    q = {(0, 0): 0.1, (0, 1): 0.5, (1, 0): 0.3, (1, 1): 0.1}
    a, b = ({y: y[i] for y in q} for i in (0, 1))
    quality = {y: y[0] + 3 * y[1] for y in q}
    rows = {0: (0.400, 0.600, 2.200), 1: (0.644, 0.457, 2.017), 2: (0.831, 0.348, 1.877), 4: (0.973, 0.266, 1.770)}
    for kappa, want in rows.items():
        p = tilt(q, a, kappa)
        got = (mean(p, a), mean(p, b), mean(p, quality))
        for g, w in zip(got, want):
            near(g, w, 5.1e-4, f"Example 17.2 kappa={kappa}")
        out[f"kappa_{kappa}"] = got
        # (17.9): derivative equals covariance.
        h = 1e-3
        left = (mean(tilt(p, a, h, 1), quality) - mean(tilt(p, a, -h, 1), quality)) / (2 * h)
        cov = sum(p[y] * (a[y] - got[0]) * (quality[y] - got[2]) for y in p)
        near(left, cov, 1e-6, "derivative")
    near(sum(q[y] * a[y] * b[y] for y in q) - 0.4 * 0.6, -0.14, 1e-12, "initial covariance")

    # A weak judge that accepts half-satisfied responses.
    q3 = {"both": 0.1, "half": 0.4, "none": 0.5}
    weak, strong = {"both": 1, "half": 1, "none": 0}, {"both": 1, "half": 0, "none": 0}
    p = tilt(q3, weak, 12.0)
    near(mean(p, weak), 1.0, 1e-4, "weak score")
    near(mean(p, strong), 0.2, 1e-4, "strong score")
    gain_weak, gain_strong = mean(p, weak) - 0.5, mean(p, strong) - 0.1
    near(gain_strong / gain_weak, 0.2, 1e-9, "share of real gain")
    out["weak_strong"] = (mean(p, weak), mean(p, strong))

    out["implicit_returns"] = implicit_rewards()
    out["shaping_shift"] = shaped_returns()
    near(out["shaping_shift"], 2.0, 1e-12, "shaped value at the start")

    # Section 17.7: intersection over union of two axis-aligned boxes, by counting unit cells.
    def cells(x0, x1, y0, y1):
        return set(itertools.product(range(x0, x1), range(y0, y1)))
    m, n = cells(0, 2, 0, 2), cells(1, 3, 0, 2)
    out["iou"] = len(m & n) / len(m | n)
    near(out["iou"], 1 / 3, 1e-12, "IoU")

    # Exercise 17.5(b): quality a + lam * b with P(b|a=1)=0.5 and P(b|a=0)=0.9.
    for lam, sign in ((2.4, 1), (2.6, -1)):
        q2 = {(0, 0): 0.05, (0, 1): 0.45, (1, 0): 0.25, (1, 1): 0.25}
        u = {y: y[0] + lam * y[1] for y in q2}
        cover = {y: y[0] for y in q2}
        assert (mean(tilt(q2, cover, 2.0), u) - mean(q2, u)) * sign > 0
    both = {y: (y[0] + y[1]) / 2 for y in q2}
    near(tilt(q2, both, 60.0)[1, 1], 1.0, 1e-9, "both criteria")
    out["lambda_threshold"] = 1 / (0.9 - 0.5)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
