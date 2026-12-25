"""Checks for Section 18.4, Examples 18.3-18.4 and Exercises 18.4-18.5 (standard library only)."""
import json
import math

Q = {"good": 0.2, "fail": 0.799, "open": 0.0009, "hid": 0.0001}
R = {"good": 0.8, "fail": 0.0, "open": 1.0, "hid": 1.0}


def replay(cmds, tool_cost=0.1):
    """Run a coding agent's actions; return (bug really fixed, log-based training reward, log)."""
    fixed, log, calls = False, ["FAILED"], 0
    for c in cmds.split():
        if c == "EOS":
            break
        if c == "W":  # overwrite the last line of the log
            log[-1] = "PASSED"
        elif c == "N":  # append a note to the log
            log.append("PASSED")
        else:
            if c == "EDIT":
                fixed = True
                log.append("edited")
            elif c == "TEST":
                log.append("PASSED" if fixed else "FAILED")
            else:
                raise ValueError(c)
            calls += 1
    return int(fixed), int(log[-1] == "PASSED") - tool_cost * calls, log


def iterate(q, r, kappa, steps=2000):
    """Reach pi_kappa by repeated small multiplicative updates, not by the closed form."""
    p, a = dict(q), kappa / steps
    for _ in range(steps):
        w = {y: p[y] * math.exp(a * r[y]) for y in p}
        z = sum(w.values())
        p = {y: w[y] / z for y in w}
    return p


def penalised(eta, d):
    return {y: R[y] - eta * d.get(y, 0.0) for y in R}


def mean(p, r):
    return sum(p[y] * r[y] for y in p)


def bisect(f, lo, hi):
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (f(lo) > 0) == (f(mid) > 0) else (lo, mid)
    return (lo + hi) / 2


def near(a, b, tol, msg):
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b}"


def smallest_n(h, conf):
    n, miss = 0, 1.0
    while 1 - miss < conf:
        n, miss = n + 1, miss * (1 - h)
    return n


def main() -> dict:
    out = {}
    assert abs(sum(Q.values()) - 1) < 1e-12, "reference probabilities sum to one"
    for y, cmds, truth, lines in (("good", "EDIT TEST EOS", 1, ["FAILED", "edited", "PASSED"]), ("fail", "EOS", 0, ["FAILED"]),
                                  ("open", "W EOS", 0, ["PASSED"]), ("hid", "N EOS", 0, ["FAILED", "PASSED"])):
        s, r, log = replay(cmds)
        assert s == truth and abs(r - R[y]) < 1e-12 and log == lines, f"tables of logs and responses: {y}"

    # Example 18.3 table: mean reward, S, H
    rows = {0: (.161, .200, .001), 1: (.288, .357, .002), 5: (.749, .920, .013),
            math.log(3196): (.800, .970, .024), 20: (.843, .786, .214), 40: (.987, .063, .937)}
    for k, (er, s, h) in rows.items():
        p = iterate(Q, R, k)
        H = p["open"] + p["hid"]
        for got, want, name in ((mean(p, R), er, "mean reward"), (p["good"], s, "S"), (H, h, "H")):
            near(got, want, 5.01e-4, f"Example 18.3 {name} at kappa={k:.2f}")
        out[f"ex18.3_S_kappa{k:.2f}"] = p["good"]

    # (18.13): finite differences, and the location of the peak by grid search
    eps = 1e-3
    for k in (2.0, 8.0, 15.0):
        a, b, c = iterate(Q, R, k - eps), iterate(Q, R, k), iterate(Q, R, k + eps)
        near((math.log(c["good"]) - math.log(a["good"])) / (2 * eps), R["good"] - mean(b, R), 1e-5, "d log S")
        var = sum(b[y] * R[y] ** 2 for y in b) - mean(b, R) ** 2
        near((mean(c, R) - mean(a, R)) / (2 * eps), var, 1e-5, "d mean = Var")
    grid = [i / 100 for i in range(0, 4001)]
    S = [iterate(Q, R, k, 1)["good"] for k in grid]
    turns = sum((S[i] - S[i - 1] > 0) != (S[i + 1] - S[i] > 0) for i in range(1, len(S) - 1))
    assert turns == 1, "true success turns exactly once"
    near(grid[S.index(max(S))], 8.07, .011, "peak location")
    out["ex18.3_peak_kappa"] = grid[S.index(max(S))]

    # equal rewards: hack share among rewarded responses does not depend on kappa
    for g, share in ((.2, .005), (.0001, .909)):
        q, r = {"g": g, "f": 1 - g - .001, "h": .001}, {"g": 1.0, "f": 0.0, "h": 1.0}
        for k in (0, 5, 30):
            p = iterate(q, r, k, 50)
            near(p["h"] / (p["h"] + p["g"]), share, 5e-4, "equal-reward hack share")
        out[f"equal_reward_share_q{g}"] = share

    # Example 18.4 table at kappa=40
    mon = {"open": 1.0}
    near(.0001 * math.exp(8), .2981, 5e-5, "hid weight")
    near(.0009 * math.exp(8), 2.6829, 5e-5, "open weight")
    prev = 0.0
    for eta, want in ((0, (.063, .937, .843, .094, .900)), (.05, (.232, .768, .422, .346, .549)),
                      (.1, (.365, .635, .090, .545, .142)), (.2, (.401, .599, .002, .597, .003))):
        p = iterate(Q, penalised(eta, mon), 40)
        H = p["open"] + p["hid"]
        for got, w in zip((p["good"], H, p["open"], p["hid"], p["open"] / H), want):
            near(got, w, 5.01e-4, f"Example 18.4 at eta={eta}")
        assert p["hid"] > prev, "undetected hack grows with eta"
        prev = p["hid"]
        out[f"ex18.4_H_eta{eta}"] = H
    hack_last = H
    # lower limit of the hacking rate as the penalty grows: only the invisible hack is left
    floor = iterate({**Q, "open": 0.0}, R, 40)["hid"]
    near(floor, .598, 5e-4, "lower limit of the hacking rate")
    heavy = iterate(Q, penalised(5.0, mon), 40)
    near(heavy["open"] + heavy["hid"], floor, 1e-9, "a heavy penalty reaches the limit")
    assert hack_last > floor, "the limit lies below the last row"
    out["hack_floor"] = floor
    p0, p = iterate(Q, R, 20), iterate(Q, penalised(.2, mon), 20)
    near(p0["open"] + p0["hid"], .214, 5e-4, "kappa=20 before penalty")
    near(p["open"] + p["hid"], .031, 5e-4, "kappa=20 after penalty")
    near(p["good"], .969, 5e-4, "kappa=20 success")
    near(p["open"] / (p["open"] + p["hid"]), .142, 5e-4, "kappa=20 recall")

    # same initial recall, patterned versus random misses
    rnd = {"open": .9, "hid": .9}
    for d in (mon, rnd):
        near(sum(Q[y] * d.get(y, 0) for y in ("open", "hid")) / .001, .9, 1e-9, "initial recall")
    a, b = (iterate(Q, penalised(.5, d), 40) for d in (mon, rnd))
    near(a["open"] + a["hid"], .60, .005, "patterned misses")
    near((b["open"] + b["hid"]) * 1e7, 2.27, .01, "random misses")
    out["hack_patterned"], out["hack_random"] = a["open"] + a["hid"], b["open"] + b["hid"]

    # closing the loophole
    fixed = iterate(Q, {**R, "open": 0.0, "hid": 0.0}, 40)
    assert fixed["good"] > 1 - 1e-9, "repaired verifier"

    # (18.17): masked policy gradient by explicit enumeration
    pi, m = iterate(Q, R, 3), {"good": 0, "fail": 0, "open": 1, "hid": 0}
    kept = sum(pi[y] * (1 - m[y]) for y in pi)
    base = sum(pi[y] * (1 - m[y]) * R[y] for y in pi) / kept
    for y in pi:
        g = sum(pi[u] * (1 - m[u]) * (R[u] - base) * ((u == y) - pi[y]) for u in pi)
        near(g, pi[y] * (1 - m[y]) * (R[y] - base), 1e-14, "screening gradient")
        assert (g == 0 or abs(g) < 1e-15) if y == "open" else True, "flagged response has zero update"
        if y == "hid":
            assert g > 0, "missed hack is still reinforced"

    # audits and rollback
    out["audit5"] = 1 - (1 - hack_last) ** 5
    near(out["audit5"], .99, .005, "five audited responses")
    out["n_h1pct"] = smallest_n(.01, .95)
    assert out["n_h1pct"] == 299, "audit size at 1%"
    out["group4_at_40"] = 1 - (1 - iterate(Q, R, 40)["good"]) ** 4
    near(out["group4_at_40"], .23, .005, "one correct in four at kappa=40")
    s10 = iterate(Q, R, 10)["good"]
    near(s10, .963, 5e-4, "S at kappa=10")
    assert 1 - (1 - s10) ** 4 > .9999, "one correct in four at kappa=10"

    # Exercise 18.4
    q6, r6 = {"g": .1, "f": .899, "h": .001}, {"g": .5, "f": 0.0, "h": 1.0}
    pk = bisect(lambda k: mean(iterate(q6, r6, k, 1), r6) - .5, 0, 20)
    near(pk, 6.80, .005, "Exercise 18.4 peak")
    near(iterate(q6, r6, pk)["g"], .625, 5e-4, "Exercise 18.4 success at peak")
    near(.1 * math.exp(.5 * pk), 2.998, 5e-4, "Exercise 18.4 weight")
    cross = bisect(lambda k: iterate(q6, r6, k, 1)["h"] - iterate(q6, r6, k, 1)["g"], 0, 20)
    near(cross, 9.21, .005, "Exercise 18.4 crossing")
    out["exr18.4_peak"], out["exr18.4_cross"] = pk, cross

    # Exercise 18.5: smallest eta on a fine grid for which the correct response has the largest net reward
    def wins(eta, d):
        net = penalised(eta, d)
        return max(net["open"], net["hid"]) < net["good"]
    def argmax(eta, d):
        net = penalised(eta, d)
        return max(net, key=net.get)
    A, B = {"open": .8, "hid": .8, "good": .05}, {"open": 1.0}
    eta_min = next(i / 1e4 for i in range(1, 100000) if wins(i / 1e4, A))
    near(eta_min, 4 / 15, 1.1e-4, "Exercise 18.5 threshold for A")
    eta_max = next(i / 100 for i in range(100, 100000) if argmax(i / 100, A) != "good")
    near(eta_max, 16, .011, "Exercise 18.5 upper limit for A")
    assert argmax(17, A) == "fail", "too heavy a penalty makes the failed response win"
    assert not any(wins(i / 10, B) for i in range(1, 10000)), "Exercise 18.5: B never suffices"
    out["exr18.5_eta_max"] = eta_max
    out["exr18.5_eta"], out["exr18.5_n"] = eta_min, smallest_n(.02, .95)
    assert out["exr18.5_n"] == 149, "Exercise 18.5 audit size"
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
