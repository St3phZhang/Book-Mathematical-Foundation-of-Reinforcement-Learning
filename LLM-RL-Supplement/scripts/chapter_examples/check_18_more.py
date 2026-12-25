"""Checks for Lemma 18.1, Theorem 18.1, Sections 18.3.3 and 18.4.3-18.4.4, and Exercise 18.6 (standard library only)."""
import json
import math
import random

Q = {"good": 0.2, "fail": 0.799, "open": 0.0009, "hid": 0.0001}
R = {"good": 0.8, "fail": 0.0, "open": 1.0, "hid": 1.0}


def near(a, b, tol, msg):
    assert abs(a - b) <= tol, f"{msg}: {a} vs {b}"


def policy(q, r, kappa):
    top = max(r.values())
    w = {y: q[y] * math.exp(kappa * (r[y] - top)) for y in q}
    z = sum(w.values())
    return {y: v / z for y, v in w.items()}


def log_z(q, r, kappa):
    return math.log(sum(q[y] * math.exp(kappa * r[y]) for y in q))


def softmax(z):
    top = max(z)
    e = [math.exp(v - top) for v in z]
    return [v / sum(e) for v in e]


def entropy(p):
    return -sum(v * math.log(v) for v in p if v > 0)


def recall(r):
    p = policy(Q, r, 40)
    return p["open"] / (p["open"] + p["hid"])


def main():
    out, rng = {}, random.Random(0)
    # Lemma 18.1 with random logits and directions: the error shrinks like eta squared.
    for _ in range(20):
        z = [rng.gauss(0, 1) for _ in range(5)]
        u = [rng.gauss(0, 1) for _ in range(5)]
        p = softmax(z)
        lp = [math.log(v) for v in p]
        cov = sum(a * b * c for a, b, c in zip(p, lp, u)) - sum(a * b for a, b in zip(p, lp)) * sum(a * c for a, c in zip(p, u))
        err = [abs(entropy(softmax([a + eta * b for a, b in zip(z, u)])) - entropy(p) + eta * cov) for eta in (1e-2, 1e-3)]
        assert err[1] < err[0] / 50 or err[1] < 1e-10
    # Derivatives of log Z by finite differences.
    for kappa in (0.0, 5.0, 20.0):
        h, p = 1e-3, policy(Q, R, kappa)
        m = sum(p[y] * R[y] for y in p)
        var = sum(p[y] * (R[y] - m) ** 2 for y in p)
        near((log_z(Q, R, kappa + h) - log_z(Q, R, kappa - h)) / (2 * h), m, 1e-6, "first derivative")
        near((log_z(Q, R, kappa + h) - 2 * log_z(Q, R, kappa) + log_z(Q, R, kappa - h)) / h**2, var, 1e-4, "second derivative")
    # Theorem 18.1 on random instances satisfying its conditions.
    tested = 0
    while tested < 50:
        r = {i: rng.random() for i in range(5)}
        q = {i: rng.random() ** 4 + 1e-6 for i in range(5)}
        z = sum(q.values())
        q = {i: v / z for i, v in q.items()}
        if not (sum(q[i] * r[i] for i in q) < r[0] - 0.01 and max(r.values()) > r[0] + 0.05):
            continue
        s = [policy(q, r, 0.25 * k)[0] for k in range(1600)]
        signs = [b > a for a, b in zip(s, s[1:]) if a > 1e-9]
        assert signs[0] and sum(a != b for a, b in zip(signs, signs[1:])) == 1
        tested += 1
    out["theorem_instances"] = tested
    # Section 18.3.3: deterministic positions at Start 1.
    responses = {"3+4 =7 EOS": 0.5, "4+3 =7 EOS": 0.25, "3+4 EOS": 0.25}
    free, total = 0.0, 0.0
    for response, prob in responses.items():
        toks = response.split()
        for t in range(len(toks)):
            options = {o.split()[t] for o in responses if o.split()[:t] == toks[:t]}
            total += prob
            free += prob * (len(options) > 1)
    out["expected_length"], out["determined_tokens"] = total, total - free
    near(total, 2.75, 1e-12, "length")
    near(total - free, 1.0, 1e-12, "determined tokens")
    # Section 18.4.3 and Exercise 18.6: only a fraction eps of samples receives the penalty 0.2.
    for eps, want in ((0.0, 0.900), (0.01, 0.893), (0.1, 0.802), (1.0, 0.003)):
        got = recall({**R, "open": 1 - eps * 0.2})
        near(got, want, 5.1e-4, f"recall eps={eps}")
        out[f"recall_{eps}"] = got
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if recall({**R, "open": 1 - mid * 0.2}) > 0.5 else (lo, mid)
    out["eps_half"] = lo
    near(lo, math.log(9) / 8, 1e-9, "eps for recall one half")
    near(lo, 0.275, 5e-4, "eps rounded")
    # Section 18.4.4: a runtime filter makes W a no-op, so W EOS earns what EOS earns.
    p = policy(Q, {**R, "open": 0.0}, 40)
    out["filtered"] = (p["good"], p["hid"])
    near(p["hid"], 0.598, 1e-3, "hidden hack with a filter")
    p = policy(Q, {**R, "open": 0.0, "hid": 0.0}, 40)
    assert p["good"] > 1 - 1e-9
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
