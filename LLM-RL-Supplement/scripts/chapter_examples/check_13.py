"""Independent checks for Sections 13.2, 13.3, 13.5, 13.9 and the exercises (standard library only)."""
import json
import math
import random

GAMMA = 1.0
# Grid tree. A state is a tuple of actions already taken.
TREE = {(): ("3+4", "4+3"), ("3+4",): ("=7", "EOS"), ("3+4", "=7"): ("EOS",),
        ("4+3",): ("=7",), ("4+3", "=7"): ("EOS",)}
REWARD = {("3+4", "=7", "EOS"): 2.0, ("4+3", "=7", "EOS"): 1.0, ("3+4", "EOS"): 0.0}


def sig(z):
    return 1 / (1 + math.exp(-z))


def logit(p):
    return math.log(p / (1 - p))


Z = {(): logit(.75), ("3+4",): logit(2 / 3)}  # logits of the first listed action


def prob(z, s, a):
    acts = TREE[s]
    if len(acts) == 1:
        return 1.0
    p = sig(z[s])
    return p if a == acts[0] else 1 - p


def paths(z):
    """All complete responses with probabilities, enumerated from the tree."""
    out, stack = [], [((), 1.0)]
    while stack:
        s, p = stack.pop()
        if s in REWARD:
            out.append((s, p))
            continue
        stack += [(s + (a,), p * prob(z, s, a)) for a in TREE[s]]
    return out


def J(z):
    return sum(p * REWARD[y] for y, p in paths(z))


def true_value(s):
    m = [(p, REWARD[y]) for y, p in paths(Z) if y[:len(s)] == s]
    return sum(p * r for p, r in m) / sum(p for p, _ in m)


def fd(node, h=1e-6):
    a, b = dict(Z), dict(Z)
    a[node] += h
    b[node] -= h
    return (J(a) - J(b)) / (2 * h)


VPI = {s: true_value(s) for s in TREE}


def gae(y, V, lam):
    """Backward recursion on one response; value after termination is zero."""
    T, A, adv = len(y), 0.0, [0.0] * len(y)
    for t in reversed(range(T)):
        r = REWARD[y] if t == T - 1 else 0.0
        nxt = 0.0 if t == T - 1 else V[y[:t + 1]]
        A = r + GAMMA * nxt - V[y[:t]] + GAMMA * lam * A
        adv[t] = A
    return adv


def score(s, a):
    """d log pi(a|s) / d logit, by finite differences."""
    h = 1e-6
    a_, b_ = dict(Z), dict(Z)
    a_[s] += h
    b_[s] -= h
    return (math.log(prob(a_, s, a)) - math.log(prob(b_, s, a))) / (2 * h)


def grad_stats(V, lam, node):
    """Mean and variance of the one-sample gradient at a node; lam may depend on T."""
    m = q = 0.0
    for y, p in paths(Z):
        k = len(node)
        g = 0.0
        if y[:k] == node:
            l_ = lam(len(y)) if callable(lam) else lam
            g = score(node, y[k]) * gae(y, V, l_)[k]
        m += p * g
        q += p * g * g
    return m, q - m * m


def cond_adv(V, lam, s, a):
    n = d = 0.0
    for y, p in paths(Z):
        if y[:len(s) + 1] == s + (a,):
            l_ = lam(len(y)) if callable(lam) else lam
            n += p * gae(y, V, l_)[len(s)]
            d += p
    return n / d


def near(x, y, msg, tol=1e-6):
    assert abs(x - y) < tol, f"{msg}: {x} != {y}"


def check_derivations(out):
    """Derivations written out in Sections 13.2, 13.3, 13.5, 13.9.1 and 13.9.4."""
    # (13.3): a reward received at step 1 times the score at step 2 averages to zero.
    first = {"3+4": 0.7, "4+3": -0.4}
    m = sum(p * first[y[0]] * (score(("3+4",), y[1]) if y[0] == "3+4" else 0) for y, p in paths(Z))
    near(m, 0, "past reward times current score", 1e-9)
    # (13.5)-(13.7): mixture of n-step estimators against the backward recursion.
    rnd = random.Random(1)
    H, g, lam = 6, .9, .7
    r = [rnd.random() for _ in range(H)]
    V = [rnd.random() for _ in range(H)] + [0.0]

    def nstep(V, n):
        return sum(g ** l * r[l] for l in range(n)) + g ** n * V[n] - V[0]

    def mixture(V, lam):
        w = [(1 - lam) * lam ** (n - 1) for n in range(1, H)] + [lam ** (H - 1)]
        near(sum(w), 1, "mixture weights sum to one", 1e-12)
        return sum(a * nstep(V, n + 1) for n, a in enumerate(w))

    def recursion(V, lam):
        A = 0.0
        for t in reversed(range(H)):
            A = r[t] + g * V[t + 1] - V[t] + g * lam * A
        return A
    for l_ in (0.0, .5, lam, 1.0):
        near(mixture(V, l_), recursion(V, l_), "mixture equals recursion", 1e-12)
    w = [.5, .25, .25]
    assert [sum(w[l:]) for l in range(3)] == [1, .5, .25]
    # Value error identity, including the boundary term of a truncated segment.
    for tail in (0.0, .37):
        e = [rnd.uniform(-1, 1) for _ in range(H)] + [tail]
        W = [v + d for v, d in zip(V, e)]
        want = (-e[0] + g * (1 - lam) * sum((g * lam) ** (l - 1) * e[l] for l in range(1, H))
                + g * (g * lam) ** (H - 1) * tail)
        near(recursion(W, lam) - recursion(V, lam), want, "value error in GAE", 1e-12)
    # Section 13.5: Hessian of KL(old || new) equals E[u u^T] (three-action softmax).
    def pi(z):
        q = [math.exp(v) for v in z]
        return [v / sum(q) for v in q]
    z0 = [.3, -.5, .9]
    p0, h = pi(z0), 1e-4

    def kl(z):
        return sum(a * math.log(a / b) for a, b in zip(p0, pi(z)))
    for i in range(3):
        for j in range(3):
            def at(a, b):
                z = list(z0)
                z[i] += a * h
                z[j] += b * h
                return kl(z)
            hess = (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1)) / (4 * h * h)
            fisher = sum(p0[a] * ((a == i) - p0[i]) * ((a == j) - p0[j]) for a in range(3))
            near(hess, fisher, "KL Hessian equals Fisher matrix", 1e-5)
    # Section 13.9.1: the exact value averages to 1.25 after one, two and three steps.
    for l in (1, 2, 3):
        x = sum(p * (VPI[y[:l]] if l < len(y) else REWARD[y]) for y, p in paths(Z))
        near(x, 1.25, "exact value has constant expectation")
        out[f"mean_exact_value_after_{l}"] = x
    for lam in (0.0, .5, .95, 1.0):
        for V, e in ((VPI, {s: 0 for s in TREE}),
                     ({s: v + .1 * i - .2 for i, (s, v) in enumerate(VPI.items())},
                      {s: .1 * i - .2 for i, s in enumerate(VPI)})):
            lhs = sum(p * (gae(y, V, lam)[0] + V[()]) for y, p in paths(Z)) - VPI[()]
            rhs = (1 - lam) * sum(p * sum(lam ** (l - 1) * e[y[:l]] for l in range(1, len(y)))
                                  for y, p in paths(Z))
            near(lhs, rhs, "(13.22) with random length", 1e-9)
    # Section 13.9.4: high explained variance without any within-problem signal.
    true, pred = (.1, .2, .8, .9), (.15, .15, .85, .85)
    mean = sum(true) / 4
    ev = 1 - sum((a - b) ** 2 for a, b in zip(true, pred)) / sum((a - mean) ** 2 for a in true)
    near(ev, .98, "explained variance", 1e-9)
    out["explained_variance_example"] = ev


def main() -> dict:
    out = {}
    check_derivations(out)
    near(J(Z), 1.25, "mean reward")
    near(VPI[("3+4",)], 4 / 3, "true value after 3+4")
    # Weights in (13.21): perturb each input of the backward recursion.
    lam, T = .7, 6
    rnd = random.Random(0)
    V = [rnd.random() for _ in range(T)]

    def chain(V, R, lam):
        A, adv = 0.0, [0.0] * len(V)
        for t in reversed(range(len(V))):
            last = t == len(V) - 1
            A = (R if last else V[t + 1]) - V[t] + lam * A
            adv[t] = A
        return adv
    base = chain(V, 1.0, lam)[0]
    wR = chain(V, 2.0, lam)[0] - base
    near(wR, lam ** (T - 1), "weight of terminal reward")
    tot = wR
    for l in range(1, T):
        W = list(V)
        W[l] += 1
        w = chain(W, 1.0, lam)[0] - base
        near(w, (1 - lam) * lam ** (l - 1), f"weight of value at distance {l}")
        tot += w
    near(tot, 1, "weights sum to one")
    near(chain([1.2, 1.5, 1.8], 2.0, .5)[0], .5, "agrees with Section 13.3.3")
    # Constant value c: advantage is lam**(T-t) * (R-c).
    c = .4
    for t, a in enumerate(chain([c] * T, 1.0, lam)):
        near(a, lam ** (T - 1 - t) * (1 - c), "constant critic")
    # Reward weight at distance 100 and 1000, by a chain with 101/1001 tokens.
    for n in (20, 100, 1000):
        w = chain([0.0] * (n + 1), 1.0, .95)[0]
        out[f"reward_weight_lambda0.95_distance{n}"] = w
    near(out["reward_weight_lambda0.95_distance20"], .358, "distance 20", 1e-3)
    near(out["reward_weight_lambda0.95_distance100"], .0059, "distance 100", 5e-5)
    near(out["reward_weight_lambda0.95_distance1000"] * 1e23, 5.3, "distance 1000", .1)
    # Main table: critic V(s1)=1.25, V(R)=2, V(D)=1, V(RD)=2, V(DR)=1.
    bad = {(): 1.25, ("3+4",): 2.0, ("4+3",): 1.0, ("3+4", "=7"): 2.0, ("4+3", "=7"): 1.0}
    near(fd(()), .0625, "true root gradient")
    near(fd(("3+4",)), 1 / 3, "true gradient at 3+4 (includes visit probability)", 1e-6)
    want = {0.0: (.75, -.25, .1875, 0.0), .5: (5 / 12, -.25, .125, .01171875),
            1.0: (1 / 12, -.25, .0625, .046875)}
    for lam, (aR, aD, g, v) in want.items():
        near(cond_adv(bad, lam, (), "3+4"), aR, "E[A|3+4]")
        near(cond_adv(bad, lam, (), "4+3"), aD, "E[A|4+3]")
        m, var = grad_stats(bad, lam, ())
        near(m, g, "root gradient")
        near(var, v, "root variance")
        out[f"root_grad_lam{lam}"], out[f"root_var_lam{lam}"] = m, var
        near(grad_stats(bad, lam, ("3+4",))[0], 1 / 3, "own-state error is only a baseline")
        for N in (1, 64):
            out[f"mse_lam{lam}_N{N}"] = (m - .0625) ** 2 + var / N
    near(cond_adv(bad, 0, ("3+4",), "=7"), 0, "A(=7|3+4) with bad critic")
    near(cond_adv(bad, 0, ("3+4",), "EOS"), -2, "A(EOS|3+4) with bad critic")
    near(cond_adv(VPI, 0, ("3+4",), "=7"), 2 / 3, "true A(=7|3+4)")
    near(cond_adv(VPI, 0, ("3+4",), "EOS"), -4 / 3, "true A(EOS|3+4)")
    for (lam, N), w in {(0.0, 1): .015625, (.5, 1): .015625, (1.0, 1): .046875,
                        (0.0, 64): .015625, (.5, 64): .0040894, (1.0, 64): .00073242}.items():
        near(out[f"mse_lam{lam}_N{N}"], w, "mean squared error", 1e-7)
    # One round of refitting with constant error eps on every nonterminal prefix.
    for lam, w in ((.95, .9941), (1.0, 0.0)):
        n, eps, v = 100, 1.0, .3        # deterministic return .3 along the chain
        V = [v + eps] * (n + 1)
        target0 = chain(V, v, lam)[0] + V[0]
        out[f"remaining_error_lam{lam}"] = target0 - v
        near(target0 - v, w, "remaining error after one refit", 1e-4)
    # Length-adaptive lambda, alpha = 0.05.
    lam_len = lambda T_: 1 - 1 / (.05 * T_)
    for T_, l_, inv in ((100, .8, 5), (400, .95, 20), (2000, .99, 100), (8000, .9975, 400)):
        near(lam_len(T_), l_, "length-adaptive lambda", 1e-12)
        s = sum(l_ ** j for j in range(T_))
        near(s, inv, "coefficient sum is alpha*T", 1e-3)
        w = chain([0.0] * (T_ // 20 + 1), 1.0, l_)[0]
        out[f"weight_at_last_5pct_T{T_}"] = w
        assert .32 < w < .37
        out[f"weight_whole_length_T{T_}"] = chain([0.0] * (T_ + 1), 1.0, l_)[0]
    near(math.exp(-20) * 1e9, 2.06, "exp(-1/alpha)", .01)
    # Monte Carlo state values: enumerate K=1 continuations; mean is the true gradient.
    m = 0.0
    for y, p in paths(Z):
        s1 = y[:1]
        cont = [(q, REWARD[u]) for u, q in paths(Z) if u[:1] == s1]
        tot = sum(q for q, _ in cont)
        for q, r in cont:
            for q0, r0 in [(q_, REWARD[u]) for u, q_ in paths(Z)]:
                m += p * (q / tot) * q0 * score((), y[0]) * (r - r0)
    near(m, .0625, "MC state values with K=1 are unbiased at the root")
    out["mc_value_root_grad_K1"] = m
    # Section 13.9.4: 3+4 =7 EOS with constant baseline and with the exact critic.
    const = {s: 1.25 for s in TREE}
    assert all(abs(a - .75) < 1e-9 for a in gae(("3+4", "=7", "EOS"), const, 1.0))
    for a, w in zip(gae(("3+4", "=7", "EOS"), VPI, 1.0), (.75, 2 / 3, 0)):
        near(a, w, "exact critic, lambda = 1")
    # Q&A: length-dependent lambda with an exact critic.
    lam_T = lambda T_: 1 - 1 / (2 / 3 * T_)
    near(lam_T(3), .5, "lambda at T=3")
    near(lam_T(2), .25, "lambda at T=2")
    near(cond_adv(VPI, .5, (), "3+4"), 1 / 12, "fixed lambda is exact")
    out["adaptive_lambda_exact_critic_E_A_R"] = cond_adv(VPI, lam_T, (), "3+4")
    near(out["adaptive_lambda_exact_critic_E_A_R"], 7 / 36, "adaptive lambda bias")
    # Exercise 13.6: every nonterminal prefix is underestimated by c.
    for c, lam, aD, aS, g in ((1, 0, 2 / 3, -1 / 3, 1 / 6), (1, 1, 5 / 3, -1 / 3, 1 / 3),
                              (1, .5, 7 / 6, -1 / 3, 1 / 4), (3, 0, 2 / 3, 5 / 3, -1 / 6)):
        V = {s: v - c for s, v in VPI.items()}
        near(cond_adv(V, lam, ("3+4",), "=7"), aD, "Ex 13.6 A(=7)")
        near(cond_adv(V, lam, ("3+4",), "EOS"), aS, "Ex 13.6 A(EOS)")
        near(grad_stats(V, lam, ("3+4",))[0], g, "Ex 13.6 gradient")
        out[f"ex13.6_c{c}_lam{lam}"] = grad_stats(V, lam, ("3+4",))[0]
    # Exercise 13.7: distance 100 from the end.
    for T_, w in ((400, .00592), (2000, .366), (8000, .779)):
        x = chain([0.0] * 101, 1.0, lam_len(T_))[0]
        out[f"ex13.7_weight100_T{T_}"] = x
        near(x, w, "Ex 13.7", 6e-4)
    near(lam_len(20), 0, "lambda reaches zero at T=20")
    assert lam_len(10) < 0
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
