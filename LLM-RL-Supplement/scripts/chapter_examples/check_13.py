"""Independent checks for Section 13.9 and its exercises (standard library only)."""
import json
import math
import random

GAMMA = 1.0
# Grid tree. A state is a tuple of actions already taken.
TREE = {(): ("R", "D"), ("R",): ("D", "STOP"), ("R", "D"): ("STOP",),
        ("D",): ("R",), ("D", "R"): ("STOP",)}
REWARD = {("R", "D", "STOP"): 2.0, ("D", "R", "STOP"): 1.0, ("R", "STOP"): 0.0}


def sig(z):
    return 1 / (1 + math.exp(-z))


def logit(p):
    return math.log(p / (1 - p))


Z = {(): logit(.75), ("R",): logit(2 / 3)}  # logits of the first listed action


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


def main() -> dict:
    out = {}
    near(J(Z), 1.25, "mean reward")
    near(VPI[("R",)], 4 / 3, "true value after R")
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
    bad = {(): 1.25, ("R",): 2.0, ("D",): 1.0, ("R", "D"): 2.0, ("D", "R"): 1.0}
    near(fd(()), .0625, "true root gradient")
    near(fd(("R",)), 1 / 3, "true gradient at R (includes visit probability)", 1e-6)
    want = {0.0: (.75, -.25, .1875, 0.0), .5: (5 / 12, -.25, .125, .01171875),
            1.0: (1 / 12, -.25, .0625, .046875)}
    for lam, (aR, aD, g, v) in want.items():
        near(cond_adv(bad, lam, (), "R"), aR, "E[A|R]")
        near(cond_adv(bad, lam, (), "D"), aD, "E[A|D]")
        m, var = grad_stats(bad, lam, ())
        near(m, g, "root gradient")
        near(var, v, "root variance")
        out[f"root_grad_lam{lam}"], out[f"root_var_lam{lam}"] = m, var
        near(grad_stats(bad, lam, ("R",))[0], 1 / 3, "own-state error is only a baseline")
        for N in (1, 64):
            out[f"mse_lam{lam}_N{N}"] = (m - .0625) ** 2 + var / N
    near(cond_adv(bad, 0, ("R",), "D"), 0, "A(D|R) with bad critic")
    near(cond_adv(bad, 0, ("R",), "STOP"), -2, "A(STOP|R) with bad critic")
    near(cond_adv(VPI, 0, ("R",), "D"), 2 / 3, "true A(D|R)")
    near(cond_adv(VPI, 0, ("R",), "STOP"), -4 / 3, "true A(STOP|R)")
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
    # Section 13.9.4: R D STOP with constant baseline and with the exact critic.
    const = {s: 1.25 for s in TREE}
    assert all(abs(a - .75) < 1e-9 for a in gae(("R", "D", "STOP"), const, 1.0))
    for a, w in zip(gae(("R", "D", "STOP"), VPI, 1.0), (.75, 2 / 3, 0)):
        near(a, w, "exact critic, lambda = 1")
    # Q&A: length-dependent lambda with an exact critic.
    lam_T = lambda T_: 1 - 1 / (2 / 3 * T_)
    near(lam_T(3), .5, "lambda at T=3")
    near(lam_T(2), .25, "lambda at T=2")
    near(cond_adv(VPI, .5, (), "R"), 1 / 12, "fixed lambda is exact")
    out["adaptive_lambda_exact_critic_E_A_R"] = cond_adv(VPI, lam_T, (), "R")
    near(out["adaptive_lambda_exact_critic_E_A_R"], 7 / 36, "adaptive lambda bias")
    # Exercise 13.6: every nonterminal prefix is underestimated by c.
    for c, lam, aD, aS, g in ((1, 0, 2 / 3, -1 / 3, 1 / 6), (1, 1, 5 / 3, -1 / 3, 1 / 3),
                              (1, .5, 7 / 6, -1 / 3, 1 / 4), (3, 0, 2 / 3, 5 / 3, -1 / 6)):
        V = {s: v - c for s, v in VPI.items()}
        near(cond_adv(V, lam, ("R",), "D"), aD, "Ex 13.6 A(D)")
        near(cond_adv(V, lam, ("R",), "STOP"), aS, "Ex 13.6 A(STOP)")
        near(grad_stats(V, lam, ("R",))[0], g, "Ex 13.6 gradient")
        out[f"ex13.6_c{c}_lam{lam}"] = grad_stats(V, lam, ("R",))[0]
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
