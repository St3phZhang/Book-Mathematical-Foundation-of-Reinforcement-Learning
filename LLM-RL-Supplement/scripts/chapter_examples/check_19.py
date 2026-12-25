"""Checks for Sections 19.3, 19.6.1, 19.6.2, 19.8.4-19.8.6, 19.9.2-19.9.4 and Exercises 19.6-19.9 (standard library only)."""
import json
import math

COST = 0.1


def close(a, b, tol=1e-9):
    assert len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b)), (a, b)


def rewards(queries, correct):
    return [-COST, float(correct)] if queries else [float(correct)]


def coefficients(group, key):
    """Center each reward-to-go within the moments that share a key."""
    moments = [(i, j, sum(r[j:])) for i, r in enumerate(group) for j in range(len(r))]
    out = {}
    for i, j, g in moments:
        peers = [h for k, l, h in moments if key(group, k, l) == key(group, i, j)]
        out[i, j] = g - sum(peers) / len(peers)
    return out


def informed(group, i, j):
    return j  # turn 1 is uninformed and turn 2 follows a query, which reveals the installed version


def whole(group):
    mean = sum(map(sum, group)) / len(group)
    return [sum(r) - mean for r in group]


def gae(r, v, lam, ends=()):
    """Sum of discounted residuals; the positions in `ends` are treated as terminal."""
    out = []
    for i in range(len(r)):
        total, weight = 0.0, 1.0
        for k in range(i, len(r)):
            last = k == len(r) - 1 or k in ends
            total += weight * (r[k] + (0 if last else v[k + 1]) - v[k])
            if last:
                break
            weight *= lam
        out.append(total)
    return out


def sigmoid(z):
    return 1 / (1 + math.exp(-z))


def game_gradient(p, q, payoff):
    """Score-function gradient of each role; payoff[a][b] is the coder's score, a = write y_A, b = test the weak point of y_A."""
    g_coder = g_tester = total = 0.0
    for a, pa in ((1, p), (0, 1 - p)):
        for b, qb in ((1, q), (0, 1 - q)):
            r = payoff[a][b]
            total += pa * qb * r
            g_coder += pa * qb * r * (a - p)
            g_tester += pa * qb * -r * (b - q)
    return total, g_coder, g_tester


def respond(beta, history, rounds, start=(0.6, 0.8)):
    """Repeated KL-regularized best responses to the latest opponent or to the average of all past ones."""
    policies = [start]
    sums = list(start)
    for _ in range(rounds):
        n = len(policies)
        p, q = (sums[0] / n, sums[1] / n) if history else policies[-1]
        # Best responses from the exponential reweighting of the two action scores.
        up, down = math.exp((1 - 2 * q) / beta), math.exp((2 * q - 1) / beta)
        left, right = math.exp((2 * p - 1) / beta), math.exp((1 - 2 * p) / beta)
        policies.append((up / (up + down), left / (left + right)))
        sums = [sums[0] + policies[-1][0], sums[1] + policies[-1][1]]
    return policies


def ascend(steps, eta, history=False):
    """Simultaneous small gradient steps; returns 1/(p(1-p)) + 1/(q(1-q)) at the end."""
    a, b = math.log(0.6 / 0.4), math.log(0.8 / 0.2)
    sp = sq = 0.0
    for n in range(1, steps + 1):
        p, q = sigmoid(a), sigmoid(b)
        sp, sq = sp + p, sq + q
        po, qo = (sp / n, sq / n) if history else (p, q)
        a, b = a - 2 * eta * p * (1 - p) * (2 * qo - 1), b + 2 * eta * q * (1 - q) * (2 * po - 1)
    p, q = sigmoid(a), sigmoid(b)
    return 1 / (p * (1 - p)) + 1 / (q * (1 - q))


def memory(p, rho, chunks):
    """Enumerate write/omit, survival at each rewrite, and the final guess; return J and dJ/d(alpha)."""
    alive, lost = p, 0.0
    for _ in range(chunks - 1):
        alive, lost = alive * rho, lost + alive * (1 - rho)
    recorded, omitted = alive + lost / 2, (1 - p) / 2
    return recorded + omitted, recorded * (1 - p) - omitted * p


def main():
    out = {}
    # Section 19.3: a fair two-way result cannot be predicted with loss below log 2.
    best = min(-(math.log(p / 1000) + math.log(1 - p / 1000)) / 2 for p in range(1, 1000))
    close([best], [0.693], 5e-4)
    out["fair_loss"] = best

    # Section 19.6.1: whole-return group, same-state groups, grouping by position only.
    group = [rewards(True, 1), rewards(True, 1), rewards(False, 1), rewards(False, 0)]
    step = coefficients(group, informed)
    close(whole(group), [0.2, 0.2, 0.3, -0.7])
    close([step[k] for k in ((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1))], [0.2, 0.2, 0.3, -0.7, 0, 0])
    position = coefficients(group, lambda *_: 0)
    close([position[0, 0], position[0, 1]], [0.1, 0.2])
    close([whole(group)[0] + step[0, 0], whole(group)[0] + step[0, 1]], [0.4, 0.2])
    out["step"] = [step[0, 0], step[0, 1]]

    # Section 19.6.1: weights from a teacher that has seen the answer.
    weight = lambda teacher, student, a: 1 + math.copysign(1, a) * max(-0.1, min(0.1, math.tanh(math.log(teacher / student) / 0.1)))
    close([math.log(0.1 / 0.4), math.log(0.95 / 0.8)], [-1.386, 0.172], 5e-4)
    close([math.tanh(math.log(0.95 / 0.8) / 0.1)], [0.94], 5e-3)
    close([0.2 * weight(0.1, 0.4, 0.2), 0.2 * weight(0.95, 0.8, 0.2)], [0.18, 0.22])
    assert weight(0.95, 0.8, -1) < 1 < weight(0.1, 0.4, -1)
    out["teacher"] = [weight(0.1, 0.4, 0.2), weight(0.95, 0.8, 0.2)]

    # Section 19.6.1: tokens generated by four separate trajectories and by four branches of one prefix.
    assert (4 * (600 + 400), 600 + 4 * 400) == (4000, 2200)

    # Section 19.6.2: the larger of two unbiased estimates is biased upwards.
    estimates = (0.3, 0.7)
    larger = sum(max(a, b) for a in estimates for b in estimates) / 4
    close([sum(estimates) / 2, larger], [0.5, 0.6])
    # Section 19.6.2: value of the query, bootstrapped from the current policy, averaged over old returns, or maximized.
    query = lambda q: -COST + (q * 1 + (1 - q) * 0)
    old_returns = 0.8 * (1 - COST) + 0.2 * (0 - COST)
    close([query(0.8), query(0.9), old_returns, -COST + max(1, 0)], [0.7, 0.8, 0.7, 0.9])
    out["max_bias"] = larger - 0.5

    # Section 19.8.6: self-play between a coder and a tester.
    pennies = {1: {1: -1, 0: 1}, 0: {1: 1, 0: -1}}
    u, g_a, g_x = game_gradient(0.6, 0.8, pennies)
    close([u, g_a, g_x], [-0.12, -0.288, 0.064])
    potential = lambda p, q: 1 / (p * (1 - p)) + 1 / (q * (1 - q))
    close([potential(0.5, 0.5)], [8])
    close([potential(0.6, 0.8)], [10.42], 5e-3)
    p, q, h = 0.6, 0.8, 1e-6  # derivative of the potential along the gradient flow
    dp, dq = p * (1 - p) * g_a, q * (1 - q) * g_x
    close([(potential(p + h * dp, q + h * dq) - potential(p - h * dp, q - h * dq)) / (2 * h)], [0], 1e-6)
    grown = ascend(400, 1)
    assert 76.5 < grown < 78 and ascend(400, 1, history=True) > grown
    last, mean = respond(0.5, False, 1000), respond(0.5, True, 1000)
    shown = {
        1: (0.083, 0.690, 0.083, 0.690), 2: (0.179, 0.034, 0.123, 0.220), 3: (0.976, 0.071, 0.364, 0.136),
        4: (0.969, 0.978, 0.577, 0.160), 5: (0.021, 0.977, 0.688, 0.231),
        100: (0.979, 0.979, 0.507, 0.475), 101: (0.021, 0.979, 0.507, 0.475),
        1000: (0.979, 0.979, 0.497, 0.500),
    }
    for k, row in shown.items():
        close(last[k] + mean[k], row, 5.1e-4)
    amplitude = 2 * last[-1][0] - 1
    close([amplitude, math.tanh(amplitude / 0.5)], [0.958, amplitude], 6e-4)
    out["self_play"] = {"gradient": [g_a, g_x], "mean_1000": mean[1000]}

    # Section 19.8.4: counting segments instead of trajectories.
    segments = [1, 1, 1, 0]
    close([s - sum(segments) / 4 for s in segments], [0.25, 0.25, 0.25, -0.75])
    close([s - 0.5 for s in (1, 0)], [0.5, -0.5])

    # Section 19.8.4: two segments; the summary at position 1 ends the first one.
    v, lam = [0.6, 0.7, 0.8], 0.5
    full = gae([-COST, 0, 1], v, lam)
    copied = gae([-COST, 1, 1], v, lam, ends=(1,))
    table = {
        "cross": (full, [0.1, 0.2, 0.2]),
        "cut": (gae([-COST, 0, 1], v, lam, ends=(1,)), [-0.35, -0.7, 0.2]),
        "copied": (copied, [0.15, 0.3, 0.2]),
        "discounted": ([lam * copied[0], lam * copied[1], copied[2]], [0.075, 0.15, 0.2]),
    }
    for name, (got, want) in table.items():
        close(got, want)
        out[name] = got
    # The final reward has the same coefficient in the recursion and in the approximation.
    slope_full = gae([-COST, 0, 2], v, lam)[0] - full[0]
    slope_approx = lam * (gae([-COST, 2, 2], v, lam, ends=(1,))[0] - copied[0])
    close([slope_full, slope_approx], [0.25, 0.25])

    # Section 19.8.5: writing a memory after the first of two chunks.
    value, slope = memory(0.4, 0.9, 2)
    close([value, slope, 0.4 * 0.95 * 0.6 - 0.3 * 0.4], [0.68, 0.108, 0.108])
    close([(memory(0.4, 0.9 + 1e-6, 2)[0] - memory(0.4, 0.9 - 1e-6, 2)[0]) / 2e-6 * 0.09], [0.018], 1e-8)
    close([0.9 + 0.1 / 2, 0.1 / 2, 0.95 - value, 0.5 - value], [0.95, 0.05, 0.27, -0.18])
    close([0.99 ** 99], [0.37], 5e-3)
    close([0.9 ** 99 / 1e-5], [3], 0.06)
    out["memory"] = [value, slope]

    # Section 19.9.3: how many parallel lines of thought to open.
    reward = {n: 1 - 0.5 ** n - 0.0002 * (200 + 400 * n) for n in range(1, 9)}
    assert max(reward, key=reward.get) == 3
    close([0.5 ** n for n in (1, 2, 3, 4)] + [0.0002 * 400], [0.5, 0.25, 0.125, 0.0625, 0.08])
    out["parallel"] = reward[3]

    # Section 19.9.2: a shortcut that fits one harness against a general method.
    close([(1 + 0) / 2, (0.8 + 0.8) / 2], [0.5, 0.8])
    # Section 19.9.4: clean and attacked success rates of three policies.
    policies = {"credulous": (1, 0), "careful": (0.95, 0.9), "distrustful": (0.5, 0.5)}
    mix = lambda e: {k: (1 - e) * a + e * b for k, (a, b) in policies.items()}
    close(list(mix(0.1).values()), [0.9, 0.945, 0.5])
    pick = lambda score: max(score, key=score.get)
    assert pick(mix(0)) == "credulous" and pick(mix(0.1)) == "careful"
    assert pick({k: min(s) for k, s in policies.items()}) == "careful"
    assert pick(mix(1 / 19 - 1e-6)) == "credulous" and pick(mix(1 / 19 + 1e-6)) == "careful"
    out["mixture"] = mix(0.1)

    # Section 19.9.4: rewards on problems with and without a conflict.
    hierarchy = {"refuse_all": (1, 0), "obey_all": (0, 1), "ranked": (1, 1)}
    close([sum(v) / 2 for v in hierarchy.values()], [0.5, 0.5, 1])

    # Exercise 19.6.
    group = [rewards(True, 1), rewards(True, 0), rewards(False, 1), rewards(False, 0)]
    step = coefficients(group, informed)
    close(whole(group)[:2], [0.45, -0.55])
    close([step[0, 0], step[1, 0], step[0, 1], step[1, 1]], [0.45, -0.55, 0.5, -0.5])
    close(gae([-COST, 0], [0.45, 0.5], 0)[:1], [-0.05])
    out["ex6"] = [step[0, 0], step[1, 0], step[0, 1], step[1, 1]]

    # Exercise 19.7.
    bad = [0.6, 0.7, 0.5]
    close(gae([-COST, 0, 0], bad, lam), [-0.225, -0.45, -0.5])
    close(gae([-COST, 0, 0], bad, 0), [0, -0.2, -0.5])
    assert abs(gae([-COST, 0, 0], bad, lam, ends=(1,))[1] - table["cut"][0][1]) < 1e-12
    out["ex7"] = gae([-COST, 0, 0], bad, lam)

    # Exercise 19.9: a shortcut worth two points.
    shortcut = {1: {1: -1, 0: 2}, 0: {1: 1, 0: -1}}
    close(game_gradient(0.5, 0.5, shortcut), [0.25, 0.125, 0.125])
    close(game_gradient(0.4, 0.6, shortcut), [0.2, 0, 0])

    # Exercise 19.8.
    close([0.9 ** 10, *memory(0.4, 0.9, 11), 0.99 ** 10, *memory(0.4, 0.99, 11)],
          [0.349, 0.570, 0.042, 0.904, 0.681, 0.109], 5.1e-4)
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
