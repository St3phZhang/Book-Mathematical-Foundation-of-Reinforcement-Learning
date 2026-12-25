"""Checks for Sections 19.3, 19.6.1, 19.8.5, 19.9.3, 19.9.4 and Exercises 19.6-19.7 (standard library only)."""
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
    return j  # turn 1 is uninformed and turn 2 follows a query, which reveals the blocked cell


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

    # Section 19.8.5: counting segments instead of trajectories.
    segments = [1, 1, 1, 0]
    close([s - sum(segments) / 4 for s in segments], [0.25, 0.25, 0.25, -0.75])
    close([s - 0.5 for s in (1, 0)], [0.5, -0.5])

    # Section 19.8.5: two segments; the summary at position 1 ends the first one.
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

    # Section 19.9.3: a shortcut that fits one harness against a general method.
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
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
