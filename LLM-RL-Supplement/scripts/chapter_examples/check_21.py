"""Checks for Section 21.4.5, Example 21.3 and Exercise 21.6 (standard library only)."""
import json
import math

LOG = math.log


def kl(p, q):
    return sum(a * LOG(a / b) for a, b in zip(p, q))


def minimise(loss, size, rounds=60):
    """Coordinate search over logits; makes no use of the closed forms."""
    z, step = [0.0] * size, 1.0
    def prob(v):
        m = max(v); e = [math.exp(x - m) for x in v]
        return [x / sum(e) for x in e]
    best = loss(prob(z))
    for _ in range(rounds * 40):
        improved = False
        for i in range(size):
            for d in (step, -step):
                w = z[:]; w[i] += d
                value = loss(prob(w))
                if value < best - 1e-15:
                    z, best, improved = w, value, True
        if not improved:
            step /= 2
            if step < 1e-9:
                break
    return prob(z), best


def value(p, cost=0.1):
    """Return for (upper route, lower route, query); one middle cell is blocked at random."""
    return (p[0] + p[1]) * 0.5 + p[2] * (1 - cost)


def main():
    out = {}
    teachers = [(0.9, 0.05, 0.05), (0.05, 0.9, 0.05)]
    start = (0.2, 0.2, 0.6)
    forward, floor = minimise(lambda p: sum(kl(q, p) for q in teachers) / 2, 3)
    reverse, _ = minimise(lambda p: sum(kl(p, q) for q in teachers) / 2, 3)
    assert all(abs(a - b) < 1e-4 for a, b in zip(forward, (0.475, 0.475, 0.05)))
    assert abs(value(start) - 0.74) < 1e-12 and abs(value(forward) - 0.52) < 1e-4
    out.update(forward=forward, reverse=reverse, floor=floor,
               returns=[value(start), value(forward), value(reverse)])
    pair = [(0.8, 0.2), (0.4, 0.6)]
    out["ex_forward"], out["ex_floor"] = minimise(lambda p: sum(kl(q, p) for q in pair) / 2, 2)
    out["ex_reverse"], _ = minimise(lambda p: sum(kl(p, q) for q in pair) / 2, 2)

    def weight(adv, ratio, mix=0.5, eps=0.2):
        w = ratio if adv > 0 else 1 / ratio
        return adv * (1 - mix + mix * min(max(w, 1 - eps), 1 + eps))
    out["query_weight"] = weight(1, 0.05 / 0.6)
    assert abs(out["query_weight"] - 0.9) < 1e-12
    out["log_ratio_query"] = LOG(0.05 / 0.6)
    out["log_ratio_routes"] = [LOG(0.9 / 0.2), LOG(0.05 / 0.2)]
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
