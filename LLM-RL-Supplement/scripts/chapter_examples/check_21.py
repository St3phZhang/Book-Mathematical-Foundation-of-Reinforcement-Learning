"""Checks for Section 21.2.3, the optional part of Section 21.7, Lemma 21.1, Examples 21.2, 21.4-21.8, Sections 21.8-21.9 and Exercises 21.3, 21.5-21.10 (standard library only)."""
import itertools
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


def kl0(p, q):
    """KL divergence that allows zero probabilities in p."""
    return sum(a * LOG(a / b) for a, b in zip(p, q) if a > 0)


def softmax(z):
    m = max(z)
    e = [math.exp(x - m) for x in z]
    return [x / sum(e) for x in e]


def check_lemma(out):
    """Lemma 21.1: the identity at arbitrary points, and the minimiser found by search."""
    teachers, weights = [(0.9, 0.1), (0.5, 0.5)], (0.5, 0.5)
    student, floor = minimise(lambda p: sum(w * kl(p, q) for w, q in zip(weights, teachers)), 2)
    assert max(abs(a - b) for a, b in zip(student, (0.75, 0.25))) < 1e-4
    out["lemma_student"], out["lemma_floor"] = student, floor
    rows, lam = [(0.7, 0.2, 0.1), (0.1, 0.3, 0.6), (0.3, 0.3, 0.4)], (0.5, 0.3, 0.2)
    raw = [math.prod(q[a] ** w for q, w in zip(rows, lam)) for a in range(3)]
    z = sum(raw)
    assert z < 1
    for p in [(0.2, 0.5, 0.3), (0.6, 0.1, 0.3)]:
        left = sum(w * kl(p, q) for w, q in zip(lam, rows))
        assert abs(left - (kl(p, [r / z for r in raw]) - LOG(z))) < 1e-12
    pair = [(0.8, 0.2), (0.2, 0.8)]
    best, loss = minimise(lambda p: sum(kl(p, q) for q in pair) / 2, 2)
    assert abs(best[0] - 0.5) < 1e-4 and abs(loss - 0.2231) < 5e-5
    out["ex_opposed_floor"] = loss


def check_order(out):
    """Example 21.5: endpoints of three ways to train two conflicting domains."""
    def train(alpha, wa, wb, steps=20000, rate=1.0):
        for _ in range(steps):
            p = 1 / (1 + math.exp(-alpha))
            alpha += rate * (wa - 0.5 * wb) * p * (1 - p)
        return alpha
    # The later domain runs longer because it starts close to the opposite corner.
    ab = train(train(0.0, 1, 0, 200), 0, 1)
    ba = train(train(0.0, 0, 1, 200), 1, 0)
    mix = train(0.0, 0.5, 0.5)
    ends = [1 / (1 + math.exp(-a)) for a in (ab, ba, mix)]
    assert ends[0] < 0.01 and ends[1] > 0.99 and ends[2] > 0.99
    merged, _ = minimise(lambda p: (kl(p, (0.95, 0.05)) + kl(p, (0.05, 0.95))) / 2, 2)
    assert abs(merged[0] - 0.5) < 1e-4
    out["order_endpoints"] = ends + [merged[0]]
    # (21.28) on the same objectives: finite difference against eta * g_A * g_B at p = 1/2.
    eta, ga, gb = 1e-4, 0.25, -0.125
    change = 1 / (1 + math.exp(-eta * gb)) - 0.5
    assert abs(change - eta * ga * gb) < 1e-10


def check_sharpening(out):
    """Example 21.6, (21.31), (21.32) and Exercise 21.7."""
    def passk(p, k):  # count attempts on each kind of map
        hit = lambda s: 1 - (1 - s) ** k
        return 0.75 * hit(p) + 0.25 * hit(1 - p)
    table = [passk(p, k) for p in (0.6, 0.99) for k in (1, 8)]
    assert all(abs(a - b) < 5e-4 for a, b in zip(table, (0.55, 0.995, 0.745, 0.769)))
    out["pass_table"] = table
    grid = [i / 100000 for i in range(1, 100000)]
    best = {k: max(grid, key=lambda p: passk(p, k)) for k in (2, 8)}
    assert abs(best[2] - 0.75) < 1e-4 and abs(best[8] - 0.539) < 5e-4
    out["best_p"] = [best[2], best[8]]

    def climb(p0, cells=200000):  # midpoint rule for the integral in (21.32)
        a0 = LOG(p0 / (1 - p0)); h = -a0 / cells
        total = 0.0
        for i in range(cells):
            p = 1 / (1 + math.exp(-(a0 + (i + 0.5) * h)))
            total += h / (p * (1 - p))
        return total
    times = [climb(p) for p in (0.1, 0.01, 0.001)]
    assert abs(times[0] - 13.3) < 0.05 and abs(times[1] - 108) < 0.5 and abs(times[2] - 1013) < 0.5
    out["climb_times"] = times
    seen = [1 - (1 - 1e-5) ** n for n in (16 * 200, 16 * 2000, 1024)]
    assert abs(seen[0] - 0.031) < 6e-4 and abs(seen[1] - 0.274) < 5e-4 and abs(seen[2] - 0.0102) < 1e-4
    out["seen_once"] = seen
    hit8 = [1 - (1 - p) ** 8 for p in (0.5, 0.2, 0.9, 0.02)]
    assert all(abs(a - b) < 5e-5 for a, b in zip(hit8, (0.9961, 0.8322, 1.0, 0.1492)))
    out["ex_pass8"] = [(hit8[0] + hit8[1]) / 2, (hit8[2] + hit8[3]) / 2]
    assert abs(out["ex_pass8"][0] - 0.9142) < 5e-5 and abs(out["ex_pass8"][1] - 0.5746) < 5e-5


def check_change(out):
    """Example 21.7: KL from the start at success 0.99, by gradient flow on three objectives."""
    start, reward = (0.5, 0.25, 0.25), (1, 1, 0)

    def flow(direction, target, rate):
        z = [LOG(x) for x in start]
        while True:
            p = softmax(z)
            if p[0] + p[1] >= target:
                return p, z
            z = [a + rate * d for a, d in zip(z, direction(p))]

    def fit(q):  # ascent direction of E_q[log p] in the logits
        return lambda p: [a - b for a, b in zip(q, p)]

    def gradient(p):  # exact policy gradient of the success rate
        success = p[0] + p[1]
        return [q * (r - success) for q, r in zip(p, reward)]

    own, _ = flow(fit((2 / 3, 1 / 3, 0)), 0.99, 0.002)
    pg, z = flow(gradient, 0.99, 0.002)
    demo, _ = flow(fit((0, 1, 0)), 0.99, 0.0002)
    expected = ((0.662, 0.328, 0.010), (0.849, 0.141, 0.010), (0.012, 0.978, 0.010))
    for got, want in zip((own, pg, demo), expected):
        assert all(abs(a - b) < 6e-4 for a, b in zip(got, want))
    values = [kl0(q, start) for q in (own, pg, demo)]
    assert all(abs(a - b) < 6e-4 for a, b in zip(values, (0.243, 0.337, 1.260)))
    reversed_values = [kl0(start, q) for q in (own, pg, demo)]
    assert all(abs(a - b) < 6e-4 for a, b in zip(reversed_values, (0.597, 0.684, 2.350)))
    out["change"], out["change_reversed"] = values, reversed_values
    # Optional block: exp(-z1) - exp(-z2) is constant, so the common route finally takes all.
    assert abs((math.exp(-z[0]) - math.exp(-z[1])) - (2 - 4)) < 0.005
    late, _ = flow(gradient, 0.99999, 0.2)
    assert late[0] > 0.99 and values[1] < kl0(late, start) < LOG(2)
    accepted = (2 / 3, 1 / 3)
    for q in ((0.0, 1.0), (0.4, 0.6)):  # (21.33)
        left = kl0(q + (0.0,), start)
        assert abs(left - (kl0(q, accepted) - LOG(0.75))) < 1e-12
    first = gradient(start)
    assert abs(first[0] - 0.125) < 1e-15 and abs(first[1] - 0.0625) < 1e-15


def check_random_reward(out):
    """(21.34) by enumeration and (21.35) by differentiating the clipped loss."""
    group = 4
    for scale in (False, True):
        mean = [0.0] * group
        for bits in range(2 ** group):
            r = [(bits >> i) & 1 for i in range(group)]
            m = sum(r) / group
            sd = math.sqrt(sum((x - m) ** 2 for x in r) / group)
            for i in range(group):
                mean[i] += (r[i] - m) / (sd if scale and sd else 1) / 2 ** group
        assert max(map(abs, mean)) < 1e-12

    def coefficient(rho, eps=0.2, h=1e-6):
        def loss(x, adv):
            return min(x * adv, min(max(x, 1 - eps), 1 + eps) * adv)
        slope = sum((loss(rho + h, a) - loss(rho - h, a)) / (2 * h) for a in (1, -1)) / 2
        return rho * slope  # d rho = rho * d log pi
    values = [coefficient(p / 0.5) for p in (0.7, 0.55, 0.35)]
    assert all(abs(a - b) < 1e-6 for a, b in zip(values, (-0.7, 0.0, 0.35)))
    out["random_coefficients"] = values
    assert 1 / 0.9 < 1.2 and abs(0.02 * 1.2 - 0.024) < 1e-15


def best_of(p, reward, n):
    """Distribution of the best of n draws, by enumerating all groups of n."""
    out = [0.0] * len(p)
    for group in itertools.product(range(len(p)), repeat=n):
        out[max(group, key=lambda i: reward[i])] += math.prod(p[i] for i in group)
    return out


def check_best_of_n(out):
    """Section 21.2.3, Example 21.2, Theorem 21.1 and Exercise 21.9."""
    start = (0.5, 0.25, 0.25)
    bound = lambda n: LOG(n) - (n - 1) / n
    near = lambda got, want, tol=6e-4: all(abs(a - b) < tol for a, b in zip(got, want))
    assert near(best_of(start, (0.8, 1, 0), 2), (0.5, 0.4375, 0.0625), 1e-12)
    four = best_of(start, (0.8, 1, 0), 4)
    assert near(four, (0.313, 0.684, 0.004)) and best_of(start, (0.1, 1, 0), 4) == four

    def tilt(reward, beta=0.2):
        w = [p * math.exp(r / beta) for p, r in zip(start, reward)]
        return [x / sum(w) for x in w]
    assert near(tilt((0.8, 1, 0)), (0.422, 0.574, 0.004)) and near(tilt((0.1, 1, 0)), (0.022, 0.972, 0.007))
    assert abs(kl0(four, start) - 0.525) < 6e-4 and abs(bound(4) - 0.636) < 6e-4
    out["best_of_4"], out["best_of_4_kl"] = four, [kl0(four, start), bound(4)]
    for p in (start, (0.1, 0.2, 0.3, 0.4), (0.05, 0.6, 0.35)):
        rank = range(len(p))
        for n in (2, 3, 5):
            got = best_of(p, rank, n)
            assert kl0(got, p) < bound(n)
            for i in rank:  # the two ends of (21.8)
                low, high = sum(p[:i]), sum(p[:i + 1])
                assert n * low ** (n - 1) - 1e-12 <= got[i] / p[i] <= n * high ** (n - 1) + 1e-12
        twice = best_of(best_of(p, rank, 2), rank, 2)  # two rounds of best of 2 are best of 4
        assert near(twice, best_of(p, rank, 4), 1e-12)
    cells = 20000  # many equally likely responses: the bound becomes tight
    fine = [((i + 1) / cells) ** 4 - (i / cells) ** 4 for i in range(cells)]
    assert 0 < bound(4) - sum(q * LOG(q * cells) for q in fine) < 1e-3
    # Ties under a binary reward, broken at random, give (21.2).
    z, n, kept = 0.75, 3, [0.0] * 3
    for group in itertools.product(range(3), repeat=n):
        right = [i for i in group if i < 2]
        for i in right:
            kept[i] += math.prod(start[j] for j in group) / len(right)
    assert abs(sum(kept) - (1 - (1 - z) ** n)) < 1e-12 and abs(kept[0] / sum(kept) - 2 / 3) < 1e-12
    pair = best_of((0.25,) * 4, (1, 2, 3, 4), 2)
    assert near(pair, (0.0625, 0.1875, 0.3125, 0.4375), 1e-12) and pair == best_of((0.25,) * 4, (1, 2, 3, 100), 2)
    out["ex_best_of_2_kl"] = [kl0(pair, (0.25,) * 4), bound(2)]
    assert near(out["ex_best_of_2_kl"], (0.174, 0.193))


def check_online(out):
    """Section 21.9 and Exercise 21.10."""
    def positive(p, happy, unhappy):  # share of positive feedback, from expected counts
        return p * happy / (p * happy + (1 - p) * unhappy)
    share = [positive(0.8, 0.1, 0.5), positive(0.7, 0.3, 0.5)]
    assert abs(share[0] - 0.44) < 5e-3 and abs(share[1] - 0.58) < 5e-3
    odds = [s / (1 - s) for s in share]
    assert abs(odds[0] - 0.8) < 1e-12 and abs(odds[1] - 1.4) < 1e-12
    mu, pi, happy = (0.9, 0.1), (0.5, 0.5), (0.6, 0.8)
    logged = sum(m * h for m, h in zip(mu, happy))
    weighted = sum(m * (p / m) * h for m, p, h in zip(mu, pi, happy))
    assert abs(logged - 0.62) < 1e-12 and abs(weighted - 0.7) < 1e-12
    assert abs(1 / sum(m * (p / m) ** 2 for m, p in zip(mu, pi)) - 0.36) < 1e-12
    policy, rounds = mu, 0
    while policy[1] <= policy[0]:  # deploy, keep positive feedback, fit, repeat
        kept = [m * h for m, h in zip(policy, happy)]
        policy, rounds = [k / sum(kept) for k in kept], rounds + 1
        if rounds == 1:
            assert abs(policy[1] - 0.129) < 5e-4
    assert rounds == 8
    out["online_share"], out["online_rounds"] = share, rounds

    def push(p, scored, a=LOG(9)):  # expected REINFORCE update of the logit, by enumeration
        q = 1 / (1 + math.exp(-a))
        outcomes = [(q * p, 1, 1 - q), (q * (1 - p), -1, 1 - q)]
        if scored:
            outcomes.append((1 - q, -1, -q))
        return sum(w * r * s for w, r, s in outcomes)
    out["online_push"] = [push(0.3, False), push(0.3, True)]
    assert abs(out["online_push"][0] + 0.036) < 1e-12 and abs(out["online_push"][1] - 0.054) < 1e-12

    def error(k, drift=0.02, sd=0.2):  # squared bias of the average plus its variance
        return (sum(j * drift for j in range(k)) / k) ** 2 + sd ** 2 / k
    assert min(range(1, 100), key=error) == 6
    out["online_window"] = [error(k) for k in (1, 6, 20)]
    assert all(abs(a - b) < 5e-4 for a, b in zip(out["online_window"], (0.040, 0.009, 0.038)))
    known = sum(m * (p / m) * h for m, p, h in ((0.8, 0.3, 0.5), (0.2, 0.6, 0.9)))
    assert abs(known - 0.69) < 1e-12


def check_one_problem(out):
    """Optional part of Section 21.7 and Exercise 21.5; all gradients by finite differences."""
    start, reward = [0.5] + [0.05] * 10, [0.8, 1.0] + [0.0] * 9
    base = [LOG(p) for p in start]

    def slope(f, i, h=1e-5):
        up, down = base[:], base[:]
        up[i] += h; down[i] -= h
        return (f(softmax(up)) - f(softmax(down))) / (2 * h)
    mean = lambda p: sum(a * r for a, r in zip(p, reward))
    tilted = lambda k: lambda p: LOG(sum(a * math.exp(k * r) for a, r in zip(p, reward)))
    assert abs(mean(start) - 0.45) < 1e-12
    average = [slope(mean, i) for i in (0, 1)]
    high = [slope(tilted(20), i) for i in (0, 1)]
    assert abs(average[0] - 0.175) < 1e-8 and abs(average[1] - 0.0275) < 1e-8
    assert abs(high[0] + 0.35) < 6e-3 and abs(high[1] - 0.80) < 6e-3
    total = sum(p * math.exp(20 * r) for p, r in zip(start, reward))
    weights = [math.exp(20 * r) / total for r in reward]
    assert abs(weights[0] - 0.31) < 5e-3 and abs(weights[1] - 16.9) < 5e-2
    moved = softmax([z + 0.01 * slope(mean, i) for i, z in enumerate(base)])
    assert moved[1] < start[1]  # the perfect response becomes harder to sample
    assert abs(tilted(1e-6)(start) / 1e-6 - 0.45) < 1e-5 and 0.98 < tilted(200)(start) / 200 < 1
    out["one_problem_push"] = average + high
    visit = lambda a: 1 / (1 + math.exp(-a)) * 1.0  # average KL when the local KLs are 1 and 0
    a, h = 0.3, 1e-6
    p = visit(a)
    assert abs((visit(a + h) - visit(a - h)) / (2 * h) - p * (1 - p)) < 1e-8


def main():
    out = {}
    check_lemma(out)
    check_order(out)
    check_sharpening(out)
    check_change(out)
    check_random_reward(out)
    check_best_of_n(out)
    check_online(out)
    check_one_problem(out)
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
