"""第 18.3 节算例与习题的核对。只用标准库；期望值由有限差分、逐步更新、枚举或搜索得到。"""
import itertools
import json
import math

ETA = 1e-6
REWARD = (1, 1, 0)
START1, START2 = (0.5, 0.25, 0.25), (0.25, 0.25, 0.5)


def softmax(z):
    m = max(z)
    w = [math.exp(v - m) for v in z]
    return [v / sum(w) for v in w]


def entropy(p):
    return -sum(v * math.log(v) for v in p if v > 0)


def value(p, r):
    return sum(a * b for a, b in zip(p, r))


def grad(f, z, h=1e-5):
    """中心差分，不使用正文的梯度公式。"""
    out = []
    for i in range(len(z)):
        a, b = list(z), list(z)
        a[i] += h
        b[i] -= h
        out.append((f(a) - f(b)) / (2 * h))
    return out


def step(p, r, eta):
    z = [math.log(v) for v in p]
    u = grad(lambda q: value(softmax(q), r), z)
    return softmax([a + eta * b for a, b in zip(z, u)])


def run(p, r, n):
    hist = [list(p)]
    for _ in range(n):
        hist.append(step(hist[-1], r, 1.0))
    return hist


def mixed(p, k=4):
    """枚举 k 次独立结果，累加既有成功又有失败的组。"""
    return sum(math.prod(p if c else 1 - p for c in g)
               for g in itertools.product((0, 1), repeat=k) if 0 < sum(g) < k)


def ascend(p, objective, n, lr):
    """对完整目标做数值梯度上升，独立得到正则化最优策略。"""
    z = [math.log(v) for v in p]
    for _ in range(n):
        z = [a + lr * b for a, b in zip(z, grad(lambda q: objective(softmax(q)), z))]
    return softmax(z)


def largest(success, target=0.9, lo=1e-2, hi=5.0):
    """成功率随正则系数单调下降，二分求最大系数。"""
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if success(mid) >= target else (lo, mid)
    return lo


def close(a, b, tol, msg):
    a, b = (list(v) if isinstance(v, (list, tuple)) else [v] for v in (a, b))
    assert len(a) == len(b) and all(abs(x - y) <= tol for x, y in zip(a, b)), f"{msg}: {a} != {b}"


def main() -> dict:
    out = {}
    # 算例 18.1
    cases = (("start1", START1, (0.125, 0.0625, -0.1875), -0.0325, (0.5448, 0.2559, 0.1993), 1.0011, -0.0386),
             ("start2", START2, (0.125, 0.125, -0.25), 0.0650, (0.2963, 0.2963, 0.4073), 1.0867, 0.0470))
    for name, p, u, slope, new, h_new, dh in cases:
        close(entropy(p), 1.0397, 6e-5, "初始熵")
        close(grad(lambda q: value(softmax(q), REWARD), [math.log(v) for v in p]), u, 1e-8, "更新方向")
        s = (entropy(step(p, REWARD, ETA)) - entropy(step(p, REWARD, -ETA))) / (2 * ETA)
        close(s, slope, 6e-5, "式 (18.6) 的一阶变化")
        q = step(p, REWARD, 1.0)
        close(q, new, 6e-5, "更新后的概率")
        close(entropy(q), h_new, 6e-5, "更新后的熵")
        close(entropy(q) - entropy(p), dh, 6e-5, "熵的实际变化")
        out[name + "_slope"], out[name + "_delta"] = s, entropy(q) - entropy(p)
    h1, h2 = run(START1, REWARD, 100), run(START2, REWARD, 100)
    table = {0: (0.750, 1.040, 0.500, 1.040), 2: (0.838, 0.960, 0.676, 1.098),
             10: (0.942, 0.745, 0.918, 0.920), 100: (0.994, 0.398, 0.993, 0.730)}
    for n, row in table.items():
        got = [value(h1[n], REWARD), entropy(h1[n]), value(h2[n], REWARD), entropy(h2[n])]
        close(got, row, 6e-4, f"第 {n} 步")
    close(h1[100], (0.876, 0.118, 0.006), 6e-4, "起点一第 100 步的概率")
    peak = max(range(101), key=lambda n: entropy(h2[n]))
    assert h2[peak][2] < h2[peak][0] and 0 < peak < 100, "起点二的熵在失败回答不再最常见之后转折"
    q = softmax([math.log(a) + 7 * b for a, b in zip(START1, REWARD)])
    close(q[0] / q[1], 2, 1e-9, "精确改进步骤保持 2:1")
    out["start1_step100"], out["start2_peak_step"] = h1[100], peak

    # 18.3.2 混合组与熵
    close([mixed(0.99), mixed(0.01), mixed(0.2)], (0.0394, 0.0394, 0.5888), 6e-5, "混合组概率")
    close([entropy((0.1, 0.1, 0.8)), entropy((0.005, 0.005, 0.99))], (0.639, 0.063), 6e-4, "两个策略的熵")
    close(1 / mixed(0.01), 25, 0.5, "约二十五组一组")
    out["mixed_p01"] = mixed(0.01)

    # 18.3.3 链式法则：由回答概率构造前缀条件分布
    tokens = {("3+4", "=7", "EOS"): 0.5, ("4+3", "=7", "EOS"): 0.25, ("3+4", "EOS"): 0.25}
    reach, nxt = {}, {}
    for y, p in tokens.items():
        for t in range(len(y)):
            s = y[:t]
            reach[s] = reach.get(s, 0) + p
            nxt.setdefault(s, {}).setdefault(y[t], 0)
            nxt[s][y[t]] += p
    cond = {s: entropy([v / reach[s] for v in d.values()]) for s, d in nxt.items()}
    total, length = sum(reach[s] * cond[s] for s in reach), sum(p * len(y) for y, p in tokens.items())
    close([cond[()], cond[("3+4",)]], (0.5623, 0.6365), 6e-5, "条件熵")
    close(total, entropy(START1), 1e-12, "链式法则")
    close([length, total / length], (2.75, 0.378), 6e-4, "每 token 平均熵")
    out["entropy_per_token"] = total / length
    by_response = sum(p * sum(cond[y[:t]] for t in range(len(y))) / len(y) for y, p in tokens.items())
    close(by_response, 0.397, 6e-4, "先在回答内平均的 token 熵")
    out["entropy_by_response"] = by_response

    # 算例 18.2：数值梯度上升的结果与表中一致
    for a, pi, succ, h in ((1, (0.4223, 0.4223, 0.1554), 0.8446, 1.0174),
                           (0.5, (0.4683, 0.4683, 0.0634), 0.9366, 0.8854)):
        q = ascend(START1, lambda p: value(p, REWARD) + a * entropy(p), 1500, 0.5)
        close(q, pi, 6e-5, f"alpha={a} 的最优策略")
        close([value(q, REWARD), entropy(q)], (succ, h), 6e-5, f"alpha={a} 的成功率与熵")
        out[f"alpha_{a}"] = q
    q = softmax([r / 0.1 for r in REWARD])
    stationary = grad(lambda z: value(softmax(z), REWARD) + 0.1 * entropy(softmax(z)), [r / 0.1 for r in REWARD])
    close(stationary, (0, 0, 0), 1e-9, "alpha=0.1 的驻点条件")
    close(q, (0.49999, 0.49999, 0.00002), 6e-6, "alpha=0.1 的最优策略")
    close([value(q, REWARD), entropy(q)], (0.99998, 0.6934), 6e-5, "alpha=0.1 的成功率与熵")
    many = lambda a: sum(softmax([1 / a] * 2 + [0] * 1000)[:2])
    close(many(0.5), 0.0146, 6e-5, "两条成功、一千条失败")
    kl = lambda ref, b: ascend(ref, lambda p: value(p, REWARD) - b * sum(
        x * math.log(x / y) for x, y in zip(p, ref)), 1500, 0.5)
    q = kl(START1, 0.5)
    close(q, (0.6379, 0.3189, 0.0432), 6e-5, "KL 正则的最优策略")
    twice = kl(kl(START1, 1.0), 1.0)
    close(twice, q, 1e-6, "beta=1 解两轮等于 beta=0.5 解一轮")
    out["many_wrong"], out["kl_half"] = many(0.5), q

    # 高协方差 token：精确均值下的中心化乘积
    j, lm = value(START1, REWARD), value(START1, [math.log(v) for v in START1])
    c = [(math.log(p) - lm) * (r - j) for p, r in zip(START1, REWARD)]
    close(c, (0.087, -0.087, 0.260), 6e-4, "起点一的 c 值")
    out["c_values"] = c

    # 习题 18.2：逐个关闭其他 logit 的更新，测量各自贡献
    p, r = (0.6, 0.3, 0.1), (0, 1, 0)
    z = [math.log(v) for v in p]
    u = grad(lambda q: value(softmax(q), r), z)
    parts = []
    for i in range(3):
        a, b = list(z), list(z)
        a[i] += ETA * u[i]
        b[i] -= ETA * u[i]
        parts.append((entropy(softmax(a)) - entropy(softmax(b))) / (2 * ETA))
    close(entropy(p), 0.8979, 6e-5, "习题 18.2 初始熵")
    close(u, (-0.18, 0.21, -0.03), 1e-8, "习题 18.2 更新方向")
    close([math.log(v) + entropy(p) for v in p], (0.3871, -0.3060, -1.4046), 6e-5, "log pi + H")
    close(parts, (0.0418, 0.0193, -0.0042), 6e-5, "习题 18.2 各项贡献")
    close(sum(parts), 0.0569, 6e-5, "习题 18.2 总变化")
    close(math.exp(-entropy(p)), 0.407, 6e-4, "习题 18.2 分界线")
    path = [entropy(q) for q in run(p, r, 1000)]
    assert max(path) > path[0] and path[-1] < 0.01, "熵先升后趋于零"
    out["ex16_6_parts"], out["ex16_6_peak_entropy"] = parts, max(path)

    # 习题 18.3：二分搜索最大系数
    amax = largest(many)
    bmax = largest(lambda b: sum(softmax([math.log(0.5) + 1 / b, math.log(0.25) + 1 / b, math.log(0.25)])[:2]))
    close([amax, bmax], (0.119, 0.910), 6e-4, "习题 18.3 的系数上限")
    out["ex16_7_alpha_max"], out["ex16_7_beta_max"] = amax, bmax
    return out


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
