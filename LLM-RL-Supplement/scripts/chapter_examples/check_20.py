"""第 20 章：算例 20.1–20.3，20.5.1、20.9.2、20.10、20.11 节的数字，定理 20.1、20.2，习题 20.6–20.9。只用标准库。"""
import itertools
import json
import math

ACTIONS = ("STOP", "D")


def softmax(v):
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]


def topk(scores, k):
    return tuple(sorted(sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]))


def moe(scores, outputs, k, route=None):
    """真实走一遍 MoE 层：选专家、在选中者内归一化、加权求和。route 给定时即为重放。"""
    z = topk(scores, k) if route is None else route
    alpha = softmax([scores[i] for i in z])
    dim = len(outputs[0])
    return z, [sum(a * outputs[i][j] for a, i in zip(alpha, z)) for j in range(dim)]


def close(a, b, tol, msg):
    assert abs(a - b) <= tol, f"{msg}: {a} != {b}"


def score_grad(logits, a, h=1e-6):
    """对 D 的 logit 作中心差分，得到 d log pi(a)。"""
    f = lambda d: math.log(softmax([logits[0], logits[1] + d])[a])
    return (f(h) - f(-h)) / (2 * h)


def solve(A, b):
    """高斯消元解线性方程组。"""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(M[r][i]))
        M[i], M[p] = M[p], M[i]
        for r in range(n):
            if r != i:
                f = M[r][i] / M[i][i]
                M[r] = [x - f * y for x, y in zip(M[r], M[i])]
    return [M[i][n] / M[i][i] for i in range(n)]


def grad_logits(p, coef):
    """sum_y coef[y] * d log pi(y) / d logit：得分函数是独热向量减去 pi。"""
    return [sum(c * ((y == j) - p[j]) for y, c in enumerate(coef)) for j in range(len(p))]


def check_trajectory_is(out):
    """定理 20.1：两步二动作过程，枚举全部轨迹，与 J 的数值微分比较。"""
    R = {(0, 0): 0.0, (0, 1): 1.0, (1, 0): 0.3, (1, 1): 2.0}
    sig = lambda x: 1 / (1 + math.exp(-x))
    mu = [0.7, {0: 0.2, 1: 0.9}]  # 选动作 1 的概率，第二步依赖第一步的动作

    def pi(th):
        return [sig(th), {0: sig(2 * th - 1), 1: sig(0.5 - th)}]

    def prob(q, a, b):
        return (q[0] if a else 1 - q[0]) * (q[1][a] if b else 1 - q[1][a])

    J = lambda th: sum(prob(pi(th), a, b) * r for (a, b), r in R.items())
    th, h = 0.3, 1e-5
    dlog = lambda a, b: (math.log(prob(pi(th + h), a, b)) - math.log(prob(pi(th - h), a, b))) / (2 * h)
    w = lambda a, b: prob(pi(th), a, b) / prob(mu, a, b)
    close(sum(prob(mu, *t) * w(*t) * r for t, r in R.items()), J(th), 1e-12, "定理 20.1 目标")
    g = sum(prob(mu, *t) * w(*t) * r * dlog(*t) for t, r in R.items())
    close(g, (J(th + h) - J(th - h)) / (2 * h), 1e-8, "定理 20.1 梯度")
    out["thm1_grad"] = g


def check_vtrace(out):
    """定理 20.2：两状态两动作，直接按定义枚举 n 步片段算期望目标，核对固定点。"""
    pi, mu = [[0.4, 0.6], [0.7, 0.3]], [[0.8, 0.2], [0.1, 0.9]]
    P = [[[0.9, 0.1], [0.2, 0.8]], [[0.5, 0.5], [0.3, 0.7]]]
    r, gamma = [[0.0, 1.0], [0.5, -0.2]], 0.9

    def value(q):  # 策略 q 的价值
        A = [[(s == t) - gamma * sum(q[s][a] * P[s][a][t] for a in range(2)) for t in range(2)] for s in range(2)]
        return solve(A, [sum(q[s][a] * r[s][a] for a in range(2)) for s in range(2)])

    def T(V, s0, n, rb, cb):  # 式 (20.17) 的期望，逐条轨迹枚举
        total = 0.0
        for path in itertools.product(range(2), repeat=2 * n):
            s, p, disc, v = s0, 1.0, 1.0, V[s0]
            for a, s2 in zip(path[::2], path[1::2]):
                p *= mu[s][a] * P[s][a][s2]
                ratio = pi[s][a] / mu[s][a]
                v += disc * min(rb, ratio) * (r[s][a] + gamma * V[s2] - V[s])
                disc *= gamma * min(cb, ratio)
                s = s2
            total += p * v
        return total

    for rb, cb in ((1.0, 1.0), (1.0, 0.5), (0.5, 1.0), (10.0, 1.0)):
        q = []
        for s in range(2):
            m = [min(rb * mu[s][a], pi[s][a]) for a in range(2)]
            q.append([x / sum(m) for x in m])
        V = value(q)
        for n in (1, 2, 4):
            for s in range(2):
                close(T(V, s, n, rb, cb), V[s], 1e-10, "定理 20.2 固定点")
        U = [0.0, 0.0]
        if rb >= cb:
            for _ in range(400):
                U = [T(U, s, 2, rb, cb) for s in range(2)]
            close(max(abs(U[s] - V[s]) for s in range(2)), 0.0, 1e-9, "反复应用收敛到同一固定点")
        out[f"thm2_V_{rb}_{cb}"] = V


def check_expert(out):
    pi, mu_e, R, K = (0.1, 0.6, 0.3), (0.8, 0.1, 0.1), (1.0, 0.0, 0.0), 3
    close(0.9 ** 3, 0.729, 1e-12, "全部失败的概率")
    group = (1, 2, 0)
    mean = sum(R[y] for y in group) / K
    coef = [0.0] * 3
    for y in group:
        coef[y] += (R[y] - mean) / K
    for x, y in zip(grad_logits(pi, coef), (2 / 9, -1 / 9, -1 / 9)):
        close(x, y, 1e-12, "算例 20.1 更新方向")
    G = lambda q: grad_logits(pi, [q[y] * R[y] for y in range(3)])[0]
    close(G(pi), 0.09, 1e-12, "期望奖励的梯度")
    close(G(mu_e), 0.72, 1e-12, "专家一项")
    close((K - 1) / K * G(pi) + G(mu_e) / K, 0.30, 1e-12, "混合后的期望梯度")
    close(grad_logits(pi, [mu_e[y] * pi[y] / mu_e[y] * R[y] for y in range(3)])[0], 0.09, 1e-12, "加权后")
    close(0.3 ** 2 / 0.001, 90, 1e-9, "二阶矩的贡献")
    m = [(K - 1) / K * p + q / K for p, q in zip(pi, mu_e)]
    w = [p / x for p, x in zip(pi, m)]
    for x, y in zip(m, (0.333, 0.433, 0.233)):
        close(x, y, 5e-4, "混合分布")
    for x, y in zip(w, (0.3, 1.38, 1.29)):
        close(x, y, 5e-3, "混合权重")
    assert max(w) <= K / (K - 1)
    # 枚举所有组，核对式 (20.13) 无偏，减去固定基线也不变
    for b in (0.0, 0.4):
        tot = 0.0
        for ys in itertools.product(range(3), repeat=K):
            p = pi[ys[0]] * pi[ys[1]] * mu_e[ys[2]]
            tot += p * sum(w[y] * (R[y] - b) * ((y == 0) - pi[0]) for y in ys) / K
        close(tot, 0.09, 1e-12, "式 (20.13) 无偏")
    close(0.9 ** 100, 2.7e-5, 5e-7, "一百个 token 的权重")
    f, h = (lambda u: u / (u + 0.1)), 1e-6
    for p, want in ((0.01, 0.083), (0.1, 0.25), (0.9, 0.09)):
        close((f(p + h) - f(p - h)) / (2 * h) * p, want, 5e-4, "整形后的权重")
    # 习题 20.8
    pi, mu_e, R = (0.1, 0.6, 0.3), (0.98, 0.01, 0.01), (1, 1, 0)
    var = {}
    for name, q in (("pi", pi), ("expert", mu_e), ("mix", [(a + b) / 2 for a, b in zip(pi, mu_e)])):
        x = [p / s * r for p, s, r in zip(pi, q, R)]
        mean = sum(s * v for s, v in zip(q, x))
        close(mean, 0.7, 1e-12, "习题 20.8 无偏")
        var[name] = sum(s * (v - mean) ** 2 for s, v in zip(q, x))
    close(var["pi"], 0.21, 1e-12, "习题 20.8 同策略")
    close(var["expert"], 35.52, 5e-3, "习题 20.8 专家")
    close(var["mix"], 0.709, 5e-4, "习题 20.8 混合")
    out.update({f"q8_var_{k}": v for k, v in var.items()})


def check_restart(out):
    """20.9.2 与习题 20.9：按重来次数逐项累加，不用闭式。"""
    mu, c = (0.5, 0.5), (0.9, 0.9 ** 10)
    kept, alive = [0.0, 0.0], 1.0
    for _ in range(400):
        for y in range(2):
            kept[y] += alive * mu[y] * c[y]
        alive *= 1 - sum(m * x for m, x in zip(mu, c))
    close(c[1], 0.349, 5e-4, "长回答写完的概率")
    close(kept[0], 0.721, 5e-4, "短回答的比例")
    close(grad_logits(mu, kept)[0], 0.221, 5e-4, "奖励相同时的推力")
    g = lambda q, b: grad_logits(mu, [-q[0] * b, q[1] * (1 - b)])[1]
    close(g(mu, 0.0), 0.25, 1e-12, "习题 20.9 真正的梯度")
    close(g(kept, 0.0), 0.140, 5e-4, "习题 20.9 不减基线")
    close(g(kept, kept[1]), 0.201, 5e-4, "习题 20.9 减基线")
    out.update(restart_short=kept[0], q9_naive=g(kept, 0.0), q9_baseline=g(kept, kept[1]))


def check_speculative(out):
    nu, pi = (0.8, 0.2), (0.4, 0.6)

    def output(ell, residual):
        acc = [min(1.0, ell * p / n) for p, n in zip(pi, nu)]
        kept = [n * a for n, a in zip(nu, acc)]
        left = [max(p - n, 0.0) for p, n in zip(pi, nu)]
        redraw = [x / sum(left) for x in left] if residual else pi
        return [k + (1 - sum(kept)) * d for k, d in zip(kept, redraw)]

    for args, want in (((1, True), pi), ((2, True), nu), ((2, False), nu), ((1, False), (0.56, 0.44))):
        got = output(*args)
        for x, y in zip(got, want):
            close(x, y, 1e-12, f"推测解码 {args}")
        out[f"spec_{args[0]}_{'residual' if args[1] else 'policy'}"] = got


def main() -> dict:
    out = {}
    check_trajectory_is(out)
    check_vtrace(out)
    check_expert(out)
    check_restart(out)
    check_speculative(out)
    experts = [[math.log(4), 0.0], [0.0, math.log(1.5)]]  # 两个专家给 (STOP, D) 的 logit

    # 算例 20.2
    z_mu, l_mu = moe([0.501, 0.500], experts, 1)
    mu = softmax(l_mu)
    shifted = [[math.log(4) - 0.002, 0.0], experts[1]]
    z_same, l_same = moe([0.501, 0.500], shifted, 1)
    same = softmax(l_same)
    z_flip, l_flip = moe([0.500, 0.501], experts, 1)
    pi = softmax(l_flip)
    assert (z_mu, z_same, z_flip) == ((0,), (0,), (1,)), "算例 20.2 的路由"
    close(mu[1], 0.2, 1e-12, "算例 20.2 行为概率")
    close(pi[1], 0.6, 1e-12, "算例 20.2 翻转后概率")
    close(same[1] / mu[1], 1.0016, 5e-5, "算例 20.2 路由不变时 D 的比率")
    close(same[0] / mu[0], 0.9996, 5e-5, "算例 20.2 路由不变时 STOP 的比率")
    close(pi[0] / mu[0], 0.5, 1e-12, "算例 20.2 翻转时 STOP 的比率")
    close(pi[1] / mu[1], 3.0, 1e-12, "算例 20.2 翻转时 D 的比率")
    out.update(ex1_same_D=same[1] / mu[1], ex1_same_STOP=same[0] / mu[0],
               ex1_flip_D=pi[1] / mu[1], ex1_flip_STOP=pi[0] / mu[0])

    # 平局处的跳变等于 alpha*(F_b-F_a)：用平局两侧的极小扰动核对（k=2，三个专家）
    F3 = [[2.0], [1.0], [-3.0]]
    eps = 1e-9
    _, left = moe([math.log(2), eps, 0.0], F3, 2)
    _, right = moe([math.log(2), 0.0, eps], F3, 2)
    close(right[0] - left[0], (1 / 3) * (-3 - 1), 1e-7, "平局跳变公式")

    # 20.10.2：期望梯度（奖励 0,1；对 D 的 logit 求导）
    R = (0.0, 1.0)
    g = [score_grad(l_flip, a) for a in range(2)]
    close(g[0], -0.6, 1e-8, "STOP 的得分")
    close(g[1], 0.4, 1e-8, "D 的得分")
    J = lambda d: sum(p * r for p, r in zip(softmax([l_flip[0], l_flip[1] + d]), R))
    true = (J(1e-6) - J(-1e-6)) / 2e-6
    ex = lambda c, b=0.0: sum(mu[a] * min(c, pi[a] / mu[a]) * (R[a] - b) * g[a] for a in range(2))
    naive = lambda b=0.0: sum(mu[a] * (R[a] - b) * g[a] for a in range(2))
    close(true, 0.24, 1e-8, "目标策略的真实梯度")
    close(naive(), 0.08, 1e-8, "当作同策略的梯度")
    close(ex(math.inf), true, 1e-8, "比率修正恢复真实梯度")
    close(ex(2.0), 0.16, 1e-8, "比率截到 2 的梯度")
    bias = sum(mu[a] * (1 - pi[a] / mu[a]) * R[a] * g[a] for a in range(2))
    close(naive() - true, bias, 1e-8, "偏差项")
    out.update(grad_true=true, grad_naive=naive(), grad_cap2=ex(2.0), grad_bias=bias)

    # 算例 20.3：更新使两个专家给 D 的赔率都乘 1.5
    new = [[l[0], l[1] + math.log(1.5)] for l in experts]
    old_p = [softmax(l)[1] for l in experts]
    new_p = [softmax(l)[1] for l in new]
    close(new_p[0], 3 / 11, 1e-12, "专家 1 更新后")
    close(new_p[1], 9 / 13, 1e-12, "专家 2 更新后")
    m = old_p[0]
    rows = {"natural": (old_p[1], new_p[0]), "R2": (old_p[1], new_p[1]), "R3": (old_p[0], new_p[0])}
    want = {"natural": (3.0, 0.4545, 1.3636), "R2": (3.0, 1.1538, 3.4615), "R3": (1.0, 1.3636, 1.3636)}
    for name, (po, pn) in rows.items():
        got = (po / m, pn / po, pn / m)
        for x, y in zip(got, want[name]):
            close(x, y, 5e-5, f"算例 20.3 {name}")
        close(got[0] * got[1], got[2], 1e-12, f"算例 20.3 {name} 分解")
        out[f"ex2_{name}"] = got
    param, route = new_p[1] - old_p[1], new_p[0] - new_p[1]
    close(param, 0.0923, 5e-5, "同一路由下的参数变化")
    close(route, -0.4196, 5e-5, "路由变化")
    close(param + route, -0.3273, 5e-5, "总变化")
    out.update(ex2_param=param, ex2_route=route, ex2_total=param + route)

    # 20.10.3：同一参数下，式 (20.10) 与式 (20.27) 之差（奖励 0,1，枚举动作）
    def surrogate(p_d):
        target = (1 - p_d, p_d)
        return sum(mu[a] * target[a] / mu[a] * R[a] for a in range(2))
    gap_r2_first = surrogate(old_p[1]) - surrogate(old_p[1])
    gap_r3_first = surrogate(old_p[1]) - surrogate(old_p[0])
    gap_r2_later = surrogate(new_p[0]) - surrogate(new_p[1])
    close(gap_r2_first, 0.0, 1e-12, "重放旧路由：第一个小批次目标不变")
    close(gap_r3_first, 0.4, 1e-12, "重放推理路由：更新前目标已差 0.6-0.2")
    close(gap_r2_later, route, 1e-12, "重放旧路由：更新后目标之差等于换专家一项")
    out.update(gap_r3_first=gap_r3_first, gap_r2_later=gap_r2_later)

    # 20.10.4：存储量
    per_token = 48 * 8 * 2
    per_response = sum(per_token for _ in range(32768))
    batch = per_response * 256 * 8
    assert per_token == 768 and per_token == 96 * (4 + 4), "每 token 路由字节数"
    assert per_response == 24 * 2**20, "单条回答 24 MiB"
    assert batch == 48 * 2**30, "一批 48 GiB"
    out.update(route_bytes_token=per_token, route_MiB_response=per_response / 2**20, route_GiB_batch=batch / 2**30)

    # 习题 20.6
    p_inf = softmax([0.0, left[0]])[1]
    p_tr = softmax([0.0, right[0]])[1]
    close(left[0], 5 / 3, 1e-7, "习题 20.6 推理引擎的 logit 差")
    close(right[0], 1 / 3, 1e-7, "习题 20.6 训练引擎的 logit 差")
    close(p_inf, 0.841, 5e-4, "习题 20.6 推理概率")
    close(p_tr, 0.583, 5e-4, "习题 20.6 训练概率")
    close(p_tr / p_inf, 0.693, 5e-4, "习题 20.6 比率")
    out.update(q6_p_infer=p_inf, q6_p_train=p_tr, q6_ratio=p_tr / p_inf)

    # 习题 20.7：基线 0.2
    close(naive(0.2), 0.16, 1e-8, "习题 20.7 不加权")
    close(ex(math.inf, 0.2), 0.24, 1e-8, "习题 20.7 加权")
    close(sum(mu[a] * g[a] for a in range(2)), -0.4, 1e-8, "习题 20.7 得分的期望")
    out.update(q7_naive=naive(0.2), q7_weighted=ex(math.inf, 0.2))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
