"""第 19 章新增 19.10 节：算例 19.1、19.2，19.10.2 的梯度偏差，存储量，习题 19.6、19.7。只用标准库。"""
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


def main() -> dict:
    out = {}
    experts = [[math.log(4), 0.0], [0.0, math.log(1.5)]]  # 两个专家给 (STOP, D) 的 logit

    # 算例 19.1
    z_mu, l_mu = moe([0.501, 0.500], experts, 1)
    mu = softmax(l_mu)
    shifted = [[math.log(4) - 0.002, 0.0], experts[1]]
    z_same, l_same = moe([0.501, 0.500], shifted, 1)
    same = softmax(l_same)
    z_flip, l_flip = moe([0.500, 0.501], experts, 1)
    pi = softmax(l_flip)
    assert (z_mu, z_same, z_flip) == ((0,), (0,), (1,)), "算例 19.1 的路由"
    close(mu[1], 0.2, 1e-12, "算例 19.1 行为概率")
    close(pi[1], 0.6, 1e-12, "算例 19.1 翻转后概率")
    close(same[1] / mu[1], 1.0016, 5e-5, "算例 19.1 路由不变时 D 的比率")
    close(same[0] / mu[0], 0.9996, 5e-5, "算例 19.1 路由不变时 STOP 的比率")
    close(pi[0] / mu[0], 0.5, 1e-12, "算例 19.1 翻转时 STOP 的比率")
    close(pi[1] / mu[1], 3.0, 1e-12, "算例 19.1 翻转时 D 的比率")
    out.update(ex1_same_D=same[1] / mu[1], ex1_same_STOP=same[0] / mu[0],
               ex1_flip_D=pi[1] / mu[1], ex1_flip_STOP=pi[0] / mu[0])

    # 平局处的跳变等于 alpha*(F_b-F_a)：用平局两侧的极小扰动核对（k=2，三个专家）
    F3 = [[2.0], [1.0], [-3.0]]
    eps = 1e-9
    _, left = moe([math.log(2), eps, 0.0], F3, 2)
    _, right = moe([math.log(2), 0.0, eps], F3, 2)
    close(right[0] - left[0], (1 / 3) * (-3 - 1), 1e-7, "平局跳变公式")

    # 19.10.2：期望梯度（奖励 0,1；对 D 的 logit 求导）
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

    # 算例 19.2：更新使两个专家给 D 的赔率都乘 1.5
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
            close(x, y, 5e-5, f"算例 19.2 {name}")
        close(got[0] * got[1], got[2], 1e-12, f"算例 19.2 {name} 分解")
        out[f"ex2_{name}"] = got
    param, route = new_p[1] - old_p[1], new_p[0] - new_p[1]
    close(param, 0.0923, 5e-5, "同一路由下的参数变化")
    close(route, -0.4196, 5e-5, "路由变化")
    close(param + route, -0.3273, 5e-5, "总变化")
    out.update(ex2_param=param, ex2_route=route, ex2_total=param + route)

    # 19.10.3：同一参数下，式 (19.10) 与式 (19.21) 之差（奖励 0,1，枚举动作）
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

    # 19.10.4：存储量
    per_token = 48 * 8 * 2
    per_response = sum(per_token for _ in range(32768))
    batch = per_response * 256 * 8
    assert per_token == 768 and per_token == 96 * (4 + 4), "每 token 路由字节数"
    assert per_response == 24 * 2**20, "单条回答 24 MiB"
    assert batch == 48 * 2**30, "一批 48 GiB"
    out.update(route_bytes_token=per_token, route_MiB_response=per_response / 2**20, route_GiB_batch=batch / 2**30)

    # 习题 19.6
    p_inf = softmax([0.0, left[0]])[1]
    p_tr = softmax([0.0, right[0]])[1]
    close(left[0], 5 / 3, 1e-7, "习题 19.6 推理引擎的 logit 差")
    close(right[0], 1 / 3, 1e-7, "习题 19.6 训练引擎的 logit 差")
    close(p_inf, 0.841, 5e-4, "习题 19.6 推理概率")
    close(p_tr, 0.583, 5e-4, "习题 19.6 训练概率")
    close(p_tr / p_inf, 0.693, 5e-4, "习题 19.6 比率")
    out.update(q6_p_infer=p_inf, q6_p_train=p_tr, q6_ratio=p_tr / p_inf)

    # 习题 19.7：基线 0.2
    close(naive(0.2), 0.16, 1e-8, "习题 19.7 不加权")
    close(ex(math.inf, 0.2), 0.24, 1e-8, "习题 19.7 加权")
    close(sum(mu[a] * g[a] for a in range(2)), -0.4, 1e-8, "习题 19.7 得分的期望")
    out.update(q7_naive=naive(0.2), q7_weighted=ex(math.inf, 0.2))
    return out


if __name__ == "__main__":
    print(json.dumps(main(), ensure_ascii=False, indent=2))
