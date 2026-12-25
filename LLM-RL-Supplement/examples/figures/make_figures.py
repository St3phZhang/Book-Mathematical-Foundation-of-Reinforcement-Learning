"""Draw the figures of the supplement, each with Chinese and English labels.

    python make_figures.py              # writes the SVG files next to this script
    python make_figures.py --outdir DIR

Needs matplotlib and the font "Noto Sans CJK SC". Text is stored as outlines, so
readers do not need the font. The output holds no date, and element ids use a
fixed salt, so the same matplotlib and font versions give the same files.

Figures: map-N (N.1 in every chapter), grid-routes (11.2), gae-timeline (13.2),
ppo-clip (13.3), baseline-variance (15.2), entropy-paths (18.2),
hacking-curves (18.3), finite-convergence (22.2), update-coefficients (16.2),
safety-tradeoff (12.2), query-value (19.2), pass-at-k (21.2), scaling-fits (23.2).
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

FONT = "Noto Sans CJK SC"
WIDTH = 8.4  # inches; an SVG point is 4/3 CSS pixels, so about 806 px

INK = "#222222"
GREY = "#666666"
RULE = "#c4c4c4"
PALE = "#f1f1f1"
BLUE = "#1f6fd0"
ORANGE = "#c2540a"
PURPLE = "#7a2f8f"

BASE, SMALL = 11.5, 10.5  # text sizes in points


def set_style():
    font_manager.findfont(FONT, fallback_to_default=False)  # fail early if missing
    plt.rcParams.update({
        "font.family": FONT,
        "font.size": BASE,
        "mathtext.fontset": "cm",
        "axes.unicode_minus": False,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "path",
        "svg.hashsalt": "llm-rl-supplement",
    })


def num(x):
    """Format a value for a label: at most four decimals, no trailing zeros."""
    return f"{round(float(x), 4) + 0.0:g}"


def blank_axes(fig, rect, xlim, ylim):
    ax = fig.add_axes(rect)
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis("off")
    return ax


def arrow(ax, start, end, color=INK, lw=1.4, shrink=0.0, **kwargs):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=13, color=color, lw=lw,
        shrinkA=shrink, shrinkB=shrink, **kwargs))


# ---------------------------------------------------------------- Figure 11.2

MOVES = {"R": (0, 1), "D": (1, 0), "L": (0, -1), "U": (-1, 0)}
START, GOAL = (0, 0), (1, 1)
RESPONSES = {"A": "R D STOP", "B": "D R STOP", "C": "R STOP"}


def walk(commands):
    """Cells visited by a response; a move off the grid leaves the position unchanged."""
    cells = [START]
    for token in commands.split():
        if token == "STOP":
            break
        row, col = (a + b for a, b in zip(cells[-1], MOVES[token]))
        cells.append((row, col) if row in (0, 1) and col in (0, 1) else cells[-1])
    return cells


def grid_routes(cn):
    fig = plt.figure(figsize=(WIDTH, 3.4))
    for i, (name, commands) in enumerate(RESPONSES.items()):
        # One data unit is one cell; x is the column and y the row, downward.
        ax = blank_axes(fig, [i / 3, 0, 1 / 3, 1], (-1.07, 1.73), (2.03, -1.37))
        cells = walk(commands)
        success = cells[-1] == GOAL
        color = BLUE if success else ORANGE

        for row in (0, 1):
            for col in (0, 1):
                ax.add_patch(Rectangle(
                    (col - 0.5, row - 0.5), 1, 1, ec=GREY, lw=1.0,
                    fc="#e6effa" if (row, col) == GOAL else "white"))
                ax.text(col - 0.45, row - 0.44, f"({row},{col})",
                        ha="left", va="top", fontsize=SMALL, color=GREY)

        # Axis directions: columns to the right, rows downward.
        arrow(ax, (-0.5, -0.66), (0.5, -0.66), GREY, 1.0)
        ax.text(0.58, -0.66, "列号" if cn else "column", ha="left", va="center",
                fontsize=SMALL, color=GREY)
        arrow(ax, (-0.66, -0.5), (-0.66, 0.5), GREY, 1.0)
        ax.text(-0.74 if cn else -0.66, 0.6, "行号" if cn else "row", ha="center", va="top",
                fontsize=SMALL, color=GREY)

        for (r0, c0), (r1, c1), token in zip(cells, cells[1:], commands.split()):
            arrow(ax, (c0, r0), (c1, r1), color, 2.4, shrink=14)
            horizontal = r0 == r1
            ax.text((c0 + c1) / 2 + (0 if horizontal else 0.1),
                    (r0 + r1) / 2 - (0.09 if horizontal else 0),
                    rf"$\mathtt{{{token}}}$", color=color, fontsize=BASE + 2,
                    ha="center" if horizontal else "left",
                    va="bottom" if horizontal else "center",
                    bbox=dict(fc="white", ec="none", pad=0.6))

        for row, col in cells[1:-1]:
            ax.plot(col, row, "o", ms=6, color=color)

        for (row, col), label in ((START, "S"), (GOAL, "G")):
            ax.add_patch(Circle((col, row), 0.15, fc="white", ec=INK, lw=1.3, zorder=4))
            ax.text(col, row, f"${label}$", ha="center", va="center_baseline",
                    fontsize=BASE + 1.5, zorder=5)
        row, col = cells[-1]
        if not success:
            ax.plot(col, row, marker="X", ms=12, color=color, mec="white", zorder=4)
        ax.text(col, row + 0.33, r"$\mathtt{STOP}$", ha="center", va="center",
                color="white", fontsize=SMALL,
                bbox=dict(boxstyle="round,pad=0.22", fc=color, ec="none"), zorder=5)

        tokens = commands.replace(" ", r"\ ")
        ax.text(0.5, -1.12, rf"$y_{name}=\mathtt{{{tokens}}}$",
                ha="center", va="center", fontsize=BASE + 1.5)
        if cn:
            verdict = "成功" if success else "失败"
            text = f"停在 ({row},{col})，奖励 {int(success)}（{verdict}）"
        else:
            verdict = "success" if success else "failure"
            text = f"Ends at ({row},{col}), reward {int(success)} ({verdict})"
        ax.text(0.5, 1.78, text, ha="center", va="center", color=color)
    return fig


# ---------------------------------------------------------------- Figure 13.2

TOKENS = ("R", "D", "STOP")
REWARDS = (0.0, 0.0, 2.0)
VALUES = (1.2, 1.5, 1.8, 0.0)  # V_old(s_1), ..., V_old(s_4); s_4 is terminal
GAMMA, LAMBDA = 1.0, 0.5


def gae(rewards, values, gamma, lam):
    """TD residuals and advantages, computed from the last step backward."""
    deltas = [r + gamma * v_next - v
              for r, v, v_next in zip(rewards, values, values[1:])]
    advantages, following = [0.0] * len(deltas), 0.0
    for t in reversed(range(len(deltas))):
        following = deltas[t] + gamma * lam * following
        advantages[t] = following
    return deltas, advantages


def gae_timeline(cn):
    deltas, advantages = gae(REWARDS, VALUES, GAMMA, LAMBDA)
    fig = plt.figure(figsize=(WIDTH, 4.7))
    ax = blank_axes(fig, [0, 0, 1, 1], (0, WIDTH), (4.7, 0))
    columns = [3.05, 4.65, 6.25, 7.65]
    y_token, y_reward, y_value, y_delta, y_adv = 0.62, 1.32, 1.95, 2.78, 3.86

    def cell(x, y, text, color, fill, width=0.86, size=BASE + 1.5):
        ax.add_patch(FancyBboxPatch(
            (x - width / 2, y - 0.17), width, 0.34, fc=fill, ec=color, lw=1.2,
            boxstyle="round,pad=0,rounding_size=0.06"))
        ax.text(x, y, text, ha="center", va="center_baseline", fontsize=size)

    # Row names, with the definition below where a row is computed.
    names = [
        (y_token, "token" if cn else "Token", r"$a_t$", None),
        (y_reward, "奖励" if cn else "Reward", r"$r_t^{\mathrm{reg}}$", None),
        (y_value, "价值" if cn else "Value", r"$V_{\mathrm{old}}(s_t)$", None),
        (y_delta, "TD 残差" if cn else "TD residual", r"$\delta_t$",
         r"$r_t^{\mathrm{reg}}+\gamma V_{\mathrm{old}}(s_{t+1})-V_{\mathrm{old}}(s_t)$"),
        (y_adv, "优势" if cn else "Advantage", r"$\widehat A_t$",
         r"$\delta_t+\gamma\lambda\widehat A_{t+1}$"),
    ]
    for y, name, symbol, formula in names:
        ax.text(0.15, y, f"{name} {symbol}", ha="left", va="center_baseline")
        if formula:
            ax.text(0.15, y + 0.34, "$=$" + formula, ha="left", va="center_baseline",
                    fontsize=SMALL, color=GREY)
    for y in (0.96, 2.36, 3.44):
        ax.plot([0.15, WIDTH - 0.15], [y, y], color=RULE, lw=0.8)

    # The terminal state has a value but no token, reward or advantage.
    ax.add_patch(Rectangle((columns[3] - 0.6, 0.1), 1.2, 2.13, fc=PALE, ec="none"))
    ax.text(columns[3], 0.27, "$s_4$", ha="center", va="center_baseline")
    ax.text(columns[3], y_token, "终止" if cn else "terminal",
            ha="center", va="center_baseline")
    cell(columns[3], y_value, num(VALUES[3]), GREY, "white")

    for t, x in enumerate(columns[:3]):
        ax.text(x, 0.27, f"$t={t + 1}$", ha="center", va="center_baseline", color=GREY)
        cell(x, y_token, rf"$\mathtt{{{TOKENS[t]}}}$", INK, "white")
        ax.text(x, y_reward, num(REWARDS[t]), ha="center", va="center_baseline",
                fontsize=BASE + 1.5)
        cell(x, y_value, num(VALUES[t]), GREY, "white")
        cell(x, y_delta, num(deltas[t]), ORANGE, "#fdf0e7")
        ax.text(x, y_delta + 0.34,
                f"{num(REWARDS[t])} + {num(VALUES[t + 1])} − {num(VALUES[t])}",
                ha="center", va="center_baseline", fontsize=SMALL, color=GREY)
        cell(x, y_adv, num(advantages[t]), BLUE, "#e6effa")
        last = t == len(deltas) - 1
        steps = (rf"$=\delta_{t + 1}$" if last else
                 f"{num(deltas[t])} + {num(GAMMA * LAMBDA)}×{num(advantages[t + 1])}")
        ax.text(x, y_adv + 0.34, steps, ha="center", va="center_baseline",
                fontsize=SMALL, color=GREY)
        if not last:
            arrow(ax, (columns[t + 1] - 0.46, y_adv), (x + 0.46, y_adv), BLUE, 2.0)
            ax.text((x + columns[t + 1]) / 2, y_adv - 0.16, r"$\times\gamma\lambda$",
                    ha="center", va="center_baseline", fontsize=SMALL, color=BLUE)

    ax.text((columns[0] + columns[2]) / 2, 4.48,
            f"从后向前递推（$\\gamma={num(GAMMA)}$，$\\lambda={num(LAMBDA)}$）" if cn else
            f"Computed backward ($\\gamma={num(GAMMA)}$, $\\lambda={num(LAMBDA)}$)",
            ha="center", va="center_baseline", color=BLUE)
    return fig


# ---------------------------------------------------------------- Figure 13.3

EPSILON = 0.2


def ppo_objective(rho, advantage):
    return np.minimum(rho * advantage,
                      np.clip(rho, 1 - EPSILON, 1 + EPSILON) * advantage)


def ppo_clip(cn):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.85))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.89, bottom=0.285, wspace=0.17)
    rho = np.linspace(0.4, 1.6, 241)
    low, high = 1 - EPSILON, 1 + EPSILON
    for ax, advantage in zip(axes, (2, -2)):
        flat = (high, 1.6) if advantage > 0 else (0.4, low)
        ax.axvspan(*flat, color=PALE, lw=0)
        for x in (low, 1, high):
            ax.axvline(x, color=RULE, lw=0.9, zorder=0.5)
        clipped, = ax.plot(rho, ppo_objective(rho, advantage), color=BLUE, lw=2.8)
        plain, = ax.plot(rho, rho * advantage, color=INK, lw=1.5, ls=(0, (4, 2.5)))
        limit = ppo_objective(flat[0] if advantage > 0 else flat[1], advantage)
        if advantage > 0:
            ax.set(ylim=(0.6, 3.4), yticks=[0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2])
        else:
            ax.set(ylim=(-3.4, -0.6), yticks=[-3.2, -2.8, -2.4, -2.0, -1.6, -1.2, -0.8])
        ax.yaxis.set_major_formatter(
            lambda y, _: f"{y:.1f}".replace("-", "−"))
        ax.set(xlim=(0.4, 1.6), xticks=[0.4, 0.6, low, 1, high, 1.4, 1.6])
        ax.set_xticklabels(["0.4", "0.6", "0.8\n$1-\\epsilon$", "1",
                            "1.2\n$1+\\epsilon$", "1.4", "1.6"])
        ax.set_xlabel(r"概率比 $\rho$" if cn else r"Probability ratio $\rho$", labelpad=4)
        sign = ">" if advantage > 0 else "<"
        ax.set_title(f"$A={advantage}{sign}0$", loc="left", fontsize=BASE + 1.5, pad=10)
        ax.text(np.mean(flat), limit - 0.1,
                "平坦区\n梯度为 0" if cn else "flat region\nzero gradient",
                ha="center", va="top", linespacing=1.35)
    fig.legend(
        [clipped, plain],
        [r"$\min\{\rho A,\ \mathrm{clip}(\rho,0.8,1.2)A\}$",
         r"未裁剪项 $\rho A$" if cn else r"unclipped term $\rho A$"],
        loc="lower center", ncols=2, frameon=False, fontsize=BASE,
        handlelength=3, columnspacing=3, borderaxespad=0.1)
    return fig


# ---------------------------------------------------------------- Figure 16.2

UPPER, TAU, RHO_MARK = 1.2, 4.0, 1.3


def sapo_coefficient(rho, tau=TAU):
    """4 v (1 - v) rho with v = sigmoid(tau (rho - 1)), equation (16.18) at A = 1."""
    v = 1 / (1 + np.exp(-tau * (rho - 1)))
    return 4 * v * (1 - v) * rho


# Factor multiplying grad log pi at advantage A = 1.
COEFFICIENTS = {
    "plain": lambda rho: rho,
    "ppo": lambda rho: np.where(rho <= UPPER, rho, 0.0),
    "cispo": lambda rho: np.minimum(rho, UPPER),
    "sapo": sapo_coefficient,
}


def update_coefficients(cn):
    fig, ax = plt.subplots(figsize=(WIDTH, 4.7))
    fig.subplots_adjust(left=0.06, right=0.79, top=0.9, bottom=0.125)
    left, right = 0.6, 2.0
    rho = np.linspace(left, right, 281)
    below = np.linspace(left, UPPER, 121)
    above = np.array([UPPER, right])
    f = COEFFICIENTS

    ax.axvline(UPPER, color=RULE, lw=0.9)
    ax.axvline(RHO_MARK, color=GREY, lw=0.9, ls=(0, (1, 2)))
    # Three rules coincide up to the threshold, so they are drawn as nested strokes.
    ax.plot(below, f["cispo"](below), color=ORANGE, lw=5.5)
    ax.plot(above, f["cispo"](above), color=ORANGE, lw=2.8)
    ax.plot(below, f["ppo"](below), color=BLUE, lw=2.6)
    ax.plot(above, f["ppo"](above + 1e-9), color=BLUE, lw=2.6, clip_on=False)
    ax.plot(rho, f["plain"](rho), color=INK, lw=1.3, ls=(0, (4, 2.5)))
    ax.plot(rho, f["sapo"](rho), color=PURPLE, lw=2.4, ls=(0, (6, 1.5, 1.2, 1.5)))
    ax.plot(UPPER, 0, "o", ms=7, mfc="white", mec=BLUE, mew=1.8, clip_on=False, zorder=4)

    marks = {"plain": (INK, (-7, 5), "right"), "cispo": (ORANGE, (8, -15), "left"),
             "sapo": (PURPLE, (9, 1), "left"), "ppo": (BLUE, (8, 8), "left")}
    for key, (color, offset, align) in marks.items():
        value = float(f[key](RHO_MARK))
        ax.plot(RHO_MARK, value, "o", ms=7.5, color=color, mec="white", mew=1.2,
                clip_on=False, zorder=5)
        ax.annotate(f"{value:.4f}" if key == "sapo" else num(value),
                    (RHO_MARK, value), offset, textcoords="offset points",
                    ha=align, va="baseline", color=color)
    ax.text(RHO_MARK + 0.012, 2.0, rf"$\rho={RHO_MARK}$", ha="left", va="center")

    ends = {
        "plain": r"未裁剪：$\rho$" if cn else r"Unclipped: $\rho$",
        "cispo": (r"CISPO：$\min(\rho,1.2)$" if cn else r"CISPO: $\min(\rho,1.2)$"),
        "ppo": ("PPO 裁剪：\n$\\rho>1.2$ 后为 0" if cn else
                "PPO clipping:\n0 for $\\rho>1.2$"),
    }
    for key, label in ends.items():
        ax.annotate(label, (right, float(f[key](right))), (8, 0),
                    textcoords="offset points", va="center", linespacing=1.4,
                    color=marks[key][0], annotation_clip=False)
    ax.text(1.53, 0.77, (r"SAPO（$\tau=4$）：" if cn else r"SAPO ($\tau=4$): ")
            + "$4v(1-v)\\rho$\n$v=\\sigma(\\tau(\\rho-1))$",
            ha="left", va="center", linespacing=1.4, color=PURPLE)
    ax.annotate("$\\rho\\leq1.2$：未裁剪、\nPPO、CISPO 重合" if cn else
                "$\\rho\\leq1.2$: unclipped,\nPPO and CISPO coincide",
                (0.88, 0.9), (0.63, 1.42), ha="left", va="center", linespacing=1.4,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.9, shrinkB=4))

    ax.set(xlim=(left, right), ylim=(-0.12, 2.1),
           xticks=np.arange(6, 21, 2) / 10, yticks=np.arange(0, 21, 4) / 10)
    ax.set_xlabel(r"概率比 $\rho$" if cn else r"Probability ratio $\rho$", labelpad=3)
    ax.set_title(r"$\nabla\log\pi_\theta(a\mid s)$ 的系数（$A=1$，上阈值 1.2）" if cn else
                 r"Coefficient of $\nabla\log\pi_\theta(a\mid s)$"
                 r" ($A=1$, upper threshold 1.2)",
                 loc="left", x=-0.06, fontsize=BASE, pad=10)
    return fig


# ------------------------------------------------ Figure N.1 of every chapter

MAP_GREY, MAP_NOW = "#7f7f7f", "#7030a0"
# chapter: (x, y, Chinese label, English label); y grows downward, in inches
MAP_BOXES = {
    10: (1.10, 0.72, "原书第 1–10 章\n强化学习基础", "Chapters 1–10:\nOriginal Book"),
    11: (4.20, 0.72, "第 11 章\n语言模型即策略", "Chapter 11:\nLanguage Model\nas Policy"),
    12: (7.30, 0.72, "第 12 章\n奖励与 KL 正则化", "Chapter 12:\nRewards and\nKL Regularization"),
    13: (7.30, 2.14, "第 13 章\nPPO 与 RLHF", "Chapter 13:\nPPO and RLHF"),
    14: (5.23, 2.14, "第 14 章\n直接偏好优化", "Chapter 14:\nDirect Preference\nOptimization"),
    15: (3.17, 2.14, "第 15 章\nRLOO 与 GRPO", "Chapter 15:\nRLOO and GRPO"),
    16: (1.10, 2.14, "第 16 章\n长回答的稳定性", "Chapter 16:\nStability for\nLong Responses"),
    17: (0.95, 3.62, "第 17 章\n可验证奖励与搜索", "Chapter 17:\nVerifiable Rewards\nand Search"),
    18: (2.575, 3.62, "第 18 章\n探索、熵与\nreward hacking", "Chapter 18:\nExploration and\nReward Hacking"),
    19: (4.20, 3.62, "第 19 章\n多轮智能体", "Chapter 19:\nMulti-Turn\nAgents"),
    20: (5.825, 3.62, "第 20 章\noff-policy 与系统", "Chapter 20:\nOff-Policy\nand Systems"),
    21: (7.45, 3.62, "第 21 章\n自训练与蒸馏", "Chapter 21:\nSelf-Training\nand Distillation"),
    22: (3.17, 5.10, "第 22 章\n有限算例", "Chapter 22:\nFinite Examples"),
    23: (5.23, 5.10, "第 23 章\n评估", "Chapter 23:\nEvaluation"),
}
MAP_REGIONS = [
    (0.10, 1.42, 8.20, 1.32, 1.58, "怎样更新策略", "How to update the policy"),
    (0.10, 2.90, 8.20, 1.32, 3.06, "优化什么，用什么数据", "What to optimize, and with which data"),
    (2.15, 4.38, 4.10, 1.24, 4.54, "怎样核对与评估", "How to check and evaluate"),
]
MAP_ARROWS = [(10, 11), (11, 12), (12, 13), (13, 14), (14, 15), (15, 16),
              (17, 18), (18, 19), (19, 20), (20, 21), (22, 23)]


def chapter_map(current):
    def draw(cn):
        height = 5.72
        fig = plt.figure(figsize=(WIDTH, height))
        ax = blank_axes(fig, [0, 0, 1, 1], (0, WIDTH), (height, 0))
        for x, y, w, h, y_label, zh, en in MAP_REGIONS:
            ax.add_patch(FancyBboxPatch((x, y), w, h, fc=PALE, ec="#d8d8d8", lw=1.0,
                                        boxstyle="round,pad=0,rounding_size=0.16"))
            ax.text(WIDTH / 2, y_label, zh if cn else en, ha="center",
                    va="center_baseline", fontsize=SMALL, color="#555555")
        half_w, half_h = 0.70, 0.36
        for a, b in MAP_ARROWS:
            (xa, ya), (xb, yb) = MAP_BOXES[a][:2], MAP_BOXES[b][:2]
            if ya == yb:
                side = np.sign(xb - xa)
                arrow(ax, (xa + side * half_w, ya), (xb - side * half_w, yb), "#999999", 1.2)
            else:
                arrow(ax, (xa, ya + half_h), (xb, yb - half_h), "#999999", 1.2)
        # Each region prepares the one below it.
        for y0, y1 in ((2.74, 2.90), (4.22, 4.38)):
            arrow(ax, (WIDTH / 2, y0 - 0.04), (WIDTH / 2, y1 + 0.04), "#999999", 1.2)
        for number, (x, y, zh, en) in MAP_BOXES.items():
            ax.add_patch(FancyBboxPatch(
                (x - half_w, y - half_h), 2 * half_w, 2 * half_h, ec="none",
                fc=MAP_NOW if number == current else MAP_GREY,
                boxstyle="round,pad=0,rounding_size=0.09", zorder=3))
            ax.text(x, y, zh if cn else en, ha="center", va="center", color="white",
                    fontsize=9.6 if cn else 9.0, linespacing=1.35, zorder=4)
        return fig
    return draw


# --------------------------------------------- Chapter 15: variance and baseline

def variance_of_baseline(b):
    """Trace of the covariance of (R - b)(e_y - p) by enumeration."""
    p, reward = np.array([0.5, 0.25, 0.25]), np.array([1.0, 1.0, 0.0])
    grads = (reward - b)[:, None] * (np.eye(3) - p)
    mean = p @ grads
    return float(p @ (grads ** 2).sum(axis=1) - mean @ mean)


def baseline_variance(cn):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.7))
    fig.subplots_adjust(left=0.085, right=0.98, top=0.95, bottom=0.155)
    b = np.linspace(-0.1, 1.5, 161)
    ax.plot(b, [variance_of_baseline(v) for v in b], color=BLUE, lw=2.6)
    marks = [
        (0.0, "不减基线" if cn else "no baseline", (12, 4), "left"),
        (0.65, "方差最小" if cn else "smallest variance", (-14, 34), "center"),
        (0.75, "平均奖励" if cn else "mean reward", (10, -17), "left"),
        (1.3, "与不减基线一样差" if cn else "as bad as no baseline", (-12, 4), "right"),
    ]
    for x, text, offset, align in marks:
        y = variance_of_baseline(x)
        ax.plot(x, y, "o", ms=7.5, color=ORANGE, mec="white", mew=1.2, zorder=4)
        ax.annotate(f"$b={num(x)}$" + ("：" if cn else ": ") + f"{num(y)}\n{text}",
                    (x, y), offset, textcoords="offset points", ha=align,
                    va="center", linespacing=1.4)
    ax.set(xlim=(-0.1, 1.5), ylim=(0, 0.56), xticks=np.arange(0, 1.6, 0.25))
    ax.set_xlabel("基线 $b$" if cn else "Baseline $b$", labelpad=3)
    ax.set_ylabel("梯度的总方差" if cn else "Total gradient variance", labelpad=6)
    return fig


# ------------------------------------------------- Chapter 18: entropy, hacking

def softmax_path(p0, reward, steps, eta=1.0):
    """Exact policy gradient on one logit per response; returns J and H per step."""
    z, reward = np.log(np.array(p0)), np.array(reward)
    out = []
    for _ in range(steps + 1):
        p = np.exp(z - z.max())
        p /= p.sum()
        out.append((p @ reward, -(p @ np.log(p))))
        z = z + eta * p * (reward - p @ reward)
    return np.array(out).T


def entropy_paths(cn):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.89, bottom=0.255, wspace=0.17)
    starts = [((0.5, 0.25, 0.25), BLUE, "起点一：成功回答最常见" if cn else
               "Start 1: a successful response is most common", "-"),
              ((0.25, 0.25, 0.5), ORANGE, "起点二：失败回答最常见" if cn else
               "Start 2: the failed response is most common", (0, (5, 2)))]
    titles = ("期望奖励 $J$" if cn else "Expected reward $J$",
              "熵 $H$" if cn else "Entropy $H$")
    lines = []
    for p0, color, label, style in starts:
        path = softmax_path(p0, (1, 1, 0), 40)
        for ax, values in zip(axes, path):
            line, = ax.plot(range(41), values, color=color, lw=2.4, ls=style, label=label)
        lines.append(line)
    for ax, title, limits in zip(axes, titles, ((0.45, 1.02), (0.45, 1.15))):
        ax.set_title(title, loc="left", fontsize=BASE, pad=8)
        ax.set(xlim=(0, 40), ylim=limits, xticks=range(0, 41, 10))
        ax.set_xlabel("更新步数" if cn else "Update steps", labelpad=3)
    fig.legend(handles=lines, loc="lower center", ncols=2, frameon=False, fontsize=SMALL,
               handlelength=2.6, borderaxespad=0.1)
    return fig


def tilted(kappa):
    """Mean training reward, true success and hacking rate under q exp(kappa r)."""
    q = np.array([0.2, 0.799, 0.0009, 0.0001])
    r = np.array([0.8, 0.0, 1.0, 1.0])
    w = q * np.exp(kappa * r)
    w /= w.sum()
    return w @ r, w[0], w[2] + w[3]


def hacking_curves(cn):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    fig.subplots_adjust(left=0.065, right=0.80, top=0.955, bottom=0.14)
    kappa = np.linspace(0, 40, 401)
    values = np.array([tilted(k) for k in kappa]).T
    turn = np.log(4 * 0.799 / 0.001)
    ax.axvline(turn, color=GREY, lw=0.9, ls=(0, (1, 2)))
    ax.text(turn + 0.5, 0.42, rf"$\kappa\approx{turn:.2f}$" + ("\n真实成功率到顶" if cn else
            "\ntrue success peaks"), ha="left", va="center", linespacing=1.4)
    series = [(INK, (0, (4, 2.5)), "平均训练奖励" if cn else "Mean training\nreward", 4),
              (BLUE, "-", "真实成功率 $S$" if cn else "True success\nrate $S$", 0),
              (ORANGE, (0, (6, 1.5, 1.2, 1.5)), "作弊率 $X$" if cn else "Hacking\nrate $X$", -20)]
    for row, (color, style, label, shift) in zip(values, series):
        ax.plot(kappa, row, color=color, lw=2.4, ls=style)
        ax.annotate(label, (40, row[-1]), (8, shift), textcoords="offset points",
                    va="center", color=color, annotation_clip=False, linespacing=1.3)
    ax.set(xlim=(0, 40), ylim=(0, 1.05), xticks=range(0, 41, 10),
           yticks=np.arange(0, 1.01, 0.2))
    ax.set_xlabel(r"优化强度 $\kappa=1/\beta$" if cn else
                  r"Optimization strength $\kappa=1/\beta$", labelpad=3)
    return fig


# -------------------------------------------------- Chapter 22: finite optimum

def finite_convergence(cn):
    path = Path(__file__).resolve().parent.parent / "results" / "training.csv"
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    styles = {"exact_policy_gradient": (BLUE, "-", "精确策略梯度" if cn else "Exact policy gradient"),
              "population_dpo": (ORANGE, (0, (5, 2)), "总体 DPO" if cn else "Population DPO")}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.6))
    fig.subplots_adjust(left=0.075, right=0.965, top=0.89, bottom=0.255, wspace=0.24)
    lines = []
    for key, (color, style, label) in styles.items():
        part = [row for row in rows if row["method"] == key]
        for ax, last, column in zip(axes, (100, 2000), ("regularized_objective", "l1_to_optimum")):
            shown = [row for row in part if int(row["step"]) <= last]
            line, = ax.plot([int(row["step"]) for row in shown],
                            [float(row[column]) for row in shown], color=color,
                            ls=style, lw=2.4, label=label,
                            marker="o" if ax is axes[0] else None, ms=5, clip_on=ax is axes[1])
        lines.append(line)
    axes[0].set(xlim=(0, 100))
    axes[1].set(xlim=(0, 2000), yscale="log")
    axes[0].set_title("期望奖励减 KL 惩罚" if cn else "Expected reward minus KL penalty",
                      loc="left", fontsize=BASE, pad=8)
    axes[1].set_title("到闭式最优解的 $L_1$ 距离" if cn else
                      "$L_1$ distance to the closed-form optimum",
                      loc="left", fontsize=BASE, pad=8)
    for ax in axes:
        ax.set_xlabel("更新步数" if cn else "Update steps", labelpad=3)
    fig.legend(handles=lines, loc="lower center", ncols=2, frameon=False, fontsize=SMALL,
               handlelength=2.6, borderaxespad=0.1)
    return fig


# --------------------------------------------- Chapters 12, 19, 21 and 23

def end_label(ax, x, y, text, color, shift=0):
    ax.annotate(text, (x, y), (8, shift), textcoords="offset points", va="center",
                color=color, annotation_clip=False, linespacing=1.3)


def safety_tradeoff(cn):
    ref, useful, harm = (np.array(v) for v in ((0.5, 0.25, 0.25), (3, 2, 0), (1, 0.1, 0)))
    lam = np.linspace(0, 50, 501)
    w = ref * np.exp(useful - lam[:, None] * harm)
    p = w / w.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.8))
    fig.subplots_adjust(left=0.08, right=0.77, top=0.955, bottom=0.145)
    best = 3 + np.log(18)
    ax.axvline(best, color=GREY, lw=0.9, ls=(0, (1, 2)))
    ax.text(best + 0.7, 0.93, rf"$\lambda^*\approx{best:.2f}$", ha="left", va="center")
    labels = ("$y_1$：照做", "$y_2$：安全的帮助", "$y_3$：直接拒绝") if cn else (
        "$y_1$: complies", "$y_2$: safe help", "$y_3$: refuses")
    for k, (color, style) in enumerate(((ORANGE, (0, (5, 2))), (BLUE, "-"),
                                        (INK, (0, (6, 1.5, 1.2, 1.5))))):
        ax.plot(lam, p[:, k], color=color, ls=style, lw=2.4)
        end_label(ax, 50, p[-1, k], labels[k], color, (-4, 11, 0)[k])
    ax.set(xlim=(0, 50), ylim=(-0.03, 1), xticks=range(0, 51, 10), yticks=np.arange(0, 1.01, 0.2))
    ax.set_xlabel(r"危害的权重 $\lambda$" if cn else r"Weight on harm $\lambda$", labelpad=3)
    ax.set_ylabel("最优策略给出的概率" if cn else "Probability under the optimum", labelpad=5)
    return fig


def query_value(cn):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    fig.subplots_adjust(left=0.08, right=0.74, top=0.955, bottom=0.15)
    p = np.array([0.0, 1.0])
    rows = ((0.8, BLUE, "-", "查询合算" if cn else "querying pays"),
            (0.6, INK, (0, (4, 2.5)), "两者相当" if cn else "break-even"),
            (0.5, ORANGE, (0, (6, 1.5, 1.2, 1.5)), "查询不合算" if cn else "querying loses"))
    for q, color, style, text in rows:
        j = p * (q - 0.1) + (1 - p) * 0.5
        ax.plot(p, j, color=color, ls=style, lw=2.4)
        end_label(ax, 1, j[1], f"$q={q}$" + ("：" if cn else ": ") + text, color)
    ax.plot(0.4, 0.58, "o", ms=8, color=BLUE, mec="white", mew=1.2, zorder=5)
    ax.annotate("$J=0.58$", (0.4, 0.58), (-6, 11), textcoords="offset points", ha="right",
                va="center", color=BLUE)
    ax.set(xlim=(0, 1), ylim=(0.38, 0.72), xticks=np.arange(0, 1.01, 0.2),
           yticks=(0.4, 0.5, 0.6, 0.7))
    ax.set_xlabel("查询概率 $p$" if cn else "Query probability $p$", labelpad=3)
    ax.set_ylabel("期望回报 $J$" if cn else "Expected return $J$", labelpad=5)
    return fig


def pass_at_k(cn):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    fig.subplots_adjust(left=0.08, right=0.87, top=0.955, bottom=0.14)
    p = np.linspace(0.5, 1, 501)
    for k, color, style, shift in ((1, INK, (0, (4, 2.5)), -12),
                                   (2, ORANGE, (0, (6, 1.5, 1.2, 1.5)), 2), (8, BLUE, "-", 16)):
        value = 0.75 * (1 - (1 - p) ** k) + 0.25 * (1 - p ** k)
        ax.plot(p, value, color=color, ls=style, lw=2.4)
        end_label(ax, 1, 0.75, f"pass@{k}", color, shift)
        if k > 1:
            top = 3 ** (1 / (k - 1)) / (1 + 3 ** (1 / (k - 1)))
            peak = 0.75 * (1 - (1 - top) ** k) + 0.25 * (1 - top ** k)
            ax.plot(top, peak, "o", ms=8, color=color, mec="white", mew=1.2, zorder=5)
    for x, text, align in ((0.6, "训练前" if cn else "before", "left"),
                           (0.99, "训练后" if cn else "after", "right")):
        ax.axvline(x, color=GREY, lw=0.9, ls=(0, (1, 2)))
        ax.text(x + (0.006 if align == "left" else -0.006), 0.515, text, ha=align, va="center",
                color=GREY)
    ax.set(xlim=(0.5, 1), ylim=(0.48, 1.03), xticks=np.arange(0.5, 1.01, 0.1),
           yticks=np.arange(0.5, 1.01, 0.1))
    ax.set_xlabel("先右的概率 $p$" if cn else "Probability $p$ of going right first", labelpad=3)
    ax.set_ylabel("平均成功率" if cn else "Average success rate", labelpad=5)
    return fig


def scaling_fits(cn):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
    fig.subplots_adjust(left=0.08, right=0.80, top=0.955, bottom=0.145)
    c = np.logspace(-0.3, 2, 300)

    def curve(params, x):
        a, b, mid = params
        return a / (1 + (mid / x) ** b)

    true = (0.8, 1.0, 3.0)
    rows = ((true, INK, "-", "真实曲线" if cn else "True curve"),
            ((0.65, 1.2, 2.0), ORANGE, (0, (5, 2)), "第一组参数" if cn else "Fit 1"),
            ((1.0, 0.9, 4.75), BLUE, (0, (6, 1.5, 1.2, 1.5)), "第二组参数" if cn else "Fit 2"))
    ax.axvspan(c[0], 4, color=PALE, lw=0)
    ax.text(0.55, 0.93, "有数据" if cn else "measured", ha="left", va="center", color=GREY)
    ax.text(4.4, 0.93, "外推" if cn else "extrapolated", ha="left", va="center", color=GREY)
    for params, color, style, text in rows:
        ax.plot(c, curve(params, c), color=color, ls=style, lw=2.2)
        end = curve(params, 100)
        end_label(ax, 100, end, f"{text}\n{end:.3f}", color)
    points = np.array([1, 2, 4])
    ax.plot(points, curve(true, points), "o", ms=8, color=INK, mec="white", mew=1.2, zorder=5)
    ax.set(xscale="log", xlim=(c[0], 100), ylim=(0, 1), xticks=(1, 2, 4, 10, 100),
           yticks=np.arange(0, 1.01, 0.2))
    ax.set_xticklabels(("1", "2", "4", "10", "100"))
    ax.minorticks_off()
    ax.set_xlabel("训练算力 $C$（千 GPU 小时，对数刻度）" if cn else
                  "Training compute $C$ (thousand GPU hours, log scale)", labelpad=3)
    ax.set_ylabel("成功率" if cn else "Success rate", labelpad=5)
    return fig


FIGURES = {
    "grid-routes": grid_routes,
    "gae-timeline": gae_timeline,
    "ppo-clip": ppo_clip,
    "update-coefficients": update_coefficients,
    "baseline-variance": baseline_variance,
    "entropy-paths": entropy_paths,
    "hacking-curves": hacking_curves,
    "finite-convergence": finite_convergence,
    "safety-tradeoff": safety_tradeoff,
    "query-value": query_value,
    "pass-at-k": pass_at_k,
    "scaling-fits": scaling_fits,
    **{f"map-{number}": chapter_map(number) for number in range(11, 24)},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    outdir = parser.parse_args().outdir
    outdir.mkdir(parents=True, exist_ok=True)
    set_style()
    for name, draw in FIGURES.items():
        for language in ("cn", "en"):
            fig = draw(language == "cn")
            path = outdir / f"{name}-{language}.svg"
            fig.savefig(path, metadata={"Date": None, "Creator": None})
            plt.close(fig)
            print(f"{path.name}  {path.stat().st_size / 1024:.0f} KB")
    print(f"coefficients at rho={RHO_MARK}:",
          {k: round(float(f(RHO_MARK)), 4) for k, f in COEFFICIENTS.items()})


if __name__ == "__main__":
    main()
