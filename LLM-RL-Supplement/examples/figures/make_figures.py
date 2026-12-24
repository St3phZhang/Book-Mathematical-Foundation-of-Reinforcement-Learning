"""Draw the four figures of the supplement, each with Chinese and English labels.

    python make_figures.py              # writes the 8 SVG files next to this script
    python make_figures.py --outdir DIR

Needs matplotlib and the font "Noto Sans CJK SC". Text is stored as outlines, so
readers do not need the font. The output holds no date, and element ids use a
fixed salt, so the same matplotlib and font versions give the same files.

Figures: grid-routes (11.1), gae-timeline (13.1), ppo-clip (13.2),
update-coefficients (16.1).
"""

import argparse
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


# ---------------------------------------------------------------- Figure 11.1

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


# ---------------------------------------------------------------- Figure 13.1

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


# ---------------------------------------------------------------- Figure 13.2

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


# ---------------------------------------------------------------- Figure 16.1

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


FIGURES = {
    "grid-routes": grid_routes,
    "gae-timeline": gae_timeline,
    "ppo-clip": ppo_clip,
    "update-coefficients": update_coefficients,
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
