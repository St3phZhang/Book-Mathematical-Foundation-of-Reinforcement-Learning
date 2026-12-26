#!/usr/bin/env python3
"""Exact, small experiments for the LLM RL supplement (Python 3 + NumPy).

This is a finite candidate policy, not an LLM benchmark or production trainer.
Run: python3 LLM-RL-Supplement/examples/toy_text_policy.py --check --output /tmp/llm-rl-results
All expectations used for correctness checks are enumerated or computed exactly.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np


CANDIDATES = ("3+4 =7 EOS", "4+3 =7 EOS", "3+4 EOS")
REFERENCE = np.array([0.5, 0.25, 0.25], dtype=float)
TASK_REWARDS = np.array([1.0, 1.0, 0.0])
# Chapter 12's preference reward: both answers are right, but the order 3+4 follows the story.
PREFERENCE_REWARDS = np.array([2.0, 1.0, 0.0])


def check_answer(text: str) -> dict:
    """Verify an answer to "3 pens, 4 more: how many?"; format errors and truncation are explicit.

    Tokens are separated by spaces: an expression such as 3+4, a result such as =7,
    then EOS. The answer is the number after the last equals sign, so 3+4 =7 =8 EOS
    answers 8. Stopping after the expression gives no answer.
    """
    tokens = text.split()
    terminated = "EOS" in tokens
    body = tokens[:tokens.index("EOS")] if terminated else tokens
    valid = bool(tokens) and (not terminated or tokens[-1] == "EOS" and tokens.count("EOS") == 1)
    valid = valid and all(re.fullmatch(r"\d+(?:[+-]\d+)*|=-?\d+", token) for token in body)
    results = [int(token[1:]) for token in body if token.startswith("=")]
    answer = results[-1] if valid and results else None
    return {
        "answer": answer, "terminated": terminated,
        "truncated": valid and not terminated, "valid": valid,
        "reward": float(valid and terminated and answer == 7),
    }


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / exps.sum()


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    ev = math.exp(value)
    return ev / (1.0 + ev)


def kl_optimum(rewards: np.ndarray, reference: np.ndarray, beta: float) -> np.ndarray:
    if beta <= 0 or np.any(reference <= 0):
        raise ValueError("This example requires beta > 0 and full reference support")
    return softmax(np.log(reference) + rewards / beta)


def regularized_objective_gradient(
    logits: np.ndarray, rewards: np.ndarray, reference: np.ndarray, beta: float
) -> tuple[float, np.ndarray]:
    policy = softmax(logits)
    shaped = rewards - beta * np.log(policy / reference)
    objective = float(policy @ shaped)
    gradient = policy * (shaped - objective)
    return objective, gradient


def dpo_population_loss_gradient(
    logits: np.ndarray, rewards: np.ndarray, reference: np.ndarray, beta: float
) -> tuple[float, np.ndarray]:
    """Population BT preferences for all unordered pairs; no finite-label noise.

    BT uses sigmoid(R_i-R_j). DPO uses beta times the log-policy-ratio gap.
    Conditions deliberately match the exact KL optimum in this finite setting.
    """
    policy = softmax(logits)
    ratios = np.log(policy / reference)
    gradient = np.zeros_like(logits)
    loss = 0.0
    pairs = list(itertools.combinations(range(len(policy)), 2))
    for i, j in pairs:
        target = sigmoid(float(rewards[i] - rewards[j]))
        delta = beta * float(ratios[i] - ratios[j])
        loss += float(np.logaddexp(0.0, delta)) - target * delta
        weight = beta * (sigmoid(delta) - target)
        gradient[i] += weight
        gradient[j] -= weight
    return loss / len(pairs), gradient / len(pairs)


def finite_difference(fn, values: np.ndarray, h: float = 1e-6) -> np.ndarray:
    result = np.zeros_like(values)
    for i in range(len(values)):
        offset = np.zeros_like(values)
        offset[i] = h
        result[i] = (fn(values + offset) - fn(values - offset)) / (2 * h)
    return result


def exact_group_gradient(
    policy: np.ndarray, rewards: np.ndarray, group_size: int, baseline: str
) -> np.ndarray:
    """Enumerate independent complete-response samples from the same prompt.

    No clipping, no KL, no response-length averaging; scores are logit scores.
    GRPO here means ONLY its standardized group-advantage estimator component.
    The epsilon-free zero-variance groups are assigned zero advantage explicitly.
    """
    if group_size < 2:
        raise ValueError("At least two responses are required")
    result = np.zeros_like(policy)
    eye = np.eye(len(policy))
    for sample in itertools.product(range(len(policy)), repeat=group_size):
        ids = np.array(sample)
        probability = float(np.prod(policy[ids]))
        batch_rewards = rewards[ids]
        centered = batch_rewards - batch_rewards.mean()
        if baseline == "inclusive":
            advantages = centered
        elif baseline == "rloo":
            advantages = centered * group_size / (group_size - 1)
        elif baseline == "standardized":
            std = float(batch_rewards.std(ddof=0))
            advantages = centered / std if std > 0 else np.zeros(group_size)
        else:
            raise ValueError(baseline)
        scores = eye[ids] - policy[None, :]
        result += probability * np.mean(advantages[:, None] * scores, axis=0)
    return result


def gae(
    rewards: np.ndarray, values: np.ndarray, bootstrap_value: float,
    terminated: bool, gamma: float = 1.0, lam: float = 0.9
) -> np.ndarray:
    """One stored segment. Only true MDP termination forces bootstrap to zero.

    A collection cutoff bootstraps if the specified task would continue.
    If the budget is itself part of task termination, pass terminated=True.
    """
    tail = 0.0 if terminated else bootstrap_value
    result = np.zeros_like(rewards)
    accumulator = 0.0
    for t in reversed(range(len(rewards))):
        next_value = values[t + 1] if t + 1 < len(values) else tail
        delta = rewards[t] + gamma * next_value - values[t]
        accumulator = delta + gamma * lam * accumulator
        result[t] = accumulator
    return result


def check_assertions() -> dict:
    tests: list[dict] = []

    def checked(name: str, observed, expected, atol: float = 1e-9):
        left, right = np.asarray(observed), np.asarray(expected)
        if not np.allclose(left, right, rtol=0, atol=atol):
            raise AssertionError(f"{name}: observed={left}, expected={right}")
        tests.append({"name": name, "max_abs_error": float(np.max(np.abs(left - right)))})

    # The three candidates, then the longer responses of Sections 16.2.1 and 17.2.
    longer = ("3+4 =7 4+3 =7 EOS", "3+4 4+3 =8 EOS", "3+4 =7 =8 EOS")
    checked("task_rewards", [check_answer(y)["reward"] for y in CANDIDATES + longer],
            [*TASK_REWARDS, 1.0, 0.0, 0.0])
    checked("truncated_answer_not_success", check_answer("3+4 =7")["reward"], 0.0)
    checked("tokens_after_eos_invalid", check_answer("3+4 =7 EOS =8")["valid"], 0.0)
    # Independent reconstruction using the token prefix tree.
    checked("sequence_probability_product", [0.75 * (2 / 3), 0.25, 0.75 / 3], REFERENCE)

    logits = np.array([0.2, -0.4, 0.7])
    objective, grad = regularized_objective_gradient(logits, PREFERENCE_REWARDS, REFERENCE, 0.7)
    numgrad = finite_difference(
        lambda v: regularized_objective_gradient(v, PREFERENCE_REWARDS, REFERENCE, 0.7)[0], logits
    )
    checked("kl_objective_gradient_finite_difference", grad, numgrad, 2e-9)

    loss, grad_dpo = dpo_population_loss_gradient(logits, PREFERENCE_REWARDS, REFERENCE, 0.7)
    numgrad_dpo = finite_difference(
        lambda v: dpo_population_loss_gradient(v, PREFERENCE_REWARDS, REFERENCE, 0.7)[0], logits
    )
    checked("dpo_gradient_finite_difference", grad_dpo, numgrad_dpo, 2e-9)

    optimal = kl_optimum(PREFERENCE_REWARDS, REFERENCE, 1.0)
    checked("exact_optimum_stationary", regularized_objective_gradient(
        np.log(optimal), PREFERENCE_REWARDS, REFERENCE, 1.0)[1], np.zeros(3))
    checked("dpo_population_stationary_at_same_optimum", dpo_population_loss_gradient(
        np.log(optimal), PREFERENCE_REWARDS, REFERENCE, 1.0)[1], np.zeros(3))

    true_gradient = REFERENCE * (TASK_REWARDS - float(REFERENCE @ TASK_REWARDS))
    for k in (2, 3, 4):
        checked(f"rloo_unbiased_K{k}", exact_group_gradient(REFERENCE, TASK_REWARDS, k, "rloo"), true_gradient)
        checked(f"inclusive_baseline_shrinkage_K{k}", exact_group_gradient(
            REFERENCE, TASK_REWARDS, k, "inclusive"), (k - 1) / k * true_gradient)

    rewards = np.array([0.0, 1.0])
    values = np.array([0.4, 0.7])
    checked("gae_true_terminal", gae(rewards, values, 0.5, True), [0.57, 0.3])
    checked("gae_collection_cutoff", gae(rewards, values, 0.5, False), [1.02, 0.8])

    # Positive and negative PPO advantages clip on different sides.
    surrogate = lambda ratio, advantage: min(ratio * advantage, float(np.clip(ratio, 0.8, 1.2)) * advantage)
    checked("ppo_positive_advantage", surrogate(1.5, 2), 2.4)
    checked("ppo_negative_advantage", surrogate(0.5, -2), -1.6)

    # Appendix E: group centering cancels a shared no-think log-score.
    scores = np.array([-1.0, -2.0, -3.0])
    for baseline in (-1.5, -2.5):
        gain = scores - baseline
        checked(f"shared_reward_baseline_cancels_{baseline}", gain - gain.mean(), [1, 0, -1])

    # Ch19's tool task (query the installed version, or guess), differentiated independently.
    alpha, eta = math.log(0.4 / 0.6), math.log(0.8 / 0.2)
    def agent_return(v):
        p, q = sigmoid(float(v[0])), sigmoid(float(v[1]))
        return p * (q - 0.1) + (1 - p) * 0.5
    checked("two_turn_agent_return", agent_return(np.array([alpha, eta])), 0.58)
    checked("two_turn_agent_gradient", finite_difference(agent_return, np.array([alpha, eta])), [0.048, 0.064], 2e-9)

    # Ch15: evaluate variance directly over outcomes, independently of the
    # expanded quadratic printed in the text. A baseline can also hurt.
    scores = np.eye(3) - REFERENCE[None, :]
    for baseline, expected in ((0.0, 0.3515625), (0.75, 0.09375),
                               (0.65, 0.0875), (2.0, 1.2265625)):
        sample_gradients = (TASK_REWARDS - baseline)[:, None] * scores
        mean_gradient = REFERENCE @ sample_gradients
        trace_variance = float(
            REFERENCE @ np.sum(sample_gradients ** 2, axis=1)
            - mean_gradient @ mean_gradient)
        checked(f"baseline_trace_variance_b{baseline}", trace_variance, expected)

    # Ch16: batch normalization is a random weight, not a fixed learning rate.
    batch_sums = np.array([[2.0, 0.0], [0.0, 6.0]])
    lengths = np.array([2.0, 6.0])
    checked("constant_length_expected_gradient", np.mean(batch_sums / 6.0, axis=0), [1 / 6, 1 / 2])
    checked("random_length_expected_gradient", np.mean(batch_sums / lengths[:, None], axis=0), [1 / 2, 1 / 2])

    # Ch20: correcting only the last action leaves the prefix distribution old.
    behavior_prefix = np.array([0.9, 0.1])
    target_prefix = np.array([0.1, 0.9])
    branch_reward = np.array([0.0, 1.0])
    checked("local_ratio_misses_prefix_distribution", behavior_prefix @ branch_reward, 0.1)
    checked("trajectory_ratio_corrects_prefix_distribution",
            behavior_prefix @ ((target_prefix / behavior_prefix) * branch_reward), 0.9)

    # Ch21: log of per-task acceptance and mean success are distinct objectives.
    before, after = np.array([0.9, 0.1]), np.array([0.5, 0.25])
    checked("mean_log_acceptance_improves", float(np.log(after).mean() > np.log(before).mean()), 1.0)
    checked("mean_success_can_decrease", [before.mean(), after.mean()], [0.5, 0.375])

    # Ch23: enumerate binomial counts to check the combinatorial estimator's
    # expectation, instead of substituting an empirical success rate.
    n, k, success = 5, 2, 0.3
    expected_pass = 0.0
    for count in range(n + 1):
        mass = math.comb(n, count) * success ** count * (1 - success) ** (n - count)
        failure_sets = math.comb(n - count, k) if n - count >= k else 0
        expected_pass += mass * (1 - failure_sets / math.comb(n, k))
    checked("pass_at_k_unbiased_binomial_enumeration", expected_pass, 1 - (1 - success) ** k)

    # Ch22: compare the reported results of the three experiments with independent values.
    report, _ = run_experiments()
    weights = np.array([2 * math.e ** 2, math.e, 1.0])
    checked("both_methods_reach_exact_optimum", [report["rl_final"], report["dpo_final"]],
            [weights / weights.sum()] * 2, 1e-8)
    # With c of K=4 responses correct, each correct one has standardized advantage
    # sqrt((4-c)/c), so together they contribute sqrt(c(4-c))/4 to the group mean.
    correct = 0.75
    moment = sum(math.comb(4, c) * correct ** c * (1 - correct) ** (4 - c)
                 * math.sqrt(c * (4 - c)) / 4 for c in range(1, 4))
    # A correct response is y_A with probability 2/3 and y_B with probability 1/3.
    checked("standardized_group_gradient_K4", report["group_gradient_expectations"]["4"]["standardized"],
            [moment * 2 / 3, moment / 3, -moment])
    checked("importance_sampling_and_truncation", [
        report["importance_sampling"]["exact_is_expectation"],
        report["importance_sampling"]["clipped_unnormalized_is_expectation"],
        *report["importance_sampling"]["vtrace_fixed_point_policy_at_cap_1"]],
        [0.6, 0.2, 2 / 3, 1 / 3])
    return {"passed": len(tests), "checks": tests, "largest_error": max(t["max_abs_error"] for t in tests)}


def run_experiments(steps: int = 3000) -> tuple[dict, list[dict]]:
    beta = 1.0
    optimal = kl_optimum(PREFERENCE_REWARDS, REFERENCE, beta)
    rl_logits = np.log(REFERENCE)
    dpo_logits = np.log(REFERENCE)
    history = []
    for step in range(steps + 1):
        for name, logits in (("exact_policy_gradient", rl_logits), ("population_dpo", dpo_logits)):
            policy = softmax(logits)
            objective, _ = regularized_objective_gradient(logits, PREFERENCE_REWARDS, REFERENCE, beta)
            if step % 10 == 0 or step == steps:
                history.append({
                    "method": name, "step": step, "p_A": float(policy[0]),
                    "p_B": float(policy[1]), "p_C": float(policy[2]),
                    "regularized_objective": objective,
                    "task_success": float(policy @ TASK_REWARDS),
                    "preference_reward": float(policy @ PREFERENCE_REWARDS),
                    "l1_to_optimum": float(np.abs(policy - optimal).sum()),
                })
        if step < steps:
            rl_logits += 0.3 * regularized_objective_gradient(rl_logits, PREFERENCE_REWARDS, REFERENCE, beta)[1]
            dpo_logits -= 0.3 * dpo_population_loss_gradient(dpo_logits, PREFERENCE_REWARDS, REFERENCE, beta)[1]

    true_gradient = REFERENCE * (TASK_REWARDS - float(REFERENCE @ TASK_REWARDS))
    groups = {str(k): {
        name: exact_group_gradient(REFERENCE, TASK_REWARDS, k, name).tolist()
        for name in ("inclusive", "rloo", "standardized")
    } for k in (2, 3, 4)}
    # Exact IS and clipped, unnormalized IS are separate from a V-trace fixed point.
    mu = np.array([0.8, 0.2]); target = np.array([0.4, 0.6]); reward = np.array([0.0, 1.0])
    ratios = target / mu
    clipped_mass = mu * np.minimum(1.0, ratios)
    report = {
        "scope": "Finite candidate policy; all results are toy calculations, not LLM experiments.",
        "candidates": list(CANDIDATES), "reference": REFERENCE.tolist(),
        "task_rewards": TASK_REWARDS.tolist(), "optimization_rewards": PREFERENCE_REWARDS.tolist(),
        "beta": beta, "steps": steps, "learning_rate": 0.3,
        "exact_optimum": optimal.tolist(),
        "rl_final": softmax(rl_logits).tolist(), "dpo_final": softmax(dpo_logits).tolist(),
        "true_unregularized_task_gradient": true_gradient.tolist(), "group_gradient_expectations": groups,
        "importance_sampling": {
            "behavior_expectation": float(mu @ reward),
            "target_expectation": float(target @ reward),
            "exact_is_expectation": float(mu @ (ratios * reward)),
            "clipped_unnormalized_is_expectation": float(clipped_mass @ reward),
            "vtrace_fixed_point_policy_at_cap_1": (clipped_mass / clipped_mass.sum()).tolist(),
        },
    }
    return report, history


def make_plot(history: list[dict], destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    for name, label in (("exact_policy_gradient", "Exact policy gradient"), ("population_dpo", "Population DPO")):
        rows = [r for r in history if r["method"] == name]
        axes[0].plot([r["step"] for r in rows], [r["regularized_objective"] for r in rows], label=label)
        axes[1].semilogy([r["step"] for r in rows], [max(r["l1_to_optimum"], 1e-16) for r in rows], label=label)
    axes[0].set(xlabel="Update step", ylabel="Expected reward minus KL", title="A. Common finite-model optimum")
    axes[1].set(xlabel="Update step", ylabel="L1 distance to exact optimum", title="B. Optimization error")
    axes[0].legend(frameon=False)
    for axis in axes: axis.grid(alpha=0.2)
    fig.savefig(destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run exact enumeration and finite-difference checks")
    parser.add_argument("--output", type=Path, help="Directory for report.json, training.csv, optional convergence.svg")
    parser.add_argument("--plot", action="store_true", help="Generate a figure (requires matplotlib)")
    args = parser.parse_args()
    if args.plot and args.output is None:
        parser.error("--plot requires --output")
    checks = check_assertions() if args.check else None
    report, history = run_experiments()
    if checks is not None: report["verification"] = checks
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        with (args.output / "training.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0]))
            writer.writeheader(); writer.writerows(history)
        if args.plot: make_plot(history, args.output / "convergence.svg")
    concise = {key: report[key] for key in ("scope", "exact_optimum", "rl_final", "dpo_final", "importance_sampling")}
    if checks is not None:
        concise["checks_passed"] = checks["passed"]
        concise["largest_error"] = checks["largest_error"]
    print(json.dumps(concise, indent=2))


if __name__ == "__main__":
    main()
