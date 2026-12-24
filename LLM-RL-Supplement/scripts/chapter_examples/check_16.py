"""Checks for Section 16.8, Example 16.1 and Exercises 16.6-16.7 (standard library only)."""
import json


def success(p, n):
    """Simulate the state distribution: a wrong route is repaired with probability p per pass."""
    wrong = 1.0
    for _ in range(n):
        wrong *= 1 - p
    return 1 - wrong


def best_passes(p, price, tokens=4, limit=200):
    """Search over every number of passes; the marginal rule is not used."""
    return max(range(limit), key=lambda n: success(p, n) - price * tokens * n)


def centered(values):
    mean = sum(values) / len(values)
    return [v - mean for v in values]


def main():
    out = {}
    table = {0.05: (1, 2, 0.900, 0.510), 0.01: (2, 6, 0.990, 0.882), 0.0025: (2, 10, 0.990, 0.972)}
    for price, (n_easy, n_hard, s_easy, s_hard) in table.items():
        got = best_passes(0.9, price), best_passes(0.3, price)
        assert got == (n_easy, n_hard), (price, got)
        assert abs(success(0.9, n_easy) - s_easy) < 6e-4
        assert abs(success(0.3, n_hard) - s_hard) < 6e-4
        out[f"passes_price_{price}"] = got
    shared = (success(0.9, 2) + success(0.3, 6)) / 2
    fixed = (success(0.9, 4) + success(0.3, 4)) / 2
    assert abs(shared - 0.936) < 6e-4 and abs(fixed - 0.880) < 6e-4
    # No allocation of eight passes in total does better than the common price.
    assert max((success(0.9, k) + success(0.3, 8 - k)) / 2 for k in range(9)) == shared
    out["same_budget"] = [shared, fixed]
    failed = centered([0 - 0.01 * t for t in (4, 8, 12, 16)])
    assert all(abs(a - b) < 1e-12 for a, b in zip(failed, (0.06, 0.02, -0.02, -0.06)))
    spread = (sum(a * a for a in failed) / len(failed)) ** 0.5
    standardized = [a / spread for a in failed]
    assert all(abs(a - b) < 5e-3 for a, b in zip(standardized, (1.34, 0.45, -0.45, -1.34)))
    out["failed_group"] = [failed, standardized]
    # Once a pass costs more than p, making no pass is optimal.
    assert best_passes(0.3, 0.08) == 0 and best_passes(0.9, 0.08) == 1
    assert best_passes(0.5, 0.02) == 3 and success(0.5, 3) == 0.875
    assert best_passes(0.5, 0.05) == 2 and success(0.5, 2) == 0.75
    lengths, right = (8, 12, 20, 24), (1, 0, 1, 0)
    price_group = centered([r - 0.01 * t for r, t in zip(right, lengths)])
    gated = centered([float(r and t <= 16) for r, t in zip(right, lengths)])
    out["ex7"] = [price_group, gated]
    assert all(abs(a - b) < 1e-12 for a, b in zip(price_group, (0.58, -0.46, 0.46, -0.58)))
    assert gated == [0.75, -0.25, -0.25, -0.25]
    return out


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
