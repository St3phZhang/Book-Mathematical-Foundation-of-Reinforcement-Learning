"""Checks for the questions and answers of Chapter 22. Standard library only."""
import itertools
import json
import math

PI = (0.5, 0.25, 0.25)


def estimates(rewards, include_self, k=4):
    """(probability, first gradient component) of every ordered group of k responses."""
    for group in itertools.product(range(3), repeat=k):
        total, value = sum(rewards[i] for i in group), 0.0
        for i in group:
            base = total / k if include_self else (total - rewards[i]) / (k - 1)
            value += (rewards[i] - base) * ((1.0 if i == 0 else 0.0) - PI[0]) / k
        yield math.prod(PI[i] for i in group), value


def moments(pairs):
    pairs = list(pairs)
    mean = sum(p * v for p, v in pairs)
    return mean, math.sqrt(sum(p * (v - mean) ** 2 for p, v in pairs))


def main() -> dict:
    rloo, sd = moments(estimates((1, 1, 0), False))
    own, _ = moments(estimates((1, 1, 0), True))
    assert abs(rloo - 0.125) < 1e-12 and abs(own - 0.09375) < 1e-12, "factor 3/4 is visible"
    assert abs(moments(estimates((1, 1, 1), True))[0]) < 1e-12, "equal rewards hide the factor"
    assert abs(sd - 0.114) < 5e-4, "standard deviation of one group"
    groups = (sd / 1e-4) ** 2
    assert abs(groups / 1.3e6 - 1) < 0.01, "groups needed for a standard error of 1e-4"
    return {"rloo": rloo, "own_mean": own, "sd_one_group": sd, "groups_for_1e-4": groups}


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
