#!/usr/bin/env python3
"""Validate and unblind completed independent reviews against their manifest.

Run only after all reviewers have submitted. No model scores or acceptance
probabilities are inferred. The output retains every reason and non-comparability
judgement, including issues that concern the original reference material.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round_directory", type=Path)
    args = parser.parse_args()
    folder = args.round_directory
    manifest = json.loads((folder / "manifest.json").read_text())
    decoded = []
    observations = []
    for reviewer in manifest["reviewers"]:
        number = reviewer["reader"]
        data = json.loads((folder / f"reader-{number}" / "review.json").read_text())
        pairs = {item["pair_id"]: item for item in data["pairs"]}
        expected = {item["pair_id"] for item in reviewer["pairs"]}
        if len(pairs) != len(data["pairs"]) or set(pairs) != expected:
            raise ValueError(f"Reviewer {number}: missing, duplicate or extra pairs")
        for item in reviewer["pairs"]:
            result = pairs[item["pair_id"]]
            roles = {m["id"]: m["role"] for m in item["materials"]}
            roles.update(tie="tie", not_comparable="not_comparable")
            dims = result["dimensions"]
            if set(dims) != {"clarity", "derivation", "selection", "coherence"}:
                raise ValueError(f"Reviewer {number}: invalid dimensions")
            if result["overall"] not in roles or any(v not in roles for v in dims.values()):
                raise ValueError(f"Reviewer {number}: invalid material identifier")
            if not result["reasons"] or not result["comparability"]:
                raise ValueError(f"Reviewer {number}: missing qualitative evidence")
            decoded.append({**result, "chapter": item["chapter"], "reviewer": number,
                "decoded_overall": roles[result["overall"]],
                "decoded_dimensions": {k: roles[v] for k, v in dims.items()}})
        observations.append({"reviewer": number,
                             "observations": data["global_observations"]})
    decoded.sort(key=lambda p: (p["chapter"], p["reviewer"]))
    output = {"round": manifest["round"], "seed": manifest["seed"],
              "pairs": decoded, "global_observations": observations}
    (folder / "decoded.json").write_text(json.dumps(output, ensure_ascii=False,
                                                   indent=2) + "\n")
    print(json.dumps({"round": manifest["round"], "pair_judgements": len(decoded),
                      "overall_counts": dict(Counter(p["decoded_overall"]
                                                     for p in decoded))}))


if __name__ == "__main__":
    main()
