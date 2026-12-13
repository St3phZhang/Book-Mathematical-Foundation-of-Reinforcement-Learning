#!/usr/bin/env python3
"""Create shuffled, source-free review packets from locally prepared excerpts.

The copyrighted reference excerpts are deliberately not included in this repo.
Input names: ch11_candidate.md, ch11_anchor.md, ..., ch21_anchor.md.
This script does not translate or rewrite material. It records exact input hashes,
permutations and side assignments for later unblinding. Keep manifest.json away
from reviewers. The packet itself contains no chapter or source mapping.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import secrets
import shutil
from pathlib import Path


RUBRIC = """# Independent review of anonymous teaching materials

The reader knows finite MDPs, Bellman equations, Monte Carlo estimation,
stochastic approximation, TD, function approximation, policy gradients,
REINFORCE, actor-critic, and elementary importance sampling. Any additional
prerequisites are stated with each material. Judge the material supplied here.

For each pair, compare four dimensions separately:
1. Teaching clarity: motivation, definitions, examples, and explanation of steps.
2. Derivation completeness: assumptions, intermediate reasoning, and correctness.
3. Content selection: sufficient and necessary material for its teaching task.
4. Narrative coherence: logical order and connections within the supplied unit.

Give an ordinal preference for each dimension and an overall preference. Ties
are allowed; say `not_comparable` if the mismatch prevents a fair judgement.
Give concrete textual or mathematical reasons, including counterevidence to
your overall choice. Do not equate length, more caveats, modern terminology,
or more equations with better teaching. Distinguish defects in the material
from missing prerequisites caused by excerpt preparation. Flag any material
error, incomplete proof, unavailable figure, or language/translation problem.
Do not infer or search for authors, titles, publication dates, provenance, or
which material a user wants to improve. These are not evaluation criteria.
Only read this packet and explicitly linked local figures; do not inspect other
files, other reviews, source mapping, repository history, or the web.

Return one JSON object with `pairs` (one result per pair), each containing
`pair_id`, `overall` (the preferred opaque material id, `tie`, or
`not_comparable`), `dimensions` (clarity, derivation, selection, coherence;
same value convention), `reasons` (2-4 specific reasons in Chinese),
`critical_issues` (empty list if none), `comparability` (Chinese explanation),
and `confidence` (high/medium/low). Add `global_observations` in Chinese.
No acceptance probability or numeric quality score is requested.
"""


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materials", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--reviewers", type=int, default=3)
    parser.add_argument("--chapters", type=int, nargs="+", choices=range(11, 22),
                        default=list(range(11, 22)),
                        help="Limit a follow-up review to specified complete units")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    scope = sorted(set(args.chapters))
    if len(scope) != len(args.chapters):
        raise ValueError("Chapter identifiers must not be repeated")
    seed = args.seed if args.seed is not None else secrets.randbits(64)
    rng = random.Random(seed)
    inputs = {}
    for chapter in scope:
        for role in ("candidate", "anchor"):
            path = args.materials / f"ch{chapter}_{role}.md"
            data = path.read_bytes()
            body = data.decode("utf-8").strip()
            # Preparation must do the actual anonymization; fail on obvious leaks.
            if re.search(r"(?i)(github\.com|arxiv\.org|original textbook|new chapter|supplement|chapter\s+(?:1[1-9]|2[01])\b)", body):
                raise ValueError(f"Possible provenance leak: {path.name}")
            inputs[(chapter, role)] = (body, digest(data))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"round": args.round, "seed": seed, "chapters": scope,
                "method": "random pair order; balanced first-two-reviewer side reversal; fresh ids",
                "reviewers": []}
    first_sides = {c: rng.randrange(2) for c in scope}
    for reviewer in range(1, args.reviewers + 1):
        chapters = scope.copy()
        rng.shuffle(chapters)
        folder = args.output / f"reader-{reviewer}"
        folder.mkdir(exist_ok=True)
        text = [RUBRIC]
        rows = []
        for position, chapter in enumerate(chapters, start=1):
            pair_id = f"P{position:02d}"
            candidate_side = first_sides[chapter] if reviewer == 1 else (
                1 - first_sides[chapter] if reviewer == 2 else rng.randrange(2))
            roles = ["anchor", "anchor"]
            roles[candidate_side] = "candidate"
            row = {"pair_id": pair_id, "chapter": chapter, "materials": []}
            text.append(f"\n---\n\n# Pair {pair_id}\n")
            for side, role in enumerate(roles):
                opaque = f"M{rng.getrandbits(32):08X}"
                body, sha = inputs[(chapter, role)]
                figures = []
                def copy_figure(match: re.Match[str]) -> str:
                    source = (args.materials / match.group(1)).resolve()
                    if not source.is_file():
                        raise ValueError(f"Missing figure: {source}")
                    name = f"figure-{opaque}-{len(figures) + 1}{source.suffix}"
                    shutil.copyfile(source, folder / name)
                    figures.append({"file": name, "sha256": digest(source.read_bytes())})
                    return f"![Figure]({name})"
                body = re.sub(r"!\[[^\]]*\]\(([^)]+)\)", copy_figure, body)
                text.append(f"\n## Material {opaque}\n\n{body}\n")
                row["materials"].append({"id": opaque, "role": role,
                    "sha256": sha, "characters": len(body),
                    "whitespace_tokens": len(body.split()), "position": side + 1,
                    "figures": figures})
            rows.append(row)
        packet = "\n".join(text)
        (folder / "packet.md").write_text(packet, encoding="utf-8")
        manifest["reviewers"].append({"reader": reviewer,
            "packet_sha256": digest(packet.encode()), "pairs": rows})
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"round": args.round, "seed": seed,
                      "reviewers": args.reviewers, "pairs_per_reviewer": len(scope)}))


if __name__ == "__main__":
    main()
